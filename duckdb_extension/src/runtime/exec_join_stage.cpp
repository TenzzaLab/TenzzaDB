// SPDX-License-Identifier: Apache-2.0
// Join morsels, stage graph helpers, and chained executor entry/lookup/nested dispatch.
#include "runtime/exec_internal.hpp"

namespace duckdb {
namespace tqex {
namespace exec_detail {

NativeJoinMorsel::NativeJoinMorsel(const NativeScanSpec &scan_p, const vector<idx_t> &active_sources_p,
 idx_t target_rows_p,
 idx_t string_byte_budget_p)
 : scan(scan_p), row_count(0), target_rows(target_rows_p),
 string_byte_budget(string_byte_budget_p),
 columns(scan_p.output_types.size()) {
    if (target_rows == 0 || string_byte_budget == 0 ||
        string_byte_budget > NATIVE_STRING_MORSEL_BYTES) {
        throw InternalException(
            "native join morsel row or string budget is outside its safety envelope");
    }
    for (auto source_index : active_sources_p) {
        if (source_index >= columns.size()) {
            continue;
        }
        columns[source_index].Initialize(scan.output_types[source_index].id(),
                                         BatchScalarTypeForLogical(
                                             scan.output_types[source_index]));
    }
}

void NativeJoinMorsel::Append(DataChunk &chunk) {
    if (row_count > target_rows ||
        chunk.size() > target_rows - row_count) {
        throw InternalException(
            "native join morsel append exceeds its row bound");
    }
    for (idx_t column = 0; column < columns.size(); column++) {
        if (columns[column].Active()) {
            columns[column].Append(chunk.data[column], chunk.size());
        }
    }
    row_count += chunk.size();
}

bool NativeJoinMorsel::WouldExceedStringBudget(DataChunk &chunk) const {
    idx_t current_bytes = 0;
    idx_t incoming_bytes = 0;
    for (idx_t column = 0; column < columns.size(); column++) {
        if (!columns[column].Active() ||
            columns[column].ScalarType() != TQEX_BATCH_SCALAR_STRING) {
            continue;
        }
        current_bytes += columns[column].StringByteSize();
        UnifiedVectorFormat format;
        chunk.data[column].ToUnifiedFormat(chunk.size(), format);
        const auto strings = reinterpret_cast<const string_t *>(format.data);
        for (idx_t row = 0; row < chunk.size(); row++) {
            const auto source_index = format.sel->get_index(row);
            if (format.validity.RowIsValid(source_index)) {
                incoming_bytes += strings[source_index].GetSize();
            }
        }
    }
    if (incoming_bytes > string_byte_budget) {
        throw OutOfMemoryException(
            "one DuckDB scan chunk contains %llu bytes of required strings, above the %llu-byte native morsel cap",
            incoming_bytes, string_byte_budget);
    }
    return current_bytes + incoming_bytes > string_byte_budget;
}

bool NativeJoinMorsel::Full() const {
    return row_count >= target_rows;
}

bool NativeJoinMorsel::Empty() const {
    return row_count == 0;
}

idx_t NativeJoinMorsel::RowCount() const {
    return row_count;
}

idx_t NativeJoinMorsel::TargetRows() const {
    return target_rows;
}

int64_t NativeJoinMorsel::ResidentPayloadBytes() const {
    uint64_t bytes = row_count; // NativeBatch selection.
    for (const auto &column : columns) {
        if (!column.Active()) {
            continue;
        }
        const auto column_bytes =
            NumericCast<uint64_t>(column.ResidentByteSize());
        if (bytes > std::numeric_limits<uint64_t>::max() - column_bytes) {
            throw OutOfRangeException(
                "native stage resident batch payload byte count overflow");
        }
        bytes += column_bytes;
    }
    return NumericCast<int64_t>(bytes);
}

idx_t NativeJoinMorsel::MaximumStringByteLength(idx_t source_index) const {
    if (source_index >= columns.size() || !columns[source_index].Active()) {
        return 0;
    }
    return columns[source_index].MaximumStringByteLength();
}

vector<int32_t> NativeJoinMorsel::PopulateBatch(tqex_batch_state *batch,
 const shared_ptr<NativeAggregateBackend> &backend) const {
    vector<int32_t> slots(scan.output_types.size(), -1);
    for (idx_t column = 0; column < columns.size(); column++) {
        if (!columns[column].Active()) {
            continue;
        }
        if (columns[column].ScalarType() == TQEX_BATCH_SCALAR_STRING) {
            slots[column] = backend->AddBatchStringColumn(
                batch, columns[column].StringOffsets(), columns[column].StringBytes(),
                columns[column].StringByteLength(), columns[column].Validity(), nullptr);
        } else {
            slots[column] = backend->AddBatchColumn(batch, columns[column].Data(),
                                                    columns[column].ScalarType(),
                                                    columns[column].Validity());
        }
    }
    return slots;
}

void NativeJoinMorsel::Reset() {
    for (auto &column : columns) {
        column.Reset();
    }
    row_count = 0;
}

const NativeStageNode &RequireNativeStageNode(const NativePlan &plan,
                                              NativeStageId stage_id,
                                              NativeStageKind kind) {
    if (!plan.stage_graph) {
        throw InternalException("native stage plan has no validated graph");
    }
    const NativeStageNode *matched = nullptr;
    for (auto &node : plan.stage_graph->Nodes()) {
        if (node.id != stage_id) {
            continue;
        }
        if (matched || node.kind != kind) {
            throw InternalException(
                "native stage id is duplicated or has an unexpected kind");
        }
        matched = &node;
    }
    if (!matched) {
        throw InternalException("native stage id is not present in the graph");
    }
    return *matched;
}

const NativeStageScanRuntimeSpec &RequireNativeStageScanRuntime(
    const NativePlan &plan, NativeStageId stage_id) {
    const NativeStageScanRuntimeSpec *matched = nullptr;
    for (auto &runtime : plan.stage_scan_runtime_specs) {
        if (runtime.stage_id == stage_id) {
            if (matched) {
                throw InternalException(
                    "native stage scan runtime id is duplicated");
            }
            matched = &runtime;
        }
    }
    if (!matched || !matched->scan) {
        throw InternalException("native stage scan runtime is unavailable");
    }
    return *matched;
}

idx_t RequirePreparedNativeEvaluateIndex(const NativePlan &plan,
                                         NativeStageId stage_id) {
    optional_idx matched;
    for (idx_t index = 0;
         index < plan.stage_prepared_evaluate_stage_ids.size(); ++index) {
        if (plan.stage_prepared_evaluate_stage_ids[index] != stage_id) {
            continue;
        }
        if (matched.IsValid()) {
            throw InternalException(
                "native prepared evaluate stage id is duplicated");
        }
        matched = index;
    }
    if (!matched.IsValid() ||
        matched.GetIndex() >= plan.stage_filter_programs.size() ||
        matched.GetIndex() >=
            plan.stage_string_transform_programs.size() ||
        matched.GetIndex() >= plan.stage_string_programs.size() ||
        matched.GetIndex() >= plan.stage_expression_programs.size()) {
        throw InternalException(
            "native prepared evaluate stage programs are unavailable");
    }
    return matched.GetIndex();
}

const NativeStageEvaluateRuntimeSpec &RequireNativeStageEvaluateRuntime(
    const NativePlan &plan, NativeStageId stage_id) {
    const NativeStageEvaluateRuntimeSpec *matched = nullptr;
    for (auto &runtime : plan.stage_evaluate_runtime_specs) {
        if (runtime.stage_id == stage_id) {
            if (matched) {
                throw InternalException(
                    "native stage evaluate runtime id is duplicated");
            }
            matched = &runtime;
        }
    }
    if (!matched) {
        throw InternalException("native stage evaluate runtime is unavailable");
    }
    return *matched;
}

void ExecuteNativeEvaluateStage(const NativePlan &plan,
                                const NativeStageNode &node,
                                tqex_batch_state *batch,
                                NativeStageResidentSlots &resident_slots) {
    if (!plan.stage_graph || !plan.aggregate_backend || !batch ||
        node.kind != NativeStageKind::EVALUATE ||
        node.spec_index >= plan.stage_graph->Evaluations().size()) {
        throw InternalException("native evaluate stage contract is invalid");
    }
    const auto &graph_spec = plan.stage_graph->Evaluations()[node.spec_index];
    const auto &runtime = RequireNativeStageEvaluateRuntime(plan, node.id);
    const auto prepared_index =
        RequirePreparedNativeEvaluateIndex(plan, node.id);
    resident_slots.RequireAll(graph_spec.input_slots, "evaluate input");

    auto &transform_programs =
        plan.stage_string_transform_programs[prepared_index];
    if (transform_programs.size() != runtime.string_transforms.size()) {
        throw InternalException(
            "native evaluate string transform program arity differs from runtime");
    }
    for (idx_t index = 0; index < runtime.string_transforms.size(); ++index) {
        const auto &spec = runtime.string_transforms[index];
        const auto &program = transform_programs[index];
        if (!program || program->Kind() != spec.transform.kind) {
            throw InternalException(
                "native evaluate string transform program is unavailable");
        }
        const auto output =
            plan.aggregate_backend->EvaluateStringTransformBatch(
                *program, batch,
                resident_slots.Require(spec.input_slot,
                                       "evaluate string transform input"));
        resident_slots.Assign(spec.output_slot, output,
                              "evaluate string transform output");
    }

    auto &filter_program = plan.stage_filter_programs[prepared_index];
    if (filter_program) {
        plan.aggregate_backend->ApplyFilter(
            *filter_program, batch,
            resident_slots.RequireAll(runtime.filter_input_slots,
                                      "evaluate filter input"));
    } else if (!runtime.filter_clauses.empty()) {
        throw InternalException(
            "native evaluate filter clauses have no prepared program");
    }

    auto &string_programs = plan.stage_string_programs[prepared_index];
    if (string_programs.size() != runtime.string_bools.size()) {
        throw InternalException(
            "native evaluate string program arity differs from runtime");
    }
    for (idx_t index = 0; index < runtime.string_bools.size(); ++index) {
        if (!string_programs[index]) {
            throw InternalException(
                "native evaluate string program is unavailable");
        }
        const auto &spec = runtime.string_bools[index];
        const auto output = plan.aggregate_backend->ApplyStringFilterAppendBool(
            *string_programs[index], batch,
            resident_slots.Require(spec.input_slot, "evaluate string input"));
        resident_slots.Assign(spec.output_slot, output,
                              "evaluate string output");
    }

    auto &expression_program =
        plan.stage_expression_programs[prepared_index];
    if (expression_program) {
        auto outputs = plan.aggregate_backend->ApplyExpression(
            *expression_program, batch,
            resident_slots.RequireAll(runtime.expression_input_slots,
                                      "evaluate expression input"),
            runtime.expression_output_slots.size());
        if (outputs.size() != runtime.expression_output_slots.size()) {
            throw InternalException(
                "native evaluate expression output arity differs");
        }
        for (idx_t index = 0; index < outputs.size(); ++index) {
            resident_slots.Assign(runtime.expression_output_slots[index],
                                  outputs[index],
                                  "evaluate expression output");
        }
    } else if (!runtime.expression_instructions.empty()) {
        throw InternalException(
            "native evaluate instructions have no prepared program");
    }

    if (graph_spec.intersect_selection) {
        if (!runtime.intersect_selection ||
            runtime.predicate_slot != graph_spec.predicate_slot) {
            throw InternalException(
                "native evaluate selection contract differs from graph");
        }
        plan.aggregate_backend->IntersectBatchSelectionBool(
            batch, resident_slots.Require(graph_spec.predicate_slot,
                                          "evaluate predicate"));
    } else if (runtime.intersect_selection) {
        throw InternalException(
            "native evaluate runtime unexpectedly intersects selection");
    }
}

const NativeStageNode &RequireSingleNativeStageKind(const NativePlan &plan,
                                                    NativeStageKind kind) {
    if (!plan.stage_graph) {
        throw InternalException("native stage execution requires a graph");
    }
    const NativeStageNode *matched = nullptr;
    for (auto &node : plan.stage_graph->Nodes()) {
        if (node.kind != kind) {
            continue;
        }
        if (matched) {
            throw InternalException(
                "native first-slice graph contains duplicate singleton stages");
        }
        matched = &node;
    }
    if (!matched) {
        throw InternalException(
            "native first-slice graph is missing a required stage");
    }
    return *matched;
}

const NativeStageNode &RequireNativeStageDataDependency(
    const NativePlan &plan, const NativeStageNode &node,
    NativeStageKind expected_kind) {
    if (node.data_dependencies.size() != 1) {
        throw InternalException(
            "native first-slice stage must have one data dependency");
    }
    return RequireNativeStageNode(plan, node.data_dependencies[0],
                                  expected_kind);
}

const NativeStageNode &RequireNativeStageDataDependency(
    const NativePlan &plan, const NativeStageNode &node) {
    if (!plan.stage_graph || node.data_dependencies.size() != 1) {
        throw InternalException(
            "native stage must have one data dependency");
    }
    const NativeStageNode *matched = nullptr;
    for (auto &candidate : plan.stage_graph->Nodes()) {
        if (candidate.id != node.data_dependencies[0]) {
            continue;
        }
        if (matched) {
            throw InternalException("native stage dependency id is duplicated");
        }
        matched = &candidate;
    }
    if (!matched) {
        throw InternalException("native stage dependency is unavailable");
    }
    return *matched;
}

NativeStageInputPipeline ResolveNativeStageInputPipeline(
    const NativePlan &plan, const NativeStageNode &consumer) {
    const auto &input = RequireNativeStageDataDependency(plan, consumer);
    if (input.kind == NativeStageKind::SCAN) {
        return NativeStageInputPipeline {&input, nullptr};
    }
    if (input.kind != NativeStageKind::EVALUATE) {
        throw InternalException(
            "native hash stage input must be SCAN or EVALUATE");
    }
    const auto &scan = RequireNativeStageDataDependency(
        plan, input, NativeStageKind::SCAN);
    return NativeStageInputPipeline {&scan, &input};
}

int32_t NativeStageHashJoinKind(NativeStageJoinKind kind) {
    switch (kind) {
    case NativeStageJoinKind::INNER:
        return TQEX_HASH_JOIN_KIND_INNER;
    case NativeStageJoinKind::LEFT:
        return TQEX_HASH_JOIN_KIND_LEFT;
    case NativeStageJoinKind::SEMI:
        return TQEX_HASH_JOIN_KIND_SEMI;
    case NativeStageJoinKind::ANTI:
        return TQEX_HASH_JOIN_KIND_ANTI;
    }
    throw InternalException("native stage hash join kind is unsupported");
}

const NativeStageSlotType &RequireNativeStageSlotType(
    const NativePlan &plan, NativeSlotId slot_id) {
    if (!plan.stage_graph) {
        throw InternalException("native stage slot lookup requires a graph");
    }
    const NativeStageSlotType *matched = nullptr;
    for (auto &slot : plan.stage_graph->Slots()) {
        if (slot.id == slot_id) {
            if (matched) {
                throw InternalException("native stage slot id is duplicated");
            }
            matched = &slot.type;
        }
    }
    if (!matched) {
        throw InternalException("native stage slot type is unavailable");
    }
    return *matched;
}

int32_t NativeStageHashKeyScalar(const NativeStageSlotType &type) {
    if (type.physical_type == NativeStagePhysicalType::INT32) {
        return TQEX_HASH_JOIN_SCALAR_INT32;
    }
    if (type.physical_type == NativeStagePhysicalType::INT64) {
        return TQEX_HASH_JOIN_SCALAR_INT64;
    }
    throw InternalException(
        "native stage hash key must use an INT32 or INT64 carrier");
}

int32_t NativeStageBatchScalar(const NativeStageSlotType &type) {
    switch (type.physical_type) {
    case NativeStagePhysicalType::BOOL:
        return TQEX_BATCH_SCALAR_BOOL;
    case NativeStagePhysicalType::INT32:
        return TQEX_BATCH_SCALAR_INT32;
    case NativeStagePhysicalType::INT64:
        return TQEX_BATCH_SCALAR_INT64;
    case NativeStagePhysicalType::FLOAT32:
        return TQEX_BATCH_SCALAR_FLOAT32;
    case NativeStagePhysicalType::FLOAT64:
        return TQEX_BATCH_SCALAR_FLOAT64;
    case NativeStagePhysicalType::STRING:
        return TQEX_BATCH_SCALAR_STRING;
    case NativeStagePhysicalType::INT128_RESULT:
        break;
    }
    throw InternalException(
        "native stage batch slot uses a non-resident carrier");
}

int32_t NativeStageGroupKeyScalar(const NativeStageSlotType &type) {
    switch (type.physical_type) {
    case NativeStagePhysicalType::INT32:
        return TQEX_GROUP_KEY_SCALAR_INT32;
    case NativeStagePhysicalType::INT64:
        return TQEX_GROUP_KEY_SCALAR_INT64;
    case NativeStagePhysicalType::STRING:
        return TQEX_GROUP_KEY_SCALAR_STRING;
    default:
        throw InternalException(
            "native stage group key carrier is unsupported");
    }
}

int32_t NativeStageRepresentativeScalar(const NativeStageSlotType &type) {
    switch (type.physical_type) {
    case NativeStagePhysicalType::BOOL:
        return TQEX_REPRESENTATIVE_SCALAR_BOOL;
    case NativeStagePhysicalType::INT32:
        return TQEX_REPRESENTATIVE_SCALAR_INT32;
    case NativeStagePhysicalType::INT64:
        return TQEX_REPRESENTATIVE_SCALAR_INT64;
    case NativeStagePhysicalType::STRING:
        return TQEX_REPRESENTATIVE_SCALAR_STRING;
    default:
        throw InternalException(
            "native representative payload carrier is unsupported");
    }
}

int32_t NativeStageGroupedScalar(const NativeStageSlotType &type) {
    switch (type.physical_type) {
    case NativeStagePhysicalType::INT32:
        return TQEX_GROUPED_AGGREGATE_SCALAR_INT32;
    case NativeStagePhysicalType::INT64:
        return TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
    case NativeStagePhysicalType::FLOAT32:
        return TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT32;
    case NativeStagePhysicalType::FLOAT64:
        return TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT64;
    default:
        throw InternalException(
            "native stage grouped aggregate carrier is unsupported");
    }
}

int32_t NativeStageGroupedKind(NativeStageAggregateKind kind) {
    switch (kind) {
    case NativeStageAggregateKind::COUNT_STAR:
        return TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR;
    case NativeStageAggregateKind::COUNT_VALUE:
        return TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE;
    case NativeStageAggregateKind::SUM:
        return TQEX_GROUPED_AGGREGATE_KIND_SUM;
    case NativeStageAggregateKind::MIN:
        return TQEX_GROUPED_AGGREGATE_KIND_MIN;
    case NativeStageAggregateKind::MAX:
        return TQEX_GROUPED_AGGREGATE_KIND_MAX;
    case NativeStageAggregateKind::AVG:
        return TQEX_GROUPED_AGGREGATE_KIND_AVG;
    case NativeStageAggregateKind::COUNT_DISTINCT:
        return TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT;
    }
    throw InternalException("native stage aggregate kind is unsupported");
}

int64_t CheckedNativeStagePayloadAdd(int64_t left, int64_t right) {
    if (left < 0 || right < 0 ||
        left > std::numeric_limits<int64_t>::max() - right) {
        throw OutOfRangeException(
            "native stage logical resident payload byte count overflow");
    }
    return left + right;
}

int64_t CheckedNativeStagePayloadMultiply(int64_t count, int64_t width) {
    if (count < 0 || width < 0 ||
        (count != 0 && width > std::numeric_limits<int64_t>::max() / count)) {
        throw OutOfRangeException(
            "native stage logical resident payload byte count overflow");
    }
    return count * width;
}

int64_t NativeStageAppendedPayloadBytes(
    const NativePlan &plan, const std::vector<NativeSlotId> &output_slots,
    int64_t row_count) {
    int64_t bytes = 0;
    for (auto slot : output_slots) {
        const auto &type = RequireNativeStageSlotType(plan, slot);
        int64_t width = 0;
        switch (type.physical_type) {
        case NativeStagePhysicalType::BOOL:
            width = 1;
            break;
        case NativeStagePhysicalType::INT32:
        case NativeStagePhysicalType::FLOAT32:
            width = 4;
            break;
        case NativeStagePhysicalType::INT64:
        case NativeStagePhysicalType::FLOAT64:
            width = 8;
            break;
        case NativeStagePhysicalType::STRING:
            throw InternalException(
                "native first-slice evaluate cannot append an unbounded VARCHAR slot");
        case NativeStagePhysicalType::INT128_RESULT:
            throw InternalException(
                "native INT128 result cannot be resident");
        }
        bytes = CheckedNativeStagePayloadAdd(
            bytes, CheckedNativeStagePayloadMultiply(row_count, width + 1));
    }
    return bytes;
}

int64_t NativeStageEvaluateAppendedPayloadBytes(
    const NativePlan &plan, const NativeStageEvaluateRuntimeSpec &runtime,
    const std::vector<NativeSlotId> &output_slots, int64_t row_count) {
    int64_t bytes = 0;
    for (auto slot : output_slots) {
        const auto &type = RequireNativeStageSlotType(plan, slot);
        if (type.physical_type != NativeStagePhysicalType::STRING) {
            bytes = CheckedNativeStagePayloadAdd(
                bytes, NativeStageAppendedPayloadBytes(plan, {slot}, row_count));
            continue;
        }
        const NativeStageStringTransformRuntimeSpec *matched = nullptr;
        for (const auto &transform : runtime.string_transforms) {
            if (transform.output_slot != slot) {
                continue;
            }
            if (matched) {
                throw InternalException(
                    "native stage evaluate VARCHAR output is produced by multiple transforms");
            }
            matched = &transform;
        }
        if (!matched ||
            matched->transform.max_output_payload_bytes <= 0) {
            throw InternalException(
                "native stage evaluate VARCHAR output requires a bounded string transform");
        }
        bytes = CheckedNativeStagePayloadAdd(
            bytes, matched->transform.max_output_payload_bytes);
    }
    return bytes;
}

int64_t NativeStageScanPayloadUpper(
    const NativePlan &plan, const std::vector<NativeSlotId> &output_slots,
    int64_t row_count, int64_t string_byte_budget) {
    auto bytes = row_count; // NativeBatch selection.
    bool has_string = false;
    for (auto slot : output_slots) {
        const auto &type = RequireNativeStageSlotType(plan, slot);
        int64_t width = 0;
        switch (type.physical_type) {
        case NativeStagePhysicalType::BOOL:
            width = 1;
            break;
        case NativeStagePhysicalType::INT32:
        case NativeStagePhysicalType::FLOAT32:
            width = 4;
            break;
        case NativeStagePhysicalType::INT64:
        case NativeStagePhysicalType::FLOAT64:
            width = 8;
            break;
        case NativeStagePhysicalType::STRING:
            has_string = true;
            bytes = CheckedNativeStagePayloadAdd(
                bytes, CheckedNativeStagePayloadMultiply(row_count, 9));
            bytes = CheckedNativeStagePayloadAdd(bytes, 8);
            continue;
        case NativeStagePhysicalType::INT128_RESULT:
            throw InternalException(
                "native scan cannot materialize an INT128 result slot");
        }
        bytes = CheckedNativeStagePayloadAdd(
            bytes, CheckedNativeStagePayloadMultiply(row_count, width + 1));
    }
    if (has_string) {
        bytes = CheckedNativeStagePayloadAdd(bytes, string_byte_budget);
    }
    return bytes;
}

int64_t NativeStageEvaluateWorkspaceUpper(
    const NativeStageEvaluateRuntimeSpec &runtime, int64_t row_count) {
    int64_t string_workspace = 0;
    for (const auto &transform : runtime.string_transforms) {
        if (transform.transform.max_temporary_payload_bytes < 0) {
            throw InternalException(
                "native stage string transform has a negative temporary payload bound");
        }
        string_workspace = std::max(
            string_workspace,
            transform.transform.max_temporary_payload_bytes);
    }
    for (const auto &string_bool : runtime.string_bools) {
        const auto literal_bytes = NumericCast<int64_t>(
            string_bool.predicate.literal.size());
        const auto byte_index_workspace =
            CheckedNativeStagePayloadMultiply(row_count, 25);
        auto literal_compare_workspace = CheckedNativeStagePayloadMultiply(
            CheckedNativeStagePayloadMultiply(row_count, literal_bytes), 10);
        literal_compare_workspace = CheckedNativeStagePayloadAdd(
            literal_compare_workspace,
            CheckedNativeStagePayloadMultiply(row_count, 18));
        literal_compare_workspace = CheckedNativeStagePayloadAdd(
            literal_compare_workspace,
            CheckedNativeStagePayloadMultiply(literal_bytes, 8));
        string_workspace = std::max(
            string_workspace,
            std::max(byte_index_workspace, literal_compare_workspace));
    }

    vector<NativeSlotId> unique_expression_inputs;
    for (auto slot : runtime.expression_input_slots) {
        if (std::find(unique_expression_inputs.begin(),
                      unique_expression_inputs.end(), slot) ==
            unique_expression_inputs.end()) {
            unique_expression_inputs.push_back(slot);
        }
    }
    int64_t max_expression_instructions = 0;
    for (const auto &output : runtime.expression_outputs) {
        max_expression_instructions = std::max(
            max_expression_instructions, output.instruction_count);
    }
    auto expression_per_row = CheckedNativeStagePayloadAdd(
        NumericCast<int64_t>(unique_expression_inputs.size()), 16);
    expression_per_row = CheckedNativeStagePayloadAdd(
        expression_per_row,
        CheckedNativeStagePayloadMultiply(max_expression_instructions, 9));
    const auto expression_workspace =
        runtime.expression_outputs.empty()
            ? int64_t(0)
            : CheckedNativeStagePayloadMultiply(row_count,
                                                expression_per_row);

    int64_t filter_workspace = 0;
    if (!runtime.filter_clauses.empty()) {
        for (const auto &clause : runtime.filter_clauses) {
            if (clause.kind == TQEX_FILTER_CLAUSE_IN) {
                filter_workspace = std::max(
                    filter_workspace,
                    CheckedNativeStagePayloadAdd(
                        CheckedNativeStagePayloadMultiply(row_count, 16),
                        CheckedNativeStagePayloadMultiply(
                            NumericCast<int64_t>(clause.in_values.size()),
                            8)));
            }
        }
        filter_workspace = std::max(
            filter_workspace,
            CheckedNativeStagePayloadMultiply(
                row_count,
                NumericCast<int64_t>(runtime.filter_clauses.size() + 1)));
    }
    const auto selection_workspace = runtime.intersect_selection
                                         ? CheckedNativeStagePayloadMultiply(
                                               row_count, 2)
                                         : int64_t(0);
    return std::max(
        std::max(string_workspace, expression_workspace),
        std::max(filter_workspace, selection_workspace));
}

int64_t NativeStagePreparedLiteralPayloadUpper(const NativePlan &plan) {
    int64_t bytes = 0;
    for (const auto &runtime : plan.stage_evaluate_runtime_specs) {
        for (const auto &string_bool : runtime.string_bools) {
            bytes = CheckedNativeStagePayloadAdd(
                bytes, NumericCast<int64_t>(
                           string_bool.predicate.literal.size()));
        }
    }
    return bytes;
}

void RequireNativeStageLivePayload(int64_t requested, int64_t budget,
                                   const char *operation) {
    if (requested < 0 || budget <= 0 || requested > budget) {
        throw OutOfMemoryException(
            "native stage %s logical tensor payload requested=%lld budget=%lld (host staging buffers, allocator metadata, and caching reserves excluded)",
            operation, requested, budget);
    }
}

NativeStageGroupedFirstSliceShape NativeStageGroupedShape(
    const NativePlan &plan, const NativeGroupEncodeStageSpec &group_spec,
    const NativeGroupUpdateStageSpec &update_spec) {
    if (RequireNativeStageSlotType(plan, group_spec.group_id_slot)
            .physical_type != NativeStagePhysicalType::INT64) {
        throw InvalidInputException(
            "native stage grouped workspace accounting requires INT64 group ids");
    }
    NativeStageGroupedFirstSliceShape shape;
    for (const auto &aggregate : update_spec.aggregates) {
        if (aggregate.kind == NativeStageAggregateKind::COUNT_STAR ||
            aggregate.kind == NativeStageAggregateKind::COUNT_VALUE) {
            shape.count_specs++;
            continue;
        }
        if (aggregate.kind == NativeStageAggregateKind::COUNT_DISTINCT) {
            const auto physical =
                RequireNativeStageSlotType(plan, aggregate.input_slot)
                    .physical_type;
            if (physical != NativeStagePhysicalType::INT32 &&
                physical != NativeStagePhysicalType::INT64) {
                throw InvalidInputException(
                    "native stage grouped COUNT_DISTINCT requires INT32 or INT64 input");
            }
            shape.distinct_specs++;
            continue;
        }
        if (aggregate.kind == NativeStageAggregateKind::SUM ||
            aggregate.kind == NativeStageAggregateKind::AVG) {
            const auto physical =
                RequireNativeStageSlotType(plan, aggregate.input_slot)
                    .physical_type;
            if (physical != NativeStagePhysicalType::INT32 &&
                physical != NativeStagePhysicalType::INT64) {
                throw InvalidInputException(
                    "native stage grouped integer SUM/AVG requires INT32 or INT64 input");
            }
            shape.integer_sum_specs++;
            continue;
        }
        if (aggregate.kind == NativeStageAggregateKind::MIN ||
            aggregate.kind == NativeStageAggregateKind::MAX) {
            const auto physical =
                RequireNativeStageSlotType(plan, aggregate.input_slot)
                    .physical_type;
            if (physical != NativeStagePhysicalType::INT32 &&
                physical != NativeStagePhysicalType::INT64) {
                throw InvalidInputException(
                    "native stage grouped MIN/MAX requires INT32 or INT64 input");
            }
            shape.integer_minmax_specs++;
            continue;
        }
        throw InvalidInputException(
            "native stage grouped workspace accounting only admits COUNT, COUNT_DISTINCT, integer SUM/AVG, and integer MIN/MAX");
    }
    if (shape.count_specs == 0 && shape.integer_sum_specs == 0 &&
        shape.integer_minmax_specs == 0 && shape.distinct_specs == 0) {
        throw InvalidInputException(
            "native stage grouped workspace accounting requires an aggregate");
    }
    return shape;
}

int64_t NativeStageGroupedOwnedPayloadUpper(
    const NativeStageGroupedFirstSliceShape &shape, int64_t capacity) {
    auto bytes = CheckedNativeStagePayloadMultiply(
        CheckedNativeStagePayloadMultiply(capacity, 8), shape.count_specs);
    bytes = CheckedNativeStagePayloadAdd(
        bytes, CheckedNativeStagePayloadMultiply(
                   CheckedNativeStagePayloadMultiply(capacity, 40),
                   shape.integer_sum_specs));
    bytes = CheckedNativeStagePayloadAdd(
        bytes, CheckedNativeStagePayloadMultiply(
                   CheckedNativeStagePayloadMultiply(capacity, 9),
                   shape.integer_minmax_specs));
    return CheckedNativeStagePayloadAdd(bytes, 4096);
}

int64_t NativeStageGroupedUpdateWorkspaceUpper(
    const NativeStageGroupedFirstSliceShape &shape, int64_t row_count,
    int64_t allocated_capacity) {
    const auto chunk_rows = std::min<int64_t>(row_count, 1LL << 20);
    const auto retained = CheckedNativeStagePayloadMultiply(
        row_count,
        (shape.integer_sum_specs > 0 || shape.integer_minmax_specs > 0)
            ? 10
            : 9);
    int64_t transient = 0;
    if (shape.count_specs > 0) {
        const auto count_left = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadMultiply(chunk_rows, 24),
            CheckedNativeStagePayloadMultiply(allocated_capacity, 17));
        const auto count_right = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadMultiply(chunk_rows, 16),
            CheckedNativeStagePayloadMultiply(allocated_capacity, 25));
        transient = std::max(count_left, count_right);
    }
    if (shape.integer_sum_specs > 0 || shape.integer_minmax_specs > 0) {
        const auto sum_left = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadMultiply(chunk_rows, 69),
            CheckedNativeStagePayloadMultiply(allocated_capacity, 41));
        const auto sum_right = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadMultiply(chunk_rows, 20),
            CheckedNativeStagePayloadMultiply(allocated_capacity, 89));
        transient = std::max(transient, std::max(sum_left, sum_right));
    }
    return CheckedNativeStagePayloadAdd(retained, transient);
}

int64_t NativeStageNextGroupedCapacity(int64_t allocated_capacity,
                                       int64_t required_groups,
                                       int64_t max_groups) {
    if (allocated_capacity < 0 || required_groups < 0 || max_groups < 0 ||
        allocated_capacity > max_groups || required_groups > max_groups) {
        throw InvalidInputException(
            "native stage grouped reserve capacity contract is invalid");
    }
    if (required_groups <= allocated_capacity) {
        return allocated_capacity;
    }
    auto next = std::max<int64_t>(allocated_capacity, 1);
    while (next < required_groups) {
        if (next > max_groups / 2) {
            next = max_groups;
            break;
        }
        next *= 2;
    }
    if (next < required_groups || next > max_groups) {
        throw InvalidInputException(
            "native stage grouped reserve exceeds its maximum capacity");
    }
    return next;
}

int64_t NativeStageGroupedReservePayloadUpper(
    const NativeStageGroupedFirstSliceShape &shape,
    int64_t old_capacity, int64_t new_capacity) {
    auto bytes = NativeStageGroupedOwnedPayloadUpper(shape, new_capacity);
    if (new_capacity > old_capacity) {
        bytes = CheckedNativeStagePayloadAdd(
            bytes, CheckedNativeStagePayloadMultiply(old_capacity, 8));
    }
    return bytes;
}

void AssignNativeStageScanSlots(
    const NativeStageScanRuntimeSpec &runtime,
    const vector<int32_t> &scan_resident_slots,
    NativeStageResidentSlots &stage_slots) {
    if (runtime.output_slots.size() != runtime.output_sources.size()) {
        throw InternalException(
            "native stage scan output/source arity differs");
    }
    for (idx_t index = 0; index < runtime.output_slots.size(); ++index) {
        const auto source = runtime.output_sources[index];
        if (source >= scan_resident_slots.size() ||
            scan_resident_slots[source] < 0) {
            throw InternalException(
                "native stage scan source is not resident");
        }
        stage_slots.Assign(runtime.output_slots[index],
                           scan_resident_slots[source], "scan output");
    }
}

Value NativeStageGroupedResultValue(
    const LogicalType &type,
    const tqex_grouped_aggregate_result &result) {
    if (result.is_null) {
        return Value(type);
    }
    if (type.id() == LogicalTypeId::HUGEINT &&
        result.value_kind == TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128) {
        return Value::HUGEINT(
            hugeint_t(result.int128_upper, result.int128_lower));
    }
    if (type.id() == LogicalTypeId::DECIMAL &&
        type.InternalType() == PhysicalType::INT128 &&
        result.value_kind == TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128) {
        return Value::DECIMAL(
            hugeint_t(result.int128_upper, result.int128_lower),
            DecimalType::GetWidth(type), DecimalType::GetScale(type));
    }
    if (type.id() == LogicalTypeId::BIGINT &&
        result.value_kind == TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64) {
        return Value::BIGINT(result.int64_value);
    }
    throw InternalException(
        "native stage grouped result type is unsupported");
}

Value NativeStageGroupedRatioValue(
    const LogicalType &type,
    const tqex_grouped_aggregate_result &numerator,
    const tqex_grouped_aggregate_result &denominator) {
    if (type.id() != LogicalTypeId::DOUBLE || numerator.is_null ||
        denominator.is_null) {
        return Value(type);
    }
    if (numerator.value_kind !=
            TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128 ||
        denominator.value_kind !=
            TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128) {
        throw InternalException(
            "native stage grouped ratio inputs are not INT128");
    }
    const hugeint_t numerator_value(numerator.int128_upper,
                                    numerator.int128_lower);
    const hugeint_t denominator_value(denominator.int128_upper,
                                      denominator.int128_lower);
    if (denominator_value == hugeint_t(0)) {
        return Value(type);
    }
    long double numerator_raw = 0;
    long double denominator_raw = 0;
    if (!Hugeint::TryCast(numerator_value, numerator_raw) ||
        !Hugeint::TryCast(denominator_value, denominator_raw)) {
        throw InternalException(
            "native stage grouped ratio cannot convert INT128 inputs");
    }
    return Value::DOUBLE(
        static_cast<double>(numerator_raw / denominator_raw));
}

bool NativeStageNeedsChainedExecutor(const NativeStageGraph &graph,
                                     bool prefer_resident_replay) {
    for (const auto &build : graph.HashBuilds()) {
        if (build.join_kind == NativeStageJoinKind::LEFT ||
            build.join_kind == NativeStageJoinKind::ANTI) {
            return true;
        }
    }
    if (prefer_resident_replay) {
        // The single-hash fast path scans its build and probe inputs on every
        // replay. Prefer the chained executor when a resident stage cache is
        // available so an inner-join graph can replay its cached input.
        for (const auto &build : graph.HashBuilds()) {
            if (build.join_kind == NativeStageJoinKind::INNER) {
                return true;
            }
        }
    }
    if (graph.HashBuilds().size() != 1 || graph.GroupEncodes().size() != 1 ||
        graph.FinalOrders().size() != 1) {
        return true;
    }
    if (graph.GroupEncodes()[0].key_slots.size() != 1) {
        return true;
    }
    const auto group_key = graph.GroupEncodes()[0].key_slots[0];
    const auto &order = graph.FinalOrders()[0];
    return order.keys.size() != 1 || order.keys[0].slot != group_key;
}

SourceResultType ExecuteNativeStageGraph(ExecutionContext &context,
                                         DataChunk &chunk,
                                         const NativePlan &plan,
                                         vector<vector<Value>> *materialized_output,
                                         TqexExecutionSourceState *source_state) {
    if (!plan.stage_graph || !plan.aggregate_backend) {
        throw InternalException(
            "native stage execution requires a prepared graph and backend");
    }
    const auto validation = ValidateNativeStageGraph(*plan.stage_graph);
    if (!validation.valid) {
        throw InternalException("native stage graph failed physical validation: %s",
                                validation.error);
    }
    const bool prefer_resident_replay =
        source_state != nullptr &&
        CanUseStageGraphResidentCache(context.client, plan);
    if (NativeStageNeedsChainedExecutor(*plan.stage_graph,
                                        prefer_resident_replay)) {
        NativeStageChainedExecutor executor(context, chunk, plan,
                                            materialized_output,
                                            source_state);
        auto result = executor.Execute();
        if (source_state) {
            source_state->CompleteStageCacheBuild(plan);
        }
        return result;
    }
    return ExecuteNativeStageGraphSingleHash(context, chunk, plan);
}

NativeStageChainedExecutor::NativeStageChainedExecutor(ExecutionContext &context_p, DataChunk &chunk_p,
 const NativePlan &plan_p,
 vector<vector<Value>> *materialized_output_p,
 TqexExecutionSourceState *source_state_p)
 : context(context_p), chunk(chunk_p), plan(plan_p),
 graph(*plan_p.stage_graph),
 materialized_output(materialized_output_p),
 source_state(source_state_p),
 live_budget(NumericCast<int64_t>(
 plan_p.stage_graph->Budget().max_live_resident_bytes)),
 prepared_literals(NativeStagePreparedLiteralPayloadUpper(plan_p)),
 max_morsel_rows(NumericCast<int64_t>(
 plan_p.stage_graph->Budget().max_morsel_rows)) {
    for (const auto &node : graph.Nodes()) {
        if (node.kind == NativeStageKind::HASH_BUILD) {
            const auto &spec = graph.HashBuilds()[node.spec_index];
            HashRuntime runtime;
            runtime.node = &node;
            runtime.spec = &spec;
            if (!hashes.emplace(spec.state_id, std::move(runtime)).second) {
                throw InternalException(
                    "native chained stage hash state is duplicated");
            }
        }
        if (node.kind == NativeStageKind::GLOBAL_AGGREGATE) {
            const auto &spec = graph.GlobalAggregates()[node.spec_index];
            if (spec.state_id == NATIVE_STAGE_INVALID_ID) {
                continue;
            }
            GlobalRuntime runtime;
            runtime.node = &node;
            runtime.spec = &spec;
            runtime.value.scalar_type = TQEX_BATCH_SCALAR_FLOAT64;
            runtime.value.is_null = 1;
            if (!globals.emplace(spec.state_id, std::move(runtime)).second) {
                throw InternalException(
                    "native chained stage global state is duplicated");
            }
        }
    }
}

SourceResultType NativeStageChainedExecutor::Execute() {
    if (Node(graph.Sink()).kind == NativeStageKind::ROW_TOP_N) {
        return ExecuteRowTopN(Node(graph.Sink()));
    }
    if (!graph.GlobalAggregates().empty() &&
        Node(graph.Sink()).kind == NativeStageKind::GLOBAL_AGGREGATE) {
        return ExecuteGlobalAggregate();
    }
    const auto &project_node =
        RequireSingleNativeStageKind(plan, NativeStageKind::FINAL_PROJECT);
    const auto &order_node = RequireNativeStageDataDependency(
        plan, project_node, NativeStageKind::FINAL_ORDER);
    const auto &update_node = RequireNativeStageDataDependency(
        plan, order_node, NativeStageKind::GROUP_UPDATE);
    const auto &update_spec = graph.GroupUpdates()[update_node.spec_index];
    const NativeStageNode *group_node = nullptr;
    for (const auto &candidate : graph.Nodes()) {
        if (candidate.kind == NativeStageKind::GROUP_ENCODE &&
            graph.GroupEncodes()[candidate.spec_index].state_id ==
                update_spec.group_state_id) {
            if (group_node) {
                throw InternalException(
                    "native grouped update state has multiple encoders");
            }
            group_node = &candidate;
        }
    }
    if (!group_node) {
        throw InternalException(
            "native grouped update state has no encoder");
    }
    const auto &group_input =
        RequireNativeStageDataDependency(plan, *group_node);
    const auto &update_input =
        RequireNativeStageDataDependency(plan, update_node);
    const auto &group_spec =
        graph.GroupEncodes()[group_node->spec_index];
    const auto &order_spec = graph.FinalOrders()[order_node.spec_index];
    const auto &project_spec = graph.FinalProjects()[project_node.spec_index];
    const bool propagated_group_id = update_input.id != group_node->id;

    if (!materialized_output &&
        graph.Budget().max_final_rows > STANDARD_VECTOR_SIZE) {
        throw InvalidInputException(
            "native chained stage final output exceeds one DuckDB vector");
    }
    if (!propagated_group_id &&
        group_input.kind == NativeStageKind::GROUP_UPDATE) {
        return ExecuteNestedGroups(
            group_input, *group_node, group_spec, update_node, update_spec,
            order_spec, project_spec);
    }
    bool output_groups_initialized = false;
    tqex_aggregate_state *global_sum = nullptr;
    const NativeGlobalAggregateStageSpec *global_sum_spec = nullptr;
    tqex_aggregate_spec native_global_sum {};
    if (order_spec.having_global_state_id != NATIVE_STAGE_INVALID_ID) {
        for (const auto &candidate : graph.GlobalAggregates()) {
            if (candidate.state_id == order_spec.having_global_state_id) {
                global_sum_spec = &candidate;
                break;
            }
        }
        if (!global_sum_spec ||
            global_sum_spec->kind != NativeStageAggregateKind::SUM) {
            throw InternalException(
                "native dynamic SUM HAVING global state is unavailable");
        }
        native_global_sum.kind = TQEX_AGGREGATE_KIND_SUM;
        native_global_sum.scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
        native_global_sum.input_index = NumericCast<int32_t>(
            global_sum_spec->input_slot);
        global_sum = plan.aggregate_backend->Create({native_global_sum});
    }
    hugeint_t having_threshold;
    const hugeint_t *having_threshold_ptr = nullptr;
    try {
        const auto &stream_input =
            propagated_group_id ? update_input : group_input;
        StreamNode(stream_input, [&](tqex_batch_state *batch,
                                    NativeStageResidentSlots &slots,
                                    int64_t row_count, int64_t,
                                    int64_t live_batches) {
            if (!output_groups_initialized) {
                if (propagated_group_id) {
                    if ((!single_group && !composite_group) ||
                        !grouped_program) {
                        throw InternalException(
                            "native propagated group id arrived before its encoder state");
                    }
                } else {
                    InitializeGroups(group_spec, update_spec,
                                     group_input);
                }
                output_groups_initialized = true;
            }
            UpdateGroups(group_spec, update_spec, batch, slots, row_count,
                         live_batches, !propagated_group_id, true);
            if (global_sum) {
                plan.aggregate_backend->UpdateFromBatch(
                    global_sum, native_global_sum.input_index, batch,
                    slots.Require(global_sum_spec->input_slot,
                                  "dynamic HAVING global SUM input"));
            }
        });
        if (global_sum) {
            const auto results = plan.aggregate_backend->Finalize(global_sum, 1);
            plan.aggregate_backend->Destroy(global_sum);
            global_sum = nullptr;
            if (results.size() != 1 || results[0].is_null ||
                results[0].value_kind != TQEX_AGGREGATE_VALUE_KIND_INT128) {
                throw InternalException(
                    "native dynamic HAVING global SUM result is invalid");
            }
            const auto total = hugeint_t(results[0].int128_upper,
                                         results[0].int128_lower);
            hugeint_t scaled;
            if (!Hugeint::TryMultiply(
                    total, Hugeint::Convert(order_spec.having_numerator),
                    scaled)) {
                throw OutOfRangeException(
                    "native dynamic HAVING rational numerator overflow");
            }
            hugeint_t remainder;
            having_threshold = Hugeint::DivMod(
                scaled, Hugeint::Convert(order_spec.having_denominator),
                remainder);
            if (scaled.upper < 0 && remainder != 0) {
                if (having_threshold.lower == 0) {
                    having_threshold.lower =
                        std::numeric_limits<uint64_t>::max();
                    having_threshold.upper--;
                } else {
                    having_threshold.lower--;
                }
            }
            having_threshold_ptr = &having_threshold;
        }
    } catch (...) {
        if (global_sum) {
            plan.aggregate_backend->Destroy(global_sum);
        }
        throw;
    }
    ReleaseInputHashStates(
        propagated_group_id ? update_input.id : group_input.id);
    if (empty_result || !output_groups_initialized || ActiveGroups() == 0) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }
    FinalizeOutput(group_spec, update_spec, order_spec, project_spec,
                   having_threshold_ptr);
    return SourceResultType::FINISHED;
}

SourceResultType NativeStageChainedExecutor::ExecuteRowTopN(const NativeStageNode &node) {
    const auto &spec = graph.RowTopNs()[node.spec_index];
    const auto &input = RequireNativeStageDataDependency(plan, node);
    uint64_t selected_input_rows = 0;
    StreamNode(input, [&](tqex_batch_state *batch,
                          NativeStageResidentSlots &slots,
                          int64_t, int64_t, int64_t live_batches) {
        if (spec.constant_output_slot != NATIVE_STAGE_INVALID_ID ||
            spec.require_full_window) {
            const auto selected =
                plan.aggregate_backend->ExportBatchSelection(batch);
            selected_input_rows +=
                NumericCast<uint64_t>(selected.size());
            if (selected_input_rows >
                NumericCast<uint64_t>(spec.limit)) {
                throw InvalidInputException(
                    "native ROW_TOP_N full result exceeds the bounded output row cap");
            }
        }
        if (!row_topn_program) {
            vector<tqex_sort_batch_key_spec> keys;
            for (const auto &key : spec.keys) {
                const auto &type = RequireNativeStageSlotType(plan, key.slot);
                const auto scalar = type.physical_type == NativeStagePhysicalType::STRING
                                        ? TQEX_SORT_SCALAR_STRING
                                        : TQEX_SORT_SCALAR_INT64;
                keys.push_back({slots.Require(key.slot, "row Top-N key"), scalar,
                                key.descending ? 1 : 0,
                                key.nulls_first ? 1 : 0});
            }
            vector<tqex_row_topn_column_spec> payloads;
            for (auto payload : spec.payload_slots) {
                const auto &type = RequireNativeStageSlotType(plan, payload);
                payloads.push_back({slots.Require(payload, "row Top-N payload"),
                                    type.physical_type == NativeStagePhysicalType::STRING
                                        ? TQEX_SORT_SCALAR_STRING
                                        : TQEX_SORT_SCALAR_INT64});
            }
            auto external = CheckedNativeStagePayloadAdd(
                CheckedNativeStagePayloadAdd(HashPayload(), GroupPayload()),
                CheckedNativeStagePayloadAdd(GroupedPayload(),
                                             prepared_literals));
            external = CheckedNativeStagePayloadAdd(external, live_batches);
            if (external >= live_budget) {
                RequireLive(live_batches, 1,
                            "row Top-N state admission");
            }
            const auto row_topn_budget = std::min<int64_t>(
                NumericCast<int64_t>(spec.max_live_payload_bytes),
                live_budget - external);
            row_topn_program = plan.aggregate_backend->CreateRowTopN(
                keys, payloads, spec.limit, NumericCast<int64_t>(spec.offset),
                NumericCast<int64_t>(spec.max_input_rows),
                row_topn_budget);
        }
        plan.aggregate_backend->UpdateRowTopN(*row_topn_program, batch);
    });
    ReleaseInputHashStates(input.id);
    if (!row_topn_program) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }
    int64_t row_count = 0;
    auto outputs = plan.aggregate_backend->FinalizeRowTopN(
        *row_topn_program, row_count);
    const bool has_constant_output =
        spec.constant_output_slot != NATIVE_STAGE_INVALID_ID;
    if (row_count < 0 || row_count > STANDARD_VECTOR_SIZE ||
        outputs.size() != spec.payload_slots.size() ||
        chunk.ColumnCount() !=
            outputs.size() + (has_constant_output ? 1 : 0) ||
        plan.types.size() != chunk.ColumnCount()) {
        throw InternalException("native ROW_TOP_N final output is inconsistent");
    }
    chunk.SetCardinality(NumericCast<idx_t>(row_count));
    for (idx_t column = 0; column < outputs.size(); ++column) {
        const auto &output = outputs[column];
        for (idx_t row = 0; row < NumericCast<idx_t>(row_count); ++row) {
            if (!output.validity[row]) {
                chunk.SetValue(column, row, Value(plan.types[column]));
            } else if (output.scalar_type == TQEX_SORT_SCALAR_STRING) {
                const auto start = output.offsets[row];
                const auto end = output.offsets[row + 1];
                chunk.SetValue(column, row,
                               Value(string(reinterpret_cast<const char *>(output.bytes.data() + start),
                                            NumericCast<idx_t>(end - start))));
            } else if (plan.types[column].id() == LogicalTypeId::DECIMAL) {
                chunk.SetValue(column, row,
                               Value::DECIMAL(output.numeric_values[row],
                                              DecimalType::GetWidth(plan.types[column]),
                                              DecimalType::GetScale(plan.types[column])));
            } else {
                chunk.SetValue(column, row,
                               Value::BIGINT(output.numeric_values[row]).DefaultCastAs(plan.types[column]));
            }
        }
    }
    if (has_constant_output) {
        auto lookup = lookup_states.find(
            spec.constant_aggregate_state_id);
        if (lookup == lookup_states.end() ||
            lookup->second.group_state_id !=
                spec.constant_group_state_id ||
            !lookup->second.sum_max_ready ||
            lookup->second.sum_max_result.is_null ||
            lookup->second.sum_max_result.value_kind !=
                TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128 ||
            spec.constant_aggregate_index !=
                lookup->second.sum_max_aggregate_index) {
            throw InternalException(
                "native ROW_TOP_N grouped MAX constant is unavailable");
        }
        const auto constant_column = outputs.size();
        if (node.outputs[constant_column] != spec.constant_output_slot) {
            throw InternalException(
                "native ROW_TOP_N grouped MAX output slot is inconsistent");
        }
        const auto value = NativeStageGroupedResultValue(
            plan.types[constant_column],
            lookup->second.sum_max_result);
        for (idx_t row = 0; row < NumericCast<idx_t>(row_count); ++row) {
            chunk.SetValue(constant_column, row, value);
        }
    }
    return SourceResultType::FINISHED;
}

void NativeStageChainedExecutor::EnsureLookupSumMax(LookupRuntime &runtime,
 uint32_t aggregate_index) {
    if (runtime.sum_max_ready) {
        if (runtime.sum_max_aggregate_index != aggregate_index) {
            throw InvalidInputException(
                "native GROUP_LOOKUP references multiple SUM MAX aggregates");
        }
        return;
    }
    if (!runtime.finalized || !runtime.group || runtime.composite_group ||
        !runtime.aggregates) {
        throw InternalException(
            "native GROUP_LOOKUP SUM MAX requires a finalized grouped state");
    }
    const auto active =
        plan.aggregate_backend->ActiveGroupCount(*runtime.group);
    if (active <= 0) {
        throw InvalidInputException(
            "native GROUP_LOOKUP SUM MAX requires at least one active group");
    }
    tqex_grouped_order_key_spec order {};
    order.aggregate_index = NumericCast<int32_t>(aggregate_index);
    order.descending = 1;
    order.nulls_first = 0;
    const vector<tqex_grouped_order_key_spec> orders {order};
    const auto workspace =
        plan.aggregate_backend->EstimateGroupedOrderedTopNWorkspace(
            *runtime.aggregates, orders, active, 1, 0);
    RequireLive(0, workspace, "GROUP_LOOKUP exact SUM MAX");
    const auto fixed = CheckedNativeStagePayloadAdd(
        CheckedNativeStagePayloadAdd(HashPayload(), GroupPayload()),
        CheckedNativeStagePayloadAdd(GroupedPayload(),
                                     prepared_literals));
    auto selected = plan.aggregate_backend->SelectGroupedOrderedTopN(
        *runtime.aggregates, orders, active, 1, 0,
        live_budget - fixed);
    if (selected.size() != 1) {
        throw InternalException(
            "native GROUP_LOOKUP exact SUM MAX selection is incomplete");
    }
    auto results = plan.aggregate_backend->FinalizeGroupedSelected(
        *runtime.aggregates, selected);
    if (results.size() <= aggregate_index ||
        results[aggregate_index].spec_index !=
            NumericCast<int32_t>(aggregate_index) ||
        results[aggregate_index].group_index != selected[0] ||
        results[aggregate_index].is_null ||
        results[aggregate_index].value_kind !=
            TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128) {
        throw InternalException(
            "native GROUP_LOOKUP exact SUM MAX result is invalid");
    }
    runtime.sum_max_result = results[aggregate_index];
    runtime.sum_max_aggregate_index = aggregate_index;
    if (runtime.sum_max_result.int128_lower == 0 &&
        runtime.sum_max_result.int128_upper ==
            std::numeric_limits<int64_t>::min()) {
        throw OutOfRangeException(
            "native GROUP_LOOKUP SUM MAX cannot form max-1 at INT128_MIN");
    }
    runtime.sum_max_threshold_lower =
        runtime.sum_max_result.int128_lower;
    runtime.sum_max_threshold_upper =
        runtime.sum_max_result.int128_upper;
    if (runtime.sum_max_threshold_lower == 0) {
        runtime.sum_max_threshold_lower =
            std::numeric_limits<uint64_t>::max();
        runtime.sum_max_threshold_upper--;
    } else {
        runtime.sum_max_threshold_lower--;
    }
    runtime.sum_max_ready = true;
}

NativeStageChainedExecutor::LookupRuntime &NativeStageChainedExecutor::EnsureLookupGroupState(
 const NativeGroupLookupStageSpec &lookup) {
    auto found = lookup_states.find(lookup.aggregate_state_id);
    if (found == lookup_states.end()) {
        LookupRuntime runtime;
        runtime.group_state_id = lookup.group_state_id;
        runtime.aggregate_state_id = lookup.aggregate_state_id;
        found = lookup_states.emplace(lookup.aggregate_state_id,
                                      std::move(runtime)).first;
    }
    auto &runtime = found->second;
    if (runtime.group_state_id != lookup.group_state_id ||
        runtime.aggregate_state_id != lookup.aggregate_state_id) {
        throw InvalidInputException(
            "native chained GROUP_LOOKUP state identity is inconsistent");
    }
    if (runtime.finalized) {
        if ((!runtime.group && !runtime.composite_group) ||
            (runtime.group && runtime.composite_group) ||
            !runtime.aggregates) {
            throw InvalidInputException(
                "native chained GROUP_LOOKUP finalized state is incomplete");
        }
        return runtime;
    }
    if (runtime.building) {
        throw InternalException(
            "native chained GROUP_LOOKUP state schedule contains a cycle");
    }
    const NativeStageNode *group_node = nullptr;
    const NativeStageNode *update_node = nullptr;
    for (const auto &node : graph.Nodes()) {
        if (node.kind == NativeStageKind::GROUP_ENCODE &&
            graph.GroupEncodes()[node.spec_index].state_id ==
                lookup.group_state_id) {
            group_node = &node;
        }
        if (node.kind == NativeStageKind::GROUP_UPDATE &&
            graph.GroupUpdates()[node.spec_index].state_id ==
                lookup.aggregate_state_id) {
            update_node = &node;
        }
    }
    if (!group_node || !update_node) {
        throw InternalException(
            "native chained GROUP_LOOKUP blocking state producer is missing");
    }
    const auto &group_spec = graph.GroupEncodes()[group_node->spec_index];
    const auto &update_spec = graph.GroupUpdates()[update_node->spec_index];
    const auto &group_input = RequireNativeStageDataDependency(
        plan, *group_node);
    if (single_group || composite_group || grouped_program) {
        throw InternalException(
            "native chained GROUP_LOOKUP must build before final grouped output state");
    }
    runtime.building = true;
    InitializeGroups(group_spec, update_spec, group_input);
    StreamNode(group_input, [&](tqex_batch_state *batch,
                                NativeStageResidentSlots &slots,
                                int64_t row_count, int64_t,
                                int64_t live_batches) {
        UpdateGroups(group_spec, update_spec, batch, slots, row_count,
                     live_batches);
    });
    if ((!single_group && !composite_group) ||
        (single_group && composite_group) || !grouped_program) {
        throw InternalException(
            "native chained GROUP_LOOKUP requires one finalized grouped key state");
    }
    runtime.group = std::move(single_group);
    runtime.composite_group = std::move(composite_group);
    runtime.aggregates = std::move(grouped_program);
    runtime.shape = grouped_shape;
    composite_key_scalars.clear();
    composite_group_input_payload_upper = 0;
    runtime.building = false;
    runtime.finalized = true;
    return runtime;
}

SourceResultType NativeStageChainedExecutor::ExecuteGlobalAggregate() {
    const auto &node = RequireSingleNativeStageKind(
        plan, NativeStageKind::GLOBAL_AGGREGATE);
    if (graph.Sink() != node.id ||
        node.spec_index >= graph.GlobalAggregates().size()) {
        throw InternalException(
            "native GLOBAL_AGGREGATE is not the declared graph sink");
    }
    const auto &spec = graph.GlobalAggregates()[node.spec_index];
    const auto &input = RequireNativeStageDataDependency(plan, node);
    tqex_aggregate_spec native_spec {};
    native_spec.kind = TQEX_AGGREGATE_KIND_SUM;
    native_spec.scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
    native_spec.input_index = NumericCast<int32_t>(spec.input_slot);
    auto aggregate = plan.aggregate_backend->Create({native_spec});
    try {
        StreamNode(input, [&](tqex_batch_state *batch,
                              NativeStageResidentSlots &slots,
                              int64_t row_count, int64_t, int64_t) {
            (void)row_count;
            plan.aggregate_backend->UpdateFromBatch(
                aggregate, native_spec.input_index, batch,
                slots.Require(spec.input_slot,
                              "global aggregate input"));
        });
        auto results = plan.aggregate_backend->Finalize(aggregate, 1);
        plan.aggregate_backend->Destroy(aggregate);
        aggregate = nullptr;
        if (results.size() != 1 || chunk.ColumnCount() != 1 ||
            plan.types.size() != 1 ||
            plan.types[0].id() != LogicalTypeId::DOUBLE) {
            throw InternalException(
                "native GLOBAL_AGGREGATE final result shape is invalid");
        }
        chunk.SetCardinality(1);
        if (results[0].is_null) {
            chunk.SetValue(0, 0, Value(LogicalType::DOUBLE));
            return SourceResultType::FINISHED;
        }
        if (results[0].value_kind !=
            TQEX_AGGREGATE_VALUE_KIND_INT128) {
            throw InternalException(
                "native GLOBAL_AGGREGATE SUM result is not INT128");
        }
        long double sum = 0;
        if (!Hugeint::TryCast(
                hugeint_t(results[0].int128_upper,
                          results[0].int128_lower),
                sum)) {
            throw InvalidInputException(
                "native GLOBAL_AGGREGATE SUM cannot convert to DOUBLE");
        }
        long double decimal_scale = 1.0L;
        const auto &input_type =
            RequireNativeStageSlotType(plan, spec.input_slot);
        if (input_type.logical_type == NativeStageLogicalType::DECIMAL) {
            for (uint8_t digit = 0; digit < input_type.decimal_scale;
                 ++digit) {
                decimal_scale *= 10.0L;
            }
        }
        chunk.SetValue(
            0, 0,
            Value::DOUBLE(static_cast<double>(
                sum / decimal_scale /
                static_cast<long double>(spec.final_divisor))));
        return SourceResultType::FINISHED;
    } catch (...) {
        if (aggregate) {
            plan.aggregate_backend->Destroy(aggregate);
        }
        throw;
    }
}

SourceResultType NativeStageChainedExecutor::ExecuteNestedGroups(
 const NativeStageNode &inner_update_node,
 const NativeStageNode &outer_group_node,
 const NativeGroupEncodeStageSpec &outer_group_spec,
 const NativeStageNode &outer_update_node,
 const NativeGroupUpdateStageSpec &outer_update_spec,
 const NativeFinalOrderStageSpec &order_spec,
 const NativeFinalProjectStageSpec &project_spec) {
    const auto &inner_group_node = RequireNativeStageDataDependency(
        plan, inner_update_node, NativeStageKind::GROUP_ENCODE);
    const auto &inner_input =
        RequireNativeStageDataDependency(plan, inner_group_node);
    const auto &inner_group_spec =
        graph.GroupEncodes()[inner_group_node.spec_index];
    const auto &inner_update_spec =
        graph.GroupUpdates()[inner_update_node.spec_index];
    if (inner_group_spec.key_slots.size() != 1 ||
        outer_group_spec.key_slots.size() != 1 ||
        outer_group_node.data_dependencies.size() != 1 ||
        outer_group_node.data_dependencies[0] != inner_update_node.id ||
        outer_update_node.data_dependencies.size() != 1 ||
        outer_update_node.data_dependencies[0] != outer_group_node.id) {
        throw InvalidInputException(
            "native nested grouped execution requires two single-key grouped stages in one chain");
    }
    InitializeGroups(inner_group_spec, inner_update_spec, inner_input);
    StreamNode(inner_input, [&](tqex_batch_state *batch,
                                NativeStageResidentSlots &slots,
                                int64_t row_count, int64_t,
                                int64_t live_batches) {
        UpdateGroups(inner_group_spec, inner_update_spec, batch, slots,
                     row_count, live_batches);
    });
    ReleaseInputHashStates(inner_input.id);
    if (empty_result || ActiveGroups() == 0) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }
    FinalizeNestedGroups(
        inner_group_spec, inner_update_spec, outer_group_spec,
        outer_update_spec, order_spec, project_spec);
    return SourceResultType::FINISHED;
}

} // namespace exec_detail
} // namespace tqex
} // namespace duckdb
