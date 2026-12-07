// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_stage_graph.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace duckdb {
namespace tqex {

NativeStageSlotType::NativeStageSlotType(
    NativeStageLogicalType logical_type_p,
    NativeStagePhysicalType physical_type_p, bool nullable_p,
    uint8_t decimal_width_p, uint8_t decimal_scale_p)
    : logical_type(logical_type_p), physical_type(physical_type_p),
      nullable(nullable_p), decimal_width(decimal_width_p),
      decimal_scale(decimal_scale_p) {
}

NativeTypedSlot::NativeTypedSlot(NativeSlotId id_p, NativeStageSlotType type_p)
    : id(id_p), type(std::move(type_p)) {
}

NativeStageNode::NativeStageNode(
    NativeStageId id_p, NativeStageKind kind_p,
    std::vector<NativeStageId> data_dependencies_p,
    std::vector<NativeStateId> state_dependencies_p,
    std::vector<NativeSlotId> inputs_p, std::vector<NativeSlotId> outputs_p,
    uint32_t spec_index_p)
    : id(id_p), kind(kind_p),
      data_dependencies(std::move(data_dependencies_p)),
      state_dependencies(std::move(state_dependencies_p)),
      inputs(std::move(inputs_p)), outputs(std::move(outputs_p)),
      spec_index(spec_index_p) {
}

NativeScanStageSpec::NativeScanStageSpec(
    uint32_t scan_index_p, std::vector<NativeSlotId> output_slots_p,
    uint64_t morsel_rows_p, uint64_t string_bytes_p)
    : scan_index(scan_index_p), output_slots(std::move(output_slots_p)),
      morsel_rows(morsel_rows_p), string_bytes(string_bytes_p) {
}

NativeEvaluateStageSpec::NativeEvaluateStageSpec(
    std::vector<NativeSlotId> input_slots_p,
    std::vector<NativeSlotId> output_slots_p, NativeSlotId predicate_slot_p,
    bool intersect_selection_p, uint32_t instruction_count_p)
    : input_slots(std::move(input_slots_p)),
      output_slots(std::move(output_slots_p)), predicate_slot(predicate_slot_p),
      intersect_selection(intersect_selection_p),
      instruction_count(instruction_count_p) {
}

NativeHashBuildStageSpec::NativeHashBuildStageSpec(
    NativeStateId state_id_p, NativeStageJoinKind join_kind_p,
    bool probe_is_left_p, std::vector<NativeSlotId> key_slots_p,
    std::vector<NativeSlotId> payload_slots_p, uint64_t initial_capacity_p,
    uint64_t max_build_rows_p, NativeJoinKeyLayout key_layout_p,
    int64_t dense_min_key_p, int64_t dense_max_key_p,
    int64_t max_dense_key_range_p)
    : state_id(state_id_p), join_kind(join_kind_p),
      probe_is_left(probe_is_left_p), key_slots(std::move(key_slots_p)),
      payload_slots(std::move(payload_slots_p)),
      initial_capacity(initial_capacity_p), max_build_rows(max_build_rows_p),
      key_layout(key_layout_p), dense_min_key(dense_min_key_p),
      dense_max_key(dense_max_key_p),
      max_dense_key_range(max_dense_key_range_p) {
}

NativeHashProbeStageSpec::NativeHashProbeStageSpec(
    NativeStateId state_id_p, std::vector<NativeSlotId> key_slots_p,
    std::vector<NativeSlotId> probe_payload_slots_p,
    std::vector<NativeSlotId> build_payload_slots_p,
    std::vector<NativeSlotId> output_slots_p,
    NativeHashProbeOutputMode output_mode_p)
    : state_id(state_id_p), key_slots(std::move(key_slots_p)),
      probe_payload_slots(std::move(probe_payload_slots_p)),
      build_payload_slots(std::move(build_payload_slots_p)),
      output_slots(std::move(output_slots_p)), output_mode(output_mode_p) {
}

NativeGroupEncodeStageSpec::NativeGroupEncodeStageSpec(
    NativeStateId state_id_p, std::vector<NativeSlotId> key_slots_p,
    NativeSlotId group_id_slot_p, uint64_t max_groups_p)
    : NativeGroupEncodeStageSpec(
          state_id_p, std::move(key_slots_p), {},
          NativeRepresentativePayloadMode::NONE, group_id_slot_p,
          max_groups_p) {
}

NativeGroupEncodeStageSpec::NativeGroupEncodeStageSpec(
    NativeStateId state_id_p,
    std::vector<NativeSlotId> identity_key_slots_p,
    std::vector<NativeSlotId> representative_payload_slots_p,
    NativeRepresentativePayloadMode representative_mode_p,
    NativeSlotId group_id_slot_p, uint64_t max_groups_p)
    : state_id(state_id_p), key_slots(identity_key_slots_p),
      identity_key_slots(std::move(identity_key_slots_p)),
      representative_payload_slots(
          std::move(representative_payload_slots_p)),
      representative_mode(representative_mode_p),
      group_id_slot(group_id_slot_p), max_groups(max_groups_p) {
}

NativeStageAggregateSpec::NativeStageAggregateSpec(
    NativeStageAggregateKind kind_p, NativeSlotId input_slot_p,
    NativeSlotId output_slot_p)
    : kind(kind_p), input_slot(input_slot_p), output_slot(output_slot_p) {
}

NativeGroupUpdateStageSpec::NativeGroupUpdateStageSpec(
    NativeStateId state_id_p, NativeStateId group_state_id_p,
    NativeSlotId group_id_slot_p,
    std::vector<NativeStageAggregateSpec> aggregates_p,
    uint64_t max_distinct_pairs_p)
    : state_id(state_id_p), group_state_id(group_state_id_p),
      group_id_slot(group_id_slot_p), aggregates(std::move(aggregates_p)),
      max_distinct_pairs(max_distinct_pairs_p) {
}

NativeGroupLookupSumPredicateSpec::NativeGroupLookupSumPredicateSpec(
    uint32_t aggregate_index_p, uint64_t constant_lower_p,
    int64_t constant_upper_p, NativeSlotId output_slot_p)
    : aggregate_index(aggregate_index_p), constant_lower(constant_lower_p),
      constant_upper(constant_upper_p), output_slot(output_slot_p) {
}

NativeGroupLookupSumMaxPredicateSpec::NativeGroupLookupSumMaxPredicateSpec(
    uint32_t aggregate_index_p, NativeSlotId output_slot_p)
    : aggregate_index(aggregate_index_p), output_slot(output_slot_p) {
}

NativeGroupLookupScaledSumPredicateSpec::
NativeGroupLookupScaledSumPredicateSpec(
    uint32_t aggregate_index_p, NativeSlotId probe_slot_p,
    uint64_t probe_multiplier_p, uint64_t sum_multiplier_p,
    NativeSlotId output_slot_p)
    : aggregate_index(aggregate_index_p), probe_slot(probe_slot_p),
      probe_multiplier(probe_multiplier_p),
      sum_multiplier(sum_multiplier_p), output_slot(output_slot_p) {
}

NativeGroupLookupStageSpec::NativeGroupLookupStageSpec(
    NativeStateId group_state_id_p, NativeStateId aggregate_state_id_p,
    NativeSlotId key_slot_p, NativeSlotId group_id_slot_p,
    std::vector<uint32_t> aggregate_indices_p,
    std::vector<NativeSlotId> aggregate_output_slots_p,
    std::vector<NativeGroupLookupSumPredicateSpec> sum_predicates_p,
    bool intersect_selection_p,
    std::vector<NativeGroupLookupSumMaxPredicateSpec> sum_max_predicates_p,
    std::vector<NativeSlotId> composite_key_slots_p,
    std::vector<NativeGroupLookupScaledSumPredicateSpec>
        scaled_sum_predicates_p)
    : group_state_id(group_state_id_p),
      aggregate_state_id(aggregate_state_id_p), key_slot(key_slot_p),
      group_id_slot(group_id_slot_p),
      aggregate_indices(std::move(aggregate_indices_p)),
      aggregate_output_slots(std::move(aggregate_output_slots_p)),
      sum_predicates(std::move(sum_predicates_p)),
      intersect_selection(intersect_selection_p),
      sum_max_predicates(std::move(sum_max_predicates_p)),
      composite_key_slots(std::move(composite_key_slots_p)),
      scaled_sum_predicates(std::move(scaled_sum_predicates_p)) {
}

NativeGlobalAggregateStageSpec::NativeGlobalAggregateStageSpec(
    NativeStageAggregateKind kind_p, NativeSlotId input_slot_p,
    NativeSlotId output_slot_p, double final_divisor_p,
    NativeStateId state_id_p)
    : kind(kind_p), input_slot(input_slot_p), output_slot(output_slot_p),
      final_divisor(final_divisor_p), state_id(state_id_p) {
}

NativeScalarBroadcastStageSpec::NativeScalarBroadcastStageSpec(
    NativeStateId state_id_p, NativeSlotId output_slot_p)
    : state_id(state_id_p), output_slot(output_slot_p) {
}

NativeStageOrderKeySpec::NativeStageOrderKeySpec(NativeSlotId slot_p,
                                                 bool descending_p,
                                                 bool nulls_first_p)
    : slot(slot_p), descending(descending_p), nulls_first(nulls_first_p) {
}

NativeRowTopNStageSpec::NativeRowTopNStageSpec(
    NativeStateId state_id_p, std::vector<NativeStageOrderKeySpec> keys_p,
    std::vector<NativeSlotId> payload_slots_p, int64_t limit_p,
    uint64_t offset_p, uint64_t max_input_rows_p,
    uint64_t max_live_payload_bytes_p,
    NativeStateId constant_group_state_id_p,
    NativeStateId constant_aggregate_state_id_p,
    uint32_t constant_aggregate_index_p,
    NativeSlotId constant_output_slot_p, bool require_full_window_p)
    : state_id(state_id_p), keys(std::move(keys_p)),
      payload_slots(std::move(payload_slots_p)), limit(limit_p),
      offset(offset_p), max_input_rows(max_input_rows_p),
      max_live_payload_bytes(max_live_payload_bytes_p),
      constant_group_state_id(constant_group_state_id_p),
      constant_aggregate_state_id(constant_aggregate_state_id_p),
      constant_aggregate_index(constant_aggregate_index_p),
      constant_output_slot(constant_output_slot_p),
      require_full_window(require_full_window_p) {
}

NativeFinalOrderStageSpec::NativeFinalOrderStageSpec(
    std::vector<NativeStageOrderKeySpec> keys_p,
    NativeSlotId output_group_id_slot_p, int64_t limit_p, uint64_t offset_p,
    bool resident_p, uint32_t having_sum_aggregate_index_p,
    NativeStateId having_global_state_id_p, uint64_t having_numerator_p,
    uint64_t having_denominator_p)
    : keys(std::move(keys_p)), output_group_id_slot(output_group_id_slot_p),
      limit(limit_p), offset(offset_p), resident(resident_p),
      having_sum_aggregate_index(having_sum_aggregate_index_p),
      having_global_state_id(having_global_state_id_p),
      having_numerator(having_numerator_p),
      having_denominator(having_denominator_p) {
}

NativeFinalProjectRatioSpec::NativeFinalProjectRatioSpec(
    uint32_t output_index_p, NativeSlotId numerator_slot_p,
    NativeSlotId denominator_slot_p)
    : output_index(output_index_p), numerator_slot(numerator_slot_p),
      denominator_slot(denominator_slot_p) {
}

NativeFinalProjectStageSpec::NativeFinalProjectStageSpec(
    NativeSlotId selected_group_id_slot_p,
    std::vector<NativeSlotId> input_slots_p,
    std::vector<NativeSlotId> output_slots_p,
    std::vector<NativeFinalProjectRatioSpec> ratios_p)
    : selected_group_id_slot(selected_group_id_slot_p),
      input_slots(std::move(input_slots_p)),
      output_slots(std::move(output_slots_p)),
      ratios(std::move(ratios_p)) {
}

NativeStageGraphBudget::NativeStageGraphBudget(
    uint32_t max_stages_p, uint32_t max_slots_p, uint32_t max_states_p,
    uint64_t max_morsel_rows_p, uint64_t max_string_bytes_p,
    uint64_t max_build_rows_p, uint64_t max_groups_p,
    uint64_t max_final_rows_p, uint64_t max_live_resident_bytes_p)
    : max_stages(max_stages_p), max_slots(max_slots_p),
      max_states(max_states_p), max_morsel_rows(max_morsel_rows_p),
      max_string_bytes(max_string_bytes_p), max_build_rows(max_build_rows_p),
      max_groups(max_groups_p), max_final_rows(max_final_rows_p),
      max_live_resident_bytes(max_live_resident_bytes_p) {
}

NativeStageGraph::NativeStageGraph(
    std::vector<NativeTypedSlot> slots_p,
    std::vector<NativeStageNode> nodes_p,
    std::vector<NativeScanStageSpec> scans_p,
    std::vector<NativeEvaluateStageSpec> evaluations_p,
    std::vector<NativeHashBuildStageSpec> hash_builds_p,
    std::vector<NativeHashProbeStageSpec> hash_probes_p,
    std::vector<NativeGroupEncodeStageSpec> group_encodes_p,
    std::vector<NativeGroupUpdateStageSpec> group_updates_p,
    std::vector<NativeFinalOrderStageSpec> final_orders_p,
    std::vector<NativeFinalProjectStageSpec> final_projects_p,
    NativeStageId sink_p, NativeStageGraphBudget budget_p,
    std::vector<NativeScalarBroadcastStageSpec> scalar_broadcasts_p,
    std::vector<NativeRowTopNStageSpec> row_topns_p)
    : NativeStageGraph(
          std::move(slots_p), std::move(nodes_p), std::move(scans_p),
          std::move(evaluations_p), std::move(hash_builds_p),
          std::move(hash_probes_p), std::move(group_encodes_p),
          std::move(group_updates_p), {}, {}, std::move(final_orders_p),
          std::move(final_projects_p), sink_p, std::move(budget_p),
          std::move(scalar_broadcasts_p), std::move(row_topns_p)) {
}

NativeStageGraph::NativeStageGraph(
    std::vector<NativeTypedSlot> slots_p,
    std::vector<NativeStageNode> nodes_p,
    std::vector<NativeScanStageSpec> scans_p,
    std::vector<NativeEvaluateStageSpec> evaluations_p,
    std::vector<NativeHashBuildStageSpec> hash_builds_p,
    std::vector<NativeHashProbeStageSpec> hash_probes_p,
    std::vector<NativeGroupEncodeStageSpec> group_encodes_p,
    std::vector<NativeGroupUpdateStageSpec> group_updates_p,
    std::vector<NativeGroupLookupStageSpec> group_lookups_p,
    std::vector<NativeGlobalAggregateStageSpec> global_aggregates_p,
    std::vector<NativeFinalOrderStageSpec> final_orders_p,
    std::vector<NativeFinalProjectStageSpec> final_projects_p,
    NativeStageId sink_p, NativeStageGraphBudget budget_p,
    std::vector<NativeScalarBroadcastStageSpec> scalar_broadcasts_p,
    std::vector<NativeRowTopNStageSpec> row_topns_p)
    : slots(std::move(slots_p)), nodes(std::move(nodes_p)),
      scans(std::move(scans_p)), evaluations(std::move(evaluations_p)),
      hash_builds(std::move(hash_builds_p)),
      hash_probes(std::move(hash_probes_p)),
      group_encodes(std::move(group_encodes_p)),
      group_updates(std::move(group_updates_p)),
      group_lookups(std::move(group_lookups_p)),
      global_aggregates(std::move(global_aggregates_p)),
      scalar_broadcasts(std::move(scalar_broadcasts_p)),
      row_topns(std::move(row_topns_p)),
      final_orders(std::move(final_orders_p)),
      final_projects(std::move(final_projects_p)), sink(sink_p),
      budget(std::move(budget_p)) {
}

const std::vector<NativeTypedSlot> &NativeStageGraph::Slots() const { return slots; }
const std::vector<NativeStageNode> &NativeStageGraph::Nodes() const { return nodes; }
const std::vector<NativeScanStageSpec> &NativeStageGraph::Scans() const { return scans; }
const std::vector<NativeEvaluateStageSpec> &NativeStageGraph::Evaluations() const { return evaluations; }
const std::vector<NativeHashBuildStageSpec> &NativeStageGraph::HashBuilds() const { return hash_builds; }
const std::vector<NativeHashProbeStageSpec> &NativeStageGraph::HashProbes() const { return hash_probes; }
const std::vector<NativeGroupEncodeStageSpec> &NativeStageGraph::GroupEncodes() const { return group_encodes; }
const std::vector<NativeGroupUpdateStageSpec> &NativeStageGraph::GroupUpdates() const { return group_updates; }
const std::vector<NativeGroupLookupStageSpec> &NativeStageGraph::GroupLookups() const { return group_lookups; }
const std::vector<NativeGlobalAggregateStageSpec> &NativeStageGraph::GlobalAggregates() const { return global_aggregates; }
const std::vector<NativeScalarBroadcastStageSpec> &NativeStageGraph::ScalarBroadcasts() const { return scalar_broadcasts; }
const std::vector<NativeRowTopNStageSpec> &NativeStageGraph::RowTopNs() const { return row_topns; }
const std::vector<NativeFinalOrderStageSpec> &NativeStageGraph::FinalOrders() const { return final_orders; }
const std::vector<NativeFinalProjectStageSpec> &NativeStageGraph::FinalProjects() const { return final_projects; }
NativeStageId NativeStageGraph::Sink() const { return sink; }
const NativeStageGraphBudget &NativeStageGraph::Budget() const { return budget; }

NativeStageGraphValidationResult::NativeStageGraphValidationResult(
    bool valid_p, std::string error_p, NativeStageId stage_id_p)
    : valid(valid_p), error(std::move(error_p)), stage_id(stage_id_p) {
}

namespace {

constexpr uint32_t ABSOLUTE_MAX_STAGES = 64;
constexpr uint32_t ABSOLUTE_MAX_SLOTS = 256;
constexpr uint32_t ABSOLUTE_MAX_STATES = 32;
constexpr uint64_t ABSOLUTE_MAX_MORSEL_ROWS = 16ULL * 1024ULL * 1024ULL;
constexpr uint64_t ABSOLUTE_MAX_STRING_BYTES = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t ABSOLUTE_MAX_BUILD_ROWS = 32ULL * 1024ULL * 1024ULL;
constexpr uint64_t ABSOLUTE_MAX_GROUPS = 16ULL * 1024ULL * 1024ULL;
// Physical sources return one DuckDB vector per one-shot stage graph.
constexpr uint64_t ABSOLUTE_MAX_FINAL_ROWS = 65536;
constexpr uint64_t ABSOLUTE_MAX_LIVE_BYTES = 20ULL * 1024ULL * 1024ULL * 1024ULL;

NativeStageGraphValidationResult Invalid(const std::string &message,
                                         NativeStageId stage_id = NATIVE_STAGE_INVALID_ID) {
    return NativeStageGraphValidationResult(false, message, stage_id);
}

bool DenseInclusiveRangeFitsCap(int64_t minimum, int64_t maximum,
                                int64_t cap) {
    if (maximum < minimum || cap <= 0) {
        return false;
    }
    const auto distance = static_cast<uint64_t>(maximum) -
                          static_cast<uint64_t>(minimum);
    if (distance == std::numeric_limits<uint64_t>::max()) {
        return false;
    }
    return distance + 1 <= static_cast<uint64_t>(cap);
}

bool SameType(const NativeStageSlotType &left, const NativeStageSlotType &right) {
    return left.logical_type == right.logical_type &&
           left.physical_type == right.physical_type &&
           left.nullable == right.nullable &&
           left.decimal_width == right.decimal_width &&
           left.decimal_scale == right.decimal_scale;
}

bool SameValueType(const NativeStageSlotType &left,
                   const NativeStageSlotType &right) {
    return left.logical_type == right.logical_type &&
           left.physical_type == right.physical_type &&
           left.decimal_width == right.decimal_width &&
           left.decimal_scale == right.decimal_scale;
}

bool ValidType(const NativeStageSlotType &type) {
    if (type.logical_type != NativeStageLogicalType::DECIMAL &&
        (type.decimal_width != 0 || type.decimal_scale != 0)) {
        return false;
    }
    switch (type.logical_type) {
    case NativeStageLogicalType::BOOLEAN:
        return type.physical_type == NativeStagePhysicalType::BOOL;
    case NativeStageLogicalType::INTEGER:
    case NativeStageLogicalType::DATE:
        return type.physical_type == NativeStagePhysicalType::INT32;
    case NativeStageLogicalType::BIGINT:
    case NativeStageLogicalType::TIMESTAMP:
        return type.physical_type == NativeStagePhysicalType::INT64;
    case NativeStageLogicalType::HUGEINT:
        return type.physical_type == NativeStagePhysicalType::INT128_RESULT;
    case NativeStageLogicalType::FLOAT:
        return type.physical_type == NativeStagePhysicalType::FLOAT32;
    case NativeStageLogicalType::DOUBLE:
        return type.physical_type == NativeStagePhysicalType::FLOAT64;
    case NativeStageLogicalType::VARCHAR:
        return type.physical_type == NativeStagePhysicalType::STRING;
    case NativeStageLogicalType::DECIMAL:
        return type.decimal_width > 0 && type.decimal_width <= 38 &&
               type.decimal_scale <= type.decimal_width &&
               ((type.physical_type == NativeStagePhysicalType::INT64 &&
                 type.decimal_width <= 18) ||
                (type.physical_type == NativeStagePhysicalType::INT128_RESULT &&
                 type.decimal_width > 18));
    }
    return false;
}

template <class T>
bool Contains(const std::vector<T> &values, const T &value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

template <class T>
bool Unique(const std::vector<T> &values) {
    std::unordered_set<T> seen;
    for (const auto &value : values) {
        if (!seen.insert(value).second) {
            return false;
        }
    }
    return true;
}

} // namespace

uint64_t NativeStageNextMorselSliceRows(uint64_t input_rows_remaining,
                                        uint64_t current_morsel_rows,
                                        uint64_t max_morsel_rows) {
    if (input_rows_remaining == 0 || max_morsel_rows == 0 ||
        current_morsel_rows >= max_morsel_rows) {
        return 0;
    }
    return std::min(input_rows_remaining,
                    max_morsel_rows - current_morsel_rows);
}

NativeStageGraphValidationResult ValidateNativeStageGraph(
    const NativeStageGraph &graph) {
    const auto &budget = graph.Budget();
    if (budget.max_stages == 0 || budget.max_stages > ABSOLUTE_MAX_STAGES ||
        budget.max_slots == 0 || budget.max_slots > ABSOLUTE_MAX_SLOTS ||
        budget.max_states == 0 || budget.max_states > ABSOLUTE_MAX_STATES ||
        budget.max_morsel_rows == 0 ||
        budget.max_morsel_rows > ABSOLUTE_MAX_MORSEL_ROWS ||
        budget.max_string_bytes == 0 ||
        budget.max_string_bytes > ABSOLUTE_MAX_STRING_BYTES ||
        budget.max_build_rows == 0 ||
        budget.max_build_rows > ABSOLUTE_MAX_BUILD_ROWS ||
        budget.max_groups == 0 || budget.max_groups > ABSOLUTE_MAX_GROUPS ||
        budget.max_final_rows == 0 ||
        budget.max_final_rows > ABSOLUTE_MAX_FINAL_ROWS ||
        budget.max_live_resident_bytes == 0 ||
        budget.max_live_resident_bytes > ABSOLUTE_MAX_LIVE_BYTES) {
        return Invalid("stage graph resource budget exceeds the first-slice safety envelope");
    }
    if (budget.max_live_resident_bytes < budget.max_string_bytes ||
        budget.max_morsel_rows >
            budget.max_live_resident_bytes / sizeof(int64_t)) {
        return Invalid(
            "stage graph live resident budget cannot hold one bounded morsel");
    }
    if (graph.Nodes().empty() || graph.Nodes().size() > budget.max_stages ||
        graph.Slots().empty() || graph.Slots().size() > budget.max_slots) {
        return Invalid("stage graph node or slot count violates its resource budget");
    }

    std::unordered_map<NativeStageId, size_t> stage_indices;
    for (size_t index = 0; index < graph.Nodes().size(); ++index) {
        if (graph.Nodes()[index].id == NATIVE_STAGE_INVALID_ID) {
            return Invalid("stage graph declared stage ids must not use the invalid sentinel");
        }
        if (!stage_indices.emplace(graph.Nodes()[index].id, index).second) {
            return Invalid("stage graph contains a duplicate stage id",
                           graph.Nodes()[index].id);
        }
    }
    if (graph.Sink() == NATIVE_STAGE_INVALID_ID ||
        stage_indices.find(graph.Sink()) == stage_indices.end()) {
        return Invalid("stage graph sink id does not name a stage");
    }

    std::unordered_map<NativeSlotId, const NativeTypedSlot *> slots;
    for (const auto &slot : graph.Slots()) {
        if (slot.id == NATIVE_STAGE_INVALID_ID) {
            return Invalid("stage graph declared slot ids must not use the invalid sentinel");
        }
        if (slot.id >= budget.max_slots) {
            return Invalid("stage graph declared slot id exceeds max_slots");
        }
        if (!ValidType(slot.type)) {
            return Invalid("stage graph slot has an invalid logical/physical type contract");
        }
        if (!slots.emplace(slot.id, &slot).second) {
            return Invalid("stage graph contains a duplicate slot id");
        }
    }

    std::unordered_map<NativeSlotId, NativeStageId> slot_producers;
    std::unordered_map<NativeStateId, NativeStageId> state_producers;
    std::unordered_map<NativeStateId, const NativeHashBuildStageSpec *> join_states;
    std::unordered_map<NativeStateId, const NativeGroupEncodeStageSpec *> group_states;
    std::unordered_map<NativeStateId, const NativeGroupUpdateStageSpec *> aggregate_states;
    std::unordered_map<NativeStateId, const NativeGlobalAggregateStageSpec *>
        global_states;
    std::unordered_map<NativeStateId, uint32_t> hash_probe_consumers;
    std::vector<uint32_t> spec_uses_scan(graph.Scans().size(), 0);
    std::vector<uint32_t> spec_uses_evaluate(graph.Evaluations().size(), 0);
    std::vector<uint32_t> spec_uses_build(graph.HashBuilds().size(), 0);
    std::vector<uint32_t> spec_uses_probe(graph.HashProbes().size(), 0);
    std::vector<uint32_t> spec_uses_encode(graph.GroupEncodes().size(), 0);
    std::vector<uint32_t> spec_uses_update(graph.GroupUpdates().size(), 0);
    std::vector<uint32_t> spec_uses_lookup(graph.GroupLookups().size(), 0);
    std::vector<uint32_t> spec_uses_global(graph.GlobalAggregates().size(), 0);
    std::vector<uint32_t> spec_uses_scalar(graph.ScalarBroadcasts().size(), 0);
    std::vector<uint32_t> spec_uses_row_topn(graph.RowTopNs().size(), 0);
    std::vector<uint32_t> spec_uses_order(graph.FinalOrders().size(), 0);
    std::vector<uint32_t> spec_uses_project(graph.FinalProjects().size(), 0);

    for (const auto &node : graph.Nodes()) {
        if (!Unique(node.data_dependencies) || !Unique(node.state_dependencies) ||
            !Unique(node.inputs) || !Unique(node.outputs)) {
            return Invalid("stage graph node contains duplicate dependencies or slots", node.id);
        }
        if (Contains(node.data_dependencies,
                     static_cast<NativeStageId>(NATIVE_STAGE_INVALID_ID)) ||
            Contains(node.state_dependencies,
                     static_cast<NativeStateId>(NATIVE_STAGE_INVALID_ID)) ||
            Contains(node.inputs,
                     static_cast<NativeSlotId>(NATIVE_STAGE_INVALID_ID)) ||
            Contains(node.outputs,
                     static_cast<NativeSlotId>(NATIVE_STAGE_INVALID_ID))) {
            return Invalid(
                "stage graph dependency and data slot ids must not use the invalid sentinel",
                node.id);
        }
        for (auto output : node.outputs) {
            if (slots.find(output) == slots.end()) {
                return Invalid("stage graph output references an undeclared slot", node.id);
            }
            if (!slot_producers.emplace(output, node.id).second) {
                return Invalid("stage graph slot has multiple producers", node.id);
            }
        }
        switch (node.kind) {
        case NativeStageKind::SCAN:
            if (node.spec_index >= graph.Scans().size()) return Invalid("SCAN spec index is out of range", node.id);
            spec_uses_scan[node.spec_index]++;
            break;
        case NativeStageKind::EVALUATE:
            if (node.spec_index >= graph.Evaluations().size()) return Invalid("EVALUATE spec index is out of range", node.id);
            spec_uses_evaluate[node.spec_index]++;
            break;
        case NativeStageKind::HASH_BUILD:
            if (node.spec_index >= graph.HashBuilds().size()) return Invalid("HASH_BUILD spec index is out of range", node.id);
            spec_uses_build[node.spec_index]++;
            if (graph.HashBuilds()[node.spec_index].state_id ==
                NATIVE_STAGE_INVALID_ID)
                return Invalid("stage graph declared state ids must not use the invalid sentinel",
                               node.id);
            if (!state_producers.emplace(graph.HashBuilds()[node.spec_index].state_id, node.id).second)
                return Invalid("stage graph state has multiple producers", node.id);
            join_states.emplace(graph.HashBuilds()[node.spec_index].state_id, &graph.HashBuilds()[node.spec_index]);
            break;
        case NativeStageKind::HASH_PROBE:
            if (node.spec_index >= graph.HashProbes().size()) return Invalid("HASH_PROBE spec index is out of range", node.id);
            spec_uses_probe[node.spec_index]++;
            hash_probe_consumers[graph.HashProbes()[node.spec_index].state_id]++;
            break;
        case NativeStageKind::GROUP_ENCODE:
            if (node.spec_index >= graph.GroupEncodes().size()) return Invalid("GROUP_ENCODE spec index is out of range", node.id);
            spec_uses_encode[node.spec_index]++;
            if (graph.GroupEncodes()[node.spec_index].state_id ==
                NATIVE_STAGE_INVALID_ID)
                return Invalid("stage graph declared state ids must not use the invalid sentinel",
                               node.id);
            if (!state_producers.emplace(graph.GroupEncodes()[node.spec_index].state_id, node.id).second)
                return Invalid("stage graph state has multiple producers", node.id);
            group_states.emplace(graph.GroupEncodes()[node.spec_index].state_id, &graph.GroupEncodes()[node.spec_index]);
            break;
        case NativeStageKind::GROUP_UPDATE:
            if (node.spec_index >= graph.GroupUpdates().size()) return Invalid("GROUP_UPDATE spec index is out of range", node.id);
            spec_uses_update[node.spec_index]++;
            if (graph.GroupUpdates()[node.spec_index].state_id ==
                    NATIVE_STAGE_INVALID_ID ||
                graph.GroupUpdates()[node.spec_index].group_state_id ==
                    NATIVE_STAGE_INVALID_ID)
                return Invalid("stage graph declared state ids must not use the invalid sentinel",
                               node.id);
            if (!state_producers.emplace(graph.GroupUpdates()[node.spec_index].state_id, node.id).second)
                return Invalid("stage graph state has multiple producers", node.id);
            aggregate_states.emplace(graph.GroupUpdates()[node.spec_index].state_id, &graph.GroupUpdates()[node.spec_index]);
            break;
        case NativeStageKind::GROUP_LOOKUP:
            if (node.spec_index >= graph.GroupLookups().size()) return Invalid("GROUP_LOOKUP spec index is out of range", node.id);
            spec_uses_lookup[node.spec_index]++;
            break;
        case NativeStageKind::GLOBAL_AGGREGATE:
            if (node.spec_index >= graph.GlobalAggregates().size()) return Invalid("GLOBAL_AGGREGATE spec index is out of range", node.id);
            spec_uses_global[node.spec_index]++;
            if (graph.GlobalAggregates()[node.spec_index].state_id !=
                NATIVE_STAGE_INVALID_ID) {
                if (!state_producers
                         .emplace(graph.GlobalAggregates()[node.spec_index]
                                      .state_id,
                                  node.id)
                         .second) {
                    return Invalid("stage graph state has multiple producers",
                                   node.id);
                }
                global_states.emplace(
                    graph.GlobalAggregates()[node.spec_index].state_id,
                    &graph.GlobalAggregates()[node.spec_index]);
            }
            break;
        case NativeStageKind::SCALAR_BROADCAST:
            if (node.spec_index >= graph.ScalarBroadcasts().size()) return Invalid("SCALAR_BROADCAST spec index is out of range", node.id);
            spec_uses_scalar[node.spec_index]++;
            break;
        case NativeStageKind::ROW_TOP_N:
            if (node.spec_index >= graph.RowTopNs().size()) return Invalid("ROW_TOP_N spec index is out of range", node.id);
            spec_uses_row_topn[node.spec_index]++;
            if (graph.RowTopNs()[node.spec_index].state_id == NATIVE_STAGE_INVALID_ID ||
                !state_producers.emplace(graph.RowTopNs()[node.spec_index].state_id, node.id).second)
                return Invalid("ROW_TOP_N state id is invalid or duplicated", node.id);
            break;
        case NativeStageKind::FINAL_ORDER:
            if (node.spec_index >= graph.FinalOrders().size()) return Invalid("FINAL_ORDER spec index is out of range", node.id);
            spec_uses_order[node.spec_index]++;
            break;
        case NativeStageKind::FINAL_PROJECT:
            if (node.spec_index >= graph.FinalProjects().size()) return Invalid("FINAL_PROJECT spec index is out of range", node.id);
            spec_uses_project[node.spec_index]++;
            break;
        }
    }
    if (state_producers.size() > budget.max_states) {
        return Invalid("stage graph state count violates its resource budget");
    }

    auto exactly_once = [](const std::vector<uint32_t> &uses) {
        return std::find_if(uses.begin(), uses.end(), [](uint32_t count) { return count != 1; }) == uses.end();
    };
    if (!exactly_once(spec_uses_scan) || !exactly_once(spec_uses_evaluate) ||
        !exactly_once(spec_uses_build) || !exactly_once(spec_uses_probe) ||
        !exactly_once(spec_uses_encode) || !exactly_once(spec_uses_update) ||
        !exactly_once(spec_uses_lookup) || !exactly_once(spec_uses_global) ||
        !exactly_once(spec_uses_scalar) || !exactly_once(spec_uses_row_topn) ||
        !exactly_once(spec_uses_order) || !exactly_once(spec_uses_project)) {
        return Invalid("every kind-specific stage spec must be referenced exactly once");
    }
    for (const auto &state : join_states) {
        auto consumers = hash_probe_consumers.find(state.first);
        if (consumers == hash_probe_consumers.end() || consumers->second != 1) {
            return Invalid(
                "each blocking hash state must feed exactly one probe stage");
        }
    }

    std::vector<std::vector<size_t>> parents(graph.Nodes().size());
    std::vector<std::vector<size_t>> data_parents(graph.Nodes().size());
    std::vector<uint32_t> outgoing(graph.Nodes().size(), 0);
    std::vector<uint32_t> data_consumers(graph.Nodes().size(), 0);
    for (size_t index = 0; index < graph.Nodes().size(); ++index) {
        const auto &node = graph.Nodes()[index];
        for (auto dependency : node.data_dependencies) {
            auto found = stage_indices.find(dependency);
            if (found == stage_indices.end() || found->second >= index) {
                return Invalid("stage graph data dependencies are not an acyclic topological prefix", node.id);
            }
            parents[index].push_back(found->second);
            data_parents[index].push_back(found->second);
            outgoing[found->second]++;
            data_consumers[found->second]++;
        }
        for (auto state : node.state_dependencies) {
            auto producer = state_producers.find(state);
            if (producer == state_producers.end()) {
                return Invalid("stage graph references an unknown state", node.id);
            }
            auto producer_index = stage_indices.at(producer->second);
            if (producer_index >= index) {
                return Invalid("stage graph state dependencies are not an acyclic topological prefix", node.id);
            }
            parents[index].push_back(producer_index);
            outgoing[producer_index]++;
        }
    }
    for (size_t producer = 0; producer < data_consumers.size(); ++producer) {
        if (data_consumers[producer] <= 1) {
            continue;
        }
        std::vector<const NativeStageNode *> consumers;
        for (const auto &candidate : graph.Nodes()) {
            if (Contains(candidate.data_dependencies,
                         graph.Nodes()[producer].id)) {
                consumers.push_back(&candidate);
            }
        }
        const NativeStageNode *group = nullptr;
        const NativeStageNode *global = nullptr;
        for (const auto *consumer : consumers) {
            if (consumer->kind == NativeStageKind::GROUP_ENCODE) {
                group = consumer;
            } else if (consumer->kind ==
                       NativeStageKind::GLOBAL_AGGREGATE) {
                global = consumer;
            }
        }
        const bool exact_dual_sum =
            consumers.size() == 2 && group && global &&
            graph.GlobalAggregates()[global->spec_index].kind ==
                NativeStageAggregateKind::SUM &&
            graph.GlobalAggregates()[global->spec_index].state_id !=
                NATIVE_STAGE_INVALID_ID;
        if (!exact_dual_sum) {
            return Invalid("first-slice stage graph forbids data fan-out",
                           graph.Nodes()[producer].id);
        }
    }
    size_t sink_count = 0;
    NativeStageId discovered_sink = NATIVE_STAGE_INVALID_ID;
    for (size_t index = 0; index < outgoing.size(); ++index) {
        if (outgoing[index] == 0) {
            sink_count++;
            discovered_sink = graph.Nodes()[index].id;
        }
    }
    const auto sink_kind = graph.Nodes()[stage_indices.at(graph.Sink())].kind;
    if (sink_count != 1 || discovered_sink != graph.Sink() ||
        (sink_kind != NativeStageKind::FINAL_PROJECT &&
         sink_kind != NativeStageKind::GLOBAL_AGGREGATE &&
         sink_kind != NativeStageKind::ROW_TOP_N)) {
        return Invalid(
            "stage graph must have one declared FINAL_PROJECT, GLOBAL_AGGREGATE, or ROW_TOP_N sink");
    }

    std::vector<uint8_t> reaches_sink(graph.Nodes().size(), 0);
    std::function<void(size_t)> visit_parents = [&](size_t index) {
        if (reaches_sink[index]) return;
        reaches_sink[index] = 1;
        for (auto parent : parents[index]) visit_parents(parent);
    };
    visit_parents(stage_indices.at(graph.Sink()));
    if (std::find(reaches_sink.begin(), reaches_sink.end(), 0) != reaches_sink.end()) {
        return Invalid("every stage must contribute to the declared sink");
    }

    std::function<bool(size_t, size_t)> is_data_ancestor = [&](size_t ancestor, size_t child) {
        if (ancestor == child) return true;
        for (auto parent : data_parents[child]) {
            if (is_data_ancestor(ancestor, parent)) return true;
        }
        return false;
    };
    std::function<bool(size_t, size_t)> is_ancestor =
        [&](size_t ancestor, size_t child) {
            if (ancestor == child) return true;
            for (auto parent : parents[child]) {
                if (is_ancestor(ancestor, parent)) return true;
            }
            return false;
        };
    for (size_t index = 0; index < graph.Nodes().size(); ++index) {
        const auto &node = graph.Nodes()[index];
        for (auto input : node.inputs) {
            auto slot = slots.find(input);
            auto producer = slot_producers.find(input);
            if (slot == slots.end() || producer == slot_producers.end()) {
                return Invalid("stage graph input has no declared typed producer", node.id);
            }
            const auto producer_index = stage_indices.at(producer->second);
            const bool grouped_final_input =
                node.kind == NativeStageKind::FINAL_PROJECT &&
                std::find_if(
                    graph.GroupEncodes().begin(),
                    graph.GroupEncodes().end(),
                    [&](const NativeGroupEncodeStageSpec &group) {
                        return Contains(group.identity_key_slots, input) ||
                               Contains(group.representative_payload_slots,
                                        input);
                    }) != graph.GroupEncodes().end() &&
                is_ancestor(producer_index, index);
            if (producer_index == index ||
                (!is_data_ancestor(producer_index, index) &&
                 !grouped_final_input)) {
                return Invalid("stage graph slot producer does not dominate its consumer", node.id);
            }
            if (slot->second->type.physical_type ==
                    NativeStagePhysicalType::INT128_RESULT &&
                node.kind != NativeStageKind::FINAL_ORDER &&
                node.kind != NativeStageKind::FINAL_PROJECT) {
                return Invalid(
                    "INT128 result-only slots may only be consumed by FINAL_ORDER or FINAL_PROJECT",
                    node.id);
            }
        }
        for (auto output : node.outputs) {
            if (slots.at(output)->type.physical_type ==
                    NativeStagePhysicalType::INT128_RESULT &&
                node.kind != NativeStageKind::GROUP_UPDATE &&
                node.kind != NativeStageKind::GLOBAL_AGGREGATE &&
                node.kind != NativeStageKind::ROW_TOP_N &&
                node.kind != NativeStageKind::FINAL_PROJECT) {
                return Invalid(
                    "INT128 result-only slots may only be produced by GROUP_UPDATE, GLOBAL_AGGREGATE, ROW_TOP_N, or FINAL_PROJECT",
                    node.id);
            }
        }
    }

    std::vector<int8_t> streamable(graph.Nodes().size(), -1);
    std::function<bool(size_t)> is_streamable = [&](size_t index) {
        if (streamable[index] >= 0) {
            return streamable[index] != 0;
        }
        const auto kind = graph.Nodes()[index].kind;
        if (kind == NativeStageKind::SCAN) {
            streamable[index] = 1;
            return true;
        }
        if (kind != NativeStageKind::EVALUATE &&
            kind != NativeStageKind::HASH_PROBE &&
            kind != NativeStageKind::GROUP_ENCODE &&
            kind != NativeStageKind::GROUP_LOOKUP &&
            kind != NativeStageKind::SCALAR_BROADCAST) {
            streamable[index] = 0;
            return false;
        }
        const auto result = data_parents[index].size() == 1 &&
                            is_streamable(data_parents[index][0]);
        streamable[index] = result ? 1 : 0;
        return result;
    };
    for (size_t index = 0; index < graph.Nodes().size(); ++index) {
        const auto kind = graph.Nodes()[index].kind;
        if (kind != NativeStageKind::HASH_BUILD &&
            kind != NativeStageKind::GROUP_ENCODE) {
            continue;
        }
        bool bounded_nested_group_input = false;
        if (kind == NativeStageKind::GROUP_ENCODE &&
            data_parents[index].size() == 1) {
            const auto update_index = data_parents[index][0];
            const auto &update_node = graph.Nodes()[update_index];
            if (update_node.kind == NativeStageKind::GROUP_UPDATE &&
                data_parents[update_index].size() == 1) {
                const auto inner_group_index = data_parents[update_index][0];
                const auto &inner_group_node =
                    graph.Nodes()[inner_group_index];
                if (inner_group_node.kind == NativeStageKind::GROUP_ENCODE &&
                    data_parents[inner_group_index].size() == 1 &&
                    graph.Nodes()[data_parents[inner_group_index][0]].kind !=
                        NativeStageKind::GROUP_UPDATE) {
                    bounded_nested_group_input = true;
                    for (auto input : graph.Nodes()[index].inputs) {
                        const auto slot = slots.find(input);
                        if (!Contains(update_node.outputs, input) ||
                            slot == slots.end() ||
                            (slot->second->type.physical_type !=
                                 NativeStagePhysicalType::INT32 &&
                             slot->second->type.physical_type !=
                                 NativeStagePhysicalType::INT64)) {
                            bounded_nested_group_input = false;
                            break;
                        }
                    }
                }
            }
        }
        if (data_parents[index].size() != 1 ||
            (!is_streamable(data_parents[index][0]) &&
             !bounded_nested_group_input)) {
            return Invalid(
                "blocking HASH_BUILD/GROUP_ENCODE input must be a streaming chain or one bounded numeric GROUP_UPDATE materialization",
                graph.Nodes()[index].id);
        }
    }

    for (const auto &node : graph.Nodes()) {
        switch (node.kind) {
        case NativeStageKind::SCAN: {
            const auto &spec = graph.Scans()[node.spec_index];
            if (!node.data_dependencies.empty() || !node.state_dependencies.empty() ||
                !node.inputs.empty() || node.outputs.empty() || spec.output_slots != node.outputs ||
                spec.morsel_rows == 0 || spec.morsel_rows > budget.max_morsel_rows ||
                spec.string_bytes == 0 || spec.string_bytes > budget.max_string_bytes) {
                return Invalid("SCAN stage violates its first-slice contract", node.id);
            }
            break;
        }
        case NativeStageKind::EVALUATE: {
            const auto &spec = graph.Evaluations()[node.spec_index];
            if (node.data_dependencies.size() != 1 || !node.state_dependencies.empty() ||
                spec.input_slots != node.inputs || spec.output_slots != node.outputs ||
                spec.instruction_count == 0 || spec.instruction_count > 256) {
                return Invalid("EVALUATE stage violates its first-slice contract", node.id);
            }
            if (spec.intersect_selection) {
                auto predicate = slots.find(spec.predicate_slot);
                if (predicate == slots.end() ||
                    predicate->second->type.logical_type != NativeStageLogicalType::BOOLEAN ||
                    !Contains(node.outputs, spec.predicate_slot)) {
                    return Invalid("EVALUATE selection predicate must be a resident BOOL output", node.id);
                }
            } else if (spec.predicate_slot != NATIVE_STAGE_INVALID_ID) {
                return Invalid("EVALUATE predicate slot requires selection intersection", node.id);
            }
            break;
        }
        case NativeStageKind::HASH_BUILD: {
            const auto &spec = graph.HashBuilds()[node.spec_index];
            const auto dependency_index =
                stage_indices.at(node.data_dependencies.empty()
                                     ? node.id
                                     : node.data_dependencies[0]);
            const auto dependency_kind = graph.Nodes()[dependency_index].kind;
            const bool streamable_input =
                dependency_kind == NativeStageKind::SCAN ||
                dependency_kind == NativeStageKind::EVALUATE ||
                dependency_kind == NativeStageKind::HASH_PROBE ||
                dependency_kind == NativeStageKind::GROUP_LOOKUP ||
                dependency_kind == NativeStageKind::SCALAR_BROADCAST;
            const bool supported_shape =
                (spec.join_kind == NativeStageJoinKind::INNER &&
                 spec.probe_is_left) ||
                (spec.join_kind == NativeStageJoinKind::LEFT &&
                 spec.probe_is_left) ||
                (spec.join_kind == NativeStageJoinKind::ANTI &&
                 spec.probe_is_left) ||
                (spec.join_kind == NativeStageJoinKind::SEMI &&
                 spec.probe_is_left) ||
                (spec.join_kind == NativeStageJoinKind::SEMI &&
                 !spec.probe_is_left && !spec.payload_slots.empty());
            if (node.data_dependencies.size() != 1 || !node.state_dependencies.empty() ||
                !node.outputs.empty() || !supported_shape || !streamable_input ||
                spec.key_slots.empty() || spec.key_slots.size() > 8 ||
                spec.initial_capacity > spec.max_build_rows || spec.max_build_rows == 0 ||
                spec.max_build_rows > ABSOLUTE_MAX_BUILD_ROWS) {
                return Invalid("HASH_BUILD stage violates its supported probe-left INNER/LEFT/ANTI or build-output SEMI contract", node.id);
            }
            switch (spec.key_layout) {
            case NativeJoinKeyLayout::GENERIC_HASH:
            case NativeJoinKeyLayout::UNIQUE_SORTED:
                if (spec.dense_min_key != 0 || spec.dense_max_key != -1 ||
                    spec.max_dense_key_range != 0) {
                    return Invalid(
                        "non-dense HASH_BUILD key layouts require sentinel dense metadata",
                        node.id);
                }
                break;
            case NativeJoinKeyLayout::DENSE_UNIQUE:
                if (!DenseInclusiveRangeFitsCap(
                        spec.dense_min_key, spec.dense_max_key,
                        spec.max_dense_key_range)) {
                    return Invalid(
                        "DENSE_UNIQUE inclusive key range must fit max_dense_key_range",
                        node.id);
                }
                break;
            default:
                return Invalid("HASH_BUILD key layout is invalid", node.id);
            }
            if (spec.key_layout != NativeJoinKeyLayout::GENERIC_HASH &&
                spec.key_slots.size() != 1) {
                return Invalid(
                    "unique HASH_BUILD key layouts require exactly one build key",
                    node.id);
            }
            if (spec.max_build_rows > budget.max_build_rows) {
                return Invalid("HASH_BUILD max rows exceeds the stage graph resource budget",
                               node.id);
            }
            for (auto key : spec.key_slots) {
                if (!Contains(node.inputs, key)) return Invalid("HASH_BUILD key is not an input", node.id);
                auto physical = slots.at(key)->type.physical_type;
                if (physical != NativeStagePhysicalType::INT32 && physical != NativeStagePhysicalType::INT64)
                    return Invalid("HASH_BUILD keys must use exact INT32/INT64 carriers", node.id);
            }
            for (auto payload : spec.payload_slots)
                if (!Contains(node.inputs, payload)) return Invalid("HASH_BUILD payload is not an input", node.id);
            break;
        }
        case NativeStageKind::HASH_PROBE: {
            const auto &spec = graph.HashProbes()[node.spec_index];
            auto build = join_states.find(spec.state_id);
            if (build != join_states.end() &&
                build->second->key_layout !=
                    NativeJoinKeyLayout::GENERIC_HASH &&
                spec.key_slots.size() != 1) {
                return Invalid(
                    "unique HASH_PROBE key layouts require exactly one probe key",
                    node.id);
            }
            const bool joined_rows =
                build != join_states.end() &&
                (build->second->join_kind == NativeStageJoinKind::INNER ||
                 build->second->join_kind == NativeStageJoinKind::LEFT) &&
                build->second->probe_is_left &&
                spec.output_mode == NativeHashProbeOutputMode::JOINED_ROWS &&
                spec.output_slots.size() ==
                    spec.probe_payload_slots.size() +
                        spec.build_payload_slots.size();
            const bool matched_build_rows =
                build != join_states.end() &&
                build->second->join_kind == NativeStageJoinKind::SEMI &&
                !build->second->probe_is_left &&
                spec.output_mode ==
                    NativeHashProbeOutputMode::MATCHED_BUILD_ROWS &&
                spec.probe_payload_slots.empty() &&
                !spec.build_payload_slots.empty() &&
                spec.output_slots.size() ==
                    spec.build_payload_slots.size();
            const bool anti_rows =
                build != join_states.end() &&
                build->second->join_kind == NativeStageJoinKind::ANTI &&
                build->second->probe_is_left &&
                spec.output_mode == NativeHashProbeOutputMode::JOINED_ROWS &&
                spec.build_payload_slots.empty() &&
                spec.output_slots.size() == spec.probe_payload_slots.size();
            const bool semi_rows =
                build != join_states.end() &&
                build->second->join_kind == NativeStageJoinKind::SEMI &&
                build->second->probe_is_left &&
                spec.output_mode == NativeHashProbeOutputMode::JOINED_ROWS &&
                spec.build_payload_slots.empty() &&
                spec.output_slots.size() == spec.probe_payload_slots.size();
            const bool build_projection_matches =
                (anti_rows || semi_rows) ? spec.build_payload_slots.empty()
                          : build != join_states.end() &&
                                spec.build_payload_slots ==
                                    build->second->payload_slots;
            if (node.data_dependencies.size() != 1 || node.state_dependencies.size() != 1 ||
                node.state_dependencies[0] != spec.state_id || build == join_states.end() ||
                spec.key_slots.size() != build->second->key_slots.size() ||
                spec.output_slots != node.outputs ||
                (!joined_rows && !matched_build_rows && !anti_rows &&
                 !semi_rows) ||
                !build_projection_matches) {
                return Invalid("HASH_PROBE stage violates its state or projection contract", node.id);
            }
            for (size_t key = 0; key < spec.key_slots.size(); ++key) {
                if (!Contains(node.inputs, spec.key_slots[key]) ||
                    !SameType(slots.at(spec.key_slots[key])->type,
                              slots.at(build->second->key_slots[key])->type))
                    return Invalid("HASH_PROBE key type differs from its build state", node.id);
            }
            size_t output_index = 0;
            for (auto input : spec.probe_payload_slots) {
                if (!Contains(node.inputs, input) ||
                    !SameType(slots.at(input)->type, slots.at(spec.output_slots[output_index++])->type))
                    return Invalid("HASH_PROBE probe payload output type differs", node.id);
            }
            for (auto input : spec.build_payload_slots) {
                const auto &input_type = slots.at(input)->type;
                const auto &output_type =
                    slots.at(spec.output_slots[output_index++])->type;
                if (build->second->join_kind == NativeStageJoinKind::LEFT) {
                    if (!SameValueType(input_type, output_type) ||
                        !output_type.nullable) {
                        return Invalid(
                            "HASH_PROBE LEFT requires a nullable build payload output with the same value type",
                            node.id);
                    }
                } else if (!SameType(input_type, output_type)) {
                    return Invalid("HASH_PROBE build payload output type differs", node.id);
                }
            }
            break;
        }
        case NativeStageKind::GROUP_ENCODE: {
            const auto &spec = graph.GroupEncodes()[node.spec_index];
            std::vector<NativeSlotId> expected_inputs =
                spec.identity_key_slots;
            expected_inputs.insert(
                expected_inputs.end(),
                spec.representative_payload_slots.begin(),
                spec.representative_payload_slots.end());
            const bool representative_enabled =
                !spec.representative_payload_slots.empty();
            if (node.data_dependencies.size() != 1 || !node.state_dependencies.empty() ||
                spec.identity_key_slots.empty() ||
                expected_inputs.size() > 8 || spec.max_groups == 0 ||
                spec.max_groups > budget.max_groups || node.outputs.size() != 1 ||
                node.outputs[0] != spec.group_id_slot ||
                spec.key_slots != spec.identity_key_slots ||
                !Unique(spec.identity_key_slots) ||
                !Unique(spec.representative_payload_slots) ||
                !Unique(expected_inputs) || node.inputs != expected_inputs ||
                (representative_enabled ==
                 (spec.representative_mode ==
                  NativeRepresentativePayloadMode::NONE)) ||
                slots.at(spec.group_id_slot)->type.logical_type != NativeStageLogicalType::BIGINT ||
                slots.at(spec.group_id_slot)->type.physical_type != NativeStagePhysicalType::INT64 ||
                slots.at(spec.group_id_slot)->type.nullable) {
                return Invalid("GROUP_ENCODE stage violates its key or dense-id contract", node.id);
            }
            for (auto key : spec.identity_key_slots) {
                if (!Contains(node.inputs, key)) {
                    return Invalid("GROUP_ENCODE key is not an input", node.id);
                }
                const auto &type = slots.at(key)->type;
                if (type.physical_type != NativeStagePhysicalType::INT32 &&
                    type.physical_type != NativeStagePhysicalType::INT64 &&
                    type.physical_type != NativeStagePhysicalType::STRING) {
                    return Invalid(
                        "GROUP_ENCODE keys must use INT32, INT64, DECIMAL INT64, or VARCHAR carriers",
                        node.id);
                }
                if (representative_enabled &&
                    type.physical_type != NativeStagePhysicalType::INT32 &&
                    type.physical_type != NativeStagePhysicalType::INT64) {
                    return Invalid(
                        "representative GROUP_ENCODE identity keys must use INT32 or INT64 carriers",
                        node.id);
                }
            }
            for (auto payload : spec.representative_payload_slots) {
                const auto &type = slots.at(payload)->type;
                if (type.physical_type != NativeStagePhysicalType::INT32 &&
                    type.physical_type != NativeStagePhysicalType::INT64 &&
                    type.physical_type != NativeStagePhysicalType::BOOL &&
                    type.physical_type != NativeStagePhysicalType::STRING) {
                    return Invalid(
                        "representative GROUP_ENCODE payload type is unsupported",
                        node.id);
                }
            }
            break;
        }
        case NativeStageKind::GROUP_UPDATE: {
            const auto &spec = graph.GroupUpdates()[node.spec_index];
            if (node.data_dependencies.size() != 1 || node.state_dependencies.size() != 1 ||
                node.state_dependencies[0] != spec.group_state_id ||
                group_states.find(spec.group_state_id) == group_states.end() ||
                spec.aggregates.empty() ||
                !Contains(node.inputs, spec.group_id_slot) || node.outputs.size() != spec.aggregates.size()) {
                return Invalid("GROUP_UPDATE stage violates its state or aggregate contract", node.id);
            }
            const auto &group_id_type = slots.at(spec.group_id_slot)->type;
            if (group_id_type.logical_type != NativeStageLogicalType::BIGINT ||
                group_id_type.physical_type != NativeStagePhysicalType::INT64 ||
                group_id_type.nullable) {
                return Invalid(
                    "GROUP_UPDATE dense-id carrier must be non-null BIGINT",
                    node.id);
            }
            const auto group_node_index =
                stage_indices.at(state_producers.at(spec.group_state_id));
            const auto &group_node = graph.Nodes()[group_node_index];
            const NativeStageNode *materialized_update = nullptr;
            if (group_node.data_dependencies.size() == 1) {
                const auto input_index = stage_indices.at(
                    group_node.data_dependencies[0]);
                if (graph.Nodes()[input_index].kind ==
                    NativeStageKind::GROUP_UPDATE) {
                    materialized_update = &graph.Nodes()[input_index];
                }
            }
            bool has_count_distinct = false;
            for (size_t aggregate = 0; aggregate < spec.aggregates.size(); ++aggregate) {
                const auto &item = spec.aggregates[aggregate];
                if (item.output_slot != node.outputs[aggregate]) return Invalid("GROUP_UPDATE output ordering differs from aggregate specs", node.id);
                if (item.kind != NativeStageAggregateKind::COUNT_STAR && !Contains(node.inputs, item.input_slot))
                    return Invalid("GROUP_UPDATE aggregate input is unavailable", node.id);
                if (materialized_update &&
                    item.kind != NativeStageAggregateKind::COUNT_STAR &&
                    !Contains(materialized_update->outputs,
                              item.input_slot)) {
                    return Invalid(
                        "nested GROUP_UPDATE inputs must be materialized inner aggregate results",
                        node.id);
                }
                const auto &output_type = slots.at(item.output_slot)->type;
                const NativeStageSlotType *input_type =
                    item.kind == NativeStageAggregateKind::COUNT_STAR
                        ? nullptr
                        : &slots.at(item.input_slot)->type;
                switch (item.kind) {
                case NativeStageAggregateKind::COUNT_STAR:
                    if (item.input_slot != NATIVE_STAGE_INVALID_ID)
                        return Invalid("GROUP_UPDATE COUNT_STAR must not name an input slot", node.id);
                    if (output_type.logical_type != NativeStageLogicalType::BIGINT ||
                        output_type.physical_type != NativeStagePhysicalType::INT64 ||
                        output_type.nullable)
                        return Invalid("GROUP_UPDATE COUNT output must be non-null BIGINT", node.id);
                    break;
                case NativeStageAggregateKind::COUNT_VALUE:
                    if (output_type.logical_type != NativeStageLogicalType::BIGINT ||
                        output_type.physical_type != NativeStagePhysicalType::INT64 ||
                        output_type.nullable)
                        return Invalid("GROUP_UPDATE COUNT output must be non-null BIGINT", node.id);
                    break;
                case NativeStageAggregateKind::COUNT_DISTINCT:
                    has_count_distinct = true;
                    if ((input_type->physical_type !=
                             NativeStagePhysicalType::INT32 &&
                         input_type->physical_type !=
                             NativeStagePhysicalType::INT64) ||
                        (input_type->logical_type !=
                             NativeStageLogicalType::INTEGER &&
                         input_type->logical_type !=
                             NativeStageLogicalType::BIGINT) ||
                        output_type.logical_type !=
                            NativeStageLogicalType::BIGINT ||
                        output_type.physical_type !=
                            NativeStagePhysicalType::INT64 ||
                        output_type.nullable) {
                        return Invalid(
                            "GROUP_UPDATE COUNT_DISTINCT requires an exact integral input and non-null BIGINT output",
                            node.id);
                    }
                    break;
                case NativeStageAggregateKind::SUM:
                    if (input_type->logical_type == NativeStageLogicalType::DECIMAL) {
                        if (input_type->physical_type != NativeStagePhysicalType::INT64 ||
                            output_type.logical_type != NativeStageLogicalType::DECIMAL ||
                            output_type.physical_type != NativeStagePhysicalType::INT128_RESULT ||
                            !output_type.nullable ||
                            output_type.decimal_scale != input_type->decimal_scale ||
                            output_type.decimal_width <= input_type->decimal_width)
                            return Invalid("GROUP_UPDATE DECIMAL SUM requires a wider nullable INT128 DECIMAL result", node.id);
                    } else if ((input_type->physical_type == NativeStagePhysicalType::INT32 ||
                                input_type->physical_type == NativeStagePhysicalType::INT64) &&
                               (input_type->logical_type == NativeStageLogicalType::INTEGER ||
                                input_type->logical_type == NativeStageLogicalType::BIGINT)) {
                        if (output_type.logical_type != NativeStageLogicalType::HUGEINT ||
                            output_type.physical_type != NativeStagePhysicalType::INT128_RESULT ||
                            !output_type.nullable)
                            return Invalid("GROUP_UPDATE integer SUM requires a nullable HUGEINT result", node.id);
                    } else {
                        return Invalid("GROUP_UPDATE SUM input type is unsupported in the first slice", node.id);
                    }
                    break;
                case NativeStageAggregateKind::MIN:
                case NativeStageAggregateKind::MAX:
                    if (!SameValueType(*input_type, output_type) || !output_type.nullable)
                        return Invalid("GROUP_UPDATE MIN/MAX output must preserve the nullable input value type", node.id);
                    break;
                case NativeStageAggregateKind::AVG:
                    if ((input_type->physical_type != NativeStagePhysicalType::INT32 &&
                         input_type->physical_type != NativeStagePhysicalType::INT64 &&
                         input_type->physical_type != NativeStagePhysicalType::FLOAT32 &&
                         input_type->physical_type != NativeStagePhysicalType::FLOAT64) ||
                        output_type.logical_type != NativeStageLogicalType::DOUBLE ||
                        output_type.physical_type != NativeStagePhysicalType::FLOAT64 ||
                        !output_type.nullable)
                        return Invalid("GROUP_UPDATE AVG requires a nullable DOUBLE result over a numeric batch input", node.id);
                    break;
                }
            }
            if ((has_count_distinct &&
                 (spec.max_distinct_pairs == 0 ||
                  spec.max_distinct_pairs > budget.max_build_rows)) ||
                (!has_count_distinct && spec.max_distinct_pairs != 0)) {
                return Invalid(
                    "GROUP_UPDATE COUNT_DISTINCT pair cap is inconsistent with the graph budget",
                    node.id);
            }
            break;
        }
        case NativeStageKind::GROUP_LOOKUP: {
            const auto &spec = graph.GroupLookups()[node.spec_index];
            auto group = group_states.find(spec.group_state_id);
            auto aggregate = aggregate_states.find(spec.aggregate_state_id);
            std::vector<NativeSlotId> lookup_keys =
                spec.composite_key_slots.empty()
                    ? std::vector<NativeSlotId> {spec.key_slot}
                    : spec.composite_key_slots;
            std::vector<NativeSlotId> expected_inputs = lookup_keys;
            for (const auto &predicate : spec.scaled_sum_predicates) {
                if (!Contains(expected_inputs, predicate.probe_slot)) {
                    expected_inputs.push_back(predicate.probe_slot);
                }
            }
            if (node.data_dependencies.size() != 1 ||
                node.state_dependencies.size() != 2 ||
                node.state_dependencies[0] != spec.group_state_id ||
                node.state_dependencies[1] != spec.aggregate_state_id ||
                group == group_states.end() ||
                aggregate == aggregate_states.end() ||
                aggregate->second->group_state_id != spec.group_state_id ||
                group->second->key_slots.size() != lookup_keys.size() ||
                lookup_keys.empty() || node.inputs != expected_inputs ||
                (spec.composite_key_slots.empty()
                     ? (group->second->key_slots.size() != 1 ||
                        spec.key_slot == NATIVE_STAGE_INVALID_ID)
                     : (group->second->key_slots.size() < 2 ||
                        spec.key_slot != NATIVE_STAGE_INVALID_ID)) ||
                spec.aggregate_indices.size() !=
                    spec.aggregate_output_slots.size() ||
                (spec.aggregate_indices.empty() &&
                 spec.sum_predicates.empty() &&
                 spec.sum_max_predicates.empty() &&
                 spec.scaled_sum_predicates.empty())) {
                return Invalid(
                    "GROUP_LOOKUP stage violates its blocking-state contract",
                    node.id);
            }
            if (spec.sum_predicates.size() > 1) {
                return Invalid(
                    "GROUP_LOOKUP supports at most one SUM predicate",
                    node.id);
            }
            if (spec.sum_max_predicates.size() > 1) {
                return Invalid(
                    "GROUP_LOOKUP supports at most one SUM max predicate",
                    node.id);
            }
            if (spec.scaled_sum_predicates.size() > 1) {
                return Invalid(
                    "GROUP_LOOKUP supports at most one scaled SUM predicate",
                    node.id);
            }
            const auto predicate_kinds =
                (!spec.sum_predicates.empty() ? 1 : 0) +
                (!spec.sum_max_predicates.empty() ? 1 : 0) +
                (!spec.scaled_sum_predicates.empty() ? 1 : 0);
            if (predicate_kinds > 1) {
                return Invalid(
                    "GROUP_LOOKUP SUM predicate kinds are mutually exclusive",
                    node.id);
            }
            const bool has_sum_predicate =
                !spec.sum_predicates.empty() ||
                !spec.sum_max_predicates.empty() ||
                !spec.scaled_sum_predicates.empty();
            if (has_sum_predicate && !spec.intersect_selection) {
                return Invalid(
                    "GROUP_LOOKUP SUM predicate requires selection intersection",
                    node.id);
            }
            if (!has_sum_predicate && spec.intersect_selection) {
                return Invalid(
                    "GROUP_LOOKUP selection intersection requires one SUM predicate",
                    node.id);
            }
            std::vector<NativeSlotId> expected_outputs {spec.group_id_slot};
            expected_outputs.insert(expected_outputs.end(),
                                    spec.aggregate_output_slots.begin(),
                                    spec.aggregate_output_slots.end());
            for (const auto &predicate : spec.sum_predicates) {
                expected_outputs.push_back(predicate.output_slot);
            }
            for (const auto &predicate : spec.sum_max_predicates) {
                expected_outputs.push_back(predicate.output_slot);
            }
            for (const auto &predicate : spec.scaled_sum_predicates) {
                expected_outputs.push_back(predicate.output_slot);
            }
            if (node.outputs != expected_outputs) {
                return Invalid(
                    "GROUP_LOOKUP output ordering differs from its result specs",
                    node.id);
            }
            for (size_t key = 0; key < lookup_keys.size(); ++key) {
                if (!SameValueType(
                        slots.at(lookup_keys[key])->type,
                        slots.at(group->second->key_slots[key])->type) ||
                    (slots.at(lookup_keys[key])->type.physical_type !=
                         NativeStagePhysicalType::INT32 &&
                     slots.at(lookup_keys[key])->type.physical_type !=
                         NativeStagePhysicalType::INT64)) {
                    return Invalid(
                        "GROUP_LOOKUP key carrier differs from its grouped key",
                        node.id);
                }
            }
            if (slots.at(spec.group_id_slot)->type.logical_type !=
                    NativeStageLogicalType::BIGINT ||
                slots.at(spec.group_id_slot)->type.physical_type !=
                    NativeStagePhysicalType::INT64 ||
                !slots.at(spec.group_id_slot)->type.nullable) {
                return Invalid(
                    "GROUP_LOOKUP key or dense-id output type is invalid",
                    node.id);
            }
            for (size_t index = 0; index < spec.aggregate_indices.size();
                 ++index) {
                const auto aggregate_index = spec.aggregate_indices[index];
                if (aggregate_index >= aggregate->second->aggregates.size()) {
                    return Invalid(
                        "GROUP_LOOKUP aggregate index is out of range",
                        node.id);
                }
                const auto &source =
                    aggregate->second->aggregates[aggregate_index];
                const auto &input_type = slots.at(source.input_slot)->type;
                const auto &output_type =
                    slots.at(spec.aggregate_output_slots[index])->type;
                if (input_type.physical_type !=
                        NativeStagePhysicalType::INT64 ||
                    (source.kind != NativeStageAggregateKind::MIN &&
                     source.kind != NativeStageAggregateKind::MAX &&
                     source.kind != NativeStageAggregateKind::AVG)) {
                    return Invalid(
                        "GROUP_LOOKUP supports MIN/MAX/AVG over INT64 inputs only",
                        node.id);
                }
                if (source.kind == NativeStageAggregateKind::MIN ||
                    source.kind == NativeStageAggregateKind::MAX) {
                    if (!SameValueType(input_type, output_type) ||
                        !output_type.nullable) {
                        return Invalid(
                            "GROUP_LOOKUP MIN/MAX output type differs from its input",
                            node.id);
                    }
                } else if (output_type.logical_type !=
                               NativeStageLogicalType::DOUBLE ||
                           output_type.physical_type !=
                               NativeStagePhysicalType::FLOAT64 ||
                           !output_type.nullable) {
                    return Invalid(
                        "GROUP_LOOKUP AVG output must be nullable DOUBLE",
                        node.id);
                }
            }
            for (const auto &predicate : spec.sum_predicates) {
                if (predicate.aggregate_index >=
                    aggregate->second->aggregates.size()) {
                    return Invalid(
                        "GROUP_LOOKUP SUM predicate aggregate index is out of range",
                        node.id);
                }
                const auto &source = aggregate->second->aggregates[
                    predicate.aggregate_index];
                if (source.kind != NativeStageAggregateKind::SUM) {
                    return Invalid(
                        "GROUP_LOOKUP SUM predicate requires SUM over INT32/INT64 input",
                        node.id);
                }
                const auto &input_type = slots.at(source.input_slot)->type;
                if (input_type.physical_type !=
                         NativeStagePhysicalType::INT32 &&
                    input_type.physical_type !=
                        NativeStagePhysicalType::INT64) {
                    return Invalid(
                        "GROUP_LOOKUP SUM predicate requires SUM over INT32/INT64 input",
                        node.id);
                }
                const auto &output_type =
                    slots.at(predicate.output_slot)->type;
                if (output_type.logical_type !=
                        NativeStageLogicalType::BOOLEAN ||
                    output_type.physical_type !=
                        NativeStagePhysicalType::BOOL ||
                    !output_type.nullable) {
                    return Invalid(
                        "GROUP_LOOKUP SUM predicate output must be nullable BOOL",
                        node.id);
                }
            }
            for (const auto &predicate : spec.sum_max_predicates) {
                if (predicate.aggregate_index >=
                    aggregate->second->aggregates.size()) {
                    return Invalid(
                        "GROUP_LOOKUP SUM max predicate aggregate index is out of range",
                        node.id);
                }
                const auto &source = aggregate->second->aggregates[
                    predicate.aggregate_index];
                if (source.kind != NativeStageAggregateKind::SUM) {
                    return Invalid(
                        "GROUP_LOOKUP SUM max predicate requires SUM over INT32/INT64 input",
                        node.id);
                }
                const auto &input_type = slots.at(source.input_slot)->type;
                if (input_type.physical_type !=
                         NativeStagePhysicalType::INT32 &&
                    input_type.physical_type !=
                        NativeStagePhysicalType::INT64) {
                    return Invalid(
                        "GROUP_LOOKUP SUM max predicate requires SUM over INT32/INT64 input",
                        node.id);
                }
                const auto &output_type =
                    slots.at(predicate.output_slot)->type;
                if (output_type.logical_type !=
                        NativeStageLogicalType::BOOLEAN ||
                    output_type.physical_type !=
                        NativeStagePhysicalType::BOOL ||
                    !output_type.nullable) {
                    return Invalid(
                        "GROUP_LOOKUP SUM max predicate output must be nullable BOOL",
                        node.id);
                }
            }
            for (const auto &predicate : spec.scaled_sum_predicates) {
                if (predicate.aggregate_index >=
                    aggregate->second->aggregates.size() ||
                    predicate.probe_multiplier == 0 ||
                    predicate.sum_multiplier == 0) {
                    return Invalid(
                        "GROUP_LOOKUP scaled SUM predicate contract is invalid",
                        node.id);
                }
                const auto &source = aggregate->second->aggregates[
                    predicate.aggregate_index];
                const auto &sum_input = slots.at(source.input_slot)->type;
                const auto &probe_input =
                    slots.at(predicate.probe_slot)->type;
                const auto &output_type =
                    slots.at(predicate.output_slot)->type;
                if (source.kind != NativeStageAggregateKind::SUM ||
                    sum_input.physical_type !=
                        NativeStagePhysicalType::INT64 ||
                    (probe_input.physical_type !=
                         NativeStagePhysicalType::INT32 &&
                     probe_input.physical_type !=
                         NativeStagePhysicalType::INT64) ||
                    output_type.logical_type !=
                        NativeStageLogicalType::BOOLEAN ||
                    output_type.physical_type !=
                        NativeStagePhysicalType::BOOL ||
                    !output_type.nullable) {
                    return Invalid(
                        "GROUP_LOOKUP scaled SUM predicate types are invalid",
                        node.id);
                }
            }
            break;
        }
        case NativeStageKind::GLOBAL_AGGREGATE: {
            const auto &spec = graph.GlobalAggregates()[node.spec_index];
            const auto &input_type = slots.at(spec.input_slot)->type;
            const auto &output_type = slots.at(spec.output_slot)->type;
            const bool common_input_contract =
                node.data_dependencies.size() == 1 &&
                node.state_dependencies.empty() &&
                node.inputs == std::vector<NativeSlotId> {spec.input_slot} &&
                node.outputs == std::vector<NativeSlotId> {spec.output_slot} &&
                input_type.physical_type == NativeStagePhysicalType::INT64 &&
                (input_type.logical_type == NativeStageLogicalType::BIGINT ||
                 input_type.logical_type == NativeStageLogicalType::DECIMAL) &&
                std::isfinite(spec.final_divisor);
            const bool double_output =
                output_type.logical_type == NativeStageLogicalType::DOUBLE &&
                output_type.physical_type ==
                    NativeStagePhysicalType::FLOAT64 &&
                output_type.nullable;
            const bool legacy_sum_sink =
                spec.state_id == NATIVE_STAGE_INVALID_ID &&
                node.id == graph.Sink() &&
                spec.kind == NativeStageAggregateKind::SUM &&
                spec.final_divisor != 0.0 && double_output;
            const bool blocking_avg =
                spec.state_id != NATIVE_STAGE_INVALID_ID &&
                node.id != graph.Sink() &&
                spec.kind == NativeStageAggregateKind::AVG &&
                spec.final_divisor > 0.0 && double_output;
            const bool blocking_exact_sum =
                spec.state_id != NATIVE_STAGE_INVALID_ID &&
                node.id != graph.Sink() &&
                spec.kind == NativeStageAggregateKind::SUM &&
                spec.final_divisor == 1.0 &&
                output_type.logical_type == NativeStageLogicalType::HUGEINT &&
                output_type.physical_type ==
                    NativeStagePhysicalType::INT128_RESULT &&
                output_type.nullable;
            if (!common_input_contract ||
                (!legacy_sum_sink && !blocking_avg &&
                 !blocking_exact_sum)) {
                return Invalid(
                    "GLOBAL_AGGREGATE must be a nullable DOUBLE legacy SUM sink or blocking AVG state over INT64, or an exact blocking SUM state",
                    node.id);
            }
            if ((blocking_avg || blocking_exact_sum) &&
                !is_streamable(stage_indices.at(node.data_dependencies[0]))) {
                return Invalid(
                    "blocking GLOBAL_AGGREGATE input must be a streaming chain",
                    node.id);
            }
            break;
        }
        case NativeStageKind::SCALAR_BROADCAST: {
            const auto &spec = graph.ScalarBroadcasts()[node.spec_index];
            auto global = global_states.find(spec.state_id);
            if (node.data_dependencies.size() != 1 ||
                node.state_dependencies !=
                    std::vector<NativeStateId> {spec.state_id} ||
                !node.inputs.empty() ||
                node.outputs != std::vector<NativeSlotId> {spec.output_slot} ||
                global == global_states.end() ||
                !is_streamable(stage_indices.at(node.data_dependencies[0]))) {
                return Invalid(
                    "SCALAR_BROADCAST requires one streaming input and one global aggregate state",
                    node.id);
            }
            const auto &global_output_type =
                slots.at(global->second->output_slot)->type;
            const auto &output_type = slots.at(spec.output_slot)->type;
            if (!SameType(global_output_type, output_type) ||
                output_type.logical_type != NativeStageLogicalType::DOUBLE ||
                output_type.physical_type !=
                    NativeStagePhysicalType::FLOAT64 ||
                !output_type.nullable) {
                return Invalid(
                    "SCALAR_BROADCAST output must match its nullable DOUBLE global state",
                    node.id);
            }
            break;
        }
        case NativeStageKind::ROW_TOP_N: {
            const auto &spec = graph.RowTopNs()[node.spec_index];
            const bool has_any_constant =
                spec.constant_group_state_id != NATIVE_STAGE_INVALID_ID ||
                spec.constant_aggregate_state_id != NATIVE_STAGE_INVALID_ID ||
                spec.constant_aggregate_index != UINT32_MAX ||
                spec.constant_output_slot != NATIVE_STAGE_INVALID_ID;
            const bool has_constant =
                spec.constant_group_state_id != NATIVE_STAGE_INVALID_ID &&
                spec.constant_aggregate_state_id != NATIVE_STAGE_INVALID_ID &&
                spec.constant_aggregate_index != UINT32_MAX &&
                spec.constant_output_slot != NATIVE_STAGE_INVALID_ID;
            if (has_any_constant != has_constant) {
                return Invalid(
                    "ROW_TOP_N grouped MAX constant contract must be fully specified",
                    node.id);
            }
            if (spec.require_full_window &&
                (has_constant || spec.offset != 0 ||
                 static_cast<uint64_t>(spec.limit) !=
                     budget.max_final_rows)) {
                return Invalid(
                    "ROW_TOP_N full-window contract must use the complete bounded output window",
                    node.id);
            }
            std::vector<NativeSlotId> expected_inputs;
            for (const auto &key : spec.keys) {
                if (!Contains(expected_inputs, key.slot)) expected_inputs.push_back(key.slot);
                auto type = slots.find(key.slot);
                if (type == slots.end() ||
                    (type->second->type.physical_type != NativeStagePhysicalType::INT64 &&
                     type->second->type.physical_type != NativeStagePhysicalType::STRING)) {
                    return Invalid("ROW_TOP_N keys must be resident INT64 or STRING slots", node.id);
                }
            }
            for (auto payload : spec.payload_slots) {
                if (!Contains(expected_inputs, payload)) expected_inputs.push_back(payload);
            }
            const std::vector<NativeStateId> expected_state_dependencies =
                has_constant
                    ? std::vector<NativeStateId> {
                          spec.constant_group_state_id,
                          spec.constant_aggregate_state_id}
                    : std::vector<NativeStateId> {};
            const auto expected_output_count =
                spec.payload_slots.size() + (has_constant ? 1U : 0U);
            if (node.id != graph.Sink() || node.data_dependencies.size() != 1 ||
                node.state_dependencies != expected_state_dependencies ||
                !node.outputs.size() || expected_inputs != node.inputs ||
                node.outputs.size() != expected_output_count ||
                spec.keys.empty() || spec.keys.size() > 8 || spec.payload_slots.empty() ||
                spec.payload_slots.size() > 8 || spec.limit <= 0 ||
                spec.offset > budget.max_final_rows ||
                static_cast<uint64_t>(spec.limit) >
                    budget.max_final_rows - spec.offset ||
                spec.max_input_rows == 0 || spec.max_input_rows > budget.max_morsel_rows ||
                spec.max_live_payload_bytes == 0 ||
                spec.max_live_payload_bytes > budget.max_live_resident_bytes ||
                !is_streamable(stage_indices.at(node.data_dependencies[0]))) {
                return Invalid("ROW_TOP_N violates its bounded streaming sink contract", node.id);
            }
            for (size_t index = 0; index < spec.payload_slots.size(); ++index) {
                auto input = slots.find(spec.payload_slots[index]);
                auto output = slots.find(node.outputs[index]);
                if (input == slots.end() || output == slots.end() ||
                    !SameType(input->second->type, output->second->type) ||
                    (input->second->type.physical_type != NativeStagePhysicalType::INT64 &&
                     input->second->type.physical_type != NativeStagePhysicalType::STRING)) {
                    return Invalid("ROW_TOP_N payload/output types must match INT64 or STRING", node.id);
                }
            }
            if (has_constant) {
                if (node.outputs.back() != spec.constant_output_slot) {
                    return Invalid(
                        "ROW_TOP_N grouped MAX constant output must follow every payload output",
                        node.id);
                }
                const auto group =
                    group_states.find(spec.constant_group_state_id);
                const auto aggregate =
                    aggregate_states.find(spec.constant_aggregate_state_id);
                if (group == group_states.end() ||
                    aggregate == aggregate_states.end() ||
                    aggregate->second->group_state_id !=
                        spec.constant_group_state_id) {
                    return Invalid(
                        "ROW_TOP_N grouped MAX constant states are incompatible",
                        node.id);
                }
                if (spec.constant_aggregate_index >=
                    aggregate->second->aggregates.size()) {
                    return Invalid(
                        "ROW_TOP_N grouped MAX aggregate index is out of range",
                        node.id);
                }
                const auto &source = aggregate->second->aggregates[
                    spec.constant_aggregate_index];
                if (source.kind != NativeStageAggregateKind::SUM) {
                    return Invalid(
                        "ROW_TOP_N grouped MAX constant requires SUM over INT32/INT64 input",
                        node.id);
                }
                const auto &input_type = slots.at(source.input_slot)->type;
                if (input_type.physical_type !=
                         NativeStagePhysicalType::INT32 &&
                    input_type.physical_type !=
                        NativeStagePhysicalType::INT64) {
                    return Invalid(
                        "ROW_TOP_N grouped MAX constant requires SUM over INT32/INT64 input",
                        node.id);
                }
                const auto &output_type =
                    slots.at(spec.constant_output_slot)->type;
                if (output_type.physical_type !=
                        NativeStagePhysicalType::INT128_RESULT ||
                    !output_type.nullable) {
                    return Invalid(
                        "ROW_TOP_N grouped MAX constant output must be nullable INT128_RESULT",
                        node.id);
                }
            }
            break;
        }
        case NativeStageKind::FINAL_ORDER: {
            const auto &spec = graph.FinalOrders()[node.spec_index];
            const NativeStageNode *update_node = nullptr;
            const NativeGroupUpdateStageSpec *update_spec = nullptr;
            if (node.data_dependencies.size() == 1) {
                auto update_index = stage_indices.find(node.data_dependencies[0]);
                if (update_index != stage_indices.end() &&
                    graph.Nodes()[update_index->second].kind ==
                        NativeStageKind::GROUP_UPDATE) {
                    update_node = &graph.Nodes()[update_index->second];
                    update_spec = &graph.GroupUpdates()[update_node->spec_index];
                }
            }
            const bool has_dynamic_having =
                spec.having_global_state_id != NATIVE_STAGE_INVALID_ID;
            if (!update_node || !update_spec ||
                node.state_dependencies.size() !=
                    (has_dynamic_having ? 3 : 2) ||
                node.state_dependencies[0] != update_spec->group_state_id ||
                node.state_dependencies[1] != update_spec->state_id ||
                group_states.find(update_spec->group_state_id) ==
                    group_states.end() ||
                aggregate_states.find(update_spec->state_id) ==
                    aggregate_states.end() ||
                state_producers.at(update_spec->state_id) != update_node->id ||
                !spec.resident || spec.keys.empty() || spec.output_group_id_slot == NATIVE_STAGE_INVALID_ID ||
                node.outputs.size() != 1 || node.outputs[0] != spec.output_group_id_slot ||
                slots.at(spec.output_group_id_slot)->type.logical_type != NativeStageLogicalType::BIGINT ||
                slots.at(spec.output_group_id_slot)->type.physical_type != NativeStagePhysicalType::INT64 ||
                slots.at(spec.output_group_id_slot)->type.nullable) {
                return Invalid("FINAL_ORDER must be a resident group-id ordering stage", node.id);
            }
            const auto &group_spec =
                *group_states.at(update_spec->group_state_id);
            if (has_dynamic_having) {
                auto global = global_states.find(
                    spec.having_global_state_id);
                const auto group_producer = state_producers.find(
                    update_spec->group_state_id);
                const auto global_producer = state_producers.find(
                    spec.having_global_state_id);
                if (node.state_dependencies[2] !=
                        spec.having_global_state_id ||
                    spec.having_numerator == 0 ||
                    spec.having_denominator == 0 ||
                    spec.having_sum_aggregate_index >=
                        update_spec->aggregates.size() ||
                    global == global_states.end() ||
                    group_producer == state_producers.end() ||
                    global_producer == state_producers.end()) {
                    return Invalid(
                        "FINAL_ORDER dynamic SUM HAVING metadata is invalid",
                        node.id);
                }
                const auto &having_aggregate = update_spec->aggregates[
                    spec.having_sum_aggregate_index];
                const auto &global_spec = *global->second;
                const auto &global_node = graph.Nodes()[stage_indices.at(
                    global_producer->second)];
                const auto &group_node = graph.Nodes()[stage_indices.at(
                    group_producer->second)];
                if (having_aggregate.kind !=
                        NativeStageAggregateKind::SUM ||
                    global_spec.kind != NativeStageAggregateKind::SUM ||
                    global_spec.input_slot != having_aggregate.input_slot ||
                    group_node.data_dependencies.size() != 1 ||
                    global_node.data_dependencies !=
                        group_node.data_dependencies) {
                    return Invalid(
                        "FINAL_ORDER dynamic SUM HAVING must share the grouped input stream",
                        node.id);
                }
            } else if (spec.having_sum_aggregate_index != UINT32_MAX ||
                       spec.having_numerator != 0 ||
                       spec.having_denominator != 1) {
                return Invalid(
                    "FINAL_ORDER without dynamic HAVING carries predicate metadata",
                    node.id);
            }
            std::vector<NativeSlotId> expected_order_inputs;
            expected_order_inputs.reserve(spec.keys.size());
            for (const auto &key : spec.keys) {
                expected_order_inputs.push_back(key.slot);
                const bool group_key =
                    Contains(group_spec.identity_key_slots, key.slot) ||
                    Contains(group_spec.representative_payload_slots,
                             key.slot);
                const bool aggregate_result = std::find_if(
                    update_spec->aggregates.begin(),
                    update_spec->aggregates.end(),
                    [&](const NativeStageAggregateSpec &aggregate) {
                        return aggregate.output_slot == key.slot;
                    }) != update_spec->aggregates.end();
                if (!Contains(node.inputs, key.slot) ||
                    (!group_key && !aggregate_result)) {
                    return Invalid(
                        "FINAL_ORDER key must be backed by group or aggregate state",
                        node.id);
                }
            }
            if (!Unique(expected_order_inputs) ||
                expected_order_inputs != node.inputs) {
                return Invalid(
                    "FINAL_ORDER resident inputs must exactly match its unique keys",
                    node.id);
            }
            if (spec.limit >= 0) {
                const auto limit = static_cast<uint64_t>(spec.limit);
                if (limit > budget.max_final_rows || spec.offset > budget.max_final_rows - limit)
                    return Invalid("FINAL_ORDER window exceeds the final-row budget", node.id);
            } else {
                if (!has_dynamic_having &&
                    group_states.at(update_spec->group_state_id)->max_groups >
                        budget.max_final_rows)
                    return Invalid("unbounded FINAL_ORDER requires a bounded group domain", node.id);
            }
            break;
        }
        case NativeStageKind::FINAL_PROJECT: {
            const auto &spec = graph.FinalProjects()[node.spec_index];
            std::vector<NativeSlotId> expected_inputs;
            expected_inputs.reserve(spec.input_slots.size() +
                                    spec.ratios.size() + 1);
            expected_inputs.push_back(spec.selected_group_id_slot);
            expected_inputs.insert(expected_inputs.end(), spec.input_slots.begin(),
                                   spec.input_slots.end());
            for (const auto &ratio : spec.ratios) {
                if (!Contains(expected_inputs, ratio.denominator_slot)) {
                    expected_inputs.push_back(ratio.denominator_slot);
                }
            }
            const NativeStageNode *order_node = nullptr;
            const NativeStageNode *update_node = nullptr;
            const NativeGroupUpdateStageSpec *update_spec = nullptr;
            if (node.data_dependencies.size() == 1) {
                auto order_index = stage_indices.find(node.data_dependencies[0]);
                if (order_index != stage_indices.end() &&
                    graph.Nodes()[order_index->second].kind ==
                        NativeStageKind::FINAL_ORDER) {
                    order_node = &graph.Nodes()[order_index->second];
                    if (order_node->data_dependencies.size() == 1) {
                        auto update_index = stage_indices.find(
                            order_node->data_dependencies[0]);
                        if (update_index != stage_indices.end() &&
                            graph.Nodes()[update_index->second].kind ==
                                NativeStageKind::GROUP_UPDATE) {
                            update_node =
                                &graph.Nodes()[update_index->second];
                            update_spec = &graph.GroupUpdates()[
                                update_node->spec_index];
                        }
                    }
                }
            }
            if (node.id != graph.Sink() || node.data_dependencies.size() != 1 ||
                !order_node || !node.state_dependencies.empty() ||
                spec.selected_group_id_slot == NATIVE_STAGE_INVALID_ID ||
                Contains(spec.input_slots, spec.selected_group_id_slot) ||
                expected_inputs != node.inputs ||
                spec.output_slots != node.outputs || spec.input_slots.empty() ||
                spec.input_slots.size() != spec.output_slots.size()) {
                return Invalid("FINAL_PROJECT stage violates the single-sink output contract", node.id);
            }
            const auto &order_spec = graph.FinalOrders()[order_node->spec_index];
            auto selector_producer = slot_producers.find(spec.selected_group_id_slot);
            if (selector_producer == slot_producers.end() ||
                selector_producer->second != order_node->id ||
                order_spec.output_group_id_slot != spec.selected_group_id_slot) {
                return Invalid(
                    "FINAL_PROJECT selector must be produced by its FINAL_ORDER dependency",
                    node.id);
            }
            std::vector<const NativeFinalProjectRatioSpec *> ratios_by_output(
                spec.output_slots.size(), nullptr);
            for (const auto &ratio : spec.ratios) {
                if (!update_spec || ratio.output_index >= spec.output_slots.size() ||
                    ratios_by_output[ratio.output_index] ||
                    ratio.numerator_slot !=
                        spec.input_slots[ratio.output_index] ||
                    !Contains(node.inputs, ratio.numerator_slot) ||
                    !Contains(node.inputs, ratio.denominator_slot)) {
                    return Invalid(
                        "FINAL_PROJECT ratio descriptor is inconsistent",
                        node.id);
                }
                const auto is_update_output = [&](NativeSlotId slot) {
                    return std::find_if(
                               update_spec->aggregates.begin(),
                               update_spec->aggregates.end(),
                               [&](const NativeStageAggregateSpec &aggregate) {
                                   return aggregate.output_slot == slot;
                               }) != update_spec->aggregates.end();
                };
                const auto &numerator =
                    slots.at(ratio.numerator_slot)->type;
                const auto &denominator =
                    slots.at(ratio.denominator_slot)->type;
                const auto &output =
                    slots.at(spec.output_slots[ratio.output_index])->type;
                if (!is_update_output(ratio.numerator_slot) ||
                    !is_update_output(ratio.denominator_slot) ||
                    !SameType(numerator, denominator) ||
                    numerator.logical_type != NativeStageLogicalType::DECIMAL ||
                    numerator.physical_type !=
                        NativeStagePhysicalType::INT128_RESULT ||
                    output.logical_type != NativeStageLogicalType::DOUBLE ||
                    output.physical_type != NativeStagePhysicalType::FLOAT64 ||
                    !output.nullable) {
                    return Invalid(
                        "FINAL_PROJECT ratio requires same-update DECIMAL INT128 inputs and nullable DOUBLE output",
                        node.id);
                }
                ratios_by_output[ratio.output_index] = &ratio;
            }
            for (size_t index = 0; index < spec.input_slots.size(); ++index) {
                if (!ratios_by_output[index] &&
                    !SameType(slots.at(spec.input_slots[index])->type,
                              slots.at(spec.output_slots[index])->type))
                    return Invalid("FINAL_PROJECT output type differs from its input", node.id);
            }
            break;
        }
        }
    }

    return NativeStageGraphValidationResult(true, std::string());
}

} // namespace tqex
} // namespace duckdb
