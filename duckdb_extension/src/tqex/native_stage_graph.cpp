// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_stage_graph.hpp"

#include <algorithm>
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
    uint64_t max_build_rows_p)
    : state_id(state_id_p), join_kind(join_kind_p),
      probe_is_left(probe_is_left_p), key_slots(std::move(key_slots_p)),
      payload_slots(std::move(payload_slots_p)),
      initial_capacity(initial_capacity_p), max_build_rows(max_build_rows_p) {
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
    : state_id(state_id_p), key_slots(std::move(key_slots_p)),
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
    std::vector<NativeStageAggregateSpec> aggregates_p)
    : state_id(state_id_p), group_state_id(group_state_id_p),
      group_id_slot(group_id_slot_p), aggregates(std::move(aggregates_p)) {
}

NativeStageOrderKeySpec::NativeStageOrderKeySpec(NativeSlotId slot_p,
                                                 bool descending_p,
                                                 bool nulls_first_p)
    : slot(slot_p), descending(descending_p), nulls_first(nulls_first_p) {
}

NativeFinalOrderStageSpec::NativeFinalOrderStageSpec(
    std::vector<NativeStageOrderKeySpec> keys_p,
    NativeSlotId output_group_id_slot_p, int64_t limit_p, uint64_t offset_p,
    bool resident_p)
    : keys(std::move(keys_p)), output_group_id_slot(output_group_id_slot_p),
      limit(limit_p), offset(offset_p), resident(resident_p) {
}

NativeFinalProjectStageSpec::NativeFinalProjectStageSpec(
    NativeSlotId selected_group_id_slot_p,
    std::vector<NativeSlotId> input_slots_p,
    std::vector<NativeSlotId> output_slots_p)
    : selected_group_id_slot(selected_group_id_slot_p),
      input_slots(std::move(input_slots_p)),
      output_slots(std::move(output_slots_p)) {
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
    NativeStageId sink_p, NativeStageGraphBudget budget_p)
    : slots(std::move(slots_p)), nodes(std::move(nodes_p)),
      scans(std::move(scans_p)), evaluations(std::move(evaluations_p)),
      hash_builds(std::move(hash_builds_p)),
      hash_probes(std::move(hash_probes_p)),
      group_encodes(std::move(group_encodes_p)),
      group_updates(std::move(group_updates_p)),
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
constexpr uint64_t ABSOLUTE_MAX_MORSEL_ROWS = 2ULL * 1024ULL * 1024ULL;
constexpr uint64_t ABSOLUTE_MAX_STRING_BYTES = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t ABSOLUTE_MAX_BUILD_ROWS = 10ULL * 1024ULL * 1024ULL;
constexpr uint64_t ABSOLUTE_MAX_GROUPS = 10ULL * 1024ULL * 1024ULL;
// Physical sources return one DuckDB vector per one-shot stage graph.
constexpr uint64_t ABSOLUTE_MAX_FINAL_ROWS = 2048;
constexpr uint64_t ABSOLUTE_MAX_LIVE_BYTES = 6ULL * 1024ULL * 1024ULL * 1024ULL;

NativeStageGraphValidationResult Invalid(const std::string &message,
                                         NativeStageId stage_id = NATIVE_STAGE_INVALID_ID) {
    return NativeStageGraphValidationResult(false, message, stage_id);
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
    std::unordered_map<NativeStateId, uint32_t> hash_probe_consumers;
    std::vector<uint32_t> spec_uses_scan(graph.Scans().size(), 0);
    std::vector<uint32_t> spec_uses_evaluate(graph.Evaluations().size(), 0);
    std::vector<uint32_t> spec_uses_build(graph.HashBuilds().size(), 0);
    std::vector<uint32_t> spec_uses_probe(graph.HashProbes().size(), 0);
    std::vector<uint32_t> spec_uses_encode(graph.GroupEncodes().size(), 0);
    std::vector<uint32_t> spec_uses_update(graph.GroupUpdates().size(), 0);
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
            if (++data_consumers[found->second] > 1) {
                return Invalid("first-slice stage graph forbids data fan-out", dependency);
            }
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
    size_t sink_count = 0;
    NativeStageId discovered_sink = NATIVE_STAGE_INVALID_ID;
    for (size_t index = 0; index < outgoing.size(); ++index) {
        if (outgoing[index] == 0) {
            sink_count++;
            discovered_sink = graph.Nodes()[index].id;
        }
    }
    if (sink_count != 1 || discovered_sink != graph.Sink() ||
        graph.Nodes()[stage_indices.at(graph.Sink())].kind != NativeStageKind::FINAL_PROJECT) {
        return Invalid("stage graph must have one declared FINAL_PROJECT sink");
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
    for (size_t index = 0; index < graph.Nodes().size(); ++index) {
        const auto &node = graph.Nodes()[index];
        for (auto input : node.inputs) {
            auto slot = slots.find(input);
            auto producer = slot_producers.find(input);
            if (slot == slots.end() || producer == slot_producers.end()) {
                return Invalid("stage graph input has no declared typed producer", node.id);
            }
            const auto producer_index = stage_indices.at(producer->second);
            if (producer_index == index || !is_data_ancestor(producer_index, index)) {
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
                node.kind != NativeStageKind::FINAL_PROJECT) {
                return Invalid(
                    "INT128 result-only slots may only be produced by GROUP_UPDATE or FINAL_PROJECT",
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
            kind != NativeStageKind::HASH_PROBE) {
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
        if (data_parents[index].size() != 1 ||
            !is_streamable(data_parents[index][0])) {
            return Invalid(
                "blocking HASH_BUILD/GROUP_ENCODE input must be a SCAN/EVALUATE/HASH_PROBE streaming chain",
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
                dependency_kind == NativeStageKind::HASH_PROBE;
            const bool supported_shape =
                (spec.join_kind == NativeStageJoinKind::INNER &&
                 spec.probe_is_left) ||
                (spec.join_kind == NativeStageJoinKind::SEMI &&
                 !spec.probe_is_left && !spec.payload_slots.empty());
            if (node.data_dependencies.size() != 1 || !node.state_dependencies.empty() ||
                !node.outputs.empty() || !supported_shape || !streamable_input ||
                spec.key_slots.empty() || spec.key_slots.size() > 8 ||
                spec.initial_capacity > spec.max_build_rows || spec.max_build_rows == 0 ||
                spec.max_build_rows > ABSOLUTE_MAX_BUILD_ROWS) {
                return Invalid("HASH_BUILD stage violates its supported INNER or build-output SEMI contract", node.id);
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
            const bool joined_rows =
                build != join_states.end() &&
                build->second->join_kind == NativeStageJoinKind::INNER &&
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
            if (node.data_dependencies.size() != 1 || node.state_dependencies.size() != 1 ||
                node.state_dependencies[0] != spec.state_id || build == join_states.end() ||
                spec.key_slots.size() != build->second->key_slots.size() ||
                spec.output_slots != node.outputs ||
                (!joined_rows && !matched_build_rows) ||
                spec.build_payload_slots != build->second->payload_slots) {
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
                if (!SameType(slots.at(input)->type, slots.at(spec.output_slots[output_index++])->type))
                    return Invalid("HASH_PROBE build payload output type differs", node.id);
            }
            break;
        }
        case NativeStageKind::GROUP_ENCODE: {
            const auto &spec = graph.GroupEncodes()[node.spec_index];
            if (node.data_dependencies.size() != 1 || !node.state_dependencies.empty() ||
                spec.key_slots.empty() || spec.key_slots.size() > 8 || spec.max_groups == 0 ||
                spec.max_groups > budget.max_groups || node.outputs.size() != 1 ||
                node.outputs[0] != spec.group_id_slot ||
                slots.at(spec.group_id_slot)->type.logical_type != NativeStageLogicalType::BIGINT ||
                slots.at(spec.group_id_slot)->type.physical_type != NativeStagePhysicalType::INT64 ||
                slots.at(spec.group_id_slot)->type.nullable) {
                return Invalid("GROUP_ENCODE stage violates its key or dense-id contract", node.id);
            }
            for (auto key : spec.key_slots) {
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
            }
            break;
        }
        case NativeStageKind::GROUP_UPDATE: {
            const auto &spec = graph.GroupUpdates()[node.spec_index];
            if (node.data_dependencies.size() != 1 || node.state_dependencies.size() != 1 ||
                node.state_dependencies[0] != spec.group_state_id ||
                group_states.find(spec.group_state_id) == group_states.end() ||
                spec.aggregates.empty() || spec.group_id_slot != group_states.at(spec.group_state_id)->group_id_slot ||
                !Contains(node.inputs, spec.group_id_slot) || node.outputs.size() != spec.aggregates.size()) {
                return Invalid("GROUP_UPDATE stage violates its state or aggregate contract", node.id);
            }
            for (size_t aggregate = 0; aggregate < spec.aggregates.size(); ++aggregate) {
                const auto &item = spec.aggregates[aggregate];
                if (item.output_slot != node.outputs[aggregate]) return Invalid("GROUP_UPDATE output ordering differs from aggregate specs", node.id);
                if (item.kind != NativeStageAggregateKind::COUNT_STAR && !Contains(node.inputs, item.input_slot))
                    return Invalid("GROUP_UPDATE aggregate input is unavailable", node.id);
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
                        input_type->logical_type == NativeStageLogicalType::DECIMAL ||
                        output_type.logical_type != NativeStageLogicalType::DOUBLE ||
                        output_type.physical_type != NativeStagePhysicalType::FLOAT64 ||
                        !output_type.nullable)
                        return Invalid("GROUP_UPDATE AVG requires a nullable DOUBLE result over a numeric batch input", node.id);
                    break;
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
            if (!update_node || !update_spec ||
                node.state_dependencies.size() != 2 ||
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
            std::vector<NativeSlotId> expected_order_inputs;
            expected_order_inputs.reserve(spec.keys.size());
            for (const auto &key : spec.keys) {
                expected_order_inputs.push_back(key.slot);
                const bool group_key = Contains(group_spec.key_slots, key.slot);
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
                if (group_states.at(update_spec->group_state_id)->max_groups >
                    budget.max_final_rows)
                    return Invalid("unbounded FINAL_ORDER requires a bounded group domain", node.id);
            }
            break;
        }
        case NativeStageKind::FINAL_PROJECT: {
            const auto &spec = graph.FinalProjects()[node.spec_index];
            std::vector<NativeSlotId> expected_inputs;
            expected_inputs.reserve(spec.input_slots.size() + 1);
            expected_inputs.push_back(spec.selected_group_id_slot);
            expected_inputs.insert(expected_inputs.end(), spec.input_slots.begin(),
                                   spec.input_slots.end());
            const NativeStageNode *order_node = nullptr;
            if (node.data_dependencies.size() == 1) {
                auto order_index = stage_indices.find(node.data_dependencies[0]);
                if (order_index != stage_indices.end() &&
                    graph.Nodes()[order_index->second].kind ==
                        NativeStageKind::FINAL_ORDER) {
                    order_node = &graph.Nodes()[order_index->second];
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
            for (size_t index = 0; index < spec.input_slots.size(); ++index) {
                if (!SameType(slots.at(spec.input_slots[index])->type,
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
