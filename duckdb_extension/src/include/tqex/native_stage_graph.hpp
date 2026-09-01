// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tqex {

using NativeStageId = uint32_t;
using NativeSlotId = uint32_t;
using NativeStateId = uint32_t;

static constexpr uint32_t NATIVE_STAGE_INVALID_ID = UINT32_MAX;

enum class NativeStageKind : uint8_t {
    SCAN,
    EVALUATE,
    HASH_BUILD,
    HASH_PROBE,
    GROUP_ENCODE,
    GROUP_UPDATE,
    FINAL_ORDER,
    FINAL_PROJECT,
};

enum class NativeStageLogicalType : uint8_t {
    BOOLEAN,
    INTEGER,
    BIGINT,
    HUGEINT,
    FLOAT,
    DOUBLE,
    DATE,
    TIMESTAMP,
    DECIMAL,
    VARCHAR,
};

enum class NativeStagePhysicalType : uint8_t {
    BOOL,
    INT32,
    INT64,
    FLOAT32,
    FLOAT64,
    STRING,
    // Final aggregate/result carrier only. NativeBatch does not currently
    // expose an INT128 column ABI, so validators prohibit resident use.
    INT128_RESULT,
};

enum class NativeStageJoinKind : uint8_t {
    INNER,
    SEMI,
};

// Describes when and from which side HASH_PROBE materializes its output.
// MATCHED_BUILD_ROWS is a deferred SEMI result: probes only mark resident
// build rows, then the stage emits every matched build row at most once after
// the probe input is exhausted.
enum class NativeHashProbeOutputMode : uint8_t {
    JOINED_ROWS,
    MATCHED_BUILD_ROWS,
};

enum class NativeStageAggregateKind : uint8_t {
    COUNT_STAR,
    COUNT_VALUE,
    SUM,
    MIN,
    MAX,
    AVG,
};

struct NativeStageSlotType {
    NativeStageSlotType(NativeStageLogicalType logical_type_p,
                        NativeStagePhysicalType physical_type_p,
                        bool nullable_p, uint8_t decimal_width_p = 0,
                        uint8_t decimal_scale_p = 0);

    const NativeStageLogicalType logical_type;
    const NativeStagePhysicalType physical_type;
    const bool nullable;
    const uint8_t decimal_width;
    const uint8_t decimal_scale;
};

struct NativeTypedSlot {
    NativeTypedSlot(NativeSlotId id_p, NativeStageSlotType type_p);

    const NativeSlotId id;
    const NativeStageSlotType type;
};

struct NativeStageNode {
    NativeStageNode(NativeStageId id_p, NativeStageKind kind_p,
                    std::vector<NativeStageId> data_dependencies_p,
                    std::vector<NativeStateId> state_dependencies_p,
                    std::vector<NativeSlotId> inputs_p,
                    std::vector<NativeSlotId> outputs_p,
                    uint32_t spec_index_p);

    const NativeStageId id;
    const NativeStageKind kind;
    const std::vector<NativeStageId> data_dependencies;
    const std::vector<NativeStateId> state_dependencies;
    const std::vector<NativeSlotId> inputs;
    const std::vector<NativeSlotId> outputs;
    const uint32_t spec_index;
};

struct NativeScanStageSpec {
    NativeScanStageSpec(uint32_t scan_index_p,
                        std::vector<NativeSlotId> output_slots_p,
                        uint64_t morsel_rows_p, uint64_t string_bytes_p);

    const uint32_t scan_index;
    const std::vector<NativeSlotId> output_slots;
    const uint64_t morsel_rows;
    const uint64_t string_bytes;
};

struct NativeEvaluateStageSpec {
    NativeEvaluateStageSpec(std::vector<NativeSlotId> input_slots_p,
                            std::vector<NativeSlotId> output_slots_p,
                            NativeSlotId predicate_slot_p,
                            bool intersect_selection_p,
                            uint32_t instruction_count_p);

    const std::vector<NativeSlotId> input_slots;
    const std::vector<NativeSlotId> output_slots;
    const NativeSlotId predicate_slot;
    const bool intersect_selection;
    const uint32_t instruction_count;
};

struct NativeHashBuildStageSpec {
    NativeHashBuildStageSpec(NativeStateId state_id_p,
                             NativeStageJoinKind join_kind_p,
                             bool probe_is_left_p,
                             std::vector<NativeSlotId> key_slots_p,
                             std::vector<NativeSlotId> payload_slots_p,
                             uint64_t initial_capacity_p,
                             uint64_t max_build_rows_p);

    const NativeStateId state_id;
    const NativeStageJoinKind join_kind;
    const bool probe_is_left;
    const std::vector<NativeSlotId> key_slots;
    const std::vector<NativeSlotId> payload_slots;
    const uint64_t initial_capacity;
    const uint64_t max_build_rows;
};

struct NativeHashProbeStageSpec {
    NativeHashProbeStageSpec(NativeStateId state_id_p,
                             std::vector<NativeSlotId> key_slots_p,
                             std::vector<NativeSlotId> probe_payload_slots_p,
                             std::vector<NativeSlotId> build_payload_slots_p,
                             std::vector<NativeSlotId> output_slots_p,
                             NativeHashProbeOutputMode output_mode_p =
                                 NativeHashProbeOutputMode::JOINED_ROWS);

    const NativeStateId state_id;
    const std::vector<NativeSlotId> key_slots;
    const std::vector<NativeSlotId> probe_payload_slots;
    const std::vector<NativeSlotId> build_payload_slots;
    const std::vector<NativeSlotId> output_slots;
    const NativeHashProbeOutputMode output_mode;
};

struct NativeGroupEncodeStageSpec {
    NativeGroupEncodeStageSpec(NativeStateId state_id_p,
                               std::vector<NativeSlotId> key_slots_p,
                               NativeSlotId group_id_slot_p,
                               uint64_t max_groups_p);

    const NativeStateId state_id;
    const std::vector<NativeSlotId> key_slots;
    const NativeSlotId group_id_slot;
    const uint64_t max_groups;
};

struct NativeStageAggregateSpec {
    NativeStageAggregateSpec(NativeStageAggregateKind kind_p,
                             NativeSlotId input_slot_p,
                             NativeSlotId output_slot_p);

    const NativeStageAggregateKind kind;
    const NativeSlotId input_slot;
    const NativeSlotId output_slot;
};

struct NativeGroupUpdateStageSpec {
    NativeGroupUpdateStageSpec(NativeStateId state_id_p,
                               NativeStateId group_state_id_p,
                               NativeSlotId group_id_slot_p,
                               std::vector<NativeStageAggregateSpec> aggregates_p);

    const NativeStateId state_id;
    const NativeStateId group_state_id;
    const NativeSlotId group_id_slot;
    const std::vector<NativeStageAggregateSpec> aggregates;
};

struct NativeStageOrderKeySpec {
    NativeStageOrderKeySpec(NativeSlotId slot_p, bool descending_p,
                            bool nulls_first_p);

    const NativeSlotId slot;
    const bool descending;
    const bool nulls_first;
};

struct NativeFinalOrderStageSpec {
    NativeFinalOrderStageSpec(std::vector<NativeStageOrderKeySpec> keys_p,
                              NativeSlotId output_group_id_slot_p,
                              int64_t limit_p, uint64_t offset_p,
                              bool resident_p);

    const std::vector<NativeStageOrderKeySpec> keys;
    const NativeSlotId output_group_id_slot;
    const int64_t limit;
    const uint64_t offset;
    const bool resident;
};

struct NativeFinalProjectStageSpec {
    NativeFinalProjectStageSpec(NativeSlotId selected_group_id_slot_p,
                                std::vector<NativeSlotId> input_slots_p,
                                std::vector<NativeSlotId> output_slots_p);

    // Control selector produced by FINAL_ORDER. It chooses and orders rows but
    // is not itself part of the public result projection.
    const NativeSlotId selected_group_id_slot;
    const std::vector<NativeSlotId> input_slots;
    const std::vector<NativeSlotId> output_slots;
};

struct NativeStageGraphBudget {
    NativeStageGraphBudget(uint32_t max_stages_p, uint32_t max_slots_p,
                           uint32_t max_states_p, uint64_t max_morsel_rows_p,
                           uint64_t max_string_bytes_p,
                           uint64_t max_build_rows_p,
                           uint64_t max_groups_p,
                           uint64_t max_final_rows_p,
                           uint64_t max_live_resident_bytes_p);

    const uint32_t max_stages;
    const uint32_t max_slots;
    const uint32_t max_states;
    const uint64_t max_morsel_rows;
    const uint64_t max_string_bytes;
    const uint64_t max_build_rows;
    const uint64_t max_groups;
    const uint64_t max_final_rows;
    // Runtime hard budget across simultaneously live resident batches/states.
    const uint64_t max_live_resident_bytes;
};

class NativeStageGraph {
public:
    NativeStageGraph(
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
        NativeStageId sink_p, NativeStageGraphBudget budget_p);

    const std::vector<NativeTypedSlot> &Slots() const;
    const std::vector<NativeStageNode> &Nodes() const;
    const std::vector<NativeScanStageSpec> &Scans() const;
    const std::vector<NativeEvaluateStageSpec> &Evaluations() const;
    const std::vector<NativeHashBuildStageSpec> &HashBuilds() const;
    const std::vector<NativeHashProbeStageSpec> &HashProbes() const;
    const std::vector<NativeGroupEncodeStageSpec> &GroupEncodes() const;
    const std::vector<NativeGroupUpdateStageSpec> &GroupUpdates() const;
    const std::vector<NativeFinalOrderStageSpec> &FinalOrders() const;
    const std::vector<NativeFinalProjectStageSpec> &FinalProjects() const;
    NativeStageId Sink() const;
    const NativeStageGraphBudget &Budget() const;

private:
    const std::vector<NativeTypedSlot> slots;
    const std::vector<NativeStageNode> nodes;
    const std::vector<NativeScanStageSpec> scans;
    const std::vector<NativeEvaluateStageSpec> evaluations;
    const std::vector<NativeHashBuildStageSpec> hash_builds;
    const std::vector<NativeHashProbeStageSpec> hash_probes;
    const std::vector<NativeGroupEncodeStageSpec> group_encodes;
    const std::vector<NativeGroupUpdateStageSpec> group_updates;
    const std::vector<NativeFinalOrderStageSpec> final_orders;
    const std::vector<NativeFinalProjectStageSpec> final_projects;
    const NativeStageId sink;
    const NativeStageGraphBudget budget;
};

struct NativeStageGraphValidationResult {
    NativeStageGraphValidationResult(bool valid_p, std::string error_p,
                                     NativeStageId stage_id_p = NATIVE_STAGE_INVALID_ID);

    const bool valid;
    const std::string error;
    const NativeStageId stage_id;
};

NativeStageGraphValidationResult ValidateNativeStageGraph(
    const NativeStageGraph &graph);

// Returns the next contiguous input slice that fits the remaining row
// capacity of a bounded morsel. A zero result indicates invalid arguments or
// that the caller must flush a full morsel before retrying.
uint64_t NativeStageNextMorselSliceRows(uint64_t input_rows_remaining,
                                        uint64_t current_morsel_rows,
                                        uint64_t max_morsel_rows);

} // namespace tqex
} // namespace duckdb
