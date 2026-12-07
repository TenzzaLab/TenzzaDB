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
    GROUP_LOOKUP,
    GLOBAL_AGGREGATE,
    FINAL_ORDER,
    FINAL_PROJECT,
    SCALAR_BROADCAST,
    ROW_TOP_N,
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
    LEFT,
    SEMI,
    ANTI,
};

enum class NativeJoinKeyLayout : uint8_t {
    GENERIC_HASH,
    UNIQUE_SORTED,
    DENSE_UNIQUE,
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
    COUNT_DISTINCT,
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
                             uint64_t max_build_rows_p,
                             NativeJoinKeyLayout key_layout_p =
                                 NativeJoinKeyLayout::GENERIC_HASH,
                             int64_t dense_min_key_p = 0,
                             int64_t dense_max_key_p = -1,
                             int64_t max_dense_key_range_p = 0);

    const NativeStateId state_id;
    const NativeStageJoinKind join_kind;
    const bool probe_is_left;
    const std::vector<NativeSlotId> key_slots;
    const std::vector<NativeSlotId> payload_slots;
    const uint64_t initial_capacity;
    const uint64_t max_build_rows;
    const NativeJoinKeyLayout key_layout;
    const int64_t dense_min_key;
    const int64_t dense_max_key;
    const int64_t max_dense_key_range;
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

enum class NativeRepresentativePayloadMode : uint8_t {
    NONE,
    PROVEN_DETERMINANT,
    RUNTIME_EXACT,
};

struct NativeGroupEncodeStageSpec {
    NativeGroupEncodeStageSpec(NativeStateId state_id_p,
                               std::vector<NativeSlotId> key_slots_p,
                               NativeSlotId group_id_slot_p,
                               uint64_t max_groups_p);
    NativeGroupEncodeStageSpec(
        NativeStateId state_id_p,
        std::vector<NativeSlotId> identity_key_slots_p,
        std::vector<NativeSlotId> representative_payload_slots_p,
        NativeRepresentativePayloadMode representative_mode_p,
        NativeSlotId group_id_slot_p, uint64_t max_groups_p);

    const NativeStateId state_id;
    // Compatibility alias for identity_key_slots. Existing full-key plans and
    // runtime code continue to consume key_slots while representative-aware
    // paths use the explicit role names below.
    const std::vector<NativeSlotId> key_slots;
    const std::vector<NativeSlotId> identity_key_slots;
    const std::vector<NativeSlotId> representative_payload_slots;
    const NativeRepresentativePayloadMode representative_mode;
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
                               std::vector<NativeStageAggregateSpec> aggregates_p,
                               uint64_t max_distinct_pairs_p = 0);

    const NativeStateId state_id;
    const NativeStateId group_state_id;
    const NativeSlotId group_id_slot;
    const std::vector<NativeStageAggregateSpec> aggregates;
    const uint64_t max_distinct_pairs;
};

struct NativeGroupLookupSumPredicateSpec {
    NativeGroupLookupSumPredicateSpec(uint32_t aggregate_index_p,
                                      uint64_t constant_lower_p,
                                      int64_t constant_upper_p,
                                      NativeSlotId output_slot_p);

    const uint32_t aggregate_index;
    const uint64_t constant_lower;
    const int64_t constant_upper;
    const NativeSlotId output_slot;
};

struct NativeGroupLookupSumMaxPredicateSpec {
    NativeGroupLookupSumMaxPredicateSpec(uint32_t aggregate_index_p,
                                         NativeSlotId output_slot_p);

    const uint32_t aggregate_index;
    const NativeSlotId output_slot;
};

struct NativeGroupLookupScaledSumPredicateSpec {
    NativeGroupLookupScaledSumPredicateSpec(
        uint32_t aggregate_index_p, NativeSlotId probe_slot_p,
        uint64_t probe_multiplier_p, uint64_t sum_multiplier_p,
        NativeSlotId output_slot_p);

    const uint32_t aggregate_index;
    const NativeSlotId probe_slot;
    const uint64_t probe_multiplier;
    const uint64_t sum_multiplier;
    const NativeSlotId output_slot;
};

struct NativeGroupLookupStageSpec {
    NativeGroupLookupStageSpec(
        NativeStateId group_state_id_p,
        NativeStateId aggregate_state_id_p, NativeSlotId key_slot_p,
        NativeSlotId group_id_slot_p,
        std::vector<uint32_t> aggregate_indices_p,
        std::vector<NativeSlotId> aggregate_output_slots_p,
        std::vector<NativeGroupLookupSumPredicateSpec> sum_predicates_p = {},
        bool intersect_selection_p = false,
        std::vector<NativeGroupLookupSumMaxPredicateSpec>
            sum_max_predicates_p = {},
        std::vector<NativeSlotId> composite_key_slots_p = {},
        std::vector<NativeGroupLookupScaledSumPredicateSpec>
            scaled_sum_predicates_p = {});

    const NativeStateId group_state_id;
    const NativeStateId aggregate_state_id;
    const NativeSlotId key_slot;
    const NativeSlotId group_id_slot;
    const std::vector<uint32_t> aggregate_indices;
    const std::vector<NativeSlotId> aggregate_output_slots;
    const std::vector<NativeGroupLookupSumPredicateSpec> sum_predicates;
    const bool intersect_selection;
    const std::vector<NativeGroupLookupSumMaxPredicateSpec>
        sum_max_predicates;
    const std::vector<NativeSlotId> composite_key_slots;
    const std::vector<NativeGroupLookupScaledSumPredicateSpec>
        scaled_sum_predicates;
};

struct NativeGlobalAggregateStageSpec {
    NativeGlobalAggregateStageSpec(NativeStageAggregateKind kind_p,
                                   NativeSlotId input_slot_p,
                                   NativeSlotId output_slot_p,
                                   double final_divisor_p,
                                   NativeStateId state_id_p =
                                       NATIVE_STAGE_INVALID_ID);

    const NativeStageAggregateKind kind;
    const NativeSlotId input_slot;
    const NativeSlotId output_slot;
    const double final_divisor;
    const NativeStateId state_id;
};

struct NativeScalarBroadcastStageSpec {
    NativeScalarBroadcastStageSpec(NativeStateId state_id_p,
                                   NativeSlotId output_slot_p);

    const NativeStateId state_id;
    const NativeSlotId output_slot;
};

struct NativeStageOrderKeySpec {
    NativeStageOrderKeySpec(NativeSlotId slot_p, bool descending_p,
                            bool nulls_first_p);

    const NativeSlotId slot;
    const bool descending;
    const bool nulls_first;
};

struct NativeRowTopNStageSpec {
    NativeRowTopNStageSpec(
        NativeStateId state_id_p,
        std::vector<NativeStageOrderKeySpec> keys_p,
        std::vector<NativeSlotId> payload_slots_p,
        int64_t limit_p, uint64_t offset_p, uint64_t max_input_rows_p,
        uint64_t max_live_payload_bytes_p,
        NativeStateId constant_group_state_id_p = NATIVE_STAGE_INVALID_ID,
        NativeStateId constant_aggregate_state_id_p =
            NATIVE_STAGE_INVALID_ID,
        uint32_t constant_aggregate_index_p = UINT32_MAX,
        NativeSlotId constant_output_slot_p = NATIVE_STAGE_INVALID_ID,
        bool require_full_window_p = false);

    const NativeStateId state_id;
    const std::vector<NativeStageOrderKeySpec> keys;
    const std::vector<NativeSlotId> payload_slots;
    const int64_t limit;
    const uint64_t offset;
    const uint64_t max_input_rows;
    const uint64_t max_live_payload_bytes;
    const NativeStateId constant_group_state_id;
    const NativeStateId constant_aggregate_state_id;
    const uint32_t constant_aggregate_index;
    const NativeSlotId constant_output_slot;
    const bool require_full_window;
};

struct NativeFinalOrderStageSpec {
    NativeFinalOrderStageSpec(std::vector<NativeStageOrderKeySpec> keys_p,
                              NativeSlotId output_group_id_slot_p,
                              int64_t limit_p, uint64_t offset_p,
                              bool resident_p,
                              uint32_t having_sum_aggregate_index_p = UINT32_MAX,
                              NativeStateId having_global_state_id_p =
                                  NATIVE_STAGE_INVALID_ID,
                              uint64_t having_numerator_p = 0,
                              uint64_t having_denominator_p = 1);

    const std::vector<NativeStageOrderKeySpec> keys;
    const NativeSlotId output_group_id_slot;
    const int64_t limit;
    const uint64_t offset;
    const bool resident;
    // Optional exact HAVING SUM(group) > SUM(all) * numerator / denominator.
    // Both sums use signed INT128 carriers; the runtime derives the constant
    // threshold once, then reuses the grouped v8 resident predicate gather.
    const uint32_t having_sum_aggregate_index;
    const NativeStateId having_global_state_id;
    const uint64_t having_numerator;
    const uint64_t having_denominator;
};

struct NativeFinalProjectRatioSpec {
    NativeFinalProjectRatioSpec(uint32_t output_index_p,
                                NativeSlotId numerator_slot_p,
                                NativeSlotId denominator_slot_p);

    const uint32_t output_index;
    const NativeSlotId numerator_slot;
    const NativeSlotId denominator_slot;
};

struct NativeFinalProjectStageSpec {
    NativeFinalProjectStageSpec(NativeSlotId selected_group_id_slot_p,
                                std::vector<NativeSlotId> input_slots_p,
                                std::vector<NativeSlotId> output_slots_p,
                                std::vector<NativeFinalProjectRatioSpec> ratios_p = {});

    // Control selector produced by FINAL_ORDER. It chooses and orders rows but
    // is not itself part of the public result projection.
    const NativeSlotId selected_group_id_slot;
    const std::vector<NativeSlotId> input_slots;
    const std::vector<NativeSlotId> output_slots;
    const std::vector<NativeFinalProjectRatioSpec> ratios;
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
        NativeStageId sink_p, NativeStageGraphBudget budget_p,
        std::vector<NativeScalarBroadcastStageSpec> scalar_broadcasts_p = {},
        std::vector<NativeRowTopNStageSpec> row_topns_p = {});

    NativeStageGraph(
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
        std::vector<NativeScalarBroadcastStageSpec> scalar_broadcasts_p = {},
        std::vector<NativeRowTopNStageSpec> row_topns_p = {});

    const std::vector<NativeTypedSlot> &Slots() const;
    const std::vector<NativeStageNode> &Nodes() const;
    const std::vector<NativeScanStageSpec> &Scans() const;
    const std::vector<NativeEvaluateStageSpec> &Evaluations() const;
    const std::vector<NativeHashBuildStageSpec> &HashBuilds() const;
    const std::vector<NativeHashProbeStageSpec> &HashProbes() const;
    const std::vector<NativeGroupEncodeStageSpec> &GroupEncodes() const;
    const std::vector<NativeGroupUpdateStageSpec> &GroupUpdates() const;
    const std::vector<NativeGroupLookupStageSpec> &GroupLookups() const;
    const std::vector<NativeGlobalAggregateStageSpec> &GlobalAggregates() const;
    const std::vector<NativeScalarBroadcastStageSpec> &ScalarBroadcasts() const;
    const std::vector<NativeRowTopNStageSpec> &RowTopNs() const;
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
    const std::vector<NativeGroupLookupStageSpec> group_lookups;
    const std::vector<NativeGlobalAggregateStageSpec> global_aggregates;
    const std::vector<NativeScalarBroadcastStageSpec> scalar_broadcasts;
    const std::vector<NativeRowTopNStageSpec> row_topns;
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
