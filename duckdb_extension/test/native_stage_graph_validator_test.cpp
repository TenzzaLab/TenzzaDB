// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_stage_graph.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

using namespace duckdb::tqex;

namespace {

NativeStageSlotType Bigint(bool nullable = false) {
    return NativeStageSlotType(NativeStageLogicalType::BIGINT,
                               NativeStagePhysicalType::INT64, nullable);
}

NativeStageSlotType Integer(bool nullable = false) {
    return NativeStageSlotType(NativeStageLogicalType::INTEGER,
                               NativeStagePhysicalType::INT32, nullable);
}

NativeStageSlotType Hugeint(bool nullable = true) {
    return NativeStageSlotType(NativeStageLogicalType::HUGEINT,
                               NativeStagePhysicalType::INT128_RESULT,
                               nullable);
}

NativeStageSlotType Boolean(bool nullable = false) {
    return NativeStageSlotType(NativeStageLogicalType::BOOLEAN,
                               NativeStagePhysicalType::BOOL, nullable);
}

NativeStageSlotType Varchar(bool nullable = false) {
    return NativeStageSlotType(NativeStageLogicalType::VARCHAR,
                               NativeStagePhysicalType::STRING, nullable);
}

NativeStageSlotType Decimal15_2(bool nullable = false) {
    return NativeStageSlotType(NativeStageLogicalType::DECIMAL,
                               NativeStagePhysicalType::INT64, nullable, 15, 2);
}

NativeStageSlotType Decimal38_2(bool nullable = true) {
    return NativeStageSlotType(NativeStageLogicalType::DECIMAL,
                               NativeStagePhysicalType::INT128_RESULT,
                               nullable, 38, 2);
}

NativeStageSlotType Double(bool nullable = false) {
    return NativeStageSlotType(NativeStageLogicalType::DOUBLE,
                               NativeStagePhysicalType::FLOAT64, nullable);
}

struct GraphFaults {
    bool mismatched_probe_key = false;
    bool nonresident_order = false;
    bool data_fanout = false;
    bool cycle = false;
    bool build_over_budget = false;
    bool order_uses_int128_result = false;
    bool order_uses_raw_batch_slot = false;
    bool bad_sum_output = false;
    bool nullable_join_output_mismatch = false;
    bool empty_join_keys = false;
    bool duplicate_stage_id = false;
    bool missing_data_dominance = false;
    bool extra_sink = false;
    bool orphan_selector = false;
    bool mismatched_selector = false;
    bool wrong_order_state = false;
    bool omitted_order_state = false;
    bool sentinel_stage_id = false;
    bool sentinel_slot_id = false;
    bool slot_id_over_budget = false;
    bool sentinel_state_id = false;
    bool sentinel_sink_id = false;
    bool semi_build_output = false;
    bool semi_probe_payload = false;
    bool semi_wrong_output_mode = false;
    bool semi_wrong_orientation = false;
    bool left_join = false;
    bool anti_probe_output = false;
    bool anti_includes_build_output = false;
    bool anti_wrong_output_mode = false;
    bool anti_wrong_orientation = false;
    bool final_rows_over_vector = false;
    bool count_distinct = false;
    bool missing_distinct_cap = false;
    bool representative_payload = false;
    bool representative_mode_none = false;
    bool representative_empty_identity = false;
    bool representative_bad_type = false;
    NativeJoinKeyLayout join_key_layout =
        NativeJoinKeyLayout::GENERIC_HASH;
    int64_t dense_min_key = 0;
    int64_t dense_max_key = -1;
    int64_t max_dense_key_range = 0;
    bool multiple_build_keys = false;
    bool multiple_probe_keys = false;
};

NativeStageGraph MakeGraph(const GraphFaults &faults = GraphFaults()) {
    const NativeSlotId grouped_payload_slot =
        faults.semi_build_output ? 6U : 5U;
    std::vector<NativeTypedSlot> slots;
    slots.emplace_back(faults.sentinel_slot_id ? NATIVE_STAGE_INVALID_ID : 1,
                       Bigint());
    slots.emplace_back(2, Varchar(!faults.left_join));
    slots.emplace_back(
        3, faults.mismatched_probe_key
               ? NativeStageSlotType(NativeStageLogicalType::INTEGER,
                                     NativeStagePhysicalType::INT32, false)
               : Bigint());
    slots.emplace_back(4, Varchar());
    slots.emplace_back(5, Varchar());
    slots.emplace_back(6, Varchar(!faults.nullable_join_output_mismatch));
    slots.emplace_back(7, Integer());
    slots.emplace_back(8, Bigint());
    slots.emplace_back(9, faults.count_distinct || faults.bad_sum_output
                              ? Bigint()
                              : Hugeint());
    slots.emplace_back(10, Bigint());
    slots.emplace_back(11, Varchar(faults.semi_build_output));
    if (faults.representative_bad_type) {
        slots.emplace_back(12, Double());
    }
    // Sparse but live: runtime maps are budget-indexed, not sized from the
    // declared slot count or largest observed id.
    slots.emplace_back(31, faults.count_distinct || faults.bad_sum_output
                               ? Bigint()
                               : Hugeint());
    if (faults.extra_sink) {
        slots.emplace_back(13, Bigint());
    }
    if (faults.slot_id_over_budget) {
        slots.emplace_back(32, Bigint());
    }

    std::vector<NativeStageNode> nodes;
    nodes.emplace_back(faults.sentinel_stage_id ? NATIVE_STAGE_INVALID_ID : 0,
                       NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {1, 2}, 0);
    nodes.emplace_back(1, NativeStageKind::HASH_BUILD,
                       std::vector<NativeStageId> {0},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {1, 2},
                       std::vector<NativeSlotId> {}, 0);
    nodes.emplace_back(2, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {3, 4}, 1);
    nodes.emplace_back(3, NativeStageKind::HASH_PROBE,
                       std::vector<NativeStageId> {2},
                       std::vector<NativeStateId> {100},
                       std::vector<NativeSlotId> {3, 4},
                       faults.semi_build_output
                           ? std::vector<NativeSlotId> {6}
                           : faults.anti_probe_output &&
                                     !faults.anti_includes_build_output
                                 ? std::vector<NativeSlotId> {5}
                           : std::vector<NativeSlotId> {5, 6},
                       0);
    nodes.emplace_back(4, NativeStageKind::EVALUATE,
                       std::vector<NativeStageId> {3},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {
                           faults.missing_data_dominance
                               ? 2U
                               : grouped_payload_slot},
                       faults.representative_bad_type
                           ? std::vector<NativeSlotId> {7, 12}
                           : std::vector<NativeSlotId> {7},
                       0);
    nodes.emplace_back(5, NativeStageKind::GROUP_ENCODE,
                       std::vector<NativeStageId> {4},
                       std::vector<NativeStateId> {},
                       faults.representative_payload ||
                               faults.representative_bad_type
                           ? std::vector<NativeSlotId> {
                                 7,
                                 faults.representative_bad_type
                                     ? 12U
                                     : grouped_payload_slot}
                           : std::vector<NativeSlotId> {
                                 grouped_payload_slot},
                       std::vector<NativeSlotId> {8}, 0);
    nodes.emplace_back(6, NativeStageKind::GROUP_UPDATE,
                       std::vector<NativeStageId> {5},
                       std::vector<NativeStateId> {200},
                       std::vector<NativeSlotId> {8, 7},
                       std::vector<NativeSlotId> {9}, 0);
    nodes.emplace_back(
        faults.duplicate_stage_id ? 6U : 7U,
        NativeStageKind::FINAL_ORDER,
        faults.data_fanout ? std::vector<NativeStageId> {6, 5}
                    : std::vector<NativeStageId> {6},
        faults.omitted_order_state
            ? std::vector<NativeStateId> {201}
            : faults.wrong_order_state
                  ? std::vector<NativeStateId> {100, 201}
                  : std::vector<NativeStateId> {200, 201},
        faults.order_uses_int128_result ? std::vector<NativeSlotId> {9}
                                 : faults.order_uses_raw_batch_slot
                                       ? std::vector<NativeSlotId> {7}
                                 : std::vector<NativeSlotId> {
                                       grouped_payload_slot},
        std::vector<NativeSlotId> {10}, 0);
    nodes.emplace_back(8, NativeStageKind::FINAL_PROJECT,
                       faults.cycle ? std::vector<NativeStageId> {8}
                             : std::vector<NativeStageId> {7},
                       std::vector<NativeStateId> {},
                       faults.orphan_selector
                           ? std::vector<NativeSlotId> {
                                 grouped_payload_slot, 9}
                           : std::vector<NativeSlotId> {
                                 faults.mismatched_selector ? 8U : 10U,
                                 grouped_payload_slot, 9},
                       std::vector<NativeSlotId> {11, 31}, 0);
    if (faults.extra_sink) {
        nodes.emplace_back(9, NativeStageKind::SCAN,
                           std::vector<NativeStageId> {},
                           std::vector<NativeStateId> {},
                           std::vector<NativeSlotId> {},
                           std::vector<NativeSlotId> {13}, 2);
    }

    std::vector<NativeScanStageSpec> scans;
    scans.emplace_back(0, std::vector<NativeSlotId> {1, 2}, 1024,
                       1024 * 1024);
    scans.emplace_back(1, std::vector<NativeSlotId> {3, 4}, 1024,
                       1024 * 1024);
    if (faults.extra_sink) {
        scans.emplace_back(2, std::vector<NativeSlotId> {13}, 1024,
                           1024 * 1024);
    }
    std::vector<NativeEvaluateStageSpec> evaluations;
    evaluations.emplace_back(std::vector<NativeSlotId> {
                                 faults.missing_data_dominance
                                     ? 2U
                                     : grouped_payload_slot},
                             faults.representative_bad_type
                                 ? std::vector<NativeSlotId> {7, 12}
                                 : std::vector<NativeSlotId> {7},
                             NATIVE_STAGE_INVALID_ID, false, 4);
    std::vector<NativeHashBuildStageSpec> builds;
    builds.emplace_back(faults.sentinel_state_id ? NATIVE_STAGE_INVALID_ID : 100,
                        faults.semi_build_output
                            ? NativeStageJoinKind::SEMI
                            : faults.anti_probe_output
                                  ? NativeStageJoinKind::ANTI
                            : faults.left_join ? NativeStageJoinKind::LEFT
                                               : NativeStageJoinKind::INNER,
                        faults.semi_build_output
                            ? faults.semi_wrong_orientation
                            : faults.anti_probe_output
                                  ? !faults.anti_wrong_orientation
                                  : true,
                        faults.empty_join_keys
                            ? std::vector<NativeSlotId> {}
                            : faults.multiple_build_keys
                                  ? std::vector<NativeSlotId> {1, 1}
                            : std::vector<NativeSlotId> {1},
                        std::vector<NativeSlotId> {2}, 16,
                        faults.build_over_budget ? 2000 : 1000,
                        faults.join_key_layout, faults.dense_min_key,
                        faults.dense_max_key,
                        faults.max_dense_key_range);
    std::vector<NativeHashProbeStageSpec> probes;
    probes.emplace_back(100,
                        faults.empty_join_keys
                            ? std::vector<NativeSlotId> {}
                            : faults.multiple_probe_keys
                                  ? std::vector<NativeSlotId> {3, 3}
                            : std::vector<NativeSlotId> {3},
                        faults.semi_build_output && !faults.semi_probe_payload
                            ? std::vector<NativeSlotId> {}
                            : std::vector<NativeSlotId> {4},
                        faults.anti_probe_output &&
                                !faults.anti_includes_build_output
                            ? std::vector<NativeSlotId> {}
                            : std::vector<NativeSlotId> {2},
                        faults.semi_build_output
                            ? std::vector<NativeSlotId> {6}
                            : faults.anti_probe_output &&
                                      !faults.anti_includes_build_output
                                  ? std::vector<NativeSlotId> {5}
                            : std::vector<NativeSlotId> {5, 6},
                        (faults.semi_build_output &&
                         !faults.semi_wrong_output_mode) ||
                                (faults.anti_probe_output &&
                                 faults.anti_wrong_output_mode)
                            ? NativeHashProbeOutputMode::MATCHED_BUILD_ROWS
                            : NativeHashProbeOutputMode::JOINED_ROWS);
    std::vector<NativeGroupEncodeStageSpec> encodes;
    if (faults.representative_payload ||
        faults.representative_bad_type) {
        encodes.emplace_back(
            200,
            faults.representative_empty_identity
                ? std::vector<NativeSlotId> {}
                : std::vector<NativeSlotId> {7},
            std::vector<NativeSlotId> {
                faults.representative_bad_type ? 12U
                                               : grouped_payload_slot},
            faults.representative_mode_none
                ? NativeRepresentativePayloadMode::NONE
                : NativeRepresentativePayloadMode::PROVEN_DETERMINANT,
            8, 100);
    } else {
        encodes.emplace_back(
            200, std::vector<NativeSlotId> {grouped_payload_slot}, 8, 100);
    }
    std::vector<NativeGroupUpdateStageSpec> updates;
    updates.emplace_back(
        201, 200, 8,
        std::vector<NativeStageAggregateSpec> {
            NativeStageAggregateSpec(
                faults.count_distinct
                    ? NativeStageAggregateKind::COUNT_DISTINCT
                    : NativeStageAggregateKind::SUM,
                7, 9)},
        faults.count_distinct && !faults.missing_distinct_cap ? 1000 : 0);
    std::vector<NativeFinalOrderStageSpec> orders;
    orders.emplace_back(
        std::vector<NativeStageOrderKeySpec> {NativeStageOrderKeySpec(
            faults.order_uses_int128_result
                ? 9
                : faults.order_uses_raw_batch_slot ? 7
                                                   : grouped_payload_slot,
            false, false)},
        10, -1, 0, !faults.nonresident_order);
    std::vector<NativeFinalProjectStageSpec> projects;
    projects.emplace_back(faults.mismatched_selector ? 8U : 10U,
                          std::vector<NativeSlotId> {grouped_payload_slot, 9},
                          std::vector<NativeSlotId> {11, 31});

    return NativeStageGraph(
        std::move(slots), std::move(nodes), std::move(scans),
        std::move(evaluations), std::move(builds), std::move(probes),
        std::move(encodes), std::move(updates), std::move(orders),
        std::move(projects),
        faults.sentinel_sink_id ? NATIVE_STAGE_INVALID_ID : 8,
        NativeStageGraphBudget(16, 32, 8, 2048, 2 * 1024 * 1024, 1000,
                               100,
                               faults.final_rows_over_vector ? 65537 : 100,
                               64 * 1024 * 1024));
}

NativeStageGraph MakeEarlyRepresentativeGroupGraph() {
    std::vector<NativeTypedSlot> slots;
    slots.emplace_back(1, Bigint());
    slots.emplace_back(2, Varchar());
    slots.emplace_back(3, Bigint());
    slots.emplace_back(4, Bigint());
    slots.emplace_back(5, Decimal15_2());
    slots.emplace_back(6, Bigint());
    slots.emplace_back(7, Decimal15_2());
    slots.emplace_back(8, Decimal38_2());
    slots.emplace_back(9, Bigint());
    slots.emplace_back(10, Bigint());
    slots.emplace_back(11, Varchar());
    slots.emplace_back(12, Decimal38_2());

    std::vector<NativeStageNode> nodes;
    nodes.emplace_back(0, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {4, 5}, 0);
    nodes.emplace_back(1, NativeStageKind::HASH_BUILD,
                       std::vector<NativeStageId> {0},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {4, 5},
                       std::vector<NativeSlotId> {}, 0);
    nodes.emplace_back(2, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {1, 2}, 1);
    nodes.emplace_back(3, NativeStageKind::GROUP_ENCODE,
                       std::vector<NativeStageId> {2},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {1, 2},
                       std::vector<NativeSlotId> {3}, 0);
    nodes.emplace_back(4, NativeStageKind::HASH_PROBE,
                       std::vector<NativeStageId> {3},
                       std::vector<NativeStateId> {100},
                       std::vector<NativeSlotId> {1, 3},
                       std::vector<NativeSlotId> {6, 7}, 0);
    nodes.emplace_back(5, NativeStageKind::GROUP_UPDATE,
                       std::vector<NativeStageId> {4},
                       std::vector<NativeStateId> {200},
                       std::vector<NativeSlotId> {6, 7},
                       std::vector<NativeSlotId> {8}, 0);
    nodes.emplace_back(6, NativeStageKind::FINAL_ORDER,
                       std::vector<NativeStageId> {5},
                       std::vector<NativeStateId> {200, 201},
                       std::vector<NativeSlotId> {8},
                       std::vector<NativeSlotId> {9}, 0);
    nodes.emplace_back(7, NativeStageKind::FINAL_PROJECT,
                       std::vector<NativeStageId> {6},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {9, 1, 2, 8},
                       std::vector<NativeSlotId> {10, 11, 12}, 0);

    std::vector<NativeScanStageSpec> scans;
    scans.emplace_back(0, std::vector<NativeSlotId> {4, 5}, 1024, 1024);
    scans.emplace_back(1, std::vector<NativeSlotId> {1, 2}, 1024, 1024);
    std::vector<NativeHashBuildStageSpec> builds;
    builds.emplace_back(100, NativeStageJoinKind::INNER, true,
                        std::vector<NativeSlotId> {4},
                        std::vector<NativeSlotId> {5}, 1000, 1000);
    std::vector<NativeHashProbeStageSpec> probes;
    probes.emplace_back(100, std::vector<NativeSlotId> {1},
                        std::vector<NativeSlotId> {3},
                        std::vector<NativeSlotId> {5},
                        std::vector<NativeSlotId> {6, 7});
    std::vector<NativeGroupEncodeStageSpec> encodes;
    encodes.emplace_back(
        200, std::vector<NativeSlotId> {1},
        std::vector<NativeSlotId> {2},
        NativeRepresentativePayloadMode::PROVEN_DETERMINANT, 3, 1000);
    std::vector<NativeGroupUpdateStageSpec> updates;
    updates.emplace_back(
        201, 200, 6,
        std::vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::SUM, 7, 8)});
    std::vector<NativeFinalOrderStageSpec> orders;
    orders.emplace_back(
        std::vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(8, true, false)},
        9, 20, 0, true);
    std::vector<NativeFinalProjectStageSpec> projects;
    projects.emplace_back(9, std::vector<NativeSlotId> {1, 2, 8},
                          std::vector<NativeSlotId> {10, 11, 12});
    return NativeStageGraph(
        std::move(slots), std::move(nodes), std::move(scans),
        std::vector<NativeEvaluateStageSpec> {}, std::move(builds),
        std::move(probes), std::move(encodes), std::move(updates),
        std::vector<NativeGroupLookupStageSpec> {},
        std::vector<NativeGlobalAggregateStageSpec> {}, std::move(orders),
        std::move(projects), 7,
        NativeStageGraphBudget(8, 13, 3, 1024, 1024, 1000, 1000, 20,
                               64 * 1024 * 1024));
}

NativeStageGraph MakeChainedCompositeGraph() {
    std::vector<NativeTypedSlot> slots;
    slots.emplace_back(1, Bigint());
    slots.emplace_back(2, Integer(true));
    slots.emplace_back(3, Bigint());
    slots.emplace_back(4, Bigint());
    slots.emplace_back(5, Integer());
    slots.emplace_back(6, Bigint());
    slots.emplace_back(7, Integer());
    slots.emplace_back(8, Integer(true));
    slots.emplace_back(9, Bigint());
    slots.emplace_back(10, Decimal15_2(true));
    slots.emplace_back(11, Decimal15_2(true));
    slots.emplace_back(12, Integer());
    slots.emplace_back(13, Integer(true));
    slots.emplace_back(14, Bigint());
    slots.emplace_back(15, Decimal38_2());
    slots.emplace_back(16, Bigint());
    slots.emplace_back(17, Integer());
    slots.emplace_back(18, Integer(true));
    slots.emplace_back(19, Decimal38_2());
    slots.emplace_back(20, Integer(true));

    std::vector<NativeStageNode> nodes;
    nodes.emplace_back(0, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {1, 2}, 0);
    nodes.emplace_back(1, NativeStageKind::HASH_BUILD,
                       std::vector<NativeStageId> {0},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {1, 2},
                       std::vector<NativeSlotId> {}, 0);
    nodes.emplace_back(2, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {3, 4, 5}, 1);
    nodes.emplace_back(3, NativeStageKind::HASH_PROBE,
                       std::vector<NativeStageId> {2},
                       std::vector<NativeStateId> {100},
                       std::vector<NativeSlotId> {3, 4, 5},
                       std::vector<NativeSlotId> {6, 7, 8}, 0);
    // The second blocking build consumes the first probe's resident batch.
    nodes.emplace_back(4, NativeStageKind::HASH_BUILD,
                       std::vector<NativeStageId> {3},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {6, 7, 8},
                       std::vector<NativeSlotId> {}, 1);
    nodes.emplace_back(5, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {9, 10}, 2);
    nodes.emplace_back(6, NativeStageKind::HASH_PROBE,
                       std::vector<NativeStageId> {5},
                       std::vector<NativeStateId> {101},
                       std::vector<NativeSlotId> {9, 10},
                       std::vector<NativeSlotId> {11, 12, 13}, 1);
    nodes.emplace_back(7, NativeStageKind::GROUP_ENCODE,
                       std::vector<NativeStageId> {6},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {12, 13},
                       std::vector<NativeSlotId> {14}, 0);
    nodes.emplace_back(8, NativeStageKind::GROUP_UPDATE,
                       std::vector<NativeStageId> {7},
                       std::vector<NativeStateId> {200},
                       std::vector<NativeSlotId> {14, 11, 12},
                       std::vector<NativeSlotId> {15, 20}, 0);
    nodes.emplace_back(9, NativeStageKind::FINAL_ORDER,
                       std::vector<NativeStageId> {8},
                       std::vector<NativeStateId> {200, 201},
                       std::vector<NativeSlotId> {15, 20},
                       std::vector<NativeSlotId> {16}, 0);
    nodes.emplace_back(10, NativeStageKind::FINAL_PROJECT,
                       std::vector<NativeStageId> {9},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {16, 12, 13, 15},
                       std::vector<NativeSlotId> {17, 18, 19}, 0);

    std::vector<NativeScanStageSpec> scans;
    scans.emplace_back(0, std::vector<NativeSlotId> {1, 2}, 1024, 1024);
    scans.emplace_back(1, std::vector<NativeSlotId> {3, 4, 5}, 1024, 1024);
    scans.emplace_back(2, std::vector<NativeSlotId> {9, 10}, 1024, 1024);
    std::vector<NativeHashBuildStageSpec> builds;
    builds.emplace_back(100, NativeStageJoinKind::INNER, true,
                        std::vector<NativeSlotId> {1},
                        std::vector<NativeSlotId> {2}, 16, 1000);
    builds.emplace_back(101, NativeStageJoinKind::INNER, true,
                        std::vector<NativeSlotId> {6},
                        std::vector<NativeSlotId> {7, 8}, 16, 1000);
    std::vector<NativeHashProbeStageSpec> probes;
    probes.emplace_back(100, std::vector<NativeSlotId> {3},
                        std::vector<NativeSlotId> {4, 5},
                        std::vector<NativeSlotId> {2},
                        std::vector<NativeSlotId> {6, 7, 8});
    probes.emplace_back(101, std::vector<NativeSlotId> {9},
                        std::vector<NativeSlotId> {10},
                        std::vector<NativeSlotId> {7, 8},
                        std::vector<NativeSlotId> {11, 12, 13});
    std::vector<NativeGroupEncodeStageSpec> encodes;
    encodes.emplace_back(200, std::vector<NativeSlotId> {12, 13}, 14, 1000);
    std::vector<NativeGroupUpdateStageSpec> updates;
    updates.emplace_back(
        201, 200, 14,
        std::vector<NativeStageAggregateSpec> {
            NativeStageAggregateSpec(NativeStageAggregateKind::SUM, 11, 15),
            NativeStageAggregateSpec(NativeStageAggregateKind::MIN, 12, 20)});
    std::vector<NativeFinalOrderStageSpec> orders;
    orders.emplace_back(
        std::vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(15, true, false),
            NativeStageOrderKeySpec(20, false, false)},
        16, 10, 0, true);
    std::vector<NativeFinalProjectStageSpec> projects;
    projects.emplace_back(16, std::vector<NativeSlotId> {12, 13, 15},
                          std::vector<NativeSlotId> {17, 18, 19});
    return NativeStageGraph(
        std::move(slots), std::move(nodes), std::move(scans),
        std::vector<NativeEvaluateStageSpec> {}, std::move(builds),
        std::move(probes), std::move(encodes), std::move(updates),
        std::move(orders), std::move(projects), 10,
        NativeStageGraphBudget(16, 32, 8, 2048, 2 * 1024 * 1024, 1000,
                               1000, 100, 64 * 1024 * 1024));
}

NativeStageGraph MakeNestedGroupedGraph() {
    std::vector<NativeTypedSlot> slots;
    slots.emplace_back(1, Bigint());
    slots.emplace_back(2, Bigint());
    slots.emplace_back(3, Bigint());
    slots.emplace_back(4, Bigint());
    slots.emplace_back(5, Bigint());
    slots.emplace_back(6, Bigint(true));
    slots.emplace_back(7, Bigint());
    slots.emplace_back(8, Bigint());
    slots.emplace_back(9, Bigint());

    std::vector<NativeStageNode> nodes;
    nodes.emplace_back(0, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {1}, 0);
    nodes.emplace_back(1, NativeStageKind::GROUP_ENCODE,
                       std::vector<NativeStageId> {0},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {1},
                       std::vector<NativeSlotId> {2}, 0);
    nodes.emplace_back(2, NativeStageKind::GROUP_UPDATE,
                       std::vector<NativeStageId> {1},
                       std::vector<NativeStateId> {10},
                       std::vector<NativeSlotId> {2},
                       std::vector<NativeSlotId> {3}, 0);
    nodes.emplace_back(3, NativeStageKind::GROUP_ENCODE,
                       std::vector<NativeStageId> {2},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {3},
                       std::vector<NativeSlotId> {4}, 1);
    nodes.emplace_back(4, NativeStageKind::GROUP_UPDATE,
                       std::vector<NativeStageId> {3},
                       std::vector<NativeStateId> {20},
                       std::vector<NativeSlotId> {4, 3},
                       std::vector<NativeSlotId> {5, 6}, 1);
    nodes.emplace_back(5, NativeStageKind::FINAL_ORDER,
                       std::vector<NativeStageId> {4},
                       std::vector<NativeStateId> {20, 21},
                       std::vector<NativeSlotId> {5, 6},
                       std::vector<NativeSlotId> {7}, 0);
    nodes.emplace_back(6, NativeStageKind::FINAL_PROJECT,
                       std::vector<NativeStageId> {5},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {7, 3, 5},
                       std::vector<NativeSlotId> {8, 9}, 0);

    std::vector<NativeScanStageSpec> scans;
    scans.emplace_back(0, std::vector<NativeSlotId> {1}, 1024, 1024);
    std::vector<NativeGroupEncodeStageSpec> encodes;
    encodes.emplace_back(10, std::vector<NativeSlotId> {1}, 2, 1000);
    encodes.emplace_back(20, std::vector<NativeSlotId> {3}, 4, 100);
    std::vector<NativeGroupUpdateStageSpec> updates;
    updates.emplace_back(
        11, 10, 2,
        std::vector<NativeStageAggregateSpec> {
            NativeStageAggregateSpec(NativeStageAggregateKind::COUNT_STAR,
                                     NATIVE_STAGE_INVALID_ID, 3)});
    updates.emplace_back(
        21, 20, 4,
        std::vector<NativeStageAggregateSpec> {
            NativeStageAggregateSpec(NativeStageAggregateKind::COUNT_STAR,
                                     NATIVE_STAGE_INVALID_ID, 5),
            NativeStageAggregateSpec(NativeStageAggregateKind::MIN, 3, 6)});
    std::vector<NativeFinalOrderStageSpec> orders;
    orders.emplace_back(
        std::vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(5, true, false),
            NativeStageOrderKeySpec(6, true, false)},
        7, -1, 0, true);
    std::vector<NativeFinalProjectStageSpec> projects;
    projects.emplace_back(7, std::vector<NativeSlotId> {3, 5},
                          std::vector<NativeSlotId> {8, 9});
    return NativeStageGraph(
        std::move(slots), std::move(nodes), std::move(scans),
        std::vector<NativeEvaluateStageSpec> {},
        std::vector<NativeHashBuildStageSpec> {},
        std::vector<NativeHashProbeStageSpec> {}, std::move(encodes),
        std::move(updates), std::move(orders), std::move(projects), 6,
        NativeStageGraphBudget(16, 32, 8, 2048, 2 * 1024 * 1024, 1000,
                               1000, 100, 64 * 1024 * 1024));
}

struct GroupLookupSumPredicateFaults {
    bool omit_predicate = false;
    bool intersect_selection = true;
    bool use_max_predicate = false;
    bool both_predicate_kinds = false;
    bool second_predicate = false;
    bool aggregate_index_out_of_range = false;
    bool aggregate_is_not_sum = false;
    bool predicate_output_not_nullable_bool = false;
    bool wrong_output_order = false;
};

NativeStageGraph MakeGroupLookupSumPredicateGraph(
    const GroupLookupSumPredicateFaults &faults =
        GroupLookupSumPredicateFaults()) {
    std::vector<NativeTypedSlot> slots;
    slots.emplace_back(1, Bigint());
    slots.emplace_back(2, Bigint());
    slots.emplace_back(3, Bigint());
    slots.emplace_back(4, Hugeint());
    slots.emplace_back(5, Bigint());
    slots.emplace_back(6, Bigint());
    slots.emplace_back(7, Bigint(true));
    slots.emplace_back(8, faults.predicate_output_not_nullable_bool
                              ? Bigint(true)
                              : Boolean(true));
    slots.emplace_back(9, Bigint());
    slots.emplace_back(10, Bigint());
    slots.emplace_back(11, Bigint());
    slots.emplace_back(12, Bigint());
    slots.emplace_back(13, Boolean(true));
    slots.emplace_back(14, Bigint(true));
    slots.emplace_back(15, Bigint(true));

    std::vector<NativeSlotId> lookup_outputs {7};
    std::vector<uint32_t> lookup_aggregate_indices;
    std::vector<NativeSlotId> lookup_aggregate_outputs;
    std::vector<NativeGroupLookupSumPredicateSpec> sum_predicates;
    std::vector<NativeGroupLookupSumMaxPredicateSpec> sum_max_predicates;
    if (faults.omit_predicate) {
        lookup_aggregate_indices.push_back(1);
        lookup_aggregate_outputs.push_back(15);
        lookup_outputs.push_back(15);
    } else {
        const auto aggregate_index =
            faults.aggregate_index_out_of_range
                ? 2U
                : faults.aggregate_is_not_sum ? 1U : 0U;
        if (faults.use_max_predicate) {
            if (faults.both_predicate_kinds) {
                sum_predicates.emplace_back(aggregate_index, 300, 0, 8);
                lookup_outputs.push_back(8);
                sum_max_predicates.emplace_back(aggregate_index, 13);
                lookup_outputs.push_back(13);
            } else {
                sum_max_predicates.emplace_back(aggregate_index, 8);
                lookup_outputs.push_back(8);
            }
            if (faults.second_predicate) {
                sum_max_predicates.emplace_back(0, 13);
                lookup_outputs.push_back(13);
            }
        } else {
            sum_predicates.emplace_back(aggregate_index, 300, 0, 8);
            lookup_outputs.push_back(8);
            if (faults.second_predicate) {
                sum_predicates.emplace_back(0, 600, 0, 13);
                lookup_outputs.push_back(13);
            }
        }
    }
    if (faults.wrong_output_order && lookup_outputs.size() > 1) {
        std::swap(lookup_outputs[0], lookup_outputs[1]);
    }

    std::vector<NativeStageNode> nodes;
    nodes.emplace_back(0, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {1, 2}, 0);
    nodes.emplace_back(1, NativeStageKind::GROUP_ENCODE,
                       std::vector<NativeStageId> {0},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {1},
                       std::vector<NativeSlotId> {3}, 0);
    nodes.emplace_back(2, NativeStageKind::GROUP_UPDATE,
                       std::vector<NativeStageId> {1},
                       std::vector<NativeStateId> {10},
                       std::vector<NativeSlotId> {3, 2},
                       std::vector<NativeSlotId> {4, 14}, 0);
    nodes.emplace_back(3, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {5, 6}, 1);
    nodes.emplace_back(4, NativeStageKind::GROUP_LOOKUP,
                       std::vector<NativeStageId> {3},
                       std::vector<NativeStateId> {10, 11},
                       std::vector<NativeSlotId> {5}, lookup_outputs, 0);
    nodes.emplace_back(5, NativeStageKind::GROUP_ENCODE,
                       std::vector<NativeStageId> {4},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {6},
                       std::vector<NativeSlotId> {9}, 1);
    nodes.emplace_back(6, NativeStageKind::GROUP_UPDATE,
                       std::vector<NativeStageId> {5},
                       std::vector<NativeStateId> {20},
                       std::vector<NativeSlotId> {9},
                       std::vector<NativeSlotId> {10}, 1);
    nodes.emplace_back(7, NativeStageKind::FINAL_ORDER,
                       std::vector<NativeStageId> {6},
                       std::vector<NativeStateId> {20, 21},
                       std::vector<NativeSlotId> {10},
                       std::vector<NativeSlotId> {11}, 0);
    nodes.emplace_back(8, NativeStageKind::FINAL_PROJECT,
                       std::vector<NativeStageId> {7},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {11, 6},
                       std::vector<NativeSlotId> {12}, 0);

    std::vector<NativeScanStageSpec> scans;
    scans.emplace_back(0, std::vector<NativeSlotId> {1, 2}, 1024, 1024);
    scans.emplace_back(1, std::vector<NativeSlotId> {5, 6}, 1024, 1024);
    std::vector<NativeGroupEncodeStageSpec> encodes;
    encodes.emplace_back(10, std::vector<NativeSlotId> {1}, 3, 1000);
    encodes.emplace_back(20, std::vector<NativeSlotId> {6}, 9, 1000);
    std::vector<NativeGroupUpdateStageSpec> updates;
    updates.emplace_back(
        11, 10, 3,
        std::vector<NativeStageAggregateSpec> {
            NativeStageAggregateSpec(NativeStageAggregateKind::SUM, 2, 4),
            NativeStageAggregateSpec(NativeStageAggregateKind::MIN, 2, 14)});
    updates.emplace_back(
        21, 20, 9,
        std::vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::COUNT_STAR, NATIVE_STAGE_INVALID_ID,
            10)});
    std::vector<NativeGroupLookupStageSpec> lookups;
    if (faults.omit_predicate && !faults.intersect_selection) {
        lookups.emplace_back(10, 11, 5, 7, lookup_aggregate_indices,
                             lookup_aggregate_outputs);
    } else {
        lookups.emplace_back(
            10, 11, 5, 7, lookup_aggregate_indices,
            lookup_aggregate_outputs, std::move(sum_predicates),
            faults.intersect_selection, std::move(sum_max_predicates));
    }
    std::vector<NativeFinalOrderStageSpec> orders;
    orders.emplace_back(
        std::vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(10, true, false)},
        11, 100, 0, true);
    std::vector<NativeFinalProjectStageSpec> projects;
    projects.emplace_back(11, std::vector<NativeSlotId> {6},
                          std::vector<NativeSlotId> {12});
    return NativeStageGraph(
        std::move(slots), std::move(nodes), std::move(scans),
        std::vector<NativeEvaluateStageSpec> {},
        std::vector<NativeHashBuildStageSpec> {},
        std::vector<NativeHashProbeStageSpec> {}, std::move(encodes),
        std::move(updates), std::move(lookups),
        std::vector<NativeGlobalAggregateStageSpec> {}, std::move(orders),
        std::move(projects), 8,
        NativeStageGraphBudget(16, 32, 8, 2048, 2 * 1024 * 1024, 1000,
                               1000, 100, 64 * 1024 * 1024));
}

struct ScalarBroadcastFaults {
    bool global_is_sum = false;
    bool nonpositive_divisor = false;
    bool wrong_spec_state = false;
    bool unknown_node_state = false;
    bool unexpected_input = false;
    bool output_not_double = false;
    bool output_not_nullable = false;
};

NativeStageGraph MakeScalarBroadcastGraph(
    const ScalarBroadcastFaults &faults = ScalarBroadcastFaults()) {
    std::vector<NativeTypedSlot> slots;
    slots.emplace_back(1, Decimal15_2(true));
    slots.emplace_back(2, Double(true));
    slots.emplace_back(3, Bigint());
    slots.emplace_back(4, faults.output_not_double
                              ? Bigint(true)
                              : Double(!faults.output_not_nullable));
    slots.emplace_back(5, Integer());
    slots.emplace_back(6, Bigint());
    slots.emplace_back(7, Bigint());
    slots.emplace_back(8, Bigint());
    slots.emplace_back(9, Bigint());

    std::vector<NativeStageNode> nodes;
    nodes.emplace_back(0, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {1}, 0);
    nodes.emplace_back(1, NativeStageKind::GLOBAL_AGGREGATE,
                       std::vector<NativeStageId> {0},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {1},
                       std::vector<NativeSlotId> {2}, 0);
    nodes.emplace_back(2, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {3}, 1);
    nodes.emplace_back(
        3, NativeStageKind::SCALAR_BROADCAST,
        std::vector<NativeStageId> {2},
        std::vector<NativeStateId> {faults.unknown_node_state ? 101U : 100U},
        faults.unexpected_input ? std::vector<NativeSlotId> {3}
                                : std::vector<NativeSlotId> {},
        std::vector<NativeSlotId> {4}, 0);
    nodes.emplace_back(4, NativeStageKind::EVALUATE,
                       std::vector<NativeStageId> {3},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {3, 4},
                       std::vector<NativeSlotId> {5}, 0);
    nodes.emplace_back(5, NativeStageKind::GROUP_ENCODE,
                       std::vector<NativeStageId> {4},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {3},
                       std::vector<NativeSlotId> {6}, 0);
    nodes.emplace_back(6, NativeStageKind::GROUP_UPDATE,
                       std::vector<NativeStageId> {5},
                       std::vector<NativeStateId> {200},
                       std::vector<NativeSlotId> {6},
                       std::vector<NativeSlotId> {7}, 0);
    nodes.emplace_back(7, NativeStageKind::FINAL_ORDER,
                       std::vector<NativeStageId> {6},
                       std::vector<NativeStateId> {200, 201},
                       std::vector<NativeSlotId> {7},
                       std::vector<NativeSlotId> {8}, 0);
    nodes.emplace_back(8, NativeStageKind::FINAL_PROJECT,
                       std::vector<NativeStageId> {7},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {8, 7},
                       std::vector<NativeSlotId> {9}, 0);

    std::vector<NativeScanStageSpec> scans;
    scans.emplace_back(0, std::vector<NativeSlotId> {1}, 1024, 1024);
    scans.emplace_back(1, std::vector<NativeSlotId> {3}, 1024, 1024);
    std::vector<NativeEvaluateStageSpec> evaluations;
    evaluations.emplace_back(std::vector<NativeSlotId> {3, 4},
                             std::vector<NativeSlotId> {5},
                             NATIVE_STAGE_INVALID_ID, false, 1);
    std::vector<NativeGroupEncodeStageSpec> encodes;
    encodes.emplace_back(200, std::vector<NativeSlotId> {3}, 6, 100);
    std::vector<NativeGroupUpdateStageSpec> updates;
    updates.emplace_back(
        201, 200, 6,
        std::vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            NativeStageAggregateKind::COUNT_STAR, NATIVE_STAGE_INVALID_ID,
            7)});
    std::vector<NativeGlobalAggregateStageSpec> globals;
    globals.emplace_back(
        faults.global_is_sum ? NativeStageAggregateKind::SUM
                             : NativeStageAggregateKind::AVG,
        1, 2, faults.nonpositive_divisor ? 0.0 : 100.0, 100);
    std::vector<NativeScalarBroadcastStageSpec> broadcasts;
    broadcasts.emplace_back(faults.wrong_spec_state ? 101U : 100U, 4);
    std::vector<NativeFinalOrderStageSpec> orders;
    orders.emplace_back(
        std::vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(7, true, false)},
        8, 100, 0, true);
    std::vector<NativeFinalProjectStageSpec> projects;
    projects.emplace_back(8, std::vector<NativeSlotId> {7},
                          std::vector<NativeSlotId> {9});
    return NativeStageGraph(
        std::move(slots), std::move(nodes), std::move(scans),
        std::move(evaluations), std::vector<NativeHashBuildStageSpec> {},
        std::vector<NativeHashProbeStageSpec> {}, std::move(encodes),
        std::move(updates), std::vector<NativeGroupLookupStageSpec> {},
        std::move(globals), std::move(orders), std::move(projects), 8,
        NativeStageGraphBudget(16, 32, 8, 2048, 2 * 1024 * 1024, 1000,
                               100, 100, 64 * 1024 * 1024),
        std::move(broadcasts));
}

NativeStageGraph MakeLegacyGlobalSumGraph() {
    std::vector<NativeTypedSlot> slots;
    slots.emplace_back(1, Decimal15_2(true));
    slots.emplace_back(2, Double(true));
    std::vector<NativeStageNode> nodes;
    nodes.emplace_back(0, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {1}, 0);
    nodes.emplace_back(1, NativeStageKind::GLOBAL_AGGREGATE,
                       std::vector<NativeStageId> {0},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {1},
                       std::vector<NativeSlotId> {2}, 0);
    std::vector<NativeScanStageSpec> scans;
    scans.emplace_back(0, std::vector<NativeSlotId> {1}, 1024, 1024);
    std::vector<NativeGlobalAggregateStageSpec> globals;
    globals.emplace_back(NativeStageAggregateKind::SUM, 1, 2, 100.0);
    return NativeStageGraph(
        std::move(slots), std::move(nodes), std::move(scans),
        std::vector<NativeEvaluateStageSpec> {},
        std::vector<NativeHashBuildStageSpec> {},
        std::vector<NativeHashProbeStageSpec> {},
        std::vector<NativeGroupEncodeStageSpec> {},
        std::vector<NativeGroupUpdateStageSpec> {},
        std::vector<NativeGroupLookupStageSpec> {}, std::move(globals),
        std::vector<NativeFinalOrderStageSpec> {},
        std::vector<NativeFinalProjectStageSpec> {}, 1,
        NativeStageGraphBudget(4, 8, 2, 2048, 2 * 1024 * 1024, 1000, 100,
                               100, 64 * 1024 * 1024));
}

struct RowTopNConstantFaults {
    bool partial_constant = false;
    bool reverse_state_dependencies = false;
    bool aggregate_index_out_of_range = false;
    bool aggregate_is_not_sum = false;
    bool constant_output_not_int128 = false;
    bool constant_output_not_nullable = false;
    bool window_over_budget = false;
    bool input_over_budget = false;
};

NativeStageGraph MakeRowTopNConstantGraph(
    const RowTopNConstantFaults &faults = RowTopNConstantFaults()) {
    std::vector<NativeTypedSlot> slots;
    slots.emplace_back(1, Bigint());
    slots.emplace_back(2, Bigint());
    slots.emplace_back(3, Bigint());
    slots.emplace_back(4, faults.aggregate_is_not_sum ? Bigint(true)
                                                       : Hugeint());
    slots.emplace_back(5, Bigint());
    slots.emplace_back(6, Varchar());
    slots.emplace_back(7, Bigint());
    slots.emplace_back(8, Varchar());
    slots.emplace_back(
        9, faults.constant_output_not_int128
               ? Bigint(true)
               : NativeStageSlotType(NativeStageLogicalType::HUGEINT,
                                     NativeStagePhysicalType::INT128_RESULT,
                                     !faults.constant_output_not_nullable));

    std::vector<NativeStageNode> nodes;
    nodes.emplace_back(0, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {1, 2}, 0);
    nodes.emplace_back(1, NativeStageKind::GROUP_ENCODE,
                       std::vector<NativeStageId> {0},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {1},
                       std::vector<NativeSlotId> {3}, 0);
    nodes.emplace_back(2, NativeStageKind::GROUP_UPDATE,
                       std::vector<NativeStageId> {1},
                       std::vector<NativeStateId> {10},
                       std::vector<NativeSlotId> {3, 2},
                       std::vector<NativeSlotId> {4}, 0);
    nodes.emplace_back(3, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {5, 6}, 1);
    auto row_state_dependencies =
        faults.reverse_state_dependencies
            ? std::vector<NativeStateId> {11, 10}
            : std::vector<NativeStateId> {10, 11};
    std::vector<NativeSlotId> row_outputs {7, 8, 9};
    nodes.emplace_back(4, NativeStageKind::ROW_TOP_N,
                       std::vector<NativeStageId> {3},
                       std::move(row_state_dependencies),
                       std::vector<NativeSlotId> {5, 6},
                       std::move(row_outputs), 0);

    std::vector<NativeScanStageSpec> scans;
    scans.emplace_back(0, std::vector<NativeSlotId> {1, 2}, 1024, 1024);
    scans.emplace_back(1, std::vector<NativeSlotId> {5, 6}, 1024, 1024);
    std::vector<NativeGroupEncodeStageSpec> encodes;
    encodes.emplace_back(10, std::vector<NativeSlotId> {1}, 3, 1000);
    std::vector<NativeGroupUpdateStageSpec> updates;
    updates.emplace_back(
        11, 10, 3,
        std::vector<NativeStageAggregateSpec> {NativeStageAggregateSpec(
            faults.aggregate_is_not_sum ? NativeStageAggregateKind::MIN
                                        : NativeStageAggregateKind::SUM,
            2, 4)});
    std::vector<NativeRowTopNStageSpec> row_topns;
    row_topns.emplace_back(
        20,
        std::vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(5, false, false)},
        std::vector<NativeSlotId> {5, 6},
        faults.window_over_budget ? 207 : 150, 50,
        faults.input_over_budget ? 1025 : 1024, 4 * 1024 * 1024, 10,
        faults.partial_constant ? NATIVE_STAGE_INVALID_ID : 11,
        faults.aggregate_index_out_of_range ? 1U : 0U, 9);
    return NativeStageGraph(
        std::move(slots), std::move(nodes), std::move(scans),
        std::vector<NativeEvaluateStageSpec> {},
        std::vector<NativeHashBuildStageSpec> {},
        std::vector<NativeHashProbeStageSpec> {}, std::move(encodes),
        std::move(updates), std::vector<NativeGroupLookupStageSpec> {},
        std::vector<NativeGlobalAggregateStageSpec> {},
        std::vector<NativeFinalOrderStageSpec> {},
        std::vector<NativeFinalProjectStageSpec> {}, 4,
        NativeStageGraphBudget(8, 16, 8, 1024, 1024 * 1024, 1000, 1000,
                               256, 64 * 1024 * 1024),
        std::vector<NativeScalarBroadcastStageSpec> {},
        std::move(row_topns));
}

NativeStageGraph MakeLegacyRowTopNGraph() {
    std::vector<NativeTypedSlot> slots;
    slots.emplace_back(1, Bigint());
    slots.emplace_back(2, Varchar());
    slots.emplace_back(3, Bigint());
    slots.emplace_back(4, Varchar());
    std::vector<NativeStageNode> nodes;
    nodes.emplace_back(0, NativeStageKind::SCAN,
                       std::vector<NativeStageId> {},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {},
                       std::vector<NativeSlotId> {1, 2}, 0);
    nodes.emplace_back(1, NativeStageKind::ROW_TOP_N,
                       std::vector<NativeStageId> {0},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {1, 2},
                       std::vector<NativeSlotId> {3, 4}, 0);
    std::vector<NativeScanStageSpec> scans;
    scans.emplace_back(0, std::vector<NativeSlotId> {1, 2}, 1024, 1024);
    std::vector<NativeRowTopNStageSpec> row_topns;
    row_topns.emplace_back(
        20,
        std::vector<NativeStageOrderKeySpec> {
            NativeStageOrderKeySpec(1, false, false)},
        std::vector<NativeSlotId> {1, 2}, 100, 0, 1024,
        4 * 1024 * 1024);
    return NativeStageGraph(
        std::move(slots), std::move(nodes), std::move(scans),
        std::vector<NativeEvaluateStageSpec> {},
        std::vector<NativeHashBuildStageSpec> {},
        std::vector<NativeHashProbeStageSpec> {},
        std::vector<NativeGroupEncodeStageSpec> {},
        std::vector<NativeGroupUpdateStageSpec> {},
        std::vector<NativeGroupLookupStageSpec> {},
        std::vector<NativeGlobalAggregateStageSpec> {},
        std::vector<NativeFinalOrderStageSpec> {},
        std::vector<NativeFinalProjectStageSpec> {}, 1,
        NativeStageGraphBudget(4, 8, 2, 1024, 1024 * 1024, 1000, 1000,
                               100, 64 * 1024 * 1024),
        std::vector<NativeScalarBroadcastStageSpec> {},
        std::move(row_topns));
}

void Require(bool condition, const std::string &message) {
    if (!condition) {
        std::cerr << message << std::endl;
        std::exit(1);
    }
}

void RequireInvalid(const NativeStageGraph &graph,
                    const std::string &expected_fragment) {
    auto result = ValidateNativeStageGraph(graph);
    Require(!result.valid, "expected invalid graph");
    Require(result.error.find(expected_fragment) != std::string::npos,
            "unexpected validation error: " + result.error +
                "; expected fragment: " + expected_fragment);
}

} // namespace

int main() {
    static_assert(!std::is_assignable<NativeTypedSlot &, NativeTypedSlot>::value,
                  "typed slots must be immutable values");
    static_assert(!std::is_assignable<NativeStageNode &, NativeStageNode>::value,
                  "stage nodes must be immutable values");

    uint64_t input_rows = 2051;
    uint64_t morsel_rows = 0;
    uint64_t sliced_rows = 0;
    while (input_rows > 0) {
        const auto next = NativeStageNextMorselSliceRows(
            input_rows, morsel_rows, 3);
        if (next == 0) {
            Require(morsel_rows == 3,
                    "bounded slice helper stalled before the morsel was full");
            morsel_rows = 0;
            continue;
        }
        Require(next <= input_rows && next <= 3 - morsel_rows,
                "bounded slice helper exceeded an input or morsel boundary");
        input_rows -= next;
        morsel_rows += next;
        sliced_rows += next;
    }
    Require(sliced_rows == 2051 && morsel_rows <= 3,
            "bounded slice helper did not preserve every input row");
    Require(NativeStageNextMorselSliceRows(1, 3, 3) == 0,
            "full morsel must require a flush");
    Require(NativeStageNextMorselSliceRows(1, 0, 0) == 0,
            "zero morsel bound must be rejected");

    auto valid = ValidateNativeStageGraph(MakeGraph());
    Require(valid.valid, "valid stage graph rejected: " + valid.error);
    GraphFaults representative;
    representative.representative_payload = true;
    auto valid_representative =
        ValidateNativeStageGraph(MakeGraph(representative));
    Require(valid_representative.valid,
            "valid representative GROUP_ENCODE rejected: " +
                valid_representative.error);
    auto valid_early_representative =
        ValidateNativeStageGraph(MakeEarlyRepresentativeGroupGraph());
    Require(valid_early_representative.valid,
            "valid early representative GROUP_ENCODE with propagated dense id rejected: " +
                valid_early_representative.error);
    representative.representative_mode_none = true;
    RequireInvalid(MakeGraph(representative),
                   "GROUP_ENCODE stage violates its key or dense-id contract");
    representative = GraphFaults();
    representative.representative_payload = true;
    representative.representative_empty_identity = true;
    RequireInvalid(MakeGraph(representative),
                   "GROUP_ENCODE stage violates its key or dense-id contract");
    representative = GraphFaults();
    representative.representative_bad_type = true;
    RequireInvalid(MakeGraph(representative),
                   "representative GROUP_ENCODE payload type is unsupported");
    GraphFaults distinct_fault;
    distinct_fault.count_distinct = true;
    auto valid_distinct = ValidateNativeStageGraph(MakeGraph(distinct_fault));
    Require(valid_distinct.valid,
            "valid COUNT_DISTINCT stage rejected: " + valid_distinct.error);
    distinct_fault.missing_distinct_cap = true;
    RequireInvalid(MakeGraph(distinct_fault),
                   "COUNT_DISTINCT pair cap");
    auto valid_chained = ValidateNativeStageGraph(MakeChainedCompositeGraph());
    Require(valid_chained.valid,
            "valid chained composite graph rejected: " +
                valid_chained.error);
    auto valid_nested = ValidateNativeStageGraph(MakeNestedGroupedGraph());
    Require(valid_nested.valid,
            "valid nested grouped graph rejected: " + valid_nested.error);
    auto valid_sum_predicate =
        ValidateNativeStageGraph(MakeGroupLookupSumPredicateGraph());
    Require(valid_sum_predicate.valid,
            "valid GROUP_LOOKUP SUM predicate rejected: " +
                valid_sum_predicate.error);
    GroupLookupSumPredicateFaults max_lookup_fault;
    max_lookup_fault.use_max_predicate = true;
    auto valid_sum_max_predicate = ValidateNativeStageGraph(
        MakeGroupLookupSumPredicateGraph(max_lookup_fault));
    Require(valid_sum_max_predicate.valid,
            "valid GROUP_LOOKUP SUM max predicate rejected: " +
                valid_sum_max_predicate.error);
    GroupLookupSumPredicateFaults lookup_fault;
    lookup_fault.omit_predicate = true;
    lookup_fault.intersect_selection = false;
    auto valid_legacy_lookup =
        ValidateNativeStageGraph(MakeGroupLookupSumPredicateGraph(lookup_fault));
    Require(valid_legacy_lookup.valid,
            "source-compatible GROUP_LOOKUP rejected: " +
                valid_legacy_lookup.error);
    auto valid_scalar_broadcast =
        ValidateNativeStageGraph(MakeScalarBroadcastGraph());
    Require(valid_scalar_broadcast.valid,
            "valid blocking AVG to scalar broadcast graph rejected: " +
                valid_scalar_broadcast.error);
    auto valid_legacy_global_sum =
        ValidateNativeStageGraph(MakeLegacyGlobalSumGraph());
    Require(valid_legacy_global_sum.valid,
            "source-compatible GLOBAL_AGGREGATE SUM sink rejected: " +
                valid_legacy_global_sum.error);
    auto valid_row_topn_constant =
        ValidateNativeStageGraph(MakeRowTopNConstantGraph());
    Require(valid_row_topn_constant.valid,
            "valid ROW_TOP_N grouped MAX constant rejected: " +
                valid_row_topn_constant.error);
    auto valid_legacy_row_topn =
        ValidateNativeStageGraph(MakeLegacyRowTopNGraph());
    Require(valid_legacy_row_topn.valid,
            "source-compatible ROW_TOP_N rejected: " +
                valid_legacy_row_topn.error);
    ScalarBroadcastFaults scalar_fault;
    scalar_fault.global_is_sum = true;
    RequireInvalid(MakeScalarBroadcastGraph(scalar_fault),
                   "legacy SUM sink or blocking AVG state");
    scalar_fault = ScalarBroadcastFaults();
    scalar_fault.nonpositive_divisor = true;
    RequireInvalid(MakeScalarBroadcastGraph(scalar_fault),
                   "legacy SUM sink or blocking AVG state");
    scalar_fault = ScalarBroadcastFaults();
    scalar_fault.wrong_spec_state = true;
    RequireInvalid(MakeScalarBroadcastGraph(scalar_fault),
                   "one streaming input and one global aggregate state");
    scalar_fault = ScalarBroadcastFaults();
    scalar_fault.unknown_node_state = true;
    RequireInvalid(MakeScalarBroadcastGraph(scalar_fault), "unknown state");
    scalar_fault = ScalarBroadcastFaults();
    scalar_fault.unexpected_input = true;
    RequireInvalid(MakeScalarBroadcastGraph(scalar_fault),
                   "one streaming input and one global aggregate state");
    scalar_fault = ScalarBroadcastFaults();
    scalar_fault.output_not_double = true;
    RequireInvalid(MakeScalarBroadcastGraph(scalar_fault),
                   "nullable DOUBLE global state");
    scalar_fault = ScalarBroadcastFaults();
    scalar_fault.output_not_nullable = true;
    RequireInvalid(MakeScalarBroadcastGraph(scalar_fault),
                   "nullable DOUBLE global state");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.intersect_selection = false;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "SUM predicate requires selection intersection");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.omit_predicate = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "selection intersection requires one SUM predicate");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.second_predicate = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "at most one SUM predicate");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.aggregate_index_out_of_range = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "SUM predicate aggregate index is out of range");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.aggregate_is_not_sum = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "SUM predicate requires SUM over INT32/INT64 input");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.predicate_output_not_nullable_bool = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "SUM predicate output must be nullable BOOL");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.wrong_output_order = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "output ordering differs");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.use_max_predicate = true;
    lookup_fault.intersect_selection = false;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "SUM predicate requires selection intersection");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.use_max_predicate = true;
    lookup_fault.both_predicate_kinds = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "mutually exclusive");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.use_max_predicate = true;
    lookup_fault.second_predicate = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "at most one SUM max predicate");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.use_max_predicate = true;
    lookup_fault.aggregate_index_out_of_range = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "SUM max predicate aggregate index is out of range");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.use_max_predicate = true;
    lookup_fault.aggregate_is_not_sum = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "SUM max predicate requires SUM over INT32/INT64 input");
    lookup_fault = GroupLookupSumPredicateFaults();
    lookup_fault.use_max_predicate = true;
    lookup_fault.predicate_output_not_nullable_bool = true;
    RequireInvalid(MakeGroupLookupSumPredicateGraph(lookup_fault),
                   "SUM max predicate output must be nullable BOOL");
    RowTopNConstantFaults row_fault;
    row_fault.partial_constant = true;
    RequireInvalid(MakeRowTopNConstantGraph(row_fault),
                   "grouped MAX constant contract must be fully specified");
    row_fault = RowTopNConstantFaults();
    row_fault.reverse_state_dependencies = true;
    RequireInvalid(MakeRowTopNConstantGraph(row_fault),
                   "bounded streaming sink contract");
    row_fault = RowTopNConstantFaults();
    row_fault.aggregate_index_out_of_range = true;
    RequireInvalid(MakeRowTopNConstantGraph(row_fault),
                   "grouped MAX aggregate index is out of range");
    row_fault = RowTopNConstantFaults();
    row_fault.aggregate_is_not_sum = true;
    RequireInvalid(MakeRowTopNConstantGraph(row_fault),
                   "grouped MAX constant requires SUM over INT32/INT64 input");
    row_fault = RowTopNConstantFaults();
    row_fault.constant_output_not_int128 = true;
    RequireInvalid(MakeRowTopNConstantGraph(row_fault),
                   "constant output must be nullable INT128_RESULT");
    row_fault = RowTopNConstantFaults();
    row_fault.constant_output_not_nullable = true;
    RequireInvalid(MakeRowTopNConstantGraph(row_fault),
                   "constant output must be nullable INT128_RESULT");
    row_fault = RowTopNConstantFaults();
    row_fault.window_over_budget = true;
    RequireInvalid(MakeRowTopNConstantGraph(row_fault),
                   "bounded streaming sink contract");
    row_fault = RowTopNConstantFaults();
    row_fault.input_over_budget = true;
    RequireInvalid(MakeRowTopNConstantGraph(row_fault),
                   "bounded streaming sink contract");
    GraphFaults semi;
    semi.semi_build_output = true;
    auto valid_semi = ValidateNativeStageGraph(MakeGraph(semi));
    Require(valid_semi.valid,
            "valid build-output SEMI graph rejected: " + valid_semi.error);
    semi.semi_probe_payload = true;
    RequireInvalid(MakeGraph(semi), "state or projection contract");
    semi.semi_probe_payload = false;
    semi.semi_wrong_output_mode = true;
    RequireInvalid(MakeGraph(semi), "state or projection contract");
    semi.semi_wrong_output_mode = false;
    semi.semi_wrong_orientation = true;
    RequireInvalid(MakeGraph(semi), "state or projection contract");
    GraphFaults anti;
    anti.anti_probe_output = true;
    auto valid_anti = ValidateNativeStageGraph(MakeGraph(anti));
    Require(valid_anti.valid,
            "valid probe-left ANTI graph rejected: " + valid_anti.error);
    anti.anti_includes_build_output = true;
    RequireInvalid(MakeGraph(anti), "state or projection contract");
    anti.anti_includes_build_output = false;
    anti.anti_wrong_output_mode = true;
    RequireInvalid(MakeGraph(anti), "state or projection contract");
    anti.anti_wrong_output_mode = false;
    anti.anti_wrong_orientation = true;
    RequireInvalid(MakeGraph(anti), "probe-left INNER/LEFT/ANTI");
    GraphFaults left;
    left.left_join = true;
    auto valid_left = ValidateNativeStageGraph(MakeGraph(left));
    Require(valid_left.valid,
            "valid probe-left LEFT graph rejected: " + valid_left.error);
    left.nullable_join_output_mismatch = true;
    RequireInvalid(MakeGraph(left), "nullable build payload");
    GraphFaults unique_sorted;
    unique_sorted.join_key_layout = NativeJoinKeyLayout::UNIQUE_SORTED;
    auto valid_unique_sorted =
        ValidateNativeStageGraph(MakeGraph(unique_sorted));
    Require(valid_unique_sorted.valid,
            "valid UNIQUE_SORTED graph rejected: " +
                valid_unique_sorted.error);
    GraphFaults dense_unique;
    dense_unique.join_key_layout = NativeJoinKeyLayout::DENSE_UNIQUE;
    dense_unique.dense_min_key = -4;
    dense_unique.dense_max_key = 3;
    dense_unique.max_dense_key_range = 8;
    auto valid_dense_unique =
        ValidateNativeStageGraph(MakeGraph(dense_unique));
    Require(valid_dense_unique.valid,
            "valid DENSE_UNIQUE graph at the exact range cap rejected: " +
                valid_dense_unique.error);
    dense_unique.dense_min_key = std::numeric_limits<int64_t>::max();
    dense_unique.dense_max_key = std::numeric_limits<int64_t>::max();
    dense_unique.max_dense_key_range = 1;
    auto valid_extreme_dense_unique =
        ValidateNativeStageGraph(MakeGraph(dense_unique));
    Require(valid_extreme_dense_unique.valid,
            "valid singleton DENSE_UNIQUE graph at INT64_MAX rejected: " +
                valid_extreme_dense_unique.error);
    dense_unique.dense_min_key = -4;
    dense_unique.dense_max_key = 3;
    dense_unique.max_dense_key_range = 7;
    RequireInvalid(MakeGraph(dense_unique),
                   "DENSE_UNIQUE inclusive key range");
    dense_unique.max_dense_key_range = 8;
    dense_unique.dense_min_key = 4;
    dense_unique.dense_max_key = 3;
    RequireInvalid(MakeGraph(dense_unique),
                   "DENSE_UNIQUE inclusive key range");
    dense_unique.dense_min_key = std::numeric_limits<int64_t>::min();
    dense_unique.dense_max_key = std::numeric_limits<int64_t>::max();
    dense_unique.max_dense_key_range =
        std::numeric_limits<int64_t>::max();
    RequireInvalid(MakeGraph(dense_unique),
                   "DENSE_UNIQUE inclusive key range");
    dense_unique.dense_min_key = 0;
    dense_unique.dense_max_key = 0;
    dense_unique.max_dense_key_range = 0;
    RequireInvalid(MakeGraph(dense_unique),
                   "DENSE_UNIQUE inclusive key range");
    GraphFaults generic_dense_metadata;
    generic_dense_metadata.dense_min_key = 1;
    generic_dense_metadata.dense_max_key = 1;
    generic_dense_metadata.max_dense_key_range = 1;
    RequireInvalid(MakeGraph(generic_dense_metadata),
                   "sentinel dense metadata");
    unique_sorted.dense_min_key = 1;
    RequireInvalid(MakeGraph(unique_sorted), "sentinel dense metadata");
    unique_sorted.dense_min_key = 0;
    unique_sorted.multiple_build_keys = true;
    RequireInvalid(MakeGraph(unique_sorted), "exactly one build key");
    unique_sorted.multiple_build_keys = false;
    unique_sorted.multiple_probe_keys = true;
    RequireInvalid(MakeGraph(unique_sorted), "exactly one probe key");
    GraphFaults invalid_layout;
    invalid_layout.join_key_layout =
        static_cast<NativeJoinKeyLayout>(std::numeric_limits<uint8_t>::max());
    RequireInvalid(MakeGraph(invalid_layout), "key layout is invalid");
    GraphFaults fault;
    fault.mismatched_probe_key = true;
    RequireInvalid(MakeGraph(fault), "key type differs");
    fault = GraphFaults();
    fault.nonresident_order = true;
    RequireInvalid(MakeGraph(fault), "resident group-id ordering");
    fault = GraphFaults();
    fault.data_fanout = true;
    RequireInvalid(MakeGraph(fault), "data fan-out");
    fault = GraphFaults();
    fault.cycle = true;
    RequireInvalid(MakeGraph(fault), "acyclic topological");
    fault = GraphFaults();
    fault.build_over_budget = true;
    RequireInvalid(MakeGraph(fault), "resource budget");
    fault = GraphFaults();
    fault.order_uses_int128_result = true;
    auto valid_int128_order = ValidateNativeStageGraph(MakeGraph(fault));
    Require(valid_int128_order.valid,
            "state-backed INT128 order key rejected: " +
                valid_int128_order.error);
    fault = GraphFaults();
    fault.order_uses_raw_batch_slot = true;
    RequireInvalid(MakeGraph(fault), "backed by group or aggregate state");
    fault = GraphFaults();
    fault.bad_sum_output = true;
    RequireInvalid(MakeGraph(fault), "integer SUM");
    fault = GraphFaults();
    fault.nullable_join_output_mismatch = true;
    RequireInvalid(MakeGraph(fault), "build payload output type differs");
    fault = GraphFaults();
    fault.empty_join_keys = true;
    RequireInvalid(MakeGraph(fault), "probe-left INNER/LEFT");
    fault = GraphFaults();
    fault.duplicate_stage_id = true;
    RequireInvalid(MakeGraph(fault), "duplicate stage id");
    fault = GraphFaults();
    fault.missing_data_dominance = true;
    RequireInvalid(MakeGraph(fault), "does not dominate");
    fault = GraphFaults();
    fault.extra_sink = true;
    RequireInvalid(MakeGraph(fault), "one declared FINAL_PROJECT, GLOBAL_AGGREGATE, or ROW_TOP_N sink");
    fault = GraphFaults();
    fault.orphan_selector = true;
    RequireInvalid(MakeGraph(fault), "single-sink output contract");
    fault = GraphFaults();
    fault.mismatched_selector = true;
    RequireInvalid(MakeGraph(fault), "selector must be produced");
    fault = GraphFaults();
    fault.wrong_order_state = true;
    RequireInvalid(MakeGraph(fault), "FINAL_ORDER");
    fault = GraphFaults();
    fault.omitted_order_state = true;
    RequireInvalid(MakeGraph(fault), "FINAL_ORDER");
    fault = GraphFaults();
    fault.sentinel_stage_id = true;
    RequireInvalid(MakeGraph(fault), "stage ids must not use");
    fault = GraphFaults();
    fault.sentinel_slot_id = true;
    RequireInvalid(MakeGraph(fault), "slot ids must not use");
    fault = GraphFaults();
    fault.slot_id_over_budget = true;
    RequireInvalid(MakeGraph(fault), "slot id exceeds max_slots");
    fault = GraphFaults();
    fault.sentinel_state_id = true;
    RequireInvalid(MakeGraph(fault), "state ids must not use");
    fault = GraphFaults();
    fault.sentinel_sink_id = true;
    RequireInvalid(MakeGraph(fault), "sink id");
    fault = GraphFaults();
    fault.final_rows_over_vector = true;
    RequireInvalid(MakeGraph(fault), "resource budget");
    return 0;
}
