// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_stage_graph.hpp"

#include <cstdlib>
#include <iostream>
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
    bool final_rows_over_vector = false;
};

NativeStageGraph MakeGraph(const GraphFaults &faults = GraphFaults()) {
    const NativeSlotId grouped_payload_slot =
        faults.semi_build_output ? 6U : 5U;
    std::vector<NativeTypedSlot> slots;
    slots.emplace_back(faults.sentinel_slot_id ? NATIVE_STAGE_INVALID_ID : 1,
                       Bigint());
    slots.emplace_back(2, Varchar(true));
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
    slots.emplace_back(9, faults.bad_sum_output ? Bigint() : Hugeint());
    slots.emplace_back(10, Bigint());
    slots.emplace_back(11, Varchar(faults.semi_build_output));
    // Sparse but live: runtime maps are budget-indexed, not sized from the
    // declared slot count or largest observed id.
    slots.emplace_back(31, faults.bad_sum_output ? Bigint() : Hugeint());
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
                           : std::vector<NativeSlotId> {5, 6},
                       0);
    nodes.emplace_back(4, NativeStageKind::EVALUATE,
                       std::vector<NativeStageId> {3},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {
                           faults.missing_data_dominance
                               ? 2U
                               : grouped_payload_slot},
                       std::vector<NativeSlotId> {7}, 0);
    nodes.emplace_back(5, NativeStageKind::GROUP_ENCODE,
                       std::vector<NativeStageId> {4},
                       std::vector<NativeStateId> {},
                       std::vector<NativeSlotId> {grouped_payload_slot},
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
                             std::vector<NativeSlotId> {7},
                             NATIVE_STAGE_INVALID_ID, false, 4);
    std::vector<NativeHashBuildStageSpec> builds;
    builds.emplace_back(faults.sentinel_state_id ? NATIVE_STAGE_INVALID_ID : 100,
                        faults.semi_build_output ? NativeStageJoinKind::SEMI
                                                 : NativeStageJoinKind::INNER,
                        faults.semi_build_output
                            ? faults.semi_wrong_orientation
                            : true,
                        faults.empty_join_keys
                            ? std::vector<NativeSlotId> {}
                            : std::vector<NativeSlotId> {1},
                        std::vector<NativeSlotId> {2}, 16,
                        faults.build_over_budget ? 2000 : 1000);
    std::vector<NativeHashProbeStageSpec> probes;
    probes.emplace_back(100,
                        faults.empty_join_keys
                            ? std::vector<NativeSlotId> {}
                            : std::vector<NativeSlotId> {3},
                        faults.semi_build_output && !faults.semi_probe_payload
                            ? std::vector<NativeSlotId> {}
                            : std::vector<NativeSlotId> {4},
                        std::vector<NativeSlotId> {2},
                        faults.semi_build_output
                            ? std::vector<NativeSlotId> {6}
                            : std::vector<NativeSlotId> {5, 6},
                        faults.semi_build_output &&
                                !faults.semi_wrong_output_mode
                            ? NativeHashProbeOutputMode::MATCHED_BUILD_ROWS
                            : NativeHashProbeOutputMode::JOINED_ROWS);
    std::vector<NativeGroupEncodeStageSpec> encodes;
    encodes.emplace_back(200,
                         std::vector<NativeSlotId> {grouped_payload_slot}, 8,
                         100);
    std::vector<NativeGroupUpdateStageSpec> updates;
    updates.emplace_back(
        201, 200, 8,
        std::vector<NativeStageAggregateSpec> {
            NativeStageAggregateSpec(NativeStageAggregateKind::SUM, 7, 9)});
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
                               faults.final_rows_over_vector ? 2049 : 100,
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
            "unexpected validation error: " + result.error);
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
    auto valid_chained = ValidateNativeStageGraph(MakeChainedCompositeGraph());
    Require(valid_chained.valid,
            "valid chained composite graph rejected: " +
                valid_chained.error);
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
    RequireInvalid(MakeGraph(semi), "supported INNER");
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
    RequireInvalid(MakeGraph(fault), "supported INNER");
    fault = GraphFaults();
    fault.duplicate_stage_id = true;
    RequireInvalid(MakeGraph(fault), "duplicate stage id");
    fault = GraphFaults();
    fault.missing_data_dominance = true;
    RequireInvalid(MakeGraph(fault), "does not dominate");
    fault = GraphFaults();
    fault.extra_sink = true;
    RequireInvalid(MakeGraph(fault), "one declared FINAL_PROJECT sink");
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
