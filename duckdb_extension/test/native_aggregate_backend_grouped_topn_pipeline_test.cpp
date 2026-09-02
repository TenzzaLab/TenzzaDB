// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_aggregate_backend.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

using duckdb::tqex::NativeAggregateBackend;
using duckdb::tqex::NativeAggregateBackendRequirements;

namespace {

void Require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int Run(int32_t device_index) {
    NativeAggregateBackendRequirements requirements;
    requirements.grouped_topn_pipeline = true;
    std::string error;
    auto backend = NativeAggregateBackend::Open(
        device_index, requirements, error);
    Require(backend != nullptr, "backend open failed: " + error);

    constexpr int64_t row_count = 8;
    const int32_t key0[] = {1, 1, 1, 2, 2, 3, 3, 4};
    const int64_t key1[] = {10, 10, 10, 20, 20, 30, 30, 40};
    const int32_t sums[] = {1, 2, 3, 4, 5, 6, 7, 8};
    const int32_t averages[] = {100, 200, 300, 400, 500, 600, 800, 900};
    const uint8_t selection[] = {1, 1, 1, 1, 1, 1, 0, 0};

    auto batch = backend->CreateBatch(row_count);
    const auto key0_slot = backend->AddBatchColumn(
        batch, key0, TQEX_BATCH_SCALAR_INT32, nullptr);
    const auto key1_slot = backend->AddBatchColumn(
        batch, key1, TQEX_BATCH_SCALAR_INT64, nullptr);
    const auto sum_slot = backend->AddBatchColumn(
        batch, sums, TQEX_BATCH_SCALAR_INT32, nullptr);
    const auto avg_slot = backend->AddBatchColumn(
        batch, averages, TQEX_BATCH_SCALAR_INT32, nullptr);
    const auto selection_slot = backend->AddBatchColumn(
        batch, selection, TQEX_BATCH_SCALAR_BOOL, nullptr);
    backend->IntersectBatchSelectionBool(batch, selection_slot);

    tqex_grouped_topn_pipeline_spec spec {};
    spec.key_slots[0] = key0_slot;
    spec.key_slots[1] = key1_slot;
    spec.key_scalar_types[0] = TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32;
    spec.key_scalar_types[1] = TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT64;
    spec.key_min_values[0] = 0;
    spec.key_max_values[0] = 10;
    spec.key_min_values[1] = 0;
    spec.key_max_values[1] = 100;
    spec.sum_slot = sum_slot;
    spec.sum_scalar_type = TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32;
    spec.sum_min_value = 0;
    spec.sum_max_value = 10;
    spec.avg_slot = avg_slot;
    spec.avg_scalar_type = TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32;
    spec.avg_min_value = 0;
    spec.avg_max_value = 1000;
    spec.max_input_rows = 64;
    spec.limit = 3;
    spec.offset = 0;
    spec.order_descending = 1;

    auto program = backend->CreateGroupedTopNPipeline(spec);
    backend->PrepareGroupedTopNPipeline(*program, batch);
    backend->CaptureGroupedTopNPipeline(*program);
    auto capture_metrics = backend->GroupedTopNPipelineMetrics(*program);
    Require(capture_metrics.prepared == 1 &&
                capture_metrics.capture_attempted == 1 &&
                capture_metrics.capture_key != 0,
            "grouped Top-N wrapper returned invalid capture metrics");
    if (device_index >= 0) {
        Require(capture_metrics.captured == 1 &&
                    capture_metrics.capture_fallback == 0,
                "CUDA grouped Top-N wrapper did not capture");
    } else {
        Require(capture_metrics.captured == 0 &&
                    capture_metrics.capture_fallback == 1,
                "CPU grouped Top-N wrapper did not preserve eager fallback");
    }

    for (int replay = 0; replay < 2; ++replay) {
        backend->ReplayGroupedTopNPipeline(*program);
        const auto rows = backend->ExportGroupedTopNPipeline(*program);
        Require(rows.size() == 3, "grouped Top-N wrapper returned wrong row count");
        const int64_t expected_key0[] = {1, 2, 3};
        const int64_t expected_key1[] = {10, 20, 30};
        const int64_t expected_count[] = {3, 2, 1};
        const int64_t expected_sum[] = {6, 9, 6};
        const int64_t expected_avg_sum[] = {600, 900, 600};
        const double expected_avg[] = {200.0, 450.0, 600.0};
        for (size_t row = 0; row < rows.size(); ++row) {
            Require(rows[row].key0 == expected_key0[row] &&
                        rows[row].key1 == expected_key1[row] &&
                        rows[row].count == expected_count[row] &&
                        rows[row].sum == expected_sum[row] &&
                        rows[row].avg_sum == expected_avg_sum[row] &&
                        rows[row].avg_count == expected_count[row] &&
                        std::abs(rows[row].avg_value - expected_avg[row]) < 1e-12,
                    "grouped Top-N wrapper returned an unexpected row");
        }
    }

    const auto replay_metrics = backend->GroupedTopNPipelineMetrics(*program);
    if (device_index >= 0) {
        Require(replay_metrics.graph_replay_count == 2 &&
                    replay_metrics.last_replay_used_graph == 1,
                "CUDA grouped Top-N wrapper did not use graph replay");
    } else {
        Require(replay_metrics.eager_replay_count >= 2 &&
                    replay_metrics.last_replay_used_graph == 0,
                "CPU grouped Top-N wrapper did not use eager replay");
    }

    // Future physical ownership must preserve this order. Program destruction
    // releases graph/tensors while its backend anchor and batch inputs live.
    program.reset();
    backend->DestroyBatch(batch);
    backend.reset();
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    try {
        const int32_t device_index =
            argc > 1 && std::strcmp(argv[1], "cuda") == 0 ? 0 : -1;
        return Run(device_index);
    } catch (const std::exception &exception) {
        std::cerr << exception.what() << std::endl;
        return 1;
    }
}
