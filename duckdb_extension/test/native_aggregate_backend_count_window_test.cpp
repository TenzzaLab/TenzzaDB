// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_aggregate_backend.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using duckdb::tqex::NativeAggregateBackend;
using duckdb::tqex::NativeAggregateBackendRequirements;
using duckdb::tqex::NativeStringDictionaryProgram;

namespace {

constexpr int64_t TIMESTAMP_INFINITY =
    std::numeric_limits<int64_t>::max();

void Require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct ResidentStrings {
    duckdb::vector<int64_t> offsets {0};
    duckdb::vector<uint8_t> bytes;
};

ResidentStrings Pack(const duckdb::vector<std::string> &values) {
    ResidentStrings packed;
    for (const auto &value : values) {
        packed.bytes.insert(packed.bytes.end(), value.begin(), value.end());
        packed.offsets.push_back(static_cast<int64_t>(packed.bytes.size()));
    }
    return packed;
}

duckdb::shared_ptr<NativeStringDictionaryProgram> BuildDictionary(
    const duckdb::shared_ptr<NativeAggregateBackend> &backend,
    const duckdb::vector<int64_t> &row_ids, const ResidentStrings &strings) {
    auto dictionary = backend->CreateStringDictionary(
        row_ids.size(), row_ids.size(), strings.bytes.size(), 64 * 1024 * 1024);
    auto batch = backend->CreateBatch(row_ids.size());
    const auto row_slot = backend->AddBatchColumn(
        batch, row_ids.data(), TQEX_BATCH_SCALAR_INT64, nullptr);
    const auto string_slot = backend->AddBatchStringColumn(
        batch, strings.offsets.data(), strings.bytes.data(), strings.bytes.size(),
        nullptr, nullptr);
    backend->UpdateStringDictionaryFromBatch(*dictionary, batch, row_slot, string_slot);
    backend->FinalizeStringDictionary(*dictionary, row_ids.size());
    backend->DestroyBatch(batch);
    return dictionary;
}

void CheckMultiKeyWindow(
    const duckdb::shared_ptr<NativeAggregateBackend> &backend) {
    duckdb::vector<int64_t> row_ids {0, 1, 2, 3, 4, 5};
    duckdb::vector<std::string> urls {"a", "a", "b", "b", "b", "c"};
    const auto packed = Pack(urls);
    auto dictionary = BuildDictionary(backend, row_ids, packed);
    auto batch = backend->CreateBatch(row_ids.size());
    const auto row_slot = backend->AddBatchColumn(
        batch, row_ids.data(), TQEX_BATCH_SCALAR_INT64, nullptr);
    const int32_t traffic[] = {1, 1, 2, 2, 2, 3};
    const int32_t search[] = {0, 0, 0, 0, 0, 1};
    const int32_t adv[] = {0, 0, 1, 1, 1, 1};
    const int32_t case_codes[] = {4, 4, 0, 0, 0, 9};
    tqex_multi_key_count_once_spec spec {};
    spec.key_count = 5;
    const int32_t numeric_slots[] = {
        backend->AddBatchColumn(batch, traffic, TQEX_BATCH_SCALAR_INT32, nullptr),
        backend->AddBatchColumn(batch, search, TQEX_BATCH_SCALAR_INT32, nullptr),
        backend->AddBatchColumn(batch, adv, TQEX_BATCH_SCALAR_INT32, nullptr),
        backend->AddBatchColumn(batch, case_codes, TQEX_BATCH_SCALAR_INT32, nullptr),
    };
    for (int32_t key = 0; key < 4; ++key) {
        spec.keys[key] = {numeric_slots[key], TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32, 0};
    }
    const auto url_slot = backend->AddBatchStringColumn(
        batch, packed.offsets.data(), packed.bytes.data(), packed.bytes.size(),
        nullptr, nullptr);
    backend->AttachStringDictionaryToBatch(
        *dictionary, batch, row_slot, url_slot, 64 * 1024 * 1024);
    spec.keys[4] = {url_slot,
                    TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING, 0};
    spec.descending = 1;
    spec.limit = 10;
    spec.offset = 0;
    const auto view = backend->ExportMultiKeyCountOnce(batch, spec);
    Require(view.key_count == 5 && view.rows.size() == 3 &&
                view.rows[0].count == 3 && view.rows[1].count == 2 &&
                view.rows[2].count == 1 && view.domains.size() == 5 &&
                view.domains[4].id != 0 && view.domains[4].cardinality == 3 &&
                view.domains[4].semantics ==
                    TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1,
            "multi-key count-once Q40 shape is not exact");
    backend->DestroyBatch(batch);
}

void CheckPairWindow(const duckdb::shared_ptr<NativeAggregateBackend> &backend,
                     int32_t device_index) {
    tqex_numeric_pair_count_window_spec spec {};
    tqex_batch_state *batch = nullptr;
    if (device_index < 0) {
        constexpr int64_t row_count = 9;
        const int32_t key0[] = {1, 1, 1, 0, 0, 0, 2, 2, 3};
        const int64_t key1[] = {10, 10, 10, 10, 10, 10, 20, 20, 30};
        const uint8_t key0_validity[] = {1, 1, 1, 0, 0, 0, 1, 1, 1};
        batch = backend->CreateBatch(row_count);
        spec.key_slots[0] = backend->AddBatchColumn(
            batch, key0, TQEX_BATCH_SCALAR_INT32, key0_validity);
        spec.key_slots[1] = backend->AddBatchColumn(
            batch, key1, TQEX_BATCH_SCALAR_INT64, nullptr);
        spec.key_scalar_types[0] =
            TQEX_NUMERIC_PAIR_COUNT_WINDOW_SCALAR_INT32;
        spec.key_scalar_types[1] =
            TQEX_NUMERIC_PAIR_COUNT_WINDOW_SCALAR_INT64;
        spec.key_min_values[0] = 0;
        spec.key_max_values[0] = 3;
        spec.key_min_values[1] = 10;
        spec.key_max_values[1] = 30;
        spec.key_nullable[0] = 1;
        spec.key_nullable[1] = 0;
    } else {
        constexpr int64_t row_count = 7;
        const auto minimum = std::numeric_limits<int64_t>::min();
        const auto maximum = std::numeric_limits<int64_t>::max();
        const int64_t key0[] = {
            minimum, minimum, minimum, maximum, maximum, 0, 7};
        const int64_t key1[] = {
            maximum, maximum, maximum, minimum, minimum, 0, 7};
        const uint8_t key0_validity[] = {1, 1, 1, 1, 1, 1, 0};
        batch = backend->CreateBatch(row_count);
        spec.key_slots[0] = backend->AddBatchColumn(
            batch, key0, TQEX_BATCH_SCALAR_INT64, key0_validity);
        spec.key_slots[1] = backend->AddBatchColumn(
            batch, key1, TQEX_BATCH_SCALAR_INT64, nullptr);
        spec.key_scalar_types[0] =
            TQEX_NUMERIC_PAIR_COUNT_WINDOW_SCALAR_INT64;
        spec.key_scalar_types[1] =
            TQEX_NUMERIC_PAIR_COUNT_WINDOW_SCALAR_INT64;
        spec.key_min_values[0] = minimum;
        spec.key_max_values[0] = maximum;
        spec.key_min_values[1] = minimum;
        spec.key_max_values[1] = maximum;
        spec.key_nullable[0] = 1;
        spec.key_nullable[1] = 0;
    }
    spec.descending = 1;
    spec.nulls_first = 1;
    spec.limit = 4;
    spec.offset = 0;

    const auto view = backend->ExportNumericPairCountWindow(batch, spec);
    Require(view.counts.size() == 4 && view.key0.size() == 4 &&
                view.key1.size() == 4 && view.key0_validity.size() == 4 &&
                view.key1_validity.size() == 4,
            "numeric pair COUNT wrapper returned an invalid view shape");
    if (device_index < 0) {
        const int64_t expected_key0[] = {0, 1, 2, 3};
        const int64_t expected_key1[] = {10, 10, 20, 30};
        const int64_t expected_count[] = {3, 3, 2, 1};
        const uint8_t expected_key0_validity[] = {0, 1, 1, 1};
        for (size_t row = 0; row < view.counts.size(); ++row) {
            Require(view.key0[row] == expected_key0[row] &&
                        view.key1[row] == expected_key1[row] &&
                        view.counts[row] == expected_count[row] &&
                        view.key0_validity[row] ==
                            expected_key0_validity[row] &&
                        view.key1_validity[row] == 1,
                    "CPU mixed-radix pair window is not exact");
        }
    } else {
        const int64_t expected_key0[] = {
            std::numeric_limits<int64_t>::min(),
            std::numeric_limits<int64_t>::max(), 0, 0};
        const int64_t expected_key1[] = {
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::min(), 7, 0};
        const int64_t expected_count[] = {3, 2, 1, 1};
        const uint8_t expected_key0_validity[] = {1, 1, 0, 1};
        for (size_t row = 0; row < view.counts.size(); ++row) {
            Require(view.key0[row] == expected_key0[row] &&
                        view.key1[row] == expected_key1[row] &&
                        view.counts[row] == expected_count[row] &&
                        view.key0_validity[row] ==
                            expected_key0_validity[row] &&
                        view.key1_validity[row] == 1,
                    "CUDA stable-lex pair window is not exact");
        }
    }
    backend->DestroyBatch(batch);
}

void CheckTemporalWindow(
    const duckdb::shared_ptr<NativeAggregateBackend> &backend) {
    const int64_t timestamps[] = {
        -TIMESTAMP_INFINITY,
        TIMESTAMP_INFINITY,
        -120000001,
        -120000000,
        -1,
        -1,
        0,
        59999999,
        60000000,
        42,
    };
    const uint8_t validity[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 0};
    auto batch = backend->CreateBatch(10);
    const auto slot = backend->AddBatchColumn(
        batch, timestamps, TQEX_BATCH_SCALAR_INT64, validity);
    const auto view = backend->ExportTemporalCountOnceMinuteOrderedWindow(
        batch, slot, false, true, 10, 0);
    const int64_t expected_bucket[] = {
        0,
        -TIMESTAMP_INFINITY,
        -180000000,
        -120000000,
        -60000000,
        0,
        60000000,
        TIMESTAMP_INFINITY,
    };
    const int64_t expected_count[] = {1, 1, 1, 1, 2, 2, 1, 1};
    const uint8_t expected_validity[] = {0, 1, 1, 1, 1, 1, 1, 1};
    Require(view.minute_buckets.size() == 8 && view.counts.size() == 8 &&
                view.key_validity.size() == 8,
            "temporal count-once wrapper returned an invalid view shape");
    for (size_t row = 0; row < view.counts.size(); ++row) {
        Require(view.minute_buckets[row] == expected_bucket[row] &&
                    view.counts[row] == expected_count[row] &&
                    view.key_validity[row] == expected_validity[row],
                "temporal negative/infinity window is not exact");
    }
    backend->DestroyBatch(batch);
}

int Run(int32_t device_index) {
    NativeAggregateBackendRequirements requirements;
    requirements.numeric_pair_count_window = true;
    requirements.temporal_count_once = true;
    requirements.multi_key_count_once = true;
    requirements.string_dictionary = true;
    std::string error;
    auto backend = NativeAggregateBackend::Open(
        device_index, requirements, error);
    Require(backend != nullptr, "backend open failed: " + error);
    CheckPairWindow(backend, device_index);
    CheckTemporalWindow(backend);
    CheckMultiKeyWindow(backend);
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
