// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_aggregate_backend.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using duckdb::shared_ptr;
using duckdb::tqex::NativeAggregateBackend;
using duckdb::tqex::NativeAggregateBackendRequirements;
using duckdb::tqex::NativeStringDictionaryProgram;

namespace {

void Require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int Run(int32_t device_index) {
    NativeAggregateBackendRequirements requirements;
    requirements.sort = true;
    requirements.string_dictionary = true;
    std::string error;
    auto backend = NativeAggregateBackend::Open(
        device_index, requirements, error);
    Require(backend != nullptr, "backend open failed: " + error);
    Require(backend->SupportsRowTopNDictionaryBinding(),
            "row Top-N dictionary binding capability is unavailable");

    const int64_t row_ids[] = {0, 1, 2, 3, 4, 5};
    const int64_t offsets[] = {0, 1, 2, 3, 4, 5, 6};
    const uint8_t bytes[] = {'z', 'a', 'b', 'a', 'c', 'b'};

    auto dictionary = backend->CreateStringDictionary(
        6, 6, 6, 128 * 1024 * 1024);
    auto build_batch = backend->CreateBatch(6);
    const auto build_row_id_slot = backend->AddBatchColumn(
        build_batch, row_ids, TQEX_BATCH_SCALAR_INT64, nullptr);
    const auto build_string_slot = backend->AddBatchStringColumn(
        build_batch, offsets, bytes, 6, nullptr, nullptr);
    backend->UpdateStringDictionaryFromBatch(
        *dictionary, build_batch, build_row_id_slot, build_string_slot);
    backend->FinalizeStringDictionary(*dictionary, 6);
    backend->DestroyBatch(build_batch);

    auto query_batch = backend->CreateBatch(6);
    const auto query_row_id_slot = backend->AddBatchColumn(
        query_batch, row_ids, TQEX_BATCH_SCALAR_INT64, nullptr);
    const auto query_string_slot = backend->AddBatchStringColumn(
        query_batch, offsets, bytes, 6, nullptr, nullptr);
    backend->AttachStringDictionaryToBatch(
        *dictionary, query_batch, query_row_id_slot, query_string_slot,
        64 * 1024 * 1024);

    duckdb::vector<tqex_sort_batch_key_spec> keys {
        tqex_sort_batch_key_spec {
            query_string_slot, TQEX_SORT_SCALAR_STRING, 0, 0}};
    duckdb::vector<tqex_row_topn_column_spec> payloads {
        tqex_row_topn_column_spec {
            query_string_slot, TQEX_SORT_SCALAR_STRING}};
    auto topn = backend->CreateRowTopN(
        keys, payloads, 3, 0, 6, 1024 * 1024);
    bool rejected_bad_slot = false;
    try {
        backend->BindRowTopNDictionary(*topn, 99, dictionary);
    } catch (const std::exception &) {
        rejected_bad_slot = true;
    }
    Require(rejected_bad_slot && topn->dictionary_bindings.empty(),
            "failed row Top-N binding did not roll back retained ownership");
    backend->BindRowTopNDictionary(
        *topn, query_string_slot, dictionary);
    backend->BindRowTopNDictionary(
        *topn, query_string_slot, dictionary);

    auto conflicting_dictionary = backend->CreateStringDictionary(
        1, 1, 1, 128 * 1024 * 1024);
    bool rejected_conflict = false;
    try {
        backend->BindRowTopNDictionary(
            *topn, query_string_slot, conflicting_dictionary);
    } catch (const std::exception &) {
        rejected_conflict = true;
    }
    Require(rejected_conflict && topn->dictionary_bindings.size() == 1,
            "conflicting row Top-N dictionary slot did not fail closed");
    conflicting_dictionary.reset();

    duckdb::weak_ptr<NativeStringDictionaryProgram> retained = dictionary;
    dictionary.reset();
    Require(!retained.expired(),
            "row Top-N program did not retain the dictionary owner");

    backend->UpdateRowTopN(*topn, query_batch);
    int64_t output_count = -1;
    auto outputs = backend->FinalizeRowTopN(*topn, output_count);
    Require(output_count == 3 && outputs.size() == 1,
            "row Top-N wrapper returned an invalid output shape");
    const auto &output = outputs[0];
    Require(output.validity == duckdb::vector<uint8_t>({1, 1, 1}),
            "row Top-N wrapper returned invalid VARCHAR validity");
    Require(output.offsets == duckdb::vector<int64_t>({0, 1, 2, 3}),
            "row Top-N wrapper returned invalid VARCHAR offsets");
    Require(output.bytes == duckdb::vector<uint8_t>({'a', 'a', 'b'}),
            "row Top-N wrapper returned an unexpected selected window");

    backend->DestroyBatch(query_batch);
    topn.reset();
    Require(retained.expired(),
            "dictionary owner outlived the destroyed row Top-N program");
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
