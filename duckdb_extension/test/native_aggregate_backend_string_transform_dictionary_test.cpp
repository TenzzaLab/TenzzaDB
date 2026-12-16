// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_aggregate_backend.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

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

struct ResidentStrings {
    duckdb::vector<int64_t> offsets {0};
    duckdb::vector<uint8_t> bytes;
};

ResidentStrings Pack(const duckdb::vector<std::string> &values) {
    ResidentStrings packed;
    for (const auto &value : values) {
        packed.bytes.insert(packed.bytes.end(), value.begin(), value.end());
        packed.offsets.push_back(
            static_cast<int64_t>(packed.bytes.size()));
    }
    return packed;
}

shared_ptr<NativeStringDictionaryProgram> BuildDictionary(
    const shared_ptr<NativeAggregateBackend> &backend,
    const duckdb::vector<int64_t> &row_ids,
    const ResidentStrings &strings,
    const duckdb::vector<uint8_t> &validity) {
    auto dictionary = backend->CreateStringDictionary(
        static_cast<int64_t>(row_ids.size()),
        static_cast<int64_t>(row_ids.size()),
        static_cast<int64_t>(strings.bytes.size()),
        128 * 1024 * 1024);
    auto batch = backend->CreateBatch(
        static_cast<int64_t>(row_ids.size()));
    const auto row_slot = backend->AddBatchColumn(
        batch, row_ids.data(), TQEX_BATCH_SCALAR_INT64, nullptr);
    const auto string_slot = backend->AddBatchStringColumn(
        batch, strings.offsets.data(), strings.bytes.data(),
        static_cast<int64_t>(strings.bytes.size()), validity.data(),
        nullptr);
    backend->UpdateStringDictionaryFromBatch(
        *dictionary, batch, row_slot, string_slot);
    backend->FinalizeStringDictionary(
        *dictionary, static_cast<int64_t>(row_ids.size()));
    backend->DestroyBatch(batch);
    return dictionary;
}

tqex_batch_state *CreateAttachedBatch(
    const shared_ptr<NativeAggregateBackend> &backend,
    const shared_ptr<NativeStringDictionaryProgram> &dictionary,
    const duckdb::vector<int64_t> &row_ids,
    const ResidentStrings &strings,
    const duckdb::vector<uint8_t> &validity, int32_t *string_slot) {
    auto batch = backend->CreateBatch(
        static_cast<int64_t>(row_ids.size()));
    const auto row_slot = backend->AddBatchColumn(
        batch, row_ids.data(), TQEX_BATCH_SCALAR_INT64, nullptr);
    *string_slot = backend->AddBatchStringColumn(
        batch, strings.offsets.data(), strings.bytes.data(),
        static_cast<int64_t>(strings.bytes.size()), validity.data(),
        nullptr);
    backend->AttachStringDictionaryToBatch(
        *dictionary, batch, row_slot, *string_slot,
        64 * 1024 * 1024);
    return batch;
}

int Run(int32_t device_index) {
    NativeAggregateBackendRequirements requirements;
    requirements.string_transform_dictionary_result = true;
    std::string error;
    auto backend = NativeAggregateBackend::Open(
        device_index, requirements, error);
    Require(backend != nullptr, "backend open failed: " + error);
    Require(backend->SupportsStringTransformDictionaryResult(),
            "dictionary transform result capability is unavailable");

    duckdb::vector<std::string> values {
        "http://www.alpha.example/x",
        "http://alpha.example/y",
        std::string("https://www.\xC3\xA9.example/z"),
        "not-a-url",
        "",
        std::string("http://nul") + std::string(1, '\0') + "host/x",
        "ignored-null",
    };
    duckdb::vector<int64_t> row_ids {0, 1, 2, 3, 4, 5, 6};
    duckdb::vector<uint8_t> validity {1, 1, 1, 1, 1, 1, 0};
    const auto strings = Pack(values);

    auto dictionary = BuildDictionary(
        backend, row_ids, strings, validity);
    int32_t source_slot = -1;
    auto query = CreateAttachedBatch(
        backend, dictionary, row_ids, strings, validity, &source_slot);

    // Unparameterized hardcoded URL host extraction must fail closed; callers must
    // pass an explicit TqexDelimitedCaptureSpec through the parameterized GPU API.
    bool hardcoded_url_rejected = false;
    try {
        (void)backend->CreateStringTransform(
            TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT);
    } catch (const std::exception &ex) {
        const std::string msg = ex.what();
        hardcoded_url_rejected =
            (msg.find("TqexDelimitedCaptureSpec") != std::string::npos);
    }
    Require(hardcoded_url_rejected,
            "unparameterized TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT was not rejected");

    // Non-hardcoded dictionary LUT transform (UTF-8 codepoint length) continues to work.
    auto len_transform = backend->CreateStringTransform(
        TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH);
    const auto len_eval = backend->EvaluateStringTransformDictionaryBatch(
        *len_transform, *dictionary, query, source_slot, 64 * 1024 * 1024);
    Require(len_eval.used_dictionary_lut && len_eval.output_slot == 2,
            "UTF-8 codepoint length dictionary transform LUT failed");

    backend->DestroyBatch(query);
    len_transform.reset();
    dictionary.reset();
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
