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

duckdb::vector<std::string> Unpack(
    const duckdb::tqex::NativeStringTransformSelectedValues &selected) {
    duckdb::vector<std::string> values;
    for (size_t row = 0; row < selected.validity.size(); ++row) {
        if (!selected.validity[row]) {
            values.emplace_back("<NULL>");
            continue;
        }
        values.emplace_back(
            reinterpret_cast<const char *>(selected.bytes.data()) +
                selected.offsets[row],
            static_cast<size_t>(selected.offsets[row + 1] -
                                selected.offsets[row]));
    }
    return values;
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
    const auto source_domain =
        backend->StringDictionaryDomainInfo(*dictionary);
    int32_t source_slot = -1;
    auto query = CreateAttachedBatch(
        backend, dictionary, row_ids, strings, validity, &source_slot);
    auto transform = backend->CreateStringTransform(
        TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN);

    bool budget_rejected = false;
    try {
        (void)backend->PrepareStringTransformDictionaryResult(
            *transform, dictionary, query, source_slot, 0);
    } catch (const std::exception &) {
        budget_rejected = true;
    }
    Require(budget_rejected,
            "dictionary result preparation ignored its resident budget");

    auto prepared = backend->PrepareStringTransformDictionaryResult(
        *transform, dictionary, query, source_slot, 64 * 1024 * 1024);
    const auto &info = prepared->Info();
    Require(info.source_domain.id == source_domain.id &&
                info.source_domain.cardinality == source_domain.cardinality &&
                info.source_domain.semantics == source_domain.semantics &&
                info.source_domain.device_index == device_index &&
                info.derived_domain_id != 0 &&
                info.derived_cardinality == 5 &&
                info.derived_string_bytes > 0 &&
                info.resident_payload_bytes >= info.derived_string_bytes &&
                info.derived_semantics ==
                    TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
                info.transform_kind ==
                    TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN &&
                info.lineage_version ==
                    TQEX_STRING_TRANSFORM_DICTIONARY_LINEAGE_VERSION,
            "dictionary result wrapper returned invalid lineage or metrics");

    duckdb::weak_ptr<NativeStringDictionaryProgram> retained_dictionary =
        dictionary;
    dictionary.reset();
    Require(!retained_dictionary.expired(),
            "dictionary result did not retain its source dictionary");

    const auto codes_slot = backend->ApplyStringTransformDictionaryCodes(
        *prepared, query, source_slot);
    const auto lengths_slot =
        backend->ApplyStringTransformDictionarySourceLengths(
            *prepared, query, source_slot);
    const auto second_codes_slot =
        backend->ApplyStringTransformDictionaryCodes(
            *prepared, query, source_slot);
    Require(codes_slot == 2 && lengths_slot == 3 && second_codes_slot == 4,
            "dictionary result apply wrappers violated append-only slots");

    duckdb::vector<int32_t> selected_codes {0, 1, 2, 3, 4, 4, 1};
    duckdb::vector<uint8_t> selected_validity {1, 1, 1, 1, 1, 0, 1};
    const auto selected =
        backend->ExportStringTransformDictionarySelected(
            *prepared, selected_codes, selected_validity, 1024);
    const duckdb::vector<std::string> expected {
        "", "alpha.example", "not-a-url",
        std::string("nul") + std::string(1, '\0') + "host",
        std::string("\xC3\xA9.example"), "<NULL>", "alpha.example"};
    Require(selected.category_codes == selected_codes &&
                selected.validity == selected_validity &&
                Unpack(selected) == expected,
            "dictionary result selected export is not exact");

    bool selected_budget_rejected = false;
    try {
        (void)backend->ExportStringTransformDictionarySelected(
            *prepared, duckdb::vector<int32_t> {1},
            duckdb::vector<uint8_t> {1}, 0);
    } catch (const std::exception &) {
        selected_budget_rejected = true;
    }
    Require(selected_budget_rejected,
            "dictionary selected export ignored its byte budget");

    auto other_dictionary = BuildDictionary(
        backend, row_ids, strings, validity);
    int32_t other_source_slot = -1;
    auto other_query = CreateAttachedBatch(
        backend, other_dictionary, row_ids, strings, validity,
        &other_source_slot);
    bool mismatch_rejected = false;
    try {
        (void)backend->ApplyStringTransformDictionaryCodes(
            *prepared, other_query, other_source_slot);
    } catch (const std::exception &) {
        mismatch_rejected = true;
    }
    Require(mismatch_rejected,
            "dictionary result accepted a mismatched source lineage");

    backend->DestroyBatch(other_query);
    other_dictionary.reset();
    backend->DestroyBatch(query);
    transform.reset();
    duckdb::weak_ptr<NativeAggregateBackend> retained_backend = backend;
    backend.reset();
    Require(!retained_backend.expired(),
            "dictionary result did not retain its backend module");
    prepared.reset();
    Require(retained_dictionary.expired() && retained_backend.expired(),
            "dictionary result anchors outlived result destruction");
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
