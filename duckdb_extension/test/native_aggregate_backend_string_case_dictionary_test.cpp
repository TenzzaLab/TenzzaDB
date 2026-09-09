// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_aggregate_backend.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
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
    const duckdb::vector<uint8_t> &validity,
    const duckdb::vector<uint8_t> &condition,
    const duckdb::vector<uint8_t> &condition_validity,
    int32_t *string_slot, int32_t *condition_slot) {
    auto batch = backend->CreateBatch(
        static_cast<int64_t>(row_ids.size()));
    const auto row_slot = backend->AddBatchColumn(
        batch, row_ids.data(), TQEX_BATCH_SCALAR_INT64, nullptr);
    *string_slot = backend->AddBatchStringColumn(
        batch, strings.offsets.data(), strings.bytes.data(),
        static_cast<int64_t>(strings.bytes.size()), validity.data(),
        nullptr);
    *condition_slot = backend->AddBatchColumn(
        batch, condition.data(), TQEX_BATCH_SCALAR_BOOL,
        condition_validity.data());
    backend->AttachStringDictionaryToBatch(
        *dictionary, batch, row_slot, *string_slot,
        64 * 1024 * 1024);
    return batch;
}

duckdb::vector<std::string> Unpack(
    const duckdb::tqex::NativeStringCaseSelectedValues &selected) {
    duckdb::vector<std::string> values;
    for (size_t row = 0; row < selected.validity.size(); ++row) {
        if (!selected.validity[row]) {
            values.emplace_back("<NULL>");
            continue;
        }
        const auto length = selected.offsets[row + 1] - selected.offsets[row];
        if (length == 0) values.emplace_back("");
        else values.emplace_back(
            reinterpret_cast<const char *>(selected.bytes.data()) + selected.offsets[row],
            static_cast<size_t>(length));
    }
    return values;
}

int Run(int32_t device_index) {
    NativeAggregateBackendRequirements requirements;
    requirements.string_case_dictionary_result = true;
    std::string error;
    auto backend = NativeAggregateBackend::Open(
        device_index, requirements, error);
    Require(backend != nullptr, "backend open failed: " + error);
    Require(backend->SupportsStringCaseDictionaryResult(),
            "dictionary CASE result capability is unavailable");

    duckdb::vector<std::string> values {
        "b",
        std::string("a") + std::string(1, '\0') + "b",
        std::string("\xC3\xA9"),
        std::string("\xFF", 1),
        "ignored-null",
    };
    duckdb::vector<int64_t> row_ids {0, 1, 2, 3, 4};
    duckdb::vector<uint8_t> validity {1, 1, 1, 1, 0};
    duckdb::vector<uint8_t> condition {1, 0, 1, 1, 1};
    duckdb::vector<uint8_t> condition_validity {1, 1, 1, 0, 1};
    const auto strings = Pack(values);

    auto dictionary = BuildDictionary(
        backend, row_ids, strings, validity);
    const auto source_domain =
        backend->StringDictionaryDomainInfo(*dictionary);
    int32_t source_slot = -1;
    int32_t condition_slot = -1;
    auto query = CreateAttachedBatch(
        backend, dictionary, row_ids, strings, validity, condition,
        condition_validity, &source_slot, &condition_slot);
    auto case_program = backend->CreateStringCase();

    bool budget_rejected = false;
    try {
        (void)backend->PrepareStringCaseDictionaryResult(
            *case_program, dictionary, query, source_slot, "", 0);
    } catch (const std::exception &) {
        budget_rejected = true;
    }
    Require(budget_rejected,
            "dictionary CASE preparation ignored its resident budget");

    auto prepared = backend->PrepareStringCaseDictionaryResult(
        *case_program, dictionary, query, source_slot, "",
        64 * 1024 * 1024);
    const auto &info = prepared->Info();
    Require(info.source_domain.id == source_domain.id &&
                info.source_domain.cardinality == source_domain.cardinality &&
                info.source_domain.semantics == source_domain.semantics &&
                info.source_domain.device_index == device_index &&
                info.derived_domain_id != source_domain.id &&
                info.derived_cardinality == 5 &&
                info.derived_string_bytes > 0 &&
                info.resident_payload_bytes > 0 &&
                info.derived_semantics ==
                    TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
                info.constant_dictionary_code == 0 &&
                !info.reused_source_domain &&
                info.lineage_version ==
                    TQEX_STRING_CASE_DICTIONARY_LINEAGE_VERSION,
            "dictionary CASE wrapper returned invalid lineage or metrics");

    duckdb::weak_ptr<NativeStringDictionaryProgram> retained_dictionary =
        dictionary;
    dictionary.reset();
    Require(!retained_dictionary.expired(),
            "dictionary CASE result did not retain its source dictionary");

    const auto codes_slot = backend->ApplyStringCaseDictionaryCodes(
        *prepared, query, condition_slot, source_slot);
    const auto second_codes_slot = backend->ApplyStringCaseDictionaryCodes(
        *prepared, query, condition_slot, source_slot);
    Require(codes_slot == 3 && second_codes_slot == 4,
            "dictionary CASE apply wrapper violated append-only slots");

    duckdb::vector<int32_t> selected_codes {0, 1, 2, 3, 4, 0};
    duckdb::vector<uint8_t> selected_validity {1, 1, 1, 1, 1, 0};
    const auto selected = backend->ExportStringCaseDictionarySelected(
        *prepared, selected_codes, selected_validity, 1024);
    const duckdb::vector<std::string> expected {
        "", std::string("a") + std::string(1, '\0') + "b", "b",
        std::string("\xC3\xA9"), std::string("\xFF", 1), "<NULL>"};
    Require(selected.category_codes == selected_codes &&
                selected.validity == selected_validity &&
                Unpack(selected) == expected,
            "dictionary CASE selected export is not exact");

    const auto masked = backend->ExportStringCaseDictionarySelected(
        *prepared, {std::numeric_limits<int32_t>::min(), 0, 1, std::numeric_limits<int32_t>::max()},
        {0, 2, 7, 0}, 3);
    Require(masked.validity == duckdb::vector<uint8_t>({0, 1, 1, 0}) &&
            Unpack(masked) == duckdb::vector<std::string>({"<NULL>", "", std::string("a\0b", 3), "<NULL>"}),
            "base CASE decode lost masked invalid codes or valid empty semantics");
    bool invalid_code_rejected = false;
    try {
        (void)backend->ExportStringCaseDictionarySelected(*prepared, {5}, {1}, 1024);
    } catch (const std::exception &) { invalid_code_rejected = true; }
    Require(invalid_code_rejected, "CASE decode accepted a valid out-of-range derived code");
    // The base exporter handles <=4096 rows; larger CASE windows must keep the
    // established <=10000-row native exporter with identical byte semantics.
    for (const auto count : {int64_t(4096), int64_t(4097)}) {
        duckdb::vector<int32_t> codes(static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) codes[i] = static_cast<int32_t>(i % 5);
        const auto boundary = backend->ExportStringCaseDictionarySelected(*prepared, codes, {}, count * 3);
        const auto decoded = Unpack(boundary);
        Require(decoded.size() == static_cast<size_t>(count) && boundary.category_codes == codes,
                "CASE export changed output size/codes at the base exporter boundary");
        for (int64_t i = 0; i < count; ++i)
            Require(decoded[i] == expected[i % 5], "CASE base/legacy decode boundary byte mismatch");
    }
    const auto empty_selected = backend->ExportStringCaseDictionarySelected(*prepared, {}, {}, 0);
    Require(empty_selected.offsets == duckdb::vector<int64_t>({0}) && empty_selected.bytes.empty() &&
            empty_selected.validity.empty(), "empty selected CASE export is malformed");

    bool selected_budget_rejected = false;
    try {
        (void)backend->ExportStringCaseDictionarySelected(
            *prepared, duckdb::vector<int32_t> {2},
            duckdb::vector<uint8_t> {1}, 0);
    } catch (const std::exception &) {
        selected_budget_rejected = true;
    }
    Require(selected_budget_rejected,
            "dictionary CASE selected export ignored its byte budget");

    duckdb::vector<std::string> empty_values {"", "a"};
    duckdb::vector<int64_t> empty_row_ids {0, 1};
    duckdb::vector<uint8_t> empty_validity {1, 1};
    duckdb::vector<uint8_t> empty_condition {0, 1};
    const auto empty_strings = Pack(empty_values);
    auto empty_dictionary = BuildDictionary(
        backend, empty_row_ids, empty_strings, empty_validity);
    int32_t empty_source_slot = -1;
    int32_t empty_condition_slot = -1;
    auto empty_query = CreateAttachedBatch(
        backend, empty_dictionary, empty_row_ids, empty_strings,
        empty_validity, empty_condition, empty_validity,
        &empty_source_slot, &empty_condition_slot);
    auto reused = backend->PrepareStringCaseDictionaryResult(
        *case_program, empty_dictionary, empty_query,
        empty_source_slot, "", 0);
    Require(reused->Info().reused_source_domain &&
                reused->Info().derived_domain_id ==
                    reused->Info().source_domain.id &&
                reused->Info().resident_payload_bytes == 0,
            "dictionary CASE did not reuse an existing empty category");
    const auto reused_selected = backend->ExportStringCaseDictionarySelected(
        *reused, {1, 0, std::numeric_limits<int32_t>::min()}, {2, 1, 0}, 1);
    Require(Unpack(reused_selected) == duckdb::vector<std::string>({"a", "", "<NULL>"}) &&
            reused_selected.validity == duckdb::vector<uint8_t>({1, 1, 0}),
            "CASE reused domain did not decode through unchanged source codes");

    const duckdb::vector<std::string> null_values {"ignored", "also-ignored"};
    const duckdb::vector<uint8_t> null_validity {0, 0};
    const auto null_strings = Pack(null_values);
    auto null_dictionary = BuildDictionary(backend, empty_row_ids, null_strings, null_validity);
    int32_t null_source_slot = -1, null_condition_slot = -1;
    auto null_query = CreateAttachedBatch(backend, null_dictionary, empty_row_ids, null_strings,
        null_validity, empty_condition, empty_validity, &null_source_slot, &null_condition_slot);
    auto null_prepared = backend->PrepareStringCaseDictionaryResult(
        *case_program, null_dictionary, null_query, null_source_slot, "", 1024);
    null_dictionary.reset();
    const auto null_selected = backend->ExportStringCaseDictionarySelected(
        *null_prepared, {0, std::numeric_limits<int32_t>::max(), 0}, {1, 0, 2}, 0);
    Require(Unpack(null_selected) == duckdb::vector<std::string>({"", "<NULL>", ""}) &&
            null_selected.validity == duckdb::vector<uint8_t>({1, 0, 1}) && null_selected.bytes.empty(),
            "CASE empty source domain lost valid constant or masked NULL output");
    backend->DestroyBatch(null_query);
    null_prepared.reset();

    backend->DestroyBatch(empty_query);
    reused.reset();
    empty_dictionary.reset();
    backend->DestroyBatch(query);
    case_program.reset();
    duckdb::weak_ptr<NativeAggregateBackend> retained_backend = backend;
    backend.reset();
    Require(!retained_backend.expired(),
            "dictionary CASE result did not retain its backend module");
    prepared.reset();
    Require(retained_dictionary.expired() && retained_backend.expired(),
            "dictionary CASE anchors outlived result destruction");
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
