// SPDX-License-Identifier: Apache-2.0
#include "tqex_string_case_c_api.h"

#include "tqex_batch_internal.hpp"
#include "tqex_exact_code_domain_internal.hpp"
#include "tqex_string_case_internal.hpp"
#include "tqex_string_dictionary_internal.hpp"
#include "tqex_string_tcr_internal.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct TqexStringCaseDictionaryPayload {
    TqexDictionaryDomain source_domain;
    TqexDictionaryDomain derived_domain;
    const tqex_string_dictionary_state *source_dictionary = nullptr;
    at::Device device = at::Device(at::kCPU);
    at::Tensor source_to_derived;
    at::Tensor derived_offsets;
    at::Tensor derived_bytes;
    int64_t resident_payload_bytes = 0;
    int32_t constant_dictionary_code = 0;
    bool reused_source_domain = false;
};

struct tqex_string_case_dictionary_result {
    explicit tqex_string_case_dictionary_result(
        std::shared_ptr<const TqexStringCaseDictionaryPayload> payload_p)
        : payload(std::move(payload_p)) {
    }

    std::shared_ptr<const TqexStringCaseDictionaryPayload> payload;
};

struct tqex_string_case_dictionary_selected_export {
    std::vector<int64_t> offsets {0};
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> validity;
};

struct TqexExactCodeTensorIdentity {
    explicit TqexExactCodeTensorIdentity(const at::Tensor &tensor)
        : impl(tensor.unsafeGetTensorImpl()), storage(tensor.storage().unsafeGetStorageImpl()),
          data(tensor.const_data_ptr()), offset(tensor.storage_offset()),
          sizes(tensor.sizes().vec()), strides(tensor.strides().vec()),
          device(tensor.device()), dtype(tensor.scalar_type()), layout(tensor.layout()) {
    }
    bool Matches(const at::Tensor &tensor) const {
        return tensor.defined() && tensor.unsafeGetTensorImpl() == impl &&
            tensor.layout() == layout && tensor.device() == device &&
            tensor.scalar_type() == dtype && tensor.storage().unsafeGetStorageImpl() == storage &&
            tensor.const_data_ptr() == data && tensor.storage_offset() == offset &&
            tensor.sizes().equals(sizes) && tensor.strides().equals(strides);
    }
    const void *impl;
    const void *storage;
    const void *data;
    int64_t offset;
    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    at::Device device;
    at::ScalarType dtype;
    at::Layout layout;
};

struct tqex_exact_code_domain {
    tqex_exact_code_domain(const TqexBatchColumn &output, const tqex_batch_state &batch,
                          std::shared_ptr<const TqexStringCaseDictionaryPayload> scope_p)
        : values(output.values), validity(output.validity), values_identity(values),
          validity_identity(validity), row_count(batch.row_count), device_index(batch.device_index),
          scope(std::move(scope_p)), dictionary(scope->derived_domain) {
    }
    // Pin both tensor owners, preventing storage-address recycling, and the
    // immutable dictionary scope even after the prepared result is destroyed.
    at::Tensor values;
    at::Tensor validity;
    TqexExactCodeTensorIdentity values_identity;
    TqexExactCodeTensorIdentity validity_identity;
    int64_t row_count;
    int32_t device_index;
    std::shared_ptr<const TqexStringCaseDictionaryPayload> scope;
    TqexDictionaryDomain dictionary;
};

namespace {

void CopyError(char *destination, size_t capacity,
               const std::string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto copy_size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), copy_size);
    destination[copy_size] = '\0';
}

std::string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? std::string(exception.what())
                            : std::string("unknown native exception");
}

bool SameDictionaryDomain(const TqexDictionaryDomain &left,
                          const TqexDictionaryDomain &right) {
    return left.id == right.id &&
           left.cardinality == right.cardinality &&
           left.semantics == right.semantics;
}

int64_t CheckedAdd(int64_t left, int64_t right, const char *label) {
    if (left < 0 || right < 0 ||
        left > std::numeric_limits<int64_t>::max() - right) {
        throw std::overflow_error(std::string(label) +
                                  " byte count overflow");
    }
    return left + right;
}

int64_t CheckedMultiply(int64_t value, int64_t multiplier,
                        const char *label) {
    if (value < 0 || multiplier < 0 ||
        (value != 0 &&
         multiplier > std::numeric_limits<int64_t>::max() / value)) {
        throw std::overflow_error(std::string(label) +
                                  " byte count overflow");
    }
    return value * multiplier;
}

uint64_t MixLineage(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

uint64_t DerivedDomainId(const TqexDictionaryDomain &source_domain,
                         const tqex_string_case_literal &constant) {
    // The v2 MVP accepts only empty, but keep every lineage component explicit
    // so adding another literal never aliases this derived domain.
    auto value = MixLineage(source_domain.id);
    value ^= MixLineage(static_cast<uint64_t>(source_domain.cardinality));
    value ^= MixLineage(static_cast<uint64_t>(
        static_cast<uint32_t>(source_domain.semantics)));
    value ^= MixLineage(static_cast<uint64_t>(constant.byte_length));
    value ^= MixLineage(
        static_cast<uint64_t>(TQEX_STRING_CASE_DICTIONARY_LINEAGE_VERSION));
    value ^= 0x434153455f444943ULL; // "CASE_DIC"
    value = MixLineage(value);
    if (value == 0 || value == source_domain.id) {
        value = MixLineage(value ^ 0xd6e8feb86659fd93ULL);
    }
    return value == 0 ? 1 : value;
}

void ValidateSelection(const tqex_batch_state &batch,
                       const at::Device &device) {
    if (!batch.selection.defined() || batch.selection.device() != device ||
        batch.selection.scalar_type() != at::kBool ||
        batch.selection.dim() != 1 ||
        batch.selection.numel() != batch.row_count) {
        throw std::invalid_argument(
            "resident batch selection must be a row-aligned BOOL tensor");
    }
}

const TqexBatchColumn &ValidateBoolColumn(
    const tqex_batch_state &batch, int32_t slot,
    const at::Device &device) {
    if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
        throw std::out_of_range(
            "dictionary string CASE condition slot is out of range");
    }
    const auto &column = batch.columns[static_cast<size_t>(slot)];
    if (column.scalar_type != TQEX_BATCH_SCALAR_BOOL ||
        !column.values.defined() || column.values.device() != device ||
        column.values.scalar_type() != at::kBool ||
        column.values.dim() != 1 ||
        column.values.numel() != batch.row_count ||
        !column.validity.defined() ||
        column.validity.device() != device ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.dim() != 1 ||
        column.validity.numel() != batch.row_count) {
        throw std::invalid_argument(
            "dictionary string CASE condition must be row-aligned resident BOOL");
    }
    return column;
}

const TqexBatchColumn &ValidateSourceColumn(
    const tqex_batch_state &batch, int32_t slot,
    const at::Device &device, TqexDictionaryDomain *domain_out) {
    if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
        throw std::out_of_range(
            "dictionary string CASE source slot is out of range");
    }
    const auto &column = batch.columns[static_cast<size_t>(slot)];
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.dictionary_codes.defined() ||
        column.dictionary_codes.device() != device ||
        column.dictionary_codes.scalar_type() != at::kInt ||
        column.dictionary_codes.dim() != 1 ||
        column.dictionary_codes.numel() != batch.row_count ||
        !column.validity.defined() ||
        column.validity.device() != device ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.dim() != 1 ||
        column.validity.numel() != batch.row_count) {
        throw std::invalid_argument(
            "dictionary string CASE source requires row-aligned authoritative VARCHAR codes and validity");
    }
    const auto domain = TqexQueryDictionaryDomain(column);
    if (domain.id == 0 || domain.cardinality < 0 ||
        domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
        throw std::invalid_argument(
            "dictionary string CASE source requires authoritative exact-lex domain lineage");
    }
    if (domain_out) {
        *domain_out = domain;
    }
    return column;
}

void ReserveOutputSlot(const tqex_batch_state &batch,
                       int32_t *output_slot) {
    if (!output_slot) {
        throw std::invalid_argument(
            "dictionary string CASE output slot must not be null");
    }
    if (batch.columns.size() >=
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error(
            "resident batch column count exceeds int32 range");
    }
}

std::shared_ptr<TqexStringCaseDictionaryPayload>
PrepareDictionaryPayload(
    const tqex_string_case_state *state,
    tqex_string_dictionary_state *dictionary,
    const tqex_batch_state *source_batch, int32_t source_slot,
    const tqex_string_case_literal *constant,
    int64_t max_resident_payload_bytes) {
    if (!state || !dictionary || !source_batch || !constant) {
        throw std::invalid_argument(
            "string CASE state, dictionary, source batch, and constant must not be null");
    }
    if (constant->byte_length < 0 ||
        (constant->byte_length > 0 && !constant->bytes)) {
        throw std::invalid_argument(
            "dictionary string CASE constant layout is invalid");
    }
    if (constant->byte_length != 0) {
        throw std::invalid_argument(
            "dictionary string CASE v2 supports only the empty-string constant");
    }
    if (max_resident_payload_bytes < 0) {
        throw std::invalid_argument(
            "dictionary string CASE resident payload budget must be non-negative");
    }
    const auto &device = TqexStringCaseStateDevice(state);
    if (source_batch->device != device) {
        throw std::invalid_argument(
            "source batch and string CASE state devices differ");
    }
    TqexDictionaryDomain source_domain;
    (void)ValidateSourceColumn(
        *source_batch, source_slot, device, &source_domain);
    if (source_domain.cardinality >
        std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument(
            "dictionary string CASE source cardinality exceeds INT32 codes");
    }

    TqexStringDictionaryCategorySnapshot categories;
    if (!TqexStringDictionarySnapshotCategories(
            dictionary, source_domain, device, &categories)) {
        throw std::invalid_argument(
            "dictionary string CASE source dictionary domain mismatch");
    }
    if (!categories.offsets.defined() || !categories.bytes.defined() ||
        categories.offsets.device() != device ||
        categories.bytes.device() != device ||
        categories.offsets.scalar_type() != at::kLong ||
        categories.bytes.scalar_type() != at::kByte ||
        categories.offsets.dim() != 1 || categories.bytes.dim() != 1 ||
        categories.offsets.numel() != source_domain.cardinality + 1) {
        throw std::runtime_error(
            "authoritative source dictionary category layout is invalid");
    }

    const auto empty_exists = source_domain.cardinality > 0 &&
        categories.offsets.narrow(0, 1, 1).item<int64_t>() == 0;
    auto payload = std::make_shared<TqexStringCaseDictionaryPayload>();
    payload->source_domain = source_domain;
    payload->source_dictionary = dictionary;
    payload->device = device;
    payload->derived_bytes = categories.bytes;
    payload->constant_dictionary_code = 0;
    payload->reused_source_domain = empty_exists;

    if (empty_exists) {
        payload->derived_domain = source_domain;
        payload->derived_offsets = categories.offsets;
        payload->resident_payload_bytes = 0;
        return payload;
    }
    if (source_domain.cardinality >=
        std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument(
            "dictionary string CASE derived cardinality exceeds INT32 codes");
    }
    const auto offsets_bytes = CheckedMultiply(
        CheckedAdd(source_domain.cardinality, 2,
                   "dictionary string CASE derived offsets"),
        static_cast<int64_t>(sizeof(int64_t)),
        "dictionary string CASE derived offsets");
    const auto remap_bytes = CheckedMultiply(
        source_domain.cardinality,
        static_cast<int64_t>(sizeof(int32_t)),
        "dictionary string CASE source remap");
    const auto required = CheckedAdd(
        offsets_bytes, remap_bytes,
        "dictionary string CASE prepared payload");
    if (required > max_resident_payload_bytes) {
        throw std::runtime_error(
            "dictionary string CASE prepared payload budget exceeded: requires " +
            std::to_string(required) + " bytes, budget is " +
            std::to_string(max_resident_payload_bytes));
    }

    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    const auto int_options =
        at::TensorOptions().dtype(at::kInt).device(device);
    payload->derived_offsets = at::cat(
        {at::zeros({1}, long_options), categories.offsets}, 0);
    payload->source_to_derived =
        at::arange(source_domain.cardinality, int_options).add(1);
    payload->resident_payload_bytes = CheckedAdd(
        tqex::string_tcr::TensorPayloadBytes(payload->derived_offsets),
        tqex::string_tcr::TensorPayloadBytes(payload->source_to_derived),
        "dictionary string CASE prepared payload");
    if (payload->resident_payload_bytes != required) {
        throw std::runtime_error(
            "dictionary string CASE prepared payload accounting mismatch");
    }
    payload->derived_domain = {
        DerivedDomainId(source_domain, *constant),
        source_domain.cardinality + 1,
        TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1};
    return payload;
}

const TqexBatchColumn &ValidatePreparedSource(
    const tqex_string_case_dictionary_result *result,
    const tqex_batch_state *batch, int32_t source_slot) {
    if (!result || !result->payload || !batch) {
        throw std::invalid_argument(
            "dictionary string CASE result and resident batch must not be null");
    }
    const auto &payload = *result->payload;
    if (batch->device != payload.device) {
        throw std::invalid_argument(
            "resident batch and dictionary string CASE result devices differ");
    }
    TqexDictionaryDomain domain;
    const auto &source = ValidateSourceColumn(
        *batch, source_slot, payload.device, &domain);
    if (!SameDictionaryDomain(domain, payload.source_domain)) {
        throw std::invalid_argument(
            "dictionary string CASE source domain lineage mismatch");
    }
    return source;
}

void AppendPreparedCodes(
    const TqexStringCaseDictionaryPayload &payload,
    tqex_batch_state *batch, const TqexBatchColumn &condition,
    const TqexBatchColumn &source, int32_t *output_slot) {
    const auto true_condition =
        condition.validity.logical_and(condition.values);
    at::Tensor remapped_source;
    if (payload.reused_source_domain) {
        remapped_source = source.dictionary_codes;
    } else if (payload.source_to_derived.numel() == 0) {
        remapped_source = at::zeros_like(source.dictionary_codes);
    } else {
        const auto safe_source_codes = at::where(
            source.validity, source.dictionary_codes,
            at::zeros_like(source.dictionary_codes));
        remapped_source = payload.source_to_derived.index_select(
            0, safe_source_codes.to(at::kLong));
    }
    const auto take_source = true_condition.logical_and(source.validity);
    const auto constant_codes = at::full_like(
        source.dictionary_codes, payload.constant_dictionary_code);
    auto values = at::where(take_source, remapped_source, constant_codes);
    auto validity = batch->selection.logical_and(
        true_condition.logical_not().logical_or(source.validity));
    values = at::where(validity, values, at::zeros_like(values));

    TqexBatchColumn output;
    output.scalar_type = TQEX_BATCH_SCALAR_INT32;
    output.values = std::move(values);
    output.validity = std::move(validity);
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(output));
}

} // namespace

const at::Tensor &TqexExactCodeDomainTensor(
    const tqex_exact_code_domain *domain, const tqex_batch_state *batch,
    int32_t source_slot, int64_t &cardinality) {
    if (!domain || !batch || source_slot < 0 ||
        static_cast<size_t>(source_slot) >= batch->columns.size()) {
        throw std::invalid_argument("EXACT_CODE_DOMAIN_INVALID_SOURCE");
    }
    const auto &column = batch->columns[static_cast<size_t>(source_slot)];
    if (!domain->scope || domain->dictionary.id == 0 ||
        domain->dictionary.cardinality < 0 ||
        domain->dictionary.cardinality > std::numeric_limits<int32_t>::max() ||
        domain->dictionary.semantics != TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        !SameDictionaryDomain(domain->dictionary, domain->scope->derived_domain) ||
        column.scalar_type != TQEX_BATCH_SCALAR_INT32 || batch->row_count != domain->row_count ||
        batch->device_index != domain->device_index || batch->device != domain->scope->device ||
        !domain->values_identity.Matches(column.values) ||
        !domain->validity_identity.Matches(column.validity)) {
        throw std::invalid_argument("EXACT_CODE_DOMAIN_SOURCE_MISMATCH");
    }
    cardinality = domain->dictionary.cardinality;
    return domain->values;
}

extern "C" void tqex_exact_code_domain_destroy(tqex_exact_code_domain *domain) {
    delete domain;
}

extern "C" int32_t
tqex_string_case_state_prepare_dictionary_result(
    const tqex_string_case_state *state,
    tqex_string_dictionary_state *dictionary,
    const tqex_batch_state *source_batch, int32_t source_slot,
    const tqex_string_case_literal *constant,
    int64_t max_resident_payload_bytes,
    tqex_string_case_dictionary_result **result, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        *result = nullptr;
    }
    try {
        if (!result) {
            throw std::invalid_argument(
                "dictionary string CASE result output must not be null");
        }
        auto payload = PrepareDictionaryPayload(
            state, dictionary, source_batch, source_slot, constant,
            max_resident_payload_bytes);
        auto prepared =
            std::make_unique<tqex_string_case_dictionary_result>(
                std::move(payload));
        *result = prepared.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary string CASE preparation error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_case_dictionary_result_apply_codes_batch(
    const tqex_string_case_dictionary_result *result,
    tqex_batch_state *batch, int32_t condition_slot,
    int32_t source_slot, int32_t *output_slot, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        const auto &source =
            ValidatePreparedSource(result, batch, source_slot);
        ValidateSelection(*batch, result->payload->device);
        const auto &condition = ValidateBoolColumn(
            *batch, condition_slot, result->payload->device);
        ReserveOutputSlot(*batch, output_slot);
        AppendPreparedCodes(
            *result->payload, batch, condition, source, output_slot);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary string CASE code application error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_case_dictionary_result_apply_codes_batch_with_domain(
    const tqex_string_case_dictionary_result *result, tqex_batch_state *batch,
    int32_t condition_slot, int32_t source_slot, int32_t *output_slot,
    tqex_exact_code_domain **domain, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    if (domain) {
        *domain = nullptr;
    }
    if (!output_slot || !domain || !batch) {
        CopyError(error, error_capacity, "EXACT_CODE_DOMAIN_INVALID_OUTPUT");
        return 1;
    }
    const auto original_columns = batch->columns.size();
    const auto status = tqex_string_case_dictionary_result_apply_codes_batch(
        result, batch, condition_slot, source_slot, output_slot, error, error_capacity);
    if (status != 0) {
        return status;
    }
    try {
        auto authority = std::make_unique<tqex_exact_code_domain>(
            batch->columns[static_cast<size_t>(*output_slot)], *batch, result->payload);
        *domain = authority.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
    } catch (...) {
        CopyError(error, error_capacity, "EXACT_CODE_DOMAIN_ALLOCATION_FAILED");
    }
    batch->columns.resize(original_columns);
    *output_slot = -1;
    return 1;
}

extern "C" int32_t
tqex_string_case_dictionary_result_info(
    const tqex_string_case_dictionary_result *result,
    tqex_string_case_dictionary_info *info, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (info) {
        *info = {};
    }
    try {
        if (!result || !result->payload || !info) {
            throw std::invalid_argument(
                "dictionary string CASE result and info output must not be null");
        }
        const auto &payload = *result->payload;
        info->source_domain_id = payload.source_domain.id;
        info->derived_domain_id = payload.derived_domain.id;
        info->source_cardinality = payload.source_domain.cardinality;
        info->derived_cardinality = payload.derived_domain.cardinality;
        info->derived_string_bytes = payload.derived_bytes.numel();
        info->resident_payload_bytes = payload.resident_payload_bytes;
        info->source_semantics = payload.source_domain.semantics;
        info->derived_semantics = payload.derived_domain.semantics;
        info->constant_dictionary_code = payload.constant_dictionary_code;
        info->reused_source_domain = payload.reused_source_domain ? 1 : 0;
        info->lineage_version =
            TQEX_STRING_CASE_DICTIONARY_LINEAGE_VERSION;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary string CASE result info error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_case_dictionary_result_export_selected(
    const tqex_string_case_dictionary_result *result,
    const int32_t *category_codes, const uint8_t *validity,
    int64_t row_count, int64_t max_selected_string_bytes,
    tqex_string_case_dictionary_selected_export **selected,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (selected) {
        *selected = nullptr;
    }
    try {
        if (!result || !result->payload || !selected) {
            throw std::invalid_argument(
                "dictionary string CASE result and selected output must not be null");
        }
        if (row_count < 0 ||
            row_count > static_cast<int64_t>(
                            TQEX_STRING_CASE_DICTIONARY_SELECTED_MAX_ROWS)) {
            throw std::invalid_argument(
                "dictionary string CASE selected row count exceeds 10000");
        }
        if (max_selected_string_bytes < 0) {
            throw std::invalid_argument(
                "dictionary string CASE selected byte budget must be non-negative");
        }
        if (row_count > 0 && !category_codes) {
            throw std::invalid_argument(
                "dictionary string CASE selected category codes must not be null");
        }
        const auto &payload = *result->payload;
        const auto long_options = at::TensorOptions()
                                      .dtype(at::kLong)
                                      .device(payload.device);
        const auto bool_options = at::TensorOptions()
                                      .dtype(at::kBool)
                                      .device(payload.device);
        at::Tensor resident_codes;
        at::Tensor resident_validity;
        if (row_count == 0) {
            resident_codes = at::empty({0}, long_options);
            resident_validity = at::empty({0}, bool_options);
        } else {
            auto host_codes = at::from_blob(
                const_cast<int32_t *>(category_codes), {row_count},
                at::TensorOptions().dtype(at::kInt).device(at::kCPU));
            resident_codes = host_codes.to(payload.device, at::kLong);
            if (validity) {
                auto host_validity = at::from_blob(
                    const_cast<uint8_t *>(validity), {row_count},
                    at::TensorOptions().dtype(at::kByte).device(at::kCPU));
                resident_validity =
                    host_validity.to(payload.device, at::kBool);
            } else {
                resident_validity = at::ones({row_count}, bool_options);
            }
        }
        if (row_count > 0) {
            const auto invalid_codes = resident_validity.logical_and(
                resident_codes.lt(0).logical_or(
                    resident_codes.ge(payload.derived_domain.cardinality)));
            if (invalid_codes.any().item<bool>()) {
                throw std::invalid_argument(
                    "dictionary string CASE selected category code is out of range");
            }
        }
        const auto safe_codes = at::where(
            resident_validity, resident_codes,
            at::zeros_like(resident_codes));
        const auto starts = payload.derived_offsets.index_select(
            0, safe_codes);
        auto lengths = payload.derived_offsets.index_select(
                           0, safe_codes + 1) -
                       starts;
        lengths = at::where(
            resident_validity, lengths, at::zeros_like(lengths));
        const auto selected_byte_count = lengths.sum().item<int64_t>();
        if (selected_byte_count > max_selected_string_bytes) {
            throw std::runtime_error(
                "dictionary string CASE selected byte budget exceeded: requires " +
                std::to_string(selected_byte_count) + " bytes, budget is " +
                std::to_string(max_selected_string_bytes));
        }
        auto gathered = tqex::string_tcr::GatherStrings(
            payload.derived_offsets, payload.derived_bytes,
            safe_codes, resident_validity);
        if (gathered.bytes.numel() > max_selected_string_bytes) {
            throw std::runtime_error(
                "dictionary string CASE selected byte budget was exceeded after gather");
        }

        auto created = std::make_unique<
            tqex_string_case_dictionary_selected_export>();
        created->offsets.resize(static_cast<size_t>(row_count + 1));
        created->bytes.resize(
            static_cast<size_t>(gathered.bytes.numel()));
        created->validity.resize(static_cast<size_t>(row_count));
        auto host_offsets = at::from_blob(
            created->offsets.data(), {row_count + 1},
            at::TensorOptions().dtype(at::kLong).device(at::kCPU));
        host_offsets.copy_(gathered.offsets);
        if (!created->bytes.empty()) {
            auto host_bytes = at::from_blob(
                created->bytes.data(),
                {static_cast<int64_t>(created->bytes.size())},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            host_bytes.copy_(gathered.bytes);
        }
        if (!created->validity.empty()) {
            auto host_validity = at::from_blob(
                created->validity.data(), {row_count},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            host_validity.copy_(resident_validity);
        }
        *selected = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary string CASE selected export error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_case_dictionary_selected_export_view(
    const tqex_string_case_dictionary_selected_export *selected,
    tqex_string_case_dictionary_selected_view *view, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (view) {
        *view = {};
    }
    try {
        if (!selected || !view) {
            throw std::invalid_argument(
                "dictionary string CASE selected export and view must not be null");
        }
        view->offsets = selected->offsets.data();
        view->bytes = selected->bytes.empty()
                          ? nullptr
                          : selected->bytes.data();
        view->validity = selected->validity.empty()
                             ? nullptr
                             : selected->validity.data();
        view->row_count =
            static_cast<int64_t>(selected->validity.size());
        view->byte_count =
            static_cast<int64_t>(selected->bytes.size());
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary string CASE selected view error");
        return 1;
    }
}

extern "C" void
tqex_string_case_dictionary_selected_export_destroy(
    tqex_string_case_dictionary_selected_export *selected) {
    delete selected;
}

extern "C" void
tqex_string_case_dictionary_result_destroy(
    tqex_string_case_dictionary_result *result) {
    delete result;
}
