// SPDX-License-Identifier: Apache-2.0
// C ABI bridge for string predicates, transforms, CASE expressions, distinct counts, and dictionaries.
#include "c_abi_bridge_internal.hpp"
#include "tqex/execution/exact_code_domain.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <utility>

namespace duckdb {
namespace tqex {

shared_ptr<NativeStringProgram> NativeAggregateBackend::CreateStringFilter(
    const tqex_string_predicate &predicate) {
    auto string_create_fn = RequireFeature(syms->string_create, "string filter", "creation");
    auto string_destroy_fn = RequireFeature(syms->string_destroy, "string filter", "destruction");
    tqex_string_state *state = nullptr;
    std::array<char, TQEX_STRING_C_API_ERROR_CAPACITY> error {};
    if (string_create_fn(&predicate, device_index, &state, error.data(), error.size()) != 0 ||
        !state) {
        const string detail = error[0] ? string(error.data()) : "unknown string filter creation failure";
        throw ExecutorException("TQEX native string filter creation failed: " + detail);
    }
    return shared_ptr<NativeStringProgram>(new NativeStringProgram(string_destroy_fn, state));
}

void NativeAggregateBackend::ApplyStringFilter(const NativeStringProgram &program,
                                               tqex_batch_state *batch,
                                               int32_t column_slot) const {
    auto string_evaluate_batch_fn =
        RequireFeature(syms->string_evaluate_batch, "string filter", "evaluation");
    std::array<char, TQEX_STRING_C_API_ERROR_CAPACITY> error {};
    if (string_evaluate_batch_fn(program.state, batch, column_slot, error.data(),
                                 error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown string filter evaluation failure";
        throw ExecutorException("TQEX native string filter evaluation failed: " + detail);
    }
}

bool NativeAggregateBackend::ApplyStringFilterWithDictionary(
    const NativeStringProgram &program,
    const NativeStringDictionaryProgram &dictionary,
    tqex_batch_state *batch, int32_t column_slot,
    int64_t max_predicate_lut_cache_bytes) const {
    auto evaluate_fn = RequireFeature(
        syms->string_evaluate_dictionary_batch, "string dictionary predicate LUT",
        "evaluation");
    if (max_predicate_lut_cache_bytes < 0) {
        throw InvalidInputException(
            "TQEX native string predicate LUT bound must be non-negative");
    }
    int32_t used_predicate_lut = 0;
    std::array<char, TQEX_STRING_C_API_ERROR_CAPACITY> error {};
    if (evaluate_fn(
            program.state, dictionary.state, batch, column_slot,
            max_predicate_lut_cache_bytes, &used_predicate_lut,
            error.data(), error.size()) != 0 ||
        (used_predicate_lut != 0 && used_predicate_lut != 1)) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown string dictionary predicate evaluation failure";
        throw ExecutorException(
            "TQEX native string dictionary predicate evaluation failed: " +
            detail);
    }
    return used_predicate_lut != 0;
}

int32_t NativeAggregateBackend::ApplyStringFilterAppendBool(const NativeStringProgram &program,
                                                            tqex_batch_state *batch,
                                                            int32_t column_slot) const {
    auto string_append_bool_fn =
        RequireFeature(syms->string_append_bool, "string append bool", "evaluation");
    int32_t output_slot = -1;
    std::array<char, TQEX_STRING_C_API_ERROR_CAPACITY> error {};
    if (string_append_bool_fn(program.state, batch, column_slot, &output_slot, error.data(),
                              error.size()) != 0 || output_slot < 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown string append bool evaluation failure";
        throw ExecutorException("TQEX native string append bool evaluation failed: " + detail);
    }
    return output_slot;
}

shared_ptr<NativeStringTransformProgram>
NativeAggregateBackend::CreateStringTransform(int32_t kind) const {
    tqex_string_transform_spec spec {};
    spec.kind = kind;
    return CreateStringTransform(spec);
}

shared_ptr<NativeStringTransformProgram>
NativeAggregateBackend::CreateStringTransform(
    const tqex_string_transform_spec &spec) const {
    const auto output_scalar_type = StringTransformOutputScalarType(spec.kind);
    auto create_fn = RequireFeature(syms->string_transform_create, "string transform", "creation");
    auto destroy_fn =
        RequireFeature(syms->string_transform_destroy, "string transform", "destruction");
    tqex_string_transform_state *state = nullptr;
    std::array<char, TQEX_STRING_TRANSFORM_C_API_ERROR_CAPACITY> error {};
    if (create_fn(&spec, device_index, &state, error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown string transform creation failure";
        throw ExecutorException("TQEX native string transform creation failed: " + detail);
    }
    return shared_ptr<NativeStringTransformProgram>(
        new NativeStringTransformProgram(destroy_fn, state, spec.kind,
                                         output_scalar_type, device_index));
}

int32_t NativeAggregateBackend::EvaluateStringTransformBatch(
    const NativeStringTransformProgram &program, tqex_batch_state *batch,
    int32_t input_slot) const {
    auto evaluate_fn = RequireFeature(syms->string_transform_evaluate_batch,
                                      "string transform", "evaluation");
    auto column_count_fn = RequireFeature(syms->batch_column_count, "string transform",
                                          "batch column validation");
    auto batch_device_index_fn = RequireFeature(batch_device_index, "string transform",
                                                "batch device validation");
    if (!program.state) {
        throw InvalidInputException("TQEX string transform program state must not be null");
    }
    const auto expected_output_type = StringTransformOutputScalarType(program.kind);
    if (program.output_scalar_type != expected_output_type) {
        throw ExecutorException("TQEX string transform output type contract is inconsistent");
    }
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX string transform program belongs to a different backend device");
    }
    if (!batch) {
        throw InvalidInputException("TQEX string transform batch must not be null");
    }
    const auto resident_device_index = batch_device_index_fn(batch);
    if (resident_device_index != device_index ||
        resident_device_index != program.device_index) {
        throw InvalidInputException(
            "TQEX string transform batch, program, and backend devices differ");
    }
    const auto column_count_before = column_count_fn(batch);
    if (column_count_before < 0 || input_slot < 0 || input_slot >= column_count_before) {
        throw InvalidInputException(
            "TQEX string transform input slot is outside the resident batch");
    }

    int32_t output_slot = -1;
    std::array<char, TQEX_STRING_TRANSFORM_C_API_ERROR_CAPACITY> error {};
    if (evaluate_fn(program.state, batch, input_slot, &output_slot, error.data(),
                    error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown string transform evaluation failure";
        throw ExecutorException("TQEX native string transform evaluation failed: " + detail);
    }
    const auto column_count_after = column_count_fn(batch);
    if (output_slot != column_count_before ||
        column_count_after != column_count_before + 1 ||
        output_slot < 0 || output_slot >= column_count_after) {
        throw ExecutorException(
            "TQEX native string transform returned an invalid appended output slot");
    }
    return output_slot;
}

NativeStringTransformEvaluationResult
NativeAggregateBackend::EvaluateStringTransformDictionaryBatch(
    const NativeStringTransformProgram &program,
    const NativeStringDictionaryProgram &dictionary,
    tqex_batch_state *batch, int32_t input_slot,
    int64_t max_transform_lut_cache_bytes) const {
    auto evaluate_fn = RequireFeature(
        syms->string_transform_evaluate_dictionary_batch,
        "string dictionary transform LUT", "evaluation");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "string dictionary transform LUT",
        "batch column validation");
    auto batch_device_index_fn = RequireFeature(
        batch_device_index, "string dictionary transform LUT",
        "batch device validation");
    if (!program.state) {
        throw InvalidInputException(
            "TQEX string transform program state must not be null");
    }
    const auto expected_output_type = StringTransformOutputScalarType(program.kind);
    if (program.output_scalar_type != expected_output_type) {
        throw ExecutorException(
            "TQEX string transform output type contract is inconsistent");
    }
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX string transform program belongs to a different backend device");
    }
    if (!dictionary.state) {
        throw InvalidInputException(
            "TQEX string dictionary program state must not be null");
    }
    (void)StringDictionaryDomainInfo(dictionary);
    if (!batch) {
        throw InvalidInputException(
            "TQEX string dictionary transform batch must not be null");
    }
    const auto resident_device_index = batch_device_index_fn(batch);
    if (resident_device_index != device_index ||
        resident_device_index != program.device_index) {
        throw InvalidInputException(
            "TQEX string dictionary transform batch, program, dictionary, and backend devices differ");
    }
    if (max_transform_lut_cache_bytes < 0) {
        throw InvalidInputException(
            "TQEX native string transform LUT bound must be non-negative");
    }
    const auto column_count_before = column_count_fn(batch);
    if (column_count_before < 0 || input_slot < 0 ||
        input_slot >= column_count_before) {
        throw InvalidInputException(
            "TQEX string dictionary transform input slot is outside the resident batch");
    }

    int32_t output_slot = -1;
    int32_t used_dictionary_lut = 0;
    std::array<char, TQEX_STRING_TRANSFORM_C_API_ERROR_CAPACITY> error {};
    if (evaluate_fn(
            program.state, dictionary.state, batch, input_slot,
            max_transform_lut_cache_bytes, &output_slot,
            &used_dictionary_lut, error.data(), error.size()) != 0) {
        const string detail =
            error[0]
                ? string(error.data())
                : "unknown string dictionary transform evaluation failure";
        throw ExecutorException(
            "TQEX native string dictionary transform evaluation failed: " +
            detail);
    }
    if (used_dictionary_lut != 0 && used_dictionary_lut != 1) {
        throw ExecutorException(
            "TQEX native string dictionary transform returned invalid LUT usage metadata");
    }
    const auto column_count_after = column_count_fn(batch);
    if (output_slot != column_count_before ||
        column_count_after != column_count_before + 1 || output_slot < 0 ||
        output_slot >= column_count_after) {
        throw ExecutorException(
            "TQEX native string dictionary transform returned an invalid appended output slot");
    }
    NativeStringTransformEvaluationResult result;
    result.output_slot = output_slot;
    result.used_dictionary_lut = used_dictionary_lut != 0;
    return result;
}

bool NativeAggregateBackend::SupportsStringTransformDictionaryResult() const {
    return syms->string_transform_prepare_dictionary_result &&
           syms->string_transform_dictionary_apply_codes_batch &&
           syms->string_transform_dictionary_apply_source_lengths_batch &&
           syms->string_transform_dictionary_result_info &&
           syms->string_transform_dictionary_export_selected &&
           syms->string_transform_dictionary_selected_view &&
           syms->string_transform_dictionary_selected_destroy &&
           syms->string_transform_dictionary_result_destroy;
}

shared_ptr<NativeStringTransformDictionaryResult>
NativeAggregateBackend::PrepareStringTransformDictionaryResult(
    const NativeStringTransformProgram &program,
    shared_ptr<NativeStringDictionaryProgram> source_dictionary,
    const tqex_batch_state *source_batch, int32_t source_slot,
    int64_t max_resident_payload_bytes) const {
    auto prepare_fn = RequireFeature(
        syms->string_transform_prepare_dictionary_result,
        "string transform dictionary result", "preparation");
    auto info_fn = RequireFeature(
        syms->string_transform_dictionary_result_info,
        "string transform dictionary result", "lineage inspection");
    auto destroy_fn = RequireFeature(
        syms->string_transform_dictionary_result_destroy,
        "string transform dictionary result", "destruction");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "string transform dictionary result",
        "batch column validation");
    auto batch_device_index_fn = RequireFeature(
        batch_device_index, "string transform dictionary result",
        "batch device validation");
    if (!program.state ||
        program.kind !=
            TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT) {
        throw InvalidInputException(
            "TQEX dictionary result requires a URL host-extract transform program");
    }
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX dictionary result transform belongs to a different backend device");
    }
    if (!source_dictionary || !source_dictionary->state) {
        throw InvalidInputException(
            "TQEX dictionary result source dictionary must not be null");
    }
    const auto source_domain =
        StringDictionaryDomainInfo(*source_dictionary);
    if (!source_batch) {
        throw InvalidInputException(
            "TQEX dictionary result source batch must not be null");
    }
    if (batch_device_index_fn(source_batch) != device_index ||
        source_domain.device_index != device_index) {
        throw InvalidInputException(
            "TQEX dictionary result batch, dictionary, transform, and backend devices differ");
    }
    const auto column_count = column_count_fn(source_batch);
    if (column_count < 0 || source_slot < 0 ||
        source_slot >= column_count) {
        throw InvalidInputException(
            "TQEX dictionary result source slot is outside the resident batch");
    }
    if (max_resident_payload_bytes < 0) {
        throw InvalidInputException(
            "TQEX dictionary result resident payload bound must be non-negative");
    }

    tqex_string_transform_dictionary_result *native_result = nullptr;
    std::array<char, TQEX_STRING_TRANSFORM_C_API_ERROR_CAPACITY> error {};
    if (prepare_fn(
            program.state, source_dictionary->state, source_batch,
            source_slot, max_resident_payload_bytes, &native_result,
            error.data(), error.size()) != 0 || !native_result) {
        const string detail =
            error[0]
                ? string(error.data())
                : "unknown dictionary result preparation failure";
        throw ExecutorException(
            "TQEX native string transform dictionary result preparation failed: " +
            detail);
    }

    std::unique_ptr<tqex_string_transform_dictionary_result,
                    CAbiBridgeSymbols::StringTransformDictionaryResultDestroyFunction>
        native_guard(native_result, destroy_fn);
    tqex_string_transform_dictionary_info native_info {};
    error.fill(0);
    if (info_fn(native_result, &native_info, error.data(),
                error.size()) != 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown dictionary result lineage failure";
        throw ExecutorException(
            "TQEX native string transform dictionary result lineage inspection failed: " +
            detail);
    }
    if (native_info.source_domain_id != source_domain.id ||
        native_info.source_cardinality != source_domain.cardinality ||
        native_info.source_semantics != source_domain.semantics ||
        native_info.source_semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        native_info.derived_domain_id == 0 ||
        native_info.derived_cardinality < 0 ||
        native_info.derived_cardinality > source_domain.cardinality ||
        native_info.derived_string_bytes < 0 ||
        native_info.resident_payload_bytes < 0 ||
        native_info.resident_payload_bytes >
            max_resident_payload_bytes ||
        native_info.derived_string_bytes >
            native_info.resident_payload_bytes ||
        native_info.derived_semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        native_info.transform_kind != program.kind ||
        native_info.lineage_version !=
            TQEX_STRING_TRANSFORM_DICTIONARY_LINEAGE_VERSION) {
        throw ExecutorException(
            "TQEX native string transform dictionary result returned inconsistent lineage or metrics");
    }
    NativeStringTransformDictionaryInfo info;
    info.source_domain = source_domain;
    info.derived_domain_id = native_info.derived_domain_id;
    info.derived_cardinality = native_info.derived_cardinality;
    info.derived_string_bytes = native_info.derived_string_bytes;
    info.resident_payload_bytes = native_info.resident_payload_bytes;
    info.derived_semantics = native_info.derived_semantics;
    info.transform_kind = native_info.transform_kind;
    info.lineage_version = native_info.lineage_version;
    auto wrapped = new NativeStringTransformDictionaryResult(
        destroy_fn, native_result, std::move(info), shared_from_this(),
        std::move(source_dictionary));
    native_guard.release();
    return shared_ptr<NativeStringTransformDictionaryResult>(wrapped);
}

int32_t NativeAggregateBackend::ApplyStringTransformDictionaryCodes(
    const NativeStringTransformDictionaryResult &result,
    tqex_batch_state *batch, int32_t source_slot) const {
    auto apply_fn = RequireFeature(
        syms->string_transform_dictionary_apply_codes_batch,
        "string transform dictionary result", "derived-code application");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "string transform dictionary result",
        "batch column validation");
    auto batch_device_index_fn = RequireFeature(
        batch_device_index, "string transform dictionary result",
        "batch device validation");
    if (!result.result || result.backend_anchor.get() != this ||
        !result.source_dictionary || !result.source_dictionary->state) {
        throw InvalidInputException(
            "TQEX dictionary result belongs to a different or expired backend");
    }
    if (!batch || batch_device_index_fn(batch) != device_index ||
        result.info.source_domain.device_index != device_index) {
        throw InvalidInputException(
            "TQEX dictionary result source batch and backend devices differ");
    }
    const auto column_count_before = column_count_fn(batch);
    if (column_count_before < 0 || source_slot < 0 ||
        source_slot >= column_count_before) {
        throw InvalidInputException(
            "TQEX dictionary result source slot is outside the resident batch");
    }
    int32_t output_slot = -1;
    std::array<char, TQEX_STRING_TRANSFORM_C_API_ERROR_CAPACITY> error {};
    if (apply_fn(result.result, batch, source_slot, &output_slot,
                 error.data(), error.size()) != 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown dictionary derived-code application failure";
        throw ExecutorException(
            "TQEX native string transform dictionary derived-code application failed: " +
            detail);
    }
    const auto column_count_after = column_count_fn(batch);
    if (output_slot != column_count_before ||
        column_count_after != column_count_before + 1) {
        throw ExecutorException(
            "TQEX native string transform dictionary derived-code application returned an invalid output slot");
    }
    return output_slot;
}

int32_t
NativeAggregateBackend::ApplyStringTransformDictionarySourceLengths(
    const NativeStringTransformDictionaryResult &result,
    tqex_batch_state *batch, int32_t source_slot) const {
    auto apply_fn = RequireFeature(
        syms->string_transform_dictionary_apply_source_lengths_batch,
        "string transform dictionary result", "source-length application");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "string transform dictionary result",
        "batch column validation");
    auto batch_device_index_fn = RequireFeature(
        batch_device_index, "string transform dictionary result",
        "batch device validation");
    if (!result.result || result.backend_anchor.get() != this ||
        !result.source_dictionary || !result.source_dictionary->state) {
        throw InvalidInputException(
            "TQEX dictionary result belongs to a different or expired backend");
    }
    if (!batch || batch_device_index_fn(batch) != device_index ||
        result.info.source_domain.device_index != device_index) {
        throw InvalidInputException(
            "TQEX dictionary result source batch and backend devices differ");
    }
    const auto column_count_before = column_count_fn(batch);
    if (column_count_before < 0 || source_slot < 0 ||
        source_slot >= column_count_before) {
        throw InvalidInputException(
            "TQEX dictionary result source slot is outside the resident batch");
    }
    int32_t output_slot = -1;
    std::array<char, TQEX_STRING_TRANSFORM_C_API_ERROR_CAPACITY> error {};
    if (apply_fn(result.result, batch, source_slot, &output_slot,
                 error.data(), error.size()) != 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown dictionary source-length application failure";
        throw ExecutorException(
            "TQEX native string transform dictionary source-length application failed: " +
            detail);
    }
    const auto column_count_after = column_count_fn(batch);
    if (output_slot != column_count_before ||
        column_count_after != column_count_before + 1) {
        throw ExecutorException(
            "TQEX native string transform dictionary source-length application returned an invalid output slot");
    }
    return output_slot;
}

NativeStringTransformSelectedValues
NativeAggregateBackend::ExportStringTransformDictionarySelected(
    const NativeStringTransformDictionaryResult &result,
    const vector<int32_t> &category_codes,
    const vector<uint8_t> &validity,
    int64_t max_selected_string_bytes) const {
    auto export_fn = RequireFeature(
        syms->string_transform_dictionary_export_selected,
        "string transform dictionary result", "selected export");
    auto view_fn = RequireFeature(
        syms->string_transform_dictionary_selected_view,
        "string transform dictionary result", "selected export view");
    auto destroy_fn = RequireFeature(
        syms->string_transform_dictionary_selected_destroy,
        "string transform dictionary result", "selected export destruction");
    if (!result.result || result.backend_anchor.get() != this) {
        throw InvalidInputException(
            "TQEX dictionary result belongs to a different or expired backend");
    }
    if (category_codes.size() >
        TQEX_STRING_TRANSFORM_DICTIONARY_SELECTED_MAX_ROWS) {
        throw InvalidInputException(
            "TQEX dictionary result selected export exceeds 10000 rows");
    }
    if (!validity.empty() && validity.size() != category_codes.size()) {
        throw InvalidInputException(
            "TQEX dictionary result selected validity size differs from category codes");
    }
    if (max_selected_string_bytes < 0) {
        throw InvalidInputException(
            "TQEX dictionary result selected byte bound must be non-negative");
    }

    tqex_string_transform_dictionary_selected_export *selected = nullptr;
    std::array<char, TQEX_STRING_TRANSFORM_C_API_ERROR_CAPACITY> error {};
    if (export_fn(
            result.result,
            category_codes.empty() ? nullptr : category_codes.data(),
            validity.empty() ? nullptr : validity.data(),
            NumericCast<int64_t>(category_codes.size()),
            max_selected_string_bytes, &selected, error.data(),
            error.size()) != 0 || !selected) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown dictionary selected export failure";
        throw ExecutorException(
            "TQEX native string transform dictionary selected export failed: " +
            detail);
    }
    try {
        tqex_string_transform_dictionary_selected_view native_view {};
        error.fill(0);
        if (view_fn(selected, &native_view, error.data(),
                    error.size()) != 0) {
            const string detail =
                error[0] ? string(error.data())
                         : "unknown dictionary selected export view failure";
            throw ExecutorException(
                "TQEX native string transform dictionary selected export view failed: " +
                detail);
        }
        const auto row_count = NumericCast<int64_t>(category_codes.size());
        if (native_view.row_count != row_count ||
            native_view.byte_count < 0 ||
            native_view.byte_count > max_selected_string_bytes ||
            !native_view.offsets ||
            (row_count > 0 && !native_view.validity) ||
            (native_view.byte_count > 0 && !native_view.bytes) ||
            native_view.offsets[0] != 0 ||
            native_view.offsets[row_count] != native_view.byte_count) {
            throw ExecutorException(
                "TQEX native string transform dictionary selected export returned invalid metadata");
        }
        for (int64_t row = 0; row < row_count; ++row) {
            if (native_view.offsets[row] < 0 ||
                native_view.offsets[row] > native_view.offsets[row + 1]) {
                throw ExecutorException(
                    "TQEX native string transform dictionary selected export returned invalid offsets");
            }
        }
        NativeStringTransformSelectedValues output;
        output.category_codes = category_codes;
        output.offsets.assign(native_view.offsets,
                              native_view.offsets + row_count + 1);
        if (native_view.byte_count > 0) {
            output.bytes.assign(native_view.bytes,
                                native_view.bytes + native_view.byte_count);
        }
        if (row_count > 0) {
            output.validity.assign(native_view.validity,
                                   native_view.validity + row_count);
        }
        destroy_fn(selected);
        selected = nullptr;
        return output;
    } catch (...) {
        if (selected) {
            destroy_fn(selected);
        }
        throw;
    }
}

bool NativeAggregateBackend::SupportsStringCaseDictionaryResult() const {
    return syms->string_case_prepare_dictionary_result &&
           syms->string_case_dictionary_apply_codes_batch &&
           syms->string_case_dictionary_result_info &&
           syms->string_case_dictionary_export_selected &&
           syms->string_case_dictionary_selected_view &&
           syms->string_case_dictionary_selected_destroy &&
           syms->string_case_dictionary_result_destroy;
}

shared_ptr<NativeStringCaseDictionaryResult>
NativeAggregateBackend::PrepareStringCaseDictionaryResult(
    const NativeStringCaseProgram &program,
    shared_ptr<NativeStringDictionaryProgram> source_dictionary,
    const tqex_batch_state *source_batch, int32_t source_slot,
    const string &constant, int64_t max_resident_payload_bytes) const {
    auto prepare_fn = RequireFeature(
        syms->string_case_prepare_dictionary_result,
        "string CASE dictionary result", "preparation");
    auto info_fn = RequireFeature(
        syms->string_case_dictionary_result_info,
        "string CASE dictionary result", "lineage inspection");
    auto destroy_fn = RequireFeature(
        syms->string_case_dictionary_result_destroy,
        "string CASE dictionary result", "destruction");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "string CASE dictionary result",
        "batch column validation");
    auto batch_device_index_fn = RequireFeature(
        batch_device_index, "string CASE dictionary result",
        "batch device validation");
    if (!program.state) {
        throw InvalidInputException(
            "TQEX dictionary CASE program must not be null");
    }
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX dictionary CASE program belongs to a different backend device");
    }
    if (!source_dictionary || !source_dictionary->state) {
        throw InvalidInputException(
            "TQEX dictionary CASE source dictionary must not be null");
    }
    const auto source_domain =
        StringDictionaryDomainInfo(*source_dictionary);
    if (!source_batch) {
        throw InvalidInputException(
            "TQEX dictionary CASE source batch must not be null");
    }
    if (batch_device_index_fn(source_batch) != device_index ||
        source_domain.device_index != device_index) {
        throw InvalidInputException(
            "TQEX dictionary CASE batch, dictionary, program, and backend devices differ");
    }
    const auto column_count = column_count_fn(source_batch);
    if (column_count < 0 || source_slot < 0 ||
        source_slot >= column_count) {
        throw InvalidInputException(
            "TQEX dictionary CASE source slot is outside the resident batch");
    }
    if (!constant.empty()) {
        throw InvalidInputException(
            "TQEX dictionary CASE currently supports only an empty-string constant");
    }
    if (max_resident_payload_bytes < 0) {
        throw InvalidInputException(
            "TQEX dictionary CASE resident payload bound must be non-negative");
    }

    const tqex_string_case_literal native_constant {nullptr, 0};
    tqex_string_case_dictionary_result *native_result = nullptr;
    std::array<char, TQEX_STRING_CASE_C_API_ERROR_CAPACITY> error {};
    if (prepare_fn(
            program.state, source_dictionary->state, source_batch,
            source_slot, &native_constant, max_resident_payload_bytes,
            &native_result, error.data(), error.size()) != 0 ||
        !native_result) {
        const string detail =
            error[0]
                ? string(error.data())
                : "unknown dictionary CASE preparation failure";
        throw ExecutorException(
            "TQEX native string CASE dictionary result preparation failed: " +
            detail);
    }

    std::unique_ptr<tqex_string_case_dictionary_result,
                    CAbiBridgeSymbols::StringCaseDictionaryResultDestroyFunction>
        native_guard(native_result, destroy_fn);
    tqex_string_case_dictionary_info native_info {};
    error.fill(0);
    if (info_fn(native_result, &native_info, error.data(),
                error.size()) != 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown dictionary CASE lineage failure";
        throw ExecutorException(
            "TQEX native string CASE dictionary result lineage inspection failed: " +
            detail);
    }
    const bool reused_source_domain =
        native_info.reused_source_domain != 0;
    const bool reuse_lineage_consistent =
        reused_source_domain &&
        native_info.derived_domain_id == source_domain.id &&
        native_info.derived_cardinality == source_domain.cardinality &&
        native_info.resident_payload_bytes == 0;
    const bool derived_lineage_consistent =
        !reused_source_domain &&
        native_info.derived_domain_id != source_domain.id &&
        source_domain.cardinality < std::numeric_limits<int64_t>::max() &&
        native_info.derived_cardinality == source_domain.cardinality + 1 &&
        native_info.resident_payload_bytes > 0;
    if (native_info.source_domain_id != source_domain.id ||
        native_info.source_cardinality != source_domain.cardinality ||
        native_info.source_semantics != source_domain.semantics ||
        native_info.source_semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        native_info.derived_domain_id == 0 ||
        native_info.derived_cardinality <= 0 ||
        native_info.derived_string_bytes < 0 ||
        native_info.resident_payload_bytes < 0 ||
        native_info.resident_payload_bytes >
            max_resident_payload_bytes ||
        native_info.derived_semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        native_info.constant_dictionary_code != 0 ||
        (native_info.reused_source_domain != 0 &&
         native_info.reused_source_domain != 1) ||
        (!reuse_lineage_consistent && !derived_lineage_consistent) ||
        native_info.lineage_version !=
            TQEX_STRING_CASE_DICTIONARY_LINEAGE_VERSION) {
        throw ExecutorException(
            "TQEX native string CASE dictionary result returned inconsistent lineage or metrics");
    }
    NativeStringCaseDictionaryInfo info;
    info.source_domain = source_domain;
    info.derived_domain_id = native_info.derived_domain_id;
    info.derived_cardinality = native_info.derived_cardinality;
    info.derived_string_bytes = native_info.derived_string_bytes;
    info.resident_payload_bytes = native_info.resident_payload_bytes;
    info.derived_semantics = native_info.derived_semantics;
    info.constant_dictionary_code =
        native_info.constant_dictionary_code;
    info.reused_source_domain = reused_source_domain;
    info.lineage_version = native_info.lineage_version;
    auto wrapped = new NativeStringCaseDictionaryResult(
        destroy_fn, native_result, std::move(info), shared_from_this(),
        std::move(source_dictionary));
    native_guard.release();
    return shared_ptr<NativeStringCaseDictionaryResult>(wrapped);
}

bool NativeAggregateBackend::SupportsExactCodeOrderDomains() const {
    return LoadOptionalSymbol<decltype(&tqex_string_case_dictionary_result_apply_codes_batch_with_domain)>(
               handle, true, "tqex_string_case_dictionary_result_apply_codes_batch_with_domain") &&
           LoadOptionalSymbol<decltype(&tqex_exact_code_domain_destroy)>(
               handle, true, "tqex_exact_code_domain_destroy") &&
           LoadOptionalSymbol<decltype(&tqex_multi_key_count_once_export_ordered_with_order_domains)>(
               handle, true, "tqex_multi_key_count_once_export_ordered_with_order_domains");
}

int32_t NativeAggregateBackend::ApplyStringCaseDictionaryCodes(
    const NativeStringCaseDictionaryResult &result,
    tqex_batch_state *batch, int32_t condition_slot,
    int32_t source_slot, shared_ptr<NativeExactCodeDomain> *order_domain) const {
    if (order_domain) {
        order_domain->reset();
    }
    auto apply_fn = RequireFeature(
        syms->string_case_dictionary_apply_codes_batch,
        "string CASE dictionary result", "derived-code application");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "string CASE dictionary result",
        "batch column validation");
    auto batch_device_index_fn = RequireFeature(
        batch_device_index, "string CASE dictionary result",
        "batch device validation");
    if (!result.result || result.backend_anchor.get() != this ||
        !result.source_dictionary || !result.source_dictionary->state) {
        throw InvalidInputException(
            "TQEX dictionary CASE result belongs to a different or expired backend");
    }
    if (!batch || batch_device_index_fn(batch) != device_index ||
        result.info.source_domain.device_index != device_index) {
        throw InvalidInputException(
            "TQEX dictionary CASE source batch and backend devices differ");
    }
    const auto column_count_before = column_count_fn(batch);
    if (column_count_before < 0 || condition_slot < 0 ||
        condition_slot >= column_count_before || source_slot < 0 ||
        source_slot >= column_count_before) {
        throw InvalidInputException(
            "TQEX dictionary CASE condition or source slot is outside the resident batch");
    }
    int32_t output_slot = -1;
    std::array<char, TQEX_STRING_CASE_C_API_ERROR_CAPACITY> error {};
    shared_ptr<NativeExactCodeDomain> authority;
    int32_t status;
    if (order_domain && SupportsExactCodeOrderDomains()) {
        auto apply_domain = LoadOptionalSymbol<decltype(&tqex_string_case_dictionary_result_apply_codes_batch_with_domain)>(
            handle, true, "tqex_string_case_dictionary_result_apply_codes_batch_with_domain");
        auto destroy_domain = LoadOptionalSymbol<decltype(&tqex_exact_code_domain_destroy)>(
            handle, true, "tqex_exact_code_domain_destroy");
        tqex_exact_code_domain *raw_domain = nullptr;
        status = apply_domain(result.result, batch, condition_slot, source_slot,
                              &output_slot, &raw_domain, error.data(), error.size());
        // Guard native ownership before any C++ allocation or validation throws.
        std::unique_ptr<tqex_exact_code_domain, decltype(destroy_domain)> guard(raw_domain, destroy_domain);
        if (status == 0) {
            if (!raw_domain) {
                throw ExecutorException("exact code domain producer returned no authority");
            }
            authority = make_shared_ptr<NativeExactCodeDomain>(
                result.backend_anchor, raw_domain, destroy_domain);
            guard.release();
        }
    } else {
        status = apply_fn(result.result, batch, condition_slot, source_slot,
                          &output_slot, error.data(), error.size());
    }
    if (status != 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown dictionary CASE code application failure";
        throw ExecutorException(
            "TQEX native string CASE dictionary code application failed: " +
            detail);
    }
    const auto column_count_after = column_count_fn(batch);
    if (output_slot != column_count_before ||
        column_count_after != column_count_before + 1) {
        throw ExecutorException(
            "TQEX native string CASE dictionary code application returned an invalid output slot");
    }
    if (order_domain) {
        *order_domain = std::move(authority);
    }
    return output_slot;
}

NativeStringCaseSelectedValues
NativeAggregateBackend::ExportStringCaseDictionarySelected(
    const NativeStringCaseDictionaryResult &result,
    const vector<int32_t> &category_codes,
    const vector<uint8_t> &validity,
    int64_t max_selected_string_bytes) const {
    auto export_fn = RequireFeature(
        syms->string_case_dictionary_export_selected,
        "string CASE dictionary result", "selected export");
    auto view_fn = RequireFeature(
        syms->string_case_dictionary_selected_view,
        "string CASE dictionary result", "selected export view");
    auto destroy_fn = RequireFeature(
        syms->string_case_dictionary_selected_destroy,
        "string CASE dictionary result", "selected export destruction");
    if (!result.result || result.backend_anchor.get() != this ||
        !result.source_dictionary || !result.source_dictionary->state) {
        throw InvalidInputException(
            "TQEX dictionary CASE result belongs to a different or expired backend");
    }
    if (category_codes.size() >
        TQEX_STRING_CASE_DICTIONARY_SELECTED_MAX_ROWS) {
        throw InvalidInputException(
            "TQEX dictionary CASE selected export exceeds 10000 rows");
    }
    if (!validity.empty() && validity.size() != category_codes.size()) {
        throw InvalidInputException(
            "TQEX dictionary CASE selected validity size differs from category codes");
    }
    if (max_selected_string_bytes < 0) {
        throw InvalidInputException(
            "TQEX dictionary CASE selected byte bound must be non-negative");
    }

    if (category_codes.size() <= TQEX_STRING_DICTIONARY_SELECTED_EXPORT_MAX_ROWS &&
        max_selected_string_bytes <= NativeSelectedVarcharByteBudget::MAX_BYTES &&
        syms->string_dictionary_export_selected && syms->string_dictionary_selected_view &&
        syms->string_dictionary_selected_destroy) {
        // Reuse the source dictionary's already-accounted immutable CPU mirror
        // when available. No new category payload or per-row CASE result is
        // cached here; this maps only the bounded selected output codes.
        const auto source_domain = StringDictionaryDomainInfo(*result.source_dictionary);
        const auto &info = result.info;
        if (source_domain.id == 0 || source_domain.id != info.source_domain.id ||
            source_domain.cardinality != info.source_domain.cardinality ||
            source_domain.cardinality < 0 || source_domain.cardinality > std::numeric_limits<int32_t>::max() ||
            source_domain.semantics != TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
            source_domain.semantics != info.source_domain.semantics ||
            source_domain.device_index != device_index || info.source_domain.device_index != device_index ||
            info.derived_domain_id == 0 || info.derived_cardinality <= 0 ||
            info.derived_cardinality > std::numeric_limits<int32_t>::max() ||
            info.derived_semantics != source_domain.semantics || info.constant_dictionary_code != 0 ||
            info.lineage_version != TQEX_STRING_CASE_DICTIONARY_LINEAGE_VERSION ||
            (info.reused_source_domain
                ? (info.derived_domain_id != source_domain.id || info.derived_cardinality != source_domain.cardinality)
                : (info.derived_domain_id == source_domain.id || info.derived_cardinality != source_domain.cardinality + 1))) {
            throw ExecutorException("TQEX dictionary CASE base export has inconsistent domain lineage");
        }
        vector<int32_t> source_codes(category_codes.size(), 0);
        vector<uint8_t> source_validity(category_codes.size(), 0);
        vector<uint8_t> output_validity(category_codes.size(), 0);
        for (idx_t row = 0; row < category_codes.size(); ++row) {
            const bool valid = validity.empty() || validity[row] != 0;
            // Test validity before arithmetic: a NULL payload can be INT32_MIN
            // or otherwise outside either domain, and must never be decremented.
            if (!valid) continue;
            const auto code = category_codes[row];
            if (code < 0 || code >= info.derived_cardinality)
                throw ExecutorException("TQEX dictionary CASE selected category code is out of range");
            output_validity[row] = 1;
            if (info.reused_source_domain || code != 0) {
                source_codes[row] = info.reused_source_domain ? code : code - 1;
                source_validity[row] = 1;
            }
            // For a newly inserted empty category, source validity stays zero
            // to obtain a zero-length span even from an empty source domain.
            // Restore valid-empty versus SQL NULL in output_validity below.
        }
        auto decoded = ExportSelectedStringDictionary(
            *result.source_dictionary, source_codes, source_validity, max_selected_string_bytes);
        if (decoded.domain.id != source_domain.id || decoded.domain.cardinality != source_domain.cardinality ||
            decoded.domain.semantics != source_domain.semantics || decoded.domain.device_index != device_index)
            throw ExecutorException("TQEX dictionary CASE base export changed dictionary domain");
        NativeStringCaseSelectedValues output;
        output.category_codes = category_codes;
        output.offsets = std::move(decoded.offsets);
        output.bytes = std::move(decoded.bytes);
        output.validity = std::move(output_validity);
        return output;
    }

    tqex_string_case_dictionary_selected_export *selected = nullptr;
    std::array<char, TQEX_STRING_CASE_C_API_ERROR_CAPACITY> error {};
    if (export_fn(
            result.result,
            category_codes.empty() ? nullptr : category_codes.data(),
            validity.empty() ? nullptr : validity.data(),
            NumericCast<int64_t>(category_codes.size()),
            max_selected_string_bytes, &selected, error.data(),
            error.size()) != 0 || !selected) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown dictionary CASE selected export failure";
        throw ExecutorException(
            "TQEX native string CASE dictionary selected export failed: " +
            detail);
    }
    try {
        tqex_string_case_dictionary_selected_view native_view {};
        error.fill(0);
        if (view_fn(selected, &native_view, error.data(),
                    error.size()) != 0) {
            const string detail =
                error[0] ? string(error.data())
                         : "unknown dictionary CASE selected export view failure";
            throw ExecutorException(
                "TQEX native string CASE dictionary selected export view failed: " +
                detail);
        }
        const auto row_count =
            NumericCast<int64_t>(category_codes.size());
        if (native_view.row_count != row_count ||
            native_view.byte_count < 0 ||
            native_view.byte_count > max_selected_string_bytes ||
            !native_view.offsets ||
            (row_count > 0 && !native_view.validity) ||
            (native_view.byte_count > 0 && !native_view.bytes) ||
            native_view.offsets[0] != 0 ||
            native_view.offsets[row_count] != native_view.byte_count) {
            throw ExecutorException(
                "TQEX native string CASE dictionary selected export returned invalid metadata");
        }
        for (int64_t row = 0; row < row_count; ++row) {
            if (native_view.offsets[row] < 0 ||
                native_view.offsets[row] >
                    native_view.offsets[row + 1]) {
                throw ExecutorException(
                    "TQEX native string CASE dictionary selected export returned invalid offsets");
            }
        }
        NativeStringCaseSelectedValues output;
        output.category_codes = category_codes;
        output.offsets.assign(native_view.offsets,
                              native_view.offsets + row_count + 1);
        if (native_view.byte_count > 0) {
            output.bytes.assign(native_view.bytes,
                                native_view.bytes + native_view.byte_count);
        }
        if (row_count > 0) {
            output.validity.assign(native_view.validity,
                                   native_view.validity + row_count);
        }
        destroy_fn(selected);
        selected = nullptr;
        return output;
    } catch (...) {
        if (selected) {
            destroy_fn(selected);
        }
        throw;
    }
}

shared_ptr<NativeStringCaseProgram>
NativeAggregateBackend::CreateStringCase() const {
    auto create_fn =
        RequireFeature(syms->string_case_create, "string CASE", "creation");
    auto destroy_fn =
        RequireFeature(syms->string_case_destroy, "string CASE", "destruction");
    tqex_string_case_state *state = nullptr;
    std::array<char, TQEX_STRING_CASE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(device_index, &state, error.data(), error.size()) != 0 ||
        !state) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown string CASE creation failure";
        throw ExecutorException("TQEX native string CASE creation failed: " +
                                detail);
    }
    return shared_ptr<NativeStringCaseProgram>(
        new NativeStringCaseProgram(destroy_fn, state, device_index));
}

int32_t NativeAggregateBackend::EvaluateStringCaseBatch(
    const NativeStringCaseProgram &program, tqex_batch_state *batch,
    int32_t cond_left_slot, int32_t cond_right_slot,
    int32_t source_slot) const {
    auto evaluate_fn =
        RequireFeature(syms->string_case_evaluate_batch, "string CASE", "evaluation");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "string CASE", "batch column validation");
    auto batch_device_index_fn = RequireFeature(
        batch_device_index, "string CASE", "batch device validation");
    if (!program.state) {
        throw InvalidInputException(
            "TQEX string CASE program state must not be null");
    }
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX string CASE program belongs to a different backend device");
    }
    if (!batch) {
        throw InvalidInputException("TQEX string CASE batch must not be null");
    }
    const auto resident_device_index = batch_device_index_fn(batch);
    if (resident_device_index != device_index ||
        resident_device_index != program.device_index) {
        throw InvalidInputException(
            "TQEX string CASE batch, program, and backend devices differ");
    }

    const auto column_count_before = column_count_fn(batch);
    if (column_count_before < 0) {
        throw ExecutorException(
            "TQEX string CASE resident batch has an invalid column count");
    }
    const auto validate_input_slot = [&](int32_t slot, const char *name) {
        if (slot < 0 || slot >= column_count_before) {
            throw InvalidInputException("TQEX string CASE " + string(name) +
                                        " slot is outside the resident batch");
        }
    };
    validate_input_slot(cond_left_slot, "cond_left");
    validate_input_slot(cond_right_slot, "cond_right");
    validate_input_slot(source_slot, "source");

    int32_t output_slot = -1;
    std::array<char, TQEX_STRING_CASE_C_API_ERROR_CAPACITY> error {};
    if (evaluate_fn(program.state, batch, cond_left_slot, cond_right_slot,
                    source_slot, &output_slot, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown string CASE evaluation failure";
        throw ExecutorException("TQEX native string CASE evaluation failed: " +
                                detail);
    }
    const auto column_count_after = column_count_fn(batch);
    if (column_count_before == std::numeric_limits<int32_t>::max() ||
        output_slot != column_count_before ||
        column_count_after != column_count_before + 1 || output_slot < 0 ||
        output_slot >= column_count_after) {
        throw ExecutorException(
            "TQEX native string CASE returned an invalid appended VARCHAR slot");
    }
    return output_slot;
}

shared_ptr<NativeStringDistinctProgram> NativeAggregateBackend::CreateStringDistinct() const {
    auto string_distinct_create_fn =
        RequireFeature(syms->string_distinct_create, "string distinct", "creation");
    auto string_distinct_destroy_fn =
        RequireFeature(syms->string_distinct_destroy, "string distinct", "destruction");
    tqex_string_distinct_state *state = nullptr;
    std::array<char, TQEX_STRING_DISTINCT_C_API_ERROR_CAPACITY> error {};
    if (string_distinct_create_fn(device_index, &state, error.data(), error.size()) != 0 ||
        !state) {
        const string detail = error[0] ? string(error.data()) : "unknown string distinct creation failure";
        throw ExecutorException("TQEX native string distinct creation failed: " + detail);
    }
    return shared_ptr<NativeStringDistinctProgram>(
        new NativeStringDistinctProgram(string_distinct_destroy_fn, state));
}

void NativeAggregateBackend::UpdateStringDistinct(const NativeStringDistinctProgram &program,
                                                  const tqex_batch_state *batch,
                                                  int32_t column_slot) const {
    auto string_distinct_update_batch_fn = RequireFeature(syms->string_distinct_update_batch,
                                                          "string distinct", "resident update");
    std::array<char, TQEX_STRING_DISTINCT_C_API_ERROR_CAPACITY> error {};
    if (string_distinct_update_batch_fn(program.state, batch, column_slot, error.data(),
                                        error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown string distinct resident update failure";
        throw ExecutorException("TQEX native string distinct update failed: " + detail);
    }
}

int64_t NativeAggregateBackend::FinalizeStringDistinct(
    const NativeStringDistinctProgram &program) const {
    auto string_distinct_finalize_fn =
        RequireFeature(syms->string_distinct_finalize, "string distinct", "finalize");
    int64_t distinct_count = 0;
    std::array<char, TQEX_STRING_DISTINCT_C_API_ERROR_CAPACITY> error {};
    if (string_distinct_finalize_fn(program.state, &distinct_count, error.data(),
                                    error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown string distinct finalize failure";
        throw ExecutorException("TQEX native string distinct finalize failed: " + detail);
    }
    return distinct_count;
}

shared_ptr<NativeStringDictionaryProgram>
NativeAggregateBackend::CreateStringDictionary(
    int64_t max_rows, int64_t max_unique_values,
    int64_t max_string_bytes, int64_t max_live_payload_bytes) const {
    auto create_fn = RequireFeature(
        syms->string_dictionary_create, "VARCHAR dictionary", "bounded creation");
    auto destroy_fn = RequireFeature(
        string_dictionary_destroy, "VARCHAR dictionary", "destruction");
    if (max_rows < 0 || max_unique_values < 0 ||
        max_string_bytes < 0 || max_live_payload_bytes < 0) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary bounds must be non-negative");
    }
    tqex_string_dictionary_state *state = nullptr;
    std::array<char, TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(
            max_rows, max_unique_values, max_string_bytes,
            max_live_payload_bytes, device_index, &state, error.data(),
            error.size()) != 0 || !state) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded dictionary creation failure";
        throw ExecutorException(
            "TQEX native VARCHAR dictionary creation failed: " + detail);
    }
    auto program = shared_ptr<NativeStringDictionaryProgram>(
        new NativeStringDictionaryProgram(destroy_fn, state));
    auto phase_fn = RequireFeature(
        syms->string_dictionary_phase, "VARCHAR dictionary", "phase inspection");
    auto device_fn = RequireFeature(
        syms->string_dictionary_device_index, "VARCHAR dictionary", "device inspection");
    if (phase_fn(state) != TQEX_STRING_DICTIONARY_BUILDING ||
        device_fn(state) != device_index) {
        throw ExecutorException(
            "TQEX native VARCHAR dictionary creation returned invalid state metadata");
    }
    const auto mirror_budget = LoadOptionalSymbol<
        decltype(&tqex_string_dictionary_state_set_host_category_mirror_budget)>(
        handle, true, "tqex_string_dictionary_state_set_host_category_mirror_budget");
    if (mirror_budget && mirror_budget(state, max_live_payload_bytes,
                                       error.data(), error.size()) != 0) {
        throw ExecutorException("TQEX dictionary host mirror configuration failed: " +
                                string(error.data()));
    }
    return program;
}

void NativeAggregateBackend::UpdateStringDictionaryFromBatch(
    const NativeStringDictionaryProgram &program,
    const tqex_batch_state *batch, int32_t row_id_slot,
    int32_t string_slot) const {
    auto update_fn = RequireFeature(
        syms->string_dictionary_update_batch, "VARCHAR dictionary", "build update");
    auto device_fn = RequireFeature(
        syms->string_dictionary_device_index, "VARCHAR dictionary", "device inspection");
    if (device_fn(program.state) != device_index || !batch ||
        !batch_device_index || batch_device_index(batch) != device_index) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary update belongs to another backend device");
    }
    std::array<char, TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY> error {};
    if (update_fn(program.state, batch, row_id_slot, string_slot, error.data(),
                  error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown dictionary build update failure";
        throw ExecutorException(
            "TQEX native VARCHAR dictionary update failed: " + detail);
    }
}

void NativeAggregateBackend::FinalizeStringDictionary(
    const NativeStringDictionaryProgram &program,
    int64_t expected_row_count_at_eof) const {
    auto finalize_fn = RequireFeature(
        syms->string_dictionary_finalize, "VARCHAR dictionary", "finalize");
    auto device_fn = RequireFeature(
        syms->string_dictionary_device_index, "VARCHAR dictionary", "device inspection");
    if (device_fn(program.state) != device_index) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary belongs to another backend device");
    }
    if (expected_row_count_at_eof < 0) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary EOF row count must be non-negative");
    }
    std::array<char, TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(program.state, expected_row_count_at_eof, error.data(),
                    error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown dictionary finalize failure";
        throw ExecutorException(
            "TQEX native VARCHAR dictionary finalize failed: " + detail);
    }
    (void)StringDictionaryDomainInfo(program);
}

NativeStringDictionaryDomain NativeAggregateBackend::StringDictionaryDomainInfo(
    const NativeStringDictionaryProgram &program) const {
    auto domain_fn = RequireFeature(
        syms->string_dictionary_domain_info, "VARCHAR dictionary", "domain inspection");
    auto device_fn = RequireFeature(
        syms->string_dictionary_device_index, "VARCHAR dictionary", "device inspection");
    NativeStringDictionaryDomain result;
    tqex_dictionary_domain domain {};
    std::array<char, TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY> error {};
    result.device_index = device_fn(program.state);
    if (result.device_index != device_index) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary belongs to another backend device");
    }
    if (domain_fn(program.state, &domain, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown dictionary domain failure";
        throw ExecutorException(
            "TQEX native VARCHAR dictionary domain inspection failed: " +
            detail);
    }
    if (domain.id == 0 || domain.cardinality < 0 ||
        domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
        throw ExecutorException(
            "TQEX native VARCHAR dictionary returned invalid domain metadata");
    }
    result.id = domain.id;
    result.cardinality = domain.cardinality;
    result.semantics = domain.semantics;
    return result;
}

NativeStringDictionaryAttachResult
NativeAggregateBackend::AttachStringDictionaryToBatch(
    const NativeStringDictionaryProgram &program, tqex_batch_state *batch,
    int32_t row_id_slot, int32_t string_slot,
    int64_t max_call_live_payload_bytes) const {
    auto attach_fn = RequireFeature(
        syms->string_dictionary_attach_batch, "VARCHAR dictionary", "batch attach");
    auto row_count_fn = RequireFeature(
        batch_row_count, "VARCHAR dictionary batch metadata", "row count");
    auto column_count_fn = RequireFeature(
        syms->batch_column_count, "VARCHAR dictionary batch metadata", "column count");
    (void)StringDictionaryDomainInfo(program);
    if (!batch || !batch_device_index ||
        batch_device_index(batch) != device_index) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary attach batch belongs to another backend device");
    }
    if (max_call_live_payload_bytes < 0) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary attach live-payload bound must be non-negative");
    }
    const auto row_count = row_count_fn(batch);
    if (row_count < 0 ||
        row_count > std::numeric_limits<int64_t>::max() /
                        static_cast<int64_t>(sizeof(int32_t))) {
        throw ExecutorException(
            "TQEX native VARCHAR dictionary attach row count is invalid");
    }
    const auto column_count_before = column_count_fn(batch);
    if (column_count_before < 0 || string_slot < -1 ||
        (string_slot >= 0 && string_slot >= column_count_before)) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary attach string slot is invalid");
    }
    NativeStringDictionaryAttachResult result;
    int64_t attached_payload_bytes = 0;
    std::array<char, TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY> error {};
    if (attach_fn(
            program.state, batch, row_id_slot, string_slot,
            max_call_live_payload_bytes, &attached_payload_bytes,
            error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown dictionary attach failure";
        throw ExecutorException(
            "TQEX native VARCHAR dictionary attach failed: " + detail);
    }
    const auto column_count_after = column_count_fn(batch);
    const auto expected_column_count =
        column_count_before + (string_slot < 0 ? 1 : 0);
    if (column_count_after != expected_column_count) {
        throw ExecutorException(
            "TQEX native VARCHAR dictionary attach column count is inconsistent");
    }
    const auto maximum_payload =
        row_count *
        static_cast<int64_t>(sizeof(int32_t) +
                             (string_slot < 0 ? sizeof(uint8_t) : 0));
    if (attached_payload_bytes < 0 ||
        attached_payload_bytes > maximum_payload ||
        (attached_payload_bytes != 0 &&
         attached_payload_bytes != maximum_payload)) {
        throw ExecutorException(
            "TQEX native VARCHAR dictionary attach payload differs from its gathered tensors");
    }
    result.materialized_payload_bytes = attached_payload_bytes;
    result.string_slot =
        string_slot < 0 ? column_count_before : string_slot;
    result.cache_backed_views = attached_payload_bytes == 0;
    return result;
}

int64_t NativeAggregateBackend::EstimateStringDictionaryLivePayload(
    const NativeStringDictionaryProgram &program, int32_t operation,
    int64_t row_count, int64_t string_bytes) const {
    auto estimate_fn = RequireFeature(
        syms->string_dictionary_estimate_live_payload, "VARCHAR dictionary",
        "live-payload estimate");
    if (operation < TQEX_STRING_DICTIONARY_WORKSPACE_UPDATE ||
        operation > TQEX_STRING_DICTIONARY_WORKSPACE_EXPORT ||
        row_count < 0 || string_bytes < 0) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary estimate arguments are invalid");
    }
    int64_t required_live_payload_bytes = -1;
    std::array<char, TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY> error {};
    if (estimate_fn(
            program.state, operation, row_count, string_bytes,
            &required_live_payload_bytes, error.data(), error.size()) != 0 ||
        required_live_payload_bytes < 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown dictionary live-payload estimate failure";
        throw ExecutorException(
            "TQEX native VARCHAR dictionary live-payload estimate failed: " +
            detail);
    }
    return required_live_payload_bytes;
}

NativeStringDictionarySelectedValues
NativeAggregateBackend::ExportSelectedStringDictionary(
    const NativeStringDictionaryProgram &program,
    const vector<int32_t> &category_codes,
    const vector<uint8_t> &validity,
    int64_t max_selected_string_bytes) const {
    auto export_fn = RequireFeature(
        syms->string_dictionary_export_selected, "VARCHAR dictionary",
        "selected export");
    auto view_fn = RequireFeature(
        syms->string_dictionary_selected_view, "VARCHAR dictionary",
        "selected export view");
    auto destroy_fn = RequireFeature(
        syms->string_dictionary_selected_destroy, "VARCHAR dictionary",
        "selected export destruction");
    if (category_codes.size() >
            NumericCast<size_t>(
                TQEX_STRING_DICTIONARY_SELECTED_EXPORT_MAX_ROWS) ||
        (!validity.empty() && validity.size() != category_codes.size()) ||
        max_selected_string_bytes < 0 ||
        max_selected_string_bytes > NativeSelectedVarcharByteBudget::MAX_BYTES) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary selected export bounds are invalid");
    }
    NativeStringDictionarySelectedValues result;
    result.domain = StringDictionaryDomainInfo(program);
    tqex_string_dictionary_selected_export *native_result = nullptr;
    std::array<char, TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY> error {};
    if (export_fn(
            program.state,
            category_codes.empty() ? nullptr : category_codes.data(),
            validity.empty() ? nullptr : validity.data(),
            NumericCast<int64_t>(category_codes.size()),
            max_selected_string_bytes, &native_result, error.data(),
            error.size()) != 0 || !native_result) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown selected dictionary export failure";
        throw ExecutorException(
            "TQEX native VARCHAR dictionary selected export failed: " + detail);
    }
    NativeStringDictionarySelectedExportGuard guard(native_result, destroy_fn);
    tqex_string_dictionary_selected_view view {};
    error.fill(0);
    if (view_fn(guard.Get(), &view, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown selected dictionary view failure";
        throw ExecutorException(
            "TQEX native VARCHAR dictionary selected view failed: " + detail);
    }
    const auto row_count = NumericCast<int64_t>(category_codes.size());
    if (view.row_count != row_count || view.byte_count < 0 ||
        view.byte_count > max_selected_string_bytes || !view.offsets ||
        (row_count > 0 && !view.validity) ||
        (view.byte_count > 0 && !view.bytes) || view.offsets[0] != 0 ||
        view.offsets[row_count] != view.byte_count) {
        throw ExecutorException(
            "TQEX native VARCHAR dictionary selected view is malformed");
    }
    result.offsets.assign(view.offsets, view.offsets + row_count + 1);
    if (view.byte_count > 0) {
        result.bytes.assign(view.bytes, view.bytes + view.byte_count);
    }
    if (row_count > 0) {
        result.validity.assign(view.validity, view.validity + row_count);
    }
    for (int64_t index = 0; index < row_count; ++index) {
        const auto begin = result.offsets[NumericCast<size_t>(index)];
        const auto end = result.offsets[NumericCast<size_t>(index + 1)];
        if (begin < 0 || end < begin || end > view.byte_count ||
            (result.validity[NumericCast<size_t>(index)] == 0 && begin != end)) {
            throw ExecutorException(
                "TQEX native VARCHAR dictionary selected view has invalid offsets or NULL payload");
        }
        result.validity[NumericCast<size_t>(index)] =
            result.validity[NumericCast<size_t>(index)] ? 1 : 0;
    }
    return result;
}

NativeStringDictionaryMetrics NativeAggregateBackend::StringDictionaryMetrics(
    const NativeStringDictionaryProgram &program) const {
    auto phase_fn = RequireFeature(
        syms->string_dictionary_phase, "VARCHAR dictionary", "phase metric");
    auto device_fn = RequireFeature(
        syms->string_dictionary_device_index, "VARCHAR dictionary", "device metric");
    auto row_count_fn = RequireFeature(
        syms->string_dictionary_row_count, "VARCHAR dictionary", "row metric");
    auto category_count_fn = RequireFeature(
        syms->string_dictionary_category_count, "VARCHAR dictionary", "category metric");
    auto string_bytes_fn = RequireFeature(
        syms->string_dictionary_current_string_bytes, "VARCHAR dictionary",
        "string-byte metric");
    auto current_payload_fn = RequireFeature(
        syms->string_dictionary_current_live_payload_bytes, "VARCHAR dictionary",
        "current payload metric");
    auto peak_payload_fn = RequireFeature(
        syms->string_dictionary_peak_live_payload_bytes, "VARCHAR dictionary",
        "peak payload metric");
    NativeStringDictionaryMetrics result;
    result.phase = phase_fn(program.state);
    result.device_index = device_fn(program.state);
    result.row_count = row_count_fn(program.state);
    result.category_count = category_count_fn(program.state);
    result.current_string_bytes = string_bytes_fn(program.state);
    result.current_live_payload_bytes = current_payload_fn(program.state);
    result.peak_live_payload_bytes = peak_payload_fn(program.state);
    if (result.device_index != device_index) {
        throw InvalidInputException(
            "TQEX native VARCHAR dictionary belongs to another backend device");
    }
    if (result.phase < TQEX_STRING_DICTIONARY_BUILDING ||
        result.phase > TQEX_STRING_DICTIONARY_POISONED ||
        result.row_count < 0 || result.category_count < 0 ||
        result.current_string_bytes < 0 ||
        result.current_live_payload_bytes < 0 ||
        result.peak_live_payload_bytes < result.current_live_payload_bytes) {
        throw ExecutorException(
            "TQEX native VARCHAR dictionary returned invalid metrics");
    }
    return result;
}

} // namespace tqex
} // namespace duckdb
