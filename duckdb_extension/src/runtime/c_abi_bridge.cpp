// SPDX-License-Identifier: Apache-2.0
// Core C ABI bridge: library discovery, requirement bitmask, RAII program handles,
// and resident batch lifecycle methods.
#include "c_abi_bridge_internal.hpp"

#include "duckdb/common/dl.hpp"
#include "duckdb/common/string_util.hpp"
#ifdef _WIN32
#include "duckdb/common/windows_util.hpp"
#include <windows.h>
#endif

#include <array>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>

namespace duckdb {
namespace tqex {

uint64_t BackendRequirementsMask(
    const NativeAggregateBackendRequirements &requirements) {
    uint64_t mask = 0;
    uint64_t bit = 1;
    auto add = [&](bool enabled) {
        if (enabled) {
            mask |= bit;
        }
        bit <<= 1U;
    };
    add(requirements.standard_aggregate);
    add(requirements.grouped_aggregate);
    add(requirements.grouped_ordered_topn);
    add(requirements.grouped_string_min);
    add(requirements.group_key);
    add(requirements.string_group_key);
    add(requirements.composite_group_key);
    add(requirements.bounded_composite_group_key);
    add(requirements.representative_payload);
    add(requirements.linear_aggregate);
    add(requirements.decimal_product_sum);
    add(requirements.decimal_affine_product_sum);
    add(requirements.filter);
    add(requirements.expression);
    add(requirements.string_filter);
    add(requirements.string_append_bool);
    add(requirements.string_distinct);
    add(requirements.string_dictionary);
    add(requirements.string_case);
    add(requirements.string_case_dictionary_result);
    add(requirements.string_transform);
    add(requirements.string_transform_dictionary_result);
    add(requirements.hash_join_batch_project);
    add(requirements.persistent_hash_join);
    add(requirements.persistent_hash_join_build_output);
    add(requirements.sort);
    add(requirements.batch_selection_export);
    add(requirements.dictionary_count_once);
    add(requirements.grouped_dictionary_distinct_once);
    add(requirements.grouped_topn_pipeline);
    add(requirements.numeric_pair_count_window);
    add(requirements.multi_key_count_once);
    add(requirements.temporal_count_once);
    return mask;
}

string ModuleDirectory() {
#ifdef _WIN32
    HMODULE module_handle = nullptr;
    const auto flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                       GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if (!GetModuleHandleExW(flags,
                            reinterpret_cast<LPCWSTR>(&ResolveNativeAggregateDevice),
                            &module_handle)) {
        return string();
    }
    std::array<wchar_t, 32768> buffer {};
    const auto length = GetModuleFileNameW(module_handle, buffer.data(),
                                           static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size()) {
        return string();
    }
    const std::wstring wide_path(buffer.data(), length);
    const auto module_path = duckdb::WindowsUtil::UnicodeToUTF8(wide_path.c_str());
    const auto separator = module_path.find_last_of("/\\");
    return separator == string::npos ? string() : module_path.substr(0, separator);
#else
    Dl_info info {};
    if (!dladdr(reinterpret_cast<void *>(&ResolveNativeAggregateDevice), &info) || !info.dli_fname) {
        return string();
    }
    string module_path(info.dli_fname);
    const auto separator = module_path.find_last_of("/\\");
    return separator == string::npos ? string() : module_path.substr(0, separator);
#endif
}

vector<string> BackendCandidates() {
    const char *override_path = std::getenv("TQEX_LIBTORCH_LIBRARY");
    if (override_path && override_path[0]) {
        return {override_path};
    }

    vector<string> candidates;
#ifdef _WIN32
    const string library_name = "tqex_libtorch.dll";
#elif defined(__APPLE__)
    const string library_name = "libtqex_libtorch.dylib";
#else
    const string library_name = "libtqex_libtorch.so";
#endif
    const auto module_directory = ModuleDirectory();
    if (!module_directory.empty()) {
        candidates.push_back(module_directory + "/" + library_name);
        candidates.push_back(module_directory + "/../../../../../native/build/" + library_name);
        candidates.push_back(module_directory + "/../../../../native/build/" + library_name);
        candidates.push_back(module_directory + "/../../../native/build/" + library_name);
    }
    candidates.push_back("native/build/" + library_name);
    return candidates;
}

int32_t StringTransformOutputScalarType(int32_t kind) {
    switch (kind) {
    case TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH:
    case TQEX_STRING_TRANSFORM_BYTE_LENGTH:
        return TQEX_BATCH_SCALAR_INT64;
    case TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT:
    case TQEX_STRING_TRANSFORM_UTF8_SUBSTRING:
        return TQEX_BATCH_SCALAR_STRING;
    default:
        throw InvalidInputException("unsupported TQEX string transform kind " +
                                    std::to_string(kind));
    }
}

NativeFilterProgram::NativeFilterProgram(void (*destroy_p)(tqex_filter_state *),
                                         tqex_filter_state *state_p)
    : destroy(destroy_p), state(state_p) {
}

NativeFilterProgram::~NativeFilterProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeExpressionProgram::NativeExpressionProgram(
    void (*destroy_p)(tqex_expression_program *), tqex_expression_program *program_p)
    : destroy(destroy_p), program(program_p) {
}

NativeExpressionProgram::~NativeExpressionProgram() {
    if (destroy && program) {
        destroy(program);
    }
}

NativeFusedExpressionProgram::NativeFusedExpressionProgram(
    void (*destroy_p)(tqex_fused_expression_program *),
    tqex_fused_expression_program *program_p)
    : destroy(destroy_p), program(program_p) {
}

NativeFusedExpressionProgram::~NativeFusedExpressionProgram() {
    if (destroy && program) {
        destroy(program);
    }
}

NativeGroupedAggregateProgram::NativeGroupedAggregateProgram(
    void (*destroy_p)(tqex_grouped_aggregate_state *),
    tqex_grouped_aggregate_state *state_p, int64_t spec_count_p,
    vector<tqex_grouped_aggregate_spec> specs_p,
    int64_t max_group_count_p, int64_t active_group_count_p,
    int64_t allocated_group_capacity_p)
    : destroy(destroy_p), state(state_p), spec_count(spec_count_p),
      specs(std::move(specs_p)),
      max_group_count(max_group_count_p),
      active_group_count(active_group_count_p),
      allocated_group_capacity(allocated_group_capacity_p) {
}

NativeGroupedAggregateProgram::~NativeGroupedAggregateProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeGroupedTopNPipelineProgram::NativeGroupedTopNPipelineProgram(
    void (*destroy_p)(tqex_grouped_topn_pipeline_state *),
    tqex_grouped_topn_pipeline_state *state_p,
    shared_ptr<const NativeAggregateBackend> backend_anchor_p)
    : destroy(destroy_p), state(state_p),
      backend_anchor(std::move(backend_anchor_p)) {
}

NativeGroupedTopNPipelineProgram::~NativeGroupedTopNPipelineProgram() {
    // Keep backend_anchor alive through this destructor body: destroy may
    // release CUDA Graphs/tensors and must run before the module is dlclosed.
    if (destroy && state) {
        destroy(state);
        state = nullptr;
    }
}

NativeGroupedDistinctOnceResult::NativeGroupedDistinctOnceResult(
    void (*destroy_p)(tqex_grouped_distinct_once_result *),
    tqex_grouped_distinct_once_result *result_p)
    : destroy(destroy_p), result(result_p) {
}

NativeGroupedDistinctOnceResult::~NativeGroupedDistinctOnceResult() {
    if (destroy && result) {
        destroy(result);
    }
}

NativeGroupedDictionaryDistinctOnceResult::
    NativeGroupedDictionaryDistinctOnceResult(
        void (*destroy_p)(tqex_grouped_dictionary_distinct_once_result *),
        tqex_grouped_dictionary_distinct_once_result *result_p,
        int64_t output_capacity_p)
    : destroy(destroy_p), result(result_p),
      output_capacity(output_capacity_p) {
}

NativeGroupedDictionaryDistinctOnceResult::
    ~NativeGroupedDictionaryDistinctOnceResult() {
    if (destroy && result) {
        destroy(result);
    }
}

NativeGroupedStringMinProgram::NativeGroupedStringMinProgram(
    void (*destroy_p)(tqex_grouped_string_min_state *),
    tqex_grouped_string_min_state *state_p, int64_t max_group_count_p)
    : destroy(destroy_p), state(state_p), max_group_count(max_group_count_p) {
}

NativeGroupedStringMinProgram::~NativeGroupedStringMinProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeGroupKeyProgram::NativeGroupKeyProgram(void (*destroy_p)(tqex_group_key_state *),
                                             tqex_group_key_state *state_p)
    : destroy(destroy_p), state(state_p) {
}

NativeGroupKeyProgram::~NativeGroupKeyProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeGroupKeyUniqueCountProgram::NativeGroupKeyUniqueCountProgram(
    void (*destroy_p)(tqex_group_key_unique_count_result *),
    tqex_group_key_unique_count_result *result_p)
    : destroy(destroy_p), result(result_p) {
}

NativeGroupKeyUniqueCountProgram::~NativeGroupKeyUniqueCountProgram() {
    if (destroy && result) {
        destroy(result);
    }
}

NativeCompositeGroupKeyProgram::NativeCompositeGroupKeyProgram(
    void (*destroy_p)(tqex_composite_group_key_state *),
    tqex_composite_group_key_state *state_p, vector<int32_t> scalar_types_p)
    : destroy(destroy_p), state(state_p), scalar_types(std::move(scalar_types_p)) {
}

NativeCompositeGroupKeyProgram::~NativeCompositeGroupKeyProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeRepresentativePayloadProgram::NativeRepresentativePayloadProgram(
    void (*destroy_p)(tqex_representative_payload_state *),
    tqex_representative_payload_state *state_p,
    vector<int32_t> scalar_types_p)
    : destroy(destroy_p), state(state_p),
      scalar_types(std::move(scalar_types_p)) {
}

NativeRepresentativePayloadProgram::~NativeRepresentativePayloadProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

tqex_representative_payload_state *
NativeRepresentativePayloadProgram::State() const {
    return state;
}

NativeDecimalProductSumProgram::NativeDecimalProductSumProgram(
    void (*destroy_p)(tqex_decimal_product_sum_state *),
    tqex_decimal_product_sum_state *state_p)
    : destroy(destroy_p), state(state_p) {
}

NativeDecimalProductSumProgram::~NativeDecimalProductSumProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeDecimalAffineProductSumProgram::NativeDecimalAffineProductSumProgram(
    void (*destroy_p)(tqex_decimal_affine_product_sum_state *),
    tqex_decimal_affine_product_sum_state *state_p)
    : destroy(destroy_p), state(state_p) {
}

NativeDecimalAffineProductSumProgram::~NativeDecimalAffineProductSumProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeLinearAggregateProgram::NativeLinearAggregateProgram(
    void (*destroy_p)(tqex_linear_aggregate_state *),
    tqex_linear_aggregate_state *state_p)
    : destroy(destroy_p), state(state_p) {
}

NativeLinearAggregateProgram::~NativeLinearAggregateProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeStringProgram::NativeStringProgram(void (*destroy_p)(tqex_string_state *),
                                         tqex_string_state *state_p)
    : destroy(destroy_p), state(state_p) {
}

NativeStringProgram::~NativeStringProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeStringTransformProgram::NativeStringTransformProgram(
    void (*destroy_p)(tqex_string_transform_state *),
    tqex_string_transform_state *state_p, int32_t kind_p,
    int32_t output_scalar_type_p, int32_t device_index_p)
    : destroy(destroy_p), state(state_p), kind(kind_p),
      output_scalar_type(output_scalar_type_p), device_index(device_index_p) {
}

NativeStringTransformProgram::~NativeStringTransformProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

int32_t NativeStringTransformProgram::Kind() const {
    return kind;
}

int32_t NativeStringTransformProgram::OutputScalarType() const {
    return output_scalar_type;
}

NativeStringTransformDictionaryResult::
    NativeStringTransformDictionaryResult(
        void (*destroy_p)(tqex_string_transform_dictionary_result *),
        tqex_string_transform_dictionary_result *result_p,
        NativeStringTransformDictionaryInfo info_p,
        shared_ptr<const NativeAggregateBackend> backend_anchor_p,
        shared_ptr<NativeStringDictionaryProgram> source_dictionary_p)
    : destroy(destroy_p), result(result_p), info(std::move(info_p)),
      backend_anchor(std::move(backend_anchor_p)),
      source_dictionary(std::move(source_dictionary_p)) {
}

NativeStringTransformDictionaryResult::~
    NativeStringTransformDictionaryResult() {
    // Both the dictionary destroy callback and result tensor teardown live in
    // the dynamically loaded backend module. The declared anchors therefore
    // remain alive through this destructor body.
    if (destroy && result) {
        destroy(result);
        result = nullptr;
    }
}

const NativeStringTransformDictionaryInfo &
NativeStringTransformDictionaryResult::Info() const {
    return info;
}

NativeStringCaseDictionaryResult::NativeStringCaseDictionaryResult(
    void (*destroy_p)(tqex_string_case_dictionary_result *),
    tqex_string_case_dictionary_result *result_p,
    NativeStringCaseDictionaryInfo info_p,
    shared_ptr<const NativeAggregateBackend> backend_anchor_p,
    shared_ptr<NativeStringDictionaryProgram> source_dictionary_p)
    : destroy(destroy_p), result(result_p), info(std::move(info_p)),
      backend_anchor(std::move(backend_anchor_p)),
      source_dictionary(std::move(source_dictionary_p)) {
}

NativeStringCaseDictionaryResult::~NativeStringCaseDictionaryResult() {
    // Both the dictionary destroy callback and result tensor teardown live in
    // the dynamically loaded backend module. The declared anchors therefore
    // remain alive through this destructor body.
    if (destroy && result) {
        destroy(result);
        result = nullptr;
    }
}

const NativeStringCaseDictionaryInfo &
NativeStringCaseDictionaryResult::Info() const {
    return info;
}

NativeStringCaseProgram::NativeStringCaseProgram(
    void (*destroy_p)(tqex_string_case_state *),
    tqex_string_case_state *state_p, int32_t device_index_p)
    : destroy(destroy_p), state(state_p), device_index(device_index_p) {
}

NativeStringCaseProgram::~NativeStringCaseProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeStringDistinctProgram::NativeStringDistinctProgram(
    void (*destroy_p)(tqex_string_distinct_state *),
    tqex_string_distinct_state *state_p)
    : destroy(destroy_p), state(state_p) {
}

NativeStringDistinctProgram::~NativeStringDistinctProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeStringDictionaryProgram::NativeStringDictionaryProgram(
    void (*destroy_p)(tqex_string_dictionary_state *),
    tqex_string_dictionary_state *state_p)
    : destroy(destroy_p), state(state_p) {
}

NativeStringDictionaryProgram::~NativeStringDictionaryProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativePersistentHashJoinProgram::NativePersistentHashJoinProgram(
    void (*destroy_p)(tqex_hash_join_state *), tqex_hash_join_state *state_p,
    vector<int32_t> key_scalar_types_p, int32_t join_kind_p,
    bool probe_is_left_p, bool include_row_ids_p, int32_t device_index_p)
    : destroy(destroy_p), state(state_p),
      key_scalar_types(std::move(key_scalar_types_p)), join_kind(join_kind_p),
      probe_is_left(probe_is_left_p), include_row_ids(include_row_ids_p),
      device_index(device_index_p) {
}

NativePersistentHashJoinProgram::~NativePersistentHashJoinProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

NativeRowTopNProgram::NativeRowTopNProgram(
    void (*destroy_p)(tqex_row_topn_state *), tqex_row_topn_state *state_p,
    vector<tqex_row_topn_column_spec> payloads_p)
    : destroy(destroy_p), state(state_p), payloads(std::move(payloads_p)) {
}

NativeRowTopNProgram::~NativeRowTopNProgram() {
    if (destroy && state) {
        destroy(state);
    }
}

int32_t NativePersistentHashJoinProgram::JoinKind() const {
    return join_kind;
}

bool NativePersistentHashJoinProgram::ProbeIsLeft() const {
    return probe_is_left;
}

bool NativePersistentHashJoinProgram::IncludeRowIds() const {
    return include_row_ids;
}

tqex_batch_state *NativeAggregateBackend::CreateBatch(idx_t row_count) const {
    tqex_batch_state *batch = nullptr;
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (syms->batch_create(NumericCast<int64_t>(row_count), device_index, &batch, error.data(),
                     error.size()) != 0 || !batch) {
        const string detail = error[0] ? string(error.data()) : "unknown batch creation failure";
        throw ExecutorException("TQEX resident batch creation failed: " + detail);
    }
    return batch;
}

int32_t NativeAggregateBackend::AddBatchColumn(tqex_batch_state *batch, const void *data,
                                               int32_t scalar_type,
                                               const uint8_t *validity) const {
    int32_t slot = -1;
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (syms->batch_add_column(batch, data, scalar_type, validity, &slot, error.data(),
                         error.size()) != 0 || slot < 0) {
        const string detail = error[0] ? string(error.data()) : "unknown batch column failure";
        throw ExecutorException("TQEX resident batch column failed: " + detail);
    }
    return slot;
}

int32_t NativeAggregateBackend::AppendBatchScalar(
    tqex_batch_state *batch, const tqex_batch_scalar_value &value) const {
    int32_t slot = -1;
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (syms->batch_append_scalar(batch, &value, &slot, error.data(), error.size()) != 0 ||
        slot < 0) {
        const string detail =
            error[0] ? string(error.data()) : "unknown batch scalar append failure";
        throw ExecutorException("TQEX resident batch scalar append failed: " + detail);
    }
    return slot;
}

int32_t NativeAggregateBackend::AddBatchStringColumn(
    tqex_batch_state *batch, const int64_t *offsets, const uint8_t *bytes,
    int64_t byte_length, const uint8_t *validity, const int32_t *dictionary_codes) const {
    auto batch_add_string_column_fn = RequireFeature(
        syms->batch_add_string_column, "string batch columns", "insertion");
    int32_t slot = -1;
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (batch_add_string_column_fn(batch, offsets, bytes, byte_length, validity,
                                   dictionary_codes, &slot, error.data(), error.size()) != 0 ||
        slot < 0) {
        const string detail = error[0] ? string(error.data()) : "unknown string batch failure";
        throw ExecutorException("TQEX resident string column failed: " + detail);
    }
    return slot;
}

vector<int64_t> NativeAggregateBackend::ExportBatchSelection(
    const tqex_batch_state *batch) const {
    if (!batch) {
        throw ExecutorException("TQEX native batch selection export failed: batch must not be null");
    }
    auto batch_row_count_fn = RequireFeature(batch_row_count, "batch row counts",
                                              "selection export");
    auto batch_export_selection_fn = RequireFeature(syms->batch_export_selection, "batch selection export",
                                                    "selection export");
    const auto row_count = batch_row_count_fn(batch);
    if (row_count < 0) {
        throw ExecutorException("TQEX native batch selection export returned an invalid row count");
    }
    // The C ABI writes exactly its returned prefix. Do not zero-fill a full
    // input-sized vector when a selective predicate may return only a few rows.
    std::unique_ptr<int64_t[]> scratch(new int64_t[NumericCast<size_t>(row_count)]);
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    int64_t row_indices_count = 0;
    if (batch_export_selection_fn(batch, scratch.get(), row_count, &row_indices_count,
                                  error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown selection export failure";
        throw ExecutorException("TQEX native batch selection export failed: " + detail);
    }
    if (row_indices_count < 0 || row_indices_count > row_count) {
        throw ExecutorException("TQEX native batch selection export returned an invalid prefix");
    }
    if (row_indices_count == 0) {
        return {};
    }
    return vector<int64_t>(scratch.get(), scratch.get() + row_indices_count);
}

void NativeAggregateBackend::ResetBatchSelection(tqex_batch_state *batch) const {
    if (!batch) {
        throw ExecutorException("TQEX native batch selection reset failed: batch must not be null");
    }
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (syms->batch_reset_selection(batch, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown selection reset failure";
        throw ExecutorException("TQEX native batch selection reset failed: " + detail);
    }
}

void NativeAggregateBackend::TruncateBatchColumns(
    tqex_batch_state *batch, int32_t raw_column_count) const {
    using TruncateFn = int32_t (*)(tqex_batch_state *, int32_t, char *, size_t);
    auto truncate = LoadSymbol<TruncateFn>(
        handle, "tqex_batch_truncate_columns");
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (truncate(batch, raw_column_count, error.data(), error.size()) != 0) {
        throw ExecutorException(
            "TQEX native batch column truncation failed: " +
            string(error.data()));
    }
}

void NativeAggregateBackend::IntersectBatchSelectionBool(
    tqex_batch_state *batch, int32_t bool_slot) const {
    if (!batch) {
        throw InvalidInputException(
            "TQEX native BOOL selection intersection requires a resident batch");
    }
    if (bool_slot < 0) {
        throw InvalidInputException(
            "TQEX native BOOL selection intersection requires a non-negative slot");
    }
    auto device_index_fn = RequireFeature(
        batch_device_index, "batch device metadata", "BOOL selection intersection");
    if (device_index_fn(batch) != device_index) {
        throw InvalidInputException(
            "TQEX native BOOL selection intersection batch belongs to another backend device");
    }
    auto intersect_fn = RequireFeature(
        syms->batch_intersect_selection_bool_slot, "batch BOOL selection intersection",
        "selection intersection");
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (intersect_fn(batch, bool_slot, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown BOOL selection intersection failure";
        throw ExecutorException(
            "TQEX native BOOL selection intersection failed: " + detail);
    }
}

void NativeAggregateBackend::DestroyBatch(tqex_batch_state *batch) const {
    if (batch) {
        syms->batch_destroy(batch);
    }
}

tqex_batch_state *NativeAggregateBackend::CompactBatch(
    const tqex_batch_state *batch, int32_t gather_mode,
    const int64_t *row_indices, int64_t row_indices_count) const {
    using CompactFn = int32_t (*)(const tqex_batch_state *, int32_t,
                                  const int64_t *, int64_t, tqex_batch_state **,
                                  char *, size_t);
    if (!batch) {
        throw InvalidInputException(
            "TQEX native batch compaction requires a resident batch");
    }
    if (batch_device_index(batch) != device_index) {
        throw InvalidInputException(
            "TQEX native batch compaction source belongs to another backend device");
    }
    auto compact = LoadSymbol<CompactFn>(handle, "tqex_batch_compact");
    tqex_batch_state *compacted = nullptr;
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (compact(batch, gather_mode, row_indices, row_indices_count, &compacted,
                error.data(), error.size()) != 0 ||
        !compacted) {
        throw ExecutorException(
            "TQEX native batch compaction failed: " +
            string(error[0] ? error.data() : "unknown compaction failure"));
    }
    return compacted;
}

int64_t NativeAggregateBackend::BatchRowCount(
    const tqex_batch_state *batch) const {
    if (!batch || !batch_row_count) {
        throw InvalidInputException(
            "TQEX native batch row count requires a resident batch");
    }
    return batch_row_count(batch);
}

} // namespace tqex
} // namespace duckdb
