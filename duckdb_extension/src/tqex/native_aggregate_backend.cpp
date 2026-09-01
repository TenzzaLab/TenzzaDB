// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_aggregate_backend.hpp"

#include "duckdb/common/dl.hpp"
#include "duckdb/common/string_util.hpp"
#ifdef _WIN32
#include "duckdb/common/windows_util.hpp"
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <string>
#include <stdexcept>

namespace duckdb {
namespace tqex {

namespace {

constexpr int64_t COMPOSITE_SELECTED_EXPORT_LIMIT = 4096;
constexpr int64_t COMPOSITE_STRING_OFFSET_CHUNK = 1024;
constexpr int64_t COMPOSITE_STRING_INITIAL_BYTES = 64 * 1024;
constexpr int64_t COMPOSITE_STRING_MAX_BYTES = 64 * 1024 * 1024;
constexpr int64_t GROUPED_STRING_MIN_SELECTED_EXPORT_LIMIT = 4096;
constexpr int64_t GROUPED_STRING_MIN_SELECTED_MAX_BYTES = 64 * 1024 * 1024;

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
        candidates.push_back(module_directory + "/../../../native/build/" + library_name);
    }
    candidates.push_back("native/build/" + library_name);
    return candidates;
}

template <class FUNCTION>
FUNCTION LoadSymbol(void *handle, const char *name) {
    return reinterpret_cast<FUNCTION>(dlsym(handle, name));
}

template <class FUNCTION>
FUNCTION LoadOptionalSymbol(void *handle, bool required, const char *name) {
    return required ? LoadSymbol<FUNCTION>(handle, name) : nullptr;
}

template <class FUNCTION>
FUNCTION RequireFeature(FUNCTION function, const char *feature, const char *operation) {
    if (!function) {
        throw ExecutorException("TQEX native backend was opened without " + string(feature) +
                                " support; " + operation + " is unavailable");
    }
    return function;
}

int32_t StringTransformOutputScalarType(int32_t kind) {
    switch (kind) {
    case TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH:
        return TQEX_BATCH_SCALAR_INT64;
    case TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN:
        return TQEX_BATCH_SCALAR_STRING;
    default:
        throw InvalidInputException("unsupported TQEX string transform kind " +
                                    std::to_string(kind));
    }
}

} // namespace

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

NativeAggregateBackend::NativeAggregateBackend(void *handle_p, CreateFunction create_p,
                                               UpdateFunction update_p,
                                               UpdateBatchFunction update_batch_p,
                                               FinalizeFunction finalize_p,
                                               DestroyFunction destroy_p,
                                               BatchCreateFunction batch_create_p,
                                               BatchAddColumnFunction batch_add_column_p,
                                               BatchAddStringColumnFunction batch_add_string_column_p,
                                               BatchDestroyFunction batch_destroy_p,
                                               BatchRowCountFunction batch_row_count_p,
                                               BatchColumnCountFunction batch_column_count_p,
                                               BatchDeviceIndexFunction batch_device_index_p,
                                               BatchExportSelectionFunction batch_export_selection_p,
                                               BatchResetSelectionFunction batch_reset_selection_p,
                                               GroupedCreateFunction grouped_create_p,
                                               GroupedCreateBoundedFunction grouped_create_bounded_p,
                                               GroupedReserveFunction grouped_reserve_p,
                                               GroupedCountFunction grouped_active_group_count_p,
                                               GroupedCountFunction grouped_allocated_group_capacity_p,
                                               GroupedCountFunction grouped_max_group_count_p,
                                               GroupedUpdateFunction grouped_update_p,
                                               GroupedUpdateBatchFunction grouped_update_batch_p,
                                               GroupedFinalizeFunction grouped_finalize_p,
                                               GroupedSelectTopNFunction grouped_select_topn_p,
                                               GroupedSelectFilteredTopNFunction
                                                   grouped_select_filtered_topn_p,
                                               GroupedFinalizeSelectedFunction
                                                   grouped_finalize_selected_p,
                                               GroupedDestroyFunction grouped_destroy_p,
                                               GroupedStringMinCreateFunction
                                                   grouped_string_min_create_p,
                                               GroupedStringMinReserveFunction
                                                   grouped_string_min_reserve_p,
                                               GroupedStringMinUpdateBatchFunction
                                                   grouped_string_min_update_batch_p,
                                               GroupedStringMinFinalizeSelectedFunction
                                                   grouped_string_min_finalize_selected_p,
                                               GroupedStringMinDestroyFunction
                                                   grouped_string_min_destroy_p,
                                               GroupKeyVersionFunction group_key_version_p,
                                               GroupKeyAvailableFunction group_key_available_p,
                                               GroupKeyCreateFunction group_key_create_p,
                                               GroupKeyEncodeBatchFunction group_key_encode_batch_p,
                                               GroupKeyActiveGroupCountFunction
                                                   group_key_active_group_count_p,
                                               GroupKeyNullGroupIdFunction
                                                   group_key_null_group_id_p,
                                               GroupKeySelectTopNFunction
                                                   group_key_select_topn_p,
                                               GroupKeyExportDenseKeysFunction
                                                   group_key_export_dense_keys_p,
                                               GroupKeyExportDenseStringsFunction
                                                   group_key_export_dense_strings_p,
                                               GroupKeyDestroyFunction group_key_destroy_p,
                                               CompositeGroupKeyVersionFunction
                                                   composite_group_key_version_p,
                                               CompositeGroupKeyAvailableFunction
                                                   composite_group_key_available_p,
                                               CompositeGroupKeyCreateFunction
                                                   composite_group_key_create_p,
                                               CompositeGroupKeyEncodeBatchFunction
                                                   composite_group_key_encode_batch_p,
                                               CompositeGroupKeyActiveGroupCountFunction
                                                   composite_group_key_active_group_count_p,
                                               CompositeGroupKeyExportDenseComponentFunction
                                                   composite_group_key_export_dense_component_p,
                                               CompositeGroupKeyExportDenseStringComponentFunction
                                                   composite_group_key_export_dense_string_component_p,
                                               CompositeGroupKeyDestroyFunction
                                                   composite_group_key_destroy_p,
                                               LinearCreateFunction linear_create_p,
                                               LinearCreateFilteredFunction
                                                   linear_create_filtered_p,
                                               LinearUpdateFunction linear_update_p,
                                               LinearUpdateBatchFunction linear_update_batch_p,
                                               LinearUpdateBatchFilteredFunction
                                                   linear_update_batch_filtered_p,
                                               LinearFinalizeFunction linear_finalize_p,
                                               LinearDestroyFunction linear_destroy_p,
                                               DecimalAffineCreateFunction decimal_affine_create_p,
                                               DecimalAffineUpdateBatchFunction
                                                   decimal_affine_update_batch_p,
                                               DecimalAffineFinalizeFunction
                                                   decimal_affine_finalize_p,
                                               DecimalAffineDestroyFunction
                                                   decimal_affine_destroy_p,
                                               FilterCreateFunction filter_create_p,
                                               FilterEvaluateBatchFunction filter_evaluate_batch_p,
                                               FilterDestroyFunction filter_destroy_p,
                                               ExpressionCreateFunction expression_create_p,
                                               ExpressionEvaluateBatchFunction expression_evaluate_batch_p,
                                               ExpressionDestroyFunction expression_destroy_p,
                                               FusedExpressionVersionFunction fused_expression_version_p,
                                               FusedExpressionCreateFunction fused_expression_create_p,
                                               FusedExpressionEvaluateBatchFunction fused_expression_evaluate_batch_p,
                                               FusedExpressionDestroyFunction fused_expression_destroy_p,
                                               StringDistinctCreateFunction string_distinct_create_p,
                                               StringDistinctUpdateBatchFunction string_distinct_update_batch_p,
                                               StringDistinctFinalizeFunction string_distinct_finalize_p,
                                               StringDistinctDestroyFunction string_distinct_destroy_p,
                                               StringCreateFunction string_create_p,
                                               StringEvaluateBatchFunction string_evaluate_batch_p,
                                               StringAppendBoolFunction string_append_bool_p,
                                               StringDestroyFunction string_destroy_p,
                                               StringTransformCreateFunction
                                                   string_transform_create_p,
                                               StringTransformEvaluateBatchFunction
                                                   string_transform_evaluate_batch_p,
                                               StringTransformDestroyFunction
                                                   string_transform_destroy_p,
                                               StringCaseCreateFunction string_case_create_p,
                                               StringCaseEvaluateBatchFunction
                                                   string_case_evaluate_batch_p,
                                               StringCaseDestroyFunction string_case_destroy_p,
                                               HashJoinVersionFunction hash_join_version_p,
                                               HashJoinAvailableFunction hash_join_available_p,
                                               HashJoinExecuteBatchProjectFunction hash_join_execute_batch_project_p,
                                               SortRowIndicesFunction sort_row_indices_p,
                                               SortRowIndicesBatchFunction sort_row_indices_batch_p,
                                               int32_t device_index_p, string path_p)
    : handle(handle_p), create(create_p), update(update_p), update_batch(update_batch_p),
      finalize(finalize_p), destroy(destroy_p), batch_create(batch_create_p),
      batch_add_column(batch_add_column_p), batch_add_string_column(batch_add_string_column_p),
      batch_destroy(batch_destroy_p), batch_row_count(batch_row_count_p),
      batch_column_count(batch_column_count_p), batch_device_index(batch_device_index_p),
      batch_export_selection(batch_export_selection_p),
      batch_reset_selection(batch_reset_selection_p),
      grouped_create(grouped_create_p),
      grouped_create_bounded(grouped_create_bounded_p),
      grouped_reserve(grouped_reserve_p),
      grouped_active_group_count(grouped_active_group_count_p),
      grouped_allocated_group_capacity(grouped_allocated_group_capacity_p),
      grouped_max_group_count(grouped_max_group_count_p),
      grouped_update(grouped_update_p),
      grouped_update_batch(grouped_update_batch_p), grouped_finalize(grouped_finalize_p),
      grouped_select_topn(grouped_select_topn_p),
      grouped_select_filtered_topn(grouped_select_filtered_topn_p),
      grouped_finalize_selected(grouped_finalize_selected_p),
      grouped_destroy(grouped_destroy_p),
      grouped_string_min_create(grouped_string_min_create_p),
      grouped_string_min_reserve(grouped_string_min_reserve_p),
      grouped_string_min_update_batch(grouped_string_min_update_batch_p),
      grouped_string_min_finalize_selected(grouped_string_min_finalize_selected_p),
      grouped_string_min_destroy(grouped_string_min_destroy_p),
      group_key_version(group_key_version_p), group_key_available(group_key_available_p),
      group_key_create(group_key_create_p), group_key_encode_batch(group_key_encode_batch_p),
      group_key_active_group_count(group_key_active_group_count_p),
      group_key_null_group_id(group_key_null_group_id_p),
      group_key_select_topn(group_key_select_topn_p),
      group_key_export_dense_keys(group_key_export_dense_keys_p),
      group_key_export_dense_strings(group_key_export_dense_strings_p),
      group_key_destroy(group_key_destroy_p),
      composite_group_key_version(composite_group_key_version_p),
      composite_group_key_available(composite_group_key_available_p),
      composite_group_key_create(composite_group_key_create_p),
      composite_group_key_encode_batch(composite_group_key_encode_batch_p),
      composite_group_key_active_group_count(composite_group_key_active_group_count_p),
      composite_group_key_export_dense_component(composite_group_key_export_dense_component_p),
      composite_group_key_export_dense_string_component(
          composite_group_key_export_dense_string_component_p),
      composite_group_key_destroy(composite_group_key_destroy_p),
      linear_create(linear_create_p), linear_create_filtered(linear_create_filtered_p),
      linear_update(linear_update_p), linear_update_batch(linear_update_batch_p),
      linear_update_batch_filtered(linear_update_batch_filtered_p),
      linear_finalize(linear_finalize_p),
      linear_destroy(linear_destroy_p),
      decimal_affine_create(decimal_affine_create_p),
      decimal_affine_update_batch(decimal_affine_update_batch_p),
      decimal_affine_finalize(decimal_affine_finalize_p),
      decimal_affine_destroy(decimal_affine_destroy_p),
      filter_create(filter_create_p), filter_evaluate_batch(filter_evaluate_batch_p),
      filter_destroy(filter_destroy_p),
      expression_create(expression_create_p),
      expression_evaluate_batch(expression_evaluate_batch_p),
      expression_destroy(expression_destroy_p),
      fused_expression_version(fused_expression_version_p),
      fused_expression_create(fused_expression_create_p),
      fused_expression_evaluate_batch(fused_expression_evaluate_batch_p),
      fused_expression_destroy(fused_expression_destroy_p),
      string_distinct_create(string_distinct_create_p),
      string_distinct_update_batch(string_distinct_update_batch_p),
      string_distinct_finalize(string_distinct_finalize_p),
      string_distinct_destroy(string_distinct_destroy_p),
      string_create(string_create_p), string_evaluate_batch(string_evaluate_batch_p),
      string_append_bool(string_append_bool_p), string_destroy(string_destroy_p),
      string_transform_create(string_transform_create_p),
      string_transform_evaluate_batch(string_transform_evaluate_batch_p),
      string_transform_destroy(string_transform_destroy_p),
      string_case_create(string_case_create_p),
      string_case_evaluate_batch(string_case_evaluate_batch_p),
      string_case_destroy(string_case_destroy_p),
      hash_join_version(hash_join_version_p), hash_join_available(hash_join_available_p),
      hash_join_execute_batch_project(hash_join_execute_batch_project_p),
      sort_row_indices(sort_row_indices_p),
      sort_row_indices_batch(sort_row_indices_batch_p),
      device_index(device_index_p), path(std::move(path_p)) {
}

NativeAggregateBackend::~NativeAggregateBackend() {
    if (handle) {
        dlclose(handle);
    }
}

shared_ptr<NativeAggregateBackend> NativeAggregateBackend::Open(int32_t device_index,
                                                                string &error) {
    NativeAggregateBackendRequirements requirements;
    requirements.standard_aggregate = true;
    requirements.grouped_aggregate = true;
    requirements.grouped_string_min = true;
    requirements.group_key = true;
    requirements.string_group_key = true;
    requirements.composite_group_key = true;
    requirements.linear_aggregate = true;
    requirements.decimal_product_sum = true;
    requirements.decimal_affine_product_sum = true;
    requirements.filter = true;
    requirements.expression = true;
    requirements.string_filter = true;
    requirements.string_distinct = true;
    requirements.string_append_bool = true;
    requirements.string_case = true;
    requirements.string_transform = true;
    requirements.hash_join_batch_project = true;
    requirements.sort = true;
    requirements.batch_selection_export = true;
    return Open(device_index, requirements, error);
}

shared_ptr<NativeAggregateBackend> NativeAggregateBackend::Open(
    int32_t device_index, const NativeAggregateBackendRequirements &requirements, string &error) {
    auto effective_requirements = requirements;
    effective_requirements.decimal_affine_product_sum =
        effective_requirements.decimal_affine_product_sum ||
        effective_requirements.decimal_product_sum;
    for (auto &candidate : BackendCandidates()) {
        auto handle = dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            error = "unable to load " + candidate + ": " + GetDLError();
            continue;
        }

        auto version = LoadOptionalSymbol<VersionFunction>(
            handle, requirements.standard_aggregate, "tqex_aggregate_c_api_version");
        auto available = LoadOptionalSymbol<AvailableFunction>(
            handle, requirements.standard_aggregate, "tqex_aggregate_backend_available");
        auto create = LoadOptionalSymbol<CreateFunction>(
            handle, requirements.standard_aggregate, "tqex_aggregate_state_create");
        auto update = LoadOptionalSymbol<UpdateFunction>(
            handle, requirements.standard_aggregate, "tqex_aggregate_state_update");
        auto update_batch = LoadOptionalSymbol<UpdateBatchFunction>(
            handle, requirements.standard_aggregate, "tqex_aggregate_state_update_batch");
        auto finalize = LoadOptionalSymbol<FinalizeFunction>(
            handle, requirements.standard_aggregate, "tqex_aggregate_state_finalize");
        auto destroy = LoadOptionalSymbol<DestroyFunction>(
            handle, requirements.standard_aggregate, "tqex_aggregate_state_destroy");
        auto batch_version = LoadSymbol<BatchVersionFunction>(handle, "tqex_batch_c_api_version");
        auto batch_create = LoadSymbol<BatchCreateFunction>(handle, "tqex_batch_create");
        auto batch_add_column =
            LoadSymbol<BatchAddColumnFunction>(handle, "tqex_batch_add_column");
        auto batch_destroy = LoadSymbol<BatchDestroyFunction>(handle, "tqex_batch_destroy");
        const bool string_features = requirements.string_filter || requirements.string_distinct ||
                                     requirements.string_append_bool ||
                                     requirements.string_group_key ||
                                     requirements.grouped_string_min;
        const bool string_derived_features =
            requirements.string_transform || requirements.string_case;
        const bool string_batch_features = string_features || string_derived_features;
        auto batch_add_string_column = LoadSymbol<BatchAddStringColumnFunction>(
            handle, "tqex_batch_add_string_column");
        auto batch_row_count = LoadOptionalSymbol<BatchRowCountFunction>(
            handle, requirements.sort || requirements.batch_selection_export,
            "tqex_batch_row_count");
        auto batch_column_count = LoadOptionalSymbol<BatchColumnCountFunction>(
            handle, string_derived_features, "tqex_batch_column_count");
        auto batch_device_index = LoadOptionalSymbol<BatchDeviceIndexFunction>(
            handle, string_derived_features, "tqex_batch_device_index");
        auto batch_export_selection = LoadOptionalSymbol<BatchExportSelectionFunction>(
            handle, requirements.batch_selection_export, "tqex_batch_export_selection");
        auto batch_reset_selection =
            LoadSymbol<BatchResetSelectionFunction>(handle, "tqex_batch_reset_selection");
        auto hash_join_version = LoadOptionalSymbol<HashJoinVersionFunction>(
            handle, requirements.hash_join_batch_project, "tqex_hash_join_c_api_version");
        auto hash_join_available = LoadOptionalSymbol<HashJoinAvailableFunction>(
            handle, requirements.hash_join_batch_project, "tqex_hash_join_backend_available");
        auto hash_join_execute_batch_project =
            LoadOptionalSymbol<HashJoinExecuteBatchProjectFunction>(
                handle, requirements.hash_join_batch_project,
                "tqex_hash_join_execute_batch_project");
        auto grouped_version = LoadOptionalSymbol<GroupedVersionFunction>(
            handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_c_api_version");
        auto grouped_available = LoadOptionalSymbol<GroupedAvailableFunction>(
            handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_backend_available");
        auto grouped_create = LoadOptionalSymbol<GroupedCreateFunction>(
            handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_create");
        auto grouped_create_bounded = LoadOptionalSymbol<GroupedCreateBoundedFunction>(
            handle, requirements.grouped_aggregate,
            "tqex_grouped_aggregate_state_create_bounded");
        auto grouped_reserve = LoadOptionalSymbol<GroupedReserveFunction>(
            handle, requirements.grouped_aggregate,
            "tqex_grouped_aggregate_state_reserve");
        auto grouped_active_group_count = LoadOptionalSymbol<GroupedCountFunction>(
            handle, requirements.grouped_aggregate,
            "tqex_grouped_aggregate_state_active_group_count");
        auto grouped_allocated_group_capacity = LoadOptionalSymbol<GroupedCountFunction>(
            handle, requirements.grouped_aggregate,
            "tqex_grouped_aggregate_state_allocated_group_capacity");
        auto grouped_max_group_count = LoadOptionalSymbol<GroupedCountFunction>(
            handle, requirements.grouped_aggregate,
            "tqex_grouped_aggregate_state_max_group_count");
        auto grouped_update = LoadOptionalSymbol<GroupedUpdateFunction>(
            handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_update");
        auto grouped_update_batch = LoadOptionalSymbol<GroupedUpdateBatchFunction>(
            handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_update_batch");
        auto grouped_finalize = LoadOptionalSymbol<GroupedFinalizeFunction>(
            handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_finalize");
        auto grouped_select_topn = LoadOptionalSymbol<GroupedSelectTopNFunction>(
            handle, requirements.grouped_aggregate,
            "tqex_grouped_aggregate_state_select_topn_group_ids");
        auto grouped_select_filtered_topn =
            LoadOptionalSymbol<GroupedSelectFilteredTopNFunction>(
                handle, requirements.grouped_aggregate,
                "tqex_grouped_aggregate_state_select_filtered_topn_group_ids");
        auto grouped_finalize_selected =
            LoadOptionalSymbol<GroupedFinalizeSelectedFunction>(
                handle, requirements.grouped_aggregate,
                "tqex_grouped_aggregate_state_finalize_selected");
        auto grouped_destroy = LoadOptionalSymbol<GroupedDestroyFunction>(
            handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_destroy");
        auto grouped_string_min_version =
            LoadOptionalSymbol<GroupedStringMinVersionFunction>(
                handle, requirements.grouped_string_min,
                "tqex_grouped_string_min_c_api_version");
        auto grouped_string_min_available =
            LoadOptionalSymbol<GroupedStringMinAvailableFunction>(
                handle, requirements.grouped_string_min,
                "tqex_grouped_string_min_backend_available");
        auto grouped_string_min_create =
            LoadOptionalSymbol<GroupedStringMinCreateFunction>(
                handle, requirements.grouped_string_min,
                "tqex_grouped_string_min_state_create");
        auto grouped_string_min_reserve =
            LoadOptionalSymbol<GroupedStringMinReserveFunction>(
                handle, requirements.grouped_string_min,
                "tqex_grouped_string_min_state_reserve");
        auto grouped_string_min_update_batch =
            LoadOptionalSymbol<GroupedStringMinUpdateBatchFunction>(
                handle, requirements.grouped_string_min,
                "tqex_grouped_string_min_state_update_batch");
        auto grouped_string_min_finalize_selected =
            LoadOptionalSymbol<GroupedStringMinFinalizeSelectedFunction>(
                handle, requirements.grouped_string_min,
                "tqex_grouped_string_min_state_finalize_selected");
        auto grouped_string_min_destroy =
            LoadOptionalSymbol<GroupedStringMinDestroyFunction>(
                handle, requirements.grouped_string_min,
                "tqex_grouped_string_min_state_destroy");
        auto group_key_version = LoadOptionalSymbol<GroupKeyVersionFunction>(
            handle, requirements.group_key, "tqex_group_key_c_api_version");
        auto group_key_available = LoadOptionalSymbol<GroupKeyAvailableFunction>(
            handle, requirements.group_key, "tqex_group_key_backend_available");
        auto group_key_create = LoadOptionalSymbol<GroupKeyCreateFunction>(
            handle, requirements.group_key, "tqex_group_key_state_create");
        auto group_key_encode_batch = LoadOptionalSymbol<GroupKeyEncodeBatchFunction>(
            handle, requirements.group_key, "tqex_group_key_state_encode_batch");
        auto group_key_active_group_count =
            LoadOptionalSymbol<GroupKeyActiveGroupCountFunction>(
                handle, requirements.group_key, "tqex_group_key_active_group_count");
        auto group_key_null_group_id = LoadOptionalSymbol<GroupKeyNullGroupIdFunction>(
            handle, requirements.group_key, "tqex_group_key_null_group_id");
        auto group_key_select_topn = LoadOptionalSymbol<GroupKeySelectTopNFunction>(
            handle, requirements.group_key,
            "tqex_group_key_state_select_topn_dense_ids");
        auto group_key_export_dense_keys = LoadOptionalSymbol<GroupKeyExportDenseKeysFunction>(
            handle, requirements.group_key, "tqex_group_key_state_export_dense_keys");
        auto group_key_export_dense_strings =
            LoadOptionalSymbol<GroupKeyExportDenseStringsFunction>(
                handle, requirements.group_key,
                "tqex_group_key_state_export_dense_strings");
        auto group_key_destroy = LoadOptionalSymbol<GroupKeyDestroyFunction>(
            handle, requirements.group_key, "tqex_group_key_state_destroy");
        auto composite_group_key_version =
            LoadOptionalSymbol<CompositeGroupKeyVersionFunction>(
                handle, requirements.composite_group_key,
                "tqex_composite_group_key_c_api_version");
        auto composite_group_key_available =
            LoadOptionalSymbol<CompositeGroupKeyAvailableFunction>(
                handle, requirements.composite_group_key,
                "tqex_composite_group_key_backend_available");
        auto composite_group_key_create =
            LoadOptionalSymbol<CompositeGroupKeyCreateFunction>(
                handle, requirements.composite_group_key,
                "tqex_composite_group_key_state_create");
        auto composite_group_key_encode_batch =
            LoadOptionalSymbol<CompositeGroupKeyEncodeBatchFunction>(
                handle, requirements.composite_group_key,
                "tqex_composite_group_key_state_encode_batch");
        auto composite_group_key_active_group_count =
            LoadOptionalSymbol<CompositeGroupKeyActiveGroupCountFunction>(
                handle, requirements.composite_group_key,
                "tqex_composite_group_key_active_group_count");
        auto composite_group_key_export_dense_component =
            LoadOptionalSymbol<CompositeGroupKeyExportDenseComponentFunction>(
                handle, requirements.composite_group_key,
                "tqex_composite_group_key_state_export_dense_component");
        auto composite_group_key_export_dense_string_component =
            LoadOptionalSymbol<CompositeGroupKeyExportDenseStringComponentFunction>(
                handle, requirements.composite_group_key,
                "tqex_composite_group_key_state_export_dense_string_component");
        auto composite_group_key_destroy =
            LoadOptionalSymbol<CompositeGroupKeyDestroyFunction>(
                handle, requirements.composite_group_key,
                "tqex_composite_group_key_state_destroy");
        auto linear_version = LoadOptionalSymbol<LinearVersionFunction>(
            handle, requirements.linear_aggregate, "tqex_linear_aggregate_c_api_version");
        auto linear_available = LoadOptionalSymbol<LinearAvailableFunction>(
            handle, requirements.linear_aggregate, "tqex_linear_aggregate_backend_available");
        auto linear_create = LoadOptionalSymbol<LinearCreateFunction>(
            handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_create");
        auto linear_create_filtered = LoadOptionalSymbol<LinearCreateFilteredFunction>(
            handle, requirements.linear_aggregate,
            "tqex_linear_aggregate_state_create_filtered");
        auto linear_update = LoadOptionalSymbol<LinearUpdateFunction>(
            handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_update");
        auto linear_update_batch = LoadOptionalSymbol<LinearUpdateBatchFunction>(
            handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_update_batch");
        auto linear_update_batch_filtered =
            LoadOptionalSymbol<LinearUpdateBatchFilteredFunction>(
                handle, requirements.linear_aggregate,
                "tqex_linear_aggregate_state_update_batch_filtered");
        auto linear_finalize = LoadOptionalSymbol<LinearFinalizeFunction>(
            handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_finalize");
        auto linear_destroy = LoadOptionalSymbol<LinearDestroyFunction>(
            handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_destroy");
        auto decimal_version = LoadOptionalSymbol<DecimalAffineVersionFunction>(
            handle, effective_requirements.decimal_affine_product_sum,
            "tqex_decimal_c_api_version");
        auto decimal_available = LoadOptionalSymbol<DecimalAffineAvailableFunction>(
            handle, effective_requirements.decimal_affine_product_sum,
            "tqex_decimal_backend_available");
        auto decimal_affine_create = LoadOptionalSymbol<DecimalAffineCreateFunction>(
            handle, effective_requirements.decimal_affine_product_sum,
            "tqex_decimal_affine_product_sum_state_create");
        auto decimal_affine_update_batch =
            LoadOptionalSymbol<DecimalAffineUpdateBatchFunction>(
                handle, effective_requirements.decimal_affine_product_sum,
                "tqex_decimal_affine_product_sum_state_update_batch");
        auto decimal_affine_finalize = LoadOptionalSymbol<DecimalAffineFinalizeFunction>(
            handle, effective_requirements.decimal_affine_product_sum,
            "tqex_decimal_affine_product_sum_state_finalize");
        auto decimal_affine_destroy = LoadOptionalSymbol<DecimalAffineDestroyFunction>(
            handle, effective_requirements.decimal_affine_product_sum,
            "tqex_decimal_affine_product_sum_state_destroy");
        auto filter_version = LoadOptionalSymbol<FilterVersionFunction>(
            handle, requirements.filter, "tqex_filter_c_api_version");
        auto filter_create = LoadOptionalSymbol<FilterCreateFunction>(
            handle, requirements.filter, "tqex_filter_state_create");
        auto filter_evaluate_batch = LoadOptionalSymbol<FilterEvaluateBatchFunction>(
            handle, requirements.filter, "tqex_filter_state_evaluate_batch");
        auto filter_destroy = LoadOptionalSymbol<FilterDestroyFunction>(
            handle, requirements.filter, "tqex_filter_state_destroy");
        auto expression_version = LoadOptionalSymbol<ExpressionVersionFunction>(
            handle, requirements.expression, "tqex_expression_c_api_version");
        auto expression_create = LoadOptionalSymbol<ExpressionCreateFunction>(
            handle, requirements.expression, "tqex_expression_program_create");
        auto expression_evaluate_batch = LoadOptionalSymbol<ExpressionEvaluateBatchFunction>(
            handle, requirements.expression, "tqex_expression_program_evaluate_batch");
        auto expression_destroy = LoadOptionalSymbol<ExpressionDestroyFunction>(
            handle, requirements.expression, "tqex_expression_program_destroy");
        auto fused_expression_version = LoadSymbol<FusedExpressionVersionFunction>(
            handle, "tqex_fused_expression_c_api_version");
        auto fused_expression_create = LoadSymbol<FusedExpressionCreateFunction>(
            handle, "tqex_fused_expression_program_create");
        auto fused_expression_evaluate_batch = LoadSymbol<FusedExpressionEvaluateBatchFunction>(
            handle, "tqex_fused_expression_program_evaluate_batch");
        auto fused_expression_destroy = LoadSymbol<FusedExpressionDestroyFunction>(
            handle, "tqex_fused_expression_program_destroy");
        if (fused_expression_version &&
            fused_expression_version() != TQEX_FUSED_EXPRESSION_C_API_VERSION) {
            fused_expression_version = nullptr;
            fused_expression_create = nullptr;
            fused_expression_evaluate_batch = nullptr;
            fused_expression_destroy = nullptr;
        }
        auto string_distinct_version = LoadOptionalSymbol<StringDistinctVersionFunction>(
            handle, requirements.string_distinct, "tqex_string_distinct_c_api_version");
        auto string_distinct_available = LoadOptionalSymbol<StringDistinctAvailableFunction>(
            handle, requirements.string_distinct, "tqex_string_distinct_backend_available");
        auto string_distinct_create = LoadOptionalSymbol<StringDistinctCreateFunction>(
            handle, requirements.string_distinct, "tqex_string_distinct_state_create");
        auto string_distinct_update_batch = LoadOptionalSymbol<StringDistinctUpdateBatchFunction>(
            handle, requirements.string_distinct, "tqex_string_distinct_state_update_batch");
        auto string_distinct_finalize = LoadOptionalSymbol<StringDistinctFinalizeFunction>(
            handle, requirements.string_distinct, "tqex_string_distinct_state_finalize");
        auto string_distinct_destroy = LoadOptionalSymbol<StringDistinctDestroyFunction>(
            handle, requirements.string_distinct, "tqex_string_distinct_state_destroy");
        auto string_version = LoadOptionalSymbol<StringVersionFunction>(
            handle, string_features, "tqex_string_c_api_version");
        auto string_create = LoadOptionalSymbol<StringCreateFunction>(
            handle, string_features, "tqex_string_state_create");
        auto string_evaluate_batch = LoadOptionalSymbol<StringEvaluateBatchFunction>(
            handle, string_features, "tqex_string_state_evaluate_batch");
        auto string_append_bool = LoadOptionalSymbol<StringAppendBoolFunction>(
            handle, requirements.string_append_bool,
            "tqex_string_state_evaluate_batch_append_bool_column");
        auto string_destroy = LoadOptionalSymbol<StringDestroyFunction>(
            handle, string_features, "tqex_string_state_destroy");
        auto string_transform_version =
            LoadOptionalSymbol<StringTransformVersionFunction>(
                handle, requirements.string_transform,
                "tqex_string_transform_c_api_version");
        auto string_transform_available =
            LoadOptionalSymbol<StringTransformAvailableFunction>(
                handle, requirements.string_transform,
                "tqex_string_transform_backend_available");
        auto string_transform_create =
            LoadOptionalSymbol<StringTransformCreateFunction>(
                handle, requirements.string_transform,
                "tqex_string_transform_state_create");
        auto string_transform_evaluate_batch =
            LoadOptionalSymbol<StringTransformEvaluateBatchFunction>(
                handle, requirements.string_transform,
                "tqex_string_transform_state_evaluate_batch");
        auto string_transform_destroy =
            LoadOptionalSymbol<StringTransformDestroyFunction>(
                handle, requirements.string_transform,
                "tqex_string_transform_state_destroy");
        auto string_case_version = LoadOptionalSymbol<StringCaseVersionFunction>(
            handle, requirements.string_case, "tqex_string_case_c_api_version");
        auto string_case_available = LoadOptionalSymbol<StringCaseAvailableFunction>(
            handle, requirements.string_case,
            "tqex_string_case_backend_available");
        auto string_case_create = LoadOptionalSymbol<StringCaseCreateFunction>(
            handle, requirements.string_case, "tqex_string_case_state_create");
        auto string_case_evaluate_batch =
            LoadOptionalSymbol<StringCaseEvaluateBatchFunction>(
                handle, requirements.string_case,
                "tqex_string_case_state_evaluate_batch");
        auto string_case_destroy = LoadOptionalSymbol<StringCaseDestroyFunction>(
            handle, requirements.string_case, "tqex_string_case_state_destroy");
        auto sort_version = LoadOptionalSymbol<SortVersionFunction>(
            handle, requirements.sort, "tqex_sort_c_api_version");
        auto sort_available = LoadOptionalSymbol<SortAvailableFunction>(
            handle, requirements.sort, "tqex_sort_backend_available");
        auto sort_row_indices = LoadOptionalSymbol<SortRowIndicesFunction>(
            handle, requirements.sort, "tqex_sort_row_indices");
        auto sort_row_indices_batch = LoadOptionalSymbol<SortRowIndicesBatchFunction>(
            handle, requirements.sort, "tqex_sort_row_indices_batch");

        bool candidate_ok = true;
        auto reject = [&](const string &message) {
            error = message;
            dlclose(handle);
            candidate_ok = false;
        };
        auto missing_required = [&](const char *feature) {
            reject("LibTorch backend is missing required " + string(feature) +
                   " TQEX C API symbols");
        };

        if (!batch_version || !batch_create || !batch_add_column || !batch_destroy ||
            !batch_reset_selection) {
            missing_required("aggregate/batch");
        }
        if (candidate_ok && string_batch_features && !batch_add_string_column) {
            missing_required("string batch columns");
        }
        if (candidate_ok && requirements.standard_aggregate &&
            (!version || !available || !create || !update || !update_batch || !finalize ||
             !destroy)) {
            missing_required("aggregate");
        }
        if (candidate_ok && requirements.standard_aggregate &&
            version() != TQEX_AGGREGATE_C_API_VERSION) {
            reject("unsupported TQEX aggregate C API version " + std::to_string(version()));
        }
        if (candidate_ok) {
            tqex_batch_state *batch_health = nullptr;
            std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> batch_health_error {};
            if (batch_create(0, device_index, &batch_health, batch_health_error.data(),
                             batch_health_error.size()) != 0 || !batch_health) {
                reject(batch_health_error.data());
            } else {
                batch_destroy(batch_health);
            }
        }
        if (candidate_ok && batch_version() != TQEX_BATCH_C_API_VERSION) {
            reject("unsupported TQEX batch C API version " + std::to_string(batch_version()));
        }
        if (candidate_ok && requirements.grouped_aggregate &&
            (!grouped_version || !grouped_available || !grouped_create ||
             !grouped_create_bounded || !grouped_reserve ||
             !grouped_active_group_count || !grouped_allocated_group_capacity ||
             !grouped_max_group_count || !grouped_update ||
             !grouped_update_batch || !grouped_finalize || !grouped_select_topn ||
             !grouped_select_filtered_topn ||
             !grouped_finalize_selected || !grouped_destroy)) {
            missing_required("grouped aggregate");
        }
        if (candidate_ok && requirements.grouped_aggregate &&
            grouped_version() != TQEX_GROUPED_AGGREGATE_C_API_VERSION) {
            reject("unsupported TQEX grouped aggregate C API version " +
                   std::to_string(grouped_version()));
        }
        if (candidate_ok && requirements.grouped_aggregate) {
            std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> grouped_health_error {};
            if (!grouped_available(device_index, grouped_health_error.data(),
                                  grouped_health_error.size())) {
                reject(grouped_health_error.data());
            }
        }
        if (candidate_ok && requirements.grouped_string_min &&
            (!grouped_string_min_version || !grouped_string_min_available ||
             !grouped_string_min_create || !grouped_string_min_reserve ||
             !grouped_string_min_update_batch ||
             !grouped_string_min_finalize_selected ||
             !grouped_string_min_destroy)) {
            missing_required("grouped string MIN");
        }
        if (candidate_ok && requirements.grouped_string_min &&
            grouped_string_min_version() !=
                TQEX_GROUPED_STRING_MIN_C_API_VERSION) {
            reject("unsupported TQEX grouped string MIN C API version " +
                   std::to_string(grouped_string_min_version()));
        }
        if (candidate_ok && requirements.grouped_string_min) {
            std::array<char,
                       TQEX_GROUPED_STRING_MIN_C_API_ERROR_CAPACITY>
                grouped_string_min_health_error {};
            if (!grouped_string_min_available(
                    device_index, grouped_string_min_health_error.data(),
                    grouped_string_min_health_error.size())) {
                reject(grouped_string_min_health_error.data());
            }
        }
        if (candidate_ok && requirements.group_key &&
            (!group_key_version || !group_key_available || !group_key_create ||
             !group_key_encode_batch || !group_key_active_group_count ||
             !group_key_null_group_id || !group_key_select_topn ||
             !group_key_export_dense_keys ||
             !group_key_export_dense_strings ||
             !group_key_destroy)) {
            missing_required("group key");
        }
        if (candidate_ok && requirements.group_key &&
            group_key_version() != TQEX_GROUP_KEY_C_API_VERSION) {
            reject("unsupported TQEX group key C API version " +
                   std::to_string(group_key_version()));
        }
        if (candidate_ok && requirements.group_key) {
            std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> group_key_health_error {};
            if (!group_key_available(device_index, group_key_health_error.data(),
                                     group_key_health_error.size())) {
                reject(group_key_health_error.data());
            }
        }
        if (candidate_ok && requirements.composite_group_key &&
            (!composite_group_key_version || !composite_group_key_available ||
             !composite_group_key_create || !composite_group_key_encode_batch ||
             !composite_group_key_active_group_count ||
             !composite_group_key_export_dense_component ||
             !composite_group_key_export_dense_string_component ||
             !composite_group_key_destroy)) {
            missing_required("composite group key");
        }
        if (candidate_ok && requirements.composite_group_key &&
            composite_group_key_version() != TQEX_COMPOSITE_GROUP_KEY_C_API_VERSION) {
            reject("unsupported TQEX composite group key C API version " +
                   std::to_string(composite_group_key_version()));
        }
        if (candidate_ok && requirements.composite_group_key) {
            std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY>
                composite_group_key_health_error {};
            if (!composite_group_key_available(
                    device_index, composite_group_key_health_error.data(),
                    composite_group_key_health_error.size())) {
                reject(composite_group_key_health_error.data());
            }
        }
        if (candidate_ok && requirements.linear_aggregate &&
            (!linear_version || !linear_available || !linear_create ||
             !linear_create_filtered || !linear_update || !linear_update_batch ||
             !linear_update_batch_filtered || !linear_finalize || !linear_destroy)) {
            missing_required("linear aggregate");
        }
        if (candidate_ok && requirements.linear_aggregate &&
            linear_version() != TQEX_LINEAR_AGGREGATE_C_API_VERSION) {
            reject("unsupported TQEX linear aggregate C API version " +
                   std::to_string(linear_version()));
        }
        if (candidate_ok && requirements.linear_aggregate) {
            std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> linear_health_error {};
            if (!linear_available(device_index, linear_health_error.data(),
                                  linear_health_error.size())) {
                reject(linear_health_error.data());
            }
        }
        if (candidate_ok && effective_requirements.decimal_affine_product_sum &&
            (!decimal_version || !decimal_available || !decimal_affine_create ||
             !decimal_affine_update_batch || !decimal_affine_finalize ||
             !decimal_affine_destroy)) {
            missing_required("decimal affine product-sum");
        }
        if (candidate_ok && effective_requirements.decimal_affine_product_sum &&
            decimal_version() != TQEX_DECIMAL_C_API_VERSION) {
            reject("unsupported TQEX decimal C API version " +
                   std::to_string(decimal_version()));
        }
        if (candidate_ok && effective_requirements.decimal_affine_product_sum) {
            std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> decimal_health_error {};
            if (!decimal_available(device_index, decimal_health_error.data(),
                                   decimal_health_error.size())) {
                reject(decimal_health_error.data());
            }
        }
        if (candidate_ok && requirements.filter &&
            (!filter_version || !filter_create || !filter_evaluate_batch || !filter_destroy)) {
            missing_required("filter");
        }
        if (candidate_ok && requirements.filter &&
            filter_version() != TQEX_FILTER_C_API_VERSION) {
            reject("unsupported TQEX filter C API version " + std::to_string(filter_version()));
        }
        if (candidate_ok && requirements.expression &&
            (!expression_version || !expression_create || !expression_evaluate_batch ||
             !expression_destroy)) {
            missing_required("expression");
        }
        if (candidate_ok && requirements.expression &&
            expression_version() != TQEX_EXPRESSION_C_API_VERSION) {
            reject("unsupported TQEX expression C API version " +
                   std::to_string(expression_version()));
        }
        if (candidate_ok && requirements.hash_join_batch_project &&
            (!hash_join_version || !hash_join_available || !hash_join_execute_batch_project)) {
            missing_required("hash join batch project");
        }
        if (candidate_ok && requirements.hash_join_batch_project &&
            hash_join_version() != TQEX_HASH_JOIN_C_API_VERSION) {
            reject("unsupported TQEX hash join C API version " +
                   std::to_string(hash_join_version()));
        }
        if (candidate_ok && requirements.hash_join_batch_project) {
            std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> hash_join_health_error {};
            if (!hash_join_available(device_index, hash_join_health_error.data(),
                                     hash_join_health_error.size())) {
                reject(hash_join_health_error.data());
            }
        }
        if (candidate_ok && requirements.string_distinct &&
            (!string_distinct_version || !string_distinct_available || !string_distinct_create ||
             !string_distinct_update_batch || !string_distinct_finalize ||
             !string_distinct_destroy)) {
            missing_required("string distinct");
        }
        if (candidate_ok && requirements.string_distinct &&
            string_distinct_version() != TQEX_STRING_DISTINCT_C_API_VERSION) {
            reject("unsupported TQEX string distinct C API version " +
                   std::to_string(string_distinct_version()));
        }
        if (candidate_ok && requirements.string_distinct) {
            std::array<char, TQEX_STRING_DISTINCT_C_API_ERROR_CAPACITY> distinct_health_error {};
            if (!string_distinct_available(device_index, distinct_health_error.data(),
                                           distinct_health_error.size())) {
                reject(distinct_health_error.data());
            }
        }
        if (candidate_ok && string_features &&
            (!string_version || !string_create || !string_evaluate_batch || !string_destroy)) {
            missing_required("string");
        }
        if (candidate_ok && requirements.string_append_bool && !string_append_bool) {
            missing_required("string append bool");
        }
        if (candidate_ok && string_features &&
            string_version() != TQEX_STRING_C_API_VERSION) {
            reject("unsupported TQEX string C API version " + std::to_string(string_version()));
        }
        if (candidate_ok && requirements.string_transform &&
            (!string_transform_version || !string_transform_available ||
             !string_transform_create || !string_transform_evaluate_batch ||
             !string_transform_destroy || !batch_column_count ||
             !batch_device_index)) {
            missing_required("string transform");
        }
        if (candidate_ok && requirements.string_transform &&
            string_transform_version() != TQEX_STRING_TRANSFORM_C_API_VERSION) {
            reject("unsupported TQEX string transform C API version " +
                   std::to_string(string_transform_version()));
        }
        if (candidate_ok && requirements.string_transform) {
            std::array<char, TQEX_STRING_TRANSFORM_C_API_ERROR_CAPACITY>
                string_transform_health_error {};
            if (!string_transform_available(
                    device_index, string_transform_health_error.data(),
                    string_transform_health_error.size())) {
                const string detail = string_transform_health_error[0]
                                          ? string(string_transform_health_error.data())
                                          : "requested device is unavailable";
                reject("TQEX string transform backend health check failed: " + detail);
            }
        }
        if (candidate_ok && requirements.string_case &&
            (!string_case_version || !string_case_available ||
             !string_case_create || !string_case_evaluate_batch ||
             !string_case_destroy || !batch_column_count ||
             !batch_device_index)) {
            missing_required("string CASE");
        }
        if (candidate_ok && requirements.string_case &&
            string_case_version() != TQEX_STRING_CASE_C_API_VERSION) {
            reject("unsupported TQEX string CASE C API version " +
                   std::to_string(string_case_version()));
        }
        if (candidate_ok && requirements.string_case) {
            std::array<char, TQEX_STRING_CASE_C_API_ERROR_CAPACITY>
                string_case_health_error {};
            if (!string_case_available(device_index,
                                       string_case_health_error.data(),
                                       string_case_health_error.size())) {
                const string detail = string_case_health_error[0]
                                          ? string(string_case_health_error.data())
                                          : "requested device is unavailable";
                reject("TQEX string CASE backend health check failed: " + detail);
            }
        }
        if (candidate_ok && requirements.sort &&
            (!sort_version || !sort_available || !sort_row_indices || !sort_row_indices_batch ||
             !batch_row_count)) {
            missing_required("sort");
        }
        if (candidate_ok && requirements.sort &&
            sort_version() != TQEX_SORT_C_API_VERSION) {
            reject("unsupported TQEX sort C API version " + std::to_string(sort_version()));
        }
        if (candidate_ok && requirements.sort) {
            std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> sort_health_error {};
            if (!sort_available(device_index, sort_health_error.data(), sort_health_error.size())) {
                reject(sort_health_error.data());
            }
        }
        if (candidate_ok && requirements.batch_selection_export &&
            !batch_export_selection) {
            missing_required("batch selection export");
        }

        if (!candidate_ok) {
            continue;
        }
        return shared_ptr<NativeAggregateBackend>(new NativeAggregateBackend(
            handle, create, update, update_batch, finalize, destroy, batch_create,
            batch_add_column, batch_add_string_column, batch_destroy, batch_row_count,
            batch_column_count, batch_device_index,
            batch_export_selection, batch_reset_selection, grouped_create,
            grouped_create_bounded, grouped_reserve, grouped_active_group_count,
            grouped_allocated_group_capacity, grouped_max_group_count, grouped_update,
            grouped_update_batch, grouped_finalize, grouped_select_topn,
            grouped_select_filtered_topn,
            grouped_finalize_selected, grouped_destroy,
            grouped_string_min_create, grouped_string_min_reserve,
            grouped_string_min_update_batch,
            grouped_string_min_finalize_selected,
            grouped_string_min_destroy, group_key_version,
            group_key_available, group_key_create, group_key_encode_batch,
            group_key_active_group_count, group_key_null_group_id, group_key_select_topn,
            group_key_export_dense_keys,
            group_key_export_dense_strings, group_key_destroy,
            composite_group_key_version, composite_group_key_available,
            composite_group_key_create, composite_group_key_encode_batch,
            composite_group_key_active_group_count,
            composite_group_key_export_dense_component,
            composite_group_key_export_dense_string_component,
            composite_group_key_destroy,
            linear_create, linear_create_filtered, linear_update, linear_update_batch,
            linear_update_batch_filtered, linear_finalize, linear_destroy,
            decimal_affine_create,
            decimal_affine_update_batch, decimal_affine_finalize, decimal_affine_destroy,
            filter_create, filter_evaluate_batch, filter_destroy,
            expression_create, expression_evaluate_batch, expression_destroy,
            fused_expression_version, fused_expression_create,
            fused_expression_evaluate_batch, fused_expression_destroy,
            string_distinct_create, string_distinct_update_batch, string_distinct_finalize,
            string_distinct_destroy, string_create, string_evaluate_batch, string_append_bool,
            string_destroy, string_transform_create,
            string_transform_evaluate_batch, string_transform_destroy,
            string_case_create, string_case_evaluate_batch,
            string_case_destroy,
            hash_join_version, hash_join_available,
            hash_join_execute_batch_project, sort_row_indices, sort_row_indices_batch, device_index,
            candidate));
    }
    return nullptr;
}

tqex_aggregate_state *NativeAggregateBackend::Create(
    const vector<tqex_aggregate_spec> &specs) const {
    auto create_fn = RequireFeature(create, "aggregate", "creation");
    tqex_aggregate_state *state = nullptr;
    std::array<char, TQEX_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(specs.data(), NumericCast<int64_t>(specs.size()), device_index, &state,
                  error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data()) : "unknown state creation failure";
        throw ExecutorException("TQEX native aggregate state creation failed: " + detail);
    }
    return state;
}

void NativeAggregateBackend::Update(tqex_aggregate_state *state, int32_t input_index,
                                    const void *data, idx_t count,
                                    const uint8_t *validity) const {
    auto update_fn = RequireFeature(update, "aggregate", "update");
    std::array<char, TQEX_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (update_fn(state, input_index, data, NumericCast<int64_t>(count), validity, error.data(),
                  error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown update failure";
        throw ExecutorException("TQEX native aggregate update failed: " + detail);
    }
}

tqex_batch_state *NativeAggregateBackend::CreateBatch(idx_t row_count) const {
    tqex_batch_state *batch = nullptr;
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (batch_create(NumericCast<int64_t>(row_count), device_index, &batch, error.data(),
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
    if (batch_add_column(batch, data, scalar_type, validity, &slot, error.data(),
                         error.size()) != 0 || slot < 0) {
        const string detail = error[0] ? string(error.data()) : "unknown batch column failure";
        throw ExecutorException("TQEX resident batch column failed: " + detail);
    }
    return slot;
}

shared_ptr<NativeGroupKeyProgram> NativeAggregateBackend::CreateGroupKey(int32_t scalar_type) const {
    auto group_key_create_fn = RequireFeature(group_key_create, "group key", "creation");
    auto group_key_destroy_fn = RequireFeature(group_key_destroy, "group key", "destruction");
    tqex_group_key_state *state = nullptr;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (group_key_create_fn(scalar_type, device_index, &state, error.data(), error.size()) != 0 ||
        !state) {
        const string detail = error[0] ? string(error.data()) : "unknown group key creation failure";
        throw ExecutorException("TQEX native group key creation failed: " + detail);
    }
    return shared_ptr<NativeGroupKeyProgram>(new NativeGroupKeyProgram(group_key_destroy_fn, state));
}

int32_t NativeAggregateBackend::EncodeGroupKeyBatch(const NativeGroupKeyProgram &program,
                                                    tqex_batch_state *batch,
                                                    int32_t key_slot) const {
    auto group_key_encode_batch_fn =
        RequireFeature(group_key_encode_batch, "group key", "encoding");
    int32_t output_slot = -1;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (group_key_encode_batch_fn(program.state, batch, key_slot, &output_slot, error.data(),
                                  error.size()) != 0 || output_slot < 0) {
        const string detail = error[0] ? string(error.data()) : "unknown group key encoding failure";
        throw ExecutorException("TQEX native group key encoding failed: " + detail);
    }
    return output_slot;
}

int64_t NativeAggregateBackend::ActiveGroupCount(const NativeGroupKeyProgram &program) const {
    auto group_key_active_group_count_fn = RequireFeature(group_key_active_group_count, "group key",
                                                          "active group count");
    return group_key_active_group_count_fn(program.state);
}

int64_t NativeAggregateBackend::NullGroupId(const NativeGroupKeyProgram &program) const {
    auto group_key_null_group_id_fn =
        RequireFeature(group_key_null_group_id, "group key", "null group id");
    return group_key_null_group_id_fn(program.state);
}

vector<int64_t> NativeAggregateBackend::SelectGroupKeyTopN(
    const NativeGroupKeyProgram &program, bool descending, bool nulls_first,
    int64_t limit, int64_t offset) const {
    auto active_count_fn = RequireFeature(group_key_active_group_count, "group key",
                                          "Top-N group selection");
    auto select_fn = RequireFeature(group_key_select_topn, "group key",
                                    "Top-N group selection");
    if (limit < 0 || offset < 0) {
        throw ExecutorException(
            "TQEX group key Top-N selection failed: limit and offset must be non-negative");
    }
    if (limit > std::numeric_limits<int64_t>::max() - offset) {
        throw ExecutorException(
            "TQEX group key Top-N selection failed: limit plus offset exceeds the C API range");
    }
    const auto active_group_count = active_count_fn(program.state);
    if (active_group_count < 0 || offset > active_group_count) {
        throw ExecutorException(
            "TQEX group key Top-N selection failed: offset is past the active group range");
    }
    const auto expected_count =
        std::min<int64_t>(limit, active_group_count - offset);
    vector<int64_t> group_ids(NumericCast<size_t>(expected_count));
    if (expected_count == 0) {
        return group_ids;
    }

    tqex_group_key_topn_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    spec.limit = limit;
    spec.offset = offset;
    int64_t written = -1;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (select_fn(program.state, &spec, group_ids.data(), expected_count, &written,
                  error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown group key Top-N selection failure";
        throw ExecutorException("TQEX group key Top-N selection failed: " + detail);
    }
    if (written != expected_count) {
        throw ExecutorException(
            "TQEX group key Top-N selection failed: backend returned an incomplete selection");
    }
    for (auto group_id : group_ids) {
        if (group_id < 0 || group_id >= active_group_count) {
            throw ExecutorException(
                "TQEX group key Top-N selection failed: backend returned an out-of-range dense id");
        }
    }
    return group_ids;
}

vector<int64_t> NativeAggregateBackend::ExportDenseKeys(const NativeGroupKeyProgram &program,
                                                        int64_t start_index,
                                                        int64_t keys_out_capacity) const {
    auto group_key_active_group_count_fn = RequireFeature(group_key_active_group_count, "group key",
                                                          "dense key export");
    auto group_key_export_dense_keys_fn = RequireFeature(group_key_export_dense_keys, "group key",
                                                         "dense key export");
    if (start_index < 0) {
        throw ExecutorException(
            "TQEX native group key export failed: start_index must be non-negative");
    }
    if (keys_out_capacity < 0) {
        throw ExecutorException(
            "TQEX native group key export failed: keys_out_capacity must be non-negative");
    }
    const auto group_count = group_key_active_group_count_fn(program.state);
    if (start_index > group_count) {
        throw ExecutorException(
            "TQEX native group key export failed: start_index is past the dense key range");
    }
    const auto write_count = std::min<int64_t>(group_count - start_index, keys_out_capacity);
    vector<int64_t> keys(NumericCast<size_t>(write_count));
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    int64_t keys_written = 0;
    if (group_key_export_dense_keys_fn(program.state, start_index,
                                       keys.empty() ? nullptr : keys.data(), write_count,
                                       &keys_written, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown group key export failure";
        throw ExecutorException("TQEX native group key export failed: " + detail);
    }
    keys.resize(NumericCast<size_t>(keys_written));
    return keys;
}

NativeDenseStringKeys NativeAggregateBackend::ExportDenseStringKeys(
    const NativeGroupKeyProgram &program, int64_t start_index, int64_t key_count) const {
    auto group_key_active_group_count_fn = RequireFeature(
        group_key_active_group_count, "group key", "dense string export");
    auto group_key_null_group_id_fn = RequireFeature(
        group_key_null_group_id, "group key", "dense string export");
    auto group_key_export_dense_strings_fn = RequireFeature(
        group_key_export_dense_strings, "group key", "dense string export");
    if (start_index < 0) {
        throw ExecutorException(
            "TQEX native group key string export failed: start_index must be non-negative");
    }
    if (key_count < 0) {
        throw ExecutorException(
            "TQEX native group key string export failed: key_count must be non-negative");
    }

    const auto group_count = group_key_active_group_count_fn(program.state);
    if (start_index > group_count) {
        throw ExecutorException(
            "TQEX native group key string export failed: start_index is past the dense key range");
    }
    if (key_count > group_count - start_index) {
        throw ExecutorException(
            "TQEX native group key string export failed: requested keys exceed the dense key range");
    }

    NativeDenseStringKeys result;
    result.null_group_id = group_key_null_group_id_fn(program.state);
    if (key_count == 0) {
        return result;
    }
    if (NumericCast<uint64_t>(key_count) >= NumericCast<uint64_t>(result.offsets.max_size())) {
        throw ExecutorException(
            "TQEX native group key string export failed: requested key count exceeds host capacity");
    }
    result.offsets.reserve(NumericCast<size_t>(key_count + 1));

    constexpr int64_t OFFSET_CHUNK_STRING_COUNT = 1024;
    constexpr int64_t INITIAL_BYTE_CHUNK_CAPACITY = 64 * 1024;
    constexpr int64_t MAX_BYTE_CHUNK_CAPACITY = 64 * 1024 * 1024;
    int64_t current_index = start_index;
    const auto end_index = start_index + key_count;

    while (current_index < end_index) {
        const auto string_capacity =
            std::min<int64_t>(end_index - current_index, OFFSET_CHUNK_STRING_COUNT);
        vector<int64_t> offsets(NumericCast<size_t>(string_capacity + 1));
        int64_t byte_capacity = INITIAL_BYTE_CHUNK_CAPACITY;

        while (true) {
            vector<uint8_t> bytes(NumericCast<size_t>(byte_capacity));
            int64_t offsets_written = 0;
            int64_t bytes_written = 0;
            int64_t null_group_id = -1;
            std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
            if (group_key_export_dense_strings_fn(
                    program.state, current_index, offsets.data(),
                    NumericCast<int64_t>(offsets.size()), bytes.data(), byte_capacity,
                    &offsets_written, &bytes_written, &null_group_id, error.data(),
                    error.size()) != 0) {
                const string detail = error[0] ? string(error.data())
                                               : "unknown group key string export failure";
                throw ExecutorException("TQEX native group key string export failed: " + detail);
            }
            if (null_group_id != result.null_group_id) {
                throw ExecutorException(
                    "TQEX native group key string export failed: inconsistent null group id");
            }
            if (offsets_written < 1 ||
                offsets_written > NumericCast<int64_t>(offsets.size())) {
                throw ExecutorException(
                    "TQEX native group key string export failed: invalid offset count");
            }
            if (bytes_written < 0 || bytes_written > byte_capacity) {
                throw ExecutorException(
                    "TQEX native group key string export failed: invalid byte count");
            }
            if (offsets[0] != 0 || offsets[NumericCast<size_t>(offsets_written - 1)] !=
                                           bytes_written) {
                throw ExecutorException(
                    "TQEX native group key string export failed: offsets do not span bytes");
            }
            for (int64_t offset_index = 1; offset_index < offsets_written; ++offset_index) {
                if (offsets[NumericCast<size_t>(offset_index)] <
                        offsets[NumericCast<size_t>(offset_index - 1)] ||
                    offsets[NumericCast<size_t>(offset_index)] > bytes_written) {
                    throw ExecutorException(
                        "TQEX native group key string export failed: invalid string offsets");
                }
            }

            const auto strings_written = offsets_written - 1;
            if (strings_written > string_capacity) {
                throw ExecutorException(
                    "TQEX native group key string export failed: string count exceeds capacity");
            }
            if (strings_written == 0) {
                if (byte_capacity >= MAX_BYTE_CHUNK_CAPACITY) {
                    throw ExecutorException(
                        "TQEX native group key string export failed: one string exceeds the "
                        "64 MiB export chunk limit");
                }
                byte_capacity = std::min<int64_t>(byte_capacity * 2,
                                                  MAX_BYTE_CHUNK_CAPACITY);
                continue;
            }

            const auto byte_base = NumericCast<int64_t>(result.bytes.size());
            if (bytes_written >
                COMPOSITE_STRING_MAX_BYTES - byte_base) {
                throw ExecutorException(
                    "TQEX native group key string export failed: selected range exceeds the 64 MiB export limit");
            }
            if (bytes_written > NumericCast<int64_t>(result.bytes.max_size() - result.bytes.size())) {
                throw ExecutorException(
                    "TQEX native group key string export failed: packed bytes exceed host capacity");
            }
            result.bytes.insert(result.bytes.end(), bytes.begin(),
                                bytes.begin() + NumericCast<size_t>(bytes_written));
            for (int64_t offset_index = 1; offset_index < offsets_written; ++offset_index) {
                if (offsets[NumericCast<size_t>(offset_index)] >
                    std::numeric_limits<int64_t>::max() - byte_base) {
                    throw ExecutorException(
                        "TQEX native group key string export failed: packed offset overflow");
                }
                result.offsets.push_back(
                    byte_base + offsets[NumericCast<size_t>(offset_index)]);
            }
            current_index += strings_written;
            break;
        }
    }
    if (result.offsets.size() != NumericCast<size_t>(key_count + 1) ||
        result.offsets.back() != NumericCast<int64_t>(result.bytes.size())) {
        throw ExecutorException(
            "TQEX native group key string export failed: packed result is incomplete");
    }
    return result;
}

shared_ptr<NativeCompositeGroupKeyProgram> NativeAggregateBackend::CreateCompositeGroupKey(
    const vector<int32_t> &scalar_types) const {
    auto create_fn = RequireFeature(composite_group_key_create, "composite group key",
                                    "creation");
    auto destroy_fn = RequireFeature(composite_group_key_destroy, "composite group key",
                                     "destruction");
    if (scalar_types.empty()) {
        throw ExecutorException(
            "TQEX native composite group key creation failed: at least one component is required");
    }
    if (scalar_types.size() > TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS) {
        throw ExecutorException(
            "TQEX native composite group key creation failed: component count exceeds the C API limit");
    }
    for (auto scalar_type : scalar_types) {
        if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
            scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 &&
            scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
            throw ExecutorException(
                "TQEX native composite group key creation failed: unsupported component scalar type");
        }
    }

    tqex_composite_group_key_state *state = nullptr;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    const auto component_count = NumericCast<int32_t>(scalar_types.size());
    if (create_fn(scalar_types.data(), component_count, device_index, &state, error.data(),
                  error.size()) != 0 || !state) {
        const string detail =
            error[0] ? string(error.data()) : "unknown composite group key creation failure";
        throw ExecutorException("TQEX native composite group key creation failed: " + detail);
    }
    return shared_ptr<NativeCompositeGroupKeyProgram>(
        new NativeCompositeGroupKeyProgram(destroy_fn, state, scalar_types));
}

int32_t NativeAggregateBackend::EncodeCompositeGroupKeyBatch(
    const NativeCompositeGroupKeyProgram &program, tqex_batch_state *batch,
    const vector<int32_t> &key_slots) const {
    auto encode_fn = RequireFeature(composite_group_key_encode_batch,
                                    "composite group key", "encoding");
    if (!batch) {
        throw ExecutorException(
            "TQEX native composite group key encoding failed: batch must not be null");
    }
    if (key_slots.size() != program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX native composite group key encoding failed: key slot arity differs from component count");
    }
    for (auto key_slot : key_slots) {
        if (key_slot < 0) {
            throw ExecutorException(
                "TQEX native composite group key encoding failed: key slots must be non-negative");
        }
    }

    int32_t output_slot = -1;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (encode_fn(program.state, batch, key_slots.data(),
                  NumericCast<int32_t>(key_slots.size()), &output_slot, error.data(),
                  error.size()) != 0 || output_slot < 0) {
        const string detail =
            error[0] ? string(error.data()) : "unknown composite group key encoding failure";
        throw ExecutorException("TQEX native composite group key encoding failed: " + detail);
    }
    return output_slot;
}

int64_t NativeAggregateBackend::ActiveGroupCount(
    const NativeCompositeGroupKeyProgram &program) const {
    auto active_count_fn = RequireFeature(composite_group_key_active_group_count,
                                          "composite group key", "active group count");
    const auto group_count = active_count_fn(program.state);
    if (group_count < 0) {
        throw ExecutorException(
            "TQEX native composite group key count failed: backend returned a negative count");
    }
    return group_count;
}

NativeDenseCompositeComponent NativeAggregateBackend::ExportDenseCompositeComponent(
    const NativeCompositeGroupKeyProgram &program, int32_t component_index,
    int64_t start_index, int64_t key_count) const {
    auto export_fn = RequireFeature(composite_group_key_export_dense_component,
                                    "composite group key", "dense component export");
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX native composite group key export failed: component index is out of range");
    }
    const auto scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    if (scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
        throw ExecutorException(
            "TQEX native composite group key export failed: VARCHAR component requires string export");
    }
    if (start_index < 0) {
        throw ExecutorException(
            "TQEX native composite group key export failed: start_index must be non-negative");
    }
    if (key_count < 0) {
        throw ExecutorException(
            "TQEX native composite group key export failed: key_count must be non-negative");
    }
    const auto group_count = ActiveGroupCount(program);
    if (start_index > group_count || key_count > group_count - start_index) {
        throw ExecutorException(
            "TQEX native composite group key export failed: requested keys exceed the dense key range");
    }

    NativeDenseCompositeComponent result;
    result.scalar_type = scalar_type;
    result.offsets.clear();
    result.dense_ids.reserve(NumericCast<size_t>(key_count));
    for (int64_t index = 0; index < key_count; ++index) {
        result.dense_ids.push_back(start_index + index);
    }
    result.values.resize(NumericCast<size_t>(key_count));
    result.validity.resize(NumericCast<size_t>(key_count));
    if (key_count == 0) {
        return result;
    }

    int64_t written = -1;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (export_fn(program.state, component_index, start_index, result.values.data(),
                  result.validity.data(), key_count, &written, error.data(),
                  error.size()) != 0) {
        const string detail =
            error[0] ? string(error.data()) : "unknown composite group key export failure";
        throw ExecutorException("TQEX native composite group key export failed: " + detail);
    }
    if (written != key_count) {
        throw ExecutorException(
            "TQEX native composite group key export failed: backend returned an incomplete component");
    }
    for (int64_t index = 0; index < key_count; ++index) {
        const auto output_index = NumericCast<size_t>(index);
        const auto is_valid = result.validity[output_index] != 0;
        if (!is_valid && result.values[output_index] != 0) {
            throw ExecutorException(
                "TQEX native composite group key export failed: NULL component is not canonicalized");
        }
        result.validity[output_index] = is_valid ? 1 : 0;
    }
    return result;
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportDenseCompositeStringComponent(
    const NativeCompositeGroupKeyProgram &program, int32_t component_index,
    int64_t start_index, int64_t key_count) const {
    auto export_fn = RequireFeature(
        composite_group_key_export_dense_string_component,
        "composite group key", "dense VARCHAR component export");
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: component index is out of range");
    }
    const auto scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: component is not VARCHAR");
    }
    if (start_index < 0 || key_count < 0) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: start and count must be non-negative");
    }
    const auto group_count = ActiveGroupCount(program);
    if (start_index > group_count || key_count > group_count - start_index) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: requested keys exceed the dense key range");
    }

    NativeDenseCompositeComponent result;
    result.scalar_type = scalar_type;
    result.values.clear();
    if (NumericCast<uint64_t>(key_count) >=
        NumericCast<uint64_t>(result.offsets.max_size())) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: requested key count exceeds host capacity");
    }
    result.offsets.reserve(NumericCast<size_t>(key_count + 1));
    result.validity.reserve(NumericCast<size_t>(key_count));
    result.dense_ids.reserve(NumericCast<size_t>(key_count));
    for (int64_t index = 0; index < key_count; ++index) {
        result.dense_ids.push_back(start_index + index);
    }
    if (key_count == 0) {
        return result;
    }

    int64_t current_index = start_index;
    const auto end_index = start_index + key_count;
    while (current_index < end_index) {
        const auto string_capacity = std::min<int64_t>(
            end_index - current_index, COMPOSITE_STRING_OFFSET_CHUNK);
        vector<int64_t> offsets(NumericCast<size_t>(string_capacity + 1));
        vector<uint8_t> validity(NumericCast<size_t>(string_capacity));
        int64_t byte_capacity = COMPOSITE_STRING_INITIAL_BYTES;

        while (true) {
            vector<uint8_t> bytes(NumericCast<size_t>(byte_capacity));
            int64_t offsets_written = 0;
            int64_t bytes_written = 0;
            std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
            if (export_fn(
                    program.state, component_index, current_index,
                    offsets.data(), NumericCast<int64_t>(offsets.size()),
                    bytes.data(), byte_capacity, validity.data(),
                    NumericCast<int64_t>(validity.size()), &offsets_written,
                    &bytes_written, error.data(), error.size()) != 0) {
                const string detail =
                    error[0] ? string(error.data())
                             : "unknown composite VARCHAR export failure";
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: " + detail);
            }
            if (offsets_written < 1 ||
                offsets_written > NumericCast<int64_t>(offsets.size())) {
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: invalid offset count");
            }
            if (bytes_written < 0 || bytes_written > byte_capacity ||
                offsets[0] != 0 ||
                offsets[NumericCast<size_t>(offsets_written - 1)] !=
                    bytes_written) {
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: invalid packed byte span");
            }
            for (int64_t offset_index = 1; offset_index < offsets_written;
                 ++offset_index) {
                if (offsets[NumericCast<size_t>(offset_index)] <
                        offsets[NumericCast<size_t>(offset_index - 1)] ||
                    offsets[NumericCast<size_t>(offset_index)] > bytes_written) {
                    throw ExecutorException(
                        "TQEX native composite VARCHAR export failed: invalid string offsets");
                }
            }

            const auto strings_written = offsets_written - 1;
            if (strings_written > string_capacity) {
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: string count exceeds capacity");
            }
            if (strings_written == 0) {
                if (byte_capacity >= COMPOSITE_STRING_MAX_BYTES) {
                    throw ExecutorException(
                        "TQEX native composite VARCHAR export failed: one string exceeds the 64 MiB export limit");
                }
                byte_capacity = std::min<int64_t>(
                    byte_capacity * 2, COMPOSITE_STRING_MAX_BYTES);
                continue;
            }

            const auto byte_base =
                NumericCast<int64_t>(result.bytes.size());
            if (bytes_written >
                COMPOSITE_STRING_MAX_BYTES - byte_base) {
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: selected range exceeds the 64 MiB export limit");
            }
            if (NumericCast<size_t>(bytes_written) >
                result.bytes.max_size() - result.bytes.size()) {
                throw ExecutorException(
                    "TQEX native composite VARCHAR export failed: packed bytes exceed host capacity");
            }
            result.bytes.insert(
                result.bytes.end(), bytes.begin(),
                bytes.begin() + NumericCast<size_t>(bytes_written));
            for (int64_t string_index = 0;
                 string_index < strings_written; ++string_index) {
                const auto output_validity =
                    validity[NumericCast<size_t>(string_index)] != 0;
                const auto string_begin =
                    offsets[NumericCast<size_t>(string_index)];
                const auto string_end =
                    offsets[NumericCast<size_t>(string_index + 1)];
                if (!output_validity && string_begin != string_end) {
                    throw ExecutorException(
                        "TQEX native composite VARCHAR export failed: NULL payload is not canonical empty");
                }
                result.validity.push_back(output_validity ? 1 : 0);
            }
            for (int64_t offset_index = 1; offset_index < offsets_written;
                 ++offset_index) {
                const auto offset =
                    offsets[NumericCast<size_t>(offset_index)];
                if (offset > std::numeric_limits<int64_t>::max() - byte_base) {
                    throw ExecutorException(
                        "TQEX native composite VARCHAR export failed: packed offset overflow");
                }
                result.offsets.push_back(byte_base + offset);
            }
            current_index += strings_written;
            break;
        }
    }
    if (result.offsets.size() != NumericCast<size_t>(key_count + 1) ||
        result.validity.size() != NumericCast<size_t>(key_count) ||
        result.offsets.back() != NumericCast<int64_t>(result.bytes.size())) {
        throw ExecutorException(
            "TQEX native composite VARCHAR export failed: packed result is incomplete");
    }
    return result;
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportSelectedDenseCompositeComponent(
    const NativeCompositeGroupKeyProgram &program, int32_t component_index,
    const vector<int64_t> &selected_dense_ids) const {
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX native selected composite export failed: component index is out of range");
    }
    if (selected_dense_ids.size() >
        NumericCast<size_t>(COMPOSITE_SELECTED_EXPORT_LIMIT)) {
        throw ExecutorException(
            "TQEX native selected composite export failed: selected window exceeds 4096 keys");
    }
    const auto active_group_count = ActiveGroupCount(program);
    vector<pair<int64_t, size_t>> requests;
    requests.reserve(selected_dense_ids.size());
    for (size_t output_index = 0; output_index < selected_dense_ids.size();
         ++output_index) {
        const auto dense_id = selected_dense_ids[output_index];
        if (dense_id < 0 || dense_id >= active_group_count) {
            throw ExecutorException(
                "TQEX native selected composite export failed: dense id is out of range");
        }
        requests.emplace_back(dense_id, output_index);
    }
    std::sort(requests.begin(), requests.end());
    for (size_t index = 1; index < requests.size(); ++index) {
        if (requests[index - 1].first == requests[index].first) {
            throw ExecutorException(
                "TQEX native selected composite export failed: duplicate dense id");
        }
    }

    NativeDenseCompositeComponent result;
    result.scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    result.dense_ids = selected_dense_ids;
    result.validity.resize(selected_dense_ids.size());
    const auto is_string =
        result.scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING;
    vector<vector<uint8_t>> selected_bytes;
    int64_t selected_string_byte_count = 0;
    if (is_string) {
        selected_bytes.resize(selected_dense_ids.size());
    } else {
        result.offsets.clear();
        result.values.resize(selected_dense_ids.size());
    }
    if (requests.empty()) {
        return result;
    }

    size_t request_index = 0;
    while (request_index < requests.size()) {
        const auto range_begin = request_index++;
        while (request_index < requests.size() &&
               requests[request_index].first -
                       requests[request_index - 1].first ==
                   1) {
            ++request_index;
        }
        const auto range_start = requests[range_begin].first;
        const auto range_count = request_index - range_begin;
        auto exported =
            is_string
                ? ExportDenseCompositeStringComponent(
                      program, component_index, range_start,
                      NumericCast<int64_t>(range_count))
                : ExportDenseCompositeComponent(
                      program, component_index, range_start,
                      NumericCast<int64_t>(range_count));
        if (exported.validity.size() != range_count ||
            exported.dense_ids.size() != range_count) {
            throw ExecutorException(
                "TQEX native selected composite export failed: range export is incomplete");
        }
        if (is_string &&
            (exported.offsets.size() != range_count + 1 ||
             exported.offsets.back() !=
                 NumericCast<int64_t>(exported.bytes.size()))) {
            throw ExecutorException(
                "TQEX native selected composite export failed: VARCHAR range is incomplete");
        }
        if (is_string) {
            const auto range_bytes =
                NumericCast<int64_t>(exported.bytes.size());
            if (range_bytes >
                COMPOSITE_STRING_MAX_BYTES - selected_string_byte_count) {
                throw ExecutorException(
                    "TQEX native selected composite export failed: selected VARCHAR window exceeds the 64 MiB export limit");
            }
            selected_string_byte_count += range_bytes;
        }
        if (!is_string && exported.values.size() != range_count) {
            throw ExecutorException(
                "TQEX native selected composite export failed: numeric range is incomplete");
        }
        for (size_t index = range_begin; index < request_index; ++index) {
            const auto key_index = NumericCast<size_t>(
                requests[index].first - range_start);
            const auto output_index = requests[index].second;
            result.validity[output_index] = exported.validity[key_index];
            if (is_string) {
                const auto begin = NumericCast<size_t>(
                    exported.offsets[key_index]);
                const auto end = NumericCast<size_t>(
                    exported.offsets[key_index + 1]);
                selected_bytes[output_index].assign(
                    exported.bytes.begin() + begin,
                    exported.bytes.begin() + end);
            } else {
                result.values[output_index] = exported.values[key_index];
            }
        }
    }

    if (is_string) {
        int64_t byte_count = 0;
        for (size_t output_index = 0;
             output_index < selected_bytes.size(); ++output_index) {
            const auto string_size = selected_bytes[output_index].size();
            if (NumericCast<uint64_t>(string_size) >
                NumericCast<uint64_t>(std::numeric_limits<int64_t>::max() -
                                      byte_count)) {
                throw ExecutorException(
                    "TQEX native selected composite export failed: packed byte count overflow");
            }
            if (string_size >
                result.bytes.max_size() - result.bytes.size()) {
                throw ExecutorException(
                    "TQEX native selected composite export failed: packed bytes exceed host capacity");
            }
            result.bytes.insert(result.bytes.end(),
                                selected_bytes[output_index].begin(),
                                selected_bytes[output_index].end());
            byte_count += NumericCast<int64_t>(string_size);
            result.offsets.push_back(byte_count);
        }
        if (result.offsets.size() != selected_dense_ids.size() + 1 ||
            result.offsets.back() !=
                NumericCast<int64_t>(result.bytes.size())) {
            throw ExecutorException(
                "TQEX native selected composite export failed: packed VARCHAR result is incomplete");
        }
    }
    return result;
}

int32_t NativeAggregateBackend::AddBatchStringColumn(
    tqex_batch_state *batch, const int64_t *offsets, const uint8_t *bytes,
    int64_t byte_length, const uint8_t *validity, const int32_t *dictionary_codes) const {
    auto batch_add_string_column_fn = RequireFeature(
        batch_add_string_column, "string batch columns", "insertion");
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

void NativeAggregateBackend::UpdateFromBatch(tqex_aggregate_state *state,
                                             int32_t input_index,
                                             const tqex_batch_state *batch,
                                             int32_t column_slot) const {
    auto update_batch_fn = RequireFeature(update_batch, "aggregate", "resident update");
    std::array<char, TQEX_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (update_batch_fn(state, input_index, batch, column_slot, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown resident update failure";
        throw ExecutorException("TQEX resident aggregate update failed: " + detail);
    }
}

shared_ptr<NativeGroupedAggregateProgram> NativeAggregateBackend::CreateGroupedAggregate(
    const vector<tqex_grouped_aggregate_spec> &specs, int64_t group_count,
    int32_t group_id_scalar_type) const {
    auto grouped_create_fn = RequireFeature(grouped_create, "grouped aggregate", "creation");
    auto grouped_destroy_fn = RequireFeature(grouped_destroy, "grouped aggregate", "destruction");
    auto active_fn = RequireFeature(grouped_active_group_count, "grouped aggregate",
                                    "active group count");
    auto allocated_fn = RequireFeature(grouped_allocated_group_capacity,
                                       "grouped aggregate",
                                       "allocated group capacity");
    auto max_fn = RequireFeature(grouped_max_group_count, "grouped aggregate",
                                 "maximum group count");
    tqex_grouped_aggregate_state *state = nullptr;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (grouped_create_fn(specs.empty() ? nullptr : specs.data(),
                          NumericCast<int64_t>(specs.size()), group_count, group_id_scalar_type,
                          device_index, &state, error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data()) : "unknown grouped state creation failure";
        throw ExecutorException("TQEX native grouped aggregate state creation failed: " + detail);
    }
    const auto active = active_fn(state);
    const auto allocated = allocated_fn(state);
    const auto maximum = max_fn(state);
    if (active != group_count || allocated != group_count ||
        maximum != group_count) {
        grouped_destroy_fn(state);
        throw ExecutorException(
            "TQEX native grouped aggregate state creation failed: backend returned inconsistent legacy capacities");
    }
    return shared_ptr<NativeGroupedAggregateProgram>(
        new NativeGroupedAggregateProgram(grouped_destroy_fn, state,
                                          NumericCast<int64_t>(specs.size()),
                                          specs,
                                          maximum, active, allocated));
}

shared_ptr<NativeGroupedAggregateProgram>
NativeAggregateBackend::CreateGroupedBounded(
    const vector<tqex_grouped_aggregate_spec> &specs,
    int64_t initial_group_capacity, int64_t max_group_count,
    int32_t group_id_scalar_type) const {
    auto create_fn = RequireFeature(grouped_create_bounded, "grouped aggregate",
                                    "bounded creation");
    auto destroy_fn = RequireFeature(grouped_destroy, "grouped aggregate",
                                     "destruction");
    auto active_fn = RequireFeature(grouped_active_group_count, "grouped aggregate",
                                    "active group count");
    auto allocated_fn = RequireFeature(grouped_allocated_group_capacity,
                                       "grouped aggregate",
                                       "allocated group capacity");
    auto max_fn = RequireFeature(grouped_max_group_count, "grouped aggregate",
                                 "maximum group count");
    if (initial_group_capacity < 0 || max_group_count < 0 ||
        initial_group_capacity > max_group_count) {
        throw ExecutorException(
            "TQEX bounded grouped creation failed: initial capacity and maximum are invalid");
    }

    tqex_grouped_aggregate_state *state = nullptr;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(specs.empty() ? nullptr : specs.data(),
                  NumericCast<int64_t>(specs.size()), initial_group_capacity,
                  max_group_count, group_id_scalar_type, device_index, &state,
                  error.data(), error.size()) != 0 || !state) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded grouped state creation failure";
        throw ExecutorException(
            "TQEX bounded grouped aggregate state creation failed: " + detail);
    }
    const auto active = active_fn(state);
    const auto allocated = allocated_fn(state);
    const auto maximum = max_fn(state);
    if (active != 0 || allocated != initial_group_capacity ||
        maximum != max_group_count) {
        destroy_fn(state);
        throw ExecutorException(
            "TQEX bounded grouped creation failed: backend returned inconsistent capacities");
    }
    return shared_ptr<NativeGroupedAggregateProgram>(
        new NativeGroupedAggregateProgram(
            destroy_fn, state, NumericCast<int64_t>(specs.size()), specs, maximum,
            active, allocated));
}

void NativeAggregateBackend::ReserveGroupedAggregate(
    NativeGroupedAggregateProgram &program, int64_t active_group_count) const {
    auto reserve_fn = RequireFeature(grouped_reserve, "grouped aggregate",
                                     "active group reserve");
    auto active_fn = RequireFeature(grouped_active_group_count, "grouped aggregate",
                                    "active group count");
    auto allocated_fn = RequireFeature(grouped_allocated_group_capacity,
                                       "grouped aggregate",
                                       "allocated group capacity");
    auto max_fn = RequireFeature(grouped_max_group_count, "grouped aggregate",
                                 "maximum group count");
    if (active_group_count < program.active_group_count ||
        active_group_count > program.max_group_count) {
        throw ExecutorException(
            "TQEX grouped reserve failed: active group count is out of range");
    }
    const auto previous_allocated = program.allocated_group_capacity;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (reserve_fn(program.state, active_group_count, error.data(),
                   error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown grouped reserve failure";
        throw ExecutorException("TQEX grouped reserve failed: " + detail);
    }
    const auto actual_active = active_fn(program.state);
    const auto actual_allocated = allocated_fn(program.state);
    const auto actual_maximum = max_fn(program.state);
    if (actual_active != active_group_count ||
        actual_allocated < actual_active ||
        actual_allocated < previous_allocated ||
        actual_allocated > program.max_group_count ||
        actual_maximum != program.max_group_count) {
        throw ExecutorException(
            "TQEX grouped reserve failed: backend returned inconsistent capacities");
    }
    program.active_group_count = actual_active;
    program.allocated_group_capacity = actual_allocated;
}

void NativeAggregateBackend::UpdateGroupedFromBatch(NativeGroupedAggregateProgram &program,
                                                    int32_t input_index,
                                                    const tqex_batch_state *batch,
                                                    int32_t group_id_slot,
                                                    int32_t data_slot) const {
    auto grouped_update_batch_fn =
        RequireFeature(grouped_update_batch, "grouped aggregate", "resident update");
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (grouped_update_batch_fn(program.state, input_index, batch, group_id_slot, data_slot,
                                error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown grouped resident update failure";
        throw ExecutorException("TQEX native grouped aggregate update failed: " + detail);
    }
    auto active_fn = RequireFeature(grouped_active_group_count, "grouped aggregate",
                                    "active group count");
    auto allocated_fn = RequireFeature(grouped_allocated_group_capacity,
                                       "grouped aggregate",
                                       "allocated group capacity");
    auto max_fn = RequireFeature(grouped_max_group_count, "grouped aggregate",
                                 "maximum group count");
    const auto actual_active = active_fn(program.state);
    const auto actual_allocated = allocated_fn(program.state);
    const auto actual_maximum = max_fn(program.state);
    if (actual_active < program.active_group_count ||
        actual_active > program.max_group_count ||
        actual_allocated < program.allocated_group_capacity ||
        actual_allocated < actual_active ||
        actual_allocated > program.max_group_count ||
        actual_maximum != program.max_group_count) {
        throw ExecutorException(
            "TQEX native grouped aggregate update failed: backend returned inconsistent capacities");
    }
    program.active_group_count = actual_active;
    program.allocated_group_capacity = actual_allocated;
}

vector<tqex_grouped_aggregate_result> NativeAggregateBackend::FinalizeGrouped(
    const NativeGroupedAggregateProgram &program, idx_t result_count) const {
    auto grouped_finalize_fn = RequireFeature(grouped_finalize, "grouped aggregate", "finalize");
    const auto signed_result_count = NumericCast<int64_t>(result_count);
    if (program.spec_count <= 0 ||
        signed_result_count % program.spec_count != 0 ||
        signed_result_count / program.spec_count > program.active_group_count) {
        throw ExecutorException(
            "TQEX native grouped aggregate finalize failed: result count exceeds logical active groups");
    }
    vector<tqex_grouped_aggregate_result> results(result_count);
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (grouped_finalize_fn(program.state, results.data(), NumericCast<int64_t>(result_count),
                            error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown grouped finalize failure";
        throw ExecutorException("TQEX native grouped aggregate finalize failed: " + detail);
    }
    for (auto &result : results) {
        if (result.status != 0) {
            const string detail = result.error[0] ? string(result.error)
                                                  : "unknown grouped aggregate result failure";
            throw ExecutorException("TQEX native grouped aggregate result failed: " + detail);
        }
    }
    return results;
}

vector<int64_t> NativeAggregateBackend::SelectGroupedTopN(
    const NativeGroupedAggregateProgram &program, int32_t aggregate_index,
    bool descending, bool nulls_first, int64_t active_group_count,
    int64_t limit, int64_t offset) const {
    auto select_fn = RequireFeature(grouped_select_topn, "grouped aggregate",
                                    "Top-N group selection");
    if (aggregate_index < 0 || aggregate_index >= program.spec_count) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: aggregate index is out of range");
    }
    if (active_group_count < 0 ||
        active_group_count > program.active_group_count) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: active group count is out of range");
    }
    if (limit < 0 || offset < 0) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: limit and offset must be non-negative");
    }
    if (offset > active_group_count) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: offset is past the active group prefix");
    }
    if (limit > std::numeric_limits<int64_t>::max() - offset) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: limit plus offset exceeds the C API range");
    }

    const auto available_count = active_group_count - offset;
    const auto expected_count = std::min<int64_t>(limit, available_count);
    vector<int64_t> group_ids(NumericCast<size_t>(expected_count));
    if (expected_count == 0) {
        return group_ids;
    }

    tqex_grouped_topn_spec spec {};
    spec.aggregate_index = aggregate_index;
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    spec.active_group_count = active_group_count;
    spec.limit = limit;
    spec.offset = offset;
    int64_t written = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (select_fn(program.state, &spec, group_ids.data(), expected_count,
                  &written, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown grouped Top-N selection failure";
        throw ExecutorException("TQEX grouped Top-N selection failed: " + detail);
    }
    if (written != expected_count) {
        throw ExecutorException(
            "TQEX grouped Top-N selection failed: backend returned an incomplete selection");
    }
    for (auto group_id : group_ids) {
        if (group_id < 0 || group_id >= active_group_count) {
            throw ExecutorException(
                "TQEX grouped Top-N selection failed: backend returned an out-of-range group id");
        }
    }
    return group_ids;
}

vector<int64_t> NativeAggregateBackend::SelectGroupedFilteredTopN(
    const NativeGroupedAggregateProgram &program,
    int32_t having_count_aggregate_index,
    int32_t order_avg_aggregate_index, bool descending, bool nulls_first,
    int64_t having_count_greater_than, int64_t active_group_count,
    int64_t limit, int64_t offset) const {
    constexpr int64_t kFilteredTopNMaxOutputRows = 4096;
    auto select_fn = RequireFeature(grouped_select_filtered_topn,
                                    "grouped aggregate",
                                    "filtered Top-N group selection");
    if (having_count_aggregate_index < 0 ||
        having_count_aggregate_index >= program.spec_count ||
        order_avg_aggregate_index < 0 ||
        order_avg_aggregate_index >= program.spec_count) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: aggregate index is out of range");
    }
    const auto &having_spec =
        program.specs[NumericCast<size_t>(having_count_aggregate_index)];
    const auto &order_spec =
        program.specs[NumericCast<size_t>(order_avg_aggregate_index)];
    if (having_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        order_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
        order_spec.scalar_type != TQEX_GROUPED_AGGREGATE_SCALAR_INT64) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: expected COUNT_STAR HAVING and AVG(INT64) ordering");
    }
    if (active_group_count < 0 ||
        active_group_count > program.active_group_count) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: active group count is out of range");
    }
    if (limit < 0 || limit > kFilteredTopNMaxOutputRows || offset < 0) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: limit/offset exceeds the bounded output contract");
    }
    if (limit > std::numeric_limits<int64_t>::max() - offset) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: limit plus offset exceeds the C API range");
    }

    const auto expected_capacity = std::min(limit, active_group_count);
    vector<int64_t> group_ids(NumericCast<size_t>(expected_capacity));
    tqex_grouped_filtered_topn_spec spec {};
    spec.having_count_aggregate_index = having_count_aggregate_index;
    spec.order_avg_aggregate_index = order_avg_aggregate_index;
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    spec.having_count_greater_than = having_count_greater_than;
    spec.active_group_count = active_group_count;
    spec.limit = limit;
    spec.offset = offset;
    int64_t written = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (select_fn(program.state, &spec,
                  group_ids.empty() ? nullptr : group_ids.data(),
                  expected_capacity, &written, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped filtered Top-N failure";
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: " + detail);
    }
    if (written < 0 || written > expected_capacity ||
        (offset >= active_group_count && written != 0)) {
        throw ExecutorException(
            "TQEX grouped filtered Top-N failed: backend returned an invalid result count");
    }
    group_ids.resize(NumericCast<size_t>(written));
    auto sorted_ids = group_ids;
    std::sort(sorted_ids.begin(), sorted_ids.end());
    for (idx_t index = 0; index < sorted_ids.size(); ++index) {
        if (sorted_ids[index] < 0 ||
            sorted_ids[index] >= active_group_count) {
            throw ExecutorException(
                "TQEX grouped filtered Top-N failed: backend returned an out-of-range original group id");
        }
        if (index > 0 && sorted_ids[index - 1] == sorted_ids[index]) {
            throw ExecutorException(
                "TQEX grouped filtered Top-N failed: backend returned duplicate group ids");
        }
    }
    return group_ids;
}

vector<tqex_grouped_aggregate_result> NativeAggregateBackend::FinalizeGroupedSelected(
    const NativeGroupedAggregateProgram &program,
    const vector<int64_t> &group_ids) const {
    auto finalize_fn = RequireFeature(grouped_finalize_selected, "grouped aggregate",
                                      "selected finalize");
    const auto group_id_count = NumericCast<int64_t>(group_ids.size());
    for (auto group_id : group_ids) {
        if (group_id < 0 || group_id >= program.active_group_count) {
            throw ExecutorException(
                "TQEX grouped selected finalize failed: group id is out of range");
        }
    }
    if (group_id_count == 0) {
        return {};
    }
    if (program.spec_count <= 0 ||
        group_id_count > std::numeric_limits<int64_t>::max() / program.spec_count) {
        throw ExecutorException(
            "TQEX grouped selected finalize failed: result count exceeds the C API range");
    }
    const auto result_count = group_id_count * program.spec_count;
    vector<tqex_grouped_aggregate_result> results(
        NumericCast<size_t>(result_count));
    for (auto &result : results) {
        result.status = -1;
        result.spec_index = -1;
        result.group_index = -1;
    }

    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(program.state, group_ids.data(), group_id_count,
                    results.data(), result_count, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown grouped selected finalize failure";
        throw ExecutorException("TQEX grouped selected finalize failed: " + detail);
    }
    for (int64_t spec_index = 0; spec_index < program.spec_count; ++spec_index) {
        for (int64_t selected_index = 0; selected_index < group_id_count;
             ++selected_index) {
            const auto result_index = NumericCast<size_t>(
                spec_index * group_id_count + selected_index);
            const auto &result = results[result_index];
            if (result.status != 0) {
                const string detail = result.error[0]
                                          ? string(result.error)
                                          : "unknown grouped selected result failure";
                throw ExecutorException(
                    "TQEX grouped selected result failed: " + detail);
            }
            if (result.spec_index != spec_index ||
                result.group_index != group_ids[NumericCast<size_t>(selected_index)]) {
                throw ExecutorException(
                    "TQEX grouped selected finalize failed: backend returned an invalid result layout");
            }
        }
    }
    return results;
}

shared_ptr<NativeGroupedStringMinProgram>
NativeAggregateBackend::CreateGroupedStringMin(
    int64_t max_group_count, int64_t initial_active_group_count) const {
    auto create_fn = RequireFeature(grouped_string_min_create,
                                    "grouped string MIN", "creation");
    auto destroy_fn = RequireFeature(grouped_string_min_destroy,
                                     "grouped string MIN", "destruction");
    if (max_group_count < 0) {
        throw ExecutorException(
            "TQEX grouped string MIN creation failed: max group count must be non-negative");
    }
    if (initial_active_group_count < 0 ||
        initial_active_group_count > max_group_count) {
        throw ExecutorException(
            "TQEX grouped string MIN creation failed: initial active group count is out of range");
    }

    tqex_grouped_string_min_state *state = nullptr;
    std::array<char, TQEX_GROUPED_STRING_MIN_C_API_ERROR_CAPACITY> error {};
    if (create_fn(max_group_count, device_index, &state, error.data(),
                  error.size()) != 0 || !state) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped string MIN creation failure";
        throw ExecutorException(
            "TQEX grouped string MIN creation failed: " + detail);
    }
    auto program = shared_ptr<NativeGroupedStringMinProgram>(
        new NativeGroupedStringMinProgram(destroy_fn, state,
                                          max_group_count));
    if (initial_active_group_count > 0) {
        ReserveGroupedStringMin(*program, initial_active_group_count);
    }
    return program;
}

void NativeAggregateBackend::ReserveGroupedStringMin(
    NativeGroupedStringMinProgram &program,
    int64_t active_group_count) const {
    auto reserve_fn = RequireFeature(grouped_string_min_reserve,
                                     "grouped string MIN", "reserve");
    if (active_group_count < program.active_group_count ||
        active_group_count > program.max_group_count) {
        throw ExecutorException(
            "TQEX grouped string MIN reserve failed: active group count must be monotonic and within the configured maximum");
    }
    std::array<char, TQEX_GROUPED_STRING_MIN_C_API_ERROR_CAPACITY> error {};
    if (reserve_fn(program.state, active_group_count, error.data(),
                   error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped string MIN reserve failure";
        throw ExecutorException(
            "TQEX grouped string MIN reserve failed: " + detail);
    }
    program.active_group_count = active_group_count;
}

void NativeAggregateBackend::UpdateGroupedStringMinFromBatch(
    const NativeGroupedStringMinProgram &program,
    const tqex_batch_state *batch, int32_t group_id_slot,
    int32_t string_slot) const {
    auto update_fn = RequireFeature(grouped_string_min_update_batch,
                                    "grouped string MIN", "resident update");
    if (!batch) {
        throw ExecutorException(
            "TQEX grouped string MIN update failed: resident batch must not be null");
    }
    if (group_id_slot < 0 || string_slot < 0) {
        throw ExecutorException(
            "TQEX grouped string MIN update failed: resident slots must be non-negative");
    }
    std::array<char, TQEX_GROUPED_STRING_MIN_C_API_ERROR_CAPACITY> error {};
    if (update_fn(program.state, batch, group_id_slot, string_slot,
                  error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped string MIN update failure";
        throw ExecutorException(
            "TQEX grouped string MIN update failed: " + detail);
    }
}

NativeSelectedGroupedStrings
NativeAggregateBackend::FinalizeGroupedStringMinSelected(
    const NativeGroupedStringMinProgram &program,
    const vector<int64_t> &group_ids) const {
    auto finalize_fn = RequireFeature(grouped_string_min_finalize_selected,
                                      "grouped string MIN",
                                      "selected finalize");
    if (group_ids.size() >
        NumericCast<size_t>(GROUPED_STRING_MIN_SELECTED_EXPORT_LIMIT)) {
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: output exceeds the 4096-row safety cap");
    }
    for (auto group_id : group_ids) {
        if (group_id < 0 || group_id >= program.active_group_count) {
            throw ExecutorException(
                "TQEX grouped string MIN selected finalize failed: group id is outside the active range");
        }
    }
    auto sorted_group_ids = group_ids;
    std::sort(sorted_group_ids.begin(), sorted_group_ids.end());
    if (std::adjacent_find(sorted_group_ids.begin(), sorted_group_ids.end()) !=
        sorted_group_ids.end()) {
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: group ids must be unique");
    }

    NativeSelectedGroupedStrings result;
    result.group_ids = group_ids;
    if (group_ids.empty()) {
        return result;
    }
    const auto group_id_count = NumericCast<int64_t>(group_ids.size());
    int64_t required_bytes = -1;
    std::array<char, TQEX_GROUPED_STRING_MIN_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(program.state, group_ids.data(), group_id_count,
                    nullptr, 0, nullptr, 0, nullptr, 0,
                    &required_bytes, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped string MIN sizing failure";
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: " + detail);
    }
    if (required_bytes < 0 ||
        required_bytes > GROUPED_STRING_MIN_SELECTED_MAX_BYTES) {
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: selected byte payload exceeds the 64 MiB safety cap");
    }
    result.offsets.resize(NumericCast<size_t>(group_id_count + 1));
    result.bytes.resize(NumericCast<size_t>(required_bytes));
    result.validity.resize(NumericCast<size_t>(group_id_count));

    int64_t written = -1;
    error.fill(0);
    if (finalize_fn(program.state, group_ids.data(), group_id_count,
                    result.offsets.data(), group_id_count + 1,
                    result.bytes.empty() ? nullptr : result.bytes.data(),
                    required_bytes, result.validity.data(), group_id_count,
                    &written, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped string MIN export failure";
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: " + detail);
    }
    if (written != required_bytes || result.offsets.empty() ||
        result.offsets.front() != 0 ||
        result.offsets.back() != written) {
        throw ExecutorException(
            "TQEX grouped string MIN selected finalize failed: backend returned an incomplete packed result");
    }
    for (idx_t index = 0; index + 1 < result.offsets.size(); ++index) {
        if (result.offsets[index] < 0 ||
            result.offsets[index] > result.offsets[index + 1]) {
            throw ExecutorException(
                "TQEX grouped string MIN selected finalize failed: backend returned invalid offsets");
        }
    }
    for (auto &validity : result.validity) {
        if (validity > 1) {
            throw ExecutorException(
                "TQEX grouped string MIN selected finalize failed: backend returned invalid validity");
        }
        validity = validity ? 1 : 0;
    }
    return result;
}

shared_ptr<NativeLinearAggregateProgram> NativeAggregateBackend::CreateLinearAggregate(
    const vector<tqex_linear_aggregate_spec> &specs, int32_t scalar_type) const {
    auto linear_create_fn = RequireFeature(linear_create, "linear aggregate", "creation");
    auto linear_destroy_fn = RequireFeature(linear_destroy, "linear aggregate", "destruction");
    tqex_linear_aggregate_state *state = nullptr;
    std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (linear_create_fn(specs.empty() ? nullptr : specs.data(),
                         NumericCast<int64_t>(specs.size()), scalar_type, device_index, &state,
                         error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data()) : "unknown linear state creation failure";
        throw ExecutorException("TQEX native linear aggregate state creation failed: " + detail);
    }
    return shared_ptr<NativeLinearAggregateProgram>(
        new NativeLinearAggregateProgram(linear_destroy_fn, state));
}

shared_ptr<NativeLinearAggregateProgram> NativeAggregateBackend::CreateFilteredLinearAggregate(
    const vector<tqex_linear_aggregate_spec> &specs, int32_t scalar_type,
    int32_t compare_kind, int64_t filter_int64_value,
    double filter_double_value) const {
    auto create_fn = RequireFeature(linear_create_filtered, "filtered linear aggregate",
                                    "creation");
    auto destroy_fn = RequireFeature(linear_destroy, "filtered linear aggregate",
                                     "destruction");
    tqex_linear_aggregate_state *state = nullptr;
    std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(specs.empty() ? nullptr : specs.data(),
                  NumericCast<int64_t>(specs.size()), scalar_type, device_index,
                  compare_kind, filter_int64_value, filter_double_value, &state,
                  error.data(), error.size()) != 0 ||
        !state) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown filtered linear state creation failure";
        throw ExecutorException(
            "TQEX fused filtered linear aggregate state creation failed: " + detail);
    }
    return shared_ptr<NativeLinearAggregateProgram>(
        new NativeLinearAggregateProgram(destroy_fn, state));
}

void NativeAggregateBackend::UpdateLinearFromBatch(const NativeLinearAggregateProgram &program,
                                                   const tqex_batch_state *batch,
                                                   int32_t column_slot) const {
    auto linear_update_batch_fn =
        RequireFeature(linear_update_batch, "linear aggregate", "resident update");
    std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (linear_update_batch_fn(program.state, batch, column_slot, error.data(), error.size()) !=
        0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown linear resident update failure";
        throw ExecutorException("TQEX native linear aggregate update failed: " + detail);
    }
}

void NativeAggregateBackend::UpdateFilteredLinearFromBatch(
    const NativeLinearAggregateProgram &program, const tqex_batch_state *batch,
    int32_t column_slot) const {
    auto update_fn = RequireFeature(linear_update_batch_filtered,
                                    "filtered linear aggregate", "resident update");
    std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (update_fn(program.state, batch, column_slot, error.data(), error.size()) != 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown filtered linear resident update failure";
        throw ExecutorException(
            "TQEX fused filtered linear aggregate update failed: " + detail);
    }
}

vector<tqex_linear_aggregate_result> NativeAggregateBackend::FinalizeLinear(
    const NativeLinearAggregateProgram &program, idx_t result_count) const {
    auto linear_finalize_fn = RequireFeature(linear_finalize, "linear aggregate", "finalize");
    vector<tqex_linear_aggregate_result> results(result_count);
    std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (linear_finalize_fn(program.state, results.data(), NumericCast<int64_t>(result_count),
                           error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown linear finalize failure";
        throw ExecutorException("TQEX native linear aggregate finalize failed: " + detail);
    }
    for (auto &result : results) {
        if (result.status != 0) {
            const string detail = result.error[0] ? string(result.error)
                                                  : "unknown linear aggregate result failure";
            throw ExecutorException("TQEX native linear aggregate result failed: " + detail);
        }
    }
    return results;
}

shared_ptr<NativeDecimalAffineProductSumProgram> NativeAggregateBackend::CreateDecimalAffineProductSum(
    const tqex_decimal_affine_product_sum_spec &spec) const {
    auto decimal_affine_create_fn =
        RequireFeature(decimal_affine_create, "decimal affine product-sum", "creation");
    auto decimal_affine_destroy_fn =
        RequireFeature(decimal_affine_destroy, "decimal affine product-sum", "destruction");
    tqex_decimal_affine_product_sum_state *state = nullptr;
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_create_fn(&spec, device_index, &state, error.data(), error.size()) != 0 ||
        !state) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine state creation failure";
        throw ExecutorException("TQEX native decimal affine product-sum state creation failed: " +
                                detail);
    }
    return shared_ptr<NativeDecimalAffineProductSumProgram>(
        new NativeDecimalAffineProductSumProgram(decimal_affine_destroy_fn, state));
}

void NativeAggregateBackend::UpdateDecimalAffineProductSumFromBatch(
    const NativeDecimalAffineProductSumProgram &program, const tqex_batch_state *batch,
    int32_t lhs_slot, int32_t rhs_slot, int32_t predicate_bool_slot) const {
    auto decimal_affine_update_batch_fn = RequireFeature(decimal_affine_update_batch,
                                                         "decimal affine product-sum",
                                                         "resident update");
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_update_batch_fn(program.state, batch, lhs_slot, rhs_slot,
                                       predicate_bool_slot, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine resident update failure";
        throw ExecutorException("TQEX native decimal affine product-sum update failed: " +
                                detail);
    }
}

tqex_decimal_affine_product_sum_result NativeAggregateBackend::FinalizeDecimalAffineProductSum(
    const NativeDecimalAffineProductSumProgram &program) const {
    auto decimal_affine_finalize_fn =
        RequireFeature(decimal_affine_finalize, "decimal affine product-sum", "finalize");
    tqex_decimal_affine_product_sum_result result {};
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_finalize_fn(program.state, &result, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine finalize failure";
        throw ExecutorException("TQEX native decimal affine product-sum finalize failed: " +
                                detail);
    }
    if (result.status != 0) {
        const string detail = result.error[0] ? string(result.error)
                                              : "unknown decimal affine product-sum result failure";
        throw ExecutorException("TQEX native decimal affine product-sum result failed: " +
                                detail);
    }
    return result;
}

shared_ptr<NativeDecimalProductSumProgram> NativeAggregateBackend::CreateDecimalProductSum(
    const tqex_decimal_product_sum_spec &spec) const {
    tqex_decimal_affine_product_sum_spec affine_spec {};
    affine_spec.lhs_width = spec.lhs_width;
    affine_spec.lhs_scale = spec.lhs_scale;
    affine_spec.rhs_width = spec.rhs_width;
    affine_spec.rhs_scale = spec.rhs_scale;
    affine_spec.rhs_multiplier = 1;
    affine_spec.rhs_offset = 0;
    affine_spec.product_width = spec.product_width;
    affine_spec.product_scale = spec.product_scale;
    affine_spec.aggregate_width = spec.aggregate_width;
    affine_spec.aggregate_scale = spec.aggregate_scale;
    affine_spec.predicate_bool_slot = -1;
    auto decimal_affine_create_fn =
        RequireFeature(decimal_affine_create, "decimal affine product-sum", "creation");
    auto decimal_affine_destroy_fn =
        RequireFeature(decimal_affine_destroy, "decimal affine product-sum", "destruction");
    tqex_decimal_affine_product_sum_state *state = nullptr;
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_create_fn(&affine_spec, device_index, &state, error.data(),
                                 error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine state creation failure";
        throw ExecutorException("TQEX native decimal affine product-sum state creation failed: " +
                                detail);
    }
    return shared_ptr<NativeDecimalProductSumProgram>(
        new NativeDecimalProductSumProgram(decimal_affine_destroy_fn, state));
}

void NativeAggregateBackend::UpdateDecimalProductSumFromBatch(
    const NativeDecimalProductSumProgram &program, const tqex_batch_state *batch,
    int32_t lhs_slot, int32_t rhs_slot) const {
    UpdateDecimalProductSumFromBatch(program, batch, lhs_slot, rhs_slot, -1);
}

void NativeAggregateBackend::UpdateDecimalProductSumFromBatch(
    const NativeDecimalProductSumProgram &program, const tqex_batch_state *batch,
    int32_t lhs_slot, int32_t rhs_slot, int32_t predicate_bool_slot) const {
    auto decimal_affine_update_batch_fn = RequireFeature(decimal_affine_update_batch,
                                                         "decimal affine product-sum",
                                                         "resident update");
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_update_batch_fn(program.state, batch, lhs_slot, rhs_slot,
                                       predicate_bool_slot, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine resident update failure";
        throw ExecutorException("TQEX native decimal affine product-sum update failed: " +
                                detail);
    }
}

tqex_decimal_product_sum_result NativeAggregateBackend::FinalizeDecimalProductSum(
    const NativeDecimalProductSumProgram &program) const {
    auto decimal_affine_finalize_fn = RequireFeature(decimal_affine_finalize,
                                                     "decimal affine product-sum", "finalize");
    tqex_decimal_product_sum_result result {};
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_finalize_fn(program.state, &result, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine finalize failure";
        throw ExecutorException("TQEX native decimal affine product-sum finalize failed: " +
                                detail);
    }
    if (result.status != 0) {
        const string detail = result.error[0] ? string(result.error)
                                              : "unknown decimal affine product-sum result failure";
        throw ExecutorException("TQEX native decimal affine product-sum result failed: " +
                                detail);
    }
    return result;
}

vector<int64_t> NativeAggregateBackend::SortRowIndices(const vector<tqex_sort_key_spec> &keys,
                                                      int64_t row_count, int64_t limit,
                                                      int64_t offset) const {
    auto sort_row_indices_fn = RequireFeature(sort_row_indices, "sort", "row ordering");
    vector<int64_t> row_indices;
    const auto output_count = row_count <= 0 || offset >= row_count
                                  ? 0
                                  : (limit < 0 ? row_count - offset
                                               : std::min(limit, row_count - offset));
    row_indices.resize(NumericCast<size_t>(output_count));
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    int64_t row_indices_count = 0;
    if (sort_row_indices_fn(keys.empty() ? nullptr : keys.data(),
                            NumericCast<int64_t>(keys.size()), row_count, limit, offset,
                            device_index, row_indices.data(),
                            NumericCast<int64_t>(row_indices.size()), &row_indices_count,
                            error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown sort failure";
        throw ExecutorException("TQEX native sort failed: " + detail);
    }
    row_indices.resize(NumericCast<size_t>(row_indices_count));
    return row_indices;
}

vector<int64_t> NativeAggregateBackend::SortRowIndicesBatch(
    const tqex_batch_state *batch, const vector<tqex_sort_batch_key_spec> &keys,
    int64_t limit, int64_t offset) const {
    auto sort_row_indices_batch_fn =
        RequireFeature(sort_row_indices_batch, "sort", "resident row ordering");
    auto batch_row_count_fn = RequireFeature(batch_row_count, "batch row counts", "resident sort");
    vector<int64_t> row_indices;
    int64_t row_count = 0;
    if (batch) {
        row_count = batch_row_count_fn(batch);
    }
    const auto output_count = row_count <= 0 || offset >= row_count
                                  ? 0
                                  : (limit < 0 ? row_count - offset
                                               : std::min(limit, row_count - offset));
    row_indices.resize(NumericCast<size_t>(output_count));
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    int64_t row_indices_count = 0;
    if (sort_row_indices_batch_fn(batch, keys.empty() ? nullptr : keys.data(),
                                  NumericCast<int64_t>(keys.size()), limit, offset,
                                  row_indices.data(), NumericCast<int64_t>(row_indices.size()),
                                  &row_indices_count, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown resident sort failure";
        throw ExecutorException("TQEX native resident sort failed: " + detail);
    }
    row_indices.resize(NumericCast<size_t>(row_indices_count));
    return row_indices;
}

vector<int64_t> NativeAggregateBackend::ExportBatchSelection(
    const tqex_batch_state *batch) const {
    if (!batch) {
        throw ExecutorException("TQEX native batch selection export failed: batch must not be null");
    }
    auto batch_row_count_fn = RequireFeature(batch_row_count, "batch row counts",
                                              "selection export");
    auto batch_export_selection_fn = RequireFeature(batch_export_selection, "batch selection export",
                                                    "selection export");
    const auto row_count = batch_row_count_fn(batch);
    vector<int64_t> row_indices(NumericCast<size_t>(std::max<int64_t>(row_count, 0)));
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    int64_t row_indices_count = 0;
    if (batch_export_selection_fn(batch, row_indices.data(), row_count, &row_indices_count,
                                  error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown selection export failure";
        throw ExecutorException("TQEX native batch selection export failed: " + detail);
    }
    row_indices.resize(NumericCast<size_t>(row_indices_count));
    return row_indices;
}

void NativeAggregateBackend::ResetBatchSelection(tqex_batch_state *batch) const {
    if (!batch) {
        throw ExecutorException("TQEX native batch selection reset failed: batch must not be null");
    }
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (batch_reset_selection(batch, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown selection reset failure";
        throw ExecutorException("TQEX native batch selection reset failed: " + detail);
    }
}

void NativeAggregateBackend::DestroyBatch(tqex_batch_state *batch) const {
    if (batch) {
        batch_destroy(batch);
    }
}

shared_ptr<NativeFilterProgram> NativeAggregateBackend::CreateFilter(
    const vector<tqex_filter_clause> &clauses, int32_t root_index) {
    auto filter_create_fn = RequireFeature(filter_create, "filter", "creation");
    auto filter_destroy_fn = RequireFeature(filter_destroy, "filter", "destruction");
    tqex_filter_state *state = nullptr;
    std::array<char, TQEX_FILTER_C_API_ERROR_CAPACITY> error {};
    if (filter_create_fn(clauses.data(), NumericCast<int64_t>(clauses.size()), root_index,
                         device_index, &state, error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data()) : "unknown filter creation failure";
        throw ExecutorException("TQEX native filter creation failed: " + detail);
    }
    return shared_ptr<NativeFilterProgram>(new NativeFilterProgram(filter_destroy_fn, state));
}

void NativeAggregateBackend::ApplyFilter(const NativeFilterProgram &filter,
                                         tqex_batch_state *batch,
                                         const vector<int32_t> &column_slots) const {
    auto filter_evaluate_batch_fn =
        RequireFeature(filter_evaluate_batch, "filter", "evaluation");
    std::array<char, TQEX_FILTER_C_API_ERROR_CAPACITY> error {};
    if (filter_evaluate_batch_fn(filter.state, batch, column_slots.data(),
                                 NumericCast<int64_t>(column_slots.size()), error.data(),
                                 error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown filter evaluation failure";
        throw ExecutorException("TQEX native filter evaluation failed: " + detail);
    }
}

void NativeAggregateBackend::DestroyFilter(tqex_filter_state *filter) const {
    if (filter) {
        RequireFeature(filter_destroy, "filter", "destruction")(filter);
    }
}

shared_ptr<NativeExpressionProgram> NativeAggregateBackend::CreateExpression(
    const vector<tqex_expression_instruction> &instructions,
    const vector<tqex_expression_output_spec> &outputs) {
    auto expression_create_fn = RequireFeature(expression_create, "expression", "creation");
    auto expression_destroy_fn = RequireFeature(expression_destroy, "expression", "destruction");
    tqex_expression_program *program = nullptr;
    std::array<char, TQEX_EXPRESSION_C_API_ERROR_CAPACITY> error {};
    if (expression_create_fn(instructions.data(), NumericCast<int64_t>(instructions.size()),
                             outputs.data(), NumericCast<int64_t>(outputs.size()), &program,
                             error.data(), error.size()) != 0 || !program) {
        const string detail = error[0] ? string(error.data()) : "unknown expression creation failure";
        throw ExecutorException("TQEX native expression creation failed: " + detail);
    }
    return shared_ptr<NativeExpressionProgram>(
        new NativeExpressionProgram(expression_destroy_fn, program));
}

vector<int32_t> NativeAggregateBackend::ApplyExpression(
    const NativeExpressionProgram &program, tqex_batch_state *batch,
    const vector<int32_t> &input_slots, idx_t output_count) const {
    auto expression_evaluate_batch_fn =
        RequireFeature(expression_evaluate_batch, "expression", "evaluation");
    vector<int32_t> output_slots(output_count, -1);
    std::array<char, TQEX_EXPRESSION_C_API_ERROR_CAPACITY> error {};
    if (expression_evaluate_batch_fn(program.program, batch, input_slots.data(),
                                     NumericCast<int64_t>(input_slots.size()),
                                     output_slots.data(),
                                     NumericCast<int64_t>(output_slots.size()), error.data(),
                                     error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown expression evaluation failure";
        throw ExecutorException("TQEX native expression evaluation failed: " + detail);
    }
    return output_slots;
}

shared_ptr<NativeFusedExpressionProgram> NativeAggregateBackend::TryCreateFusedExpression(
    const vector<tqex_filter_clause> &filter_clauses, int32_t filter_root_index,
    const vector<tqex_expression_instruction> &expression_instructions,
    const vector<tqex_expression_output_spec> &expression_outputs, string &error) const {
    error.clear();
    if (!fused_expression_version || !fused_expression_create ||
        !fused_expression_evaluate_batch || !fused_expression_destroy) {
        error = "fused expression C API is unavailable";
        return nullptr;
    }
    tqex_fused_expression_program *program = nullptr;
    std::array<char, TQEX_FUSED_EXPRESSION_C_API_ERROR_CAPACITY> native_error {};
    const auto *filter_data = filter_clauses.empty() ? nullptr : filter_clauses.data();
    const auto *instruction_data =
        expression_instructions.empty() ? nullptr : expression_instructions.data();
    const auto *output_data = expression_outputs.empty() ? nullptr : expression_outputs.data();
    if (fused_expression_create(
            filter_data, NumericCast<int64_t>(filter_clauses.size()), filter_root_index,
            instruction_data, NumericCast<int64_t>(expression_instructions.size()),
            output_data, NumericCast<int64_t>(expression_outputs.size()), &program,
            native_error.data(), native_error.size()) != 0 || !program) {
        error = native_error[0] ? string(native_error.data())
                                : "unknown fused expression creation failure";
        return nullptr;
    }
    return shared_ptr<NativeFusedExpressionProgram>(
        new NativeFusedExpressionProgram(fused_expression_destroy, program));
}

vector<int32_t> NativeAggregateBackend::ApplyFusedExpression(
    const NativeFusedExpressionProgram &program, tqex_batch_state *batch,
    const vector<int32_t> &filter_input_slots,
    const vector<int32_t> &expression_input_slots, idx_t output_count) const {
    vector<int32_t> output_slots(output_count, -1);
    std::array<char, TQEX_FUSED_EXPRESSION_C_API_ERROR_CAPACITY> error {};
    const auto *filter_slots = filter_input_slots.empty() ? nullptr : filter_input_slots.data();
    const auto *expression_slots =
        expression_input_slots.empty() ? nullptr : expression_input_slots.data();
    auto *outputs = output_slots.empty() ? nullptr : output_slots.data();
    if (fused_expression_evaluate_batch(
            program.program, batch, filter_slots,
            NumericCast<int64_t>(filter_input_slots.size()), expression_slots,
            NumericCast<int64_t>(expression_input_slots.size()), outputs,
            NumericCast<int64_t>(output_slots.size()), error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown fused expression evaluation failure";
        throw ExecutorException("TQEX fused WHERE/SELECT evaluation failed: " + detail);
    }
    return output_slots;
}

shared_ptr<NativeStringProgram> NativeAggregateBackend::CreateStringFilter(
    const tqex_string_predicate &predicate) {
    auto string_create_fn = RequireFeature(string_create, "string filter", "creation");
    auto string_destroy_fn = RequireFeature(string_destroy, "string filter", "destruction");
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
        RequireFeature(string_evaluate_batch, "string filter", "evaluation");
    std::array<char, TQEX_STRING_C_API_ERROR_CAPACITY> error {};
    if (string_evaluate_batch_fn(program.state, batch, column_slot, error.data(),
                                 error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown string filter evaluation failure";
        throw ExecutorException("TQEX native string filter evaluation failed: " + detail);
    }
}

int32_t NativeAggregateBackend::ApplyStringFilterAppendBool(const NativeStringProgram &program,
                                                            tqex_batch_state *batch,
                                                            int32_t column_slot) const {
    auto string_append_bool_fn =
        RequireFeature(string_append_bool, "string append bool", "evaluation");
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
    const auto output_scalar_type = StringTransformOutputScalarType(kind);
    auto create_fn = RequireFeature(string_transform_create, "string transform", "creation");
    auto destroy_fn =
        RequireFeature(string_transform_destroy, "string transform", "destruction");
    tqex_string_transform_spec spec {};
    spec.kind = kind;
    tqex_string_transform_state *state = nullptr;
    std::array<char, TQEX_STRING_TRANSFORM_C_API_ERROR_CAPACITY> error {};
    if (create_fn(&spec, device_index, &state, error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown string transform creation failure";
        throw ExecutorException("TQEX native string transform creation failed: " + detail);
    }
    return shared_ptr<NativeStringTransformProgram>(
        new NativeStringTransformProgram(destroy_fn, state, kind,
                                         output_scalar_type, device_index));
}

int32_t NativeAggregateBackend::EvaluateStringTransformBatch(
    const NativeStringTransformProgram &program, tqex_batch_state *batch,
    int32_t input_slot) const {
    auto evaluate_fn = RequireFeature(string_transform_evaluate_batch,
                                      "string transform", "evaluation");
    auto column_count_fn = RequireFeature(batch_column_count, "string transform",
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

shared_ptr<NativeStringCaseProgram>
NativeAggregateBackend::CreateStringCase() const {
    auto create_fn =
        RequireFeature(string_case_create, "string CASE", "creation");
    auto destroy_fn =
        RequireFeature(string_case_destroy, "string CASE", "destruction");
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
    int32_t search_engine_slot, int32_t adv_engine_slot,
    int32_t referer_slot) const {
    auto evaluate_fn =
        RequireFeature(string_case_evaluate_batch, "string CASE", "evaluation");
    auto column_count_fn = RequireFeature(
        batch_column_count, "string CASE", "batch column validation");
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
    validate_input_slot(search_engine_slot, "SearchEngineID");
    validate_input_slot(adv_engine_slot, "AdvEngineID");
    validate_input_slot(referer_slot, "Referer");

    int32_t output_slot = -1;
    std::array<char, TQEX_STRING_CASE_C_API_ERROR_CAPACITY> error {};
    if (evaluate_fn(program.state, batch, search_engine_slot, adv_engine_slot,
                    referer_slot, &output_slot, error.data(), error.size()) != 0) {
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

namespace {

struct NativeBatchOwnership {
    const NativeAggregateBackend *backend = nullptr;
    tqex_batch_state *batch = nullptr;

    ~NativeBatchOwnership() {
        if (backend && batch) {
            backend->DestroyBatch(batch);
        }
    }

    tqex_batch_state *Release() {
        auto *owned_batch = batch;
        batch = nullptr;
        return owned_batch;
    }
};

} // namespace

tqex_batch_state *NativeAggregateBackend::ExecuteHashJoinBatchProject(
    const tqex_batch_state *build_batch, const vector<int32_t> &build_key_slots,
    const vector<int32_t> &build_payload_slots, const tqex_batch_state *probe_batch,
    const vector<int32_t> &probe_key_slots, const vector<int32_t> &probe_payload_slots) const {
    auto hash_join_execute_batch_project_fn = RequireFeature(
        hash_join_execute_batch_project, "hash join batch project", "projection");
    tqex_hash_join_result result {};
    NativeBatchOwnership result_batch_guard;
    result_batch_guard.backend = this;
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (hash_join_execute_batch_project_fn(
            build_batch, build_key_slots.empty() ? nullptr : build_key_slots.data(),
            NumericCast<int64_t>(build_key_slots.size()),
            build_payload_slots.empty() ? nullptr : build_payload_slots.data(),
            NumericCast<int64_t>(build_payload_slots.size()), probe_batch,
            probe_key_slots.empty() ? nullptr : probe_key_slots.data(),
            NumericCast<int64_t>(probe_key_slots.size()),
            probe_payload_slots.empty() ? nullptr : probe_payload_slots.data(),
            NumericCast<int64_t>(probe_payload_slots.size()), &result_batch_guard.batch, &result,
            error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown hash join projection failure";
        throw ExecutorException("TQEX native hash join batch project failed: " + detail);
    }
    if (result.status != 0) {
        const string detail = result.error[0] ? string(result.error)
                                              : "unknown hash join projection result failure";
        throw ExecutorException("TQEX native hash join batch project failed: " + detail);
    }
    if (!result_batch_guard.batch) {
        throw ExecutorException("TQEX native hash join batch project failed: returned batch was null");
    }
    return result_batch_guard.Release();
}

shared_ptr<NativeStringDistinctProgram> NativeAggregateBackend::CreateStringDistinct() const {
    auto string_distinct_create_fn =
        RequireFeature(string_distinct_create, "string distinct", "creation");
    auto string_distinct_destroy_fn =
        RequireFeature(string_distinct_destroy, "string distinct", "destruction");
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
    auto string_distinct_update_batch_fn = RequireFeature(string_distinct_update_batch,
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
        RequireFeature(string_distinct_finalize, "string distinct", "finalize");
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

vector<tqex_aggregate_result> NativeAggregateBackend::Finalize(tqex_aggregate_state *state,
                                                               idx_t result_count) const {
    auto finalize_fn = RequireFeature(finalize, "aggregate", "finalize");
    vector<tqex_aggregate_result> results(result_count);
    std::array<char, TQEX_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(state, results.data(), NumericCast<int64_t>(result_count), error.data(),
                    error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown finalize failure";
        throw ExecutorException("TQEX native aggregate finalize failed: " + detail);
    }
    for (auto &result : results) {
        if (result.status != 0) {
            const string detail = result.error[0] ? string(result.error) : "unknown aggregate result failure";
            throw ExecutorException("TQEX native aggregate result failed: " + detail);
        }
    }
    return results;
}

void NativeAggregateBackend::Destroy(tqex_aggregate_state *state) const {
    if (state) {
        RequireFeature(destroy, "aggregate", "destruction")(state);
    }
}

int32_t NativeAggregateBackend::DeviceIndex() const {
    return device_index;
}

const string &NativeAggregateBackend::Path() const {
    return path;
}

int32_t ResolveNativeAggregateDevice(const string &device_p, string &error) {
    const string device = StringUtil::Lower(device_p);
    if (device == "cpu") {
        return -1;
    }
    if (device == "auto") {
        error = "auto device must be resolved by the whole-query planner";
        return -2;
    }
    if (!StringUtil::StartsWith(device, "cuda:")) {
        error = "tqex_device must be auto, cpu, or cuda:N";
        return -2;
    }
    try {
        const auto parsed = std::stoll(device.substr(5));
        if (parsed < 0 || parsed > NumericLimits<int32_t>::Maximum()) {
            throw std::out_of_range("CUDA device index out of range");
        }
        return NumericCast<int32_t>(parsed);
    } catch (const std::exception &exception) {
        error = "invalid tqex_device '" + device + "': " + exception.what();
        return -2;
    }
}

} // namespace tqex
} // namespace duckdb
