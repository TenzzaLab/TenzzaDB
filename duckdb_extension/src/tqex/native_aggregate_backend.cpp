// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/execution/numeric_order_rank.hpp"
#include "tqex/execution/exact_code_domain.hpp"

#include "duckdb/common/dl.hpp"
#include "duckdb/common/string_util.hpp"
#ifdef _WIN32
#include "duckdb/common/windows_util.hpp"
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <mutex>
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

struct CachedNativeBackend {
    int32_t device_index = -1;
    uint64_t requirements_mask = 0;
    string path;
    weak_ptr<NativeAggregateBackend> backend;
};

std::mutex native_backend_cache_lock;
vector<CachedNativeBackend> native_backend_cache;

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

class NativeStringDictionarySelectedExportGuard {
public:
    NativeStringDictionarySelectedExportGuard(
        tqex_string_dictionary_selected_export *result_p,
        void (*destroy_p)(tqex_string_dictionary_selected_export *))
        : result(result_p), destroy(destroy_p) {
    }

    ~NativeStringDictionarySelectedExportGuard() {
        if (destroy && result) {
            destroy(result);
        }
    }

    tqex_string_dictionary_selected_export *Get() const {
        return result;
    }

private:
    tqex_string_dictionary_selected_export *result;
    void (*destroy)(tqex_string_dictionary_selected_export *);
};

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

} // namespace

NativeSelectedVarcharByteBudget::NativeSelectedVarcharByteBudget(
    int64_t byte_limit_p)
    : byte_limit(byte_limit_p), remaining_bytes(byte_limit_p) {
    if (byte_limit_p < 0 || byte_limit_p > MAX_BYTES) {
        throw InvalidInputException(
            "TQEX selected VARCHAR output byte budget must be between 0 and 64 MiB");
    }
}

void NativeSelectedVarcharByteBudget::PreflightAndReserve(
    int64_t byte_count, const string &payload_name) {
    if (byte_count < 0) {
        throw ExecutorException(
            "TQEX selected VARCHAR output byte budget received a negative payload size for " +
            payload_name);
    }
    if (byte_count > remaining_bytes) {
        throw ExecutorException(
            "TQEX selected VARCHAR output exceeds the shared 64 MiB byte budget while exporting " +
            payload_name);
    }
    remaining_bytes -= byte_count;
}

int64_t NativeSelectedVarcharByteBudget::RemainingBytes() const {
    return remaining_bytes;
}

int64_t NativeSelectedVarcharByteBudget::ReservedBytes() const {
    return byte_limit - remaining_bytes;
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

NativeAggregateBackend::NativeAggregateBackend(void *handle_p, CreateFunction create_p,
                                               UpdateFunction update_p,
                                               UpdateBatchFunction update_batch_p,
                                               UpdateManyBatchFunction update_many_batch_p,
                                               FinalizeFunction finalize_p,
                                               DestroyFunction destroy_p,
                                               BatchCreateFunction batch_create_p,
                                               BatchAddColumnFunction batch_add_column_p,
                                               BatchAppendScalarFunction batch_append_scalar_p,
                                               BatchAddStringColumnFunction batch_add_string_column_p,
                                               BatchDestroyFunction batch_destroy_p,
                                               BatchRowCountFunction batch_row_count_p,
                                               BatchColumnCountFunction batch_column_count_p,
                                               BatchDeviceIndexFunction batch_device_index_p,
                                               BatchExportSelectionFunction batch_export_selection_p,
                                               BatchResetSelectionFunction batch_reset_selection_p,
                                               BatchIntersectSelectionBoolSlotFunction
                                                   batch_intersect_selection_bool_slot_p,
                                               DictionaryCountOnceExportOrderedWindowFunction
                                                   dictionary_count_once_export_ordered_window_p,
                                               StringDictionaryVersionFunction
                                                   string_dictionary_version_p,
                                               StringDictionaryAvailableFunction
                                                   string_dictionary_available_p,
                                               StringDictionaryCreateFunction
                                                   string_dictionary_create_p,
                                               StringDictionaryUpdateBatchFunction
                                                   string_dictionary_update_batch_p,
                                               StringDictionaryFinalizeFunction
                                                   string_dictionary_finalize_p,
                                               StringDictionaryAttachBatchFunction
                                                   string_dictionary_attach_batch_p,
                                               StringDictionaryEstimateLivePayloadFunction
                                                   string_dictionary_estimate_live_payload_p,
                                               StringDictionaryDomainInfoFunction
                                                   string_dictionary_domain_info_p,
                                               StringDictionaryExportSelectedFunction
                                                   string_dictionary_export_selected_p,
                                               StringDictionarySelectedViewFunction
                                                   string_dictionary_selected_view_p,
                                               StringDictionarySelectedDestroyFunction
                                                   string_dictionary_selected_destroy_p,
                                               StringDictionaryInt32MetricFunction
                                                   string_dictionary_phase_p,
                                               StringDictionaryInt32MetricFunction
                                                   string_dictionary_device_index_p,
                                               StringDictionaryInt64MetricFunction
                                                   string_dictionary_row_count_p,
                                               StringDictionaryInt64MetricFunction
                                                   string_dictionary_category_count_p,
                                               StringDictionaryInt64MetricFunction
                                                   string_dictionary_current_string_bytes_p,
                                               StringDictionaryInt64MetricFunction
                                                   string_dictionary_current_live_payload_bytes_p,
                                               StringDictionaryInt64MetricFunction
                                                   string_dictionary_peak_live_payload_bytes_p,
                                               StringDictionaryDestroyFunction
                                                   string_dictionary_destroy_p,
                                               GroupedCreateFunction grouped_create_p,
                                               GroupedCreateBoundedFunction grouped_create_bounded_p,
                                               GroupedReserveFunction grouped_reserve_p,
                                               GroupedCountFunction grouped_active_group_count_p,
                                               GroupedCountFunction grouped_allocated_group_capacity_p,
                                               GroupedCountFunction grouped_max_group_count_p,
                                               GroupedUpdateFunction grouped_update_p,
                                               GroupedUpdateBatchFunction grouped_update_batch_p,
                                               GroupedUpdateManyBatchFunction
                                                   grouped_update_many_batch_p,
                                               GroupedGatherBatchFunction grouped_gather_batch_p,
                                               GroupedGatherSumGreaterThanBatchFunction
                                                   grouped_gather_sum_greater_than_batch_p,
                                               GroupedFinalizeFunction grouped_finalize_p,
                                               GroupedSelectTopNFunction grouped_select_topn_p,
                                               GroupedSelectFilteredTopNFunction
                                                   grouped_select_filtered_topn_p,
                                               GroupedEstimateOrderedTopNWorkspaceFunction
                                                   grouped_estimate_ordered_topn_workspace_p,
                                               GroupedSelectOrderedTopNFunction
                                                   grouped_select_ordered_topn_p,
                                               GroupedFinalizeSelectedFunction
                                                   grouped_finalize_selected_p,
                                               GroupedDistinctOnceCreateBatchFunction
                                                   grouped_distinct_once_create_batch_p,
                                               GroupedDistinctOnceGroupCountFunction
                                                   grouped_distinct_once_group_count_p,
                                               GroupedDistinctOnceExportCountOrderedFunction
                                                   grouped_distinct_once_export_count_ordered_p,
                                               GroupedDistinctOnceDestroyFunction
                                                   grouped_distinct_once_destroy_p,
                                               GroupedDictionaryDistinctOnceCreateBatchFunction
                                                   grouped_dictionary_distinct_once_create_batch_p,
                                               GroupedDictionaryDistinctOnceRowCountFunction
                                                   grouped_dictionary_distinct_once_row_count_p,
                                               GroupedDictionaryDistinctOnceExportCountFunction
                                                   grouped_dictionary_distinct_once_export_count_p,
                                               GroupedDictionaryDistinctOnceDestroyFunction
                                                   grouped_dictionary_distinct_once_destroy_p,
                                               GroupedDestroyFunction grouped_destroy_p,
                                               GroupedTopNPipelineCreateFunction
                                                   grouped_topn_pipeline_create_p,
                                               GroupedTopNPipelinePrepareFunction
                                                   grouped_topn_pipeline_prepare_p,
                                               GroupedTopNPipelineStateFunction
                                                   grouped_topn_pipeline_capture_p,
                                               GroupedTopNPipelineStateFunction
                                                   grouped_topn_pipeline_replay_p,
                                               GroupedTopNPipelineExportFunction
                                                   grouped_topn_pipeline_export_p,
                                               GroupedTopNPipelineMetricsFunction
                                                   grouped_topn_pipeline_metrics_p,
                                               GroupedTopNPipelineDestroyFunction
                                                   grouped_topn_pipeline_destroy_p,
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
                                               GroupKeyUniqueCountCreateBatchFunction
                                                   group_key_unique_count_create_batch_p,
                                               GroupKeyUniqueCountCreateProvenZeroBasedDomainFunction
                                                   group_key_unique_count_create_batch_proven_zero_based_domain_p,
                                               GroupKeyUniqueCountValidGroupCountFunction
                                                   group_key_unique_count_valid_group_count_p,
                                               GroupKeyUniqueCountHasNullFunction
                                                   group_key_unique_count_has_null_p,
                                               GroupKeyUniqueCountNullCountFunction
                                                   group_key_unique_count_null_count_p,
                                               GroupKeyUniqueCountExportFunction
                                                   group_key_unique_count_export_p,
                                               GroupKeyUniqueCountExportOrderedFunction
                                                   group_key_unique_count_export_ordered_p,
                                               GroupKeyUniqueCountExportOrderedWindowFunction
                                                   group_key_unique_count_export_ordered_window_p,
                                               GroupKeyUniqueCountDestroyFunction
                                                   group_key_unique_count_destroy_p,
                                               GroupKeyCreateFunction group_key_create_p,
                                               GroupKeyCreateBoundedFunction
                                                   group_key_create_bounded_p,
                                               GroupKeyEncodeBatchFunction group_key_encode_batch_p,
                                               GroupKeyLookupBatchFunction group_key_lookup_batch_p,
                                               GroupKeyActiveGroupCountFunction
                                                   group_key_active_group_count_p,
                                               GroupKeyNullGroupIdFunction
                                                   group_key_null_group_id_p,
                                               GroupKeyPayloadBytesFunction
                                                   group_key_current_payload_bytes_p,
                                               GroupKeyPayloadBytesFunction
                                                   group_key_peak_payload_bytes_p,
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
                                               CompositeGroupKeyCreateBoundedFunction
                                                   composite_group_key_create_bounded_p,
                                               CompositeGroupKeyEncodeBatchFunction
                                                   composite_group_key_encode_batch_p,
                                               CompositeGroupKeyActiveGroupCountFunction
                                                   composite_group_key_active_group_count_p,
                                               CompositeGroupKeyCountFunction
                                                   composite_group_key_current_string_bytes_p,
                                               CompositeGroupKeyCountFunction
                                                   composite_group_key_current_payload_bytes_p,
                                               CompositeGroupKeyCountFunction
                                                   composite_group_key_peak_payload_bytes_p,
                                               CompositeGroupKeyExportDenseComponentFunction
                                                   composite_group_key_export_dense_component_p,
                                               CompositeGroupKeyExportDenseStringComponentFunction
                                                   composite_group_key_export_dense_string_component_p,
                                               CompositeGroupKeyExportSelectedDenseComponentFunction
                                                   composite_group_key_export_selected_dense_component_p,
                                               CompositeGroupKeyExportSelectedDenseStringComponentFunction
                                                   composite_group_key_export_selected_dense_string_component_p,
                                               CompositeGroupKeyDestroyFunction
                                                   composite_group_key_destroy_p,
                                               RepresentativePayloadCreateFunction
                                                   representative_payload_create_p,
                                               RepresentativePayloadCaptureFunction
                                                   representative_payload_capture_p,
                                               RepresentativePayloadFinalizeValidationFunction
                                                   representative_payload_finalize_validation_p,
                                               RepresentativePayloadCountFunction
                                                   representative_payload_active_group_count_p,
                                               RepresentativePayloadCountFunction
                                                   representative_payload_current_string_bytes_p,
                                               RepresentativePayloadCountFunction
                                                   representative_payload_current_live_payload_bytes_p,
                                               RepresentativePayloadCountFunction
                                                   representative_payload_peak_live_payload_bytes_p,
                                               RepresentativePayloadExportDenseComponentFunction
                                                   representative_payload_export_dense_component_p,
                                               RepresentativePayloadExportDenseStringComponentFunction
                                                   representative_payload_export_dense_string_component_p,
                                               RepresentativePayloadExportSelectedFunction
                                                   representative_payload_export_selected_p,
                                               RepresentativePayloadSelectedExportComponentViewFunction
                                                   representative_payload_selected_export_component_view_p,
                                               RepresentativePayloadSelectedExportDestroyFunction
                                                   representative_payload_selected_export_destroy_p,
                                               RepresentativePayloadDestroyFunction
                                                   representative_payload_destroy_p,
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
                                               StringEvaluateDictionaryBatchFunction
                                                   string_evaluate_dictionary_batch_p,
                                               StringAppendBoolFunction string_append_bool_p,
                                               StringDestroyFunction string_destroy_p,
                                               StringTransformCreateFunction
                                                   string_transform_create_p,
                                               StringTransformEvaluateBatchFunction
                                                   string_transform_evaluate_batch_p,
                                               StringTransformEvaluateDictionaryBatchFunction
                                                   string_transform_evaluate_dictionary_batch_p,
                                               StringTransformDestroyFunction
                                                   string_transform_destroy_p,
                                               StringCaseCreateFunction string_case_create_p,
                                               StringCaseEvaluateBatchFunction
                                                   string_case_evaluate_batch_p,
                                               StringCaseDestroyFunction string_case_destroy_p,
                                               HashJoinVersionFunction hash_join_version_p,
                                               HashJoinAvailableFunction hash_join_available_p,
                                               HashJoinExecuteBatchProjectFunction hash_join_execute_batch_project_p,
                                               HashJoinStateCreateFunction hash_join_state_create_p,
                                               HashJoinStateCreateBoundedFunction
                                                   hash_join_state_create_bounded_p,
                                               HashJoinStateCreateBuildOutputBoundedFunction
                                                   hash_join_state_create_build_output_bounded_p,
                                               HashJoinStateBuildUpdateBatchFunction
                                                   hash_join_state_build_update_batch_p,
                                               HashJoinStateFinalizeBuildFunction
                                                   hash_join_state_finalize_build_p,
                                               HashJoinStateProbeBatchProjectFunction
                                                   hash_join_state_probe_batch_project_p,
                                               HashJoinStateProbeBatchProjectBoundedFunction
                                                   hash_join_state_probe_batch_project_bounded_p,
                                               HashJoinStateAccumulateBuildMatchesFunction
                                                   hash_join_state_accumulate_build_matches_p,
                                               HashJoinStateFinalizeBuildMatchesFunction
                                                   hash_join_state_finalize_build_matches_p,
                                               HashJoinStateProjectMatchedBuildWindowFunction
                                                   hash_join_state_project_matched_build_window_p,
                                               HashJoinStateCountFunction
                                                   hash_join_state_build_row_count_p,
                                               HashJoinStateCountFunction
                                                   hash_join_state_allocated_build_capacity_p,
                                               HashJoinStateCountFunction
                                                   hash_join_state_index_run_count_p,
                                               HashJoinStateCountFunction
                                                   hash_join_state_current_payload_bytes_p,
                                               HashJoinStateCountFunction
                                                   hash_join_state_peak_payload_bytes_p,
                                               HashJoinStateDestroyFunction
                                                   hash_join_state_destroy_p,
                                               SortRowIndicesFunction sort_row_indices_p,
                                               SortRowIndicesBatchFunction sort_row_indices_batch_p,
                                               BoundedSortRowIndicesBatchFunction
                                                   bounded_sort_row_indices_batch_p,
                                               RowTopNBindDictionaryFunction
                                                   row_topn_bind_dictionary_p,
                                               int32_t device_index_p, string path_p)
    : handle(handle_p), create(create_p), update(update_p), update_batch(update_batch_p),
      update_many_batch(update_many_batch_p),
      finalize(finalize_p), destroy(destroy_p), batch_create(batch_create_p),
      batch_add_column(batch_add_column_p), batch_append_scalar(batch_append_scalar_p),
      batch_add_string_column(batch_add_string_column_p),
      batch_destroy(batch_destroy_p), batch_row_count(batch_row_count_p),
      batch_column_count(batch_column_count_p), batch_device_index(batch_device_index_p),
      batch_export_selection(batch_export_selection_p),
      batch_reset_selection(batch_reset_selection_p),
      batch_intersect_selection_bool_slot(batch_intersect_selection_bool_slot_p),
      dictionary_count_once_export_ordered_window(
          dictionary_count_once_export_ordered_window_p),
      string_dictionary_version(string_dictionary_version_p),
      string_dictionary_available(string_dictionary_available_p),
      string_dictionary_create(string_dictionary_create_p),
      string_dictionary_update_batch(string_dictionary_update_batch_p),
      string_dictionary_finalize(string_dictionary_finalize_p),
      string_dictionary_attach_batch(string_dictionary_attach_batch_p),
      string_dictionary_estimate_live_payload(
          string_dictionary_estimate_live_payload_p),
      string_dictionary_domain_info(string_dictionary_domain_info_p),
      string_dictionary_export_selected(string_dictionary_export_selected_p),
      string_dictionary_selected_view(string_dictionary_selected_view_p),
      string_dictionary_selected_destroy(string_dictionary_selected_destroy_p),
      string_dictionary_phase(string_dictionary_phase_p),
      string_dictionary_device_index(string_dictionary_device_index_p),
      string_dictionary_row_count(string_dictionary_row_count_p),
      string_dictionary_category_count(string_dictionary_category_count_p),
      string_dictionary_current_string_bytes(
          string_dictionary_current_string_bytes_p),
      string_dictionary_current_live_payload_bytes(
          string_dictionary_current_live_payload_bytes_p),
      string_dictionary_peak_live_payload_bytes(
          string_dictionary_peak_live_payload_bytes_p),
      string_dictionary_destroy(string_dictionary_destroy_p),
      grouped_create(grouped_create_p),
      grouped_create_bounded(grouped_create_bounded_p),
      grouped_reserve(grouped_reserve_p),
      grouped_active_group_count(grouped_active_group_count_p),
      grouped_allocated_group_capacity(grouped_allocated_group_capacity_p),
      grouped_max_group_count(grouped_max_group_count_p),
      grouped_update(grouped_update_p),
      grouped_update_batch(grouped_update_batch_p),
      grouped_update_many_batch(grouped_update_many_batch_p),
      grouped_gather_batch(grouped_gather_batch_p),
      grouped_gather_sum_greater_than_batch(
          grouped_gather_sum_greater_than_batch_p),
      grouped_finalize(grouped_finalize_p),
      grouped_select_topn(grouped_select_topn_p),
      grouped_select_filtered_topn(grouped_select_filtered_topn_p),
      grouped_estimate_ordered_topn_workspace(
          grouped_estimate_ordered_topn_workspace_p),
      grouped_select_ordered_topn(grouped_select_ordered_topn_p),
      grouped_finalize_selected(grouped_finalize_selected_p),
      grouped_distinct_once_create_batch(grouped_distinct_once_create_batch_p),
      grouped_distinct_once_group_count(grouped_distinct_once_group_count_p),
      grouped_distinct_once_export_count_ordered(
          grouped_distinct_once_export_count_ordered_p),
      grouped_distinct_once_destroy(grouped_distinct_once_destroy_p),
      grouped_dictionary_distinct_once_create_batch(
          grouped_dictionary_distinct_once_create_batch_p),
      grouped_dictionary_distinct_once_row_count(
          grouped_dictionary_distinct_once_row_count_p),
      grouped_dictionary_distinct_once_export_count(
          grouped_dictionary_distinct_once_export_count_p),
      grouped_dictionary_distinct_once_destroy(
          grouped_dictionary_distinct_once_destroy_p),
      grouped_destroy(grouped_destroy_p),
      grouped_topn_pipeline_create(grouped_topn_pipeline_create_p),
      grouped_topn_pipeline_prepare(grouped_topn_pipeline_prepare_p),
      grouped_topn_pipeline_capture(grouped_topn_pipeline_capture_p),
      grouped_topn_pipeline_replay(grouped_topn_pipeline_replay_p),
      grouped_topn_pipeline_export(grouped_topn_pipeline_export_p),
      grouped_topn_pipeline_metrics(grouped_topn_pipeline_metrics_p),
      grouped_topn_pipeline_destroy(grouped_topn_pipeline_destroy_p),
      grouped_string_min_create(grouped_string_min_create_p),
      grouped_string_min_reserve(grouped_string_min_reserve_p),
      grouped_string_min_update_batch(grouped_string_min_update_batch_p),
      grouped_string_min_finalize_selected(grouped_string_min_finalize_selected_p),
      grouped_string_min_destroy(grouped_string_min_destroy_p),
      group_key_version(group_key_version_p), group_key_available(group_key_available_p),
      group_key_unique_count_create_batch(group_key_unique_count_create_batch_p),
      group_key_unique_count_create_batch_proven_zero_based_domain(
          group_key_unique_count_create_batch_proven_zero_based_domain_p),
      group_key_unique_count_valid_group_count(
          group_key_unique_count_valid_group_count_p),
      group_key_unique_count_has_null(group_key_unique_count_has_null_p),
      group_key_unique_count_null_count(group_key_unique_count_null_count_p),
      group_key_unique_count_export(group_key_unique_count_export_p),
      group_key_unique_count_export_ordered(
          group_key_unique_count_export_ordered_p),
      group_key_unique_count_export_ordered_window(
          group_key_unique_count_export_ordered_window_p),
      group_key_unique_count_destroy(group_key_unique_count_destroy_p),
      group_key_create(group_key_create_p),
      group_key_create_bounded(group_key_create_bounded_p),
      group_key_encode_batch(group_key_encode_batch_p),
      group_key_lookup_batch(group_key_lookup_batch_p),
      group_key_active_group_count(group_key_active_group_count_p),
      group_key_null_group_id(group_key_null_group_id_p),
      group_key_current_payload_bytes(group_key_current_payload_bytes_p),
      group_key_peak_payload_bytes(group_key_peak_payload_bytes_p),
      group_key_select_topn(group_key_select_topn_p),
      group_key_export_dense_keys(group_key_export_dense_keys_p),
      group_key_export_dense_strings(group_key_export_dense_strings_p),
      group_key_destroy(group_key_destroy_p),
      composite_group_key_version(composite_group_key_version_p),
      composite_group_key_available(composite_group_key_available_p),
      composite_group_key_create(composite_group_key_create_p),
      composite_group_key_create_bounded(composite_group_key_create_bounded_p),
      composite_group_key_encode_batch(composite_group_key_encode_batch_p),
      composite_group_key_active_group_count(composite_group_key_active_group_count_p),
      composite_group_key_current_string_bytes(
          composite_group_key_current_string_bytes_p),
      composite_group_key_current_payload_bytes(
          composite_group_key_current_payload_bytes_p),
      composite_group_key_peak_payload_bytes(
          composite_group_key_peak_payload_bytes_p),
      composite_group_key_export_dense_component(composite_group_key_export_dense_component_p),
      composite_group_key_export_dense_string_component(
          composite_group_key_export_dense_string_component_p),
      composite_group_key_export_selected_dense_component(
          composite_group_key_export_selected_dense_component_p),
      composite_group_key_export_selected_dense_string_component(
          composite_group_key_export_selected_dense_string_component_p),
      composite_group_key_destroy(composite_group_key_destroy_p),
      representative_payload_create(representative_payload_create_p),
      representative_payload_capture(representative_payload_capture_p),
      representative_payload_finalize_validation(
          representative_payload_finalize_validation_p),
      representative_payload_active_group_count(
          representative_payload_active_group_count_p),
      representative_payload_current_string_bytes(
          representative_payload_current_string_bytes_p),
      representative_payload_current_live_payload_bytes(
          representative_payload_current_live_payload_bytes_p),
      representative_payload_peak_live_payload_bytes(
          representative_payload_peak_live_payload_bytes_p),
      representative_payload_export_dense_component(
          representative_payload_export_dense_component_p),
      representative_payload_export_dense_string_component(
          representative_payload_export_dense_string_component_p),
      representative_payload_export_selected(
          representative_payload_export_selected_p),
      representative_payload_selected_export_component_view(
          representative_payload_selected_export_component_view_p),
      representative_payload_selected_export_destroy(
          representative_payload_selected_export_destroy_p),
      representative_payload_destroy(representative_payload_destroy_p),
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
      string_evaluate_dictionary_batch(string_evaluate_dictionary_batch_p),
      string_append_bool(string_append_bool_p), string_destroy(string_destroy_p),
      string_transform_create(string_transform_create_p),
      string_transform_evaluate_batch(string_transform_evaluate_batch_p),
      string_transform_evaluate_dictionary_batch(
          string_transform_evaluate_dictionary_batch_p),
      string_transform_destroy(string_transform_destroy_p),
      string_case_create(string_case_create_p),
      string_case_evaluate_batch(string_case_evaluate_batch_p),
      string_case_destroy(string_case_destroy_p),
      hash_join_version(hash_join_version_p), hash_join_available(hash_join_available_p),
      hash_join_execute_batch_project(hash_join_execute_batch_project_p),
      hash_join_state_create(hash_join_state_create_p),
      hash_join_state_create_bounded(hash_join_state_create_bounded_p),
      hash_join_state_create_build_output_bounded(
          hash_join_state_create_build_output_bounded_p),
      hash_join_state_build_update_batch(hash_join_state_build_update_batch_p),
      hash_join_state_finalize_build(hash_join_state_finalize_build_p),
      hash_join_state_probe_batch_project(hash_join_state_probe_batch_project_p),
      hash_join_state_probe_batch_project_bounded(
          hash_join_state_probe_batch_project_bounded_p),
      hash_join_state_accumulate_build_matches(
          hash_join_state_accumulate_build_matches_p),
      hash_join_state_finalize_build_matches(
          hash_join_state_finalize_build_matches_p),
      hash_join_state_project_matched_build_window(
          hash_join_state_project_matched_build_window_p),
      hash_join_state_build_row_count(hash_join_state_build_row_count_p),
      hash_join_state_allocated_build_capacity(hash_join_state_allocated_build_capacity_p),
      hash_join_state_index_run_count(hash_join_state_index_run_count_p),
      hash_join_state_current_payload_bytes(
          hash_join_state_current_payload_bytes_p),
      hash_join_state_peak_payload_bytes(
          hash_join_state_peak_payload_bytes_p),
      hash_join_state_destroy(hash_join_state_destroy_p),
      sort_row_indices(sort_row_indices_p),
      sort_row_indices_batch(sort_row_indices_batch_p),
      bounded_sort_row_indices_batch(bounded_sort_row_indices_batch_p),
      row_topn_bind_dictionary(row_topn_bind_dictionary_p),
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
    requirements.grouped_ordered_topn = true;
    requirements.grouped_string_min = true;
    requirements.group_key = true;
    requirements.string_group_key = true;
    requirements.composite_group_key = true;
    requirements.bounded_composite_group_key = true;
    requirements.representative_payload = true;
    requirements.linear_aggregate = true;
    requirements.decimal_product_sum = true;
    requirements.decimal_affine_product_sum = true;
    requirements.filter = true;
    requirements.expression = true;
    requirements.string_filter = true;
    requirements.string_distinct = true;
    requirements.string_dictionary = true;
    requirements.string_append_bool = true;
    requirements.string_case = true;
    requirements.string_case_dictionary_result = true;
    requirements.string_transform = true;
    requirements.string_transform_dictionary_result = true;
    requirements.hash_join_batch_project = true;
    requirements.persistent_hash_join = true;
    requirements.persistent_hash_join_build_output = true;
    requirements.sort = true;
    requirements.batch_selection_export = true;
    requirements.grouped_topn_pipeline = true;
    return Open(device_index, requirements, error);
}

shared_ptr<NativeAggregateBackend> NativeAggregateBackend::OpenFastScan(
    const NativeAggregateBackendRequirements &requirements, FastScanKind kind, std::shared_future<void> &ready,
    std::shared_future<shared_ptr<NativeAggregateBackend>> &full) {
#if defined(__linux__)
    for (const auto &candidate : BackendCandidates()) {
        const string name = "libtqex_libtorch.so";
        if (candidate != name && !StringUtil::EndsWith(candidate, "/" + name)) continue;
        auto path = candidate.substr(0,candidate.size()-name.size()) + "libtqex_rocm_fast.so";
        auto handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (!handle) continue;
        auto opened = shared_ptr<NativeAggregateBackend>(new NativeAggregateBackend());
        opened->handle = handle;
        opened->path = path;
        opened->device_index = 0;
        const auto probe = LoadSymbol<int (*)(int,char *,size_t)>(handle,"tqex_rocm_fast_device_available");
        auto count = LoadSymbol<int (*)(int *)>(handle,"tqex_rocm_fast_device_count");
        if (!count) count = LoadSymbol<int (*)(int *)>(handle,"hipGetDeviceCount");
        if (!count) count = LoadSymbol<int (*)(int *)>(handle,"cudaGetDeviceCount");
        if (!probe || !count) continue;
        if (kind == FastScanKind::HOST_WINDOW) {
            if (!opened->HostWindowAPI()) continue;
        } else if (kind == FastScanKind::TEXT_MIN) {
            const auto *api = opened->TextContainsAPI();
            if (!api || !api->match || !api->destroy || !opened->SmallTextMinCountAPI()) continue;
        } else if (kind == FastScanKind::COMPACT_COUNT) {
            if (!opened->CompactTextCountAPI() || !opened->CompactCountWindowAPI()) continue;
        } else if (kind == FastScanKind::FIXED_REDUCE) {
            if (!opened->FixedReduceTLAPI() && !opened->FixedScanReduceAPI()) continue;
        } else if (kind == FastScanKind::DISTINCT_I64) {
            if (!opened->DistinctI64TLAPI()) continue;
        } else if (kind == FastScanKind::PAIR_HEAVY) {
            if (!opened->PairHeavyTLAPI() && !opened->PairStatsAPI()) continue;
        } else if (kind == FastScanKind::INT_DISTINCT) {
            if (!opened->IntDistinctAPI()) continue;
        } else if (kind == FastScanKind::NUMERIC_COUNT) {
            if (!opened->NumericCountAPI()) continue;
        } else if (kind == FastScanKind::LENGTH_AVG) {
            if (!opened->LengthAvgAPI(true) && !opened->LengthAvgAPI(false)) continue;
        } else if (kind == FastScanKind::STRING_DISTINCT) {
            if (!opened->StringDistinctTLAPI()) continue;
        } else if (kind == FastScanKind::STRING_KEY_AGG) {
            if (!opened->StringKeyAggTLAPI()) continue;
        } else if (kind == FastScanKind::STRING_CONTAINS) {
            if (!opened->StringContainsTLAPI()) continue;
        } else if (kind == FastScanKind::SMALL_GROUPED_AGG) {
            if (!opened->StringContainsTLAPI() || !opened->SmallGroupedAggTLAPI()) continue;
        } else if (!opened->CompactCountAPI(true, false, false, true)) {
            continue;
        }
        int devices = 0;
        if (count(&devices) || devices < 1) return nullptr;
        // A filtered COUNT can prepare storage packets during the GPU probe.
        const auto launch = kind == FastScanKind::COMPACT_COUNT ? std::launch::async : std::launch::deferred;
        ready = std::async(launch, [opened, probe] {
            char err[256]{};
            if (!probe(0,err,sizeof(err))) throw ExecutorException("GPU backend device check failed: %s",err);
        }).share();
        full = std::async(std::launch::deferred,[requirements,candidate] {
            string error;
            auto lib = Open(0,requirements,error,nullptr,candidate);
            if (!lib) throw ExecutorException("GPU backend unavailable: %s",error);
            return lib;
        }).share();
        return opened;
    }
#endif
    return nullptr;
}

#if defined(__linux__)
namespace {

struct FastScanWarmState {
    std::mutex lock;
    void *handle = nullptr;
    bool ok = false;
    string error;
    std::atomic<const tqex_gpu_store::GpuColumnStoreAPI *> cached_store_api {nullptr};
    bool store_api_resolved = false;
};

FastScanWarmState &GetFastScanWarmState() {
    static FastScanWarmState state;
    return state;
}

} // namespace
#endif

bool NativeAggregateBackend::WarmFastScan(int32_t device_index, string &error) {
#if defined(__linux__)
    auto &ws = GetFastScanWarmState();
    std::lock_guard<std::mutex> guard(ws.lock);
    if (ws.handle) {
        error = ws.error;
        return ws.ok;
    }
    for (const auto &candidate : BackendCandidates()) {
        const string name = "libtqex_libtorch.so";
        if (candidate != name && !StringUtil::EndsWith(candidate, "/" + name)) continue;
        auto path = candidate.substr(0, candidate.size() - name.size()) + "libtqex_rocm_fast.so";
        auto handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (!handle) continue;
        const auto probe = LoadSymbol<int (*)(int, char *, size_t)>(handle, "tqex_rocm_fast_device_available");
        if (!probe) {
            dlclose(handle);
            continue;
        }
        char message[256] {};
        if (probe(device_index, message, sizeof(message))) {
            // Keep the handle resident so the loaded HIP modules stay warm.
            ws.handle = handle;
            ws.ok = true;
            ws.error.clear();
            return true;
        }
        if (message[0]) ws.error = message;
        dlclose(handle);
    }
    ws.ok = false;
    if (ws.error.empty()) ws.error = "ROCm fast backend is unavailable";
    error = ws.error;
    return false;
#else
    (void)device_index;
    error = "ROCm fast warmup is only available on Linux";
    return false;
#endif
}

const tqex_gpu_store::GpuColumnStoreAPI *NativeAggregateBackend::FastGpuColumnStoreAPI() {
#if defined(__linux__)
    auto &ws = GetFastScanWarmState();
    const auto *cached = ws.cached_store_api.load(std::memory_order_acquire);
    if (cached) {
        return cached;
    }
    {
        std::lock_guard<std::mutex> guard(ws.lock);
        if (ws.store_api_resolved) {
            return ws.cached_store_api.load(std::memory_order_relaxed);
        }
    }
    string warm_err;
    if (!WarmFastScan(0, warm_err)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> guard(ws.lock);
    if (!ws.store_api_resolved && ws.handle) {
        const auto get = LoadSymbol<decltype(&tqex_gpu_column_store_v1)>(
            ws.handle, "tqex_gpu_column_store_v1");
        const auto *api = get ? get() : nullptr;
        ws.cached_store_api.store(api, std::memory_order_release);
        ws.store_api_resolved = true;
    }
    return ws.cached_store_api.load(std::memory_order_acquire);
#else
    return nullptr;
#endif
}

shared_ptr<NativeAggregateBackend> NativeAggregateBackend::Open(
    int32_t device_index, const NativeAggregateBackendRequirements &requirements, string &error,
    std::shared_future<void> *query_check, const string &only_path) {
    auto effective_requirements = requirements;
    effective_requirements.decimal_affine_product_sum =
        effective_requirements.decimal_affine_product_sum ||
        effective_requirements.decimal_product_sum;
    const auto candidates = only_path.empty() ? BackendCandidates() : vector<string>{only_path};
    const auto requirements_mask =
        BackendRequirementsMask(effective_requirements);
    if (!query_check) {
        std::lock_guard<std::mutex> guard(native_backend_cache_lock);
        for (auto entry = native_backend_cache.begin();
             entry != native_backend_cache.end();) {
            if (entry->device_index == device_index &&
                entry->requirements_mask == requirements_mask &&
                std::find(candidates.begin(), candidates.end(), entry->path) !=
                    candidates.end()) {
                auto cached = entry->backend.lock();
                if (cached) {
                    return cached;
                }
                entry = native_backend_cache.erase(entry);
                continue;
            }
            ++entry;
        }
    }
    for (const auto &candidate : candidates) {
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
        auto update_many_batch = LoadOptionalSymbol<UpdateManyBatchFunction>(
            handle, requirements.standard_aggregate,
            "tqex_aggregate_state_update_many_batch");
        auto finalize = LoadOptionalSymbol<FinalizeFunction>(
            handle, requirements.standard_aggregate, "tqex_aggregate_state_finalize");
        auto destroy = LoadOptionalSymbol<DestroyFunction>(
            handle, requirements.standard_aggregate, "tqex_aggregate_state_destroy");
        auto batch_version = LoadSymbol<BatchVersionFunction>(handle, "tqex_batch_c_api_version");
        auto batch_create = LoadSymbol<BatchCreateFunction>(handle, "tqex_batch_create");
        auto batch_add_column =
            LoadSymbol<BatchAddColumnFunction>(handle, "tqex_batch_add_column");
        auto batch_append_scalar =
            LoadSymbol<BatchAppendScalarFunction>(handle, "tqex_batch_append_scalar");
        auto batch_destroy = LoadSymbol<BatchDestroyFunction>(handle, "tqex_batch_destroy");
        const bool string_features = requirements.string_filter || requirements.string_distinct ||
                                     requirements.string_append_bool ||
                                     requirements.string_group_key ||
                                     requirements.grouped_string_min;
        const bool string_transform_dictionary_result_features =
            requirements.string_transform_dictionary_result;
        const bool string_transform_features =
            requirements.string_transform ||
            string_transform_dictionary_result_features;
        const bool string_case_dictionary_result_features =
            requirements.string_case_dictionary_result;
        const bool string_case_features =
            requirements.string_case ||
            string_case_dictionary_result_features;
        const bool string_dictionary_features =
            requirements.string_dictionary ||
            string_transform_dictionary_result_features ||
            string_case_dictionary_result_features;
        const bool string_transform_dictionary_lut_features =
            requirements.string_transform &&
            requirements.string_dictionary;
        const bool string_derived_features =
            string_transform_features || string_case_features;
        const bool string_batch_features = string_features || string_derived_features ||
                                           requirements.representative_payload ||
                                           string_dictionary_features;
        const bool any_hash_join = requirements.hash_join_batch_project ||
                                   requirements.persistent_hash_join ||
                                   requirements.persistent_hash_join_build_output;
        const bool persistent_hash_join_features =
            requirements.persistent_hash_join ||
            requirements.persistent_hash_join_build_output;
        const bool bounded_group_key = persistent_hash_join_features &&
                                       requirements.group_key;
        const bool any_grouped_aggregate =
            requirements.grouped_aggregate ||
            requirements.grouped_dictionary_distinct_once;
        const bool any_composite_group_key =
            requirements.composite_group_key ||
            requirements.bounded_composite_group_key;
        auto batch_add_string_column = LoadSymbol<BatchAddStringColumnFunction>(
            handle, "tqex_batch_add_string_column");
        auto batch_row_count = LoadOptionalSymbol<BatchRowCountFunction>(
            handle, requirements.sort || requirements.batch_selection_export ||
                        persistent_hash_join_features ||
                        string_dictionary_features,
            "tqex_batch_row_count");
        auto batch_column_count = LoadOptionalSymbol<BatchColumnCountFunction>(
            handle, string_derived_features || persistent_hash_join_features ||
                        string_dictionary_features,
            "tqex_batch_column_count");
        auto batch_device_index = LoadSymbol<BatchDeviceIndexFunction>(
            handle, "tqex_batch_device_index");
        auto batch_export_selection = LoadOptionalSymbol<BatchExportSelectionFunction>(
            handle, requirements.batch_selection_export, "tqex_batch_export_selection");
        auto batch_reset_selection =
            LoadSymbol<BatchResetSelectionFunction>(handle, "tqex_batch_reset_selection");
        auto batch_intersect_selection_bool_slot =
            LoadSymbol<BatchIntersectSelectionBoolSlotFunction>(
                handle, "tqex_batch_intersect_selection_bool_slot");
        auto hash_join_version = LoadOptionalSymbol<HashJoinVersionFunction>(
            handle, any_hash_join, "tqex_hash_join_c_api_version");
        auto hash_join_available = LoadOptionalSymbol<HashJoinAvailableFunction>(
            handle, any_hash_join, "tqex_hash_join_backend_available");
        auto hash_join_execute_batch_project =
            LoadOptionalSymbol<HashJoinExecuteBatchProjectFunction>(
                handle, requirements.hash_join_batch_project,
                "tqex_hash_join_execute_batch_project");
        auto hash_join_state_create = LoadOptionalSymbol<HashJoinStateCreateFunction>(
            handle, persistent_hash_join_features,
            "tqex_hash_join_state_create");
        auto hash_join_state_create_bounded =
            LoadOptionalSymbol<HashJoinStateCreateBoundedFunction>(
                handle, requirements.persistent_hash_join,
                "tqex_hash_join_state_create_bounded");
        auto hash_join_state_create_build_output_bounded =
            LoadOptionalSymbol<HashJoinStateCreateBuildOutputBoundedFunction>(
                handle, requirements.persistent_hash_join_build_output,
                "tqex_hash_join_state_create_build_output_bounded");
        auto hash_join_state_build_update_batch =
            LoadOptionalSymbol<HashJoinStateBuildUpdateBatchFunction>(
                handle, persistent_hash_join_features,
                "tqex_hash_join_state_build_update_batch");
        auto hash_join_state_finalize_build =
            LoadOptionalSymbol<HashJoinStateFinalizeBuildFunction>(
                handle, persistent_hash_join_features,
                "tqex_hash_join_state_finalize_build");
        auto hash_join_state_probe_batch_project =
            LoadOptionalSymbol<HashJoinStateProbeBatchProjectFunction>(
                handle, requirements.persistent_hash_join,
                "tqex_hash_join_state_probe_batch_project");
        auto hash_join_state_probe_batch_project_bounded =
            LoadOptionalSymbol<HashJoinStateProbeBatchProjectBoundedFunction>(
                handle, requirements.persistent_hash_join,
                "tqex_hash_join_state_probe_batch_project_bounded");
        auto hash_join_state_accumulate_build_matches =
            LoadOptionalSymbol<HashJoinStateAccumulateBuildMatchesFunction>(
                handle, requirements.persistent_hash_join_build_output,
                "tqex_hash_join_state_accumulate_build_matches");
        auto hash_join_state_finalize_build_matches =
            LoadOptionalSymbol<HashJoinStateFinalizeBuildMatchesFunction>(
                handle, requirements.persistent_hash_join_build_output,
                "tqex_hash_join_state_finalize_build_matches");
        auto hash_join_state_project_matched_build_window =
            LoadOptionalSymbol<HashJoinStateProjectMatchedBuildWindowFunction>(
                handle, requirements.persistent_hash_join_build_output,
                "tqex_hash_join_state_project_matched_build_window");
        auto hash_join_state_build_row_count =
            LoadOptionalSymbol<HashJoinStateCountFunction>(
                handle, persistent_hash_join_features,
                "tqex_hash_join_state_build_row_count");
        auto hash_join_state_allocated_build_capacity =
            LoadOptionalSymbol<HashJoinStateCountFunction>(
                handle, persistent_hash_join_features,
                "tqex_hash_join_state_allocated_build_capacity");
        auto hash_join_state_index_run_count =
            LoadOptionalSymbol<HashJoinStateCountFunction>(
                handle, persistent_hash_join_features,
                "tqex_hash_join_state_index_run_count");
        auto hash_join_state_current_payload_bytes =
            LoadOptionalSymbol<HashJoinStateCountFunction>(
                handle, persistent_hash_join_features,
                "tqex_hash_join_state_current_payload_bytes");
        auto hash_join_state_peak_payload_bytes =
            LoadOptionalSymbol<HashJoinStateCountFunction>(
                handle, persistent_hash_join_features,
                "tqex_hash_join_state_peak_payload_bytes");
        auto hash_join_state_destroy = LoadOptionalSymbol<HashJoinStateDestroyFunction>(
            handle, persistent_hash_join_features,
            "tqex_hash_join_state_destroy");
        auto dictionary_count_once_version =
            LoadOptionalSymbol<DictionaryCountOnceVersionFunction>(
                handle, requirements.dictionary_count_once,
                "tqex_dictionary_count_once_c_api_version");
        auto dictionary_count_once_available =
            LoadOptionalSymbol<DictionaryCountOnceAvailableFunction>(
                handle, requirements.dictionary_count_once,
                "tqex_dictionary_count_once_backend_available");
        auto dictionary_count_once_export_ordered_window =
            LoadOptionalSymbol<
                DictionaryCountOnceExportOrderedWindowFunction>(
                handle, requirements.dictionary_count_once,
                "tqex_dictionary_count_once_export_ordered_window");
        auto numeric_pair_count_window_version =
            LoadOptionalSymbol<NumericPairCountWindowVersionFunction>(
                handle, requirements.numeric_pair_count_window,
                "tqex_numeric_pair_count_window_c_api_version");
        auto numeric_pair_count_window_available =
            LoadOptionalSymbol<NumericPairCountWindowAvailableFunction>(
                handle, requirements.numeric_pair_count_window,
                "tqex_numeric_pair_count_window_backend_available");
        auto numeric_pair_count_window_export =
            LoadOptionalSymbol<NumericPairCountWindowExportFunction>(
                handle, requirements.numeric_pair_count_window,
                "tqex_numeric_pair_count_window_export_ordered");
        auto multi_key_count_once_version =
            LoadOptionalSymbol<MultiKeyCountOnceVersionFunction>(
                handle, requirements.multi_key_count_once,
                "tqex_multi_key_count_once_c_api_version");
        auto multi_key_count_once_available =
            LoadOptionalSymbol<MultiKeyCountOnceAvailableFunction>(
                handle, requirements.multi_key_count_once,
                "tqex_multi_key_count_once_backend_available");
        auto multi_key_count_once_export =
            LoadOptionalSymbol<MultiKeyCountOnceExportFunction>(
                handle, requirements.multi_key_count_once,
                "tqex_multi_key_count_once_export_ordered");
        auto temporal_count_once_version =
            LoadOptionalSymbol<TemporalCountOnceVersionFunction>(
                handle, requirements.temporal_count_once,
                "tqex_temporal_count_once_c_api_version");
        auto temporal_count_once_available =
            LoadOptionalSymbol<TemporalCountOnceAvailableFunction>(
                handle, requirements.temporal_count_once,
                "tqex_temporal_count_once_backend_available");
        auto temporal_count_once_export =
            LoadOptionalSymbol<TemporalCountOnceExportFunction>(
                handle, requirements.temporal_count_once,
                "tqex_temporal_count_once_export_minute_ordered_window");
        auto string_dictionary_version =
            LoadOptionalSymbol<StringDictionaryVersionFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_c_api_version");
        auto string_dictionary_available =
            LoadOptionalSymbol<StringDictionaryAvailableFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_backend_available");
        auto string_dictionary_create =
            LoadOptionalSymbol<StringDictionaryCreateFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_create_bounded");
        auto string_dictionary_update_batch =
            LoadOptionalSymbol<StringDictionaryUpdateBatchFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_update_batch");
        auto string_dictionary_finalize =
            LoadOptionalSymbol<StringDictionaryFinalizeFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_finalize");
        auto string_dictionary_attach_batch =
            LoadOptionalSymbol<StringDictionaryAttachBatchFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_attach_batch");
        auto string_dictionary_estimate_live_payload =
            LoadOptionalSymbol<StringDictionaryEstimateLivePayloadFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_estimate_live_payload");
        auto string_dictionary_domain_info =
            LoadOptionalSymbol<StringDictionaryDomainInfoFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_domain_info");
        auto string_dictionary_export_selected =
            LoadOptionalSymbol<StringDictionaryExportSelectedFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_export_selected");
        auto string_dictionary_selected_view =
            LoadOptionalSymbol<StringDictionarySelectedViewFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_selected_export_view");
        auto string_dictionary_selected_destroy =
            LoadOptionalSymbol<StringDictionarySelectedDestroyFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_selected_export_destroy");
        auto string_dictionary_phase =
            LoadOptionalSymbol<StringDictionaryInt32MetricFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_phase");
        auto string_dictionary_device_index =
            LoadOptionalSymbol<StringDictionaryInt32MetricFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_device_index");
        auto string_dictionary_row_count =
            LoadOptionalSymbol<StringDictionaryInt64MetricFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_row_count");
        auto string_dictionary_category_count =
            LoadOptionalSymbol<StringDictionaryInt64MetricFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_category_count");
        auto string_dictionary_current_string_bytes =
            LoadOptionalSymbol<StringDictionaryInt64MetricFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_current_string_bytes");
        auto string_dictionary_current_live_payload_bytes =
            LoadOptionalSymbol<StringDictionaryInt64MetricFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_current_live_payload_bytes");
        auto string_dictionary_peak_live_payload_bytes =
            LoadOptionalSymbol<StringDictionaryInt64MetricFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_peak_live_payload_bytes");
        auto string_dictionary_destroy =
            LoadOptionalSymbol<StringDictionaryDestroyFunction>(
                handle, string_dictionary_features,
                "tqex_string_dictionary_state_destroy");
        auto grouped_version = LoadOptionalSymbol<GroupedVersionFunction>(
            handle, any_grouped_aggregate,
            "tqex_grouped_aggregate_c_api_version");
        auto grouped_available = LoadOptionalSymbol<GroupedAvailableFunction>(
            handle, any_grouped_aggregate,
            "tqex_grouped_aggregate_backend_available");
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
        auto grouped_update_many_batch =
            LoadOptionalSymbol<GroupedUpdateManyBatchFunction>(
                handle, requirements.grouped_aggregate,
                "tqex_grouped_aggregate_state_update_many_batch");
        auto grouped_gather_batch = LoadOptionalSymbol<GroupedGatherBatchFunction>(
            handle, requirements.grouped_aggregate,
            "tqex_grouped_aggregate_state_gather_batch");
        auto grouped_gather_sum_greater_than_batch =
            LoadOptionalSymbol<GroupedGatherSumGreaterThanBatchFunction>(
                handle, requirements.grouped_aggregate,
                "tqex_grouped_aggregate_state_gather_sum_greater_than_batch");
        auto grouped_finalize = LoadOptionalSymbol<GroupedFinalizeFunction>(
            handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_finalize");
        auto grouped_select_topn = LoadOptionalSymbol<GroupedSelectTopNFunction>(
            handle, requirements.grouped_aggregate,
            "tqex_grouped_aggregate_state_select_topn_group_ids");
        auto grouped_select_filtered_topn =
            LoadOptionalSymbol<GroupedSelectFilteredTopNFunction>(
                handle, requirements.grouped_aggregate,
                "tqex_grouped_aggregate_state_select_filtered_topn_group_ids");
        auto grouped_estimate_ordered_topn_workspace =
            LoadOptionalSymbol<GroupedEstimateOrderedTopNWorkspaceFunction>(
                handle, requirements.grouped_ordered_topn,
                "tqex_grouped_aggregate_state_estimate_ordered_topn_workspace");
        auto grouped_select_ordered_topn =
            LoadOptionalSymbol<GroupedSelectOrderedTopNFunction>(
                handle, requirements.grouped_ordered_topn,
                "tqex_grouped_aggregate_state_select_ordered_topn_group_ids");
        auto grouped_finalize_selected =
            LoadOptionalSymbol<GroupedFinalizeSelectedFunction>(
                handle, requirements.grouped_aggregate,
                "tqex_grouped_aggregate_state_finalize_selected");
        auto grouped_distinct_once_create_batch =
            LoadOptionalSymbol<GroupedDistinctOnceCreateBatchFunction>(
                handle, requirements.grouped_aggregate,
                "tqex_grouped_distinct_once_create_batch");
        auto grouped_distinct_once_group_count =
            LoadOptionalSymbol<GroupedDistinctOnceGroupCountFunction>(
                handle, requirements.grouped_aggregate,
                "tqex_grouped_distinct_once_group_count");
        auto grouped_distinct_once_export_count_ordered =
            LoadOptionalSymbol<GroupedDistinctOnceExportCountOrderedFunction>(
                handle, requirements.grouped_aggregate,
                "tqex_grouped_distinct_once_export_count_ordered");
        auto grouped_distinct_once_destroy =
            LoadOptionalSymbol<GroupedDistinctOnceDestroyFunction>(
                handle, requirements.grouped_aggregate,
                "tqex_grouped_distinct_once_destroy");
        auto grouped_dictionary_distinct_once_create_batch =
            LoadOptionalSymbol<
                GroupedDictionaryDistinctOnceCreateBatchFunction>(
                handle, requirements.grouped_dictionary_distinct_once,
                "tqex_grouped_dictionary_distinct_once_create_batch");
        auto grouped_dictionary_distinct_once_row_count =
            LoadOptionalSymbol<
                GroupedDictionaryDistinctOnceRowCountFunction>(
                handle, requirements.grouped_dictionary_distinct_once,
                "tqex_grouped_dictionary_distinct_once_row_count");
        auto grouped_dictionary_distinct_once_export_count =
            LoadOptionalSymbol<
                GroupedDictionaryDistinctOnceExportCountFunction>(
                handle, requirements.grouped_dictionary_distinct_once,
                "tqex_grouped_dictionary_distinct_once_export_count");
        auto grouped_dictionary_distinct_once_destroy =
            LoadOptionalSymbol<
                GroupedDictionaryDistinctOnceDestroyFunction>(
                handle, requirements.grouped_dictionary_distinct_once,
                "tqex_grouped_dictionary_distinct_once_destroy");
        auto grouped_destroy = LoadOptionalSymbol<GroupedDestroyFunction>(
            handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_destroy");
        auto grouped_topn_pipeline_version =
            LoadOptionalSymbol<GroupedTopNPipelineVersionFunction>(
                handle, requirements.grouped_topn_pipeline,
                "tqex_grouped_topn_pipeline_c_api_version");
        auto grouped_topn_pipeline_available =
            LoadOptionalSymbol<GroupedTopNPipelineAvailableFunction>(
                handle, requirements.grouped_topn_pipeline,
                "tqex_grouped_topn_pipeline_backend_available");
        auto grouped_topn_pipeline_create =
            LoadOptionalSymbol<GroupedTopNPipelineCreateFunction>(
                handle, requirements.grouped_topn_pipeline,
                "tqex_grouped_topn_pipeline_state_create");
        auto grouped_topn_pipeline_prepare =
            LoadOptionalSymbol<GroupedTopNPipelinePrepareFunction>(
                handle, requirements.grouped_topn_pipeline,
                "tqex_grouped_topn_pipeline_state_prepare_batch");
        auto grouped_topn_pipeline_capture =
            LoadOptionalSymbol<GroupedTopNPipelineStateFunction>(
                handle, requirements.grouped_topn_pipeline,
                "tqex_grouped_topn_pipeline_state_capture");
        auto grouped_topn_pipeline_replay =
            LoadOptionalSymbol<GroupedTopNPipelineStateFunction>(
                handle, requirements.grouped_topn_pipeline,
                "tqex_grouped_topn_pipeline_state_replay");
        auto grouped_topn_pipeline_export =
            LoadOptionalSymbol<GroupedTopNPipelineExportFunction>(
                handle, requirements.grouped_topn_pipeline,
                "tqex_grouped_topn_pipeline_state_export");
        auto grouped_topn_pipeline_metrics =
            LoadOptionalSymbol<GroupedTopNPipelineMetricsFunction>(
                handle, requirements.grouped_topn_pipeline,
                "tqex_grouped_topn_pipeline_state_metrics");
        auto grouped_topn_pipeline_destroy =
            LoadOptionalSymbol<GroupedTopNPipelineDestroyFunction>(
                handle, requirements.grouped_topn_pipeline,
                "tqex_grouped_topn_pipeline_state_destroy");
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
        auto group_key_unique_count_create_batch =
            LoadOptionalSymbol<GroupKeyUniqueCountCreateBatchFunction>(
                handle, requirements.group_key,
                "tqex_group_key_unique_count_create_batch");
        auto group_key_unique_count_create_batch_proven_zero_based_domain =
            LoadOptionalSymbol<
                GroupKeyUniqueCountCreateProvenZeroBasedDomainFunction>(
                handle, requirements.group_key,
                "tqex_group_key_unique_count_create_batch_proven_zero_based_domain");
        auto group_key_unique_count_valid_group_count =
            LoadOptionalSymbol<GroupKeyUniqueCountValidGroupCountFunction>(
                handle, requirements.group_key,
                "tqex_group_key_unique_count_valid_group_count");
        auto group_key_unique_count_has_null =
            LoadOptionalSymbol<GroupKeyUniqueCountHasNullFunction>(
                handle, requirements.group_key,
                "tqex_group_key_unique_count_has_null");
        auto group_key_unique_count_null_count =
            LoadOptionalSymbol<GroupKeyUniqueCountNullCountFunction>(
                handle, requirements.group_key,
                "tqex_group_key_unique_count_null_count");
        auto group_key_unique_count_export =
            LoadOptionalSymbol<GroupKeyUniqueCountExportFunction>(
                handle, requirements.group_key,
                "tqex_group_key_unique_count_export");
        auto group_key_unique_count_export_ordered =
            LoadOptionalSymbol<GroupKeyUniqueCountExportOrderedFunction>(
                handle, requirements.group_key,
                "tqex_group_key_unique_count_export_ordered");
        auto group_key_unique_count_export_ordered_window =
            LoadOptionalSymbol<GroupKeyUniqueCountExportOrderedWindowFunction>(
                handle, requirements.group_key,
                "tqex_group_key_unique_count_export_ordered_window");
        auto group_key_unique_count_destroy =
            LoadOptionalSymbol<GroupKeyUniqueCountDestroyFunction>(
                handle, requirements.group_key,
                "tqex_group_key_unique_count_destroy");
        auto group_key_create = LoadOptionalSymbol<GroupKeyCreateFunction>(
            handle, requirements.group_key, "tqex_group_key_state_create");
        auto group_key_create_bounded =
            LoadOptionalSymbol<GroupKeyCreateBoundedFunction>(
                handle, bounded_group_key,
                "tqex_group_key_state_create_bounded");
        auto group_key_encode_batch = LoadOptionalSymbol<GroupKeyEncodeBatchFunction>(
            handle, requirements.group_key, "tqex_group_key_state_encode_batch");
        auto group_key_lookup_batch = LoadOptionalSymbol<GroupKeyLookupBatchFunction>(
            handle, requirements.group_key,
            "tqex_group_key_state_lookup_batch");
        auto group_key_active_group_count =
            LoadOptionalSymbol<GroupKeyActiveGroupCountFunction>(
                handle, requirements.group_key, "tqex_group_key_active_group_count");
        auto group_key_null_group_id = LoadOptionalSymbol<GroupKeyNullGroupIdFunction>(
            handle, requirements.group_key, "tqex_group_key_null_group_id");
        auto group_key_current_payload_bytes =
            LoadOptionalSymbol<GroupKeyPayloadBytesFunction>(
                handle, bounded_group_key,
                "tqex_group_key_state_current_payload_bytes");
        auto group_key_peak_payload_bytes =
            LoadOptionalSymbol<GroupKeyPayloadBytesFunction>(
                handle, bounded_group_key,
                "tqex_group_key_state_peak_payload_bytes");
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
                handle, any_composite_group_key,
                "tqex_composite_group_key_c_api_version");
        auto composite_group_key_available =
            LoadOptionalSymbol<CompositeGroupKeyAvailableFunction>(
                handle, any_composite_group_key,
                "tqex_composite_group_key_backend_available");
        auto composite_group_key_create =
            LoadOptionalSymbol<CompositeGroupKeyCreateFunction>(
                handle, requirements.composite_group_key,
                "tqex_composite_group_key_state_create");
        auto composite_group_key_create_bounded =
            LoadOptionalSymbol<CompositeGroupKeyCreateBoundedFunction>(
                handle, requirements.bounded_composite_group_key,
                "tqex_composite_group_key_state_create_bounded");
        auto composite_group_key_create_packed_mixed =
            LoadOptionalSymbol<CompositeGroupKeyCreatePackedMixedFunction>(
                handle, any_composite_group_key,
                "tqex_composite_group_key_state_create_packed_mixed");
        auto composite_group_key_encode_batch =
            LoadOptionalSymbol<CompositeGroupKeyEncodeBatchFunction>(
                handle, any_composite_group_key,
                "tqex_composite_group_key_state_encode_batch");
        auto composite_group_key_active_group_count =
            LoadOptionalSymbol<CompositeGroupKeyActiveGroupCountFunction>(
                handle, any_composite_group_key,
                "tqex_composite_group_key_active_group_count");
        auto composite_group_key_current_string_bytes =
            LoadOptionalSymbol<CompositeGroupKeyCountFunction>(
                handle, requirements.bounded_composite_group_key,
                "tqex_composite_group_key_current_string_bytes");
        auto composite_group_key_current_payload_bytes =
            LoadOptionalSymbol<CompositeGroupKeyCountFunction>(
                handle, requirements.bounded_composite_group_key,
                "tqex_composite_group_key_current_live_payload_bytes");
        auto composite_group_key_peak_payload_bytes =
            LoadOptionalSymbol<CompositeGroupKeyCountFunction>(
                handle, requirements.bounded_composite_group_key,
                "tqex_composite_group_key_peak_live_payload_bytes");
        auto composite_group_key_export_dense_component =
            LoadOptionalSymbol<CompositeGroupKeyExportDenseComponentFunction>(
                handle, any_composite_group_key,
                "tqex_composite_group_key_state_export_dense_component");
        auto composite_group_key_export_dense_string_component =
            LoadOptionalSymbol<CompositeGroupKeyExportDenseStringComponentFunction>(
                handle, any_composite_group_key,
                "tqex_composite_group_key_state_export_dense_string_component");
        auto composite_group_key_export_selected_dense_component =
            LoadOptionalSymbol<CompositeGroupKeyExportSelectedDenseComponentFunction>(
                handle, any_composite_group_key,
                "tqex_composite_group_key_state_export_selected_dense_component");
        auto composite_group_key_export_selected_dense_string_component =
            LoadOptionalSymbol<CompositeGroupKeyExportSelectedDenseStringComponentFunction>(
                handle, any_composite_group_key,
                "tqex_composite_group_key_state_export_selected_dense_string_component");
        auto composite_group_key_export_selected_dense_dictionary_codes =
            LoadOptionalSymbol<CompositeGroupKeyExportSelectedDenseDictionaryCodesFunction>(
                handle, any_composite_group_key,
                "tqex_composite_group_key_state_export_selected_dense_dictionary_codes");
        auto composite_group_key_destroy =
            LoadOptionalSymbol<CompositeGroupKeyDestroyFunction>(
                handle, any_composite_group_key,
                "tqex_composite_group_key_state_destroy");
        auto representative_payload_version =
            LoadOptionalSymbol<RepresentativePayloadVersionFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_c_api_version");
        auto representative_payload_available =
            LoadOptionalSymbol<RepresentativePayloadAvailableFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_backend_available");
        auto representative_payload_create =
            LoadOptionalSymbol<RepresentativePayloadCreateFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_state_create_bounded");
        auto representative_payload_capture =
            LoadOptionalSymbol<RepresentativePayloadCaptureFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_state_capture_batch");
        auto representative_payload_finalize_validation =
            LoadOptionalSymbol<RepresentativePayloadFinalizeValidationFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_state_finalize_validation");
        auto representative_payload_active_group_count =
            LoadOptionalSymbol<RepresentativePayloadCountFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_active_group_count");
        auto representative_payload_current_string_bytes =
            LoadOptionalSymbol<RepresentativePayloadCountFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_current_string_bytes");
        auto representative_payload_current_live_payload_bytes =
            LoadOptionalSymbol<RepresentativePayloadCountFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_current_live_payload_bytes");
        auto representative_payload_peak_live_payload_bytes =
            LoadOptionalSymbol<RepresentativePayloadCountFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_peak_live_payload_bytes");
        auto representative_payload_export_dense_component =
            LoadOptionalSymbol<RepresentativePayloadExportDenseComponentFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_state_export_dense_component");
        auto representative_payload_export_dense_string_component =
            LoadOptionalSymbol<RepresentativePayloadExportDenseStringComponentFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_state_export_dense_string_component");
        auto representative_payload_export_selected =
            LoadOptionalSymbol<RepresentativePayloadExportSelectedFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_state_export_selected");
        auto representative_payload_selected_export_component_view =
            LoadOptionalSymbol<
                RepresentativePayloadSelectedExportComponentViewFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_selected_export_component_view");
        auto representative_payload_selected_export_destroy =
            LoadOptionalSymbol<
                RepresentativePayloadSelectedExportDestroyFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_selected_export_destroy");
        auto representative_payload_destroy =
            LoadOptionalSymbol<RepresentativePayloadDestroyFunction>(
                handle, requirements.representative_payload,
                "tqex_representative_payload_state_destroy");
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
        auto string_evaluate_dictionary_batch =
            LoadOptionalSymbol<StringEvaluateDictionaryBatchFunction>(
                handle,
                requirements.string_filter && requirements.string_dictionary,
                "tqex_string_state_evaluate_dictionary_batch");
        auto string_append_bool = LoadOptionalSymbol<StringAppendBoolFunction>(
            handle, requirements.string_append_bool,
            "tqex_string_state_evaluate_batch_append_bool_column");
        auto string_destroy = LoadOptionalSymbol<StringDestroyFunction>(
            handle, string_features, "tqex_string_state_destroy");
        auto string_transform_version =
            LoadOptionalSymbol<StringTransformVersionFunction>(
                handle, string_transform_features,
                "tqex_string_transform_c_api_version");
        auto string_transform_available =
            LoadOptionalSymbol<StringTransformAvailableFunction>(
                handle, string_transform_features,
                "tqex_string_transform_backend_available");
        auto string_transform_create =
            LoadOptionalSymbol<StringTransformCreateFunction>(
                handle, string_transform_features,
                "tqex_string_transform_state_create");
        auto string_transform_evaluate_batch =
            LoadOptionalSymbol<StringTransformEvaluateBatchFunction>(
                handle, string_transform_features,
                "tqex_string_transform_state_evaluate_batch");
        auto string_transform_evaluate_dictionary_batch =
            LoadOptionalSymbol<StringTransformEvaluateDictionaryBatchFunction>(
                handle,
                string_transform_dictionary_lut_features,
                "tqex_string_transform_state_evaluate_dictionary_batch");
        auto string_transform_prepare_dictionary_result =
            LoadOptionalSymbol<
                StringTransformPrepareDictionaryResultFunction>(
                handle, string_transform_dictionary_result_features,
                "tqex_string_transform_state_prepare_dictionary_result");
        auto string_transform_dictionary_apply_codes_batch =
            LoadOptionalSymbol<StringTransformDictionaryApplyBatchFunction>(
                handle, string_transform_dictionary_result_features,
                "tqex_string_transform_dictionary_result_apply_codes_batch");
        auto string_transform_dictionary_apply_source_lengths_batch =
            LoadOptionalSymbol<StringTransformDictionaryApplyBatchFunction>(
                handle, string_transform_dictionary_result_features,
                "tqex_string_transform_dictionary_result_apply_source_lengths_batch");
        auto string_transform_dictionary_result_info =
            LoadOptionalSymbol<StringTransformDictionaryInfoFunction>(
                handle, string_transform_dictionary_result_features,
                "tqex_string_transform_dictionary_result_info");
        auto string_transform_dictionary_export_selected =
            LoadOptionalSymbol<
                StringTransformDictionaryExportSelectedFunction>(
                handle, string_transform_dictionary_result_features,
                "tqex_string_transform_dictionary_result_export_selected");
        auto string_transform_dictionary_selected_view =
            LoadOptionalSymbol<
                StringTransformDictionarySelectedViewFunction>(
                handle, string_transform_dictionary_result_features,
                "tqex_string_transform_dictionary_selected_export_view");
        auto string_transform_dictionary_selected_destroy =
            LoadOptionalSymbol<
                StringTransformDictionarySelectedDestroyFunction>(
                handle, string_transform_dictionary_result_features,
                "tqex_string_transform_dictionary_selected_export_destroy");
        auto string_transform_dictionary_result_destroy =
            LoadOptionalSymbol<
                StringTransformDictionaryResultDestroyFunction>(
                handle, string_transform_dictionary_result_features,
                "tqex_string_transform_dictionary_result_destroy");
        auto string_transform_destroy =
            LoadOptionalSymbol<StringTransformDestroyFunction>(
                handle, string_transform_features,
                "tqex_string_transform_state_destroy");
        auto string_case_version = LoadOptionalSymbol<StringCaseVersionFunction>(
            handle, string_case_features, "tqex_string_case_c_api_version");
        auto string_case_available = LoadOptionalSymbol<StringCaseAvailableFunction>(
            handle, string_case_features,
            "tqex_string_case_backend_available");
        auto string_case_create = LoadOptionalSymbol<StringCaseCreateFunction>(
            handle, string_case_features, "tqex_string_case_state_create");
        auto string_case_evaluate_batch =
            LoadOptionalSymbol<StringCaseEvaluateBatchFunction>(
                handle, requirements.string_case,
                "tqex_string_case_state_evaluate_batch");
        auto string_case_prepare_dictionary_result =
            LoadOptionalSymbol<StringCasePrepareDictionaryResultFunction>(
                handle, string_case_features,
                "tqex_string_case_state_prepare_dictionary_result");
        auto string_case_dictionary_apply_codes_batch =
            LoadOptionalSymbol<StringCaseDictionaryApplyBatchFunction>(
                handle, string_case_features,
                "tqex_string_case_dictionary_result_apply_codes_batch");
        auto string_case_dictionary_result_info =
            LoadOptionalSymbol<StringCaseDictionaryInfoFunction>(
                handle, string_case_features,
                "tqex_string_case_dictionary_result_info");
        auto string_case_dictionary_export_selected =
            LoadOptionalSymbol<StringCaseDictionaryExportSelectedFunction>(
                handle, string_case_features,
                "tqex_string_case_dictionary_result_export_selected");
        auto string_case_dictionary_selected_view =
            LoadOptionalSymbol<StringCaseDictionarySelectedViewFunction>(
                handle, string_case_features,
                "tqex_string_case_dictionary_selected_export_view");
        auto string_case_dictionary_selected_destroy =
            LoadOptionalSymbol<StringCaseDictionarySelectedDestroyFunction>(
                handle, string_case_features,
                "tqex_string_case_dictionary_selected_export_destroy");
        auto string_case_dictionary_result_destroy =
            LoadOptionalSymbol<StringCaseDictionaryResultDestroyFunction>(
                handle, string_case_features,
                "tqex_string_case_dictionary_result_destroy");
        auto string_case_destroy = LoadOptionalSymbol<StringCaseDestroyFunction>(
            handle, string_case_features, "tqex_string_case_state_destroy");
        auto sort_version = LoadOptionalSymbol<SortVersionFunction>(
            handle, requirements.sort, "tqex_sort_c_api_version");
        auto sort_available = LoadOptionalSymbol<SortAvailableFunction>(
            handle, requirements.sort, "tqex_sort_backend_available");
        auto sort_row_indices = LoadOptionalSymbol<SortRowIndicesFunction>(
            handle, requirements.sort, "tqex_sort_row_indices");
        auto sort_row_indices_batch = LoadOptionalSymbol<SortRowIndicesBatchFunction>(
            handle, requirements.sort, "tqex_sort_row_indices_batch");
        auto bounded_sort_row_indices_batch =
            LoadOptionalSymbol<BoundedSortRowIndicesBatchFunction>(
                handle, requirements.sort,
                "tqex_sort_bounded_row_indices_batch");
        auto row_topn_bind_dictionary =
            LoadOptionalSymbol<RowTopNBindDictionaryFunction>(
                handle, requirements.sort,
                "tqex_row_topn_state_bind_dictionary");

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

        if (!batch_version || !batch_create || !batch_add_column || !batch_append_scalar ||
            !batch_destroy ||
            !batch_device_index || !batch_reset_selection ||
            !batch_intersect_selection_bool_slot) {
            missing_required("aggregate/batch");
        }
        if (candidate_ok && string_batch_features && !batch_add_string_column) {
            missing_required("string batch columns");
        }
        if (candidate_ok && persistent_hash_join_features &&
            (!batch_row_count || !batch_column_count || !batch_device_index)) {
            missing_required("persistent hash join batch metadata");
        }
        if (candidate_ok && string_dictionary_features &&
            (!batch_row_count || !batch_column_count ||
             !batch_device_index)) {
            missing_required("VARCHAR dictionary batch metadata");
        }
        if (candidate_ok && requirements.standard_aggregate &&
            (!version || !available || !create || !update || !update_batch ||
             !update_many_batch || !finalize || !destroy)) {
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
        if (candidate_ok && requirements.dictionary_count_once &&
            (!dictionary_count_once_version ||
             !dictionary_count_once_available ||
             !dictionary_count_once_export_ordered_window)) {
            missing_required("dictionary count-once");
        }
        if (candidate_ok && requirements.dictionary_count_once &&
            dictionary_count_once_version() !=
                TQEX_DICTIONARY_COUNT_ONCE_C_API_VERSION) {
            reject("unsupported TQEX dictionary count-once C API version " +
                   std::to_string(dictionary_count_once_version()));
        }
        if (candidate_ok && requirements.dictionary_count_once) {
            std::array<char,
                       TQEX_DICTIONARY_COUNT_ONCE_C_API_ERROR_CAPACITY>
                dictionary_count_health_error {};
            if (!dictionary_count_once_available(
                    device_index, dictionary_count_health_error.data(),
                    dictionary_count_health_error.size())) {
                reject(dictionary_count_health_error.data());
            }
        }
        if (candidate_ok && requirements.numeric_pair_count_window &&
            (!numeric_pair_count_window_version ||
             !numeric_pair_count_window_available ||
             !numeric_pair_count_window_export)) {
            missing_required("numeric pair count window");
        }
        if (candidate_ok && requirements.numeric_pair_count_window &&
            numeric_pair_count_window_version() !=
                TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API_VERSION) {
            reject("unsupported TQEX numeric pair count window C API version " +
                   std::to_string(numeric_pair_count_window_version()));
        }
        if (candidate_ok && requirements.numeric_pair_count_window) {
            std::array<char,
                       TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API_ERROR_CAPACITY>
                numeric_pair_health_error {};
            if (!numeric_pair_count_window_available(
                    device_index, numeric_pair_health_error.data(),
                    numeric_pair_health_error.size())) {
                reject(numeric_pair_health_error[0]
                           ? string(numeric_pair_health_error.data())
                           : "numeric pair count window device is unavailable");
            }
        }
        if (candidate_ok && requirements.multi_key_count_once &&
            (!multi_key_count_once_version ||
             !multi_key_count_once_available ||
             !multi_key_count_once_export)) {
            missing_required("multi-key count-once");
        }
        if (candidate_ok && requirements.multi_key_count_once &&
            multi_key_count_once_version() !=
                TQEX_MULTI_KEY_COUNT_ONCE_C_API_VERSION) {
            reject("unsupported TQEX multi-key count-once C API version " +
                   std::to_string(multi_key_count_once_version()));
        }
        if (candidate_ok && requirements.multi_key_count_once) {
            std::array<char,
                       TQEX_MULTI_KEY_COUNT_ONCE_C_API_ERROR_CAPACITY>
                multi_key_health_error {};
            if (!multi_key_count_once_available(
                    device_index, multi_key_health_error.data(),
                    multi_key_health_error.size())) {
                reject(multi_key_health_error[0]
                           ? string(multi_key_health_error.data())
                           : "multi-key count-once device is unavailable");
            }
        }
        if (candidate_ok && requirements.temporal_count_once &&
            (!temporal_count_once_version ||
             !temporal_count_once_available || !temporal_count_once_export)) {
            missing_required("temporal count-once");
        }
        if (candidate_ok && requirements.temporal_count_once &&
            temporal_count_once_version() !=
                TQEX_TEMPORAL_COUNT_ONCE_C_API_VERSION) {
            reject("unsupported TQEX temporal count-once C API version " +
                   std::to_string(temporal_count_once_version()));
        }
        if (candidate_ok && requirements.temporal_count_once) {
            std::array<char, TQEX_TEMPORAL_COUNT_ONCE_C_API_ERROR_CAPACITY>
                temporal_health_error {};
            if (!temporal_count_once_available(
                    device_index, temporal_health_error.data(),
                    temporal_health_error.size())) {
                reject(temporal_health_error[0]
                           ? string(temporal_health_error.data())
                           : "temporal count-once device is unavailable");
            }
        }
        if (candidate_ok && string_dictionary_features &&
            (!string_dictionary_version || !string_dictionary_available ||
             !string_dictionary_create || !string_dictionary_update_batch ||
             !string_dictionary_finalize || !string_dictionary_attach_batch ||
             !string_dictionary_estimate_live_payload ||
             !string_dictionary_domain_info ||
             !string_dictionary_export_selected ||
             !string_dictionary_selected_view ||
             !string_dictionary_selected_destroy ||
             !string_dictionary_phase || !string_dictionary_device_index ||
             !string_dictionary_row_count ||
             !string_dictionary_category_count ||
             !string_dictionary_current_string_bytes ||
             !string_dictionary_current_live_payload_bytes ||
             !string_dictionary_peak_live_payload_bytes ||
             !string_dictionary_destroy)) {
            missing_required("VARCHAR dictionary");
        }
        if (candidate_ok && string_dictionary_features &&
            string_dictionary_version() !=
                TQEX_STRING_DICTIONARY_C_API_VERSION) {
            reject("unsupported TQEX VARCHAR dictionary C API version " +
                   std::to_string(string_dictionary_version()));
        }
        if (candidate_ok && query_check) {
            auto count_devices = reinterpret_cast<int (*)(int *)>(dlsym(handle, "hipGetDeviceCount"));
            int devices = 0;
            if (!count_devices) query_check = nullptr; // Original availability contract, e.g. a mock module.
            else if (count_devices(&devices) != 0 || device_index < 0 || device_index >= devices)
                reject("ROCm device index unavailable");
        }
        if (candidate_ok && string_dictionary_features && !query_check) {
            std::array<char, TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY>
                dictionary_health_error {};
            if (!string_dictionary_available(
                    device_index, dictionary_health_error.data(),
                    dictionary_health_error.size())) {
                reject(dictionary_health_error.data());
            }
        }
        if (candidate_ok && requirements.grouped_aggregate &&
            (!grouped_version || !grouped_available || !grouped_create ||
             !grouped_create_bounded || !grouped_reserve ||
             !grouped_active_group_count || !grouped_allocated_group_capacity ||
             !grouped_max_group_count || !grouped_update ||
             !grouped_update_batch || !grouped_update_many_batch ||
             !grouped_gather_batch ||
             !grouped_gather_sum_greater_than_batch ||
             !grouped_finalize || !grouped_select_topn ||
             !grouped_select_filtered_topn ||
             !grouped_finalize_selected ||
             !grouped_distinct_once_create_batch ||
             !grouped_distinct_once_group_count ||
             !grouped_distinct_once_export_count_ordered ||
             !grouped_distinct_once_destroy || !grouped_destroy)) {
            missing_required("grouped aggregate");
        }
        if (candidate_ok &&
            requirements.grouped_dictionary_distinct_once &&
            (!grouped_version || !grouped_available ||
             !grouped_dictionary_distinct_once_create_batch ||
             !grouped_dictionary_distinct_once_row_count ||
             !grouped_dictionary_distinct_once_export_count ||
             !grouped_dictionary_distinct_once_destroy)) {
            missing_required("grouped dictionary distinct-once");
        }
        if (candidate_ok && requirements.grouped_ordered_topn &&
            (!grouped_estimate_ordered_topn_workspace ||
             !grouped_select_ordered_topn)) {
            missing_required("grouped ordered Top-N");
        }
        if (candidate_ok && any_grouped_aggregate &&
            grouped_version() != TQEX_GROUPED_AGGREGATE_C_API_VERSION) {
            reject("unsupported TQEX grouped aggregate C API version " +
                   std::to_string(grouped_version()));
        }
        if (candidate_ok && any_grouped_aggregate) {
            std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> grouped_health_error {};
            if (!grouped_available(device_index, grouped_health_error.data(),
                                  grouped_health_error.size())) {
                reject(grouped_health_error.data());
            }
        }
        if (candidate_ok && requirements.grouped_topn_pipeline &&
            (!grouped_topn_pipeline_version ||
             !grouped_topn_pipeline_available ||
             !grouped_topn_pipeline_create ||
             !grouped_topn_pipeline_prepare ||
             !grouped_topn_pipeline_capture ||
             !grouped_topn_pipeline_replay ||
             !grouped_topn_pipeline_export ||
             !grouped_topn_pipeline_metrics ||
             !grouped_topn_pipeline_destroy)) {
            missing_required("grouped Top-N pipeline");
        }
        if (candidate_ok && requirements.grouped_topn_pipeline &&
            grouped_topn_pipeline_version() !=
                TQEX_GROUPED_TOPN_PIPELINE_C_API_VERSION) {
            reject("unsupported TQEX grouped Top-N pipeline C API version " +
                   std::to_string(grouped_topn_pipeline_version()));
        }
        if (candidate_ok && requirements.grouped_topn_pipeline) {
            std::array<char,
                       TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY>
                pipeline_health_error {};
            if (!grouped_topn_pipeline_available(
                    device_index, pipeline_health_error.data(),
                    pipeline_health_error.size())) {
                const string detail = pipeline_health_error[0]
                                          ? string(pipeline_health_error.data())
                                          : "requested device is unavailable";
                reject("TQEX grouped Top-N pipeline backend health check failed: " +
                       detail);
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
            (!group_key_version || !group_key_available ||
             !group_key_unique_count_create_batch ||
             !group_key_unique_count_create_batch_proven_zero_based_domain ||
             !group_key_unique_count_valid_group_count ||
             !group_key_unique_count_has_null ||
             !group_key_unique_count_null_count ||
             !group_key_unique_count_export ||
             !group_key_unique_count_export_ordered ||
             !group_key_unique_count_export_ordered_window ||
             !group_key_unique_count_destroy || !group_key_create ||
             !group_key_encode_batch || !group_key_active_group_count ||
             !group_key_lookup_batch ||
             !group_key_null_group_id || !group_key_select_topn ||
             !group_key_export_dense_keys ||
             !group_key_export_dense_strings ||
             !group_key_destroy)) {
            missing_required("group key");
        }
        if (candidate_ok && bounded_group_key &&
            (!group_key_create_bounded ||
             !group_key_current_payload_bytes ||
             !group_key_peak_payload_bytes)) {
            missing_required("bounded group key");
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
        if (candidate_ok && any_composite_group_key &&
            (!composite_group_key_version || !composite_group_key_available ||
             !composite_group_key_encode_batch ||
             !composite_group_key_active_group_count ||
             !composite_group_key_export_dense_component ||
             !composite_group_key_export_dense_string_component ||
             !composite_group_key_export_selected_dense_component ||
             !composite_group_key_export_selected_dense_string_component ||
             !composite_group_key_destroy)) {
            missing_required("composite group key");
        }
        if (candidate_ok && requirements.composite_group_key &&
            !composite_group_key_create) {
            missing_required("unbounded composite group key");
        }
        if (candidate_ok && requirements.bounded_composite_group_key &&
            (!composite_group_key_create_bounded ||
             !composite_group_key_current_string_bytes ||
             !composite_group_key_current_payload_bytes ||
             !composite_group_key_peak_payload_bytes)) {
            missing_required("bounded composite group key");
        }
        if (candidate_ok && requirements.bounded_composite_group_key &&
            composite_group_key_version() !=
                TQEX_COMPOSITE_GROUP_KEY_C_API_VERSION) {
            reject("unsupported TQEX composite group key C API version " +
                   std::to_string(composite_group_key_version()));
        }
        if (candidate_ok && requirements.composite_group_key &&
            (composite_group_key_version() < 2u ||
             composite_group_key_version() >
                 TQEX_COMPOSITE_GROUP_KEY_C_API_VERSION)) {
            reject("unsupported TQEX composite group key C API version " +
                   std::to_string(composite_group_key_version()));
        }
        if (candidate_ok && any_composite_group_key) {
            std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY>
                composite_group_key_health_error {};
            if (!composite_group_key_available(
                    device_index, composite_group_key_health_error.data(),
                    composite_group_key_health_error.size())) {
                reject(composite_group_key_health_error.data());
            }
        }
        if (candidate_ok && requirements.representative_payload &&
            (!representative_payload_version ||
             !representative_payload_available ||
             !representative_payload_create ||
             !representative_payload_capture ||
             !representative_payload_finalize_validation ||
             !representative_payload_active_group_count ||
             !representative_payload_current_string_bytes ||
             !representative_payload_current_live_payload_bytes ||
             !representative_payload_peak_live_payload_bytes ||
             !representative_payload_export_dense_component ||
             !representative_payload_export_dense_string_component ||
             !representative_payload_export_selected ||
             !representative_payload_selected_export_component_view ||
             !representative_payload_selected_export_destroy ||
             !representative_payload_destroy)) {
            reject("LibTorch backend " + candidate +
                   " is missing required representative payload TQEX C API symbols");
        }
        if (candidate_ok && requirements.representative_payload &&
            representative_payload_version() !=
                TQEX_REPRESENTATIVE_PAYLOAD_C_API_VERSION) {
            reject("LibTorch backend " + candidate +
                   " has unsupported representative payload TQEX C API version " +
                   std::to_string(representative_payload_version()));
        }
        if (candidate_ok && requirements.representative_payload) {
            std::array<char,
                       TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY>
                representative_payload_health_error {};
            if (!representative_payload_available(
                    device_index, representative_payload_health_error.data(),
                    representative_payload_health_error.size())) {
                const string detail = representative_payload_health_error[0]
                                          ? string(representative_payload_health_error.data())
                                          : "requested device is unavailable";
                reject("LibTorch backend " + candidate +
                       " representative payload health check failed: " + detail);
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
        if (candidate_ok && any_hash_join &&
            (!hash_join_version || !hash_join_available)) {
            missing_required("hash join");
        }
        if (candidate_ok && requirements.hash_join_batch_project &&
            !hash_join_execute_batch_project) {
            missing_required("hash join batch project");
        }
        if (candidate_ok && persistent_hash_join_features &&
            (!hash_join_state_create || !hash_join_state_build_update_batch ||
             !hash_join_state_finalize_build ||
             !hash_join_state_build_row_count ||
             !hash_join_state_allocated_build_capacity ||
             !hash_join_state_index_run_count ||
             !hash_join_state_current_payload_bytes ||
             !hash_join_state_peak_payload_bytes || !hash_join_state_destroy)) {
            missing_required("persistent hash join");
        }
        if (candidate_ok && requirements.persistent_hash_join &&
            (!hash_join_state_create_bounded ||
             !hash_join_state_probe_batch_project ||
             !hash_join_state_probe_batch_project_bounded)) {
            missing_required("persistent probe-output hash join");
        }
        if (candidate_ok && requirements.persistent_hash_join_build_output &&
            (!hash_join_state_create_build_output_bounded ||
             !hash_join_state_accumulate_build_matches ||
             !hash_join_state_finalize_build_matches ||
             !hash_join_state_project_matched_build_window)) {
            missing_required("persistent build-output hash join");
        }
        if (candidate_ok && requirements.persistent_hash_join_build_output &&
            hash_join_version() != TQEX_HASH_JOIN_C_API_VERSION) {
            reject("unsupported TQEX hash join C API version " +
                   std::to_string(hash_join_version()));
        }
        if (candidate_ok && any_hash_join &&
            (hash_join_version() < 6u ||
             hash_join_version() > TQEX_HASH_JOIN_C_API_VERSION)) {
            reject("unsupported TQEX hash join C API version " +
                   std::to_string(hash_join_version()));
        }
        if (candidate_ok && any_hash_join) {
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
        if (candidate_ok && requirements.string_filter &&
            requirements.string_dictionary &&
            !string_evaluate_dictionary_batch) {
            missing_required("string dictionary predicate LUT");
        }
        if (candidate_ok && requirements.string_append_bool && !string_append_bool) {
            missing_required("string append bool");
        }
        if (candidate_ok && string_features &&
            string_version() != TQEX_STRING_C_API_VERSION) {
            reject("unsupported TQEX string C API version " + std::to_string(string_version()));
        }
        if (candidate_ok && string_transform_features &&
            (!string_transform_version || !string_transform_available ||
             !string_transform_create || !string_transform_evaluate_batch ||
             !string_transform_destroy || !batch_column_count ||
             !batch_device_index)) {
            missing_required("string transform");
        }
        if (candidate_ok && string_transform_features &&
            string_transform_version() != TQEX_STRING_TRANSFORM_C_API_VERSION) {
            reject("unsupported TQEX string transform C API version " +
                   std::to_string(string_transform_version()));
        }
        if (candidate_ok &&
            string_transform_dictionary_lut_features &&
            !string_transform_evaluate_dictionary_batch) {
            missing_required("string dictionary transform LUT");
        }
        if (candidate_ok &&
            string_transform_dictionary_result_features &&
            (!string_transform_prepare_dictionary_result ||
             !string_transform_dictionary_apply_codes_batch ||
             !string_transform_dictionary_apply_source_lengths_batch ||
             !string_transform_dictionary_result_info ||
             !string_transform_dictionary_export_selected ||
             !string_transform_dictionary_selected_view ||
             !string_transform_dictionary_selected_destroy ||
             !string_transform_dictionary_result_destroy)) {
            missing_required("string transform dictionary result");
        }
        if (candidate_ok && string_transform_features) {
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
        if (candidate_ok && string_case_features &&
            (!string_case_version || !string_case_available ||
             !string_case_create || !string_case_destroy ||
             !batch_column_count ||
             !batch_device_index)) {
            missing_required("string CASE");
        }
        if (candidate_ok && requirements.string_case &&
            !string_case_evaluate_batch) {
            missing_required("raw string CASE");
        }
        if (candidate_ok && string_case_dictionary_result_features &&
            (!string_case_prepare_dictionary_result ||
             !string_case_dictionary_apply_codes_batch ||
             !string_case_dictionary_result_info ||
             !string_case_dictionary_export_selected ||
             !string_case_dictionary_selected_view ||
             !string_case_dictionary_selected_destroy ||
             !string_case_dictionary_result_destroy)) {
            missing_required("string CASE dictionary result");
        }
        if (candidate_ok && string_case_features &&
            string_case_version() != TQEX_STRING_CASE_C_API_VERSION) {
            reject("unsupported TQEX string CASE C API version " +
                   std::to_string(string_case_version()));
        }
        if (candidate_ok && string_case_features) {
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
            (!sort_version || !sort_available || !sort_row_indices ||
             !sort_row_indices_batch || !bounded_sort_row_indices_batch ||
             !batch_row_count)) {
            missing_required("sort");
        }
        if (candidate_ok && requirements.sort &&
            sort_version() != TQEX_SORT_C_API_VERSION) {
            reject("unsupported TQEX sort C API version " + std::to_string(sort_version()));
        }
        if (candidate_ok && requirements.sort && !query_check) {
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
        auto opened = shared_ptr<NativeAggregateBackend>(new NativeAggregateBackend(
            handle, create, update, update_batch, update_many_batch, finalize,
            destroy, batch_create,
            batch_add_column, batch_append_scalar, batch_add_string_column,
            batch_destroy, batch_row_count,
            batch_column_count, batch_device_index,
            batch_export_selection, batch_reset_selection,
            batch_intersect_selection_bool_slot,
            dictionary_count_once_export_ordered_window,
            string_dictionary_version, string_dictionary_available,
            string_dictionary_create, string_dictionary_update_batch,
            string_dictionary_finalize, string_dictionary_attach_batch,
            string_dictionary_estimate_live_payload,
            string_dictionary_domain_info,
            string_dictionary_export_selected,
            string_dictionary_selected_view,
            string_dictionary_selected_destroy,
            string_dictionary_phase, string_dictionary_device_index,
            string_dictionary_row_count, string_dictionary_category_count,
            string_dictionary_current_string_bytes,
            string_dictionary_current_live_payload_bytes,
            string_dictionary_peak_live_payload_bytes,
            string_dictionary_destroy, grouped_create,
            grouped_create_bounded, grouped_reserve, grouped_active_group_count,
            grouped_allocated_group_capacity, grouped_max_group_count, grouped_update,
            grouped_update_batch, grouped_update_many_batch, grouped_gather_batch,
            grouped_gather_sum_greater_than_batch, grouped_finalize,
            grouped_select_topn,
            grouped_select_filtered_topn,
            grouped_estimate_ordered_topn_workspace,
            grouped_select_ordered_topn,
            grouped_finalize_selected,
            grouped_distinct_once_create_batch,
            grouped_distinct_once_group_count,
            grouped_distinct_once_export_count_ordered,
            grouped_distinct_once_destroy,
            grouped_dictionary_distinct_once_create_batch,
            grouped_dictionary_distinct_once_row_count,
            grouped_dictionary_distinct_once_export_count,
            grouped_dictionary_distinct_once_destroy, grouped_destroy,
            grouped_topn_pipeline_create, grouped_topn_pipeline_prepare,
            grouped_topn_pipeline_capture, grouped_topn_pipeline_replay,
            grouped_topn_pipeline_export, grouped_topn_pipeline_metrics,
            grouped_topn_pipeline_destroy,
            grouped_string_min_create, grouped_string_min_reserve,
            grouped_string_min_update_batch,
            grouped_string_min_finalize_selected,
            grouped_string_min_destroy, group_key_version,
            group_key_available, group_key_unique_count_create_batch,
            group_key_unique_count_create_batch_proven_zero_based_domain,
            group_key_unique_count_valid_group_count,
            group_key_unique_count_has_null,
            group_key_unique_count_null_count,
            group_key_unique_count_export,
            group_key_unique_count_export_ordered,
            group_key_unique_count_export_ordered_window,
            group_key_unique_count_destroy, group_key_create,
            group_key_create_bounded, group_key_encode_batch,
            group_key_lookup_batch,
            group_key_active_group_count, group_key_null_group_id,
            group_key_current_payload_bytes,
            group_key_peak_payload_bytes, group_key_select_topn,
            group_key_export_dense_keys,
            group_key_export_dense_strings, group_key_destroy,
            composite_group_key_version, composite_group_key_available,
            composite_group_key_create, composite_group_key_create_bounded,
            composite_group_key_encode_batch,
            composite_group_key_active_group_count,
            composite_group_key_current_string_bytes,
            composite_group_key_current_payload_bytes,
            composite_group_key_peak_payload_bytes,
            composite_group_key_export_dense_component,
            composite_group_key_export_dense_string_component,
            composite_group_key_export_selected_dense_component,
            composite_group_key_export_selected_dense_string_component,
            composite_group_key_destroy,
            representative_payload_create,
            representative_payload_capture,
            representative_payload_finalize_validation,
            representative_payload_active_group_count,
            representative_payload_current_string_bytes,
            representative_payload_current_live_payload_bytes,
            representative_payload_peak_live_payload_bytes,
            representative_payload_export_dense_component,
            representative_payload_export_dense_string_component,
            representative_payload_export_selected,
            representative_payload_selected_export_component_view,
            representative_payload_selected_export_destroy,
            representative_payload_destroy,
            linear_create, linear_create_filtered, linear_update, linear_update_batch,
            linear_update_batch_filtered, linear_finalize, linear_destroy,
            decimal_affine_create,
            decimal_affine_update_batch, decimal_affine_finalize, decimal_affine_destroy,
            filter_create, filter_evaluate_batch, filter_destroy,
            expression_create, expression_evaluate_batch, expression_destroy,
            fused_expression_version, fused_expression_create,
            fused_expression_evaluate_batch, fused_expression_destroy,
            string_distinct_create, string_distinct_update_batch, string_distinct_finalize,
            string_distinct_destroy, string_create, string_evaluate_batch,
            string_evaluate_dictionary_batch, string_append_bool,
            string_destroy, string_transform_create,
            string_transform_evaluate_batch,
            string_transform_evaluate_dictionary_batch,
            string_transform_destroy,
            string_case_create, string_case_evaluate_batch,
            string_case_destroy,
            hash_join_version, hash_join_available,
            hash_join_execute_batch_project, hash_join_state_create,
            hash_join_state_create_bounded,
            hash_join_state_create_build_output_bounded,
            hash_join_state_build_update_batch, hash_join_state_finalize_build,
            hash_join_state_probe_batch_project,
            hash_join_state_probe_batch_project_bounded,
            hash_join_state_accumulate_build_matches,
            hash_join_state_finalize_build_matches,
            hash_join_state_project_matched_build_window,
            hash_join_state_build_row_count,
            hash_join_state_allocated_build_capacity,
            hash_join_state_index_run_count,
            hash_join_state_current_payload_bytes,
            hash_join_state_peak_payload_bytes, hash_join_state_destroy,
            sort_row_indices, sort_row_indices_batch,
            bounded_sort_row_indices_batch, row_topn_bind_dictionary,
            device_index, candidate));
        opened->string_transform_prepare_dictionary_result =
            string_transform_prepare_dictionary_result;
        opened->string_transform_dictionary_apply_codes_batch =
            string_transform_dictionary_apply_codes_batch;
        opened->string_transform_dictionary_apply_source_lengths_batch =
            string_transform_dictionary_apply_source_lengths_batch;
        opened->string_transform_dictionary_result_info =
            string_transform_dictionary_result_info;
        opened->string_transform_dictionary_export_selected =
            string_transform_dictionary_export_selected;
        opened->string_transform_dictionary_selected_view =
            string_transform_dictionary_selected_view;
        opened->string_transform_dictionary_selected_destroy =
            string_transform_dictionary_selected_destroy;
        opened->string_transform_dictionary_result_destroy =
            string_transform_dictionary_result_destroy;
        opened->string_case_prepare_dictionary_result =
            string_case_prepare_dictionary_result;
        opened->string_case_dictionary_apply_codes_batch =
            string_case_dictionary_apply_codes_batch;
        opened->string_case_dictionary_result_info =
            string_case_dictionary_result_info;
        opened->string_case_dictionary_export_selected =
            string_case_dictionary_export_selected;
        opened->string_case_dictionary_selected_view =
            string_case_dictionary_selected_view;
        opened->string_case_dictionary_selected_destroy =
            string_case_dictionary_selected_destroy;
        opened->string_case_dictionary_result_destroy =
            string_case_dictionary_result_destroy;
        opened->composite_group_key_export_selected_dense_dictionary_codes =
            composite_group_key_export_selected_dense_dictionary_codes;
        opened->composite_group_key_create_packed_mixed =
            composite_group_key_create_packed_mixed;
        opened->numeric_pair_count_window_export =
            numeric_pair_count_window_export;
        opened->multi_key_count_once_export = multi_key_count_once_export;
        opened->temporal_count_once_export = temporal_count_once_export;
        if (query_check) {
            // Capture the owner, not just symbols: an abandoned plan can never
            // dlclose the module while its worker is in flight.
            const bool sort = requirements.sort;
            *query_check = std::async(std::launch::deferred, [opened, device_index, string_dictionary_available,
                                      sort_available, string_dictionary_features, sort] {
                std::array<char, 1024> message{};
                if ((string_dictionary_features && !string_dictionary_available(device_index, message.data(), message.size())) ||
                    (sort && !sort_available(device_index, message.data(), message.size()))) {
                    throw ExecutorException("GPU backend device check failed: %s", message.data());
                }
            }).share();
            return opened;
        }
        std::lock_guard<std::mutex> guard(native_backend_cache_lock);
        for (auto entry = native_backend_cache.begin();
             entry != native_backend_cache.end();) {
            if (entry->device_index == device_index &&
                entry->requirements_mask == requirements_mask &&
                entry->path == candidate) {
                auto cached = entry->backend.lock();
                if (cached) {
                    return cached;
                }
                entry = native_backend_cache.erase(entry);
                continue;
            }
            ++entry;
        }
        CachedNativeBackend cache_entry;
        cache_entry.device_index = device_index;
        cache_entry.requirements_mask = requirements_mask;
        cache_entry.path = candidate;
        cache_entry.backend = opened;
        native_backend_cache.push_back(std::move(cache_entry));
        return opened;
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

void NativeAggregateBackend::UpdateManyFromBatch(
    tqex_aggregate_state *state, const tqex_batch_state *batch,
    const vector<tqex_aggregate_batch_input> &bindings) const {
    if (!state) {
        throw InvalidInputException(
            "TQEX native aggregate multi-update state must not be null");
    }
    if (!batch) {
        throw InvalidInputException(
            "TQEX native aggregate multi-update batch must not be null");
    }
    if (bindings.empty()) {
        throw InvalidInputException(
            "TQEX native aggregate multi-update requires at least one binding");
    }

    vector<int32_t> seen_input_indices;
    seen_input_indices.reserve(bindings.size());
    for (const auto &binding : bindings) {
        if (binding.input_index < -1) {
            throw InvalidInputException(
                "TQEX native aggregate multi-update input index must be -1 or non-negative");
        }
        if ((binding.input_index == -1 && binding.data_slot != -1) ||
            (binding.input_index >= 0 && binding.data_slot < 0)) {
            throw InvalidInputException(
                "TQEX native aggregate multi-update binding has an invalid data slot");
        }
        if (std::find(seen_input_indices.begin(), seen_input_indices.end(),
                      binding.input_index) != seen_input_indices.end()) {
            throw InvalidInputException(
                "TQEX native aggregate multi-update contains a duplicate input index");
        }
        seen_input_indices.push_back(binding.input_index);
    }

    auto update_many_fn = RequireFeature(
        update_many_batch, "aggregate", "resident multi-update");
    std::array<char, TQEX_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (update_many_fn(state, batch, bindings.data(),
                       NumericCast<int64_t>(bindings.size()), error.data(),
                       error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown resident multi-update failure";
        throw ExecutorException(
            "TQEX native aggregate multi-update failed: " + detail);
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

int32_t NativeAggregateBackend::AppendBatchScalar(
    tqex_batch_state *batch, const tqex_batch_scalar_value &value) const {
    int32_t slot = -1;
    std::array<char, TQEX_BATCH_C_API_ERROR_CAPACITY> error {};
    if (batch_append_scalar(batch, &value, &slot, error.data(), error.size()) != 0 ||
        slot < 0) {
        const string detail =
            error[0] ? string(error.data()) : "unknown batch scalar append failure";
        throw ExecutorException("TQEX resident batch scalar append failed: " + detail);
    }
    return slot;
}

shared_ptr<NativeGroupedDistinctOnceResult>
NativeAggregateBackend::CreateGroupedDistinctOnce(
    const tqex_batch_state *batch, int32_t group_key_slot,
    int32_t distinct_value_slot, int64_t max_input_rows) const {
    if (!batch || group_key_slot < 0 || distinct_value_slot < 0 ||
        max_input_rows <= 0) {
        throw InvalidInputException(
            "TQEX grouped distinct-once creation arguments are invalid");
    }
    auto create_fn = RequireFeature(
        grouped_distinct_once_create_batch, "grouped distinct-once",
        "creation");
    auto destroy_fn = RequireFeature(
        grouped_distinct_once_destroy, "grouped distinct-once",
        "destruction");
    tqex_grouped_distinct_once_result *result = nullptr;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(batch, group_key_slot, distinct_value_slot, max_input_rows,
                  &result, error.data(), error.size()) != 0 ||
        !result) {
        if (result) {
            destroy_fn(result);
        }
        const string detail =
            error[0] ? string(error.data())
                     : "unknown grouped distinct-once creation failure";
        throw ExecutorException(
            "TQEX grouped distinct-once creation failed: " + detail);
    }
    return shared_ptr<NativeGroupedDistinctOnceResult>(
        new NativeGroupedDistinctOnceResult(destroy_fn, result));
}

int64_t NativeAggregateBackend::GroupCount(
    const NativeGroupedDistinctOnceResult &result) const {
    auto count_fn = RequireFeature(
        grouped_distinct_once_group_count, "grouped distinct-once",
        "group-count inspection");
    const auto count = count_fn(result.result);
    if (count < 0) {
        throw ExecutorException(
            "TQEX grouped distinct-once group count is invalid");
    }
    return count;
}

NativeGroupedDistinctOnceView NativeAggregateBackend::ExportCountOrdered(
    const NativeGroupedDistinctOnceResult &result, bool descending,
    bool nulls_first, int64_t limit, int64_t offset) const {
    if (limit < 0 || offset < 0) {
        throw InvalidInputException(
            "TQEX grouped distinct-once LIMIT/OFFSET must be non-negative");
    }
    const auto group_count = GroupCount(result);
    const auto selected =
        std::min<int64_t>(limit, std::max<int64_t>(0, group_count - offset));
    NativeGroupedDistinctOnceView view;
    view.group_keys.resize(NumericCast<idx_t>(selected));
    view.group_key_validity.resize(NumericCast<idx_t>(selected));
    view.distinct_counts.resize(NumericCast<idx_t>(selected));
    if (selected == 0) {
        return view;
    }
    tqex_grouped_distinct_once_order_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    spec.limit = limit;
    spec.offset = offset;
    int64_t rows_written = 0;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    auto export_fn = RequireFeature(
        grouped_distinct_once_export_count_ordered,
        "grouped distinct-once", "count-ordered export");
    if (export_fn(result.result, &spec, view.group_keys.data(),
                  view.group_key_validity.data(),
                  view.distinct_counts.data(), selected, &rows_written,
                  error.data(), error.size()) != 0 ||
        rows_written != selected) {
        const string detail =
            error[0] ? string(error.data())
                     : "grouped distinct-once export row count differs";
        throw ExecutorException(
            "TQEX grouped distinct-once export failed: " + detail);
    }
    return view;
}

NativeDictionaryGroupedCountView
NativeAggregateBackend::ExportDictionaryCountOnceOrderedWindow(
    const tqex_batch_state *batch, int32_t string_slot, bool descending,
    bool nulls_first, int64_t limit, int64_t offset) const {
    if (!batch || string_slot < 0) {
        throw InvalidInputException(
            "TQEX dictionary count-once batch and string slot are invalid");
    }
    if (limit < 0 || limit > TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT ||
        offset < 0 || offset > TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET) {
        throw InvalidInputException(
            "TQEX dictionary count-once LIMIT/OFFSET is outside its bounded range");
    }
    auto export_fn = RequireFeature(
        dictionary_count_once_export_ordered_window,
        "dictionary count-once", "ordered-window export");
    NativeDictionaryGroupedCountView view;
    view.dictionary_codes.resize(NumericCast<idx_t>(limit));
    view.counts.resize(NumericCast<idx_t>(limit));
    view.key_validity.resize(NumericCast<idx_t>(limit));
    tqex_dictionary_count_once_order_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    int64_t rows_written = 0;
    std::array<char, TQEX_DICTIONARY_COUNT_ONCE_C_API_ERROR_CAPACITY> error {};
    if (export_fn(batch, string_slot, &spec, limit, offset,
                  view.dictionary_codes.data(), view.key_validity.data(),
                  view.counts.data(), limit, &rows_written, error.data(),
                  error.size()) != 0 || rows_written < 0 ||
        rows_written > limit) {
        const string detail =
            error[0] ? string(error.data())
                     : "dictionary count-once export row count is invalid";
        throw ExecutorException(
            "TQEX dictionary count-once export failed: " + detail);
    }
    view.dictionary_codes.resize(NumericCast<idx_t>(rows_written));
    view.counts.resize(NumericCast<idx_t>(rows_written));
    view.key_validity.resize(NumericCast<idx_t>(rows_written));
    return view;
}

NativeNumericPairCountWindowView
NativeAggregateBackend::ExportNumericPairCountWindow(
    const tqex_batch_state *batch,
    const tqex_numeric_pair_count_window_spec &spec) const {
    if (!batch) {
        throw InvalidInputException(
            "TQEX numeric pair count window batch must not be null");
    }
    if (spec.limit < 0 ||
        spec.limit > TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_LIMIT ||
        spec.offset < 0 ||
        spec.offset > TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_OFFSET) {
        throw InvalidInputException(
            "TQEX numeric pair count window LIMIT/OFFSET is outside its bounded range");
    }
    auto export_fn = RequireFeature(
        numeric_pair_count_window_export,
        "numeric pair count window", "ordered export");
    vector<tqex_numeric_pair_count_window_row> rows(
        NumericCast<idx_t>(spec.limit));
    int64_t rows_written = 0;
    std::array<char,
               TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API_ERROR_CAPACITY>
        error {};
    if (export_fn(batch, &spec, rows.data(), spec.limit, &rows_written,
                  error.data(), error.size()) != 0 ||
        rows_written < 0 || rows_written > spec.limit) {
        const string detail =
            error[0] ? string(error.data())
                     : "numeric pair count window row count is invalid";
        throw ExecutorException(
            "TQEX numeric pair count window export failed: " + detail);
    }
    NativeNumericPairCountWindowView view;
    const auto selected_count = NumericCast<idx_t>(rows_written);
    view.key0.resize(selected_count);
    view.key1.resize(selected_count);
    view.counts.resize(selected_count);
    view.key0_validity.resize(selected_count);
    view.key1_validity.resize(selected_count);
    for (idx_t row = 0; row < selected_count; ++row) {
        view.key0[row] = rows[row].key0;
        view.key1[row] = rows[row].key1;
        view.counts[row] = rows[row].count;
        view.key0_validity[row] =
            NumericCast<uint8_t>(rows[row].key0_valid);
        view.key1_validity[row] =
            NumericCast<uint8_t>(rows[row].key1_valid);
    }
    return view;
}

bool NativeAggregateBackend::SupportsGroupedWindow() const {
    const auto version = LoadOptionalSymbol<decltype(&tqex_grouped_window_c_api_version)>(
        handle, true, "tqex_grouped_window_c_api_version");
    return version && version() == TQEX_GROUPED_WINDOW_C_API_VERSION &&
        LoadOptionalSymbol<decltype(&tqex_grouped_window_export)>(
            handle, true, "tqex_grouped_window_export");
}

NativeGroupedWindowView NativeAggregateBackend::ExportGroupedWindow(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec &grouping,
    const vector<tqex_grouped_window_aggregate> &aggregates, int32_t order_aggregate) const {
    if (!SupportsGroupedWindow() || !batch || grouping.key_count < 1 ||
        grouping.key_count > TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS ||
        grouping.limit < 0 || grouping.limit > TQEX_MULTI_KEY_COUNT_ONCE_MAX_LIMIT ||
        aggregates.empty() || aggregates.size() > TQEX_GROUPED_WINDOW_MAX_AGGREGATES) {
        throw InvalidInputException("native grouped window capability or shape is invalid");
    }
    auto function = LoadOptionalSymbol<decltype(&tqex_grouped_window_export)>(
        handle, true, "tqex_grouped_window_export");
    NativeGroupedWindowView result;
    result.rows.resize(NumericCast<idx_t>(grouping.limit));
    result.key_domains.resize(grouping.key_count);
    result.aggregate_domains.resize(aggregates.size());
    std::array<char, 256> error {};
    int64_t written = 0;
    if (function(batch, &grouping, aggregates.data(), NumericCast<int32_t>(aggregates.size()),
                 order_aggregate, result.rows.empty() ? nullptr : result.rows.data(), grouping.limit,
                 result.key_domains.data(), grouping.key_count, result.aggregate_domains.data(),
                 NumericCast<int64_t>(aggregates.size()), &written, error.data(), error.size()) != 0 ||
        written < 0 || written > grouping.limit) {
        throw ExecutorException("native grouped window export failed: " + string(error.data()));
    }
    result.rows.resize(NumericCast<idx_t>(written));
    return result;
}

bool NativeAggregateBackend::SupportsMultiKeyCountOnce() const {
    return multi_key_count_once_export != nullptr;
}

bool NativeAggregateBackend::SupportsMultiKeyCountDistinctOnce() const {
    return LoadOptionalSymbol<decltype(&tqex_multi_key_count_distinct_once_export_ordered)>(
        handle, true, "tqex_multi_key_count_distinct_once_export_ordered") != nullptr;
}

NativeMultiKeyCountOnceView
NativeAggregateBackend::ExportMultiKeyCountOnce(
    const tqex_batch_state *batch,
    const tqex_multi_key_count_once_spec &spec,
    const tqex_multi_key_count_once_key *distinct_value,
    const vector<shared_ptr<NativeNumericOrderRankProgram>> *numeric_ranks,
    bool unordered,
    const vector<shared_ptr<NativeExactCodeDomain>> *code_domains) const {
    if (!batch || spec.key_count < TQEX_MULTI_KEY_COUNT_ONCE_MIN_KEYS ||
        spec.key_count > TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS ||
        (spec.descending != 0 && spec.descending != 1) || spec.limit < 0 ||
        spec.limit > TQEX_MULTI_KEY_COUNT_ONCE_MAX_LIMIT ||
        spec.offset < 0 || spec.offset > TQEX_MULTI_KEY_COUNT_ONCE_MAX_OFFSET) {
        throw InvalidInputException(
            "TQEX multi-key count-once spec is outside its bounded contract");
    }
    for (int32_t key = 0; key < spec.key_count; ++key) {
        const auto &descriptor = spec.keys[key];
        if (descriptor.slot < 0 ||
            (descriptor.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 &&
             descriptor.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 &&
             descriptor.scalar_type !=
                 TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) ||
            (descriptor.nulls_first != 0 && descriptor.nulls_first != 1)) {
            throw InvalidInputException(
                "TQEX multi-key count-once descriptor is invalid");
        }
    }
    auto export_fn = RequireFeature(
        multi_key_count_once_export, "multi-key count-once",
        "ordered export");
    NativeMultiKeyCountOnceView view;
    view.key_count = spec.key_count;
    view.rows.resize(NumericCast<idx_t>(spec.limit));
    view.domains.resize(NumericCast<idx_t>(spec.key_count));
    int64_t rows_written = 0;
    std::array<char, TQEX_MULTI_KEY_COUNT_ONCE_C_API_ERROR_CAPACITY> error {};
    auto distinct_export = distinct_value
        ? RequireFeature(LoadOptionalSymbol<decltype(&tqex_multi_key_count_distinct_once_export_ordered)>(
            handle, true, "tqex_multi_key_count_distinct_once_export_ordered"),
            "multi-key DISTINCT", "ordered export") : nullptr;
    decltype(&tqex_multi_key_count_once_export_ordered_with_numeric_ranks) ranked_export = nullptr;
    vector<const tqex_numeric_order_rank *> rank_states;
    if (!distinct_value && numeric_ranks) {
        if (numeric_ranks->size() != NumericCast<idx_t>(spec.key_count)) {
            throw InvalidInputException("NUMERIC_RANK_KEY_ARITY_MISMATCH");
        }
        const auto has_rank = std::any_of(numeric_ranks->begin(), numeric_ranks->end(),
            [](const shared_ptr<NativeNumericOrderRankProgram> &rank) {
                return static_cast<bool>(rank);
            });
        if (has_rank) {
            const auto rank_version =
                LoadOptionalSymbol<decltype(&tqex_numeric_order_rank_c_api_version)>(
                    handle, true, "tqex_numeric_order_rank_c_api_version");
            if (rank_version && rank_version() == TQEX_NUMERIC_ORDER_RANK_C_API_VERSION) {
                ranked_export = LoadOptionalSymbol<decltype(ranked_export)>(
                    handle, true, "tqex_multi_key_count_once_export_ordered_with_numeric_ranks");
            }
        }
        if (ranked_export) {
            for (const auto &rank : *numeric_ranks) {
                if (rank && (rank->backend->ModuleIdentity() != ModuleIdentity() ||
                             rank->backend->DeviceIndex() != device_index)) {
                    throw InvalidInputException("NUMERIC_RANK_SOURCE_MISMATCH: backend differs");
                }
                rank_states.push_back(rank ? rank->state : nullptr);
            }
        }
    }
    decltype(&tqex_multi_key_count_once_export_ordered_with_order_domains) domain_export = nullptr;
    vector<const tqex_exact_code_domain *> domain_states;
    if (code_domains) {
        if (distinct_value || unordered || code_domains->size() != NumericCast<idx_t>(spec.key_count)) {
            throw InvalidInputException("ORDER_DOMAIN_ARRAY_INVALID");
        }
        const auto has_domain = std::any_of(code_domains->begin(), code_domains->end(),
            [](const shared_ptr<NativeExactCodeDomain> &domain) { return static_cast<bool>(domain); });
        if (has_domain) {
            domain_export = RequireFeature(
                LoadOptionalSymbol<decltype(domain_export)>(handle, true,
                    "tqex_multi_key_count_once_export_ordered_with_order_domains"),
                "exact code domain", "multi-key consumer");
            for (idx_t key = 0; key < code_domains->size(); ++key) {
                const auto &domain = (*code_domains)[key];
                if (domain && (!domain->state ||
                    domain->backend->ModuleIdentity() != ModuleIdentity() ||
                    domain->backend->DeviceIndex() != device_index)) {
                    throw InvalidInputException("EXACT_CODE_DOMAIN_SOURCE_MISMATCH: backend differs");
                }
                if (domain && numeric_ranks && (*numeric_ranks)[key]) {
                    throw InvalidInputException("ORDER_DOMAIN_AUTHORITIES_CONFLICT");
                }
                domain_states.push_back(domain ? domain->state : nullptr);
            }
        }
    }
    auto unordered_export = !distinct_value && unordered
        ? LoadOptionalSymbol<decltype(&tqex_multi_key_count_once_export_unordered_bounded)>(
            handle, true, "tqex_multi_key_count_once_export_unordered_bounded")
        : nullptr;
    // A bounded algorithm may decline admission without declining native
    // ownership. Only that explicit status (or an absent symbol) retries.
    int32_t status = 2;
    if (unordered_export) {
        status = unordered_export(batch, &spec,
            rank_states.empty() ? nullptr : rank_states.data(),
            NumericCast<int64_t>(rank_states.size()),
            view.rows.empty() ? nullptr : view.rows.data(), spec.limit,
            view.domains.data(), spec.key_count, &rows_written, error.data(), error.size());
    }
    if (status == 2) {
        rows_written = 0;
        error.fill(0);
        status = domain_export
            ? domain_export(batch, &spec, rank_states.empty() ? nullptr : rank_states.data(),
                domain_states.data(), spec.key_count,
                view.rows.empty() ? nullptr : view.rows.data(), spec.limit,
                view.domains.data(), spec.key_count, &rows_written, error.data(), error.size())
            : distinct_export
            ? distinct_export(batch, &spec, distinct_value,
                view.rows.empty() ? nullptr : view.rows.data(), spec.limit,
                view.domains.data(), spec.key_count, &rows_written, error.data(), error.size())
            : ranked_export
            ? ranked_export(batch, &spec, rank_states.data(), spec.key_count,
                view.rows.empty() ? nullptr : view.rows.data(), spec.limit,
                view.domains.data(), spec.key_count, &rows_written, error.data(), error.size())
            : export_fn(
                batch, &spec, view.rows.empty() ? nullptr : view.rows.data(),
                spec.limit, view.domains.data(), spec.key_count, &rows_written,
                error.data(), error.size());
    }
    if (status != 0 || rows_written < 0 ||
        rows_written > spec.limit) {
        const string detail =
            error[0] ? string(error.data())
                     : "multi-key count-once row count is invalid";
        throw ExecutorException(
            "TQEX multi-key count-once export failed: " + detail);
    }
    view.rows.resize(NumericCast<idx_t>(rows_written));
    for (int32_t key = 0; key < spec.key_count; ++key) {
        const auto &domain = view.domains[NumericCast<idx_t>(key)];
        const auto string_key =
            spec.keys[key].scalar_type ==
            TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
        if ((string_key &&
             (domain.id == 0 || domain.cardinality < 0 ||
              domain.semantics !=
                  TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1)) ||
            (!string_key &&
             (domain.id != 0 || domain.cardinality != 0 ||
              domain.semantics != TQEX_DICTIONARY_SEMANTICS_NONE))) {
            throw ExecutorException(
                "TQEX multi-key count-once returned inconsistent domain metadata");
        }
    }
    for (const auto &row : view.rows) {
        if (row.count < 0 || (!distinct_value && row.count == 0) ||
            row.count > TQEX_MULTI_KEY_COUNT_ONCE_MAX_ROWS) {
            throw ExecutorException(
                "TQEX multi-key count-once returned an invalid COUNT");
        }
        for (int32_t key = 0; key < TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS; ++key) {
            if (row.key_validity[key] != 0 && row.key_validity[key] != 1) {
                throw ExecutorException(
                    "TQEX multi-key count-once returned non-boolean validity");
            }
            if (key >= spec.key_count &&
                (row.key_values[key] != 0 || row.key_validity[key] != 0)) {
                throw ExecutorException(
                    "TQEX multi-key count-once returned non-canonical unused key columns");
            }
            if (key < spec.key_count && row.key_validity[key] == 0 &&
                row.key_values[key] != 0) {
                throw ExecutorException(
                    "TQEX multi-key count-once returned non-canonical NULL payload");
            }
            if (key < spec.key_count && row.key_validity[key] != 0 &&
                spec.keys[key].scalar_type ==
                    TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING &&
                (row.key_values[key] < 0 ||
                 row.key_values[key] >= view.domains[key].cardinality)) {
                throw ExecutorException(
                    "TQEX multi-key count-once returned a dictionary code outside its domain");
            }
        }
    }
    return view;
}

NativeTemporalCountOnceView
NativeAggregateBackend::ExportTemporalCountOnceMinuteOrderedWindow(
    const tqex_batch_state *batch, int32_t timestamp_slot,
    bool descending, bool nulls_first, int64_t limit,
    int64_t offset) const {
    if (!batch || timestamp_slot < 0) {
        throw InvalidInputException(
            "TQEX temporal count-once batch and timestamp slot are invalid");
    }
    if (limit < 0 || limit > TQEX_TEMPORAL_COUNT_ONCE_MAX_LIMIT ||
        offset < 0 || offset > TQEX_TEMPORAL_COUNT_ONCE_MAX_OFFSET) {
        throw InvalidInputException(
            "TQEX temporal count-once LIMIT/OFFSET is outside its bounded range");
    }
    auto export_fn = RequireFeature(
        temporal_count_once_export,
        "temporal count-once", "minute ordered-window export");
    NativeTemporalCountOnceView view;
    const auto capacity = NumericCast<idx_t>(limit);
    view.minute_buckets.resize(capacity);
    view.counts.resize(capacity);
    view.key_validity.resize(capacity);
    tqex_temporal_count_once_order_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    int64_t rows_written = 0;
    std::array<char, TQEX_TEMPORAL_COUNT_ONCE_C_API_ERROR_CAPACITY>
        error {};
    if (export_fn(batch, timestamp_slot, &spec, limit, offset,
                  view.minute_buckets.data(), view.key_validity.data(),
                  view.counts.data(), limit, &rows_written,
                  error.data(), error.size()) != 0 ||
        rows_written < 0 || rows_written > limit) {
        const string detail =
            error[0] ? string(error.data())
                     : "temporal count-once row count is invalid";
        throw ExecutorException(
            "TQEX temporal count-once export failed: " + detail);
    }
    const auto selected_count = NumericCast<idx_t>(rows_written);
    view.minute_buckets.resize(selected_count);
    view.counts.resize(selected_count);
    view.key_validity.resize(selected_count);
    return view;
}

shared_ptr<NativeGroupedDictionaryDistinctOnceResult>
NativeAggregateBackend::CreateGroupedDictionaryDistinctOnce(
    const tqex_batch_state *batch, int32_t group_string_slot,
    int32_t distinct_value_slot, int64_t max_input_rows, bool descending,
    bool nulls_first, int64_t limit, int64_t offset) const {
    if (!batch || group_string_slot < 0 || distinct_value_slot < 0 ||
        max_input_rows < 0) {
        throw InvalidInputException(
            "TQEX grouped dictionary distinct-once creation arguments are invalid");
    }
    if (limit < 0 || limit > TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT ||
        offset < 0 || offset > TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET) {
        throw InvalidInputException(
            "TQEX grouped dictionary distinct-once LIMIT/OFFSET is outside its bounded range");
    }
    auto create_fn = RequireFeature(
        grouped_dictionary_distinct_once_create_batch,
        "grouped dictionary distinct-once", "creation");
    auto destroy_fn = RequireFeature(
        grouped_dictionary_distinct_once_destroy,
        "grouped dictionary distinct-once", "destruction");
    tqex_grouped_distinct_once_order_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    spec.limit = limit;
    spec.offset = offset;
    tqex_grouped_dictionary_distinct_once_result *result = nullptr;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(batch, group_string_slot, distinct_value_slot,
                  max_input_rows, &spec, &result, error.data(),
                  error.size()) != 0 || !result) {
        if (result) {
            destroy_fn(result);
        }
        const string detail =
            error[0] ? string(error.data())
                     : "unknown grouped dictionary distinct-once creation failure";
        throw ExecutorException(
            "TQEX grouped dictionary distinct-once creation failed: " +
            detail);
    }
    return shared_ptr<NativeGroupedDictionaryDistinctOnceResult>(
        new NativeGroupedDictionaryDistinctOnceResult(
            destroy_fn, result, limit));
}

int64_t NativeAggregateBackend::GroupedDictionaryDistinctOnceRowCount(
    const NativeGroupedDictionaryDistinctOnceResult &result) const {
    auto row_count_fn = RequireFeature(
        grouped_dictionary_distinct_once_row_count,
        "grouped dictionary distinct-once", "row-count inspection");
    const auto row_count = row_count_fn(result.result);
    if (row_count < 0 || row_count > result.output_capacity) {
        throw ExecutorException(
            "TQEX grouped dictionary distinct-once row count is invalid");
    }
    return row_count;
}

NativeDictionaryGroupedCountView
NativeAggregateBackend::ExportGroupedDictionaryDistinctOnce(
    const NativeGroupedDictionaryDistinctOnceResult &result) const {
    const auto row_count = GroupedDictionaryDistinctOnceRowCount(result);
    NativeDictionaryGroupedCountView view;
    view.dictionary_codes.resize(NumericCast<idx_t>(row_count));
    view.counts.resize(NumericCast<idx_t>(row_count));
    view.key_validity.resize(NumericCast<idx_t>(row_count));
    if (row_count == 0) {
        return view;
    }
    auto export_fn = RequireFeature(
        grouped_dictionary_distinct_once_export_count,
        "grouped dictionary distinct-once", "count export");
    int64_t rows_written = 0;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (export_fn(result.result, view.dictionary_codes.data(),
                  view.key_validity.data(), view.counts.data(), row_count,
                  &rows_written, error.data(), error.size()) != 0 ||
        rows_written != row_count) {
        const string detail =
            error[0] ? string(error.data())
                     : "grouped dictionary distinct-once export row count differs";
        throw ExecutorException(
            "TQEX grouped dictionary distinct-once export failed: " +
            detail);
    }
    return view;
}

shared_ptr<NativeGroupKeyUniqueCountProgram>
NativeAggregateBackend::CreateGroupKeyUniqueCount(
    const tqex_batch_state *batch, int32_t key_slot) const {
    auto create_fn = RequireFeature(
        group_key_unique_count_create_batch, "group key unique-count",
        "creation");
    auto destroy_fn = RequireFeature(
        group_key_unique_count_destroy, "group key unique-count",
        "destruction");
    tqex_group_key_unique_count_result *result = nullptr;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(batch, key_slot, &result, error.data(), error.size()) != 0 ||
        !result) {
        if (result) {
            destroy_fn(result);
        }
        const string detail =
            error[0] ? string(error.data())
                     : "unknown group key unique-count creation failure";
        throw ExecutorException(
            "TQEX native group key unique-count creation failed: " + detail);
    }
    return shared_ptr<NativeGroupKeyUniqueCountProgram>(
        new NativeGroupKeyUniqueCountProgram(destroy_fn, result));
}

shared_ptr<NativeGroupKeyUniqueCountProgram>
NativeAggregateBackend::CreateGroupKeyUniqueCountProvenZeroBasedDomain(
    const tqex_batch_state *batch, int32_t key_slot,
    int64_t maximum_value) const {
    auto create_fn = RequireFeature(
        group_key_unique_count_create_batch_proven_zero_based_domain,
        "group key unique-count proven zero-based domain", "creation");
    auto destroy_fn = RequireFeature(
        group_key_unique_count_destroy,
        "group key unique-count proven zero-based domain", "destruction");
    tqex_group_key_unique_count_result *result = nullptr;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(batch, key_slot, maximum_value, &result, error.data(),
                  error.size()) != 0 ||
        !result) {
        if (result) {
            destroy_fn(result);
        }
        const string detail =
            error[0]
                ? string(error.data())
                : "unknown group key unique-count proven zero-based domain creation failure";
        throw ExecutorException(
            "TQEX native group key unique-count proven zero-based domain creation failed: " +
            detail);
    }
    return shared_ptr<NativeGroupKeyUniqueCountProgram>(
        new NativeGroupKeyUniqueCountProgram(destroy_fn, result));
}

int64_t NativeAggregateBackend::GroupKeyUniqueCountValidGroupCount(
    const NativeGroupKeyUniqueCountProgram &program) const {
    auto count_fn = RequireFeature(
        group_key_unique_count_valid_group_count, "group key unique-count",
        "valid group count");
    const auto group_count = count_fn(program.result);
    if (group_count < 0) {
        throw ExecutorException(
            "TQEX native group key unique-count returned an invalid valid group count");
    }
    return group_count;
}

bool NativeAggregateBackend::GroupKeyUniqueCountHasNull(
    const NativeGroupKeyUniqueCountProgram &program) const {
    auto has_null_fn = RequireFeature(
        group_key_unique_count_has_null, "group key unique-count",
        "NULL group presence");
    const auto has_null = has_null_fn(program.result);
    if (has_null != 0 && has_null != 1) {
        throw ExecutorException(
            "TQEX native group key unique-count returned invalid NULL group metadata");
    }
    return has_null != 0;
}

int64_t NativeAggregateBackend::GroupKeyUniqueCountNullCount(
    const NativeGroupKeyUniqueCountProgram &program) const {
    auto null_count_fn = RequireFeature(
        group_key_unique_count_null_count, "group key unique-count",
        "NULL group count");
    const auto null_count = null_count_fn(program.result);
    if (null_count < 0) {
        throw ExecutorException(
            "TQEX native group key unique-count returned an invalid NULL count");
    }
    return null_count;
}

NativeGroupKeyUniqueCountView
NativeAggregateBackend::ExportGroupKeyUniqueCount(
    const NativeGroupKeyUniqueCountProgram &program, int64_t start_index,
    int64_t output_capacity) const {
    auto export_fn = RequireFeature(
        group_key_unique_count_export, "group key unique-count", "export");
    if (start_index < 0) {
        throw ExecutorException(
            "TQEX native group key unique-count export failed: start_index must be non-negative");
    }
    if (output_capacity < 0) {
        throw ExecutorException(
            "TQEX native group key unique-count export failed: output_capacity must be non-negative");
    }
    const auto group_count = GroupKeyUniqueCountValidGroupCount(program);
    if (start_index > group_count) {
        throw ExecutorException(
            "TQEX native group key unique-count export failed: start_index is past the valid-key range");
    }
    const auto expected_count =
        std::min<int64_t>(group_count - start_index, output_capacity);
    NativeGroupKeyUniqueCountView view;
    view.keys.resize(NumericCast<size_t>(expected_count));
    view.counts.resize(NumericCast<size_t>(expected_count));
    view.key_validity.assign(NumericCast<size_t>(expected_count), 1);
    int64_t rows_written = -1;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (export_fn(program.result, start_index,
                  view.keys.empty() ? nullptr : view.keys.data(),
                  view.counts.empty() ? nullptr : view.counts.data(),
                  expected_count, &rows_written, error.data(), error.size()) !=
        0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown group key unique-count export failure";
        throw ExecutorException(
            "TQEX native group key unique-count export failed: " + detail);
    }
    if (rows_written != expected_count) {
        throw ExecutorException(
            "TQEX native group key unique-count export failed: backend returned an incomplete result");
    }
    return view;
}

NativeGroupKeyUniqueCountView
NativeAggregateBackend::ExportOrderedGroupKeyUniqueCount(
    const NativeGroupKeyUniqueCountProgram &program, bool descending,
    bool nulls_first, int64_t limit, int64_t offset) const {
    if (offset < 0) {
        throw ExecutorException(
            "TQEX native ordered group key unique-count export failed: offset must be non-negative");
    }
    tqex_group_key_unique_count_order_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;

    if (limit >= 0) {
        auto export_window_fn = RequireFeature(
            group_key_unique_count_export_ordered_window,
            "group key unique-count", "bounded ordered export");
        NativeGroupKeyUniqueCountView view;
        view.keys.resize(NumericCast<size_t>(limit));
        view.counts.resize(NumericCast<size_t>(limit));
        view.key_validity.resize(NumericCast<size_t>(limit));
        int64_t rows_written = -1;
        std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
        if (export_window_fn(
                program.result, &spec, limit, offset,
                view.keys.empty() ? nullptr : view.keys.data(),
                view.key_validity.empty() ? nullptr
                                          : view.key_validity.data(),
                view.counts.empty() ? nullptr : view.counts.data(), limit,
                &rows_written, error.data(), error.size()) != 0) {
            const string detail =
                error[0]
                    ? string(error.data())
                    : "unknown bounded ordered group key unique-count export failure";
            throw ExecutorException(
                "TQEX native bounded ordered group key unique-count export failed: " +
                detail);
        }
        if (rows_written < 0 || rows_written > limit) {
            throw ExecutorException(
                "TQEX native bounded ordered group key unique-count export failed: backend returned an invalid row count");
        }
        view.keys.resize(NumericCast<size_t>(rows_written));
        view.counts.resize(NumericCast<size_t>(rows_written));
        view.key_validity.resize(NumericCast<size_t>(rows_written));
        return view;
    }

    auto export_fn = RequireFeature(
        group_key_unique_count_export_ordered, "group key unique-count",
        "ordered export");
    const auto valid_group_count =
        GroupKeyUniqueCountValidGroupCount(program);
    const auto total_group_count =
        valid_group_count + (GroupKeyUniqueCountHasNull(program) ? 1 : 0);
    NativeGroupKeyUniqueCountView view;
    view.keys.resize(NumericCast<size_t>(total_group_count));
    view.counts.resize(NumericCast<size_t>(total_group_count));
    view.key_validity.resize(NumericCast<size_t>(total_group_count));
    int64_t rows_written = -1;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (export_fn(program.result, &spec,
                  view.keys.empty() ? nullptr : view.keys.data(),
                  view.key_validity.empty() ? nullptr : view.key_validity.data(),
                  view.counts.empty() ? nullptr : view.counts.data(),
                  total_group_count, &rows_written, error.data(), error.size()) !=
        0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown ordered group key unique-count export failure";
        throw ExecutorException(
            "TQEX native ordered group key unique-count export failed: " +
            detail);
    }
    if (rows_written != total_group_count) {
        throw ExecutorException(
            "TQEX native ordered group key unique-count export failed: backend returned an incomplete result");
    }
    if (offset > 0) {
        const auto selected_offset = std::min<int64_t>(offset, rows_written);
        view.keys.erase(view.keys.begin(),
                        view.keys.begin() + selected_offset);
        view.counts.erase(view.counts.begin(),
                          view.counts.begin() + selected_offset);
        view.key_validity.erase(
            view.key_validity.begin(),
            view.key_validity.begin() + selected_offset);
    }
    return view;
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

shared_ptr<NativeGroupKeyProgram>
NativeAggregateBackend::CreateGroupKeyBounded(
    int32_t scalar_type, int64_t max_groups, int64_t max_string_bytes,
    int64_t max_live_payload_bytes) const {
    auto create_fn = RequireFeature(
        group_key_create_bounded, "bounded group key", "creation");
    auto destroy_fn = RequireFeature(
        group_key_destroy, "bounded group key", "destruction");
    tqex_group_key_state *state = nullptr;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(scalar_type, device_index, max_groups, max_string_bytes,
                  max_live_payload_bytes, &state, error.data(),
                  error.size()) != 0 ||
        !state) {
        if (state) {
            destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded group key creation failure";
        throw ExecutorException(
            "TQEX bounded group key creation failed: " + detail);
    }
    return shared_ptr<NativeGroupKeyProgram>(
        new NativeGroupKeyProgram(destroy_fn, state));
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

int32_t NativeAggregateBackend::LookupGroupKeyBatch(
    const NativeGroupKeyProgram &program, tqex_batch_state *batch,
    int32_t key_slot) const {
    auto lookup_fn = RequireFeature(group_key_lookup_batch, "group key",
                                    "resident lookup");
    int32_t output_slot = -1;
    std::array<char, TQEX_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (lookup_fn(program.state, batch, key_slot, &output_slot, error.data(),
                  error.size()) != 0 || output_slot < 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown group key lookup failure";
        throw ExecutorException(
            "TQEX native group key lookup failed: " + detail);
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

int64_t NativeAggregateBackend::GroupKeyCurrentPayloadBytes(
    const NativeGroupKeyProgram &program) const {
    auto count_fn = RequireFeature(
        group_key_current_payload_bytes, "bounded group key",
        "current logical payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded group key returned invalid current payload bytes");
    }
    return count;
}

int64_t NativeAggregateBackend::GroupKeyPeakPayloadBytes(
    const NativeGroupKeyProgram &program) const {
    auto count_fn = RequireFeature(
        group_key_peak_payload_bytes, "bounded group key",
        "peak logical payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded group key returned invalid peak payload bytes");
    }
    return count;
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

bool NativeAggregateBackend::SupportsCompositeGroupKeyPackedMixed() const {
    return composite_group_key_create_packed_mixed != nullptr;
}

shared_ptr<NativeCompositeGroupKeyProgram>
NativeAggregateBackend::CreateCompositeGroupKeyPackedMixed(
    const vector<int32_t> &scalar_types,
    const vector<tqex_composite_group_key_component_domain> &domains) const {
    auto create_fn = RequireFeature(
        composite_group_key_create_packed_mixed,
        "packed mixed composite group key", "creation");
    auto destroy_fn = RequireFeature(
        composite_group_key_destroy,
        "packed mixed composite group key", "destruction");
    if (scalar_types.empty() ||
        scalar_types.size() > TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS ||
        domains.size() != scalar_types.size()) {
        throw InvalidInputException(
            "TQEX packed mixed composite domains must match one to eight scalar components");
    }
    for (idx_t component = 0; component < scalar_types.size(); ++component) {
        const auto scalar_type = scalar_types[component];
        const auto &domain = domains[component];
        if ((scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
             scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 &&
             scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) ||
            (domain.nullable != 0 && domain.nullable != 1)) {
            throw InvalidInputException(
                "TQEX packed mixed composite scalar type or nullability is invalid");
        }
        if (domain.kind ==
            TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_NUMERIC_RANGE) {
            if (scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING ||
                domain.min_value > domain.max_value ||
                domain.dictionary_domain_id != 0 ||
                domain.dictionary_cardinality != 0) {
                throw InvalidInputException(
                    "TQEX packed mixed numeric component domain is invalid");
            }
        } else if (
            domain.kind ==
            TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_AUTHORITATIVE_DICTIONARY) {
            if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING ||
                domain.dictionary_domain_id == 0 ||
                domain.dictionary_cardinality < 0 ||
                domain.min_value != 0 || domain.max_value != 0) {
                throw InvalidInputException(
                    "TQEX packed mixed dictionary component domain is invalid");
            }
        } else if (
            domain.kind !=
            TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_UNKNOWN) {
            throw InvalidInputException(
                "TQEX packed mixed composite domain kind is invalid");
        }
    }

    tqex_composite_group_key_state *state = nullptr;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(
            scalar_types.data(), domains.data(),
            NumericCast<int32_t>(scalar_types.size()), device_index,
            &state, error.data(), error.size()) != 0 || !state) {
        if (state) {
            destroy_fn(state);
        }
        const string detail =
            error[0] ? string(error.data())
                     : "unknown packed mixed composite creation failure";
        throw ExecutorException(
            "TQEX packed mixed composite group key creation failed: " +
            detail);
    }
    return shared_ptr<NativeCompositeGroupKeyProgram>(
        new NativeCompositeGroupKeyProgram(destroy_fn, state,
                                           scalar_types));
}

shared_ptr<NativeCompositeGroupKeyProgram>
NativeAggregateBackend::CreateCompositeGroupKeyBounded(
    const vector<int32_t> &scalar_types, int64_t max_groups,
    int64_t max_string_bytes, int64_t max_live_payload_bytes) const {
    auto create_fn = RequireFeature(
        composite_group_key_create_bounded, "bounded composite group key",
        "creation");
    auto destroy_fn = RequireFeature(
        composite_group_key_destroy, "bounded composite group key",
        "destruction");
    if (scalar_types.empty() ||
        scalar_types.size() > TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS ||
        max_groups < 0 || max_string_bytes < 0 ||
        max_live_payload_bytes < 0) {
        throw ExecutorException(
            "TQEX bounded composite group key creation contract is invalid");
    }
    for (auto scalar_type : scalar_types) {
        if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
            scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 &&
            scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
            throw ExecutorException(
                "TQEX bounded composite group key creation has an unsupported component type");
        }
    }
    tqex_composite_group_key_state *state = nullptr;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (create_fn(scalar_types.data(),
                  NumericCast<int32_t>(scalar_types.size()), device_index,
                  max_groups, max_string_bytes, max_live_payload_bytes,
                  &state, error.data(), error.size()) != 0 || !state) {
        if (state) {
            destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded composite group key creation failure";
        throw ExecutorException(
            "TQEX bounded composite group key creation failed: " + detail);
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

int32_t NativeAggregateBackend::LookupCompositeGroupKeyBatch(
    const NativeCompositeGroupKeyProgram &program, tqex_batch_state *batch,
    const vector<int32_t> &key_slots) const {
    using LookupFn = int32_t (*)(
        const tqex_composite_group_key_state *, tqex_batch_state *,
        const int32_t *, int32_t, int32_t *, char *, size_t);
    auto lookup_fn = LoadSymbol<LookupFn>(
        handle, "tqex_composite_group_key_state_lookup_batch");
    if (!batch || key_slots.size() != program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX native composite group key lookup contract is invalid");
    }
    for (auto key_slot : key_slots) {
        if (key_slot < 0) {
            throw ExecutorException(
                "TQEX native composite group key lookup slots must be non-negative");
        }
    }
    int32_t output_slot = -1;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (lookup_fn(program.state, batch, key_slots.data(),
                  NumericCast<int32_t>(key_slots.size()), &output_slot,
                  error.data(), error.size()) != 0 || output_slot < 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown composite group key lookup failure";
        throw ExecutorException(
            "TQEX native composite group key lookup failed: " + detail);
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

int64_t NativeAggregateBackend::CompositeGroupKeyCurrentStringBytes(
    const NativeCompositeGroupKeyProgram &program) const {
    auto count_fn = RequireFeature(
        composite_group_key_current_string_bytes,
        "bounded composite group key", "current retained VARCHAR bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded composite group key returned invalid current VARCHAR bytes");
    }
    return count;
}

int64_t NativeAggregateBackend::CompositeGroupKeyCurrentPayloadBytes(
    const NativeCompositeGroupKeyProgram &program) const {
    auto count_fn = RequireFeature(
        composite_group_key_current_payload_bytes,
        "bounded composite group key", "current logical payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded composite group key returned invalid current payload bytes");
    }
    return count;
}

int64_t NativeAggregateBackend::CompositeGroupKeyPeakPayloadBytes(
    const NativeCompositeGroupKeyProgram &program) const {
    auto count_fn = RequireFeature(
        composite_group_key_peak_payload_bytes,
        "bounded composite group key", "peak logical payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded composite group key returned invalid peak payload bytes");
    }
    return count;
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
    NativeSelectedVarcharByteBudget varchar_budget;
    return ExportSelectedDenseCompositeComponent(
        program, component_index, selected_dense_ids, varchar_budget);
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportSelectedDenseCompositeComponent(
    const NativeCompositeGroupKeyProgram &program, int32_t component_index,
    const vector<int64_t> &selected_dense_ids,
    NativeSelectedVarcharByteBudget &varchar_budget) const {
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
    NativeDenseCompositeComponent result;
    result.scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    result.dense_ids = selected_dense_ids;
    const auto is_string =
        result.scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING;
    const auto selected_count =
        NumericCast<int64_t>(selected_dense_ids.size());
    if (!is_string) {
        result.offsets.clear();
    }
    if (selected_dense_ids.empty()) {
        return result;
    }
    result.validity.resize(selected_dense_ids.size());
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (is_string) {
        auto export_fn = RequireFeature(
            composite_group_key_export_selected_dense_string_component,
            "composite group key", "selected dense VARCHAR component export");
        const auto byte_capacity = varchar_budget.RemainingBytes();
        std::unique_ptr<uint8_t[]> byte_buffer(
            byte_capacity > 0
                ? new uint8_t[NumericCast<size_t>(byte_capacity)]
                : nullptr);
        result.offsets.resize(selected_dense_ids.size() + 1);
        int64_t offsets_written = 0;
        int64_t bytes_written = 0;
        if (export_fn(
                program.state, component_index, selected_dense_ids.data(),
                selected_count, result.offsets.data(),
                NumericCast<int64_t>(result.offsets.size()),
                byte_buffer.get(), byte_capacity, result.validity.data(),
                selected_count, &offsets_written, &bytes_written,
                error.data(), error.size()) != 0) {
            const string detail =
                error[0] ? string(error.data())
                         : "unknown selected composite VARCHAR export failure";
            throw ExecutorException(
                "TQEX native selected composite export failed: " + detail);
        }
        if (offsets_written != selected_count + 1 || bytes_written < 0 ||
            bytes_written > byte_capacity || result.offsets.front() != 0 ||
            result.offsets.back() != bytes_written) {
            throw ExecutorException(
                "TQEX native selected composite export failed: VARCHAR result is incomplete");
        }
        varchar_budget.PreflightAndReserve(
            bytes_written,
            "composite VARCHAR group-key component " +
                std::to_string(component_index));
        if (bytes_written > 0) {
            result.bytes.assign(
                byte_buffer.get(),
                byte_buffer.get() + NumericCast<size_t>(bytes_written));
        }
    } else {
        auto export_fn = RequireFeature(
            composite_group_key_export_selected_dense_component,
            "composite group key", "selected dense numeric component export");
        result.values.resize(selected_dense_ids.size());
        int64_t written = 0;
        if (export_fn(
                program.state, component_index, selected_dense_ids.data(),
                selected_count, result.values.data(), result.validity.data(),
                selected_count, &written, error.data(), error.size()) != 0) {
            const string detail =
                error[0] ? string(error.data())
                         : "unknown selected composite numeric export failure";
            throw ExecutorException(
                "TQEX native selected composite export failed: " + detail);
        }
        if (written != selected_count) {
            throw ExecutorException(
                "TQEX native selected composite export failed: numeric result is incomplete");
        }
    }
    return result;
}

bool NativeAggregateBackend::SupportsCompositeDictionaryCodeExport() const {
    return composite_group_key_export_selected_dense_dictionary_codes !=
           nullptr;
}

NativeSelectedCompositeDictionaryCodes
NativeAggregateBackend::ExportSelectedDenseCompositeDictionaryCodes(
    const NativeCompositeGroupKeyProgram &program,
    int32_t component_index,
    const vector<int64_t> &selected_dense_ids) const {
    auto export_fn = RequireFeature(
        composite_group_key_export_selected_dense_dictionary_codes,
        "composite group key", "selected dictionary-code export");
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >=
            program.scalar_types.size() ||
        program.scalar_types[NumericCast<size_t>(component_index)] !=
            TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
        throw InvalidInputException(
            "TQEX selected composite dictionary export requires a VARCHAR component");
    }
    if (selected_dense_ids.size() >
        NumericCast<size_t>(COMPOSITE_SELECTED_EXPORT_LIMIT)) {
        throw InvalidInputException(
            "TQEX selected composite dictionary export exceeds 4096 keys");
    }
    NativeSelectedCompositeDictionaryCodes output;
    output.codes.resize(selected_dense_ids.size());
    output.validity.resize(selected_dense_ids.size());
    int64_t written = 0;
    std::array<char, TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY> error {};
    if (export_fn(
            program.state, component_index,
            selected_dense_ids.empty() ? nullptr
                                       : selected_dense_ids.data(),
            NumericCast<int64_t>(selected_dense_ids.size()),
            output.codes.empty() ? nullptr : output.codes.data(),
            output.validity.empty() ? nullptr : output.validity.data(),
            NumericCast<int64_t>(output.codes.size()),
            &output.domain.id, &output.domain.cardinality,
            &output.domain.semantics, &written, error.data(),
            error.size()) != 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown composite dictionary-code export failure";
        throw ExecutorException(
            "TQEX native selected composite dictionary-code export failed: " +
            detail);
    }
    output.domain.device_index = device_index;
    if (written !=
            NumericCast<int64_t>(selected_dense_ids.size()) ||
        output.domain.id == 0 || output.domain.cardinality < 0 ||
        output.domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
        throw ExecutorException(
            "TQEX native selected composite dictionary-code export returned invalid metadata");
    }
    return output;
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

shared_ptr<NativeRepresentativePayloadProgram>
NativeAggregateBackend::CreateRepresentativePayload(
    const vector<int32_t> &scalar_types, int32_t validation_mode,
    int64_t max_groups, int64_t max_string_bytes,
    int64_t max_live_payload_bytes) const {
    auto create_fn = RequireFeature(
        representative_payload_create, "representative payload", "creation");
    auto destroy_fn = RequireFeature(
        representative_payload_destroy, "representative payload", "destruction");
    if (scalar_types.empty() ||
        scalar_types.size() > TQEX_REPRESENTATIVE_PAYLOAD_MAX_COMPONENTS ||
        (validation_mode != TQEX_REPRESENTATIVE_PAYLOAD_PROVEN &&
         validation_mode != TQEX_REPRESENTATIVE_PAYLOAD_RUNTIME_EXACT) ||
        max_groups < 0 || max_string_bytes < 0 ||
        max_live_payload_bytes < 0) {
        throw ExecutorException(
            "TQEX representative payload creation contract is invalid");
    }
    for (const auto scalar_type : scalar_types) {
        if (scalar_type != TQEX_REPRESENTATIVE_SCALAR_INT32 &&
            scalar_type != TQEX_REPRESENTATIVE_SCALAR_INT64 &&
            scalar_type != TQEX_REPRESENTATIVE_SCALAR_BOOL &&
            scalar_type != TQEX_REPRESENTATIVE_SCALAR_STRING) {
            throw ExecutorException(
                "TQEX representative payload creation has an unsupported component type");
        }
    }

    tqex_representative_payload_state *state = nullptr;
    std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY> error {};
    if (create_fn(scalar_types.data(),
                  NumericCast<int32_t>(scalar_types.size()), validation_mode,
                  device_index, max_groups, max_string_bytes,
                  max_live_payload_bytes, &state, error.data(),
                  error.size()) != 0 ||
        !state) {
        if (state) {
            destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown representative payload creation failure";
        throw ExecutorException(
            "TQEX representative payload creation failed: " + detail);
    }
    return shared_ptr<NativeRepresentativePayloadProgram>(
        new NativeRepresentativePayloadProgram(destroy_fn, state,
                                               scalar_types));
}

void NativeAggregateBackend::CaptureRepresentativePayload(
    const NativeRepresentativePayloadProgram &program,
    const tqex_batch_state *batch, int32_t group_id_slot,
    const vector<int32_t> &payload_slots, int64_t active_group_count,
    int64_t max_call_live_payload_bytes) const {
    auto capture_fn = RequireFeature(
        representative_payload_capture, "representative payload", "capture");
    if (!batch || group_id_slot < 0 ||
        payload_slots.size() != program.scalar_types.size() ||
        active_group_count < 0 || max_call_live_payload_bytes < 0) {
        throw ExecutorException(
            "TQEX representative payload capture contract is invalid");
    }
    for (const auto payload_slot : payload_slots) {
        if (payload_slot < 0) {
            throw ExecutorException(
                "TQEX representative payload capture slots must be non-negative");
        }
    }
    std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY> error {};
    if (capture_fn(program.state, batch, group_id_slot,
                   payload_slots.data(),
                   NumericCast<int32_t>(payload_slots.size()),
                   active_group_count, max_call_live_payload_bytes,
                   error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown representative payload capture failure";
        throw ExecutorException(
            "TQEX representative payload capture failed: " + detail);
    }
}

void NativeAggregateBackend::FinalizeRepresentativePayloadValidation(
    const NativeRepresentativePayloadProgram &program) const {
    auto finalize_fn = RequireFeature(
        representative_payload_finalize_validation, "representative payload",
        "validation finalization");
    std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(program.state, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown representative payload validation failure";
        throw ExecutorException(
            "TQEX representative payload validation failed: " + detail);
    }
}

int64_t NativeAggregateBackend::RepresentativePayloadActiveGroupCount(
    const NativeRepresentativePayloadProgram &program) const {
    auto count_fn = RequireFeature(
        representative_payload_active_group_count, "representative payload",
        "active group count");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX representative payload returned an invalid active group count");
    }
    return count;
}

int64_t NativeAggregateBackend::RepresentativePayloadCurrentStringBytes(
    const NativeRepresentativePayloadProgram &program) const {
    auto count_fn = RequireFeature(
        representative_payload_current_string_bytes, "representative payload",
        "current retained VARCHAR bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX representative payload returned invalid current VARCHAR bytes");
    }
    return count;
}

int64_t
NativeAggregateBackend::RepresentativePayloadCurrentLivePayloadBytes(
    const NativeRepresentativePayloadProgram &program) const {
    auto count_fn = RequireFeature(
        representative_payload_current_live_payload_bytes,
        "representative payload", "current live payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX representative payload returned invalid current live payload bytes");
    }
    return count;
}

int64_t NativeAggregateBackend::RepresentativePayloadPeakLivePayloadBytes(
    const NativeRepresentativePayloadProgram &program) const {
    auto count_fn = RequireFeature(
        representative_payload_peak_live_payload_bytes,
        "representative payload", "peak live payload bytes");
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX representative payload returned invalid peak live payload bytes");
    }
    return count;
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportDenseRepresentativePayloadComponent(
    const NativeRepresentativePayloadProgram &program,
    int32_t component_index, int64_t start_index,
    int64_t group_count) const {
    auto export_fn = RequireFeature(
        representative_payload_export_dense_component,
        "representative payload", "dense component export");
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX representative payload export component is out of range");
    }
    const auto scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    if (scalar_type == TQEX_REPRESENTATIVE_SCALAR_STRING) {
        throw ExecutorException(
            "TQEX representative payload numeric export does not accept VARCHAR");
    }
    if (start_index < 0 || group_count < 0) {
        throw ExecutorException(
            "TQEX representative payload export range must be non-negative");
    }
    const auto active_group_count =
        RepresentativePayloadActiveGroupCount(program);
    if (start_index > active_group_count ||
        group_count > active_group_count - start_index) {
        throw ExecutorException(
            "TQEX representative payload export exceeds the dense group range");
    }

    NativeDenseCompositeComponent result;
    result.scalar_type = scalar_type;
    result.offsets.clear();
    result.values.resize(NumericCast<size_t>(group_count));
    result.validity.resize(NumericCast<size_t>(group_count));
    result.dense_ids.reserve(NumericCast<size_t>(group_count));
    for (int64_t index = 0; index < group_count; ++index) {
        result.dense_ids.push_back(start_index + index);
    }
    if (group_count == 0) {
        return result;
    }
    int64_t written = -1;
    std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY> error {};
    if (export_fn(program.state, component_index, start_index,
                  result.values.data(), result.validity.data(), group_count,
                  &written, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown representative payload numeric export failure";
        throw ExecutorException(
            "TQEX representative payload numeric export failed: " + detail);
    }
    if (written != group_count) {
        throw ExecutorException(
            "TQEX representative payload numeric export was incomplete");
    }
    for (int64_t index = 0; index < group_count; ++index) {
        const auto output_index = NumericCast<size_t>(index);
        const auto is_valid = result.validity[output_index] != 0;
        if (!is_valid && result.values[output_index] != 0) {
            throw ExecutorException(
                "TQEX representative payload NULL value was not canonicalized");
        }
        result.validity[output_index] = is_valid ? 1 : 0;
    }
    return result;
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportDenseRepresentativePayloadStringComponent(
    const NativeRepresentativePayloadProgram &program,
    int32_t component_index, int64_t start_index,
    int64_t group_count) const {
    auto export_fn = RequireFeature(
        representative_payload_export_dense_string_component,
        "representative payload", "dense VARCHAR component export");
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export component is out of range");
    }
    const auto scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    if (scalar_type != TQEX_REPRESENTATIVE_SCALAR_STRING) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export requires a VARCHAR component");
    }
    if (start_index < 0 || group_count < 0) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export range must be non-negative");
    }
    const auto active_group_count =
        RepresentativePayloadActiveGroupCount(program);
    if (start_index > active_group_count ||
        group_count > active_group_count - start_index) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export exceeds the dense group range");
    }

    NativeDenseCompositeComponent result;
    result.scalar_type = scalar_type;
    result.values.clear();
    result.dense_ids.reserve(NumericCast<size_t>(group_count));
    for (int64_t index = 0; index < group_count; ++index) {
        result.dense_ids.push_back(start_index + index);
    }
    if (group_count == 0) {
        return result;
    }
    if (NumericCast<uint64_t>(group_count) >=
        NumericCast<uint64_t>(result.offsets.max_size())) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export exceeds host capacity");
    }
    result.offsets.reserve(NumericCast<size_t>(group_count + 1));
    result.validity.reserve(NumericCast<size_t>(group_count));

    int64_t current_index = start_index;
    const auto end_index = start_index + group_count;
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
            std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY>
                error {};
            if (export_fn(
                    program.state, component_index, current_index,
                    offsets.data(), NumericCast<int64_t>(offsets.size()),
                    bytes.data(), byte_capacity, validity.data(),
                    NumericCast<int64_t>(validity.size()), &offsets_written,
                    &bytes_written, error.data(), error.size()) != 0) {
                const string detail = error[0]
                                          ? string(error.data())
                                          : "unknown representative payload VARCHAR export failure";
                throw ExecutorException(
                    "TQEX representative payload VARCHAR export failed: " +
                    detail);
            }
            if (offsets_written < 1 ||
                offsets_written > NumericCast<int64_t>(offsets.size()) ||
                bytes_written < 0 || bytes_written > byte_capacity ||
                offsets[0] != 0 ||
                offsets[NumericCast<size_t>(offsets_written - 1)] !=
                    bytes_written) {
                throw ExecutorException(
                    "TQEX representative payload VARCHAR export returned an invalid packed span");
            }
            for (int64_t offset_index = 1;
                 offset_index < offsets_written; ++offset_index) {
                if (offsets[NumericCast<size_t>(offset_index)] <
                        offsets[NumericCast<size_t>(offset_index - 1)] ||
                    offsets[NumericCast<size_t>(offset_index)] >
                        bytes_written) {
                    throw ExecutorException(
                        "TQEX representative payload VARCHAR export returned invalid offsets");
                }
            }
            const auto strings_written = offsets_written - 1;
            if (strings_written == 0) {
                if (byte_capacity >= COMPOSITE_STRING_MAX_BYTES) {
                    throw ExecutorException(
                        "TQEX representative payload VARCHAR export has one value exceeding 64 MiB");
                }
                byte_capacity = std::min<int64_t>(
                    byte_capacity * 2, COMPOSITE_STRING_MAX_BYTES);
                continue;
            }
            const auto byte_base = NumericCast<int64_t>(result.bytes.size());
            if (bytes_written > COMPOSITE_STRING_MAX_BYTES - byte_base) {
                throw ExecutorException(
                    "TQEX representative payload VARCHAR export exceeds 64 MiB");
            }
            result.bytes.insert(
                result.bytes.end(), bytes.begin(),
                bytes.begin() + NumericCast<size_t>(bytes_written));
            for (int64_t string_index = 0;
                 string_index < strings_written; ++string_index) {
                const auto is_valid =
                    validity[NumericCast<size_t>(string_index)] != 0;
                const auto begin =
                    offsets[NumericCast<size_t>(string_index)];
                const auto end =
                    offsets[NumericCast<size_t>(string_index + 1)];
                if (!is_valid && begin != end) {
                    throw ExecutorException(
                        "TQEX representative payload NULL VARCHAR was not canonicalized");
                }
                result.validity.push_back(is_valid ? 1 : 0);
            }
            for (int64_t offset_index = 1;
                 offset_index < offsets_written; ++offset_index) {
                const auto offset =
                    offsets[NumericCast<size_t>(offset_index)];
                if (offset > std::numeric_limits<int64_t>::max() - byte_base) {
                    throw ExecutorException(
                        "TQEX representative payload VARCHAR offset overflow");
                }
                result.offsets.push_back(byte_base + offset);
            }
            current_index += strings_written;
            break;
        }
    }
    if (result.offsets.size() != NumericCast<size_t>(group_count + 1) ||
        result.validity.size() != NumericCast<size_t>(group_count) ||
        result.offsets.back() != NumericCast<int64_t>(result.bytes.size())) {
        throw ExecutorException(
            "TQEX representative payload VARCHAR export was incomplete");
    }
    return result;
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportSelectedRepresentativePayloadComponent(
    const NativeRepresentativePayloadProgram &program,
    int32_t component_index,
    const vector<int64_t> &selected_dense_ids) const {
    NativeSelectedVarcharByteBudget varchar_budget;
    return ExportSelectedRepresentativePayloadComponent(
        program, component_index, selected_dense_ids, varchar_budget);
}

NativeDenseCompositeComponent
NativeAggregateBackend::ExportSelectedRepresentativePayloadComponent(
    const NativeRepresentativePayloadProgram &program,
    int32_t component_index, const vector<int64_t> &selected_dense_ids,
    NativeSelectedVarcharByteBudget &varchar_budget) const {
    if (component_index < 0 ||
        NumericCast<size_t>(component_index) >= program.scalar_types.size()) {
        throw ExecutorException(
            "TQEX selected representative payload component is out of range");
    }
    if (selected_dense_ids.size() >
        NumericCast<size_t>(COMPOSITE_SELECTED_EXPORT_LIMIT)) {
        throw ExecutorException(
            "TQEX selected representative payload window exceeds 4096 groups");
    }
    const auto active_group_count =
        RepresentativePayloadActiveGroupCount(program);
    vector<pair<int64_t, size_t>> requests;
    requests.reserve(selected_dense_ids.size());
    for (size_t output_index = 0;
         output_index < selected_dense_ids.size(); ++output_index) {
        const auto dense_id = selected_dense_ids[output_index];
        if (dense_id < 0 || dense_id >= active_group_count) {
            throw ExecutorException(
                "TQEX selected representative payload dense id is out of range");
        }
        requests.emplace_back(dense_id, output_index);
    }
    std::sort(requests.begin(), requests.end());
    for (size_t index = 1; index < requests.size(); ++index) {
        if (requests[index - 1].first == requests[index].first) {
            throw ExecutorException(
                "TQEX selected representative payload has a duplicate dense id");
        }
    }

    NativeDenseCompositeComponent result;
    result.scalar_type =
        program.scalar_types[NumericCast<size_t>(component_index)];
    result.dense_ids = selected_dense_ids;
    result.validity.resize(selected_dense_ids.size());
    const auto is_string =
        result.scalar_type == TQEX_REPRESENTATIVE_SCALAR_STRING;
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
               requests[request_index].first ==
                   requests[request_index - 1].first + 1) {
            ++request_index;
        }
        const auto range_start = requests[range_begin].first;
        const auto range_count = request_index - range_begin;
        auto exported =
            is_string
                ? ExportDenseRepresentativePayloadStringComponent(
                      program, component_index, range_start,
                      NumericCast<int64_t>(range_count))
                : ExportDenseRepresentativePayloadComponent(
                      program, component_index, range_start,
                      NumericCast<int64_t>(range_count));
        if (exported.validity.size() != range_count ||
            exported.dense_ids.size() != range_count ||
            (!is_string && exported.values.size() != range_count) ||
            (is_string &&
             (exported.offsets.size() != range_count + 1 ||
              exported.offsets.back() !=
                  NumericCast<int64_t>(exported.bytes.size())))) {
            throw ExecutorException(
                "TQEX selected representative payload range export was incomplete");
        }
        if (is_string) {
            const auto range_bytes =
                NumericCast<int64_t>(exported.bytes.size());
            if (range_bytes >
                COMPOSITE_STRING_MAX_BYTES - selected_string_byte_count) {
                throw ExecutorException(
                    "TQEX selected representative payload VARCHAR window exceeds 64 MiB");
            }
            varchar_budget.PreflightAndReserve(
                range_bytes, "representative payload VARCHAR component " +
                                 std::to_string(component_index));
            selected_string_byte_count += range_bytes;
        }
        for (size_t index = range_begin; index < request_index; ++index) {
            const auto key_index = NumericCast<size_t>(
                requests[index].first - range_start);
            const auto output_index = requests[index].second;
            result.validity[output_index] = exported.validity[key_index];
            if (is_string) {
                const auto begin =
                    NumericCast<size_t>(exported.offsets[key_index]);
                const auto end =
                    NumericCast<size_t>(exported.offsets[key_index + 1]);
                selected_bytes[output_index].assign(
                    exported.bytes.begin() + begin,
                    exported.bytes.begin() + end);
            } else {
                result.values[output_index] = exported.values[key_index];
            }
        }
    }
    if (is_string) {
        result.offsets.clear();
        result.offsets.reserve(selected_dense_ids.size() + 1);
        result.offsets.push_back(0);
        result.bytes.reserve(NumericCast<size_t>(selected_string_byte_count));
        for (auto &bytes : selected_bytes) {
            result.bytes.insert(result.bytes.end(), bytes.begin(), bytes.end());
            result.offsets.push_back(
                NumericCast<int64_t>(result.bytes.size()));
        }
    }
    return result;
}

vector<NativeDenseCompositeComponent>
NativeAggregateBackend::ExportSelectedRepresentativePayloadComponents(
    const NativeRepresentativePayloadProgram &program,
    const vector<int64_t> &selected_dense_ids,
    NativeSelectedVarcharByteBudget &varchar_budget,
    int64_t max_call_live_payload_bytes) const {
    auto export_fn = RequireFeature(
        representative_payload_export_selected,
        "representative selected payload", "export");
    auto view_fn = RequireFeature(
        representative_payload_selected_export_component_view,
        "representative selected payload", "component view");
    auto destroy_fn = RequireFeature(
        representative_payload_selected_export_destroy,
        "representative selected payload", "destruction");
    if (selected_dense_ids.size() >
            TQEX_REPRESENTATIVE_PAYLOAD_SELECTED_EXPORT_MAX_ROWS ||
        max_call_live_payload_bytes <= 0) {
        throw ExecutorException(
            "TQEX selected representative payload export contract is invalid");
    }

    tqex_representative_payload_selected_export *raw_result = nullptr;
    std::array<char, TQEX_REPRESENTATIVE_PAYLOAD_C_API_ERROR_CAPACITY> error {};
    if (export_fn(
            program.state,
            selected_dense_ids.empty() ? nullptr : selected_dense_ids.data(),
            NumericCast<int64_t>(selected_dense_ids.size()),
            varchar_budget.RemainingBytes(), max_call_live_payload_bytes,
            &raw_result, error.data(), error.size()) != 0 ||
        !raw_result) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown representative selected export failure";
        if (raw_result) {
            destroy_fn(raw_result);
        }
        throw ExecutorException(
            "TQEX selected representative payload export failed: " + detail);
    }
    std::unique_ptr<tqex_representative_payload_selected_export,
                    RepresentativePayloadSelectedExportDestroyFunction>
        result_guard(raw_result, destroy_fn);

    vector<NativeDenseCompositeComponent> result;
    result.reserve(program.scalar_types.size());
    for (idx_t component = 0; component < program.scalar_types.size();
         ++component) {
        tqex_representative_payload_selected_component_view view {};
        error.fill(0);
        if (view_fn(raw_result, NumericCast<int32_t>(component), &view,
                    error.data(), error.size()) != 0) {
            const string detail = error[0]
                                      ? string(error.data())
                                      : "unknown representative selected component view failure";
            throw ExecutorException(
                "TQEX selected representative payload view failed: " + detail);
        }
        if (view.scalar_type != program.scalar_types[component] ||
            view.row_count !=
                NumericCast<int64_t>(selected_dense_ids.size()) ||
            view.row_count < 0 || view.byte_count < 0 ||
            (view.row_count > 0 && !view.validity)) {
            throw ExecutorException(
                "TQEX selected representative payload view metadata is inconsistent");
        }
        NativeDenseCompositeComponent output;
        output.scalar_type = view.scalar_type;
        output.dense_ids = selected_dense_ids;
        if (view.row_count > 0) {
            output.validity.assign(view.validity,
                                   view.validity + view.row_count);
        }
        if (view.scalar_type == TQEX_REPRESENTATIVE_SCALAR_STRING) {
            if (!view.offsets || (view.byte_count > 0 && !view.bytes)) {
                throw ExecutorException(
                    "TQEX selected representative VARCHAR view is incomplete");
            }
            output.offsets.assign(view.offsets,
                                  view.offsets + view.row_count + 1);
            if (view.byte_count > 0) {
                output.bytes.assign(view.bytes, view.bytes + view.byte_count);
            }
            if (output.offsets.empty() || output.offsets.front() != 0 ||
                output.offsets.back() != view.byte_count) {
                throw ExecutorException(
                    "TQEX selected representative VARCHAR offsets are inconsistent");
            }
            varchar_budget.PreflightAndReserve(
                view.byte_count,
                "representative selected payload component " +
                    std::to_string(component));
        } else {
            if (view.row_count > 0 && !view.values) {
                throw ExecutorException(
                    "TQEX selected representative numeric view is incomplete");
            }
            if (view.row_count > 0) {
                output.values.assign(view.values,
                                     view.values + view.row_count);
            }
            output.offsets.clear();
        }
        result.push_back(std::move(output));
    }
    return result;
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

int64_t NativeAggregateBackend::AllocatedGroupedAggregateCapacity(
    const NativeGroupedAggregateProgram &program) const {
    if (program.allocated_group_capacity < 0 ||
        program.allocated_group_capacity > program.max_group_count) {
        throw ExecutorException(
            "TQEX grouped aggregate cached capacity is invalid");
    }
    return program.allocated_group_capacity;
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

void NativeAggregateBackend::UpdateGroupedManyFromBatch(
    NativeGroupedAggregateProgram &program, const tqex_batch_state *batch,
    int32_t group_id_slot,
    const vector<tqex_grouped_aggregate_batch_input> &inputs) const {
    if (inputs.empty()) {
        throw InternalException(
            "TQEX grouped multi-update requires at least one input");
    }
    auto update_many_fn = RequireFeature(
        grouped_update_many_batch, "grouped aggregate", "resident multi-update");
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (update_many_fn(program.state, batch, group_id_slot, inputs.data(),
                       NumericCast<int64_t>(inputs.size()), error.data(),
                       error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped resident multi-update failure";
        throw ExecutorException(
            "TQEX native grouped aggregate multi-update failed: " + detail);
    }
    auto active_fn = RequireFeature(grouped_active_group_count,
                                    "grouped aggregate", "active group count");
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
            "TQEX grouped multi-update returned inconsistent capacities");
    }
    program.active_group_count = actual_active;
    program.allocated_group_capacity = actual_allocated;
}

int32_t NativeAggregateBackend::GatherGroupedFromBatch(
    const NativeGroupedAggregateProgram &program, int32_t aggregate_index,
    tqex_batch_state *batch, int32_t group_id_slot) const {
    auto gather_fn = RequireFeature(grouped_gather_batch,
                                    "grouped aggregate", "resident gather");
    int32_t output_slot = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (gather_fn(program.state, aggregate_index, batch, group_id_slot,
                  &output_slot, error.data(), error.size()) != 0 ||
        output_slot < 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped resident gather failure";
        throw ExecutorException(
            "TQEX native grouped aggregate gather failed: " + detail);
    }
    return output_slot;
}

int32_t NativeAggregateBackend::GatherGroupedSumGreaterThanFromBatch(
    const NativeGroupedAggregateProgram &program, int32_t aggregate_index,
    uint64_t constant_lower, int64_t constant_upper, tqex_batch_state *batch,
    int32_t group_id_slot) const {
    auto gather_fn = RequireFeature(grouped_gather_sum_greater_than_batch,
                                    "grouped aggregate",
                                    "resident SUM predicate gather");
    int32_t output_slot = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (gather_fn(program.state, aggregate_index, constant_lower,
                  constant_upper, batch, group_id_slot, &output_slot,
                  error.data(), error.size()) != 0 ||
        output_slot < 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown grouped SUM predicate gather failure";
        throw ExecutorException(
            "TQEX native grouped aggregate SUM predicate gather failed: " +
            detail);
    }
    return output_slot;
}

int32_t NativeAggregateBackend::
GatherGroupedProbeScaledGreaterThanSumFromBatch(
    const NativeGroupedAggregateProgram &program, int32_t aggregate_index,
    uint64_t probe_multiplier, uint64_t sum_multiplier,
    tqex_batch_state *batch, int32_t group_id_slot,
    int32_t probe_slot) const {
    using GatherFn = int32_t (*)(
        const tqex_grouped_aggregate_state *, int32_t, uint64_t, uint64_t,
        tqex_batch_state *, int32_t, int32_t, int32_t *, char *, size_t);
    auto gather_fn = LoadSymbol<GatherFn>(
        handle,
        "tqex_grouped_aggregate_state_gather_probe_scaled_greater_than_sum_batch");
    int32_t output_slot = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (gather_fn(program.state, aggregate_index, probe_multiplier,
                  sum_multiplier, batch, group_id_slot, probe_slot,
                  &output_slot, error.data(), error.size()) != 0 ||
        output_slot < 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown grouped scaled SUM comparison failure";
        throw ExecutorException(
            "TQEX native grouped scaled SUM comparison failed: " + detail);
    }
    return output_slot;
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

int64_t NativeAggregateBackend::EstimateGroupedOrderedTopNWorkspace(
    const NativeGroupedAggregateProgram &program,
    const vector<tqex_grouped_order_key_spec> &keys,
    int64_t active_group_count, int64_t limit, int64_t offset) const {
    auto estimate_fn = RequireFeature(
        grouped_estimate_ordered_topn_workspace, "grouped aggregate",
        "ordered Top-N workspace estimation");
    if (keys.empty() || active_group_count < 0 ||
        active_group_count > program.active_group_count || limit < 0 ||
        offset < 0 || offset > active_group_count ||
        limit > std::numeric_limits<int64_t>::max() - offset) {
        throw ExecutorException(
            "TQEX grouped ordered Top-N workspace contract is invalid");
    }
    for (const auto &key : keys) {
        if (key.aggregate_index < 0 ||
            key.aggregate_index >= program.spec_count) {
            throw ExecutorException(
                "TQEX grouped ordered Top-N aggregate index is out of range");
        }
    }
    int64_t required = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (estimate_fn(program.state, keys.data(),
                    NumericCast<int64_t>(keys.size()), active_group_count,
                    limit, offset, &required, error.data(), error.size()) != 0 ||
        required < 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown ordered Top-N workspace estimation failure";
        throw ExecutorException(
            "TQEX grouped ordered Top-N workspace estimation failed: " +
            detail);
    }
    return required;
}

vector<int64_t> NativeAggregateBackend::SelectGroupedOrderedTopN(
    const NativeGroupedAggregateProgram &program,
    const vector<tqex_grouped_order_key_spec> &keys,
    int64_t active_group_count, int64_t limit, int64_t offset,
    int64_t max_workspace_payload_bytes) const {
    auto select_fn = RequireFeature(grouped_select_ordered_topn,
                                    "grouped aggregate",
                                    "ordered Top-N group selection");
    const auto required = EstimateGroupedOrderedTopNWorkspace(
        program, keys, active_group_count, limit, offset);
    if (max_workspace_payload_bytes < 0 ||
        required > max_workspace_payload_bytes) {
        throw ExecutorException(
            "TQEX grouped ordered Top-N workspace exceeds its physical budget");
    }
    const auto expected_count =
        std::min<int64_t>(limit, active_group_count - offset);
    vector<int64_t> group_ids(NumericCast<size_t>(expected_count));
    int64_t written = -1;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (select_fn(program.state, keys.data(),
                  NumericCast<int64_t>(keys.size()), active_group_count,
                  limit, offset, max_workspace_payload_bytes,
                  group_ids.empty() ? nullptr : group_ids.data(),
                  expected_count, &written, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped ordered Top-N failure";
        throw ExecutorException(
            "TQEX grouped ordered Top-N selection failed: " + detail);
    }
    if (written != expected_count) {
        throw ExecutorException(
            "TQEX grouped ordered Top-N selection returned an incomplete window");
    }
    for (auto group_id : group_ids) {
        if (group_id < 0 || group_id >= active_group_count) {
            throw ExecutorException(
                "TQEX grouped ordered Top-N returned an out-of-range group id");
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

shared_ptr<NativeGroupedTopNPipelineProgram>
NativeAggregateBackend::CreateGroupedTopNPipeline(
    const tqex_grouped_topn_pipeline_spec &spec) const {
    auto create_fn = RequireFeature(grouped_topn_pipeline_create,
                                    "grouped Top-N pipeline", "creation");
    auto destroy_fn = RequireFeature(grouped_topn_pipeline_destroy,
                                     "grouped Top-N pipeline", "destruction");
    tqex_grouped_topn_pipeline_state *state = nullptr;
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(&spec, device_index, &state, error.data(),
                  error.size()) != 0 || !state) {
        if (state) {
            destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline creation failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline creation failed: " + detail);
    }
    return shared_ptr<NativeGroupedTopNPipelineProgram>(
        new NativeGroupedTopNPipelineProgram(
            destroy_fn, state, shared_from_this()));
}

void NativeAggregateBackend::PrepareGroupedTopNPipeline(
    const NativeGroupedTopNPipelineProgram &program,
    const tqex_batch_state *batch) const {
    if (!batch || program.backend_anchor.get() != this || !program.state) {
        throw InvalidInputException(
            "TQEX grouped Top-N pipeline prepare received a foreign or null state/batch");
    }
    auto prepare_fn = RequireFeature(grouped_topn_pipeline_prepare,
                                     "grouped Top-N pipeline", "prepare");
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    if (prepare_fn(program.state, batch, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline prepare failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline prepare failed: " + detail);
    }
}

void NativeAggregateBackend::CaptureGroupedTopNPipeline(
    const NativeGroupedTopNPipelineProgram &program) const {
    if (program.backend_anchor.get() != this || !program.state) {
        throw InvalidInputException(
            "TQEX grouped Top-N pipeline capture received a foreign or null state");
    }
    auto capture_fn = RequireFeature(grouped_topn_pipeline_capture,
                                     "grouped Top-N pipeline", "capture");
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    // captured=false is an intentional eager fallback encoded in metrics.
    // Only a non-zero C status is a wrapper-level failure.
    if (capture_fn(program.state, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline capture failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline capture failed: " + detail);
    }
}

void NativeAggregateBackend::ReplayGroupedTopNPipeline(
    const NativeGroupedTopNPipelineProgram &program) const {
    if (program.backend_anchor.get() != this || !program.state) {
        throw InvalidInputException(
            "TQEX grouped Top-N pipeline replay received a foreign or null state");
    }
    auto replay_fn = RequireFeature(grouped_topn_pipeline_replay,
                                    "grouped Top-N pipeline", "replay");
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    if (replay_fn(program.state, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline replay failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline replay failed: " + detail);
    }
}

tqex_grouped_topn_pipeline_metrics
NativeAggregateBackend::GroupedTopNPipelineMetrics(
    const NativeGroupedTopNPipelineProgram &program) const {
    if (program.backend_anchor.get() != this || !program.state) {
        throw InvalidInputException(
            "TQEX grouped Top-N pipeline metrics received a foreign or null state");
    }
    auto metrics_fn = RequireFeature(grouped_topn_pipeline_metrics,
                                     "grouped Top-N pipeline", "metrics");
    tqex_grouped_topn_pipeline_metrics metrics {};
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    if (metrics_fn(program.state, &metrics, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline metrics failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline metrics failed: " + detail);
    }
    return metrics;
}

vector<tqex_grouped_topn_pipeline_row>
NativeAggregateBackend::ExportGroupedTopNPipeline(
    const NativeGroupedTopNPipelineProgram &program) const {
    if (program.backend_anchor.get() != this || !program.state) {
        throw InvalidInputException(
            "TQEX grouped Top-N pipeline export received a foreign or null state");
    }
    auto export_fn = RequireFeature(grouped_topn_pipeline_export,
                                    "grouped Top-N pipeline", "export");
    const auto metrics = GroupedTopNPipelineMetrics(program);
    if (metrics.output_row_count < 0 ||
        metrics.output_row_count > TQEX_GROUPED_TOPN_PIPELINE_MAX_LIMIT) {
        throw ExecutorException(
            "TQEX grouped Top-N pipeline export has an invalid bounded row count");
    }
    vector<tqex_grouped_topn_pipeline_row> rows(
        NumericCast<size_t>(metrics.output_row_count));
    int64_t written = -1;
    std::array<char, TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY> error {};
    if (export_fn(program.state, rows.empty() ? nullptr : rows.data(),
                  metrics.output_row_count, &written, error.data(),
                  error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown grouped Top-N pipeline export failure";
        throw ExecutorException(
            "TQEX grouped Top-N pipeline export failed: " + detail);
    }
    if (written != metrics.output_row_count) {
        throw ExecutorException(
            "TQEX grouped Top-N pipeline export returned an incomplete fixed window");
    }
    return rows;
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

bool NativeAggregateBackend::SupportsGroupedStringMinDictionary() const {
    return LoadOptionalSymbol<decltype(&tqex_grouped_string_min_state_update_dictionary_batch)>(
        handle, true, "tqex_grouped_string_min_state_update_dictionary_batch") != nullptr;
}

void NativeAggregateBackend::UpdateGroupedStringMinFromBatch(
    const NativeGroupedStringMinProgram &program,
    const tqex_batch_state *batch, int32_t group_id_slot,
    int32_t string_slot, const NativeStringDictionaryProgram *dictionary) const {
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
    using DictionaryUpdate = int32_t (*)(tqex_grouped_string_min_state *,
        const tqex_string_dictionary_state *, const tqex_batch_state *,
        int32_t, int32_t, char *, size_t);
    auto dictionary_update = dictionary ? LoadOptionalSymbol<DictionaryUpdate>(
        handle, true, "tqex_grouped_string_min_state_update_dictionary_batch") : nullptr;
    const auto result = dictionary_update
        ? dictionary_update(program.state, dictionary->state, batch,
                            group_id_slot, string_slot, error.data(), error.size())
        : update_fn(program.state, batch, group_id_slot, string_slot,
                    error.data(), error.size());
    if (result != 0) {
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
    NativeSelectedVarcharByteBudget varchar_budget;
    return FinalizeGroupedStringMinSelected(program, group_ids, varchar_budget);
}

NativeSelectedGroupedStrings
NativeAggregateBackend::FinalizeGroupedStringMinSelected(
    const NativeGroupedStringMinProgram &program,
    const vector<int64_t> &group_ids,
    NativeSelectedVarcharByteBudget &varchar_budget) const {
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
    varchar_budget.PreflightAndReserve(required_bytes,
                                       "grouped string MIN aggregate");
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

vector<int64_t> NativeAggregateBackend::BoundedSortRowIndicesBatch(
    const tqex_batch_state *batch,
    const vector<tqex_sort_batch_key_spec> &keys, int64_t limit,
    int64_t offset) const {
    auto bounded_sort_row_indices_batch_fn = RequireFeature(
        bounded_sort_row_indices_batch, "sort", "bounded resident row ordering");
    const auto output_capacity =
        limit > 0 && limit <= static_cast<int64_t>(TQEX_BOUNDED_TOPN_MAX_WINDOW)
            ? limit
            : 0;
    vector<int64_t> row_indices(NumericCast<size_t>(output_capacity));
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    int64_t row_indices_count = 0;
    if (bounded_sort_row_indices_batch_fn(
            batch, keys.empty() ? nullptr : keys.data(),
            NumericCast<int64_t>(keys.size()), limit, offset,
            row_indices.data(), NumericCast<int64_t>(row_indices.size()),
            &row_indices_count, error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded resident sort failure";
        throw ExecutorException("TQEX native bounded resident sort failed: " + detail);
    }
    if (row_indices_count < 0 || row_indices_count > output_capacity) {
        throw ExecutorException(
            "TQEX native bounded resident sort returned an invalid row count");
    }
    row_indices.resize(NumericCast<size_t>(row_indices_count));
    return row_indices;
}

shared_ptr<NativeRowTopNProgram> NativeAggregateBackend::CreateRowTopN(
    const vector<tqex_sort_batch_key_spec> &keys,
    const vector<tqex_row_topn_column_spec> &payloads, int64_t limit,
    int64_t offset, int64_t max_input_rows,
    int64_t max_live_payload_bytes) const {
    using CreateFn = int32_t (*)(
        const tqex_sort_batch_key_spec *, int64_t,
        const tqex_row_topn_column_spec *, int64_t, int64_t, int64_t,
        int64_t, int64_t, int32_t, tqex_row_topn_state **, char *, size_t);
    using DestroyFn = void (*)(tqex_row_topn_state *);
    auto create = LoadSymbol<CreateFn>(handle, "tqex_row_topn_state_create");
    auto destroy = LoadSymbol<DestroyFn>(handle, "tqex_row_topn_state_destroy");
    tqex_row_topn_state *state = nullptr;
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    if (create(keys.data(), NumericCast<int64_t>(keys.size()), payloads.data(),
               NumericCast<int64_t>(payloads.size()), limit, offset,
               max_input_rows, max_live_payload_bytes, device_index, &state,
               error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent row Top-N creation failure";
        throw ExecutorException("TQEX persistent row Top-N creation failed: " + detail);
    }
    return shared_ptr<NativeRowTopNProgram>(
        new NativeRowTopNProgram(destroy, state, payloads));
}

bool NativeAggregateBackend::SupportsRowTopNDictionaryBinding() const {
    return row_topn_bind_dictionary != nullptr;
}

void NativeAggregateBackend::BindRowTopNDictionary(
    NativeRowTopNProgram &program, int32_t slot,
    const shared_ptr<NativeStringDictionaryProgram> &dictionary) const {
    auto bind = RequireFeature(
        row_topn_bind_dictionary, "row Top-N dictionary binding", "binding");
    if (!program.state || !dictionary || !dictionary->state) {
        throw InvalidInputException(
            "TQEX row Top-N dictionary binding received an invalid program");
    }
    for (const auto &existing : program.dictionary_bindings) {
        if (existing.slot != slot) {
            continue;
        }
        if (existing.dictionary.get() == dictionary.get()) {
            return;
        }
        throw InvalidInputException(
            "TQEX row Top-N dictionary slot is already bound to another dictionary");
    }

    program.dictionary_bindings.push_back(
        NativeRowTopNDictionaryBinding {slot, dictionary});
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    if (bind(program.state, slot, dictionary->state, error.data(),
             error.size()) != 0) {
        program.dictionary_bindings.pop_back();
        const string detail =
            error[0] ? string(error.data())
                     : "unknown row Top-N dictionary binding failure";
        throw ExecutorException(
            "TQEX row Top-N dictionary binding failed: " + detail);
    }
}

void NativeAggregateBackend::UpdateRowTopN(
    const NativeRowTopNProgram &program, const tqex_batch_state *batch) const {
    using UpdateFn = int32_t (*)(tqex_row_topn_state *, const tqex_batch_state *,
                                 char *, size_t);
    auto update = LoadSymbol<UpdateFn>(handle, "tqex_row_topn_state_update");
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    if (update(program.state, batch, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent row Top-N update failure";
        throw ExecutorException("TQEX persistent row Top-N update failed: " + detail);
    }
}

vector<NativeRowTopNOutputColumn> NativeAggregateBackend::FinalizeRowTopN(
    const NativeRowTopNProgram &program, int64_t &row_count) const {
    using FinalizeFn = int32_t (*)(const tqex_row_topn_state *,
                                   tqex_row_topn_output_column *, int64_t,
                                   int64_t *, char *, size_t);
    auto finalize = LoadSymbol<FinalizeFn>(handle, "tqex_row_topn_state_finalize");
    vector<tqex_row_topn_output_column> outputs(program.payloads.size());
    for (idx_t index = 0; index < outputs.size(); ++index) {
        outputs[index].scalar_type = program.payloads[index].scalar_type;
    }
    std::array<char, TQEX_SORT_C_API_ERROR_CAPACITY> error {};
    row_count = 0;
    if (finalize(program.state, outputs.data(), NumericCast<int64_t>(outputs.size()),
                 &row_count, error.data(), error.size()) != 0) {
        throw ExecutorException("TQEX persistent row Top-N sizing failed: " +
                                string(error.data()));
    }
    vector<NativeRowTopNOutputColumn> result(outputs.size());
    for (idx_t index = 0; index < outputs.size(); ++index) {
        result[index].scalar_type = outputs[index].scalar_type;
        result[index].validity.resize(NumericCast<idx_t>(row_count));
        outputs[index].validity = result[index].validity.data();
        outputs[index].validity_capacity = row_count;
        if (outputs[index].scalar_type == TQEX_SORT_SCALAR_STRING) {
            result[index].offsets.resize(NumericCast<idx_t>(row_count + 1));
            result[index].bytes.resize(
                NumericCast<idx_t>(outputs[index].required_string_bytes));
            outputs[index].string_offsets = result[index].offsets.data();
            outputs[index].string_offsets_capacity = row_count + 1;
            outputs[index].string_bytes = result[index].bytes.empty()
                                              ? nullptr
                                              : result[index].bytes.data();
            outputs[index].string_bytes_capacity =
                outputs[index].required_string_bytes;
        } else if (outputs[index].scalar_type == TQEX_SORT_SCALAR_INT64) {
            result[index].numeric_values.resize(NumericCast<idx_t>(row_count));
            outputs[index].values = result[index].numeric_values.data();
            outputs[index].values_capacity = row_count;
        } else {
            throw ExecutorException("TQEX persistent row Top-N output type is unsupported");
        }
    }
    if (finalize(program.state, outputs.data(), NumericCast<int64_t>(outputs.size()),
                 &row_count, error.data(), error.size()) != 0) {
        throw ExecutorException("TQEX persistent row Top-N finalize failed: " +
                                string(error.data()));
    }
    return result;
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
    if (batch_reset_selection(batch, error.data(), error.size()) != 0) {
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
        batch_intersect_selection_bool_slot, "batch BOOL selection intersection",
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
        batch_destroy(batch);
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

bool NativeAggregateBackend::ApplyStringFilterWithDictionary(
    const NativeStringProgram &program,
    const NativeStringDictionaryProgram &dictionary,
    tqex_batch_state *batch, int32_t column_slot,
    int64_t max_predicate_lut_cache_bytes) const {
    auto evaluate_fn = RequireFeature(
        string_evaluate_dictionary_batch, "string dictionary predicate LUT",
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
    tqex_string_transform_spec spec {};
    spec.kind = kind;
    return CreateStringTransform(spec);
}

shared_ptr<NativeStringTransformProgram>
NativeAggregateBackend::CreateStringTransform(
    const tqex_string_transform_spec &spec) const {
    const auto output_scalar_type = StringTransformOutputScalarType(spec.kind);
    auto create_fn = RequireFeature(string_transform_create, "string transform", "creation");
    auto destroy_fn =
        RequireFeature(string_transform_destroy, "string transform", "destruction");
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

NativeStringTransformEvaluationResult
NativeAggregateBackend::EvaluateStringTransformDictionaryBatch(
    const NativeStringTransformProgram &program,
    const NativeStringDictionaryProgram &dictionary,
    tqex_batch_state *batch, int32_t input_slot,
    int64_t max_transform_lut_cache_bytes) const {
    auto evaluate_fn = RequireFeature(
        string_transform_evaluate_dictionary_batch,
        "string dictionary transform LUT", "evaluation");
    auto column_count_fn = RequireFeature(
        batch_column_count, "string dictionary transform LUT",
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
    return string_transform_prepare_dictionary_result &&
           string_transform_dictionary_apply_codes_batch &&
           string_transform_dictionary_apply_source_lengths_batch &&
           string_transform_dictionary_result_info &&
           string_transform_dictionary_export_selected &&
           string_transform_dictionary_selected_view &&
           string_transform_dictionary_selected_destroy &&
           string_transform_dictionary_result_destroy;
}

shared_ptr<NativeStringTransformDictionaryResult>
NativeAggregateBackend::PrepareStringTransformDictionaryResult(
    const NativeStringTransformProgram &program,
    shared_ptr<NativeStringDictionaryProgram> source_dictionary,
    const tqex_batch_state *source_batch, int32_t source_slot,
    int64_t max_resident_payload_bytes) const {
    auto prepare_fn = RequireFeature(
        string_transform_prepare_dictionary_result,
        "string transform dictionary result", "preparation");
    auto info_fn = RequireFeature(
        string_transform_dictionary_result_info,
        "string transform dictionary result", "lineage inspection");
    auto destroy_fn = RequireFeature(
        string_transform_dictionary_result_destroy,
        "string transform dictionary result", "destruction");
    auto column_count_fn = RequireFeature(
        batch_column_count, "string transform dictionary result",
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
                    StringTransformDictionaryResultDestroyFunction>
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
        string_transform_dictionary_apply_codes_batch,
        "string transform dictionary result", "derived-code application");
    auto column_count_fn = RequireFeature(
        batch_column_count, "string transform dictionary result",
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
        string_transform_dictionary_apply_source_lengths_batch,
        "string transform dictionary result", "source-length application");
    auto column_count_fn = RequireFeature(
        batch_column_count, "string transform dictionary result",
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
        string_transform_dictionary_export_selected,
        "string transform dictionary result", "selected export");
    auto view_fn = RequireFeature(
        string_transform_dictionary_selected_view,
        "string transform dictionary result", "selected export view");
    auto destroy_fn = RequireFeature(
        string_transform_dictionary_selected_destroy,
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
    return string_case_prepare_dictionary_result &&
           string_case_dictionary_apply_codes_batch &&
           string_case_dictionary_result_info &&
           string_case_dictionary_export_selected &&
           string_case_dictionary_selected_view &&
           string_case_dictionary_selected_destroy &&
           string_case_dictionary_result_destroy;
}

shared_ptr<NativeStringCaseDictionaryResult>
NativeAggregateBackend::PrepareStringCaseDictionaryResult(
    const NativeStringCaseProgram &program,
    shared_ptr<NativeStringDictionaryProgram> source_dictionary,
    const tqex_batch_state *source_batch, int32_t source_slot,
    const string &constant, int64_t max_resident_payload_bytes) const {
    auto prepare_fn = RequireFeature(
        string_case_prepare_dictionary_result,
        "string CASE dictionary result", "preparation");
    auto info_fn = RequireFeature(
        string_case_dictionary_result_info,
        "string CASE dictionary result", "lineage inspection");
    auto destroy_fn = RequireFeature(
        string_case_dictionary_result_destroy,
        "string CASE dictionary result", "destruction");
    auto column_count_fn = RequireFeature(
        batch_column_count, "string CASE dictionary result",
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
                    StringCaseDictionaryResultDestroyFunction>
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
        string_case_dictionary_apply_codes_batch,
        "string CASE dictionary result", "derived-code application");
    auto column_count_fn = RequireFeature(
        batch_column_count, "string CASE dictionary result",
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
        string_case_dictionary_export_selected,
        "string CASE dictionary result", "selected export");
    auto view_fn = RequireFeature(
        string_case_dictionary_selected_view,
        "string CASE dictionary result", "selected export view");
    auto destroy_fn = RequireFeature(
        string_case_dictionary_selected_destroy,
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
        string_dictionary_export_selected && string_dictionary_selected_view &&
        string_dictionary_selected_destroy) {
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
    int32_t cond_left_slot, int32_t cond_right_slot,
    int32_t source_slot) const {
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

void ValidatePersistentHashJoinBatch(
    const tqex_batch_state *batch, int32_t expected_device,
    int32_t (*column_count_fn)(const tqex_batch_state *),
    int32_t (*device_index_fn)(const tqex_batch_state *),
    const vector<int32_t> &slots, const char *description) {
    if (!batch) {
        throw InvalidInputException("TQEX persistent hash join " + string(description) +
                                    " batch must not be null");
    }
    const auto batch_device = device_index_fn(batch);
    if (batch_device != expected_device) {
        throw InvalidInputException(
            "TQEX persistent hash join " + string(description) +
            " batch device does not match the backend device");
    }
    const auto column_count = column_count_fn(batch);
    if (column_count < 0) {
        throw ExecutorException("TQEX persistent hash join " + string(description) +
                                " batch returned an invalid column count");
    }
    for (const auto slot : slots) {
        if (slot < 0 || slot >= column_count) {
            throw InvalidInputException(
                "TQEX persistent hash join " + string(description) +
                " slot is outside the resident batch schema");
        }
    }
}

int32_t PersistentHashJoinExpectedOutputColumns(
    int32_t join_kind, bool include_row_ids, idx_t probe_payload_count,
    int64_t build_payload_count) {
    int64_t result = include_row_ids ? 2 : 0;
    result += NumericCast<int64_t>(probe_payload_count);
    if (join_kind == TQEX_HASH_JOIN_KIND_INNER ||
        join_kind == TQEX_HASH_JOIN_KIND_LEFT) {
        result += build_payload_count;
    }
    return NumericCast<int32_t>(result);
}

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

shared_ptr<NativePersistentHashJoinProgram>
NativeAggregateBackend::CreatePersistentHashJoin(
    const vector<int32_t> &key_scalar_types, int32_t join_kind,
    bool probe_is_left, bool include_row_ids, int64_t initial_build_capacity,
    int64_t max_build_rows) const {
    auto state_create_fn = RequireFeature(
        hash_join_state_create, "persistent hash join", "state creation");
    auto state_destroy_fn = RequireFeature(
        hash_join_state_destroy, "persistent hash join", "state destruction");
    tqex_hash_join_state *state = nullptr;
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    const auto status = state_create_fn(
        key_scalar_types.empty() ? nullptr : key_scalar_types.data(),
        NumericCast<int64_t>(key_scalar_types.size()), join_kind,
        probe_is_left ? 1 : 0, initial_build_capacity, max_build_rows,
        device_index, &state, error.data(), error.size());
    if (status != 0 || !state) {
        if (state) {
            state_destroy_fn(state);
        }
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent hash join state creation failure";
        throw ExecutorException(
            "TQEX persistent hash join state creation failed: " + detail);
    }
    std::unique_ptr<tqex_hash_join_state, HashJoinStateDestroyFunction> state_guard(
        state, state_destroy_fn);
    auto program = shared_ptr<NativePersistentHashJoinProgram>(
        new NativePersistentHashJoinProgram(
            state_destroy_fn, state, key_scalar_types, join_kind, probe_is_left,
            include_row_ids, device_index));
    state_guard.release();
    return program;
}

shared_ptr<NativePersistentHashJoinProgram>
NativeAggregateBackend::CreatePersistentHashJoinBounded(
    const vector<int32_t> &key_scalar_types, int32_t join_kind,
    bool probe_is_left, bool include_row_ids, int64_t initial_build_capacity,
    int64_t max_build_rows, int64_t max_resident_payload_bytes) const {
    auto state_create_fn = RequireFeature(
        hash_join_state_create_bounded, "bounded persistent hash join",
        "state creation");
    auto state_destroy_fn = RequireFeature(
        hash_join_state_destroy, "bounded persistent hash join",
        "state destruction");
    tqex_hash_join_state *state = nullptr;
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    const auto status = state_create_fn(
        key_scalar_types.empty() ? nullptr : key_scalar_types.data(),
        NumericCast<int64_t>(key_scalar_types.size()), join_kind,
        probe_is_left ? 1 : 0, initial_build_capacity, max_build_rows,
        max_resident_payload_bytes, device_index, &state, error.data(),
        error.size());
    if (status != 0 || !state) {
        if (state) {
            state_destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded persistent hash join state creation failure";
        throw ExecutorException(
            "TQEX bounded persistent hash join state creation failed: " +
            detail);
    }
    std::unique_ptr<tqex_hash_join_state, HashJoinStateDestroyFunction>
        state_guard(state, state_destroy_fn);
    auto program = shared_ptr<NativePersistentHashJoinProgram>(
        new NativePersistentHashJoinProgram(
            state_destroy_fn, state, key_scalar_types, join_kind,
            probe_is_left, include_row_ids, device_index));
    state_guard.release();
    return program;
}

shared_ptr<NativePersistentHashJoinProgram>
NativeAggregateBackend::CreatePersistentHashJoinBuildOutputBounded(
    const vector<int32_t> &key_scalar_types, int32_t join_kind,
    bool probe_is_left, int64_t initial_build_capacity,
    int64_t max_build_rows, int64_t max_resident_payload_bytes) const {
    auto state_create_fn = RequireFeature(
        hash_join_state_create_build_output_bounded,
        "build-output persistent hash join", "state creation");
    auto state_destroy_fn = RequireFeature(
        hash_join_state_destroy, "build-output persistent hash join",
        "state destruction");
    if (join_kind != TQEX_HASH_JOIN_KIND_SEMI || probe_is_left) {
        throw InvalidInputException(
            "TQEX build-output persistent hash join requires SEMI with probe_is_left=false");
    }
    tqex_hash_join_state *state = nullptr;
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    const auto status = state_create_fn(
        key_scalar_types.empty() ? nullptr : key_scalar_types.data(),
        NumericCast<int64_t>(key_scalar_types.size()), join_kind, 0,
        initial_build_capacity, max_build_rows, max_resident_payload_bytes,
        device_index, &state, error.data(), error.size());
    if (status != 0 || !state) {
        if (state) {
            state_destroy_fn(state);
        }
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown build-output persistent hash join state creation failure";
        throw ExecutorException(
            "TQEX build-output persistent hash join state creation failed: " +
            detail);
    }
    std::unique_ptr<tqex_hash_join_state, HashJoinStateDestroyFunction>
        state_guard(state, state_destroy_fn);
    auto program = shared_ptr<NativePersistentHashJoinProgram>(
        new NativePersistentHashJoinProgram(
            state_destroy_fn, state, key_scalar_types, join_kind,
            probe_is_left, false, device_index));
    state_guard.release();
    return program;
}

void NativeAggregateBackend::BuildUpdatePersistentHashJoin(
    NativePersistentHashJoinProgram &program,
    const tqex_batch_state *build_batch,
    const vector<int32_t> &build_key_slots,
    const vector<int32_t> &build_payload_slots) const {
    auto build_update_fn = RequireFeature(
        hash_join_state_build_update_batch, "persistent hash join", "build update");
    auto column_count_fn = RequireFeature(
        batch_column_count, "persistent hash join batch metadata", "build validation");
    auto device_index_fn = RequireFeature(
        batch_device_index, "persistent hash join batch metadata", "build validation");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    if (program.build_finalized) {
        throw InvalidInputException(
            "TQEX persistent hash join build was already finalized");
    }
    if (build_key_slots.size() != program.key_scalar_types.size()) {
        throw InvalidInputException(
            "TQEX persistent hash join build key count does not match the state schema");
    }
    if (program.build_payload_count >= 0 &&
        program.build_payload_count != NumericCast<int64_t>(build_payload_slots.size())) {
        throw InvalidInputException(
            "TQEX persistent hash join build payload count changed between morsels");
    }
    vector<int32_t> referenced_slots = build_key_slots;
    referenced_slots.insert(referenced_slots.end(), build_payload_slots.begin(),
                            build_payload_slots.end());
    ValidatePersistentHashJoinBatch(
        build_batch, device_index, column_count_fn, device_index_fn,
        referenced_slots, "build");

    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (build_update_fn(
            program.state, build_batch,
            build_key_slots.empty() ? nullptr : build_key_slots.data(),
            NumericCast<int64_t>(build_key_slots.size()),
            build_payload_slots.empty() ? nullptr : build_payload_slots.data(),
            NumericCast<int64_t>(build_payload_slots.size()), error.data(),
            error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent hash join build update failure";
        throw ExecutorException(
            "TQEX persistent hash join build update failed: " + detail);
    }
    program.build_payload_count = NumericCast<int64_t>(build_payload_slots.size());

    const auto build_rows = PersistentHashJoinBuildRowCount(program);
    const auto allocated_capacity = PersistentHashJoinAllocatedBuildCapacity(program);
    if (allocated_capacity < build_rows) {
        throw ExecutorException(
            "TQEX persistent hash join reported build capacity below its row count");
    }
    PersistentHashJoinIndexRunCount(program);
}

void NativeAggregateBackend::FinalizePersistentHashJoinBuild(
    NativePersistentHashJoinProgram &program) const {
    auto finalize_build_fn = RequireFeature(
        hash_join_state_finalize_build, "persistent hash join", "build finalization");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    if (program.build_payload_count < 0) {
        throw InvalidInputException(
            "TQEX persistent hash join build finalization requires a schema update");
    }
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (finalize_build_fn(program.state, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent hash join build finalization failure";
        throw ExecutorException(
            "TQEX persistent hash join build finalization failed: " + detail);
    }
    program.build_finalized = true;
}

NativePersistentHashJoinProbeResult
NativeAggregateBackend::ProbePersistentHashJoinBatchProject(
    const NativePersistentHashJoinProgram &program,
    const tqex_batch_state *probe_batch,
    const vector<int32_t> &probe_key_slots,
    const vector<int32_t> &probe_payload_slots,
    int32_t probe_row_id_slot) const {
    auto probe_fn = RequireFeature(
        hash_join_state_probe_batch_project, "persistent hash join", "probe projection");
    auto row_count_fn = RequireFeature(
        batch_row_count, "persistent hash join batch metadata", "result validation");
    auto column_count_fn = RequireFeature(
        batch_column_count, "persistent hash join batch metadata", "probe validation");
    auto device_index_fn = RequireFeature(
        batch_device_index, "persistent hash join batch metadata", "probe validation");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    if (!program.build_finalized || program.build_payload_count < 0) {
        throw InvalidInputException(
            "TQEX persistent hash join build must be finalized before probing");
    }
    if (probe_key_slots.size() != program.key_scalar_types.size()) {
        throw InvalidInputException(
            "TQEX persistent hash join probe key count does not match the state schema");
    }
    if (!program.include_row_ids && probe_row_id_slot != -1) {
        throw InvalidInputException(
            "TQEX persistent hash join probe row-id slot requires row-id output");
    }
    vector<int32_t> referenced_slots = probe_key_slots;
    referenced_slots.insert(referenced_slots.end(), probe_payload_slots.begin(),
                            probe_payload_slots.end());
    if (probe_row_id_slot >= 0) {
        referenced_slots.push_back(probe_row_id_slot);
    }
    ValidatePersistentHashJoinBatch(
        probe_batch, device_index, column_count_fn, device_index_fn,
        referenced_slots, "probe");

    NativeBatchOwnership result_batch_guard;
    result_batch_guard.backend = this;
    tqex_hash_join_result counters {};
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (probe_fn(
            program.state, probe_batch,
            probe_key_slots.empty() ? nullptr : probe_key_slots.data(),
            NumericCast<int64_t>(probe_key_slots.size()),
            probe_payload_slots.empty() ? nullptr : probe_payload_slots.data(),
            NumericCast<int64_t>(probe_payload_slots.size()),
            program.include_row_ids ? 1 : 0, probe_row_id_slot,
            &result_batch_guard.batch, &counters, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown persistent hash join probe failure";
        throw ExecutorException(
            "TQEX persistent hash join probe projection failed: " + detail);
    }
    if (counters.status != 0) {
        const string detail = counters.error[0]
                                  ? string(counters.error)
                                  : "unknown persistent hash join probe result failure";
        throw ExecutorException(
            "TQEX persistent hash join probe projection failed: " + detail);
    }
    if (!result_batch_guard.batch) {
        throw ExecutorException(
            "TQEX persistent hash join probe projection returned a null batch");
    }

    const auto result_row_count = row_count_fn(result_batch_guard.batch);
    const auto result_column_count = column_count_fn(result_batch_guard.batch);
    const auto result_device = device_index_fn(result_batch_guard.batch);
    const auto expected_column_count = PersistentHashJoinExpectedOutputColumns(
        program.join_kind, program.include_row_ids, probe_payload_slots.size(),
        program.build_payload_count);
    const auto build_row_count = PersistentHashJoinBuildRowCount(program);
    if (counters.join_kind != program.join_kind || counters.output_count < 0 ||
        counters.matched_build_count < 0 ||
        counters.matched_build_count > build_row_count ||
        counters.unmatched_build_count !=
            build_row_count - counters.matched_build_count ||
        counters.marker_count != 0) {
        throw ExecutorException(
            "TQEX persistent hash join probe returned invalid counters");
    }
    if (result_row_count != counters.output_count ||
        result_column_count != expected_column_count || result_device != device_index) {
        throw ExecutorException(
            "TQEX persistent hash join probe returned an invalid resident batch schema");
    }

    NativePersistentHashJoinProbeResult result;
    result.batch = result_batch_guard.Release();
    result.counters = counters;
    return result;
}

NativePersistentHashJoinProbeResult
NativeAggregateBackend::ProbePersistentHashJoinBatchProjectBounded(
    const NativePersistentHashJoinProgram &program,
    const tqex_batch_state *probe_batch,
    const vector<int32_t> &probe_key_slots,
    const vector<int32_t> &probe_payload_slots,
    int64_t max_output_rows, int64_t max_output_payload_bytes,
    int64_t max_live_payload_bytes, int32_t probe_row_id_slot) const {
    auto probe_fn = RequireFeature(
        hash_join_state_probe_batch_project_bounded,
        "bounded persistent hash join", "probe projection");
    auto row_count_fn = RequireFeature(
        batch_row_count, "bounded persistent hash join batch metadata",
        "result validation");
    auto column_count_fn = RequireFeature(
        batch_column_count, "bounded persistent hash join batch metadata",
        "probe validation");
    auto device_index_fn = RequireFeature(
        batch_device_index, "bounded persistent hash join batch metadata",
        "probe validation");
    if (program.device_index != device_index || !program.build_finalized ||
        program.build_payload_count < 0 ||
        probe_key_slots.size() != program.key_scalar_types.size() ||
        (!program.include_row_ids && probe_row_id_slot != -1) ||
        max_output_rows < 0 || max_output_payload_bytes < 0 ||
        max_live_payload_bytes <= 0) {
        throw InvalidInputException(
            "TQEX bounded persistent hash join probe contract is invalid");
    }
    vector<int32_t> referenced_slots = probe_key_slots;
    referenced_slots.insert(referenced_slots.end(),
                            probe_payload_slots.begin(),
                            probe_payload_slots.end());
    if (probe_row_id_slot >= 0) {
        referenced_slots.push_back(probe_row_id_slot);
    }
    ValidatePersistentHashJoinBatch(
        probe_batch, device_index, column_count_fn, device_index_fn,
        referenced_slots, "bounded probe");

    NativeBatchOwnership result_batch_guard;
    result_batch_guard.backend = this;
    tqex_hash_join_result counters {};
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (probe_fn(
            program.state, probe_batch,
            probe_key_slots.empty() ? nullptr : probe_key_slots.data(),
            NumericCast<int64_t>(probe_key_slots.size()),
            probe_payload_slots.empty() ? nullptr
                                        : probe_payload_slots.data(),
            NumericCast<int64_t>(probe_payload_slots.size()),
            program.include_row_ids ? 1 : 0, probe_row_id_slot,
            max_output_rows, max_output_payload_bytes,
            max_live_payload_bytes, &result_batch_guard.batch, &counters,
            error.data(), error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown bounded persistent hash join probe failure";
        throw ExecutorException(
            "TQEX bounded persistent hash join probe projection failed: " +
            detail);
    }
    if (counters.status != 0 || !result_batch_guard.batch) {
        const string detail = counters.error[0]
                                  ? string(counters.error)
                                  : "bounded persistent hash join returned an invalid result";
        throw ExecutorException(
            "TQEX bounded persistent hash join probe projection failed: " +
            detail);
    }
    const auto result_row_count = row_count_fn(result_batch_guard.batch);
    const auto result_column_count = column_count_fn(result_batch_guard.batch);
    const auto result_device = device_index_fn(result_batch_guard.batch);
    const auto expected_column_count = PersistentHashJoinExpectedOutputColumns(
        program.join_kind, program.include_row_ids,
        probe_payload_slots.size(), program.build_payload_count);
    const auto build_row_count = PersistentHashJoinBuildRowCount(program);
    if (counters.join_kind != program.join_kind ||
        counters.output_count < 0 ||
        counters.output_count > max_output_rows ||
        counters.matched_build_count < 0 ||
        counters.matched_build_count > build_row_count ||
        counters.unmatched_build_count !=
            build_row_count - counters.matched_build_count ||
        counters.marker_count != 0 ||
        result_row_count != counters.output_count ||
        result_column_count != expected_column_count ||
        result_device != device_index) {
        throw ExecutorException(
            "TQEX bounded persistent hash join returned invalid counters or batch schema");
    }
    NativePersistentHashJoinProbeResult result;
    result.batch = result_batch_guard.Release();
    result.counters = counters;
    return result;
}

tqex_hash_join_result
NativeAggregateBackend::AccumulatePersistentHashJoinBuildMatches(
    NativePersistentHashJoinProgram &program,
    const tqex_batch_state *probe_batch,
    const vector<int32_t> &probe_key_slots, int64_t max_probe_rows,
    int64_t max_live_payload_bytes) const {
    auto accumulate_fn = RequireFeature(
        hash_join_state_accumulate_build_matches,
        "build-output persistent hash join", "probe accumulation");
    auto column_count_fn = RequireFeature(
        batch_column_count, "build-output persistent hash join batch metadata",
        "probe validation");
    auto device_index_fn = RequireFeature(
        batch_device_index, "build-output persistent hash join batch metadata",
        "probe validation");
    if (program.device_index != device_index || !program.build_finalized ||
        program.build_matches_finalized ||
        program.join_kind != TQEX_HASH_JOIN_KIND_SEMI ||
        program.probe_is_left || program.build_payload_count != 1 ||
        probe_key_slots.size() != program.key_scalar_types.size() ||
        max_probe_rows < 0 || max_live_payload_bytes <= 0) {
        throw InvalidInputException(
            "TQEX build-output persistent hash join accumulation contract is invalid");
    }
    ValidatePersistentHashJoinBatch(
        probe_batch, device_index, column_count_fn, device_index_fn,
        probe_key_slots, "build-output probe");

    tqex_hash_join_result result {};
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (accumulate_fn(
            program.state, probe_batch,
            probe_key_slots.empty() ? nullptr : probe_key_slots.data(),
            NumericCast<int64_t>(probe_key_slots.size()), max_probe_rows,
            max_live_payload_bytes, &result, error.data(), error.size()) != 0 ||
        result.status != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : result.error[0]
                                        ? string(result.error)
                                        : "unknown build-output match accumulation failure";
        throw ExecutorException(
            "TQEX build-output persistent hash join accumulation failed: " +
            detail);
    }
    const auto build_rows = PersistentHashJoinBuildRowCount(program);
    if (result.join_kind != program.join_kind || result.output_count != 0 ||
        result.matched_build_count != 0 ||
        result.unmatched_build_count != 0 ||
        result.marker_count != build_rows) {
        throw ExecutorException(
            "TQEX build-output persistent hash join accumulation returned invalid counters");
    }
    return result;
}

tqex_hash_join_result
NativeAggregateBackend::FinalizePersistentHashJoinBuildMatches(
    NativePersistentHashJoinProgram &program) const {
    auto finalize_fn = RequireFeature(
        hash_join_state_finalize_build_matches,
        "build-output persistent hash join", "match finalization");
    if (program.device_index != device_index || !program.build_finalized ||
        program.join_kind != TQEX_HASH_JOIN_KIND_SEMI ||
        program.probe_is_left || program.build_payload_count != 1) {
        throw InvalidInputException(
            "TQEX build-output persistent hash join match finalization contract is invalid");
    }
    tqex_hash_join_result result {};
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(program.state, &result, error.data(), error.size()) != 0 ||
        result.status != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : result.error[0]
                                        ? string(result.error)
                                        : "unknown build-output match finalization failure";
        throw ExecutorException(
            "TQEX build-output persistent hash join match finalization failed: " +
            detail);
    }
    const auto build_rows = PersistentHashJoinBuildRowCount(program);
    if (result.join_kind != program.join_kind || result.output_count < 0 ||
        result.output_count != result.matched_build_count ||
        result.matched_build_count > build_rows ||
        result.unmatched_build_count !=
            build_rows - result.matched_build_count ||
        result.marker_count != build_rows) {
        throw ExecutorException(
            "TQEX build-output persistent hash join match finalization returned invalid counters");
    }
    program.build_matches_finalized = true;
    return result;
}

NativePersistentHashJoinMatchedBuildWindow
NativeAggregateBackend::ProjectPersistentHashJoinMatchedBuildWindow(
    const NativePersistentHashJoinProgram &program, int64_t window_offset,
    int64_t max_output_rows, int64_t max_output_payload_bytes,
    int64_t max_live_payload_bytes) const {
    auto project_fn = RequireFeature(
        hash_join_state_project_matched_build_window,
        "build-output persistent hash join", "matched build projection");
    auto row_count_fn = RequireFeature(
        batch_row_count, "build-output persistent hash join batch metadata",
        "result validation");
    auto column_count_fn = RequireFeature(
        batch_column_count, "build-output persistent hash join batch metadata",
        "result validation");
    auto device_index_fn = RequireFeature(
        batch_device_index, "build-output persistent hash join batch metadata",
        "result validation");
    if (program.device_index != device_index ||
        !program.build_matches_finalized ||
        program.join_kind != TQEX_HASH_JOIN_KIND_SEMI ||
        program.probe_is_left || program.build_payload_count != 1 ||
        window_offset < 0 || max_output_rows < 0 ||
        max_output_payload_bytes < 0 || max_live_payload_bytes <= 0) {
        throw InvalidInputException(
            "TQEX build-output persistent hash join window contract is invalid");
    }
    NativeBatchOwnership batch_guard;
    batch_guard.backend = this;
    NativePersistentHashJoinMatchedBuildWindow result;
    std::array<char, TQEX_HASH_JOIN_C_API_ERROR_CAPACITY> error {};
    if (project_fn(
            program.state, window_offset, max_output_rows,
            max_output_payload_bytes, max_live_payload_bytes,
            &batch_guard.batch, &result.matched_build_total,
            &result.window_row_count, &result.next_window_offset,
            error.data(), error.size()) != 0 || !batch_guard.batch) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown matched build window projection failure";
        throw ExecutorException(
            "TQEX build-output persistent hash join window projection failed: " +
            detail);
    }
    if (result.matched_build_total < 0 || result.window_row_count < 0 ||
        result.window_row_count > max_output_rows ||
        result.next_window_offset !=
            window_offset + result.window_row_count ||
        result.next_window_offset > result.matched_build_total ||
        row_count_fn(batch_guard.batch) != result.window_row_count ||
        column_count_fn(batch_guard.batch) != 1 ||
        device_index_fn(batch_guard.batch) != device_index) {
        throw ExecutorException(
            "TQEX build-output persistent hash join window returned invalid metadata or batch schema");
    }
    result.batch = batch_guard.Release();
    return result;
}

int64_t NativeAggregateBackend::PersistentHashJoinBuildRowCount(
    const NativePersistentHashJoinProgram &program) const {
    auto count_fn = RequireFeature(
        hash_join_state_build_row_count, "persistent hash join", "build row count");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX persistent hash join returned an invalid build row count");
    }
    return count;
}

int64_t NativeAggregateBackend::PersistentHashJoinAllocatedBuildCapacity(
    const NativePersistentHashJoinProgram &program) const {
    auto count_fn = RequireFeature(
        hash_join_state_allocated_build_capacity, "persistent hash join",
        "allocated build capacity");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX persistent hash join returned an invalid allocated build capacity");
    }
    return count;
}

int64_t NativeAggregateBackend::PersistentHashJoinIndexRunCount(
    const NativePersistentHashJoinProgram &program) const {
    auto count_fn = RequireFeature(
        hash_join_state_index_run_count, "persistent hash join", "index run count");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX persistent hash join returned an invalid index run count");
    }
    return count;
}

int64_t NativeAggregateBackend::PersistentHashJoinCurrentPayloadBytes(
    const NativePersistentHashJoinProgram &program) const {
    auto count_fn = RequireFeature(
        hash_join_state_current_payload_bytes, "bounded persistent hash join",
        "current logical payload bytes");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded persistent hash join returned invalid current payload bytes");
    }
    return count;
}

int64_t NativeAggregateBackend::PersistentHashJoinPeakPayloadBytes(
    const NativePersistentHashJoinProgram &program) const {
    auto count_fn = RequireFeature(
        hash_join_state_peak_payload_bytes, "bounded persistent hash join",
        "peak logical payload bytes");
    if (program.device_index != device_index) {
        throw InvalidInputException(
            "TQEX persistent hash join program belongs to another backend device");
    }
    const auto count = count_fn(program.state);
    if (count < 0) {
        throw ExecutorException(
            "TQEX bounded persistent hash join returned invalid peak payload bytes");
    }
    return count;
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

shared_ptr<NativeStringDictionaryProgram>
NativeAggregateBackend::CreateStringDictionary(
    int64_t max_rows, int64_t max_unique_values,
    int64_t max_string_bytes, int64_t max_live_payload_bytes) const {
    auto create_fn = RequireFeature(
        string_dictionary_create, "VARCHAR dictionary", "bounded creation");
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
        string_dictionary_phase, "VARCHAR dictionary", "phase inspection");
    auto device_fn = RequireFeature(
        string_dictionary_device_index, "VARCHAR dictionary", "device inspection");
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
        string_dictionary_update_batch, "VARCHAR dictionary", "build update");
    auto device_fn = RequireFeature(
        string_dictionary_device_index, "VARCHAR dictionary", "device inspection");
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
        string_dictionary_finalize, "VARCHAR dictionary", "finalize");
    auto device_fn = RequireFeature(
        string_dictionary_device_index, "VARCHAR dictionary", "device inspection");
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
        string_dictionary_domain_info, "VARCHAR dictionary", "domain inspection");
    auto device_fn = RequireFeature(
        string_dictionary_device_index, "VARCHAR dictionary", "device inspection");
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
        string_dictionary_attach_batch, "VARCHAR dictionary", "batch attach");
    auto row_count_fn = RequireFeature(
        batch_row_count, "VARCHAR dictionary batch metadata", "row count");
    auto column_count_fn = RequireFeature(
        batch_column_count, "VARCHAR dictionary batch metadata", "column count");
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
        string_dictionary_estimate_live_payload, "VARCHAR dictionary",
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
        string_dictionary_export_selected, "VARCHAR dictionary",
        "selected export");
    auto view_fn = RequireFeature(
        string_dictionary_selected_view, "VARCHAR dictionary",
        "selected export view");
    auto destroy_fn = RequireFeature(
        string_dictionary_selected_destroy, "VARCHAR dictionary",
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
        string_dictionary_phase, "VARCHAR dictionary", "phase metric");
    auto device_fn = RequireFeature(
        string_dictionary_device_index, "VARCHAR dictionary", "device metric");
    auto row_count_fn = RequireFeature(
        string_dictionary_row_count, "VARCHAR dictionary", "row metric");
    auto category_count_fn = RequireFeature(
        string_dictionary_category_count, "VARCHAR dictionary", "category metric");
    auto string_bytes_fn = RequireFeature(
        string_dictionary_current_string_bytes, "VARCHAR dictionary",
        "string-byte metric");
    auto current_payload_fn = RequireFeature(
        string_dictionary_current_live_payload_bytes, "VARCHAR dictionary",
        "current payload metric");
    auto peak_payload_fn = RequireFeature(
        string_dictionary_peak_live_payload_bytes, "VARCHAR dictionary",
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

const tqex_compact_count_api *NativeAggregateBackend::CompactTextCountAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_rocm_compact_text_count_v1)>(handle,
        "tqex_rocm_compact_text_count_v1");
    return get ? get() : nullptr;
}

const tqex_compact_count_api *NativeAggregateBackend::CompactCountAPI(bool large_input, bool minute_key, bool case_key, bool distinct) const {
    const auto get = LoadSymbol<decltype(&tqex_rocm_compact_count_v1)>(handle,
        distinct ? "tqex_rocm_compact_distinct_v1" : case_key ? "tqex_rocm_compact_case_count_v1" : minute_key ? "tqex_rocm_compact_minute_count_v1" : large_input ? "tqex_rocm_compact_count_v2" : "tqex_rocm_compact_count_v1");
    return get ? get() : nullptr;
}

uintptr_t NativeAggregateBackend::ModuleIdentity() const {
    return reinterpret_cast<uintptr_t>(handle);
}

decltype(&tqex_rocm_small_text_min_count_v1) NativeAggregateBackend::SmallTextMinCountAPI() const {
    return LoadSymbol<decltype(&tqex_rocm_small_text_min_count_v1)>(handle, "tqex_rocm_small_text_min_count_v1");
}

const tqex_text_contains_api *NativeAggregateBackend::TextContainsAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_rocm_text_contains_v1)>(handle, "tqex_rocm_text_contains_v1");
    return get ? get() : nullptr;
}

const tqex_async_contains_api *NativeAggregateBackend::AsyncContainsAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_rocm_async_contains_v1)>(handle, "tqex_rocm_async_contains_v1");
    return get ? get() : nullptr;
}

const tqex_length_avg::API *NativeAggregateBackend::LengthAvgAPI(bool byte_length) const {
    const auto get = LoadSymbol<decltype(&tqex_rocm_length_avg_v1)>(
        handle, byte_length ? "tqex_rocm_byte_length_avg_v1" : "tqex_rocm_length_avg_v1");
    return get ? get() : nullptr;
}

const tqex_pair_stats::API *NativeAggregateBackend::PairStatsAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_rocm_pair_stats_v1)>(handle, "tqex_rocm_pair_stats_v1");
    return get ? get() : nullptr;
}

const tqex_tcr_fused::FixedReduceAPI *NativeAggregateBackend::FixedReduceTLAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_tl_fixed_reduce_v1)>(handle, "tqex_tl_fixed_reduce_v1");
    return get ? get() : nullptr;
}

const tqex_tcr_fused::DistinctI64API *NativeAggregateBackend::DistinctI64TLAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_tl_distinct_i64_v1)>(handle, "tqex_tl_distinct_i64_v1");
    return get ? get() : nullptr;
}

const tqex_tcr_fused::PairHeavyAPI *NativeAggregateBackend::PairHeavyTLAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_tl_pair_heavy_v1)>(handle, "tqex_tl_pair_heavy_v1");
    return get ? get() : nullptr;
}

const tqex_tcr_fused::StringDistinctAPI *NativeAggregateBackend::StringDistinctTLAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_tl_string_distinct_v1)>(handle, "tqex_tl_string_distinct_v1");
    return get ? get() : nullptr;
}

const tqex_tcr_fused::StringKeyAggAPI *NativeAggregateBackend::StringKeyAggTLAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_tl_string_key_agg_v1)>(handle, "tqex_tl_string_key_agg_v1");
    return get ? get() : nullptr;
}

const tqex_tcr_fused::StringContainsAPI *NativeAggregateBackend::StringContainsTLAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_tl_string_contains_v1)>(handle, "tqex_tl_string_contains_v1");
    return get ? get() : nullptr;
}

const tqex_tcr_fused::SmallGroupedAggAPI *NativeAggregateBackend::SmallGroupedAggTLAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_tl_small_grouped_agg_v1)>(handle, "tqex_tl_small_grouped_agg_v1");
    return get ? get() : nullptr;
}

const tqex_tcr_fused::StringCountTopNAPI *NativeAggregateBackend::StringCountTopNTLAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_tl_string_count_topn_v1)>(handle, "tqex_tl_string_count_topn_v1");
    return get ? get() : nullptr;
}

const tqex_gpu_store::GpuColumnStoreAPI *NativeAggregateBackend::GpuColumnStoreAPI() const {
    const char *override_lib = std::getenv("TQEX_LIBTORCH_LIBRARY");
    if (!override_lib || !override_lib[0]) {
        if (const auto *fast_api = FastGpuColumnStoreAPI()) {
            return fast_api;
        }
    }
    const auto get = LoadSymbol<decltype(&tqex_gpu_column_store_v1)>(handle, "tqex_gpu_column_store_v1");
    return get ? get() : nullptr;
}

const tqex_int_distinct::API *NativeAggregateBackend::IntDistinctAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_rocm_int_distinct_v1)>(handle, "tqex_rocm_int_distinct_v1");
    return get ? get() : nullptr;
}

const tqex_numeric_count::API *NativeAggregateBackend::NumericCountAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_rocm_numeric_count_v1)>(handle, "tqex_rocm_numeric_count_v1");
    return get ? get() : nullptr;
}

const tqex_fixed_scan_reduce::API *NativeAggregateBackend::FixedScanReduceAPI() const {
    const auto get = LoadSymbol<decltype(&tqex_rocm_fixed_scan_reduce_v1)>(handle, "tqex_rocm_fixed_scan_reduce_v1");
    return get ? get() : nullptr;
}

decltype(&tqex_rocm_compact_count_window_v1) NativeAggregateBackend::CompactCountWindowAPI() const {
    return LoadSymbol<decltype(&tqex_rocm_compact_count_window_v1)>(handle, "tqex_rocm_compact_count_window_v1");
}

decltype(&tqex_rocm_host_window_v1) NativeAggregateBackend::HostWindowAPI() const {
    return LoadSymbol<decltype(&tqex_rocm_host_window_v1)>(handle, "tqex_rocm_host_window_v1");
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
