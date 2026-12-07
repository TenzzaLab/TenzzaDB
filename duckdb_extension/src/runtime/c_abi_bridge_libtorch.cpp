// SPDX-License-Identifier: Apache-2.0
// Dynamic loader and capability verifier for libtqex_libtorch.so (including CPU-only fallback).
#include "c_abi_bridge_internal.hpp"

#include "duckdb/common/dl.hpp"

#include <algorithm>
#include <array>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace duckdb {
namespace tqex {

namespace {

struct CachedNativeBackend {
    int32_t device_index = -1;
    uint64_t requirements_mask = 0;
    string path;
    weak_ptr<NativeAggregateBackend> backend;
};

std::mutex native_backend_cache_lock;
vector<CachedNativeBackend> native_backend_cache;

} // namespace

shared_ptr<NativeAggregateBackend> NativeAggregateBackend::Open(
    int32_t device_index, const NativeAggregateBackendRequirements &requirements, string &error,
    std::shared_future<void> *query_check, const string &only_path) {
    using S = CAbiBridgeSymbols;
    auto effective_requirements = requirements;
    effective_requirements.decimal_affine_product_sum =
        effective_requirements.decimal_affine_product_sum ||
        effective_requirements.decimal_product_sum;
    const auto candidates = only_path.empty() ? BackendCandidates() : vector<string>{only_path};
    const auto requirements_mask = BackendRequirementsMask(effective_requirements);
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

        auto version = LoadOptionalSymbol<S::VersionFunction>(handle, requirements.standard_aggregate, "tqex_aggregate_c_api_version");
        auto available = LoadOptionalSymbol<S::AvailableFunction>(handle, requirements.standard_aggregate, "tqex_aggregate_backend_available");
        auto create = LoadOptionalSymbol<S::CreateFunction>(handle, requirements.standard_aggregate, "tqex_aggregate_state_create");
        auto update = LoadOptionalSymbol<S::UpdateFunction>(handle, requirements.standard_aggregate, "tqex_aggregate_state_update");
        auto update_batch = LoadOptionalSymbol<S::UpdateBatchFunction>(handle, requirements.standard_aggregate, "tqex_aggregate_state_update_batch");
        auto update_many_batch = LoadOptionalSymbol<S::UpdateManyBatchFunction>(handle, requirements.standard_aggregate, "tqex_aggregate_state_update_many_batch");
        auto finalize = LoadOptionalSymbol<S::FinalizeFunction>(handle, requirements.standard_aggregate, "tqex_aggregate_state_finalize");
        auto destroy = LoadOptionalSymbol<S::DestroyFunction>(handle, requirements.standard_aggregate, "tqex_aggregate_state_destroy");
        auto batch_version = LoadSymbol<S::BatchVersionFunction>(handle, "tqex_batch_c_api_version");
        auto batch_create = LoadSymbol<S::BatchCreateFunction>(handle, "tqex_batch_create");
        auto batch_add_column = LoadSymbol<S::BatchAddColumnFunction>(handle, "tqex_batch_add_column");
        auto batch_append_scalar = LoadSymbol<S::BatchAppendScalarFunction>(handle, "tqex_batch_append_scalar");
        auto batch_destroy = LoadSymbol<S::BatchDestroyFunction>(handle, "tqex_batch_destroy");
        const bool string_features = requirements.string_filter || requirements.string_distinct || requirements.string_append_bool || requirements.string_group_key || requirements.grouped_string_min;
        const bool string_transform_dictionary_result_features = requirements.string_transform_dictionary_result;
        const bool string_transform_features = requirements.string_transform || string_transform_dictionary_result_features;
        const bool string_case_dictionary_result_features = requirements.string_case_dictionary_result;
        const bool string_case_features = requirements.string_case || string_case_dictionary_result_features;
        const bool string_dictionary_features = requirements.string_dictionary || string_transform_dictionary_result_features || string_case_dictionary_result_features;
        const bool string_transform_dictionary_lut_features = requirements.string_transform && requirements.string_dictionary;
        const bool string_derived_features = string_transform_features || string_case_features;
        const bool string_batch_features = string_features || string_derived_features || requirements.representative_payload || string_dictionary_features;
        const bool any_hash_join = requirements.hash_join_batch_project || requirements.persistent_hash_join || requirements.persistent_hash_join_build_output;
        const bool persistent_hash_join_features = requirements.persistent_hash_join || requirements.persistent_hash_join_build_output;
        const bool bounded_group_key = persistent_hash_join_features && requirements.group_key;
        const bool any_grouped_aggregate = requirements.grouped_aggregate || requirements.grouped_dictionary_distinct_once;
        const bool any_composite_group_key = requirements.composite_group_key || requirements.bounded_composite_group_key;
        auto batch_add_string_column = LoadSymbol<S::BatchAddStringColumnFunction>(handle, "tqex_batch_add_string_column");
        auto batch_row_count = LoadOptionalSymbol<S::BatchRowCountFunction>(handle, requirements.sort || requirements.batch_selection_export || persistent_hash_join_features || string_dictionary_features, "tqex_batch_row_count");
        auto batch_column_count = LoadOptionalSymbol<S::BatchColumnCountFunction>(handle, string_derived_features || persistent_hash_join_features || string_dictionary_features, "tqex_batch_column_count");
        auto batch_device_index = LoadSymbol<S::BatchDeviceIndexFunction>(handle, "tqex_batch_device_index");
        auto batch_export_selection = LoadOptionalSymbol<S::BatchExportSelectionFunction>(handle, requirements.batch_selection_export, "tqex_batch_export_selection");
        auto batch_reset_selection = LoadSymbol<S::BatchResetSelectionFunction>(handle, "tqex_batch_reset_selection");
        auto batch_intersect_selection_bool_slot = LoadSymbol<S::BatchIntersectSelectionBoolSlotFunction>(handle, "tqex_batch_intersect_selection_bool_slot");
        auto hash_join_version = LoadOptionalSymbol<S::HashJoinVersionFunction>(handle, any_hash_join, "tqex_hash_join_c_api_version");
        auto hash_join_available = LoadOptionalSymbol<S::HashJoinAvailableFunction>(handle, any_hash_join, "tqex_hash_join_backend_available");
        auto hash_join_execute_batch_project = LoadOptionalSymbol<S::HashJoinExecuteBatchProjectFunction>(handle, requirements.hash_join_batch_project, "tqex_hash_join_execute_batch_project");
        auto hash_join_state_create = LoadOptionalSymbol<S::HashJoinStateCreateFunction>(handle, persistent_hash_join_features, "tqex_hash_join_state_create");
        auto hash_join_state_create_bounded = LoadOptionalSymbol<S::HashJoinStateCreateBoundedFunction>(handle, requirements.persistent_hash_join, "tqex_hash_join_state_create_bounded");
        auto hash_join_state_create_build_output_bounded = LoadOptionalSymbol<S::HashJoinStateCreateBuildOutputBoundedFunction>(handle, requirements.persistent_hash_join_build_output, "tqex_hash_join_state_create_build_output_bounded");
        auto hash_join_state_build_update_batch = LoadOptionalSymbol<S::HashJoinStateBuildUpdateBatchFunction>(handle, persistent_hash_join_features, "tqex_hash_join_state_build_update_batch");
        auto hash_join_state_finalize_build = LoadOptionalSymbol<S::HashJoinStateFinalizeBuildFunction>(handle, persistent_hash_join_features, "tqex_hash_join_state_finalize_build");
        auto hash_join_state_probe_batch_project = LoadOptionalSymbol<S::HashJoinStateProbeBatchProjectFunction>(handle, requirements.persistent_hash_join, "tqex_hash_join_state_probe_batch_project");
        auto hash_join_state_probe_batch_project_bounded = LoadOptionalSymbol<S::HashJoinStateProbeBatchProjectBoundedFunction>(handle, requirements.persistent_hash_join, "tqex_hash_join_state_probe_batch_project_bounded");
        auto hash_join_state_accumulate_build_matches = LoadOptionalSymbol<S::HashJoinStateAccumulateBuildMatchesFunction>(handle, requirements.persistent_hash_join_build_output, "tqex_hash_join_state_accumulate_build_matches");
        auto hash_join_state_finalize_build_matches = LoadOptionalSymbol<S::HashJoinStateFinalizeBuildMatchesFunction>(handle, requirements.persistent_hash_join_build_output, "tqex_hash_join_state_finalize_build_matches");
        auto hash_join_state_project_matched_build_window = LoadOptionalSymbol<S::HashJoinStateProjectMatchedBuildWindowFunction>(handle, requirements.persistent_hash_join_build_output, "tqex_hash_join_state_project_matched_build_window");
        auto hash_join_state_build_row_count = LoadOptionalSymbol<S::HashJoinStateCountFunction>(handle, persistent_hash_join_features, "tqex_hash_join_state_build_row_count");
        auto hash_join_state_allocated_build_capacity = LoadOptionalSymbol<S::HashJoinStateCountFunction>(handle, persistent_hash_join_features, "tqex_hash_join_state_allocated_build_capacity");
        auto hash_join_state_index_run_count = LoadOptionalSymbol<S::HashJoinStateCountFunction>(handle, persistent_hash_join_features, "tqex_hash_join_state_index_run_count");
        auto hash_join_state_current_payload_bytes = LoadOptionalSymbol<S::HashJoinStateCountFunction>(handle, persistent_hash_join_features, "tqex_hash_join_state_current_payload_bytes");
        auto hash_join_state_peak_payload_bytes = LoadOptionalSymbol<S::HashJoinStateCountFunction>(handle, persistent_hash_join_features, "tqex_hash_join_state_peak_payload_bytes");
        auto hash_join_state_destroy = LoadOptionalSymbol<S::HashJoinStateDestroyFunction>(handle, persistent_hash_join_features, "tqex_hash_join_state_destroy");
        auto dictionary_count_once_version = LoadOptionalSymbol<S::DictionaryCountOnceVersionFunction>(handle, requirements.dictionary_count_once, "tqex_dictionary_count_once_c_api_version");
        auto dictionary_count_once_available = LoadOptionalSymbol<S::DictionaryCountOnceAvailableFunction>(handle, requirements.dictionary_count_once, "tqex_dictionary_count_once_backend_available");
        auto dictionary_count_once_export_ordered_window = LoadOptionalSymbol<S::DictionaryCountOnceExportOrderedWindowFunction>(handle, requirements.dictionary_count_once, "tqex_dictionary_count_once_export_ordered_window");
        auto numeric_pair_count_window_version = LoadOptionalSymbol<S::NumericPairCountWindowVersionFunction>(handle, requirements.numeric_pair_count_window, "tqex_numeric_pair_count_window_c_api_version");
        auto numeric_pair_count_window_available = LoadOptionalSymbol<S::NumericPairCountWindowAvailableFunction>(handle, requirements.numeric_pair_count_window, "tqex_numeric_pair_count_window_backend_available");
        auto numeric_pair_count_window_export = LoadOptionalSymbol<S::NumericPairCountWindowExportFunction>(handle, requirements.numeric_pair_count_window, "tqex_numeric_pair_count_window_export_ordered");
        auto multi_key_count_once_version = LoadOptionalSymbol<S::MultiKeyCountOnceVersionFunction>(handle, requirements.multi_key_count_once, "tqex_multi_key_count_once_c_api_version");
        auto multi_key_count_once_available = LoadOptionalSymbol<S::MultiKeyCountOnceAvailableFunction>(handle, requirements.multi_key_count_once, "tqex_multi_key_count_once_backend_available");
        auto multi_key_count_once_export = LoadOptionalSymbol<S::MultiKeyCountOnceExportFunction>(handle, requirements.multi_key_count_once, "tqex_multi_key_count_once_export_ordered");
        auto temporal_count_once_version = LoadOptionalSymbol<S::TemporalCountOnceVersionFunction>(handle, requirements.temporal_count_once, "tqex_temporal_count_once_c_api_version");
        auto temporal_count_once_available = LoadOptionalSymbol<S::TemporalCountOnceAvailableFunction>(handle, requirements.temporal_count_once, "tqex_temporal_count_once_backend_available");
        auto temporal_count_once_export = LoadOptionalSymbol<S::TemporalCountOnceExportFunction>(handle, requirements.temporal_count_once, "tqex_temporal_count_once_export_minute_ordered_window");
        auto string_dictionary_version = LoadOptionalSymbol<S::StringDictionaryVersionFunction>(handle, string_dictionary_features, "tqex_string_dictionary_c_api_version");
        auto string_dictionary_available = LoadOptionalSymbol<S::StringDictionaryAvailableFunction>(handle, string_dictionary_features, "tqex_string_dictionary_backend_available");
        auto string_dictionary_create = LoadOptionalSymbol<S::StringDictionaryCreateFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_create_bounded");
        auto string_dictionary_update_batch = LoadOptionalSymbol<S::StringDictionaryUpdateBatchFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_update_batch");
        auto string_dictionary_finalize = LoadOptionalSymbol<S::StringDictionaryFinalizeFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_finalize");
        auto string_dictionary_attach_batch = LoadOptionalSymbol<S::StringDictionaryAttachBatchFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_attach_batch");
        auto string_dictionary_estimate_live_payload = LoadOptionalSymbol<S::StringDictionaryEstimateLivePayloadFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_estimate_live_payload");
        auto string_dictionary_domain_info = LoadOptionalSymbol<S::StringDictionaryDomainInfoFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_domain_info");
        auto string_dictionary_export_selected = LoadOptionalSymbol<S::StringDictionaryExportSelectedFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_export_selected");
        auto string_dictionary_selected_view = LoadOptionalSymbol<S::StringDictionarySelectedViewFunction>(handle, string_dictionary_features, "tqex_string_dictionary_selected_export_view");
        auto string_dictionary_selected_destroy = LoadOptionalSymbol<S::StringDictionarySelectedDestroyFunction>(handle, string_dictionary_features, "tqex_string_dictionary_selected_export_destroy");
        auto string_dictionary_phase = LoadOptionalSymbol<S::StringDictionaryInt32MetricFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_phase");
        auto string_dictionary_device_index = LoadOptionalSymbol<S::StringDictionaryInt32MetricFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_device_index");
        auto string_dictionary_row_count = LoadOptionalSymbol<S::StringDictionaryInt64MetricFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_row_count");
        auto string_dictionary_category_count = LoadOptionalSymbol<S::StringDictionaryInt64MetricFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_category_count");
        auto string_dictionary_current_string_bytes = LoadOptionalSymbol<S::StringDictionaryInt64MetricFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_current_string_bytes");
        auto string_dictionary_current_live_payload_bytes = LoadOptionalSymbol<S::StringDictionaryInt64MetricFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_current_live_payload_bytes");
        auto string_dictionary_peak_live_payload_bytes = LoadOptionalSymbol<S::StringDictionaryInt64MetricFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_peak_live_payload_bytes");
        auto string_dictionary_destroy = LoadOptionalSymbol<S::StringDictionaryDestroyFunction>(handle, string_dictionary_features, "tqex_string_dictionary_state_destroy");
        auto grouped_version = LoadOptionalSymbol<S::GroupedVersionFunction>(handle, any_grouped_aggregate, "tqex_grouped_aggregate_c_api_version");
        auto grouped_available = LoadOptionalSymbol<S::GroupedAvailableFunction>(handle, any_grouped_aggregate, "tqex_grouped_aggregate_backend_available");
        auto grouped_create = LoadOptionalSymbol<S::GroupedCreateFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_create");
        auto grouped_create_bounded = LoadOptionalSymbol<S::GroupedCreateBoundedFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_create_bounded");
        auto grouped_reserve = LoadOptionalSymbol<S::GroupedReserveFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_reserve");
        auto grouped_active_group_count = LoadOptionalSymbol<S::GroupedCountFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_active_group_count");
        auto grouped_allocated_group_capacity = LoadOptionalSymbol<S::GroupedCountFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_allocated_group_capacity");
        auto grouped_max_group_count = LoadOptionalSymbol<S::GroupedCountFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_max_group_count");
        auto grouped_update = LoadOptionalSymbol<S::GroupedUpdateFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_update");
        auto grouped_update_batch = LoadOptionalSymbol<S::GroupedUpdateBatchFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_update_batch");
        auto grouped_update_many_batch = LoadOptionalSymbol<S::GroupedUpdateManyBatchFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_update_many_batch");
        auto grouped_gather_batch = LoadOptionalSymbol<S::GroupedGatherBatchFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_gather_batch");
        auto grouped_gather_sum_greater_than_batch = LoadOptionalSymbol<S::GroupedGatherSumGreaterThanBatchFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_gather_sum_greater_than_batch");
        auto grouped_finalize = LoadOptionalSymbol<S::GroupedFinalizeFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_finalize");
        auto grouped_select_topn = LoadOptionalSymbol<S::GroupedSelectTopNFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_select_topn_group_ids");
        auto grouped_select_filtered_topn = LoadOptionalSymbol<S::GroupedSelectFilteredTopNFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_select_filtered_topn_group_ids");
        auto grouped_estimate_ordered_topn_workspace = LoadOptionalSymbol<S::GroupedEstimateOrderedTopNWorkspaceFunction>(handle, requirements.grouped_ordered_topn, "tqex_grouped_aggregate_state_estimate_ordered_topn_workspace");
        auto grouped_select_ordered_topn = LoadOptionalSymbol<S::GroupedSelectOrderedTopNFunction>(handle, requirements.grouped_ordered_topn, "tqex_grouped_aggregate_state_select_ordered_topn_group_ids");
        auto grouped_finalize_selected = LoadOptionalSymbol<S::GroupedFinalizeSelectedFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_finalize_selected");
        auto grouped_distinct_once_create_batch = LoadOptionalSymbol<S::GroupedDistinctOnceCreateBatchFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_distinct_once_create_batch");
        auto grouped_distinct_once_group_count = LoadOptionalSymbol<S::GroupedDistinctOnceGroupCountFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_distinct_once_group_count");
        auto grouped_distinct_once_export_count_ordered = LoadOptionalSymbol<S::GroupedDistinctOnceExportCountOrderedFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_distinct_once_export_count_ordered");
        auto grouped_distinct_once_destroy = LoadOptionalSymbol<S::GroupedDistinctOnceDestroyFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_distinct_once_destroy");
        auto grouped_dictionary_distinct_once_create_batch = LoadOptionalSymbol<S::GroupedDictionaryDistinctOnceCreateBatchFunction>(handle, requirements.grouped_dictionary_distinct_once, "tqex_grouped_dictionary_distinct_once_create_batch");
        auto grouped_dictionary_distinct_once_row_count = LoadOptionalSymbol<S::GroupedDictionaryDistinctOnceRowCountFunction>(handle, requirements.grouped_dictionary_distinct_once, "tqex_grouped_dictionary_distinct_once_row_count");
        auto grouped_dictionary_distinct_once_export_count = LoadOptionalSymbol<S::GroupedDictionaryDistinctOnceExportCountFunction>(handle, requirements.grouped_dictionary_distinct_once, "tqex_grouped_dictionary_distinct_once_export_count");
        auto grouped_dictionary_distinct_once_destroy = LoadOptionalSymbol<S::GroupedDictionaryDistinctOnceDestroyFunction>(handle, requirements.grouped_dictionary_distinct_once, "tqex_grouped_dictionary_distinct_once_destroy");
        auto grouped_destroy = LoadOptionalSymbol<S::GroupedDestroyFunction>(handle, requirements.grouped_aggregate, "tqex_grouped_aggregate_state_destroy");
        auto grouped_topn_pipeline_version = LoadOptionalSymbol<S::GroupedTopNPipelineVersionFunction>(handle, requirements.grouped_topn_pipeline, "tqex_grouped_topn_pipeline_c_api_version");
        auto grouped_topn_pipeline_available = LoadOptionalSymbol<S::GroupedTopNPipelineAvailableFunction>(handle, requirements.grouped_topn_pipeline, "tqex_grouped_topn_pipeline_backend_available");
        auto grouped_topn_pipeline_create = LoadOptionalSymbol<S::GroupedTopNPipelineCreateFunction>(handle, requirements.grouped_topn_pipeline, "tqex_grouped_topn_pipeline_state_create");
        auto grouped_topn_pipeline_prepare = LoadOptionalSymbol<S::GroupedTopNPipelinePrepareFunction>(handle, requirements.grouped_topn_pipeline, "tqex_grouped_topn_pipeline_state_prepare_batch");
        auto grouped_topn_pipeline_capture = LoadOptionalSymbol<S::GroupedTopNPipelineStateFunction>(handle, requirements.grouped_topn_pipeline, "tqex_grouped_topn_pipeline_state_capture");
        auto grouped_topn_pipeline_replay = LoadOptionalSymbol<S::GroupedTopNPipelineStateFunction>(handle, requirements.grouped_topn_pipeline, "tqex_grouped_topn_pipeline_state_replay");
        auto grouped_topn_pipeline_export = LoadOptionalSymbol<S::GroupedTopNPipelineExportFunction>(handle, requirements.grouped_topn_pipeline, "tqex_grouped_topn_pipeline_state_export");
        auto grouped_topn_pipeline_metrics = LoadOptionalSymbol<S::GroupedTopNPipelineMetricsFunction>(handle, requirements.grouped_topn_pipeline, "tqex_grouped_topn_pipeline_state_metrics");
        auto grouped_topn_pipeline_destroy = LoadOptionalSymbol<S::GroupedTopNPipelineDestroyFunction>(handle, requirements.grouped_topn_pipeline, "tqex_grouped_topn_pipeline_state_destroy");
        auto grouped_string_min_version = LoadOptionalSymbol<S::GroupedStringMinVersionFunction>(handle, requirements.grouped_string_min, "tqex_grouped_string_min_c_api_version");
        auto grouped_string_min_available = LoadOptionalSymbol<S::GroupedStringMinAvailableFunction>(handle, requirements.grouped_string_min, "tqex_grouped_string_min_backend_available");
        auto grouped_string_min_create = LoadOptionalSymbol<S::GroupedStringMinCreateFunction>(handle, requirements.grouped_string_min, "tqex_grouped_string_min_state_create");
        auto grouped_string_min_reserve = LoadOptionalSymbol<S::GroupedStringMinReserveFunction>(handle, requirements.grouped_string_min, "tqex_grouped_string_min_state_reserve");
        auto grouped_string_min_update_batch = LoadOptionalSymbol<S::GroupedStringMinUpdateBatchFunction>(handle, requirements.grouped_string_min, "tqex_grouped_string_min_state_update_batch");
        auto grouped_string_min_finalize_selected = LoadOptionalSymbol<S::GroupedStringMinFinalizeSelectedFunction>(handle, requirements.grouped_string_min, "tqex_grouped_string_min_state_finalize_selected");
        auto grouped_string_min_destroy = LoadOptionalSymbol<S::GroupedStringMinDestroyFunction>(handle, requirements.grouped_string_min, "tqex_grouped_string_min_state_destroy");
        auto group_key_version = LoadOptionalSymbol<S::GroupKeyVersionFunction>(handle, requirements.group_key, "tqex_group_key_c_api_version");
        auto group_key_available = LoadOptionalSymbol<S::GroupKeyAvailableFunction>(handle, requirements.group_key, "tqex_group_key_backend_available");
        auto group_key_unique_count_create_batch = LoadOptionalSymbol<S::GroupKeyUniqueCountCreateBatchFunction>(handle, requirements.group_key, "tqex_group_key_unique_count_create_batch");
        auto group_key_unique_count_create_batch_proven_zero_based_domain = LoadOptionalSymbol<S::GroupKeyUniqueCountCreateProvenZeroBasedDomainFunction>(handle, requirements.group_key, "tqex_group_key_unique_count_create_batch_proven_zero_based_domain");
        auto group_key_unique_count_valid_group_count = LoadOptionalSymbol<S::GroupKeyUniqueCountValidGroupCountFunction>(handle, requirements.group_key, "tqex_group_key_unique_count_valid_group_count");
        auto group_key_unique_count_has_null = LoadOptionalSymbol<S::GroupKeyUniqueCountHasNullFunction>(handle, requirements.group_key, "tqex_group_key_unique_count_has_null");
        auto group_key_unique_count_null_count = LoadOptionalSymbol<S::GroupKeyUniqueCountNullCountFunction>(handle, requirements.group_key, "tqex_group_key_unique_count_null_count");
        auto group_key_unique_count_export = LoadOptionalSymbol<S::GroupKeyUniqueCountExportFunction>(handle, requirements.group_key, "tqex_group_key_unique_count_export");
        auto group_key_unique_count_export_ordered = LoadOptionalSymbol<S::GroupKeyUniqueCountExportOrderedFunction>(handle, requirements.group_key, "tqex_group_key_unique_count_export_ordered");
        auto group_key_unique_count_export_ordered_window = LoadOptionalSymbol<S::GroupKeyUniqueCountExportOrderedWindowFunction>(handle, requirements.group_key, "tqex_group_key_unique_count_export_ordered_window");
        auto group_key_unique_count_destroy = LoadOptionalSymbol<S::GroupKeyUniqueCountDestroyFunction>(handle, requirements.group_key, "tqex_group_key_unique_count_destroy");
        auto group_key_create = LoadOptionalSymbol<S::GroupKeyCreateFunction>(handle, requirements.group_key, "tqex_group_key_state_create");
        auto group_key_create_bounded = LoadOptionalSymbol<S::GroupKeyCreateBoundedFunction>(handle, bounded_group_key, "tqex_group_key_state_create_bounded");
        auto group_key_encode_batch = LoadOptionalSymbol<S::GroupKeyEncodeBatchFunction>(handle, requirements.group_key, "tqex_group_key_state_encode_batch");
        auto group_key_lookup_batch = LoadOptionalSymbol<S::GroupKeyLookupBatchFunction>(handle, requirements.group_key, "tqex_group_key_state_lookup_batch");
        auto group_key_active_group_count = LoadOptionalSymbol<S::GroupKeyActiveGroupCountFunction>(handle, requirements.group_key, "tqex_group_key_active_group_count");
        auto group_key_null_group_id = LoadOptionalSymbol<S::GroupKeyNullGroupIdFunction>(handle, requirements.group_key, "tqex_group_key_null_group_id");
        auto group_key_current_payload_bytes = LoadOptionalSymbol<S::GroupKeyPayloadBytesFunction>(handle, bounded_group_key, "tqex_group_key_state_current_payload_bytes");
        auto group_key_peak_payload_bytes = LoadOptionalSymbol<S::GroupKeyPayloadBytesFunction>(handle, bounded_group_key, "tqex_group_key_state_peak_payload_bytes");
        auto group_key_select_topn = LoadOptionalSymbol<S::GroupKeySelectTopNFunction>(handle, requirements.group_key, "tqex_group_key_state_select_topn_dense_ids");
        auto group_key_export_dense_keys = LoadOptionalSymbol<S::GroupKeyExportDenseKeysFunction>(handle, requirements.group_key, "tqex_group_key_state_export_dense_keys");
        auto group_key_export_dense_strings = LoadOptionalSymbol<S::GroupKeyExportDenseStringsFunction>(handle, requirements.group_key, "tqex_group_key_state_export_dense_strings");
        auto group_key_destroy = LoadOptionalSymbol<S::GroupKeyDestroyFunction>(handle, requirements.group_key, "tqex_group_key_state_destroy");
        auto composite_group_key_version = LoadOptionalSymbol<S::CompositeGroupKeyVersionFunction>(handle, any_composite_group_key, "tqex_composite_group_key_c_api_version");
        auto composite_group_key_available = LoadOptionalSymbol<S::CompositeGroupKeyAvailableFunction>(handle, any_composite_group_key, "tqex_composite_group_key_backend_available");
        auto composite_group_key_create = LoadOptionalSymbol<S::CompositeGroupKeyCreateFunction>(handle, requirements.composite_group_key, "tqex_composite_group_key_state_create");
        auto composite_group_key_create_bounded = LoadOptionalSymbol<S::CompositeGroupKeyCreateBoundedFunction>(handle, requirements.bounded_composite_group_key, "tqex_composite_group_key_state_create_bounded");
        auto composite_group_key_create_packed_mixed = LoadOptionalSymbol<S::CompositeGroupKeyCreatePackedMixedFunction>(handle, any_composite_group_key, "tqex_composite_group_key_state_create_packed_mixed");
        auto composite_group_key_encode_batch = LoadOptionalSymbol<S::CompositeGroupKeyEncodeBatchFunction>(handle, any_composite_group_key, "tqex_composite_group_key_state_encode_batch");
        auto composite_group_key_active_group_count = LoadOptionalSymbol<S::CompositeGroupKeyActiveGroupCountFunction>(handle, any_composite_group_key, "tqex_composite_group_key_active_group_count");
        auto composite_group_key_current_string_bytes = LoadOptionalSymbol<S::CompositeGroupKeyCountFunction>(handle, requirements.bounded_composite_group_key, "tqex_composite_group_key_current_string_bytes");
        auto composite_group_key_current_payload_bytes = LoadOptionalSymbol<S::CompositeGroupKeyCountFunction>(handle, requirements.bounded_composite_group_key, "tqex_composite_group_key_current_live_payload_bytes");
        auto composite_group_key_peak_payload_bytes = LoadOptionalSymbol<S::CompositeGroupKeyCountFunction>(handle, requirements.bounded_composite_group_key, "tqex_composite_group_key_peak_live_payload_bytes");
        auto composite_group_key_export_dense_component = LoadOptionalSymbol<S::CompositeGroupKeyExportDenseComponentFunction>(handle, any_composite_group_key, "tqex_composite_group_key_state_export_dense_component");
        auto composite_group_key_export_dense_string_component = LoadOptionalSymbol<S::CompositeGroupKeyExportDenseStringComponentFunction>(handle, any_composite_group_key, "tqex_composite_group_key_state_export_dense_string_component");
        auto composite_group_key_export_selected_dense_component = LoadOptionalSymbol<S::CompositeGroupKeyExportSelectedDenseComponentFunction>(handle, any_composite_group_key, "tqex_composite_group_key_state_export_selected_dense_component");
        auto composite_group_key_export_selected_dense_string_component = LoadOptionalSymbol<S::CompositeGroupKeyExportSelectedDenseStringComponentFunction>(handle, any_composite_group_key, "tqex_composite_group_key_state_export_selected_dense_string_component");
        auto composite_group_key_export_selected_dense_dictionary_codes = LoadOptionalSymbol<S::CompositeGroupKeyExportSelectedDenseDictionaryCodesFunction>(handle, any_composite_group_key, "tqex_composite_group_key_state_export_selected_dense_dictionary_codes");
        auto composite_group_key_destroy = LoadOptionalSymbol<S::CompositeGroupKeyDestroyFunction>(handle, any_composite_group_key, "tqex_composite_group_key_state_destroy");
        auto representative_payload_version = LoadOptionalSymbol<S::RepresentativePayloadVersionFunction>(handle, requirements.representative_payload, "tqex_representative_payload_c_api_version");
        auto representative_payload_available = LoadOptionalSymbol<S::RepresentativePayloadAvailableFunction>(handle, requirements.representative_payload, "tqex_representative_payload_backend_available");
        auto representative_payload_create = LoadOptionalSymbol<S::RepresentativePayloadCreateFunction>(handle, requirements.representative_payload, "tqex_representative_payload_state_create_bounded");
        auto representative_payload_capture = LoadOptionalSymbol<S::RepresentativePayloadCaptureFunction>(handle, requirements.representative_payload, "tqex_representative_payload_state_capture_batch");
        auto representative_payload_finalize_validation = LoadOptionalSymbol<S::RepresentativePayloadFinalizeValidationFunction>(handle, requirements.representative_payload, "tqex_representative_payload_state_finalize_validation");
        auto representative_payload_active_group_count = LoadOptionalSymbol<S::RepresentativePayloadCountFunction>(handle, requirements.representative_payload, "tqex_representative_payload_active_group_count");
        auto representative_payload_current_string_bytes = LoadOptionalSymbol<S::RepresentativePayloadCountFunction>(handle, requirements.representative_payload, "tqex_representative_payload_current_string_bytes");
        auto representative_payload_current_live_payload_bytes = LoadOptionalSymbol<S::RepresentativePayloadCountFunction>(handle, requirements.representative_payload, "tqex_representative_payload_current_live_payload_bytes");
        auto representative_payload_peak_live_payload_bytes = LoadOptionalSymbol<S::RepresentativePayloadCountFunction>(handle, requirements.representative_payload, "tqex_representative_payload_peak_live_payload_bytes");
        auto representative_payload_export_dense_component = LoadOptionalSymbol<S::RepresentativePayloadExportDenseComponentFunction>(handle, requirements.representative_payload, "tqex_representative_payload_state_export_dense_component");
        auto representative_payload_export_dense_string_component = LoadOptionalSymbol<S::RepresentativePayloadExportDenseStringComponentFunction>(handle, requirements.representative_payload, "tqex_representative_payload_state_export_dense_string_component");
        auto representative_payload_export_selected = LoadOptionalSymbol<S::RepresentativePayloadExportSelectedFunction>(handle, requirements.representative_payload, "tqex_representative_payload_state_export_selected");
        auto representative_payload_selected_export_component_view = LoadOptionalSymbol<S::RepresentativePayloadSelectedExportComponentViewFunction>(handle, requirements.representative_payload, "tqex_representative_payload_selected_export_component_view");
        auto representative_payload_selected_export_destroy = LoadOptionalSymbol<S::RepresentativePayloadSelectedExportDestroyFunction>(handle, requirements.representative_payload, "tqex_representative_payload_selected_export_destroy");
        auto representative_payload_destroy = LoadOptionalSymbol<S::RepresentativePayloadDestroyFunction>(handle, requirements.representative_payload, "tqex_representative_payload_state_destroy");
        auto linear_version = LoadOptionalSymbol<S::LinearVersionFunction>(handle, requirements.linear_aggregate, "tqex_linear_aggregate_c_api_version");
        auto linear_available = LoadOptionalSymbol<S::LinearAvailableFunction>(handle, requirements.linear_aggregate, "tqex_linear_aggregate_backend_available");
        auto linear_create = LoadOptionalSymbol<S::LinearCreateFunction>(handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_create");
        auto linear_create_filtered = LoadOptionalSymbol<S::LinearCreateFilteredFunction>(handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_create_filtered");
        auto linear_update = LoadOptionalSymbol<S::LinearUpdateFunction>(handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_update");
        auto linear_update_batch = LoadOptionalSymbol<S::LinearUpdateBatchFunction>(handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_update_batch");
        auto linear_update_batch_filtered = LoadOptionalSymbol<S::LinearUpdateBatchFilteredFunction>(handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_update_batch_filtered");
        auto linear_finalize = LoadOptionalSymbol<S::LinearFinalizeFunction>(handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_finalize");
        auto linear_destroy = LoadOptionalSymbol<S::LinearDestroyFunction>(handle, requirements.linear_aggregate, "tqex_linear_aggregate_state_destroy");
        auto decimal_version = LoadOptionalSymbol<S::DecimalAffineVersionFunction>(handle, effective_requirements.decimal_affine_product_sum, "tqex_decimal_c_api_version");
        auto decimal_available = LoadOptionalSymbol<S::DecimalAffineAvailableFunction>(handle, effective_requirements.decimal_affine_product_sum, "tqex_decimal_backend_available");
        auto decimal_affine_create = LoadOptionalSymbol<S::DecimalAffineCreateFunction>(handle, effective_requirements.decimal_affine_product_sum, "tqex_decimal_affine_product_sum_state_create");
        auto decimal_affine_update_batch = LoadOptionalSymbol<S::DecimalAffineUpdateBatchFunction>(handle, effective_requirements.decimal_affine_product_sum, "tqex_decimal_affine_product_sum_state_update_batch");
        auto decimal_affine_finalize = LoadOptionalSymbol<S::DecimalAffineFinalizeFunction>(handle, effective_requirements.decimal_affine_product_sum, "tqex_decimal_affine_product_sum_state_finalize");
        auto decimal_affine_destroy = LoadOptionalSymbol<S::DecimalAffineDestroyFunction>(handle, effective_requirements.decimal_affine_product_sum, "tqex_decimal_affine_product_sum_state_destroy");
        auto filter_version = LoadOptionalSymbol<S::FilterVersionFunction>(handle, requirements.filter, "tqex_filter_c_api_version");
        auto filter_create = LoadOptionalSymbol<S::FilterCreateFunction>(handle, requirements.filter, "tqex_filter_state_create");
        auto filter_evaluate_batch = LoadOptionalSymbol<S::FilterEvaluateBatchFunction>(handle, requirements.filter, "tqex_filter_state_evaluate_batch");
        auto filter_destroy = LoadOptionalSymbol<S::FilterDestroyFunction>(handle, requirements.filter, "tqex_filter_state_destroy");
        auto expression_version = LoadOptionalSymbol<S::ExpressionVersionFunction>(handle, requirements.expression, "tqex_expression_c_api_version");
        auto expression_create = LoadOptionalSymbol<S::ExpressionCreateFunction>(handle, requirements.expression, "tqex_expression_program_create");
        auto expression_evaluate_batch = LoadOptionalSymbol<S::ExpressionEvaluateBatchFunction>(handle, requirements.expression, "tqex_expression_program_evaluate_batch");
        auto expression_destroy = LoadOptionalSymbol<S::ExpressionDestroyFunction>(handle, requirements.expression, "tqex_expression_program_destroy");
        auto fused_expression_version = LoadSymbol<S::FusedExpressionVersionFunction>(handle, "tqex_fused_expression_c_api_version");
        auto fused_expression_create = LoadSymbol<S::FusedExpressionCreateFunction>(handle, "tqex_fused_expression_program_create");
        auto fused_expression_evaluate_batch = LoadSymbol<S::FusedExpressionEvaluateBatchFunction>(handle, "tqex_fused_expression_program_evaluate_batch");
        auto fused_expression_destroy = LoadSymbol<S::FusedExpressionDestroyFunction>(handle, "tqex_fused_expression_program_destroy");
        if (fused_expression_version &&
        fused_expression_version() != TQEX_FUSED_EXPRESSION_C_API_VERSION) {
        fused_expression_version = nullptr;
        fused_expression_create = nullptr;
        fused_expression_evaluate_batch = nullptr;
        fused_expression_destroy = nullptr;
        }
        auto string_distinct_version = LoadOptionalSymbol<S::StringDistinctVersionFunction>(handle, requirements.string_distinct, "tqex_string_distinct_c_api_version");
        auto string_distinct_available = LoadOptionalSymbol<S::StringDistinctAvailableFunction>(handle, requirements.string_distinct, "tqex_string_distinct_backend_available");
        auto string_distinct_create = LoadOptionalSymbol<S::StringDistinctCreateFunction>(handle, requirements.string_distinct, "tqex_string_distinct_state_create");
        auto string_distinct_update_batch = LoadOptionalSymbol<S::StringDistinctUpdateBatchFunction>(handle, requirements.string_distinct, "tqex_string_distinct_state_update_batch");
        auto string_distinct_finalize = LoadOptionalSymbol<S::StringDistinctFinalizeFunction>(handle, requirements.string_distinct, "tqex_string_distinct_state_finalize");
        auto string_distinct_destroy = LoadOptionalSymbol<S::StringDistinctDestroyFunction>(handle, requirements.string_distinct, "tqex_string_distinct_state_destroy");
        auto string_version = LoadOptionalSymbol<S::StringVersionFunction>(handle, string_features, "tqex_string_c_api_version");
        auto string_create = LoadOptionalSymbol<S::StringCreateFunction>(handle, string_features, "tqex_string_state_create");
        auto string_evaluate_batch = LoadOptionalSymbol<S::StringEvaluateBatchFunction>(handle, string_features, "tqex_string_state_evaluate_batch");
        auto string_evaluate_dictionary_batch = LoadOptionalSymbol<S::StringEvaluateDictionaryBatchFunction>(handle, requirements.string_filter && requirements.string_dictionary, "tqex_string_state_evaluate_dictionary_batch");
        auto string_append_bool = LoadOptionalSymbol<S::StringAppendBoolFunction>(handle, requirements.string_append_bool, "tqex_string_state_evaluate_batch_append_bool_column");
        auto string_destroy = LoadOptionalSymbol<S::StringDestroyFunction>(handle, string_features, "tqex_string_state_destroy");
        auto string_transform_version = LoadOptionalSymbol<S::StringTransformVersionFunction>(handle, string_transform_features, "tqex_string_transform_c_api_version");
        auto string_transform_available = LoadOptionalSymbol<S::StringTransformAvailableFunction>(handle, string_transform_features, "tqex_string_transform_backend_available");
        auto string_transform_create = LoadOptionalSymbol<S::StringTransformCreateFunction>(handle, string_transform_features, "tqex_string_transform_state_create");
        auto string_transform_evaluate_batch = LoadOptionalSymbol<S::StringTransformEvaluateBatchFunction>(handle, string_transform_features, "tqex_string_transform_state_evaluate_batch");
        auto string_transform_evaluate_dictionary_batch = LoadOptionalSymbol<S::StringTransformEvaluateDictionaryBatchFunction>(handle, string_transform_dictionary_lut_features, "tqex_string_transform_state_evaluate_dictionary_batch");
        auto string_transform_prepare_dictionary_result = LoadOptionalSymbol<S::StringTransformPrepareDictionaryResultFunction>(handle, string_transform_dictionary_result_features, "tqex_string_transform_state_prepare_dictionary_result");
        auto string_transform_dictionary_apply_codes_batch = LoadOptionalSymbol<S::StringTransformDictionaryApplyBatchFunction>(handle, string_transform_dictionary_result_features, "tqex_string_transform_dictionary_result_apply_codes_batch");
        auto string_transform_dictionary_apply_source_lengths_batch = LoadOptionalSymbol<S::StringTransformDictionaryApplyBatchFunction>(handle, string_transform_dictionary_result_features, "tqex_string_transform_dictionary_result_apply_source_lengths_batch");
        auto string_transform_dictionary_result_info = LoadOptionalSymbol<S::StringTransformDictionaryInfoFunction>(handle, string_transform_dictionary_result_features, "tqex_string_transform_dictionary_result_info");
        auto string_transform_dictionary_export_selected = LoadOptionalSymbol<S::StringTransformDictionaryExportSelectedFunction>(handle, string_transform_dictionary_result_features, "tqex_string_transform_dictionary_result_export_selected");
        auto string_transform_dictionary_selected_view = LoadOptionalSymbol<S::StringTransformDictionarySelectedViewFunction>(handle, string_transform_dictionary_result_features, "tqex_string_transform_dictionary_selected_export_view");
        auto string_transform_dictionary_selected_destroy = LoadOptionalSymbol<S::StringTransformDictionarySelectedDestroyFunction>(handle, string_transform_dictionary_result_features, "tqex_string_transform_dictionary_selected_export_destroy");
        auto string_transform_dictionary_result_destroy = LoadOptionalSymbol<S::StringTransformDictionaryResultDestroyFunction>(handle, string_transform_dictionary_result_features, "tqex_string_transform_dictionary_result_destroy");
        auto string_transform_destroy = LoadOptionalSymbol<S::StringTransformDestroyFunction>(handle, string_transform_features, "tqex_string_transform_state_destroy");
        auto string_case_version = LoadOptionalSymbol<S::StringCaseVersionFunction>(handle, string_case_features, "tqex_string_case_c_api_version");
        auto string_case_available = LoadOptionalSymbol<S::StringCaseAvailableFunction>(handle, string_case_features, "tqex_string_case_backend_available");
        auto string_case_create = LoadOptionalSymbol<S::StringCaseCreateFunction>(handle, string_case_features, "tqex_string_case_state_create");
        auto string_case_evaluate_batch = LoadOptionalSymbol<S::StringCaseEvaluateBatchFunction>(handle, requirements.string_case, "tqex_string_case_state_evaluate_batch");
        auto string_case_prepare_dictionary_result = LoadOptionalSymbol<S::StringCasePrepareDictionaryResultFunction>(handle, string_case_features, "tqex_string_case_state_prepare_dictionary_result");
        auto string_case_dictionary_apply_codes_batch = LoadOptionalSymbol<S::StringCaseDictionaryApplyBatchFunction>(handle, string_case_features, "tqex_string_case_dictionary_result_apply_codes_batch");
        auto string_case_dictionary_result_info = LoadOptionalSymbol<S::StringCaseDictionaryInfoFunction>(handle, string_case_features, "tqex_string_case_dictionary_result_info");
        auto string_case_dictionary_export_selected = LoadOptionalSymbol<S::StringCaseDictionaryExportSelectedFunction>(handle, string_case_features, "tqex_string_case_dictionary_result_export_selected");
        auto string_case_dictionary_selected_view = LoadOptionalSymbol<S::StringCaseDictionarySelectedViewFunction>(handle, string_case_features, "tqex_string_case_dictionary_selected_export_view");
        auto string_case_dictionary_selected_destroy = LoadOptionalSymbol<S::StringCaseDictionarySelectedDestroyFunction>(handle, string_case_features, "tqex_string_case_dictionary_selected_export_destroy");
        auto string_case_dictionary_result_destroy = LoadOptionalSymbol<S::StringCaseDictionaryResultDestroyFunction>(handle, string_case_features, "tqex_string_case_dictionary_result_destroy");
        auto string_case_destroy = LoadOptionalSymbol<S::StringCaseDestroyFunction>(handle, string_case_features, "tqex_string_case_state_destroy");
        auto sort_version = LoadOptionalSymbol<S::SortVersionFunction>(handle, requirements.sort, "tqex_sort_c_api_version");
        auto sort_available = LoadOptionalSymbol<S::SortAvailableFunction>(handle, requirements.sort, "tqex_sort_backend_available");
        auto sort_row_indices = LoadOptionalSymbol<S::SortRowIndicesFunction>(handle, requirements.sort, "tqex_sort_row_indices");
        auto sort_row_indices_batch = LoadOptionalSymbol<S::SortRowIndicesBatchFunction>(handle, requirements.sort, "tqex_sort_row_indices_batch");
        auto bounded_sort_row_indices_batch = LoadOptionalSymbol<S::BoundedSortRowIndicesBatchFunction>(handle, requirements.sort, "tqex_sort_bounded_row_indices_batch");
        auto row_topn_bind_dictionary = LoadOptionalSymbol<S::RowTopNBindDictionaryFunction>(handle, requirements.sort, "tqex_row_topn_state_bind_dictionary");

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
        std::unique_ptr<CAbiBridgeSymbols> syms(new CAbiBridgeSymbols());
        syms->create = create; syms->update = update;
        syms->update_batch = update_batch; syms->update_many_batch = update_many_batch;
        syms->finalize = finalize; syms->destroy = destroy;
        syms->batch_create = batch_create; syms->batch_add_column = batch_add_column;
        syms->batch_append_scalar = batch_append_scalar; syms->batch_add_string_column = batch_add_string_column;
        syms->batch_destroy = batch_destroy; syms->batch_column_count = batch_column_count;
        syms->batch_export_selection = batch_export_selection; syms->batch_reset_selection = batch_reset_selection;
        syms->batch_intersect_selection_bool_slot = batch_intersect_selection_bool_slot; syms->dictionary_count_once_export_ordered_window = dictionary_count_once_export_ordered_window;
        syms->numeric_pair_count_window_export = numeric_pair_count_window_export; syms->multi_key_count_once_export = multi_key_count_once_export;
        syms->temporal_count_once_export = temporal_count_once_export; syms->string_dictionary_version = string_dictionary_version;
        syms->string_dictionary_available = string_dictionary_available; syms->string_dictionary_create = string_dictionary_create;
        syms->string_dictionary_update_batch = string_dictionary_update_batch; syms->string_dictionary_finalize = string_dictionary_finalize;
        syms->string_dictionary_attach_batch = string_dictionary_attach_batch; syms->string_dictionary_estimate_live_payload = string_dictionary_estimate_live_payload;
        syms->string_dictionary_domain_info = string_dictionary_domain_info; syms->string_dictionary_export_selected = string_dictionary_export_selected;
        syms->string_dictionary_selected_view = string_dictionary_selected_view; syms->string_dictionary_selected_destroy = string_dictionary_selected_destroy;
        syms->string_dictionary_phase = string_dictionary_phase; syms->string_dictionary_device_index = string_dictionary_device_index;
        syms->string_dictionary_row_count = string_dictionary_row_count; syms->string_dictionary_category_count = string_dictionary_category_count;
        syms->string_dictionary_current_string_bytes = string_dictionary_current_string_bytes; syms->string_dictionary_current_live_payload_bytes = string_dictionary_current_live_payload_bytes;
        syms->string_dictionary_peak_live_payload_bytes = string_dictionary_peak_live_payload_bytes; syms->grouped_create = grouped_create;
        syms->grouped_create_bounded = grouped_create_bounded; syms->grouped_reserve = grouped_reserve;
        syms->grouped_active_group_count = grouped_active_group_count; syms->grouped_allocated_group_capacity = grouped_allocated_group_capacity;
        syms->grouped_max_group_count = grouped_max_group_count; syms->grouped_update = grouped_update;
        syms->grouped_update_batch = grouped_update_batch; syms->grouped_update_many_batch = grouped_update_many_batch;
        syms->grouped_gather_batch = grouped_gather_batch; syms->grouped_gather_sum_greater_than_batch = grouped_gather_sum_greater_than_batch;
        syms->grouped_finalize = grouped_finalize; syms->grouped_select_topn = grouped_select_topn;
        syms->grouped_select_filtered_topn = grouped_select_filtered_topn; syms->grouped_estimate_ordered_topn_workspace = grouped_estimate_ordered_topn_workspace;
        syms->grouped_select_ordered_topn = grouped_select_ordered_topn; syms->grouped_finalize_selected = grouped_finalize_selected;
        syms->grouped_distinct_once_create_batch = grouped_distinct_once_create_batch; syms->grouped_distinct_once_group_count = grouped_distinct_once_group_count;
        syms->grouped_distinct_once_export_count_ordered = grouped_distinct_once_export_count_ordered; syms->grouped_distinct_once_destroy = grouped_distinct_once_destroy;
        syms->grouped_dictionary_distinct_once_create_batch = grouped_dictionary_distinct_once_create_batch; syms->grouped_dictionary_distinct_once_row_count = grouped_dictionary_distinct_once_row_count;
        syms->grouped_dictionary_distinct_once_export_count = grouped_dictionary_distinct_once_export_count; syms->grouped_dictionary_distinct_once_destroy = grouped_dictionary_distinct_once_destroy;
        syms->grouped_destroy = grouped_destroy; syms->grouped_topn_pipeline_create = grouped_topn_pipeline_create;
        syms->grouped_topn_pipeline_prepare = grouped_topn_pipeline_prepare; syms->grouped_topn_pipeline_capture = grouped_topn_pipeline_capture;
        syms->grouped_topn_pipeline_replay = grouped_topn_pipeline_replay; syms->grouped_topn_pipeline_export = grouped_topn_pipeline_export;
        syms->grouped_topn_pipeline_metrics = grouped_topn_pipeline_metrics; syms->grouped_topn_pipeline_destroy = grouped_topn_pipeline_destroy;
        syms->grouped_string_min_create = grouped_string_min_create; syms->grouped_string_min_reserve = grouped_string_min_reserve;
        syms->grouped_string_min_update_batch = grouped_string_min_update_batch; syms->grouped_string_min_finalize_selected = grouped_string_min_finalize_selected;
        syms->grouped_string_min_destroy = grouped_string_min_destroy; syms->group_key_version = group_key_version;
        syms->group_key_available = group_key_available; syms->group_key_unique_count_create_batch = group_key_unique_count_create_batch;
        syms->group_key_unique_count_create_batch_proven_zero_based_domain = group_key_unique_count_create_batch_proven_zero_based_domain; syms->group_key_unique_count_valid_group_count = group_key_unique_count_valid_group_count;
        syms->group_key_unique_count_has_null = group_key_unique_count_has_null; syms->group_key_unique_count_null_count = group_key_unique_count_null_count;
        syms->group_key_unique_count_export = group_key_unique_count_export; syms->group_key_unique_count_export_ordered = group_key_unique_count_export_ordered;
        syms->group_key_unique_count_export_ordered_window = group_key_unique_count_export_ordered_window; syms->group_key_unique_count_destroy = group_key_unique_count_destroy;
        syms->group_key_create = group_key_create; syms->group_key_create_bounded = group_key_create_bounded;
        syms->group_key_encode_batch = group_key_encode_batch; syms->group_key_lookup_batch = group_key_lookup_batch;
        syms->group_key_active_group_count = group_key_active_group_count; syms->group_key_null_group_id = group_key_null_group_id;
        syms->group_key_current_payload_bytes = group_key_current_payload_bytes; syms->group_key_peak_payload_bytes = group_key_peak_payload_bytes;
        syms->group_key_select_topn = group_key_select_topn; syms->group_key_export_dense_keys = group_key_export_dense_keys;
        syms->group_key_export_dense_strings = group_key_export_dense_strings; syms->group_key_destroy = group_key_destroy;
        syms->composite_group_key_version = composite_group_key_version; syms->composite_group_key_available = composite_group_key_available;
        syms->composite_group_key_create = composite_group_key_create; syms->composite_group_key_create_packed_mixed = composite_group_key_create_packed_mixed;
        syms->composite_group_key_create_bounded = composite_group_key_create_bounded; syms->composite_group_key_encode_batch = composite_group_key_encode_batch;
        syms->composite_group_key_active_group_count = composite_group_key_active_group_count; syms->composite_group_key_current_string_bytes = composite_group_key_current_string_bytes;
        syms->composite_group_key_current_payload_bytes = composite_group_key_current_payload_bytes; syms->composite_group_key_peak_payload_bytes = composite_group_key_peak_payload_bytes;
        syms->composite_group_key_export_dense_component = composite_group_key_export_dense_component; syms->composite_group_key_export_dense_string_component = composite_group_key_export_dense_string_component;
        syms->composite_group_key_export_selected_dense_component = composite_group_key_export_selected_dense_component; syms->composite_group_key_export_selected_dense_string_component = composite_group_key_export_selected_dense_string_component;
        syms->composite_group_key_export_selected_dense_dictionary_codes = composite_group_key_export_selected_dense_dictionary_codes; syms->composite_group_key_destroy = composite_group_key_destroy;
        syms->representative_payload_create = representative_payload_create; syms->representative_payload_capture = representative_payload_capture;
        syms->representative_payload_finalize_validation = representative_payload_finalize_validation; syms->representative_payload_active_group_count = representative_payload_active_group_count;
        syms->representative_payload_current_string_bytes = representative_payload_current_string_bytes; syms->representative_payload_current_live_payload_bytes = representative_payload_current_live_payload_bytes;
        syms->representative_payload_peak_live_payload_bytes = representative_payload_peak_live_payload_bytes; syms->representative_payload_export_dense_component = representative_payload_export_dense_component;
        syms->representative_payload_export_dense_string_component = representative_payload_export_dense_string_component; syms->representative_payload_export_selected = representative_payload_export_selected;
        syms->representative_payload_selected_export_component_view = representative_payload_selected_export_component_view; syms->representative_payload_selected_export_destroy = representative_payload_selected_export_destroy;
        syms->representative_payload_destroy = representative_payload_destroy; syms->linear_create = linear_create;
        syms->linear_create_filtered = linear_create_filtered; syms->linear_update = linear_update;
        syms->linear_update_batch = linear_update_batch; syms->linear_update_batch_filtered = linear_update_batch_filtered;
        syms->linear_finalize = linear_finalize; syms->linear_destroy = linear_destroy;
        syms->decimal_affine_create = decimal_affine_create; syms->decimal_affine_update_batch = decimal_affine_update_batch;
        syms->decimal_affine_finalize = decimal_affine_finalize; syms->decimal_affine_destroy = decimal_affine_destroy;
        syms->filter_create = filter_create; syms->filter_evaluate_batch = filter_evaluate_batch;
        syms->expression_create = expression_create; syms->expression_evaluate_batch = expression_evaluate_batch;
        syms->expression_destroy = expression_destroy; syms->fused_expression_version = fused_expression_version;
        syms->fused_expression_create = fused_expression_create; syms->fused_expression_evaluate_batch = fused_expression_evaluate_batch;
        syms->fused_expression_destroy = fused_expression_destroy; syms->string_distinct_create = string_distinct_create;
        syms->string_distinct_update_batch = string_distinct_update_batch; syms->string_distinct_finalize = string_distinct_finalize;
        syms->string_distinct_destroy = string_distinct_destroy; syms->string_create = string_create;
        syms->string_evaluate_batch = string_evaluate_batch; syms->string_evaluate_dictionary_batch = string_evaluate_dictionary_batch;
        syms->string_append_bool = string_append_bool; syms->string_destroy = string_destroy;
        syms->string_transform_create = string_transform_create; syms->string_transform_evaluate_batch = string_transform_evaluate_batch;
        syms->string_transform_evaluate_dictionary_batch = string_transform_evaluate_dictionary_batch; syms->string_transform_prepare_dictionary_result = string_transform_prepare_dictionary_result;
        syms->string_transform_dictionary_apply_codes_batch = string_transform_dictionary_apply_codes_batch; syms->string_transform_dictionary_apply_source_lengths_batch = string_transform_dictionary_apply_source_lengths_batch;
        syms->string_transform_dictionary_result_info = string_transform_dictionary_result_info; syms->string_transform_dictionary_export_selected = string_transform_dictionary_export_selected;
        syms->string_transform_dictionary_selected_view = string_transform_dictionary_selected_view; syms->string_transform_dictionary_selected_destroy = string_transform_dictionary_selected_destroy;
        syms->string_transform_dictionary_result_destroy = string_transform_dictionary_result_destroy; syms->string_transform_destroy = string_transform_destroy;
        syms->string_case_create = string_case_create; syms->string_case_evaluate_batch = string_case_evaluate_batch;
        syms->string_case_prepare_dictionary_result = string_case_prepare_dictionary_result; syms->string_case_dictionary_apply_codes_batch = string_case_dictionary_apply_codes_batch;
        syms->string_case_dictionary_result_info = string_case_dictionary_result_info; syms->string_case_dictionary_export_selected = string_case_dictionary_export_selected;
        syms->string_case_dictionary_selected_view = string_case_dictionary_selected_view; syms->string_case_dictionary_selected_destroy = string_case_dictionary_selected_destroy;
        syms->string_case_dictionary_result_destroy = string_case_dictionary_result_destroy; syms->string_case_destroy = string_case_destroy;
        syms->hash_join_version = hash_join_version; syms->hash_join_available = hash_join_available;
        syms->hash_join_execute_batch_project = hash_join_execute_batch_project; syms->hash_join_state_create = hash_join_state_create;
        syms->hash_join_state_create_bounded = hash_join_state_create_bounded; syms->hash_join_state_create_build_output_bounded = hash_join_state_create_build_output_bounded;
        syms->hash_join_state_build_update_batch = hash_join_state_build_update_batch; syms->hash_join_state_finalize_build = hash_join_state_finalize_build;
        syms->hash_join_state_probe_batch_project = hash_join_state_probe_batch_project; syms->hash_join_state_probe_batch_project_bounded = hash_join_state_probe_batch_project_bounded;
        syms->hash_join_state_accumulate_build_matches = hash_join_state_accumulate_build_matches; syms->hash_join_state_finalize_build_matches = hash_join_state_finalize_build_matches;
        syms->hash_join_state_project_matched_build_window = hash_join_state_project_matched_build_window; syms->hash_join_state_build_row_count = hash_join_state_build_row_count;
        syms->hash_join_state_allocated_build_capacity = hash_join_state_allocated_build_capacity; syms->hash_join_state_index_run_count = hash_join_state_index_run_count;
        syms->hash_join_state_current_payload_bytes = hash_join_state_current_payload_bytes; syms->hash_join_state_peak_payload_bytes = hash_join_state_peak_payload_bytes;
        syms->hash_join_state_destroy = hash_join_state_destroy; syms->sort_row_indices = sort_row_indices;
        syms->sort_row_indices_batch = sort_row_indices_batch; syms->bounded_sort_row_indices_batch = bounded_sort_row_indices_batch;
        syms->row_topn_bind_dictionary = row_topn_bind_dictionary;
        LoadFastScanApiTable(handle, syms->fast_api);
        auto opened = shared_ptr<NativeAggregateBackend>(new NativeAggregateBackend(
            handle, true, std::move(syms), batch_row_count, batch_device_index,
            filter_destroy, string_dictionary_destroy, device_index, candidate));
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

} // namespace tqex
} // namespace duckdb
