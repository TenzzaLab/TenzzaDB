// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "c_abi_bridge.hpp"
#include "duckdb/common/dl.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace duckdb {
namespace tqex {

constexpr int64_t COMPOSITE_SELECTED_EXPORT_LIMIT = 4096;
constexpr int64_t COMPOSITE_STRING_OFFSET_CHUNK = 1024;
constexpr int64_t COMPOSITE_STRING_INITIAL_BYTES = 64 * 1024;
constexpr int64_t COMPOSITE_STRING_MAX_BYTES = 64 * 1024 * 1024;
constexpr int64_t GROUPED_STRING_MIN_SELECTED_EXPORT_LIMIT = 4096;
constexpr int64_t GROUPED_STRING_MIN_SELECTED_MAX_BYTES = 64 * 1024 * 1024;

// Macro table of getter-style fast-scan C ABI symbols (each returns const T *).
#define TQEX_FAST_SCAN_GETTER_SYMBOLS(X) \
    X(compact_text_count, tqex_rocm_compact_text_count_v1) \
    X(compact_count_v1, tqex_rocm_compact_count_v1) \
    X(compact_count_v2, tqex_rocm_compact_count_v2) \
    X(compact_minute_count, tqex_rocm_compact_minute_count_v1) \
    X(compact_case_count, tqex_rocm_compact_case_count_v1) \
    X(compact_distinct, tqex_rocm_compact_distinct_v1) \
    X(text_contains, tqex_rocm_text_contains_v1) \
    X(async_contains, tqex_rocm_async_contains_v1) \
    X(length_avg, tqex_rocm_length_avg_v1) \
    X(byte_length_avg, tqex_rocm_byte_length_avg_v1) \
    X(pair_stats, tqex_rocm_pair_stats_v1) \
    X(int_distinct, tqex_rocm_int_distinct_v1) \
    X(numeric_count, tqex_rocm_numeric_count_v1) \
    X(fixed_scan_reduce, tqex_rocm_fixed_scan_reduce_v1) \
    X(tl_fixed_reduce, tqex_tl_fixed_reduce_v1) \
    X(tl_distinct_i64, tqex_tl_distinct_i64_v1) \
    X(tl_pair_heavy, tqex_tl_pair_heavy_v1) \
    X(tl_string_distinct, tqex_tl_string_distinct_v1) \
    X(tl_string_key_agg, tqex_tl_string_key_agg_v1) \
    X(tl_string_contains, tqex_tl_string_contains_v1) \
    X(tl_small_grouped_agg, tqex_tl_small_grouped_agg_v1) \
    X(tl_string_count_topn, tqex_tl_string_count_topn_v1) \
    X(gpu_column_store, tqex_gpu_column_store_v1)

// Macro table of direct-call fast-scan C ABI symbols.
#define TQEX_FAST_SCAN_DIRECT_SYMBOLS(X) \
    X(small_text_min_count, tqex_rocm_small_text_min_count_v1) \
    X(compact_count_window, tqex_rocm_compact_count_window_v1) \
    X(host_window, tqex_rocm_host_window_v1)

struct FastScanApiTable {
#define TQEX_DECLARE_FAST_GETTER(field, sym) decltype(&sym) field = nullptr;
    TQEX_FAST_SCAN_GETTER_SYMBOLS(TQEX_DECLARE_FAST_GETTER)
#undef TQEX_DECLARE_FAST_GETTER
#define TQEX_DECLARE_FAST_DIRECT(field, sym) decltype(&sym) field = nullptr;
    TQEX_FAST_SCAN_DIRECT_SYMBOLS(TQEX_DECLARE_FAST_DIRECT)
#undef TQEX_DECLARE_FAST_DIRECT
    int (*probe)(int, char *, size_t) = nullptr;
    int (*device_count)(int *) = nullptr;
};

struct CAbiBridgeSymbols {
    using VersionFunction = uint32_t (*)(void);
    using AvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using CreateFunction = int32_t (*)(const tqex_aggregate_spec *, int64_t, int32_t, tqex_aggregate_state **, char *, size_t);
    using UpdateFunction = int32_t (*)(tqex_aggregate_state *, int32_t, const void *, int64_t, const uint8_t *, char *, size_t);
    using UpdateBatchFunction = int32_t (*)(tqex_aggregate_state *, int32_t, const tqex_batch_state *, int32_t, char *, size_t);
    using UpdateManyBatchFunction = int32_t (*)( tqex_aggregate_state *, const tqex_batch_state *, const tqex_aggregate_batch_input *, int64_t, char *, size_t);
    using FinalizeFunction = int32_t (*)(tqex_aggregate_state *, tqex_aggregate_result *, int64_t, char *, size_t);
    using DestroyFunction = void (*)(tqex_aggregate_state *);
    using DictionaryCountOnceVersionFunction = uint32_t (*)(void);
    using DictionaryCountOnceAvailableFunction = int32_t (*)( int32_t, char *, size_t);
    using DictionaryCountOnceExportOrderedWindowFunction = int32_t (*)( const tqex_batch_state *, int32_t, const tqex_dictionary_count_once_order_spec *, int64_t, int64_t, int32_t *, uint8_t *, int64_t *, int64_t, int64_t *, char *, size_t);
    using NumericPairCountWindowVersionFunction = uint32_t (*)(void);
    using MultiKeyCountOnceVersionFunction = uint32_t (*)(void);
    using MultiKeyCountOnceAvailableFunction = int32_t (*)( int32_t, char *, size_t);
    using MultiKeyCountOnceExportFunction = int32_t (*)( const tqex_batch_state *, const tqex_multi_key_count_once_spec *, tqex_multi_key_count_once_row *, int64_t, tqex_multi_key_count_once_domain *, int64_t, int64_t *, char *, size_t);
    using NumericPairCountWindowAvailableFunction = int32_t (*)( int32_t, char *, size_t);
    using NumericPairCountWindowExportFunction = int32_t (*)( const tqex_batch_state *, const tqex_numeric_pair_count_window_spec *, tqex_numeric_pair_count_window_row *, int64_t, int64_t *, char *, size_t);
    using TemporalCountOnceVersionFunction = uint32_t (*)(void);
    using TemporalCountOnceAvailableFunction = int32_t (*)( int32_t, char *, size_t);
    using TemporalCountOnceExportFunction = int32_t (*)( const tqex_batch_state *, int32_t, const tqex_temporal_count_once_order_spec *, int64_t, int64_t, int64_t *, uint8_t *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupedVersionFunction = uint32_t (*)(void);
    using GroupedAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using GroupedCreateFunction = int32_t (*)(const tqex_grouped_aggregate_spec *, int64_t, int64_t, int32_t, int32_t, tqex_grouped_aggregate_state **, char *, size_t);
    using GroupedCreateBoundedFunction = int32_t (*)( const tqex_grouped_aggregate_spec *, int64_t, int64_t, int64_t, int32_t, int32_t, tqex_grouped_aggregate_state **, char *, size_t);
    using GroupedReserveFunction = int32_t (*)( tqex_grouped_aggregate_state *, int64_t, char *, size_t);
    using GroupedCountFunction = int64_t (*)(const tqex_grouped_aggregate_state *);
    using GroupedUpdateFunction = int32_t (*)(tqex_grouped_aggregate_state *, int32_t, const void *, const void *, int64_t, const uint8_t *, char *, size_t);
    using GroupedUpdateBatchFunction = int32_t (*)(tqex_grouped_aggregate_state *, int32_t, const tqex_batch_state *, int32_t, int32_t, char *, size_t);
    using GroupedUpdateManyBatchFunction = int32_t (*)( tqex_grouped_aggregate_state *, const tqex_batch_state *, int32_t, const tqex_grouped_aggregate_batch_input *, int64_t, char *, size_t);
    using GroupedGatherBatchFunction = int32_t (*)( const tqex_grouped_aggregate_state *, int32_t, tqex_batch_state *, int32_t, int32_t *, char *, size_t);
    using GroupedGatherSumGreaterThanBatchFunction = int32_t (*)( const tqex_grouped_aggregate_state *, int32_t, uint64_t, int64_t, tqex_batch_state *, int32_t, int32_t *, char *, size_t);
    using GroupedFinalizeFunction = int32_t (*)(tqex_grouped_aggregate_state *, tqex_grouped_aggregate_result *, int64_t, char *, size_t);
    using GroupedSelectTopNFunction = int32_t (*)( tqex_grouped_aggregate_state *, const tqex_grouped_topn_spec *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupedSelectFilteredTopNFunction = int32_t (*)( tqex_grouped_aggregate_state *, const tqex_grouped_filtered_topn_spec *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupedEstimateOrderedTopNWorkspaceFunction = int32_t (*)( const tqex_grouped_aggregate_state *, const tqex_grouped_order_key_spec *, int64_t, int64_t, int64_t, int64_t, int64_t *, char *, size_t);
    using GroupedSelectOrderedTopNFunction = int32_t (*)( tqex_grouped_aggregate_state *, const tqex_grouped_order_key_spec *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupedFinalizeSelectedFunction = int32_t (*)( tqex_grouped_aggregate_state *, const int64_t *, int64_t, tqex_grouped_aggregate_result *, int64_t, char *, size_t);
    using GroupedDistinctOnceCreateBatchFunction = int32_t (*)( const tqex_batch_state *, int32_t, int32_t, int64_t, tqex_grouped_distinct_once_result **, char *, size_t);
    using GroupedDistinctOnceGroupCountFunction = int64_t (*)( const tqex_grouped_distinct_once_result *);
    using GroupedDistinctOnceExportCountOrderedFunction = int32_t (*)( const tqex_grouped_distinct_once_result *, const tqex_grouped_distinct_once_order_spec *, int64_t *, uint8_t *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupedDistinctOnceDestroyFunction = void (*)( tqex_grouped_distinct_once_result *);
    using GroupedDictionaryDistinctOnceCreateBatchFunction = int32_t (*)( const tqex_batch_state *, int32_t, int32_t, int64_t, const tqex_grouped_distinct_once_order_spec *, tqex_grouped_dictionary_distinct_once_result **, char *, size_t);
    using GroupedDictionaryDistinctOnceRowCountFunction = int64_t (*)( const tqex_grouped_dictionary_distinct_once_result *);
    using GroupedDictionaryDistinctOnceExportCountFunction = int32_t (*)( const tqex_grouped_dictionary_distinct_once_result *, int32_t *, uint8_t *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupedDictionaryDistinctOnceDestroyFunction = void (*)( tqex_grouped_dictionary_distinct_once_result *);
    using GroupedDestroyFunction = void (*)(tqex_grouped_aggregate_state *);
    using GroupedTopNPipelineVersionFunction = uint32_t (*)(void);
    using GroupedTopNPipelineAvailableFunction = int32_t (*)( int32_t, char *, size_t);
    using GroupedTopNPipelineCreateFunction = int32_t (*)( const tqex_grouped_topn_pipeline_spec *, int32_t, tqex_grouped_topn_pipeline_state **, char *, size_t);
    using GroupedTopNPipelinePrepareFunction = int32_t (*)( tqex_grouped_topn_pipeline_state *, const tqex_batch_state *, char *, size_t);
    using GroupedTopNPipelineStateFunction = int32_t (*)( tqex_grouped_topn_pipeline_state *, char *, size_t);
    using GroupedTopNPipelineExportFunction = int32_t (*)( tqex_grouped_topn_pipeline_state *, tqex_grouped_topn_pipeline_row *, int64_t, int64_t *, char *, size_t);
    using GroupedTopNPipelineMetricsFunction = int32_t (*)( const tqex_grouped_topn_pipeline_state *, tqex_grouped_topn_pipeline_metrics *, char *, size_t);
    using GroupedTopNPipelineDestroyFunction = void (*)( tqex_grouped_topn_pipeline_state *);
    using GroupedStringMinVersionFunction = uint32_t (*)(void);
    using GroupedStringMinAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using GroupedStringMinCreateFunction = int32_t (*)( int64_t, int32_t, tqex_grouped_string_min_state **, char *, size_t);
    using GroupedStringMinReserveFunction = int32_t (*)( tqex_grouped_string_min_state *, int64_t, char *, size_t);
    using GroupedStringMinUpdateBatchFunction = int32_t (*)( tqex_grouped_string_min_state *, const tqex_batch_state *, int32_t, int32_t, char *, size_t);
    using GroupedStringMinFinalizeSelectedFunction = int32_t (*)( const tqex_grouped_string_min_state *, const int64_t *, int64_t, int64_t *, int64_t, uint8_t *, int64_t, uint8_t *, int64_t, int64_t *, char *, size_t);
    using GroupedStringMinDestroyFunction = void (*)(tqex_grouped_string_min_state *);
    using GroupKeyVersionFunction = uint32_t (*)(void);
    using GroupKeyAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using GroupKeyUniqueCountCreateBatchFunction = int32_t (*)( const tqex_batch_state *, int32_t, tqex_group_key_unique_count_result **, char *, size_t);
    using GroupKeyUniqueCountCreateProvenZeroBasedDomainFunction = int32_t (*)( const tqex_batch_state *, int32_t, int64_t, tqex_group_key_unique_count_result **, char *, size_t);
    using GroupKeyUniqueCountValidGroupCountFunction = int64_t (*)( const tqex_group_key_unique_count_result *);
    using GroupKeyUniqueCountHasNullFunction = int32_t (*)( const tqex_group_key_unique_count_result *);
    using GroupKeyUniqueCountNullCountFunction = int64_t (*)( const tqex_group_key_unique_count_result *);
    using GroupKeyUniqueCountExportFunction = int32_t (*)( const tqex_group_key_unique_count_result *, int64_t, int64_t *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupKeyUniqueCountExportOrderedFunction = int32_t (*)( const tqex_group_key_unique_count_result *, const tqex_group_key_unique_count_order_spec *, int64_t *, uint8_t *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupKeyUniqueCountExportOrderedWindowFunction = int32_t (*)( const tqex_group_key_unique_count_result *, const tqex_group_key_unique_count_order_spec *, int64_t, int64_t, int64_t *, uint8_t *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupKeyUniqueCountDestroyFunction = void (*)( tqex_group_key_unique_count_result *);
    using GroupKeyCreateFunction = int32_t (*)(int32_t, int32_t, tqex_group_key_state **, char *, size_t);
    using GroupKeyCreateBoundedFunction = int32_t (*)( int32_t, int32_t, int64_t, int64_t, int64_t, tqex_group_key_state **, char *, size_t);
    using GroupKeyEncodeBatchFunction = int32_t (*)(tqex_group_key_state *, tqex_batch_state *, int32_t, int32_t *, char *, size_t);
    using GroupKeyLookupBatchFunction = int32_t (*)( const tqex_group_key_state *, tqex_batch_state *, int32_t, int32_t *, char *, size_t);
    using GroupKeyActiveGroupCountFunction = int64_t (*)(const tqex_group_key_state *);
    using GroupKeyNullGroupIdFunction = int64_t (*)(const tqex_group_key_state *);
    using GroupKeyPayloadBytesFunction = int64_t (*)(const tqex_group_key_state *);
    using GroupKeySelectTopNFunction = int32_t (*)( const tqex_group_key_state *, const tqex_group_key_topn_spec *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupKeyExportDenseKeysFunction = int32_t (*)(const tqex_group_key_state *, int64_t, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupKeyExportDenseStringsFunction = int32_t (*)( const tqex_group_key_state *, int64_t, int64_t *, int64_t, uint8_t *, int64_t, int64_t *, int64_t *, int64_t *, char *, size_t);
    using GroupKeyDestroyFunction = void (*)(tqex_group_key_state *);
    using CompositeGroupKeyVersionFunction = uint32_t (*)(void);
    using CompositeGroupKeyAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using CompositeGroupKeyCreateFunction = int32_t (*)( const int32_t *, int32_t, int32_t, tqex_composite_group_key_state **, char *, size_t);
    using CompositeGroupKeyCreateBoundedFunction = int32_t (*)( const int32_t *, int32_t, int32_t, int64_t, int64_t, int64_t, tqex_composite_group_key_state **, char *, size_t);
    using CompositeGroupKeyCreatePackedMixedFunction = int32_t (*)( const int32_t *, const tqex_composite_group_key_component_domain *, int32_t, int32_t, tqex_composite_group_key_state **, char *, size_t);
    using CompositeGroupKeyEncodeBatchFunction = int32_t (*)( tqex_composite_group_key_state *, tqex_batch_state *, const int32_t *, int32_t, int32_t *, char *, size_t);
    using CompositeGroupKeyActiveGroupCountFunction = int64_t (*)(const tqex_composite_group_key_state *);
    using CompositeGroupKeyCountFunction = int64_t (*)(const tqex_composite_group_key_state *);
    using CompositeGroupKeyExportDenseComponentFunction = int32_t (*)( const tqex_composite_group_key_state *, int32_t, int64_t, int64_t *, uint8_t *, int64_t, int64_t *, char *, size_t);
    using CompositeGroupKeyExportDenseStringComponentFunction = int32_t (*)( const tqex_composite_group_key_state *, int32_t, int64_t, int64_t *, int64_t, uint8_t *, int64_t, uint8_t *, int64_t, int64_t *, int64_t *, char *, size_t);
    using CompositeGroupKeyExportSelectedDenseComponentFunction = int32_t (*)( const tqex_composite_group_key_state *, int32_t, const int64_t *, int64_t, int64_t *, uint8_t *, int64_t, int64_t *, char *, size_t);
    using CompositeGroupKeyExportSelectedDenseStringComponentFunction = int32_t (*)( const tqex_composite_group_key_state *, int32_t, const int64_t *, int64_t, int64_t *, int64_t, uint8_t *, int64_t, uint8_t *, int64_t, int64_t *, int64_t *, char *, size_t);
    using CompositeGroupKeyExportSelectedDenseDictionaryCodesFunction = int32_t (*)( const tqex_composite_group_key_state *, int32_t, const int64_t *, int64_t, int32_t *, uint8_t *, int64_t, uint64_t *, int64_t *, int32_t *, int64_t *, char *, size_t);
    using CompositeGroupKeyDestroyFunction = void (*)(tqex_composite_group_key_state *);
    using RepresentativePayloadVersionFunction = uint32_t (*)(void);
    using RepresentativePayloadAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using RepresentativePayloadCreateFunction = int32_t (*)( const int32_t *, int32_t, int32_t, int32_t, int64_t, int64_t, int64_t, tqex_representative_payload_state **, char *, size_t);
    using RepresentativePayloadCaptureFunction = int32_t (*)( tqex_representative_payload_state *, const tqex_batch_state *, int32_t, const int32_t *, int32_t, int64_t, int64_t, char *, size_t);
    using RepresentativePayloadFinalizeValidationFunction = int32_t (*)( tqex_representative_payload_state *, char *, size_t);
    using RepresentativePayloadCountFunction = int64_t (*)( const tqex_representative_payload_state *);
    using RepresentativePayloadExportDenseComponentFunction = int32_t (*)( const tqex_representative_payload_state *, int32_t, int64_t, int64_t *, uint8_t *, int64_t, int64_t *, char *, size_t);
    using RepresentativePayloadExportDenseStringComponentFunction = int32_t (*)( const tqex_representative_payload_state *, int32_t, int64_t, int64_t *, int64_t, uint8_t *, int64_t, uint8_t *, int64_t, int64_t *, int64_t *, char *, size_t);
    using RepresentativePayloadExportSelectedFunction = int32_t (*)( const tqex_representative_payload_state *, const int64_t *, int64_t, int64_t, int64_t, tqex_representative_payload_selected_export **, char *, size_t);
    using RepresentativePayloadSelectedExportComponentViewFunction = int32_t (*)( const tqex_representative_payload_selected_export *, int32_t, tqex_representative_payload_selected_component_view *, char *, size_t);
    using RepresentativePayloadSelectedExportDestroyFunction = void (*)( tqex_representative_payload_selected_export *);
    using RepresentativePayloadDestroyFunction = void (*)( tqex_representative_payload_state *);
    using LinearVersionFunction = uint32_t (*)(void);
    using LinearAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using LinearCreateFunction = int32_t (*)(const tqex_linear_aggregate_spec *, int64_t, int32_t, int32_t, tqex_linear_aggregate_state **, char *, size_t);
    using LinearCreateFilteredFunction = int32_t (*)( const tqex_linear_aggregate_spec *, int64_t, int32_t, int32_t, int32_t, int64_t, double, tqex_linear_aggregate_state **, char *, size_t);
    using LinearUpdateFunction = int32_t (*)(tqex_linear_aggregate_state *, const void *, int64_t, const uint8_t *, char *, size_t);
    using LinearUpdateBatchFunction = int32_t (*)(tqex_linear_aggregate_state *, const tqex_batch_state *, int32_t, char *, size_t);
    using LinearUpdateBatchFilteredFunction = int32_t (*)( tqex_linear_aggregate_state *, const tqex_batch_state *, int32_t, char *, size_t);
    using LinearFinalizeFunction = int32_t (*)(tqex_linear_aggregate_state *, tqex_linear_aggregate_result *, int64_t, char *, size_t);
    using LinearDestroyFunction = void (*)(tqex_linear_aggregate_state *);
    using DecimalAffineVersionFunction = uint32_t (*)(void);
    using DecimalAffineAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using DecimalAffineCreateFunction = int32_t (*)(const tqex_decimal_affine_product_sum_spec *, int32_t, tqex_decimal_affine_product_sum_state **, char *, size_t);
    using DecimalAffineUpdateBatchFunction = int32_t (*)(tqex_decimal_affine_product_sum_state *, const tqex_batch_state *, int32_t, int32_t, int32_t, char *, size_t);
    using DecimalAffineFinalizeFunction = int32_t (*)(tqex_decimal_affine_product_sum_state *, tqex_decimal_affine_product_sum_result *, char *, size_t);
    using DecimalAffineDestroyFunction = void (*)(tqex_decimal_affine_product_sum_state *);
    using BatchVersionFunction = uint32_t (*)(void);
    using BatchCreateFunction = int32_t (*)(int64_t, int32_t, tqex_batch_state **, char *, size_t);
    using BatchAddColumnFunction = int32_t (*)(tqex_batch_state *, const void *, int32_t, const uint8_t *, int32_t *, char *, size_t);
    using BatchAppendScalarFunction = int32_t (*)(tqex_batch_state *, const tqex_batch_scalar_value *, int32_t *, char *, size_t);
    using BatchDestroyFunction = void (*)(tqex_batch_state *);
    using BatchRowCountFunction = int64_t (*)(const tqex_batch_state *);
    using BatchColumnCountFunction = int32_t (*)(const tqex_batch_state *);
    using BatchDeviceIndexFunction = int32_t (*)(const tqex_batch_state *);
    using BatchExportSelectionFunction = int32_t (*)(const tqex_batch_state *, int64_t *, int64_t, int64_t *, char *, size_t);
    using BatchResetSelectionFunction = int32_t (*)(tqex_batch_state *, char *, size_t);
    using BatchIntersectSelectionBoolSlotFunction = int32_t (*)( tqex_batch_state *, int32_t, char *, size_t);
    using BatchAddStringColumnFunction = int32_t (*)(tqex_batch_state *, const int64_t *, const uint8_t *, int64_t, const uint8_t *, const int32_t *, int32_t *, char *, size_t);
    using StringDictionaryVersionFunction = uint32_t (*)(void);
    using StringDictionaryAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using StringDictionaryCreateFunction = int32_t (*)( int64_t, int64_t, int64_t, int64_t, int32_t, tqex_string_dictionary_state **, char *, size_t);
    using StringDictionaryUpdateBatchFunction = int32_t (*)( tqex_string_dictionary_state *, const tqex_batch_state *, int32_t, int32_t, char *, size_t);
    using StringDictionaryFinalizeFunction = int32_t (*)( tqex_string_dictionary_state *, int64_t, char *, size_t);
    using StringDictionaryAttachBatchFunction = int32_t (*)( const tqex_string_dictionary_state *, tqex_batch_state *, int32_t, int32_t, int64_t, int64_t *, char *, size_t);
    using StringDictionaryEstimateLivePayloadFunction = int32_t (*)( const tqex_string_dictionary_state *, int32_t, int64_t, int64_t, int64_t *, char *, size_t);
    using StringDictionaryDomainInfoFunction = int32_t (*)( const tqex_string_dictionary_state *, tqex_dictionary_domain *, char *, size_t);
    using StringDictionaryExportSelectedFunction = int32_t (*)( const tqex_string_dictionary_state *, const int32_t *, const uint8_t *, int64_t, int64_t, tqex_string_dictionary_selected_export **, char *, size_t);
    using StringDictionarySelectedViewFunction = int32_t (*)( const tqex_string_dictionary_selected_export *, tqex_string_dictionary_selected_view *, char *, size_t);
    using StringDictionarySelectedDestroyFunction = void (*)( tqex_string_dictionary_selected_export *);
    using StringDictionaryInt32MetricFunction = int32_t (*)( const tqex_string_dictionary_state *);
    using StringDictionaryInt64MetricFunction = int64_t (*)( const tqex_string_dictionary_state *);
    using StringDictionaryDestroyFunction = void (*)( tqex_string_dictionary_state *);
    using FilterVersionFunction = uint32_t (*)(void);
    using FilterCreateFunction = int32_t (*)(const tqex_filter_clause *, int64_t, int32_t, int32_t, tqex_filter_state **, char *, size_t);
    using FilterEvaluateBatchFunction = int32_t (*)(const tqex_filter_state *, tqex_batch_state *, const int32_t *, int64_t, char *, size_t);
    using FilterDestroyFunction = void (*)(tqex_filter_state *);
    using ExpressionVersionFunction = uint32_t (*)(void);
    using ExpressionCreateFunction = int32_t (*)(const tqex_expression_instruction *, int64_t, const tqex_expression_output_spec *, int64_t, tqex_expression_program **, char *, size_t);
    using ExpressionEvaluateBatchFunction = int32_t (*)(const tqex_expression_program *, tqex_batch_state *, const int32_t *, int64_t, int32_t *, int64_t, char *, size_t);
    using ExpressionDestroyFunction = void (*)(tqex_expression_program *);
    using FusedExpressionVersionFunction = uint32_t (*)(void);
    using FusedExpressionCreateFunction = int32_t (*)( const tqex_filter_clause *, int64_t, int32_t, const tqex_expression_instruction *, int64_t, const tqex_expression_output_spec *, int64_t, tqex_fused_expression_program **, char *, size_t);
    using FusedExpressionEvaluateBatchFunction = int32_t (*)( tqex_fused_expression_program *, tqex_batch_state *, const int32_t *, int64_t, const int32_t *, int64_t, int32_t *, int64_t, char *, size_t);
    using FusedExpressionDestroyFunction = void (*)(tqex_fused_expression_program *);
    using StringDistinctVersionFunction = uint32_t (*)(void);
    using StringDistinctAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using StringDistinctCreateFunction = int32_t (*)(int32_t, tqex_string_distinct_state **, char *, size_t);
    using StringDistinctUpdateBatchFunction = int32_t (*)(tqex_string_distinct_state *, const tqex_batch_state *, int32_t, char *, size_t);
    using StringDistinctFinalizeFunction = int32_t (*)(const tqex_string_distinct_state *, int64_t *, char *, size_t);
    using StringDistinctDestroyFunction = void (*)(tqex_string_distinct_state *);
    using StringVersionFunction = uint32_t (*)(void);
    using StringCreateFunction = int32_t (*)(const tqex_string_predicate *, int32_t, tqex_string_state **, char *, size_t);
    using StringEvaluateBatchFunction = int32_t (*)(const tqex_string_state *, tqex_batch_state *, int32_t, char *, size_t);
    using StringEvaluateDictionaryBatchFunction = int32_t (*)( const tqex_string_state *, tqex_string_dictionary_state *, tqex_batch_state *, int32_t, int64_t, int32_t *, char *, size_t);
    using StringAppendBoolFunction = int32_t (*)(const tqex_string_state *, tqex_batch_state *, int32_t, int32_t *, char *, size_t);
    using StringDestroyFunction = void (*)(tqex_string_state *);
    using StringTransformVersionFunction = uint32_t (*)(void);
    using StringTransformAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using StringTransformCreateFunction = int32_t (*)( const tqex_string_transform_spec *, int32_t, tqex_string_transform_state **, char *, size_t);
    using StringTransformEvaluateBatchFunction = int32_t (*)( const tqex_string_transform_state *, tqex_batch_state *, int32_t, int32_t *, char *, size_t);
    using StringTransformEvaluateDictionaryBatchFunction = int32_t (*)( const tqex_string_transform_state *, tqex_string_dictionary_state *, tqex_batch_state *, int32_t, int64_t, int32_t *, int32_t *, char *, size_t);
    using StringTransformPrepareDictionaryResultFunction = int32_t (*)( const tqex_string_transform_state *, tqex_string_dictionary_state *, const tqex_batch_state *, int32_t, int64_t, tqex_string_transform_dictionary_result **, char *, size_t);
    using StringTransformDictionaryApplyBatchFunction = int32_t (*)( const tqex_string_transform_dictionary_result *, tqex_batch_state *, int32_t, int32_t *, char *, size_t);
    using StringTransformDictionaryInfoFunction = int32_t (*)( const tqex_string_transform_dictionary_result *, tqex_string_transform_dictionary_info *, char *, size_t);
    using StringTransformDictionaryExportSelectedFunction = int32_t (*)( const tqex_string_transform_dictionary_result *, const int32_t *, const uint8_t *, int64_t, int64_t, tqex_string_transform_dictionary_selected_export **, char *, size_t);
    using StringTransformDictionarySelectedViewFunction = int32_t (*)( const tqex_string_transform_dictionary_selected_export *, tqex_string_transform_dictionary_selected_view *, char *, size_t);
    using StringTransformDictionarySelectedDestroyFunction = void (*)( tqex_string_transform_dictionary_selected_export *);
    using StringTransformDictionaryResultDestroyFunction = void (*)( tqex_string_transform_dictionary_result *);
    using StringTransformDestroyFunction = void (*)(tqex_string_transform_state *);
    using StringCaseVersionFunction = uint32_t (*)(void);
    using StringCaseAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using StringCaseCreateFunction = int32_t (*)( int32_t, tqex_string_case_state **, char *, size_t);
    using StringCaseEvaluateBatchFunction = int32_t (*)( const tqex_string_case_state *, tqex_batch_state *, int32_t, int32_t, int32_t, int32_t *, char *, size_t);
    using StringCasePrepareDictionaryResultFunction = int32_t (*)( const tqex_string_case_state *, tqex_string_dictionary_state *, const tqex_batch_state *, int32_t, const tqex_string_case_literal *, int64_t, tqex_string_case_dictionary_result **, char *, size_t);
    using StringCaseDictionaryApplyBatchFunction = int32_t (*)( const tqex_string_case_dictionary_result *, tqex_batch_state *, int32_t, int32_t, int32_t *, char *, size_t);
    using StringCaseDictionaryInfoFunction = int32_t (*)( const tqex_string_case_dictionary_result *, tqex_string_case_dictionary_info *, char *, size_t);
    using StringCaseDictionaryExportSelectedFunction = int32_t (*)( const tqex_string_case_dictionary_result *, const int32_t *, const uint8_t *, int64_t, int64_t, tqex_string_case_dictionary_selected_export **, char *, size_t);
    using StringCaseDictionarySelectedViewFunction = int32_t (*)( const tqex_string_case_dictionary_selected_export *, tqex_string_case_dictionary_selected_view *, char *, size_t);
    using StringCaseDictionarySelectedDestroyFunction = void (*)( tqex_string_case_dictionary_selected_export *);
    using StringCaseDictionaryResultDestroyFunction = void (*)( tqex_string_case_dictionary_result *);
    using StringCaseDestroyFunction = void (*)(tqex_string_case_state *);
    using HashJoinVersionFunction = uint32_t (*)(void);
    using HashJoinAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using HashJoinExecuteBatchProjectFunction = int32_t (*)( const tqex_batch_state *, const int32_t *, int64_t, const int32_t *, int64_t, const tqex_batch_state *, const int32_t *, int64_t, const int32_t *, int64_t, tqex_batch_state **, tqex_hash_join_result *, char *, size_t);
    using HashJoinStateCreateFunction = int32_t (*)( const int32_t *, int64_t, int32_t, int32_t, int64_t, int64_t, int32_t, tqex_hash_join_state **, char *, size_t);
    using HashJoinStateCreateBoundedFunction = int32_t (*)( const int32_t *, int64_t, int32_t, int32_t, int64_t, int64_t, int64_t, int32_t, tqex_hash_join_state **, char *, size_t);
    using HashJoinStateCreateBuildOutputBoundedFunction = int32_t (*)( const int32_t *, int64_t, int32_t, int32_t, int64_t, int64_t, int64_t, int32_t, tqex_hash_join_state **, char *, size_t);
    using HashJoinStateBuildUpdateBatchFunction = int32_t (*)( tqex_hash_join_state *, const tqex_batch_state *, const int32_t *, int64_t, const int32_t *, int64_t, char *, size_t);
    using HashJoinStateFinalizeBuildFunction = int32_t (*)( tqex_hash_join_state *, char *, size_t);
    using HashJoinStateProbeBatchProjectFunction = int32_t (*)( const tqex_hash_join_state *, const tqex_batch_state *, const int32_t *, int64_t, const int32_t *, int64_t, int32_t, int32_t, tqex_batch_state **, tqex_hash_join_result *, char *, size_t);
    using HashJoinStateProbeBatchProjectBoundedFunction = int32_t (*)( const tqex_hash_join_state *, const tqex_batch_state *, const int32_t *, int64_t, const int32_t *, int64_t, int32_t, int32_t, int64_t, int64_t, int64_t, tqex_batch_state **, tqex_hash_join_result *, char *, size_t);
    using HashJoinStateAccumulateBuildMatchesFunction = int32_t (*)( tqex_hash_join_state *, const tqex_batch_state *, const int32_t *, int64_t, int64_t, int64_t, tqex_hash_join_result *, char *, size_t);
    using HashJoinStateFinalizeBuildMatchesFunction = int32_t (*)( tqex_hash_join_state *, tqex_hash_join_result *, char *, size_t);
    using HashJoinStateProjectMatchedBuildWindowFunction = int32_t (*)( const tqex_hash_join_state *, int64_t, int64_t, int64_t, int64_t, tqex_batch_state **, int64_t *, int64_t *, int64_t *, char *, size_t);
    using HashJoinStateCountFunction = int64_t (*)(const tqex_hash_join_state *);
    using HashJoinStateDestroyFunction = void (*)(tqex_hash_join_state *);
    using SortVersionFunction = uint32_t (*)(void);
    using SortAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using SortRowIndicesFunction = int32_t (*)(const tqex_sort_key_spec *, int64_t, int64_t, int64_t, int64_t, int32_t, int64_t *, int64_t, int64_t *, char *, size_t);
    using SortRowIndicesBatchFunction = int32_t (*)(const tqex_batch_state *, const tqex_sort_batch_key_spec *, int64_t, int64_t, int64_t, int64_t *, int64_t, int64_t *, char *, size_t);
    using BoundedSortRowIndicesBatchFunction = int32_t (*)( const tqex_batch_state *, const tqex_sort_batch_key_spec *, int64_t, int64_t, int64_t, int64_t *, int64_t, int64_t *, char *, size_t);
    using RowTopNBindDictionaryFunction = int32_t (*)( tqex_row_topn_state *, int32_t, const tqex_string_dictionary_state *, char *, size_t);

    FastScanApiTable fast_api;
    CreateFunction create = nullptr;
    UpdateFunction update = nullptr;
    UpdateBatchFunction update_batch = nullptr;
    UpdateManyBatchFunction update_many_batch = nullptr;
    FinalizeFunction finalize = nullptr;
    DestroyFunction destroy = nullptr;
    BatchCreateFunction batch_create = nullptr;
    BatchAddColumnFunction batch_add_column = nullptr;
    BatchAppendScalarFunction batch_append_scalar = nullptr;
    BatchAddStringColumnFunction batch_add_string_column = nullptr;
    BatchDestroyFunction batch_destroy = nullptr;
    BatchColumnCountFunction batch_column_count = nullptr;
    BatchExportSelectionFunction batch_export_selection = nullptr;
    BatchResetSelectionFunction batch_reset_selection = nullptr;
    BatchIntersectSelectionBoolSlotFunction batch_intersect_selection_bool_slot = nullptr;
    DictionaryCountOnceExportOrderedWindowFunction dictionary_count_once_export_ordered_window = nullptr;
    NumericPairCountWindowExportFunction numeric_pair_count_window_export = nullptr;
    MultiKeyCountOnceExportFunction multi_key_count_once_export = nullptr;
    TemporalCountOnceExportFunction temporal_count_once_export = nullptr;
    StringDictionaryVersionFunction string_dictionary_version = nullptr;
    StringDictionaryAvailableFunction string_dictionary_available = nullptr;
    StringDictionaryCreateFunction string_dictionary_create = nullptr;
    StringDictionaryUpdateBatchFunction string_dictionary_update_batch = nullptr;
    StringDictionaryFinalizeFunction string_dictionary_finalize = nullptr;
    StringDictionaryAttachBatchFunction string_dictionary_attach_batch = nullptr;
    StringDictionaryEstimateLivePayloadFunction string_dictionary_estimate_live_payload = nullptr;
    StringDictionaryDomainInfoFunction string_dictionary_domain_info = nullptr;
    StringDictionaryExportSelectedFunction string_dictionary_export_selected = nullptr;
    StringDictionarySelectedViewFunction string_dictionary_selected_view = nullptr;
    StringDictionarySelectedDestroyFunction string_dictionary_selected_destroy = nullptr;
    StringDictionaryInt32MetricFunction string_dictionary_phase = nullptr;
    StringDictionaryInt32MetricFunction string_dictionary_device_index = nullptr;
    StringDictionaryInt64MetricFunction string_dictionary_row_count = nullptr;
    StringDictionaryInt64MetricFunction string_dictionary_category_count = nullptr;
    StringDictionaryInt64MetricFunction string_dictionary_current_string_bytes = nullptr;
    StringDictionaryInt64MetricFunction string_dictionary_current_live_payload_bytes = nullptr;
    StringDictionaryInt64MetricFunction string_dictionary_peak_live_payload_bytes = nullptr;
    GroupedCreateFunction grouped_create = nullptr;
    GroupedCreateBoundedFunction grouped_create_bounded = nullptr;
    GroupedReserveFunction grouped_reserve = nullptr;
    GroupedCountFunction grouped_active_group_count = nullptr;
    GroupedCountFunction grouped_allocated_group_capacity = nullptr;
    GroupedCountFunction grouped_max_group_count = nullptr;
    GroupedUpdateFunction grouped_update = nullptr;
    GroupedUpdateBatchFunction grouped_update_batch = nullptr;
    GroupedUpdateManyBatchFunction grouped_update_many_batch = nullptr;
    GroupedGatherBatchFunction grouped_gather_batch = nullptr;
    GroupedGatherSumGreaterThanBatchFunction grouped_gather_sum_greater_than_batch = nullptr;
    GroupedFinalizeFunction grouped_finalize = nullptr;
    GroupedSelectTopNFunction grouped_select_topn = nullptr;
    GroupedSelectFilteredTopNFunction grouped_select_filtered_topn = nullptr;
    GroupedEstimateOrderedTopNWorkspaceFunction grouped_estimate_ordered_topn_workspace = nullptr;
    GroupedSelectOrderedTopNFunction grouped_select_ordered_topn = nullptr;
    GroupedFinalizeSelectedFunction grouped_finalize_selected = nullptr;
    GroupedDistinctOnceCreateBatchFunction grouped_distinct_once_create_batch = nullptr;
    GroupedDistinctOnceGroupCountFunction grouped_distinct_once_group_count = nullptr;
    GroupedDistinctOnceExportCountOrderedFunction grouped_distinct_once_export_count_ordered = nullptr;
    GroupedDistinctOnceDestroyFunction grouped_distinct_once_destroy = nullptr;
    GroupedDictionaryDistinctOnceCreateBatchFunction grouped_dictionary_distinct_once_create_batch = nullptr;
    GroupedDictionaryDistinctOnceRowCountFunction grouped_dictionary_distinct_once_row_count = nullptr;
    GroupedDictionaryDistinctOnceExportCountFunction grouped_dictionary_distinct_once_export_count = nullptr;
    GroupedDictionaryDistinctOnceDestroyFunction grouped_dictionary_distinct_once_destroy = nullptr;
    GroupedDestroyFunction grouped_destroy = nullptr;
    GroupedTopNPipelineCreateFunction grouped_topn_pipeline_create = nullptr;
    GroupedTopNPipelinePrepareFunction grouped_topn_pipeline_prepare = nullptr;
    GroupedTopNPipelineStateFunction grouped_topn_pipeline_capture = nullptr;
    GroupedTopNPipelineStateFunction grouped_topn_pipeline_replay = nullptr;
    GroupedTopNPipelineExportFunction grouped_topn_pipeline_export = nullptr;
    GroupedTopNPipelineMetricsFunction grouped_topn_pipeline_metrics = nullptr;
    GroupedTopNPipelineDestroyFunction grouped_topn_pipeline_destroy = nullptr;
    GroupedStringMinCreateFunction grouped_string_min_create = nullptr;
    GroupedStringMinReserveFunction grouped_string_min_reserve = nullptr;
    GroupedStringMinUpdateBatchFunction grouped_string_min_update_batch = nullptr;
    GroupedStringMinFinalizeSelectedFunction grouped_string_min_finalize_selected = nullptr;
    GroupedStringMinDestroyFunction grouped_string_min_destroy = nullptr;
    GroupKeyVersionFunction group_key_version = nullptr;
    GroupKeyAvailableFunction group_key_available = nullptr;
    GroupKeyUniqueCountCreateBatchFunction group_key_unique_count_create_batch = nullptr;
    GroupKeyUniqueCountCreateProvenZeroBasedDomainFunction group_key_unique_count_create_batch_proven_zero_based_domain = nullptr;
    GroupKeyUniqueCountValidGroupCountFunction group_key_unique_count_valid_group_count = nullptr;
    GroupKeyUniqueCountHasNullFunction group_key_unique_count_has_null = nullptr;
    GroupKeyUniqueCountNullCountFunction group_key_unique_count_null_count = nullptr;
    GroupKeyUniqueCountExportFunction group_key_unique_count_export = nullptr;
    GroupKeyUniqueCountExportOrderedFunction group_key_unique_count_export_ordered = nullptr;
    GroupKeyUniqueCountExportOrderedWindowFunction group_key_unique_count_export_ordered_window = nullptr;
    GroupKeyUniqueCountDestroyFunction group_key_unique_count_destroy = nullptr;
    GroupKeyCreateFunction group_key_create = nullptr;
    GroupKeyCreateBoundedFunction group_key_create_bounded = nullptr;
    GroupKeyEncodeBatchFunction group_key_encode_batch = nullptr;
    GroupKeyLookupBatchFunction group_key_lookup_batch = nullptr;
    GroupKeyActiveGroupCountFunction group_key_active_group_count = nullptr;
    GroupKeyNullGroupIdFunction group_key_null_group_id = nullptr;
    GroupKeyPayloadBytesFunction group_key_current_payload_bytes = nullptr;
    GroupKeyPayloadBytesFunction group_key_peak_payload_bytes = nullptr;
    GroupKeySelectTopNFunction group_key_select_topn = nullptr;
    GroupKeyExportDenseKeysFunction group_key_export_dense_keys = nullptr;
    GroupKeyExportDenseStringsFunction group_key_export_dense_strings = nullptr;
    GroupKeyDestroyFunction group_key_destroy = nullptr;
    CompositeGroupKeyVersionFunction composite_group_key_version = nullptr;
    CompositeGroupKeyAvailableFunction composite_group_key_available = nullptr;
    CompositeGroupKeyCreateFunction composite_group_key_create = nullptr;
    CompositeGroupKeyCreatePackedMixedFunction composite_group_key_create_packed_mixed = nullptr;
    CompositeGroupKeyCreateBoundedFunction composite_group_key_create_bounded = nullptr;
    CompositeGroupKeyEncodeBatchFunction composite_group_key_encode_batch = nullptr;
    CompositeGroupKeyActiveGroupCountFunction composite_group_key_active_group_count = nullptr;
    CompositeGroupKeyCountFunction composite_group_key_current_string_bytes = nullptr;
    CompositeGroupKeyCountFunction composite_group_key_current_payload_bytes = nullptr;
    CompositeGroupKeyCountFunction composite_group_key_peak_payload_bytes = nullptr;
    CompositeGroupKeyExportDenseComponentFunction composite_group_key_export_dense_component = nullptr;
    CompositeGroupKeyExportDenseStringComponentFunction composite_group_key_export_dense_string_component = nullptr;
    CompositeGroupKeyExportSelectedDenseComponentFunction composite_group_key_export_selected_dense_component = nullptr;
    CompositeGroupKeyExportSelectedDenseStringComponentFunction composite_group_key_export_selected_dense_string_component = nullptr;
    CompositeGroupKeyExportSelectedDenseDictionaryCodesFunction composite_group_key_export_selected_dense_dictionary_codes = nullptr;
    CompositeGroupKeyDestroyFunction composite_group_key_destroy = nullptr;
    RepresentativePayloadCreateFunction representative_payload_create = nullptr;
    RepresentativePayloadCaptureFunction representative_payload_capture = nullptr;
    RepresentativePayloadFinalizeValidationFunction representative_payload_finalize_validation = nullptr;
    RepresentativePayloadCountFunction representative_payload_active_group_count = nullptr;
    RepresentativePayloadCountFunction representative_payload_current_string_bytes = nullptr;
    RepresentativePayloadCountFunction representative_payload_current_live_payload_bytes = nullptr;
    RepresentativePayloadCountFunction representative_payload_peak_live_payload_bytes = nullptr;
    RepresentativePayloadExportDenseComponentFunction representative_payload_export_dense_component = nullptr;
    RepresentativePayloadExportDenseStringComponentFunction representative_payload_export_dense_string_component = nullptr;
    RepresentativePayloadExportSelectedFunction representative_payload_export_selected = nullptr;
    RepresentativePayloadSelectedExportComponentViewFunction representative_payload_selected_export_component_view = nullptr;
    RepresentativePayloadSelectedExportDestroyFunction representative_payload_selected_export_destroy = nullptr;
    RepresentativePayloadDestroyFunction representative_payload_destroy = nullptr;
    LinearCreateFunction linear_create = nullptr;
    LinearCreateFilteredFunction linear_create_filtered = nullptr;
    LinearUpdateFunction linear_update = nullptr;
    LinearUpdateBatchFunction linear_update_batch = nullptr;
    LinearUpdateBatchFilteredFunction linear_update_batch_filtered = nullptr;
    LinearFinalizeFunction linear_finalize = nullptr;
    LinearDestroyFunction linear_destroy = nullptr;
    DecimalAffineCreateFunction decimal_affine_create = nullptr;
    DecimalAffineUpdateBatchFunction decimal_affine_update_batch = nullptr;
    DecimalAffineFinalizeFunction decimal_affine_finalize = nullptr;
    DecimalAffineDestroyFunction decimal_affine_destroy = nullptr;
    FilterCreateFunction filter_create = nullptr;
    FilterEvaluateBatchFunction filter_evaluate_batch = nullptr;
    ExpressionCreateFunction expression_create = nullptr;
    ExpressionEvaluateBatchFunction expression_evaluate_batch = nullptr;
    ExpressionDestroyFunction expression_destroy = nullptr;
    FusedExpressionVersionFunction fused_expression_version = nullptr;
    FusedExpressionCreateFunction fused_expression_create = nullptr;
    FusedExpressionEvaluateBatchFunction fused_expression_evaluate_batch = nullptr;
    FusedExpressionDestroyFunction fused_expression_destroy = nullptr;
    StringDistinctCreateFunction string_distinct_create = nullptr;
    StringDistinctUpdateBatchFunction string_distinct_update_batch = nullptr;
    StringDistinctFinalizeFunction string_distinct_finalize = nullptr;
    StringDistinctDestroyFunction string_distinct_destroy = nullptr;
    StringCreateFunction string_create = nullptr;
    StringEvaluateBatchFunction string_evaluate_batch = nullptr;
    StringEvaluateDictionaryBatchFunction string_evaluate_dictionary_batch = nullptr;
    StringAppendBoolFunction string_append_bool = nullptr;
    StringDestroyFunction string_destroy = nullptr;
    StringTransformCreateFunction string_transform_create = nullptr;
    StringTransformEvaluateBatchFunction string_transform_evaluate_batch = nullptr;
    StringTransformEvaluateDictionaryBatchFunction string_transform_evaluate_dictionary_batch = nullptr;
    StringTransformPrepareDictionaryResultFunction string_transform_prepare_dictionary_result = nullptr;
    StringTransformDictionaryApplyBatchFunction string_transform_dictionary_apply_codes_batch = nullptr;
    StringTransformDictionaryApplyBatchFunction string_transform_dictionary_apply_source_lengths_batch = nullptr;
    StringTransformDictionaryInfoFunction string_transform_dictionary_result_info = nullptr;
    StringTransformDictionaryExportSelectedFunction string_transform_dictionary_export_selected = nullptr;
    StringTransformDictionarySelectedViewFunction string_transform_dictionary_selected_view = nullptr;
    StringTransformDictionarySelectedDestroyFunction string_transform_dictionary_selected_destroy = nullptr;
    StringTransformDictionaryResultDestroyFunction string_transform_dictionary_result_destroy = nullptr;
    StringTransformDestroyFunction string_transform_destroy = nullptr;
    StringCaseCreateFunction string_case_create = nullptr;
    StringCaseEvaluateBatchFunction string_case_evaluate_batch = nullptr;
    StringCasePrepareDictionaryResultFunction string_case_prepare_dictionary_result = nullptr;
    StringCaseDictionaryApplyBatchFunction string_case_dictionary_apply_codes_batch = nullptr;
    StringCaseDictionaryInfoFunction string_case_dictionary_result_info = nullptr;
    StringCaseDictionaryExportSelectedFunction string_case_dictionary_export_selected = nullptr;
    StringCaseDictionarySelectedViewFunction string_case_dictionary_selected_view = nullptr;
    StringCaseDictionarySelectedDestroyFunction string_case_dictionary_selected_destroy = nullptr;
    StringCaseDictionaryResultDestroyFunction string_case_dictionary_result_destroy = nullptr;
    StringCaseDestroyFunction string_case_destroy = nullptr;
    HashJoinVersionFunction hash_join_version = nullptr;
    HashJoinAvailableFunction hash_join_available = nullptr;
    HashJoinExecuteBatchProjectFunction hash_join_execute_batch_project = nullptr;
    HashJoinStateCreateFunction hash_join_state_create = nullptr;
    HashJoinStateCreateBoundedFunction hash_join_state_create_bounded = nullptr;
    HashJoinStateCreateBuildOutputBoundedFunction hash_join_state_create_build_output_bounded = nullptr;
    HashJoinStateBuildUpdateBatchFunction hash_join_state_build_update_batch = nullptr;
    HashJoinStateFinalizeBuildFunction hash_join_state_finalize_build = nullptr;
    HashJoinStateProbeBatchProjectFunction hash_join_state_probe_batch_project = nullptr;
    HashJoinStateProbeBatchProjectBoundedFunction hash_join_state_probe_batch_project_bounded = nullptr;
    HashJoinStateAccumulateBuildMatchesFunction hash_join_state_accumulate_build_matches = nullptr;
    HashJoinStateFinalizeBuildMatchesFunction hash_join_state_finalize_build_matches = nullptr;
    HashJoinStateProjectMatchedBuildWindowFunction hash_join_state_project_matched_build_window = nullptr;
    HashJoinStateCountFunction hash_join_state_build_row_count = nullptr;
    HashJoinStateCountFunction hash_join_state_allocated_build_capacity = nullptr;
    HashJoinStateCountFunction hash_join_state_index_run_count = nullptr;
    HashJoinStateCountFunction hash_join_state_current_payload_bytes = nullptr;
    HashJoinStateCountFunction hash_join_state_peak_payload_bytes = nullptr;
    HashJoinStateDestroyFunction hash_join_state_destroy = nullptr;
    SortRowIndicesFunction sort_row_indices = nullptr;
    SortRowIndicesBatchFunction sort_row_indices_batch = nullptr;
    BoundedSortRowIndicesBatchFunction bounded_sort_row_indices_batch = nullptr;
    RowTopNBindDictionaryFunction row_topn_bind_dictionary = nullptr;
};

template <class FUNCTION>
inline FUNCTION LoadSymbol(void *handle, const char *name) {
    return reinterpret_cast<FUNCTION>(dlsym(handle, name));
}

template <class FUNCTION>
inline FUNCTION LoadOptionalSymbol(void *handle, bool required, const char *name) {
    return required ? LoadSymbol<FUNCTION>(handle, name) : nullptr;
}

template <class FUNCTION>
inline FUNCTION RequireFeature(FUNCTION function, const char *feature, const char *operation) {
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

uint64_t BackendRequirementsMask(const NativeAggregateBackendRequirements &requirements);
string ModuleDirectory();
vector<string> BackendCandidates();
int32_t StringTransformOutputScalarType(int32_t kind);
void LoadFastScanApiTable(void *handle, FastScanApiTable &table);

} // namespace tqex
} // namespace duckdb
