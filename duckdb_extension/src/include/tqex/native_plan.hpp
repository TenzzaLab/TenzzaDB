// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex/native_plan_kind.hpp"

#include "duckdb/common/types/value.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "tqex_aggregate_c_api.h"
#include "tqex_decimal_c_api.h"
#include "tqex_execution_mode.hpp"
#include "tqex_expression_c_api.h"
#include "tqex_grouped_aggregate_c_api.h"
#include "tqex_hash_join_c_api.h"
#include "tqex_linear_aggregate_c_api.h"
#include "tqex_multi_key_count_once_c_api.h"
#include "tqex/native_stage_graph.hpp"
#include "tqex_sort_c_api.h"
#include "tqex_string_engine_c_api.h"
#include "tqex_string_transform_c_api.h"
#include "tqex_support.hpp"
#include <future>

namespace duckdb {
namespace tqex {


class NativeAggregateBackend;
// Query-owned gate. Ordinary ABI calls, including the generic retry path, must
// observe the device check. Only metadata and symbol lookups may bypass it.
struct NativeQueryBackend {
    shared_ptr<NativeAggregateBackend> owner;
    std::shared_future<shared_ptr<NativeAggregateBackend>> full;
    std::shared_future<void> ready;
    void Wait() const { if (ready.valid()) ready.get(); }
    NativeAggregateBackend *Metadata() const { return owner.get(); }
    const shared_ptr<NativeAggregateBackend> &Full() const { Wait(); return full.valid() ? full.get() : owner; }
    NativeAggregateBackend *get() const { return Full().get(); }
    NativeAggregateBackend *operator->() const { return get(); }
    NativeAggregateBackend &operator*() const { return *get(); }
    explicit operator bool() const { return bool(owner); }
    bool operator!=(std::nullptr_t) const { return bool(owner); }
    operator const shared_ptr<NativeAggregateBackend> &() const { return Full(); }
};
class NativeFilterProgram;
class NativeExpressionProgram;
class NativeFusedExpressionProgram;
class NativeStringProgram;
class NativeStringCaseProgram;
class NativeStringTransformProgram;

struct NativeAggregateSpec {
    tqex_aggregate_spec backend_spec;
    LogicalType input_type;
    LogicalType result_type;
    bool string_distinct = false;
    bool decimal_product_sum = false;
    int32_t decimal_rhs_input_index = -1;
    tqex_decimal_product_sum_spec decimal_spec {};
};

struct NativeGroupedAggregateSpec {
    tqex_grouped_aggregate_spec backend_spec;
    LogicalType input_type;
    LogicalType result_type;
    idx_t runtime_input_index = 0;
    bool string_min = false;
};

struct NativeGroupedKeySpec {
    idx_t runtime_source_index = 0;
    LogicalType logical_type;
    int32_t encoder_scalar_type = 0;
    // Warm authoritative dictionaries may replace row-aligned VARCHAR bytes
    // with stable codes. DIRECT decodes through dictionary_source_index;
    // STRING_CASE decodes through the prepared derived CASE result.
    enum class DictionaryKind : uint8_t {
        NONE,
        DIRECT,
        STRING_CASE,
    } dictionary_kind = DictionaryKind::NONE;
    idx_t dictionary_source_index = DConstants::INVALID_INDEX;
};

struct NativeGroupedAffineOutputSpec {
    // The determinant is one retained real grouped key. The typed constant and
    // operation are kept separately so BIGINT subtraction of INT64_MIN never
    // relies on an unrepresentable negated offset.
    idx_t base_key_index = 0;
    LogicalType result_type;
    int64_t constant = 0;
    bool subtract = false;
};

struct NativeGroupedLiteralOutputSpec {
    // DuckDB Value preserves the exact signed integral logical type and payload.
    // Literal outputs never occupy a resident slot or grouped aggregate state.
    Value value;
};

struct NativeGroupedTopNPipelineShape {
    idx_t key_sources[2] {0, 0};
    int32_t key_scalar_types[2] {0, 0};
    idx_t count_aggregate_index = DConstants::INVALID_INDEX;
    idx_t sum_aggregate_index = DConstants::INVALID_INDEX;
    idx_t avg_aggregate_index = DConstants::INVALID_INDEX;
    idx_t sum_source = DConstants::INVALID_INDEX;
    idx_t avg_source = DConstants::INVALID_INDEX;
    idx_t filter_source = DConstants::INVALID_INDEX;
};

struct NativeNumericPairCountWindowShape {
    idx_t key_sources[2] {0, 0};
    int32_t key_scalar_types[2] {0, 0};
    idx_t count_aggregate_index = DConstants::INVALID_INDEX;
};

struct NativeMultiKeyCountOnceShape {
    idx_t key_count = 0;
    idx_t key_sources[TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS] {};
    int32_t key_scalar_types[TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS] {};
    idx_t count_aggregate_index = DConstants::INVALID_INDEX;
    idx_t distinct_value_source = DConstants::INVALID_INDEX;
    int32_t distinct_value_scalar_type = 0;
};

struct NativeTemporalMinuteCountShape {
    idx_t timestamp_source = DConstants::INVALID_INDEX;
    idx_t group_key_source = DConstants::INVALID_INDEX;
    idx_t count_aggregate_index = DConstants::INVALID_INDEX;
};

struct NativeFilterClauseSpec {
    int32_t kind = 0;
    int32_t column_index = -1;
    int32_t compare_kind = 0;
    int32_t scalar_type = 0;
    Value scalar_value;
    vector<Value> in_values;
    int32_t left_index = -1;
    int32_t right_index = -1;
};

struct NativeStringFilterSpec {
    idx_t input_index = 0;
    int32_t kind = 0;
    int32_t like_kind = 0;
    int32_t negate = 0;
    vector<uint8_t> literal;
};

struct NativeStringTransformSpec {
    idx_t input_index = 0;
    idx_t output_index = 0;
    int32_t kind = 0;
    int32_t output_scalar_type = 0;
    LogicalType output_type;
    bool has_capture_spec = false;
    TqexDelimitedCaptureSpec capture_spec {};
    bool is_default_url_capture = false;
};

struct NativeStringCasePredSpec {
    idx_t input_index = 0;
    int32_t op = 0; // RP_EQ=0, RP_NE=1, RP_LT=2, RP_LE=3, RP_GT=4, RP_GE=5
    int64_t cmp_val = 0;
    LogicalType column_type;
};

struct NativeStringCaseSpec {
    idx_t cond_left_input_index = 0;
    idx_t cond_right_input_index = 0;
    idx_t source_input_index = 0;
    idx_t condition_output_index = 0;
    idx_t output_index = 0;
    vector<NativeStringCasePredSpec> predicates;
    string else_literal;
    bool is_legacy_zero_empty_pair = false;
};

struct NativeOrderedSortKeySpec {
    idx_t source_index = 0;
    LogicalType type;
    int32_t order_type = 0;
    int32_t null_order = 0;
};

enum class NativeVarcharDictionaryScanKind : uint8_t {
    PRIMARY_SCAN,
    STAGE_SCAN,
};

struct NativeVarcharDictionaryRequest {
    NativeVarcharDictionaryScanKind scan_kind =
        NativeVarcharDictionaryScanKind::PRIMARY_SCAN;
    NativeStageId stage_id = NATIVE_STAGE_INVALID_ID;
    idx_t output_source = DConstants::INVALID_INDEX;
    idx_t rowid_source = DConstants::INVALID_INDEX;
    ColumnIndex physical_column;
    string bound_collation;
    // True when any structural consumer still inspects row-aligned bytes.
    // Warm hits may omit the raw column only when every consumer is
    // authoritative-code-only.
    bool requires_raw_varchar = true;
    // The row-aligned key is consumed only as authoritative dictionary codes;
    // final VARCHAR materialization decodes the selected output window.
    bool selected_decode_only = false;
    // Every remaining consumer derives fixed-width values from authoritative
    // categories. Warm hits may therefore attach a code-only source column;
    // unlike selected_decode_only no VARCHAR result needs final decoding.
    bool category_transform_only = false;
    // The source is inspected only at category level to construct a derived
    // CASE dictionary. Warm hits may attach codes without row string bytes.
    bool category_case_only = false;
    // The source is a direct grouped VARCHAR key whose selected codes are
    // decoded only after the final result window is known.
    bool grouped_dictionary_key = false;
};

struct NativeScanSpec {
    TableFunction function;
    unique_ptr<FunctionData> bind_data;
    vector<LogicalType> output_types;
    vector<ColumnIndex> column_ids;
    vector<idx_t> projection_ids;
    unique_ptr<TableFilterSet> table_filters;
};

enum class NativeJoinKind : uint8_t {
    INNER,
};

enum class NativeJoinStrategy : uint8_t {
    ONESHOT,
    PERSISTENT,
};

struct NativeJoinSpec {
    NativeJoinKind kind = NativeJoinKind::INNER;
    NativeJoinStrategy strategy = NativeJoinStrategy::ONESHOT;
    unique_ptr<NativeScanSpec> build_scan;
    unique_ptr<NativeScanSpec> probe_scan;
    vector<idx_t> build_key_sources;
    vector<idx_t> probe_key_sources;
    vector<idx_t> build_payload_sources;
    vector<idx_t> probe_payload_sources;
    vector<int32_t> key_scalar_types;
    int64_t initial_build_capacity = 0;
    int64_t max_build_rows = 0;
};

struct NativeStringBoolSpec {
    idx_t joined_input_index = 0;
    NativeStringFilterSpec predicate;
};

struct NativeStageStringBoolRuntimeSpec {
    NativeSlotId input_slot = NATIVE_STAGE_INVALID_ID;
    NativeSlotId output_slot = NATIVE_STAGE_INVALID_ID;
    NativeStringFilterSpec predicate;
};

struct NativeStageStringTransformRuntimeSpec {
    NativeSlotId input_slot = NATIVE_STAGE_INVALID_ID;
    NativeSlotId output_slot = NATIVE_STAGE_INVALID_ID;
    tqex_string_transform_spec transform {};
};

struct NativeStageScanRuntimeSpec {
    NativeStageId stage_id = NATIVE_STAGE_INVALID_ID;
    unique_ptr<NativeScanSpec> scan;
    vector<NativeSlotId> output_slots;
    vector<idx_t> output_sources;
};

struct NativeStageEvaluateRuntimeSpec {
    NativeStageId stage_id = NATIVE_STAGE_INVALID_ID;
    vector<NativeFilterClauseSpec> filter_clauses;
    vector<NativeSlotId> filter_input_slots;
    vector<int32_t> filter_input_scalar_types;
    int32_t filter_root_index = -1;
    vector<NativeStageStringTransformRuntimeSpec> string_transforms;
    vector<NativeStageStringBoolRuntimeSpec> string_bools;
    vector<NativeSlotId> expression_input_slots;
    vector<tqex_expression_instruction> expression_instructions;
    vector<tqex_expression_output_spec> expression_outputs;
    vector<NativeSlotId> expression_output_slots;
    bool intersect_selection = false;
    NativeSlotId predicate_slot = NATIVE_STAGE_INVALID_ID;
};

struct NativeDecimalAffineProductSumSpec {
    idx_t lhs_input_index = 0;
    idx_t rhs_input_index = 0;
    int64_t lhs_multiplier = 1;
    int64_t lhs_offset = 0;
    int64_t rhs_multiplier = 1;
    int64_t rhs_offset = 0;
    int32_t predicate_bool_index = -1;
    tqex_decimal_product_sum_spec decimal_spec {};
    LogicalType result_type;
};

struct NativePostAggregateRatioSpec {
    idx_t numerator_index = 0;
    idx_t denominator_index = 0;
    double multiplier = 1.0;
    LogicalType result_type;
};

struct NativeUngroupedAffineAggregateOutputSpec {
    idx_t base_sum_aggregate_index = DConstants::INVALID_INDEX;
    idx_t count_aggregate_index = DConstants::INVALID_INDEX;
    int64_t constant = 0;
};

struct NativeExpressionCseEntry {
    string key;
    idx_t instruction_index = 0;
    int32_t result_type = 0;
};

struct NativePlan {
    NativePlanKind kind;
    // Owned preparation metadata; never a pointer to an expired logical tree.
    // An empty fingerprint marks an immediate, non-reusable preparation.
    string prepared_policy_fingerprint;
    uint64_t prepared_policy_epoch = 0;
    uint64_t prepared_owner_generation = 0;
    TqexFusionPolicy fusion_policy = TqexFusionPolicy::AUTO;
    TqexFusionPolicy grouped_update_many_policy = TqexFusionPolicy::AUTO;
    TqexFusionPolicy cuda_graph_policy = TqexFusionPolicy::OFF;
    vector<LogicalType> types;
    vector<Value> values;
    unique_ptr<NativeScanSpec> scan;
    vector<NativeAggregateSpec> aggregates;
    vector<idx_t> aggregate_output_indices;
    vector<NativeUngroupedAffineAggregateOutputSpec> ungrouped_affine_outputs;
    vector<idx_t> filtered_output_sources;
    idx_t grouped_group_key_input_index = 0;
    LogicalType grouped_group_key_type;
    int32_t grouped_group_key_scalar_type = 0;
    int32_t grouped_group_key_encoder_scalar_type = 0;
    vector<NativeGroupedKeySpec> grouped_keys;
    // Grouped source ids are laid out as real keys, affine determinant
    // outputs, typed literal outputs, then real SQL aggregates. Keep this
    // namespace stable for output and order mappings so derived keys do not
    // become encoder components or backend aggregate states.
    vector<NativeGroupedAffineOutputSpec> grouped_affine_outputs;
    vector<NativeGroupedLiteralOutputSpec> grouped_literal_outputs;
    int64_t grouped_group_count = 0;
    vector<NativeGroupedAggregateSpec> grouped_aggregates;
    // Maps numeric grouped backend spec index -> SQL aggregate index.
    vector<idx_t> grouped_numeric_aggregate_output_indices;
    vector<idx_t> grouped_output_sources;
    vector<idx_t> grouped_order_sources;
    vector<int32_t> grouped_order_descending;
    vector<int32_t> grouped_order_nulls_first;
    bool grouped_unordered_limit = false;
    bool grouped_aggregate_free = false;
    bool grouped_ordered_full = false;
    bool grouped_filtered_topn = false;
    idx_t grouped_having_count_aggregate_index = 0;
    idx_t grouped_order_avg_aggregate_index = 0;
    int64_t grouped_having_count_greater_than = -1;
    int64_t grouped_limit = -1;
    int64_t grouped_offset = 0;
    bool grouped_dictionary_count_once_eligible = false;
    bool grouped_dictionary_distinct_once_eligible = false;
    bool numeric_pair_count_window_capable = false;
    bool multi_key_count_once_capable = false;
    bool temporal_minute_count_capable = false;
    bool storage_metadata_only = false;
    bool cpu_small_tzdb_eligible = false;
    vector<idx_t> ordered_output_sources;
    vector<NativeOrderedSortKeySpec> ordered_sort_keys;
    bool ordered_persistent_topn_eligible = false;
    vector<NativeVarcharDictionaryRequest> varchar_dictionary_requests;
    unique_ptr<NativeScanSpec> ordered_fetch_scan;
    vector<idx_t> ordered_fetch_output_sources;
    int64_t ordered_limit = -1;
    int64_t ordered_offset = 0;
    bool ordered_limit_from_wrapper = false;
    bool ordered_late_materialized = false;
    idx_t linear_input_index = 0;
    int32_t linear_input_scalar_type = 0;
    vector<tqex_linear_aggregate_spec> linear_aggregate_specs;
    bool linear_filter_fusion_available = false;
    bool linear_filter_fusion_auto_eligible = false;
    bool linear_filter_fusion_selected = false;
    int32_t linear_filter_compare_kind = 0;
    int64_t linear_filter_int64_value = 0;
    double linear_filter_double_value = 0.0;
    unique_ptr<NativeJoinSpec> join;
    unique_ptr<const NativeStageGraph> stage_graph;
    vector<NativeStageScanRuntimeSpec> stage_scan_runtime_specs;
    vector<NativeStageEvaluateRuntimeSpec> stage_evaluate_runtime_specs;
    vector<NativeStageId> stage_prepared_evaluate_stage_ids;
    bool stage_requires_batch_bool_selection = false;
    vector<NativeStringBoolSpec> joined_string_bools;
    // Joined expression inputs are resident joined-batch slots followed by
    // indices into joined_string_bools. This keeps the expression program
    // independent of the concrete probe/build payload layout.
    vector<idx_t> joined_expression_value_inputs;
    vector<idx_t> joined_expression_bool_inputs;
    vector<tqex_expression_instruction> joined_expression_instructions;
    vector<tqex_expression_output_spec> joined_expression_outputs;
    vector<NativeDecimalAffineProductSumSpec> joined_decimal_aggregates;
    vector<NativePostAggregateRatioSpec> post_aggregate_ratios;
    vector<NativeFilterClauseSpec> filter_clauses;
    vector<idx_t> filter_input_indices;
    vector<int32_t> filter_input_scalar_types;
    int32_t filter_root_index = -1;
    vector<NativeStringFilterSpec> string_filters;
    unique_ptr<NativeStringCaseSpec> string_case;
    vector<NativeStringTransformSpec> string_transforms;
    vector<tqex_expression_instruction> expression_instructions;
    vector<tqex_expression_output_spec> expression_outputs;
    vector<idx_t> expression_input_indices;
    vector<int32_t> expression_input_scalar_types;
    vector<idx_t> expression_output_indices;
    // Only numeric grouped aggregate lowering enables this bounded structural
    // cache. The entries are construction-time state; the prepared backend
    // needs only the resulting REFERENCE instructions.
    bool expression_cse_enabled = false;
    vector<NativeExpressionCseEntry> expression_cse_entries;
    idx_t runtime_input_count = 0;
    NativeQueryBackend aggregate_backend;
    // Program destroy callbacks live in aggregate_backend's dynamic library.
    // Keep every prepared stage program after the backend so reverse member
    // destruction releases programs before the backend can dlclose it.
    vector<shared_ptr<NativeFilterProgram>> stage_filter_programs;
    vector<vector<shared_ptr<NativeStringTransformProgram>>>
        stage_string_transform_programs;
    vector<vector<shared_ptr<NativeStringProgram>>> stage_string_programs;
    vector<shared_ptr<NativeExpressionProgram>> stage_expression_programs;
    shared_ptr<NativeFilterProgram> filter_program;
    mutable shared_ptr<NativeExpressionProgram> expression_program;
    shared_ptr<NativeExpressionProgram> joined_expression_program;
    shared_ptr<NativeFusedExpressionProgram> fused_expression_program;
    mutable vector<shared_ptr<NativeStringProgram>> string_filter_programs;
    mutable shared_ptr<NativeStringCaseProgram> string_case_program;
    mutable vector<shared_ptr<NativeStringTransformProgram>> string_transform_programs;
    bool requires_group_key_encoding = false;
    bool supports_gpu = true;
    bool supports_hybrid = true;
};

struct NativePlanCandidate {
    unique_ptr<NativePlan> plan;
    TqexSupportDecision decision;
};

NativePlanCandidate LowerTqexPlan(const LogicalOperator &plan);
bool TryGetNativeGroupedTopNPipelineShape(
    const NativePlan &plan, NativeGroupedTopNPipelineShape &shape,
    string &reason);
bool TryGetNativeNumericPairCountWindowShape(
    const NativePlan &plan, NativeNumericPairCountWindowShape &shape,
    string &reason);
bool TryGetNativeMultiKeyCountOnceShape(
    const NativePlan &plan, NativeMultiKeyCountOnceShape &shape,
    string &reason);
bool TryGetNativeTemporalMinuteCountShape(
    const NativePlan &plan, NativeTemporalMinuteCountShape &shape,
    string &reason, bool allow_large_filtered_scan = false,
    bool allow_general_units = false);
TqexSupportDecision PrepareTqexPlan(NativePlan &plan, TqexExecutionMode mode,
                                    const string &device,
                                    TqexFusionPolicy fusion_policy,
                                    bool forbid_libtorch_on_gpu = false);

// Returns true iff `plan` can be prepared and executed on GPU using ONLY
// libtqex_rocm_fast.so (or zero external backend for CONSTANT_ROW / EMPTY_RESULT),
// without ever loading libtqex_libtorch.so.
bool IsCleanStorageMetadataOnlyPlan(ClientContext &context, const NativePlan &plan);
bool CanPrepareNativePlanFastOnlyOnGpu(ClientContext &context, const NativePlan &plan,
                                       TqexExecutionMode mode, const string &device,
                                       TqexFusionPolicy fusion_policy);

bool StorageOwnsAllStringPredicates(const NativePlan &plan);
unique_ptr<TableFilterSet> CopySparseFixedEqualityFilters(const NativePlan &plan);

} // namespace tqex
} // namespace duckdb
