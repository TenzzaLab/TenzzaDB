// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <future>
#include "tqex_compact_count_c_api.h"
#include "tqex_length_avg_api.hpp"
#include "tqex_numeric_count_api.hpp"
#include "tqex_fixed_scan_reduce_api.hpp"
#include "tqex_int_distinct_api.hpp"
#include "tqex_pair_stats_api.hpp"
#include "tqex_tcr_fused_c_api.h"
#include "tqex_gpu_column_store_c_api.h"

#include "duckdb/common/common.hpp"
#include "tqex_aggregate_c_api.h"
#include "tqex_batch_c_api.h"
#include "tqex_dictionary_count_once_c_api.h"
#include "tqex_numeric_pair_count_window_c_api.h"
#include "tqex_multi_key_count_once_c_api.h"
#include "tqex_temporal_count_once_c_api.h"
#include "tqex_grouped_aggregate_c_api.h"
#include "tqex_grouped_topn_pipeline_c_api.h"
#include "tqex_grouped_topn_v2_c_api.h"
#include "tqex_prepared_count_window_c_api.h"
#include "tqex_prepared_ungrouped_aggregate_c_api.h"
#include "tqex_prepared_multi_count_window_c_api.h"
#include "tqex_prepared_multi_distinct_window_c_api.h"
#include "tqex_prepared_avg_window_c_api.h"
#include "tqex_prepared_temporal_count_window_c_api.h"
#include "tqex_row_topn_pipeline_c_api.h"
#include "tqex_grouped_string_min_c_api.h"
#include "tqex_grouped_window_c_api.h"
#include "tqex_group_key_c_api.h"
#include "tqex_composite_group_key_c_api.h"
#include "tqex_representative_payload_c_api.h"
#include "tqex_filter_c_api.h"
#include "tqex_filter_graph_c_api.h"
#include "tqex_fused_expression_c_api.h"
#include "tqex_expression_c_api.h"
#include "tqex_decimal_c_api.h"
#include "tqex_linear_aggregate_c_api.h"
#include "tqex_hash_join_c_api.h"
#include "tqex_sort_c_api.h"
#include "tqex_string_c_api.h"
#include "tqex_string_distinct_c_api.h"
#include "tqex_string_case_c_api.h"
#include "tqex_string_dictionary_c_api.h"
#include "tqex_string_transform_c_api.h"

namespace duckdb {
namespace tqex {

class NativeAggregateBackend;
class NativeExpressionProgram;
class NativeFusedExpressionProgram;
class NativeGroupedAggregateProgram;
class NativeGroupedTopNPipelineProgram;
class NativeGroupedTopNV2Program;
class NativePreparedCountWindowProgram;
class NativePreparedUngroupedAggregateProgram;
class NativePreparedMultiCountWindowProgram;
class NativePreparedMultiDistinctWindowProgram;
class NativePreparedAvgWindowProgram;
class NativePreparedTemporalCountWindowProgram;
class NativeRowTopNPipelineProgram;
class NativeGroupedDistinctOnceResult;
class NativeGroupedDictionaryDistinctOnceResult;
class NativeGroupedStringMinProgram;
class NativeGroupKeyProgram;
class NativeGroupKeyUniqueCountProgram;
class NativeCompositeGroupKeyProgram;
class NativeRepresentativePayloadProgram;
class NativeDecimalAffineProductSumProgram;
class NativeDecimalProductSumProgram;
class NativeLinearAggregateProgram;
class NativeStringProgram;
class NativeStringDistinctProgram;
class NativeStringDictionaryProgram;
class NativeStringCaseProgram;
class NativeStringCaseDictionaryResult;
class NativeExactCodeDomain;
class NativeStringTransformProgram;
class NativeStringTransformDictionaryResult;
class NativePersistentHashJoinProgram;
class NativeRowTopNProgram;
class NativeNumericFilterGraphProgram;

struct NativeRowTopNOutputColumn {
    int32_t scalar_type = 0;
    vector<int64_t> numeric_values;
    vector<int64_t> offsets {0};
    vector<uint8_t> bytes;
    vector<uint8_t> validity;
};

struct NativeRowTopNDictionaryBinding {
    NativeRowTopNDictionaryBinding(
        int32_t slot_p,
        shared_ptr<NativeStringDictionaryProgram> dictionary_p)
        : slot(slot_p), dictionary(std::move(dictionary_p)) {
    }

    int32_t slot = -1;
    shared_ptr<NativeStringDictionaryProgram> dictionary;
};

class NativeRowTopNProgram {
public:
    NativeRowTopNProgram(void (*destroy_p)(tqex_row_topn_state *),
                         tqex_row_topn_state *state_p,
                         vector<tqex_row_topn_column_spec> payloads_p);
    ~NativeRowTopNProgram();

    void (*destroy)(tqex_row_topn_state *);
    tqex_row_topn_state *state;
    vector<tqex_row_topn_column_spec> payloads;
    // The destructor body releases state first. These non-owning native
    // dictionary handles therefore remain valid until row_topn destroy has
    // completed, then their shared owners are released with the other members.
    vector<NativeRowTopNDictionaryBinding> dictionary_bindings;
};

struct NativeAggregateBackendRequirements {
    bool standard_aggregate = false;
    bool grouped_aggregate = false;
    bool grouped_ordered_topn = false;
    bool grouped_string_min = false;
    bool group_key = false;
    bool string_group_key = false;
    bool composite_group_key = false;
    bool bounded_composite_group_key = false;
    bool representative_payload = false;
    bool linear_aggregate = false;
    bool decimal_product_sum = false;
    bool decimal_affine_product_sum = false;
    bool filter = false;
    bool expression = false;
    bool string_filter = false;
    bool string_append_bool = false;
    bool string_distinct = false;
    bool string_dictionary = false;
    bool string_case = false;
    bool string_case_dictionary_result = false;
    bool string_transform = false;
    bool string_transform_dictionary_result = false;
    bool hash_join_batch_project = false;
    bool persistent_hash_join = false;
    bool persistent_hash_join_build_output = false;
    bool sort = false;
    bool batch_selection_export = false;
    bool dictionary_count_once = false;
    bool grouped_dictionary_distinct_once = false;
    bool grouped_topn_pipeline = false;
    bool numeric_pair_count_window = false;
    bool multi_key_count_once = false;
    bool temporal_count_once = false;
};

struct NativeDenseStringKeys {
    // Packed strings in dense-id order. SQL NULL occupies an empty byte range and is
    // distinguished from an empty VARCHAR by null_group_id.
    vector<int64_t> offsets {0};
    vector<uint8_t> bytes;
    int64_t null_group_id = -1;
};

struct NativeGroupKeyUniqueCountView {
    vector<int64_t> keys;
    vector<int64_t> counts;
    vector<uint8_t> key_validity;
};

struct NativeGroupedDistinctOnceView {
    vector<int64_t> group_keys;
    vector<uint8_t> group_key_validity;
    vector<int64_t> distinct_counts;
};

struct NativeDictionaryGroupedCountView {
    vector<int32_t> dictionary_codes;
    vector<int64_t> counts;
    vector<uint8_t> key_validity;
};

struct NativeNumericPairCountWindowView {
    vector<int64_t> key0;
    vector<int64_t> key1;
    vector<int64_t> counts;
    vector<uint8_t> key0_validity;
    vector<uint8_t> key1_validity;
};

struct NativeMultiKeyCountOnceView {
    int32_t key_count = 0;
    vector<tqex_multi_key_count_once_row> rows;
    vector<tqex_multi_key_count_once_domain> domains;
};

struct NativeTemporalCountOnceView {
    vector<int64_t> minute_buckets;
    vector<int64_t> counts;
    vector<uint8_t> key_validity;
};

struct NativeDenseCompositeComponent {
    int32_t scalar_type = 0;
    // Selected exports preserve the caller's dense-id order here.
    vector<int64_t> dense_ids;
    // Numeric components populate values + validity. VARCHAR components
    // populate offsets + bytes + validity, with offsets starting at zero.
    vector<int64_t> values;
    vector<int64_t> offsets {0};
    vector<uint8_t> bytes;
    vector<uint8_t> validity;
};

struct NativeSelectedGroupedStrings {
    // Preserves the caller's selected dense group-id order exactly.
    vector<int64_t> group_ids;
    vector<int64_t> offsets {0};
    vector<uint8_t> bytes;
    vector<uint8_t> validity;
};

struct NativeStringDictionaryDomain {
    uint64_t id = 0;
    int64_t cardinality = 0;
    int32_t semantics = TQEX_DICTIONARY_SEMANTICS_NONE;
    int32_t device_index = -2;
};

struct NativeSelectedCompositeDictionaryCodes {
    NativeStringDictionaryDomain domain;
    vector<int32_t> codes;
    vector<uint8_t> validity;
};

struct NativeStringDictionaryMetrics {
    int32_t phase = 0;
    int32_t device_index = -2;
    int64_t row_count = 0;
    int64_t category_count = 0;
    int64_t current_string_bytes = 0;
    int64_t current_live_payload_bytes = 0;
    int64_t peak_live_payload_bytes = 0;
};

struct NativeStringDictionaryAttachResult {
    // Query/batch-owned materialized INT32 codes. Cache-owned persistent
    // dictionary bytes are reported only through NativeStringDictionaryMetrics.
    int64_t materialized_payload_bytes = 0;
    int32_t string_slot = -1;
    bool cache_backed_views = false;
};

struct NativeStringDictionarySelectedValues {
    NativeStringDictionaryDomain domain;
    vector<int64_t> offsets {0};
    vector<uint8_t> bytes;
    vector<uint8_t> validity;
};

struct NativeGroupedWindowView {
    vector<tqex_grouped_window_row> rows;
    vector<tqex_multi_key_count_once_domain> key_domains;
    vector<tqex_multi_key_count_once_domain> aggregate_domains;
};

struct NativeStringTransformEvaluationResult {
    int32_t output_slot = -1;
    bool used_dictionary_lut = false;
};

struct NativeStringTransformDictionaryInfo {
    NativeStringDictionaryDomain source_domain;
    uint64_t derived_domain_id = 0;
    int64_t derived_cardinality = 0;
    int64_t derived_string_bytes = 0;
    int64_t resident_payload_bytes = 0;
    int32_t derived_semantics = TQEX_DICTIONARY_SEMANTICS_NONE;
    int32_t transform_kind = 0;
    uint32_t lineage_version = 0;
};

struct NativeStringTransformSelectedValues {
    vector<int32_t> category_codes;
    vector<int64_t> offsets {0};
    vector<uint8_t> bytes;
    vector<uint8_t> validity;
};

struct NativeStringCaseDictionaryInfo {
    NativeStringDictionaryDomain source_domain;
    uint64_t derived_domain_id = 0;
    int64_t derived_cardinality = 0;
    int64_t derived_string_bytes = 0;
    int64_t resident_payload_bytes = 0;
    int32_t derived_semantics = TQEX_DICTIONARY_SEMANTICS_NONE;
    int32_t constant_dictionary_code = -1;
    bool reused_source_domain = false;
    uint32_t lineage_version = 0;
};

struct NativeStringCaseSelectedValues {
    vector<int32_t> category_codes;
    vector<int64_t> offsets {0};
    vector<uint8_t> bytes;
    vector<uint8_t> validity;
};

// One instance is shared by every VARCHAR payload materialized for a selected
// grouped-output window. It deliberately counts packed bytes (not characters),
// so embedded NUL and multibyte UTF-8 payloads use their exact storage size.
class NativeSelectedVarcharByteBudget {
public:
    static constexpr int64_t MAX_BYTES = 64LL * 1024LL * 1024LL;

    explicit NativeSelectedVarcharByteBudget(int64_t byte_limit = MAX_BYTES);
    NativeSelectedVarcharByteBudget(const NativeSelectedVarcharByteBudget &) = delete;
    NativeSelectedVarcharByteBudget &operator=(
        const NativeSelectedVarcharByteBudget &) = delete;

    void PreflightAndReserve(int64_t byte_count, const string &payload_name);
    int64_t RemainingBytes() const;
    int64_t ReservedBytes() const;

private:
    int64_t byte_limit;
    int64_t remaining_bytes;
};

class NativeFilterProgram {
public:
    ~NativeFilterProgram();
    NativeFilterProgram(const NativeFilterProgram &) = delete;
    NativeFilterProgram &operator=(const NativeFilterProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeFilterProgram(void (*destroy_p)(tqex_filter_state *),
                        tqex_filter_state *state_p);

    void (*destroy)(tqex_filter_state *);
    tqex_filter_state *state;
};

class NativeExpressionProgram {
public:
    ~NativeExpressionProgram();
    NativeExpressionProgram(const NativeExpressionProgram &) = delete;
    NativeExpressionProgram &operator=(const NativeExpressionProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeExpressionProgram(void (*destroy_p)(tqex_expression_program *),
                            tqex_expression_program *program_p);

    void (*destroy)(tqex_expression_program *);
    tqex_expression_program *program;
};

class NativeFusedExpressionProgram {
public:
    ~NativeFusedExpressionProgram();
    NativeFusedExpressionProgram(const NativeFusedExpressionProgram &) = delete;
    NativeFusedExpressionProgram &operator=(const NativeFusedExpressionProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeFusedExpressionProgram(void (*destroy_p)(tqex_fused_expression_program *),
                                 tqex_fused_expression_program *program_p);

    void (*destroy)(tqex_fused_expression_program *);
    tqex_fused_expression_program *program;
};

class NativeGroupedAggregateProgram {
public:
    ~NativeGroupedAggregateProgram();
    NativeGroupedAggregateProgram(const NativeGroupedAggregateProgram &) = delete;
    NativeGroupedAggregateProgram &operator=(const NativeGroupedAggregateProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeGroupedAggregateProgram(void (*destroy_p)(tqex_grouped_aggregate_state *),
                                  tqex_grouped_aggregate_state *state_p,
                                  int64_t spec_count_p,
                                  vector<tqex_grouped_aggregate_spec> specs_p,
                                  int64_t max_group_count_p,
                                  int64_t active_group_count_p,
                                  int64_t allocated_group_capacity_p);

    void (*destroy)(tqex_grouped_aggregate_state *);
    tqex_grouped_aggregate_state *state;
    int64_t spec_count;
    vector<tqex_grouped_aggregate_spec> specs;
    int64_t max_group_count;
    int64_t active_group_count;
    int64_t allocated_group_capacity;
};

// Owns the opaque native pipeline state and pins its originating backend so
// the destroy function and dlopen handle outlive CUDA Graph/tensor teardown.
// Resident batches and dictionaries are deliberately not owned here; the
// future physical cache owner must release this program before those inputs.
class NativeGroupedTopNPipelineProgram {
public:
    ~NativeGroupedTopNPipelineProgram();
    NativeGroupedTopNPipelineProgram(
        const NativeGroupedTopNPipelineProgram &) = delete;
    NativeGroupedTopNPipelineProgram &operator=(
        const NativeGroupedTopNPipelineProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeGroupedTopNPipelineProgram(
        void (*destroy_p)(tqex_grouped_topn_pipeline_state *),
        tqex_grouped_topn_pipeline_state *state_p,
        shared_ptr<const NativeAggregateBackend> backend_anchor_p);

    void (*destroy)(tqex_grouped_topn_pipeline_state *);
    tqex_grouped_topn_pipeline_state *state;
    shared_ptr<const NativeAggregateBackend> backend_anchor;
};

class NativeGroupedDistinctOnceResult {
public:
    ~NativeGroupedDistinctOnceResult();
    NativeGroupedDistinctOnceResult(const NativeGroupedDistinctOnceResult &) = delete;
    NativeGroupedDistinctOnceResult &operator=(
        const NativeGroupedDistinctOnceResult &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeGroupedDistinctOnceResult(
        void (*destroy_p)(tqex_grouped_distinct_once_result *),
        tqex_grouped_distinct_once_result *result_p);

    void (*destroy)(tqex_grouped_distinct_once_result *);
    tqex_grouped_distinct_once_result *result;
};

class NativeGroupedDictionaryDistinctOnceResult {
public:
    ~NativeGroupedDictionaryDistinctOnceResult();
    NativeGroupedDictionaryDistinctOnceResult(
        const NativeGroupedDictionaryDistinctOnceResult &) = delete;
    NativeGroupedDictionaryDistinctOnceResult &operator=(
        const NativeGroupedDictionaryDistinctOnceResult &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeGroupedDictionaryDistinctOnceResult(
        void (*destroy_p)(tqex_grouped_dictionary_distinct_once_result *),
        tqex_grouped_dictionary_distinct_once_result *result_p,
        int64_t output_capacity_p);

    void (*destroy)(tqex_grouped_dictionary_distinct_once_result *);
    tqex_grouped_dictionary_distinct_once_result *result;
    int64_t output_capacity;
};

class NativeGroupedStringMinProgram {
public:
    ~NativeGroupedStringMinProgram();
    NativeGroupedStringMinProgram(const NativeGroupedStringMinProgram &) = delete;
    NativeGroupedStringMinProgram &operator=(const NativeGroupedStringMinProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeGroupedStringMinProgram(
        void (*destroy_p)(tqex_grouped_string_min_state *),
        tqex_grouped_string_min_state *state_p, int64_t max_group_count_p);

    void (*destroy)(tqex_grouped_string_min_state *);
    tqex_grouped_string_min_state *state;
    int64_t max_group_count;
    int64_t active_group_count = 0;
};

class NativeGroupKeyProgram {
public:
    ~NativeGroupKeyProgram();
    NativeGroupKeyProgram(const NativeGroupKeyProgram &) = delete;
    NativeGroupKeyProgram &operator=(const NativeGroupKeyProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeGroupKeyProgram(void (*destroy_p)(tqex_group_key_state *),
                          tqex_group_key_state *state_p);

    void (*destroy)(tqex_group_key_state *);
    tqex_group_key_state *state;
};

class NativeGroupKeyUniqueCountProgram {
public:
    ~NativeGroupKeyUniqueCountProgram();
    NativeGroupKeyUniqueCountProgram(
        const NativeGroupKeyUniqueCountProgram &) = delete;
    NativeGroupKeyUniqueCountProgram &operator=(
        const NativeGroupKeyUniqueCountProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeGroupKeyUniqueCountProgram(
        void (*destroy_p)(tqex_group_key_unique_count_result *),
        tqex_group_key_unique_count_result *result_p);

    void (*destroy)(tqex_group_key_unique_count_result *);
    tqex_group_key_unique_count_result *result;
};

class NativeCompositeGroupKeyProgram {
public:
    ~NativeCompositeGroupKeyProgram();
    NativeCompositeGroupKeyProgram(const NativeCompositeGroupKeyProgram &) = delete;
    NativeCompositeGroupKeyProgram &operator=(const NativeCompositeGroupKeyProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeCompositeGroupKeyProgram(void (*destroy_p)(tqex_composite_group_key_state *),
                                   tqex_composite_group_key_state *state_p,
                                   vector<int32_t> scalar_types_p);

    void (*destroy)(tqex_composite_group_key_state *);
    tqex_composite_group_key_state *state;
    vector<int32_t> scalar_types;
};

class NativeRepresentativePayloadProgram {
public:
    ~NativeRepresentativePayloadProgram();
    NativeRepresentativePayloadProgram(
        const NativeRepresentativePayloadProgram &) = delete;
    NativeRepresentativePayloadProgram &operator=(
        const NativeRepresentativePayloadProgram &) = delete;

    tqex_representative_payload_state *State() const;

private:
    friend class NativeAggregateBackend;
    NativeRepresentativePayloadProgram(
        void (*destroy_p)(tqex_representative_payload_state *),
        tqex_representative_payload_state *state_p,
        vector<int32_t> scalar_types_p);

    void (*destroy)(tqex_representative_payload_state *);
    tqex_representative_payload_state *state;
    vector<int32_t> scalar_types;
};

class NativeDecimalProductSumProgram {
public:
    ~NativeDecimalProductSumProgram();
    NativeDecimalProductSumProgram(const NativeDecimalProductSumProgram &) = delete;
    NativeDecimalProductSumProgram &operator=(const NativeDecimalProductSumProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeDecimalProductSumProgram(void (*destroy_p)(tqex_decimal_product_sum_state *),
                                   tqex_decimal_product_sum_state *state_p);

    void (*destroy)(tqex_decimal_product_sum_state *);
    tqex_decimal_product_sum_state *state;
};

class NativeDecimalAffineProductSumProgram {
public:
    ~NativeDecimalAffineProductSumProgram();
    NativeDecimalAffineProductSumProgram(const NativeDecimalAffineProductSumProgram &) = delete;
    NativeDecimalAffineProductSumProgram &operator=(const NativeDecimalAffineProductSumProgram &) =
        delete;

private:
    friend class NativeAggregateBackend;
    NativeDecimalAffineProductSumProgram(
        void (*destroy_p)(tqex_decimal_affine_product_sum_state *),
        tqex_decimal_affine_product_sum_state *state_p);

    void (*destroy)(tqex_decimal_affine_product_sum_state *);
    tqex_decimal_affine_product_sum_state *state;
};

class NativeLinearAggregateProgram {
public:
    ~NativeLinearAggregateProgram();
    NativeLinearAggregateProgram(const NativeLinearAggregateProgram &) = delete;
    NativeLinearAggregateProgram &operator=(const NativeLinearAggregateProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeLinearAggregateProgram(void (*destroy_p)(tqex_linear_aggregate_state *),
                                 tqex_linear_aggregate_state *state_p);

    void (*destroy)(tqex_linear_aggregate_state *);
    tqex_linear_aggregate_state *state;
};

class NativeStringProgram {
public:
    ~NativeStringProgram();
    NativeStringProgram(const NativeStringProgram &) = delete;
    NativeStringProgram &operator=(const NativeStringProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeStringProgram(void (*destroy_p)(tqex_string_state *), tqex_string_state *state_p);
    void (*destroy)(tqex_string_state *);
    tqex_string_state *state;
};

class NativeStringTransformProgram {
public:
    ~NativeStringTransformProgram();
    NativeStringTransformProgram(const NativeStringTransformProgram &) = delete;
    NativeStringTransformProgram &operator=(const NativeStringTransformProgram &) = delete;

    int32_t Kind() const;
    int32_t OutputScalarType() const;

private:
    friend class NativeAggregateBackend;
    NativeStringTransformProgram(
        void (*destroy_p)(tqex_string_transform_state *),
        tqex_string_transform_state *state_p, int32_t kind_p,
        int32_t output_scalar_type_p, int32_t device_index_p);

    void (*destroy)(tqex_string_transform_state *);
    tqex_string_transform_state *state;
    int32_t kind;
    int32_t output_scalar_type;
    int32_t device_index;
};

class NativeStringTransformDictionaryResult {
public:
    ~NativeStringTransformDictionaryResult();
    NativeStringTransformDictionaryResult(
        const NativeStringTransformDictionaryResult &) = delete;
    NativeStringTransformDictionaryResult &operator=(
        const NativeStringTransformDictionaryResult &) = delete;

    const NativeStringTransformDictionaryInfo &Info() const;

private:
    friend class NativeAggregateBackend;
    NativeStringTransformDictionaryResult(
        void (*destroy_p)(tqex_string_transform_dictionary_result *),
        tqex_string_transform_dictionary_result *result_p,
        NativeStringTransformDictionaryInfo info_p,
        shared_ptr<const NativeAggregateBackend> backend_anchor_p,
        shared_ptr<NativeStringDictionaryProgram> source_dictionary_p);

    void (*destroy)(tqex_string_transform_dictionary_result *);
    tqex_string_transform_dictionary_result *result;
    NativeStringTransformDictionaryInfo info;
    // Declaration order is intentional: after the destructor body releases
    // result, reverse member destruction releases the dictionary before the
    // backend module anchor that owns its destroy function.
    shared_ptr<const NativeAggregateBackend> backend_anchor;
    shared_ptr<NativeStringDictionaryProgram> source_dictionary;
};

class NativeStringCaseDictionaryResult {
public:
    ~NativeStringCaseDictionaryResult();
    NativeStringCaseDictionaryResult(
        const NativeStringCaseDictionaryResult &) = delete;
    NativeStringCaseDictionaryResult &operator=(
        const NativeStringCaseDictionaryResult &) = delete;

    const NativeStringCaseDictionaryInfo &Info() const;

private:
    friend class NativeAggregateBackend;
    NativeStringCaseDictionaryResult(
        void (*destroy_p)(tqex_string_case_dictionary_result *),
        tqex_string_case_dictionary_result *result_p,
        NativeStringCaseDictionaryInfo info_p,
        shared_ptr<const NativeAggregateBackend> backend_anchor_p,
        shared_ptr<NativeStringDictionaryProgram> source_dictionary_p);

    void (*destroy)(tqex_string_case_dictionary_result *);
    tqex_string_case_dictionary_result *result;
    NativeStringCaseDictionaryInfo info;
    // The destructor body destroys result first. Reverse member destruction
    // then releases its source dictionary before the module anchor owning both
    // native destroy callbacks.
    shared_ptr<const NativeAggregateBackend> backend_anchor;
    shared_ptr<NativeStringDictionaryProgram> source_dictionary;
};

class NativeStringCaseProgram {
public:
    ~NativeStringCaseProgram();
    NativeStringCaseProgram(const NativeStringCaseProgram &) = delete;
    NativeStringCaseProgram &operator=(const NativeStringCaseProgram &) = delete;
    int32_t DeviceIndex() const { return device_index; }

private:
    friend class NativeAggregateBackend;
    NativeStringCaseProgram(void (*destroy_p)(tqex_string_case_state *),
                            tqex_string_case_state *state_p,
                            int32_t device_index_p);

    void (*destroy)(tqex_string_case_state *);
    tqex_string_case_state *state;
    int32_t device_index;
};

class NativeStringDistinctProgram {
public:
    ~NativeStringDistinctProgram();
    NativeStringDistinctProgram(const NativeStringDistinctProgram &) = delete;
    NativeStringDistinctProgram &operator=(const NativeStringDistinctProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeStringDistinctProgram(void (*destroy_p)(tqex_string_distinct_state *),
                                tqex_string_distinct_state *state_p);

    void (*destroy)(tqex_string_distinct_state *);
    tqex_string_distinct_state *state;
};

class NativeStringDictionaryProgram {
public:
    ~NativeStringDictionaryProgram();
    NativeStringDictionaryProgram(const NativeStringDictionaryProgram &) = delete;
    NativeStringDictionaryProgram &operator=(
        const NativeStringDictionaryProgram &) = delete;

private:
    friend class NativeAggregateBackend;
    NativeStringDictionaryProgram(
        void (*destroy_p)(tqex_string_dictionary_state *),
        tqex_string_dictionary_state *state_p);

    void (*destroy)(tqex_string_dictionary_state *);
    tqex_string_dictionary_state *state;
};

struct NativePersistentHashJoinProbeResult {
    // Caller owns this resident batch and must destroy it with DestroyBatch(...).
    tqex_batch_state *batch = nullptr;
    tqex_hash_join_result counters {};
};

struct NativePersistentHashJoinMatchedBuildWindow {
    // Caller owns this resident batch and must destroy it with DestroyBatch(...).
    tqex_batch_state *batch = nullptr;
    int64_t matched_build_total = 0;
    int64_t window_row_count = 0;
    int64_t next_window_offset = 0;
};

class NativePersistentHashJoinProgram {
public:
    ~NativePersistentHashJoinProgram();
    NativePersistentHashJoinProgram(const NativePersistentHashJoinProgram &) = delete;
    NativePersistentHashJoinProgram &operator=(const NativePersistentHashJoinProgram &) = delete;

    int32_t JoinKind() const;
    bool ProbeIsLeft() const;
    bool IncludeRowIds() const;

private:
    friend class NativeAggregateBackend;
    NativePersistentHashJoinProgram(
        void (*destroy_p)(tqex_hash_join_state *), tqex_hash_join_state *state_p,
        vector<int32_t> key_scalar_types_p, int32_t join_kind_p,
        bool probe_is_left_p, bool include_row_ids_p, int32_t device_index_p);

    void (*destroy)(tqex_hash_join_state *);
    tqex_hash_join_state *state;
    vector<int32_t> key_scalar_types;
    int32_t join_kind;
    bool probe_is_left;
    bool include_row_ids;
    int32_t device_index;
    int64_t build_payload_count = -1;
    bool build_finalized = false;
    bool build_matches_finalized = false;
};

class NativeSmallGroupedWindowProgram;
class NativeNumericOrderRankProgram;

class NativeAggregateBackend
    : public enable_shared_from_this<NativeAggregateBackend> {
public:
    ~NativeAggregateBackend();

    NativeAggregateBackend(const NativeAggregateBackend &) = delete;
    NativeAggregateBackend &operator=(const NativeAggregateBackend &) = delete;

    static shared_ptr<NativeAggregateBackend> Open(int32_t device_index, string &error);
    static shared_ptr<NativeAggregateBackend> Open(
        int32_t device_index, const NativeAggregateBackendRequirements &requirements,
        string &error, std::shared_future<void> *query_check = nullptr, const string &only_path = {});
    enum class FastScanKind {
        TEXT_DISTINCT,
        TEXT_MIN,
        COMPACT_COUNT,
        HOST_WINDOW,
        FIXED_REDUCE,
        DISTINCT_I64,
        PAIR_HEAVY,
        INT_DISTINCT,
        NUMERIC_COUNT,
        LENGTH_AVG,
        STRING_DISTINCT,
        STRING_KEY_AGG,
        STRING_CONTAINS,
        SMALL_GROUPED_AGG
    };
    static shared_ptr<NativeAggregateBackend> OpenFastScan(
        const NativeAggregateBackendRequirements &requirements, FastScanKind kind,
        std::shared_future<void> &ready, std::shared_future<shared_ptr<NativeAggregateBackend>> &full);

    // Run the ROCm fast-library device probe once so that HIP context and
    // kernel-module setup happen during extension load rather than inside
    // the first query. Returns false when no fast backend is installed.
    static bool WarmFastScan(int32_t device_index, string &error);

    // Process-wide single-instance GPU column store API backed by libtqex_rocm_fast.so
    // (reuses WarmFastScan's persistent handle to avoid RTLD_LOCAL split-brain).
    static const tqex_gpu_store::GpuColumnStoreAPI *FastGpuColumnStoreAPI();

    tqex_aggregate_state *Create(const vector<tqex_aggregate_spec> &specs) const;
    void Update(tqex_aggregate_state *state, int32_t input_index, const void *data,
                idx_t count, const uint8_t *validity) const;
    void UpdateManyFromBatch(
        tqex_aggregate_state *state, const tqex_batch_state *batch,
        const vector<tqex_aggregate_batch_input> &bindings) const;
    tqex_batch_state *CreateBatch(idx_t row_count) const;
    int32_t AddBatchColumn(tqex_batch_state *batch, const void *data, int32_t scalar_type,
                           const uint8_t *validity) const;
    int32_t AppendBatchScalar(tqex_batch_state *batch,
                              const tqex_batch_scalar_value &value) const;
    shared_ptr<NativeGroupedDistinctOnceResult> CreateGroupedDistinctOnce(
        const tqex_batch_state *batch, int32_t group_key_slot,
        int32_t distinct_value_slot, int64_t max_input_rows) const;
    int64_t GroupCount(const NativeGroupedDistinctOnceResult &result) const;
    NativeGroupedDistinctOnceView ExportCountOrdered(
        const NativeGroupedDistinctOnceResult &result, bool descending,
        bool nulls_first, int64_t limit, int64_t offset) const;
    NativeDictionaryGroupedCountView ExportDictionaryCountOnceOrderedWindow(
        const tqex_batch_state *batch, int32_t string_slot, bool descending,
        bool nulls_first, int64_t limit, int64_t offset) const;
    NativeNumericPairCountWindowView ExportNumericPairCountWindow(
        const tqex_batch_state *batch,
        const tqex_numeric_pair_count_window_spec &spec) const;
    bool SupportsMultiKeyCountOnce() const;
    bool SupportsGroupedWindow() const;
    shared_ptr<NativeSmallGroupedWindowProgram> TryCreateSmallGroupedWindow(
        const tqex_multi_key_count_once_spec &grouping,
        const vector<tqex_grouped_window_aggregate> &aggregates, int32_t order_aggregate,
        int32_t capacity, bool use_graph, int64_t budget, string &error);
    NativeGroupedWindowView ExportGroupedWindow(
        const tqex_batch_state *batch, const tqex_multi_key_count_once_spec &grouping,
        const vector<tqex_grouped_window_aggregate> &aggregates, int32_t order_aggregate) const;
    bool SupportsMultiKeyCountDistinctOnce() const;
    bool TryEstimateNumericOrderRank(
        int64_t row_count, int32_t scalar_type, int64_t &owned_bytes,
        int64_t &build_estimated_bytes, string &error) const;
    shared_ptr<NativeNumericOrderRankProgram> TryCreateNumericOrderRank(
        const tqex_batch_state *batch, int32_t source_slot, int64_t owned_budget,
        int64_t build_estimated_budget, string &error);
    NativeMultiKeyCountOnceView ExportMultiKeyCountOnce(
        const tqex_batch_state *batch,
        const tqex_multi_key_count_once_spec &spec,
        const tqex_multi_key_count_once_key *distinct_value = nullptr,
        const vector<shared_ptr<NativeNumericOrderRankProgram>> *numeric_ranks = nullptr,
        bool unordered = false,
        const vector<shared_ptr<NativeExactCodeDomain>> *code_domains = nullptr) const;
    NativeTemporalCountOnceView ExportTemporalCountOnceMinuteOrderedWindow(
        const tqex_batch_state *batch, int32_t timestamp_slot,
        bool descending, bool nulls_first, int64_t limit,
        int64_t offset) const;
    shared_ptr<NativeGroupedDictionaryDistinctOnceResult>
    CreateGroupedDictionaryDistinctOnce(
        const tqex_batch_state *batch, int32_t group_string_slot,
        int32_t distinct_value_slot, int64_t max_input_rows,
        bool descending, bool nulls_first, int64_t limit,
        int64_t offset) const;
    int64_t GroupedDictionaryDistinctOnceRowCount(
        const NativeGroupedDictionaryDistinctOnceResult &result) const;
    NativeDictionaryGroupedCountView ExportGroupedDictionaryDistinctOnce(
        const NativeGroupedDictionaryDistinctOnceResult &result) const;
    shared_ptr<NativeGroupKeyUniqueCountProgram> CreateGroupKeyUniqueCount(
        const tqex_batch_state *batch, int32_t key_slot) const;
    shared_ptr<NativeGroupKeyUniqueCountProgram>
    CreateGroupKeyUniqueCountProvenZeroBasedDomain(
        const tqex_batch_state *batch, int32_t key_slot,
        int64_t maximum_value) const;
    int64_t GroupKeyUniqueCountValidGroupCount(
        const NativeGroupKeyUniqueCountProgram &program) const;
    bool GroupKeyUniqueCountHasNull(
        const NativeGroupKeyUniqueCountProgram &program) const;
    int64_t GroupKeyUniqueCountNullCount(
        const NativeGroupKeyUniqueCountProgram &program) const;
    NativeGroupKeyUniqueCountView ExportGroupKeyUniqueCount(
        const NativeGroupKeyUniqueCountProgram &program, int64_t start_index,
        int64_t output_capacity) const;
    NativeGroupKeyUniqueCountView ExportOrderedGroupKeyUniqueCount(
        const NativeGroupKeyUniqueCountProgram &program, bool descending,
        bool nulls_first, int64_t limit, int64_t offset) const;
    shared_ptr<NativeGroupKeyProgram> CreateGroupKey(int32_t scalar_type) const;
    shared_ptr<NativeGroupKeyProgram> CreateGroupKeyBounded(
        int32_t scalar_type, int64_t max_groups, int64_t max_string_bytes,
        int64_t max_live_payload_bytes) const;
    int32_t EncodeGroupKeyBatch(const NativeGroupKeyProgram &program, tqex_batch_state *batch,
                                int32_t key_slot) const;
    int32_t LookupGroupKeyBatch(const NativeGroupKeyProgram &program,
                                tqex_batch_state *batch,
                                int32_t key_slot) const;
    int64_t ActiveGroupCount(const NativeGroupKeyProgram &program) const;
    int64_t NullGroupId(const NativeGroupKeyProgram &program) const;
    int64_t GroupKeyCurrentPayloadBytes(
        const NativeGroupKeyProgram &program) const;
    int64_t GroupKeyPeakPayloadBytes(
        const NativeGroupKeyProgram &program) const;
    vector<int64_t> SelectGroupKeyTopN(const NativeGroupKeyProgram &program,
                                       bool descending, bool nulls_first,
                                       int64_t limit, int64_t offset) const;
    vector<int64_t> ExportDenseKeys(const NativeGroupKeyProgram &program, int64_t start_index,
                                    int64_t keys_out_capacity) const;
    NativeDenseStringKeys ExportDenseStringKeys(const NativeGroupKeyProgram &program,
                                                 int64_t start_index,
                                                 int64_t key_count) const;
    shared_ptr<NativeCompositeGroupKeyProgram> CreateCompositeGroupKey(
        const vector<int32_t> &scalar_types) const;
    bool SupportsCompositeGroupKeyPackedMixed() const;
    shared_ptr<NativeCompositeGroupKeyProgram>
    CreateCompositeGroupKeyPackedMixed(
        const vector<int32_t> &scalar_types,
        const vector<tqex_composite_group_key_component_domain> &domains) const;
    shared_ptr<NativeCompositeGroupKeyProgram> CreateCompositeGroupKeyBounded(
        const vector<int32_t> &scalar_types, int64_t max_groups,
        int64_t max_string_bytes, int64_t max_live_payload_bytes) const;
    int32_t EncodeCompositeGroupKeyBatch(const NativeCompositeGroupKeyProgram &program,
                                         tqex_batch_state *batch,
                                         const vector<int32_t> &key_slots) const;
    int32_t LookupCompositeGroupKeyBatch(
        const NativeCompositeGroupKeyProgram &program,
        tqex_batch_state *batch, const vector<int32_t> &key_slots) const;
    int64_t ActiveGroupCount(const NativeCompositeGroupKeyProgram &program) const;
    int64_t CompositeGroupKeyCurrentStringBytes(
        const NativeCompositeGroupKeyProgram &program) const;
    int64_t CompositeGroupKeyCurrentPayloadBytes(
        const NativeCompositeGroupKeyProgram &program) const;
    int64_t CompositeGroupKeyPeakPayloadBytes(
        const NativeCompositeGroupKeyProgram &program) const;
    NativeDenseCompositeComponent ExportDenseCompositeComponent(
        const NativeCompositeGroupKeyProgram &program, int32_t component_index,
        int64_t start_index, int64_t key_count) const;
    NativeDenseCompositeComponent ExportDenseCompositeStringComponent(
        const NativeCompositeGroupKeyProgram &program, int32_t component_index,
        int64_t start_index, int64_t key_count) const;
    NativeDenseCompositeComponent ExportSelectedDenseCompositeComponent(
        const NativeCompositeGroupKeyProgram &program, int32_t component_index,
        const vector<int64_t> &selected_dense_ids) const;
    NativeDenseCompositeComponent ExportSelectedDenseCompositeComponent(
        const NativeCompositeGroupKeyProgram &program, int32_t component_index,
        const vector<int64_t> &selected_dense_ids,
        NativeSelectedVarcharByteBudget &varchar_budget) const;
    bool SupportsCompositeDictionaryCodeExport() const;
    NativeSelectedCompositeDictionaryCodes
    ExportSelectedDenseCompositeDictionaryCodes(
        const NativeCompositeGroupKeyProgram &program,
        int32_t component_index,
        const vector<int64_t> &selected_dense_ids) const;
    shared_ptr<NativeRepresentativePayloadProgram> CreateRepresentativePayload(
        const vector<int32_t> &scalar_types, int32_t validation_mode,
        int64_t max_groups, int64_t max_string_bytes,
        int64_t max_live_payload_bytes) const;
    void CaptureRepresentativePayload(
        const NativeRepresentativePayloadProgram &program,
        const tqex_batch_state *batch, int32_t group_id_slot,
        const vector<int32_t> &payload_slots, int64_t active_group_count,
        int64_t max_call_live_payload_bytes) const;
    void FinalizeRepresentativePayloadValidation(
        const NativeRepresentativePayloadProgram &program) const;
    int64_t RepresentativePayloadActiveGroupCount(
        const NativeRepresentativePayloadProgram &program) const;
    int64_t RepresentativePayloadCurrentStringBytes(
        const NativeRepresentativePayloadProgram &program) const;
    int64_t RepresentativePayloadCurrentLivePayloadBytes(
        const NativeRepresentativePayloadProgram &program) const;
    int64_t RepresentativePayloadPeakLivePayloadBytes(
        const NativeRepresentativePayloadProgram &program) const;
    NativeDenseCompositeComponent ExportDenseRepresentativePayloadComponent(
        const NativeRepresentativePayloadProgram &program,
        int32_t component_index, int64_t start_index,
        int64_t group_count) const;
    NativeDenseCompositeComponent
    ExportDenseRepresentativePayloadStringComponent(
        const NativeRepresentativePayloadProgram &program,
        int32_t component_index, int64_t start_index,
        int64_t group_count) const;
    NativeDenseCompositeComponent ExportSelectedRepresentativePayloadComponent(
        const NativeRepresentativePayloadProgram &program,
        int32_t component_index,
        const vector<int64_t> &selected_dense_ids) const;
    NativeDenseCompositeComponent ExportSelectedRepresentativePayloadComponent(
        const NativeRepresentativePayloadProgram &program,
        int32_t component_index,
        const vector<int64_t> &selected_dense_ids,
        NativeSelectedVarcharByteBudget &varchar_budget) const;
    vector<NativeDenseCompositeComponent>
    ExportSelectedRepresentativePayloadComponents(
        const NativeRepresentativePayloadProgram &program,
        const vector<int64_t> &selected_dense_ids,
        NativeSelectedVarcharByteBudget &varchar_budget,
        int64_t max_call_live_payload_bytes) const;
    shared_ptr<NativeGroupedAggregateProgram> CreateGroupedAggregate(
        const vector<tqex_grouped_aggregate_spec> &specs, int64_t group_count,
        int32_t group_id_scalar_type) const;
    shared_ptr<NativeGroupedAggregateProgram> CreateGroupedBounded(
        const vector<tqex_grouped_aggregate_spec> &specs,
        int64_t initial_group_capacity, int64_t max_group_count,
        int32_t group_id_scalar_type) const;
    void ReserveGroupedAggregate(NativeGroupedAggregateProgram &program,
                                 int64_t active_group_count) const;
    int64_t AllocatedGroupedAggregateCapacity(
        const NativeGroupedAggregateProgram &program) const;
    void UpdateGroupedFromBatch(NativeGroupedAggregateProgram &program,
                                int32_t input_index, const tqex_batch_state *batch,
                                int32_t group_id_slot, int32_t data_slot) const;
    void UpdateGroupedManyFromBatch(
        NativeGroupedAggregateProgram &program, const tqex_batch_state *batch,
        int32_t group_id_slot,
        const vector<tqex_grouped_aggregate_batch_input> &inputs) const;
    int32_t GatherGroupedFromBatch(
        const NativeGroupedAggregateProgram &program,
        int32_t aggregate_index, tqex_batch_state *batch,
        int32_t group_id_slot) const;
    int32_t GatherGroupedSumGreaterThanFromBatch(
        const NativeGroupedAggregateProgram &program,
        int32_t aggregate_index, uint64_t constant_lower,
        int64_t constant_upper, tqex_batch_state *batch,
        int32_t group_id_slot) const;
    int32_t GatherGroupedProbeScaledGreaterThanSumFromBatch(
        const NativeGroupedAggregateProgram &program,
        int32_t aggregate_index, uint64_t probe_multiplier,
        uint64_t sum_multiplier, tqex_batch_state *batch,
        int32_t group_id_slot, int32_t probe_slot) const;
    vector<tqex_grouped_aggregate_result> FinalizeGrouped(
        const NativeGroupedAggregateProgram &program, idx_t result_count) const;
    vector<int64_t> SelectGroupedTopN(const NativeGroupedAggregateProgram &program,
                                      int32_t aggregate_index, bool descending,
                                      bool nulls_first, int64_t active_group_count,
                                      int64_t limit, int64_t offset) const;
    int64_t EstimateGroupedOrderedTopNWorkspace(
        const NativeGroupedAggregateProgram &program,
        const vector<tqex_grouped_order_key_spec> &keys,
        int64_t active_group_count, int64_t limit, int64_t offset) const;
    vector<int64_t> SelectGroupedOrderedTopN(
        const NativeGroupedAggregateProgram &program,
        const vector<tqex_grouped_order_key_spec> &keys,
        int64_t active_group_count, int64_t limit, int64_t offset,
        int64_t max_workspace_payload_bytes) const;
    vector<int64_t> SelectGroupedFilteredTopN(
        const NativeGroupedAggregateProgram &program,
        int32_t having_count_aggregate_index,
        int32_t order_avg_aggregate_index, bool descending, bool nulls_first,
        int64_t having_count_greater_than, int64_t active_group_count,
        int64_t limit, int64_t offset) const;
    vector<tqex_grouped_aggregate_result> FinalizeGroupedSelected(
        const NativeGroupedAggregateProgram &program,
        const vector<int64_t> &group_ids) const;
    shared_ptr<NativeGroupedTopNPipelineProgram> CreateGroupedTopNPipeline(
        const tqex_grouped_topn_pipeline_spec &spec) const;
    void PrepareGroupedTopNPipeline(
        const NativeGroupedTopNPipelineProgram &program,
        const tqex_batch_state *batch) const;
    void CaptureGroupedTopNPipeline(
        const NativeGroupedTopNPipelineProgram &program) const;
    void ReplayGroupedTopNPipeline(
        const NativeGroupedTopNPipelineProgram &program) const;
    vector<tqex_grouped_topn_pipeline_row> ExportGroupedTopNPipeline(
        const NativeGroupedTopNPipelineProgram &program) const;
    tqex_grouped_topn_pipeline_metrics GroupedTopNPipelineMetrics(
        const NativeGroupedTopNPipelineProgram &program) const;
    shared_ptr<NativeGroupedTopNV2Program> TryCreateGroupedTopNV2(
        const tqex_grouped_topn_v2_spec &spec, const tqex_batch_state *batch,
        uint64_t snapshot_id, bool use_graph, string &error);
    vector<tqex_grouped_topn_v2_row> ExecuteGroupedTopNV2(
        const NativeGroupedTopNV2Program &program, const tqex_batch_state *batch,
        uint64_t snapshot_id) const;
    tqex_grouped_topn_v2_metrics GroupedTopNV2Metrics(
        const NativeGroupedTopNV2Program &program) const;
    shared_ptr<NativePreparedCountWindowProgram> TryCreatePreparedCountWindow(
        const tqex_prepared_count_window_spec &spec, const tqex_batch_state *batch,
        uint64_t snapshot_id, bool use_graph, string &error);
    vector<tqex_prepared_count_window_row> ExecutePreparedCountWindow(
        const NativePreparedCountWindowProgram &program, const tqex_batch_state *batch,
        uint64_t snapshot_id) const;
    tqex_prepared_count_window_metrics PreparedCountWindowMetrics(
        const NativePreparedCountWindowProgram &program) const;
    shared_ptr<NativePreparedUngroupedAggregateProgram> TryCreatePreparedUngroupedAggregate(
        const vector<tqex_prepared_ungrouped_aggregate_spec> &, const tqex_batch_state *, uint64_t snapshot,
        int64_t max_rows, int64_t budget, int32_t selection_mode, string &error);
    vector<tqex_aggregate_result> ExecutePreparedUngroupedAggregate(
        const NativePreparedUngroupedAggregateProgram &, const tqex_batch_state *, uint64_t snapshot) const;
    tqex_prepared_ungrouped_aggregate_metrics PreparedUngroupedAggregateMetrics(
        const NativePreparedUngroupedAggregateProgram &) const;
    shared_ptr<NativePreparedUngroupedAggregateProgram> TryCreatePreparedUngroupedAggregateV2(
        const vector<tqex_prepared_ungrouped_aggregate_spec_v2> &, const tqex_batch_state *, uint64_t snapshot,
        int64_t max_rows, int64_t budget, int32_t selection_mode, string &error);
    tqex_prepared_ungrouped_aggregate_sum_metrics PreparedUngroupedAggregateSumMetrics(
        const NativePreparedUngroupedAggregateProgram &) const;
    // CASE metadata must be the category-cache alias owner returned by
    // TryGetCachedStringCaseCategoryPayload, retaining its registry pin/lease.
    shared_ptr<NativePreparedMultiCountWindowProgram> TryCreatePreparedMultiCountWindow(
        const tqex_prepared_multi_count_window_spec &, const tqex_batch_state *, uint64_t snapshot_id,
        string &error, const vector<int32_t> *key_transforms = nullptr,
        const tqex_prepared_multi_count_case_key_spec *case_spec = nullptr,
        shared_ptr<NativeStringCaseDictionaryResult> category_payload = nullptr);
    vector<tqex_multi_key_count_once_row> ExecutePreparedMultiCountWindow(
        const NativePreparedMultiCountWindowProgram &, const tqex_batch_state *, uint64_t snapshot_id) const;
    tqex_prepared_multi_count_window_metrics PreparedMultiCountWindowMetrics(
        const NativePreparedMultiCountWindowProgram &) const;
    shared_ptr<NativePreparedMultiDistinctWindowProgram> TryCreatePreparedMultiDistinctWindow(
        const tqex_prepared_multi_distinct_window_spec &, const tqex_batch_state *,
        uint64_t snapshot_id, string &error);
    // count is COUNT DISTINCT; activity is independently validated, so active
    // groups with count zero are retained in the returned rows.
    vector<tqex_multi_key_count_once_row> ExecutePreparedMultiDistinctWindow(
        const NativePreparedMultiDistinctWindowProgram &, const tqex_batch_state *, uint64_t snapshot_id) const;
    tqex_prepared_multi_distinct_window_metrics PreparedMultiDistinctWindowMetrics(
        const NativePreparedMultiDistinctWindowProgram &) const;
    shared_ptr<NativePreparedAvgWindowProgram> TryCreatePreparedAvgWindow(
        const tqex_prepared_avg_window_spec &, const tqex_batch_state *,
        shared_ptr<NativeStringDictionaryProgram> source_dictionary, uint64_t snapshot_id, string &error);
    vector<tqex_prepared_avg_window_row> ExecutePreparedAvgWindow(
        const NativePreparedAvgWindowProgram &, const tqex_batch_state *, uint64_t snapshot_id) const;
    tqex_prepared_avg_window_metrics PreparedAvgWindowMetrics(const NativePreparedAvgWindowProgram &) const;
    shared_ptr<NativePreparedTemporalCountWindowProgram> TryCreatePreparedTemporalCountWindow(
        const tqex_prepared_temporal_count_window_spec &spec, const tqex_batch_state *batch,
        uint64_t snapshot_id, string &error);
    vector<tqex_prepared_temporal_count_window_row> ExecutePreparedTemporalCountWindow(
        const NativePreparedTemporalCountWindowProgram &program, const tqex_batch_state *batch,
        uint64_t snapshot_id) const;
    tqex_prepared_temporal_count_window_metrics PreparedTemporalCountWindowMetrics(
        const NativePreparedTemporalCountWindowProgram &program) const;
    shared_ptr<NativeRowTopNPipelineProgram> TryCreateRowTopNPipeline(
        const tqex_row_topn_pipeline_spec &spec, const tqex_batch_state *batch,
        const vector<shared_ptr<NativeNumericOrderRankProgram>> &numeric_ranks,
        uint64_t snapshot_id, string &error);
    vector<tqex_row_topn_pipeline_row> ExecuteRowTopNPipeline(
        const NativeRowTopNPipelineProgram &program, const tqex_batch_state *batch,
        uint64_t snapshot_id, tqex_dictionary_domain &payload_domain) const;
    tqex_row_topn_pipeline_metrics RowTopNPipelineMetrics(
        const NativeRowTopNPipelineProgram &program) const;
    shared_ptr<NativeGroupedStringMinProgram> CreateGroupedStringMin(
        int64_t max_group_count, int64_t initial_active_group_count = 0) const;
    void ReserveGroupedStringMin(NativeGroupedStringMinProgram &program,
                                 int64_t active_group_count) const;
    bool SupportsGroupedStringMinDictionary() const;
    void UpdateGroupedStringMinFromBatch(
        const NativeGroupedStringMinProgram &program,
        const tqex_batch_state *batch, int32_t group_id_slot,
        int32_t string_slot,
        const NativeStringDictionaryProgram *dictionary = nullptr) const;
    NativeSelectedGroupedStrings FinalizeGroupedStringMinSelected(
        const NativeGroupedStringMinProgram &program,
        const vector<int64_t> &group_ids) const;
    NativeSelectedGroupedStrings FinalizeGroupedStringMinSelected(
        const NativeGroupedStringMinProgram &program,
        const vector<int64_t> &group_ids,
        NativeSelectedVarcharByteBudget &varchar_budget) const;
    shared_ptr<NativeLinearAggregateProgram> CreateLinearAggregate(
        const vector<tqex_linear_aggregate_spec> &specs, int32_t scalar_type) const;
    shared_ptr<NativeLinearAggregateProgram> CreateFilteredLinearAggregate(
        const vector<tqex_linear_aggregate_spec> &specs, int32_t scalar_type,
        int32_t compare_kind, int64_t filter_int64_value,
        double filter_double_value) const;
    void UpdateLinearFromBatch(const NativeLinearAggregateProgram &program,
                               const tqex_batch_state *batch, int32_t column_slot) const;
    void UpdateFilteredLinearFromBatch(const NativeLinearAggregateProgram &program,
                                       const tqex_batch_state *batch,
                                       int32_t column_slot) const;
    vector<tqex_linear_aggregate_result> FinalizeLinear(
        const NativeLinearAggregateProgram &program, idx_t result_count) const;
    shared_ptr<NativeDecimalAffineProductSumProgram> CreateDecimalAffineProductSum(
        const tqex_decimal_affine_product_sum_spec &spec) const;
    void UpdateDecimalAffineProductSumFromBatch(const NativeDecimalAffineProductSumProgram &program,
                                                const tqex_batch_state *batch, int32_t lhs_slot,
                                                int32_t rhs_slot,
                                                int32_t predicate_bool_slot) const;
    tqex_decimal_affine_product_sum_result FinalizeDecimalAffineProductSum(
        const NativeDecimalAffineProductSumProgram &program) const;
    shared_ptr<NativeDecimalProductSumProgram> CreateDecimalProductSum(
        const tqex_decimal_product_sum_spec &spec) const;
    void UpdateDecimalProductSumFromBatch(const NativeDecimalProductSumProgram &program,
                                          const tqex_batch_state *batch, int32_t lhs_slot,
                                          int32_t rhs_slot) const;
    void UpdateDecimalProductSumFromBatch(const NativeDecimalProductSumProgram &program,
                                          const tqex_batch_state *batch, int32_t lhs_slot,
                                          int32_t rhs_slot,
                                          int32_t predicate_bool_slot) const;
    tqex_decimal_product_sum_result FinalizeDecimalProductSum(
        const NativeDecimalProductSumProgram &program) const;
    vector<int64_t> SortRowIndices(const vector<tqex_sort_key_spec> &keys, int64_t row_count,
                                   int64_t limit, int64_t offset) const;
    vector<int64_t> SortRowIndicesBatch(const tqex_batch_state *batch,
                                       const vector<tqex_sort_batch_key_spec> &keys,
                                       int64_t limit, int64_t offset) const;
    vector<int64_t> BoundedSortRowIndicesBatch(
        const tqex_batch_state *batch,
        const vector<tqex_sort_batch_key_spec> &keys,
        int64_t limit, int64_t offset) const;
    shared_ptr<NativeRowTopNProgram> CreateRowTopN(
        const vector<tqex_sort_batch_key_spec> &keys,
        const vector<tqex_row_topn_column_spec> &payloads,
        int64_t limit, int64_t offset, int64_t max_input_rows,
        int64_t max_live_payload_bytes) const;
    bool SupportsRowTopNDictionaryBinding() const;
    void BindRowTopNDictionary(
        NativeRowTopNProgram &program, int32_t slot,
        const shared_ptr<NativeStringDictionaryProgram> &dictionary) const;
    void UpdateRowTopN(const NativeRowTopNProgram &program,
                       const tqex_batch_state *batch) const;
    vector<NativeRowTopNOutputColumn> FinalizeRowTopN(
        const NativeRowTopNProgram &program, int64_t &row_count) const;
    vector<int64_t> ExportBatchSelection(const tqex_batch_state *batch) const;
    void ResetBatchSelection(tqex_batch_state *batch) const;
    void TruncateBatchColumns(tqex_batch_state *batch,
                              int32_t raw_column_count) const;
    // Produces a dense batch holding exactly the current selection (or the
    // explicit row indices) of ``batch``. The source batch is not modified.
    tqex_batch_state *CompactBatch(const tqex_batch_state *batch, int32_t gather_mode,
                                   const int64_t *row_indices,
                                   int64_t row_indices_count) const;
    int64_t BatchRowCount(const tqex_batch_state *batch) const;
    void IntersectBatchSelectionBool(tqex_batch_state *batch, int32_t bool_slot) const;
    void UpdateFromBatch(tqex_aggregate_state *state, int32_t input_index,
                         const tqex_batch_state *batch, int32_t column_slot) const;
    void DestroyBatch(tqex_batch_state *batch) const;
    shared_ptr<NativeFilterProgram> CreateFilter(
        const vector<tqex_filter_clause> &clauses, int32_t root_index);
    void ApplyFilter(const NativeFilterProgram &filter, tqex_batch_state *batch,
                     const vector<int32_t> &column_slots) const;
    bool TryEstimateNumericFilterGraph(
        const NativeFilterProgram &filter, int64_t row_count, int64_t &fixed_mask_bytes,
        int64_t &build_estimated_bytes, string &error) const;
    shared_ptr<NativeNumericFilterGraphProgram> TryCreateNumericFilterGraph(
        const NativeFilterProgram &filter, const tqex_batch_state *batch,
        const vector<int32_t> &slots, uint64_t snapshot_id, int64_t budget, string &error);
    bool TryApplyNumericFilterGraph(
        const NativeNumericFilterGraphProgram &program, const NativeFilterProgram &filter,
        tqex_batch_state *batch, const vector<int32_t> &slots, uint64_t snapshot_id,
        string &reason) const;
    tqex_filter_graph_metrics NumericFilterGraphMetrics(
        const NativeNumericFilterGraphProgram &program) const;
    void DestroyFilter(tqex_filter_state *filter) const;
    shared_ptr<NativeExpressionProgram> CreateExpression(
        const vector<tqex_expression_instruction> &instructions,
        const vector<tqex_expression_output_spec> &outputs);
    vector<int32_t> ApplyExpression(const NativeExpressionProgram &program,
                                    tqex_batch_state *batch,
                                    const vector<int32_t> &input_slots,
                                    idx_t output_count) const;
    shared_ptr<NativeFusedExpressionProgram> TryCreateFusedExpression(
        const vector<tqex_filter_clause> &filter_clauses, int32_t filter_root_index,
        const vector<tqex_expression_instruction> &expression_instructions,
        const vector<tqex_expression_output_spec> &expression_outputs,
        string &error) const;
    vector<int32_t> ApplyFusedExpression(
        const NativeFusedExpressionProgram &program, tqex_batch_state *batch,
        const vector<int32_t> &filter_input_slots,
        const vector<int32_t> &expression_input_slots, idx_t output_count) const;
    shared_ptr<NativeStringProgram> CreateStringFilter(const tqex_string_predicate &predicate);
    void ApplyStringFilter(const NativeStringProgram &program, tqex_batch_state *batch,
                           int32_t column_slot) const;
    bool ApplyStringFilterWithDictionary(
        const NativeStringProgram &program,
        const NativeStringDictionaryProgram &dictionary,
        tqex_batch_state *batch, int32_t column_slot,
        int64_t max_predicate_lut_cache_bytes) const;
    int32_t ApplyStringFilterAppendBool(const NativeStringProgram &program,
                                        tqex_batch_state *batch, int32_t column_slot) const;
    shared_ptr<NativeStringTransformProgram> CreateStringTransform(int32_t kind) const;
    shared_ptr<NativeStringTransformProgram> CreateStringTransform(
        const tqex_string_transform_spec &spec) const;
    int32_t EvaluateStringTransformBatch(
        const NativeStringTransformProgram &program, tqex_batch_state *batch,
        int32_t input_slot) const;
    NativeStringTransformEvaluationResult EvaluateStringTransformDictionaryBatch(
        const NativeStringTransformProgram &program,
        const NativeStringDictionaryProgram &dictionary,
        tqex_batch_state *batch, int32_t input_slot,
        int64_t max_transform_lut_cache_bytes) const;
    bool SupportsStringTransformDictionaryResult() const;
    shared_ptr<NativeStringTransformDictionaryResult>
    PrepareStringTransformDictionaryResult(
        const NativeStringTransformProgram &program,
        shared_ptr<NativeStringDictionaryProgram> source_dictionary,
        const tqex_batch_state *source_batch, int32_t source_slot,
        int64_t max_resident_payload_bytes) const;
    int32_t ApplyStringTransformDictionaryCodes(
        const NativeStringTransformDictionaryResult &result,
        tqex_batch_state *batch, int32_t source_slot) const;
    int32_t ApplyStringTransformDictionarySourceLengths(
        const NativeStringTransformDictionaryResult &result,
        tqex_batch_state *batch, int32_t source_slot) const;
    NativeStringTransformSelectedValues
    ExportStringTransformDictionarySelected(
        const NativeStringTransformDictionaryResult &result,
        const vector<int32_t> &category_codes,
        const vector<uint8_t> &validity,
        int64_t max_selected_string_bytes) const;
    bool SupportsStringCaseDictionaryResult() const;
    bool SupportsExactCodeOrderDomains() const;
    shared_ptr<NativeStringCaseDictionaryResult>
    PrepareStringCaseDictionaryResult(
        const NativeStringCaseProgram &program,
        shared_ptr<NativeStringDictionaryProgram> source_dictionary,
        const tqex_batch_state *source_batch, int32_t source_slot,
        const string &constant, int64_t max_resident_payload_bytes) const;
    int32_t ApplyStringCaseDictionaryCodes(
        const NativeStringCaseDictionaryResult &result,
        tqex_batch_state *batch, int32_t condition_slot,
        int32_t source_slot,
        shared_ptr<NativeExactCodeDomain> *order_domain = nullptr) const;
    NativeStringCaseSelectedValues
    ExportStringCaseDictionarySelected(
        const NativeStringCaseDictionaryResult &result,
        const vector<int32_t> &category_codes,
        const vector<uint8_t> &validity,
        int64_t max_selected_string_bytes) const;
    shared_ptr<NativeStringCaseProgram> CreateStringCase() const;
    int32_t EvaluateStringCaseBatch(
        const NativeStringCaseProgram &program, tqex_batch_state *batch,
        int32_t cond_left_slot, int32_t cond_right_slot,
        int32_t source_slot) const;
    shared_ptr<NativeStringDistinctProgram> CreateStringDistinct() const;
    void UpdateStringDistinct(const NativeStringDistinctProgram &program,
                              const tqex_batch_state *batch, int32_t column_slot) const;
    int64_t FinalizeStringDistinct(const NativeStringDistinctProgram &program) const;
    shared_ptr<NativeStringDictionaryProgram> CreateStringDictionary(
        int64_t max_rows, int64_t max_unique_values,
        int64_t max_string_bytes, int64_t max_live_payload_bytes) const;
    void UpdateStringDictionaryFromBatch(
        const NativeStringDictionaryProgram &program,
        const tqex_batch_state *batch, int32_t row_id_slot,
        int32_t string_slot) const;
    void FinalizeStringDictionary(
        const NativeStringDictionaryProgram &program,
        int64_t expected_row_count_at_eof) const;
    NativeStringDictionaryDomain StringDictionaryDomainInfo(
        const NativeStringDictionaryProgram &program) const;
    NativeStringDictionaryAttachResult AttachStringDictionaryToBatch(
        const NativeStringDictionaryProgram &program,
        tqex_batch_state *batch, int32_t row_id_slot,
        int32_t string_slot, int64_t max_call_live_payload_bytes) const;
    int64_t EstimateStringDictionaryLivePayload(
        const NativeStringDictionaryProgram &program, int32_t operation,
        int64_t row_count, int64_t string_bytes) const;
    NativeStringDictionarySelectedValues ExportSelectedStringDictionary(
        const NativeStringDictionaryProgram &program,
        const vector<int32_t> &category_codes,
        const vector<uint8_t> &validity,
        int64_t max_selected_string_bytes) const;
    NativeStringDictionaryMetrics StringDictionaryMetrics(
        const NativeStringDictionaryProgram &program) const;
    // Caller owns the returned batch and must destroy it with DestroyBatch(...).
    tqex_batch_state *ExecuteHashJoinBatchProject(
        const tqex_batch_state *build_batch, const vector<int32_t> &build_key_slots,
        const vector<int32_t> &build_payload_slots, const tqex_batch_state *probe_batch,
        const vector<int32_t> &probe_key_slots,
        const vector<int32_t> &probe_payload_slots) const;
    shared_ptr<NativePersistentHashJoinProgram> CreatePersistentHashJoin(
        const vector<int32_t> &key_scalar_types, int32_t join_kind,
        bool probe_is_left, bool include_row_ids, int64_t initial_build_capacity,
        int64_t max_build_rows) const;
    shared_ptr<NativePersistentHashJoinProgram> CreatePersistentHashJoinBounded(
        const vector<int32_t> &key_scalar_types, int32_t join_kind,
        bool probe_is_left, bool include_row_ids,
        int64_t initial_build_capacity, int64_t max_build_rows,
        int64_t max_resident_payload_bytes) const;
    shared_ptr<NativePersistentHashJoinProgram>
    CreatePersistentHashJoinBuildOutputBounded(
        const vector<int32_t> &key_scalar_types, int32_t join_kind,
        bool probe_is_left, int64_t initial_build_capacity,
        int64_t max_build_rows, int64_t max_resident_payload_bytes) const;
    void BuildUpdatePersistentHashJoin(
        NativePersistentHashJoinProgram &program, const tqex_batch_state *build_batch,
        const vector<int32_t> &build_key_slots,
        const vector<int32_t> &build_payload_slots) const;
    void FinalizePersistentHashJoinBuild(NativePersistentHashJoinProgram &program) const;
    NativePersistentHashJoinProbeResult ProbePersistentHashJoinBatchProject(
        const NativePersistentHashJoinProgram &program,
        const tqex_batch_state *probe_batch, const vector<int32_t> &probe_key_slots,
        const vector<int32_t> &probe_payload_slots, int32_t probe_row_id_slot = -1) const;
    NativePersistentHashJoinProbeResult
    ProbePersistentHashJoinBatchProjectBounded(
        const NativePersistentHashJoinProgram &program,
        const tqex_batch_state *probe_batch,
        const vector<int32_t> &probe_key_slots,
        const vector<int32_t> &probe_payload_slots,
        int64_t max_output_rows, int64_t max_output_payload_bytes,
        int64_t max_live_payload_bytes, int32_t probe_row_id_slot = -1) const;
    tqex_hash_join_result AccumulatePersistentHashJoinBuildMatches(
        NativePersistentHashJoinProgram &program,
        const tqex_batch_state *probe_batch,
        const vector<int32_t> &probe_key_slots, int64_t max_probe_rows,
        int64_t max_live_payload_bytes) const;
    tqex_hash_join_result FinalizePersistentHashJoinBuildMatches(
        NativePersistentHashJoinProgram &program) const;
    NativePersistentHashJoinMatchedBuildWindow
    ProjectPersistentHashJoinMatchedBuildWindow(
        const NativePersistentHashJoinProgram &program,
        int64_t window_offset, int64_t max_output_rows,
        int64_t max_output_payload_bytes,
        int64_t max_live_payload_bytes) const;
    int64_t PersistentHashJoinBuildRowCount(
        const NativePersistentHashJoinProgram &program) const;
    int64_t PersistentHashJoinAllocatedBuildCapacity(
        const NativePersistentHashJoinProgram &program) const;
    int64_t PersistentHashJoinIndexRunCount(
        const NativePersistentHashJoinProgram &program) const;
    int64_t PersistentHashJoinCurrentPayloadBytes(
        const NativePersistentHashJoinProgram &program) const;
    int64_t PersistentHashJoinPeakPayloadBytes(
        const NativePersistentHashJoinProgram &program) const;
    int32_t AddBatchStringColumn(tqex_batch_state *batch, const int64_t *offsets,
                                 const uint8_t *bytes, int64_t byte_length,
                                 const uint8_t *validity, const int32_t *dictionary_codes) const;
    vector<tqex_aggregate_result> Finalize(tqex_aggregate_state *state,
                                           idx_t result_count) const;
    void Destroy(tqex_aggregate_state *state) const;

    int32_t DeviceIndex() const;
    const tqex_compact_count_api *CompactTextCountAPI() const;
    const tqex_compact_count_api *CompactCountAPI(bool large_input, bool minute_key, bool case_key = false, bool distinct = false) const;
    decltype(&tqex_rocm_small_text_min_count_v1) SmallTextMinCountAPI() const;
    const tqex_text_contains_api *TextContainsAPI() const;
    const tqex_async_contains_api *AsyncContainsAPI() const;
    decltype(&tqex_rocm_compact_count_window_v1) CompactCountWindowAPI() const;
    const tqex_length_avg::API *LengthAvgAPI(bool byte_length) const;
    const tqex_numeric_count::API *NumericCountAPI() const;
    const tqex_fixed_scan_reduce::API *FixedScanReduceAPI() const;
    const tqex_int_distinct::API *IntDistinctAPI() const;
    const tqex_pair_stats::API *PairStatsAPI() const;
    const tqex_tcr_fused::FixedReduceAPI *FixedReduceTLAPI() const;
    const tqex_tcr_fused::DistinctI64API *DistinctI64TLAPI() const;
    const tqex_tcr_fused::PairHeavyAPI *PairHeavyTLAPI() const;
    const tqex_tcr_fused::StringDistinctAPI *StringDistinctTLAPI() const;
    const tqex_tcr_fused::StringKeyAggAPI *StringKeyAggTLAPI() const;
    const tqex_tcr_fused::StringContainsAPI *StringContainsTLAPI() const;
    const tqex_tcr_fused::SmallGroupedAggAPI *SmallGroupedAggTLAPI() const;
    const tqex_tcr_fused::StringCountTopNAPI *StringCountTopNTLAPI() const;
    const tqex_gpu_store::GpuColumnStoreAPI *GpuColumnStoreAPI() const;
    decltype(&tqex_rocm_host_window_v1) HostWindowAPI() const;
    uintptr_t ModuleIdentity() const;
    const string &Path() const;

private:
    using VersionFunction = uint32_t (*)(void);
    using AvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using CreateFunction = int32_t (*)(const tqex_aggregate_spec *, int64_t, int32_t,
                                       tqex_aggregate_state **, char *, size_t);
    using UpdateFunction = int32_t (*)(tqex_aggregate_state *, int32_t, const void *, int64_t,
                                       const uint8_t *, char *, size_t);
    using UpdateBatchFunction = int32_t (*)(tqex_aggregate_state *, int32_t,
                                            const tqex_batch_state *, int32_t, char *, size_t);
    using UpdateManyBatchFunction = int32_t (*)(
        tqex_aggregate_state *, const tqex_batch_state *,
        const tqex_aggregate_batch_input *, int64_t, char *, size_t);
    using FinalizeFunction = int32_t (*)(tqex_aggregate_state *, tqex_aggregate_result *, int64_t,
                                         char *, size_t);
    using DestroyFunction = void (*)(tqex_aggregate_state *);
    using DictionaryCountOnceVersionFunction = uint32_t (*)(void);
    using DictionaryCountOnceAvailableFunction = int32_t (*)(
        int32_t, char *, size_t);
    using DictionaryCountOnceExportOrderedWindowFunction = int32_t (*)(
        const tqex_batch_state *, int32_t,
        const tqex_dictionary_count_once_order_spec *, int64_t, int64_t,
        int32_t *, uint8_t *, int64_t *, int64_t, int64_t *, char *, size_t);
    using NumericPairCountWindowVersionFunction = uint32_t (*)(void);
    using MultiKeyCountOnceVersionFunction = uint32_t (*)(void);
    using MultiKeyCountOnceAvailableFunction = int32_t (*)(
        int32_t, char *, size_t);
    using MultiKeyCountOnceExportFunction = int32_t (*)(
        const tqex_batch_state *, const tqex_multi_key_count_once_spec *,
        tqex_multi_key_count_once_row *, int64_t,
        tqex_multi_key_count_once_domain *, int64_t, int64_t *, char *,
        size_t);
    using NumericPairCountWindowAvailableFunction = int32_t (*)(
        int32_t, char *, size_t);
    using NumericPairCountWindowExportFunction = int32_t (*)(
        const tqex_batch_state *,
        const tqex_numeric_pair_count_window_spec *,
        tqex_numeric_pair_count_window_row *, int64_t, int64_t *,
        char *, size_t);
    using TemporalCountOnceVersionFunction = uint32_t (*)(void);
    using TemporalCountOnceAvailableFunction = int32_t (*)(
        int32_t, char *, size_t);
    using TemporalCountOnceExportFunction = int32_t (*)(
        const tqex_batch_state *, int32_t,
        const tqex_temporal_count_once_order_spec *, int64_t, int64_t,
        int64_t *, uint8_t *, int64_t *, int64_t, int64_t *,
        char *, size_t);
    using GroupedVersionFunction = uint32_t (*)(void);
    using GroupedAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using GroupedCreateFunction = int32_t (*)(const tqex_grouped_aggregate_spec *, int64_t,
                                              int64_t, int32_t, int32_t, tqex_grouped_aggregate_state **,
                                              char *, size_t);
    using GroupedCreateBoundedFunction = int32_t (*)(
        const tqex_grouped_aggregate_spec *, int64_t, int64_t, int64_t,
        int32_t, int32_t, tqex_grouped_aggregate_state **, char *, size_t);
    using GroupedReserveFunction = int32_t (*)(
        tqex_grouped_aggregate_state *, int64_t, char *, size_t);
    using GroupedCountFunction = int64_t (*)(const tqex_grouped_aggregate_state *);
    using GroupedUpdateFunction = int32_t (*)(tqex_grouped_aggregate_state *, int32_t, const void *,
                                              const void *, int64_t, const uint8_t *, char *, size_t);
    using GroupedUpdateBatchFunction = int32_t (*)(tqex_grouped_aggregate_state *, int32_t,
                                                  const tqex_batch_state *, int32_t, int32_t,
                                                  char *, size_t);
    using GroupedUpdateManyBatchFunction = int32_t (*)(
        tqex_grouped_aggregate_state *, const tqex_batch_state *, int32_t,
        const tqex_grouped_aggregate_batch_input *, int64_t, char *, size_t);
    using GroupedGatherBatchFunction = int32_t (*)(
        const tqex_grouped_aggregate_state *, int32_t, tqex_batch_state *,
        int32_t, int32_t *, char *, size_t);
    using GroupedGatherSumGreaterThanBatchFunction = int32_t (*)(
        const tqex_grouped_aggregate_state *, int32_t, uint64_t, int64_t,
        tqex_batch_state *, int32_t, int32_t *, char *, size_t);
    using GroupedFinalizeFunction = int32_t (*)(tqex_grouped_aggregate_state *, tqex_grouped_aggregate_result *,
                                                int64_t, char *, size_t);
    using GroupedSelectTopNFunction = int32_t (*)(
        tqex_grouped_aggregate_state *, const tqex_grouped_topn_spec *, int64_t *, int64_t,
        int64_t *, char *, size_t);
    using GroupedSelectFilteredTopNFunction = int32_t (*)(
        tqex_grouped_aggregate_state *, const tqex_grouped_filtered_topn_spec *,
        int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupedEstimateOrderedTopNWorkspaceFunction = int32_t (*)(
        const tqex_grouped_aggregate_state *,
        const tqex_grouped_order_key_spec *, int64_t, int64_t, int64_t,
        int64_t, int64_t *, char *, size_t);
    using GroupedSelectOrderedTopNFunction = int32_t (*)(
        tqex_grouped_aggregate_state *, const tqex_grouped_order_key_spec *,
        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t *, int64_t,
        int64_t *, char *, size_t);
    using GroupedFinalizeSelectedFunction = int32_t (*)(
        tqex_grouped_aggregate_state *, const int64_t *, int64_t,
        tqex_grouped_aggregate_result *, int64_t, char *, size_t);
    using GroupedDistinctOnceCreateBatchFunction = int32_t (*)(
        const tqex_batch_state *, int32_t, int32_t, int64_t,
        tqex_grouped_distinct_once_result **, char *, size_t);
    using GroupedDistinctOnceGroupCountFunction = int64_t (*)(
        const tqex_grouped_distinct_once_result *);
    using GroupedDistinctOnceExportCountOrderedFunction = int32_t (*)(
        const tqex_grouped_distinct_once_result *,
        const tqex_grouped_distinct_once_order_spec *, int64_t *, uint8_t *,
        int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupedDistinctOnceDestroyFunction = void (*)(
        tqex_grouped_distinct_once_result *);
    using GroupedDictionaryDistinctOnceCreateBatchFunction = int32_t (*)(
        const tqex_batch_state *, int32_t, int32_t, int64_t,
        const tqex_grouped_distinct_once_order_spec *,
        tqex_grouped_dictionary_distinct_once_result **, char *, size_t);
    using GroupedDictionaryDistinctOnceRowCountFunction = int64_t (*)(
        const tqex_grouped_dictionary_distinct_once_result *);
    using GroupedDictionaryDistinctOnceExportCountFunction = int32_t (*)(
        const tqex_grouped_dictionary_distinct_once_result *, int32_t *,
        uint8_t *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupedDictionaryDistinctOnceDestroyFunction = void (*)(
        tqex_grouped_dictionary_distinct_once_result *);
    using GroupedDestroyFunction = void (*)(tqex_grouped_aggregate_state *);
    using GroupedTopNPipelineVersionFunction = uint32_t (*)(void);
    using GroupedTopNPipelineAvailableFunction = int32_t (*)(
        int32_t, char *, size_t);
    using GroupedTopNPipelineCreateFunction = int32_t (*)(
        const tqex_grouped_topn_pipeline_spec *, int32_t,
        tqex_grouped_topn_pipeline_state **, char *, size_t);
    using GroupedTopNPipelinePrepareFunction = int32_t (*)(
        tqex_grouped_topn_pipeline_state *, const tqex_batch_state *, char *,
        size_t);
    using GroupedTopNPipelineStateFunction = int32_t (*)(
        tqex_grouped_topn_pipeline_state *, char *, size_t);
    using GroupedTopNPipelineExportFunction = int32_t (*)(
        tqex_grouped_topn_pipeline_state *,
        tqex_grouped_topn_pipeline_row *, int64_t, int64_t *, char *, size_t);
    using GroupedTopNPipelineMetricsFunction = int32_t (*)(
        const tqex_grouped_topn_pipeline_state *,
        tqex_grouped_topn_pipeline_metrics *, char *, size_t);
    using GroupedTopNPipelineDestroyFunction = void (*)(
        tqex_grouped_topn_pipeline_state *);
    using GroupedStringMinVersionFunction = uint32_t (*)(void);
    using GroupedStringMinAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using GroupedStringMinCreateFunction = int32_t (*)(
        int64_t, int32_t, tqex_grouped_string_min_state **, char *, size_t);
    using GroupedStringMinReserveFunction = int32_t (*)(
        tqex_grouped_string_min_state *, int64_t, char *, size_t);
    using GroupedStringMinUpdateBatchFunction = int32_t (*)(
        tqex_grouped_string_min_state *, const tqex_batch_state *, int32_t,
        int32_t, char *, size_t);
    using GroupedStringMinFinalizeSelectedFunction = int32_t (*)(
        const tqex_grouped_string_min_state *, const int64_t *, int64_t,
        int64_t *, int64_t, uint8_t *, int64_t, uint8_t *, int64_t,
        int64_t *, char *, size_t);
    using GroupedStringMinDestroyFunction = void (*)(tqex_grouped_string_min_state *);
    using GroupKeyVersionFunction = uint32_t (*)(void);
    using GroupKeyAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using GroupKeyUniqueCountCreateBatchFunction = int32_t (*)(
        const tqex_batch_state *, int32_t,
        tqex_group_key_unique_count_result **, char *, size_t);
    using GroupKeyUniqueCountCreateProvenZeroBasedDomainFunction = int32_t (*)(
        const tqex_batch_state *, int32_t, int64_t,
        tqex_group_key_unique_count_result **, char *, size_t);
    using GroupKeyUniqueCountValidGroupCountFunction = int64_t (*)(
        const tqex_group_key_unique_count_result *);
    using GroupKeyUniqueCountHasNullFunction = int32_t (*)(
        const tqex_group_key_unique_count_result *);
    using GroupKeyUniqueCountNullCountFunction = int64_t (*)(
        const tqex_group_key_unique_count_result *);
    using GroupKeyUniqueCountExportFunction = int32_t (*)(
        const tqex_group_key_unique_count_result *, int64_t, int64_t *,
        int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupKeyUniqueCountExportOrderedFunction = int32_t (*)(
        const tqex_group_key_unique_count_result *,
        const tqex_group_key_unique_count_order_spec *, int64_t *, uint8_t *,
        int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupKeyUniqueCountExportOrderedWindowFunction = int32_t (*)(
        const tqex_group_key_unique_count_result *,
        const tqex_group_key_unique_count_order_spec *, int64_t, int64_t,
        int64_t *, uint8_t *, int64_t *, int64_t, int64_t *, char *, size_t);
    using GroupKeyUniqueCountDestroyFunction = void (*)(
        tqex_group_key_unique_count_result *);
    using GroupKeyCreateFunction = int32_t (*)(int32_t, int32_t, tqex_group_key_state **,
                                                char *, size_t);
    using GroupKeyCreateBoundedFunction = int32_t (*)(
        int32_t, int32_t, int64_t, int64_t, int64_t,
        tqex_group_key_state **, char *, size_t);
    using GroupKeyEncodeBatchFunction = int32_t (*)(tqex_group_key_state *, tqex_batch_state *,
                                                    int32_t, int32_t *, char *, size_t);
    using GroupKeyLookupBatchFunction = int32_t (*)(
        const tqex_group_key_state *, tqex_batch_state *, int32_t, int32_t *,
        char *, size_t);
    using GroupKeyActiveGroupCountFunction = int64_t (*)(const tqex_group_key_state *);
    using GroupKeyNullGroupIdFunction = int64_t (*)(const tqex_group_key_state *);
    using GroupKeyPayloadBytesFunction = int64_t (*)(const tqex_group_key_state *);
    using GroupKeySelectTopNFunction = int32_t (*)(
        const tqex_group_key_state *, const tqex_group_key_topn_spec *, int64_t *, int64_t,
        int64_t *, char *, size_t);
    using GroupKeyExportDenseKeysFunction = int32_t (*)(const tqex_group_key_state *, int64_t,
                                                        int64_t *, int64_t, int64_t *, char *,
                                                        size_t);
    using GroupKeyExportDenseStringsFunction = int32_t (*)(
        const tqex_group_key_state *, int64_t, int64_t *, int64_t, uint8_t *, int64_t,
        int64_t *, int64_t *, int64_t *, char *, size_t);
    using GroupKeyDestroyFunction = void (*)(tqex_group_key_state *);
    using CompositeGroupKeyVersionFunction = uint32_t (*)(void);
    using CompositeGroupKeyAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using CompositeGroupKeyCreateFunction = int32_t (*)(
        const int32_t *, int32_t, int32_t, tqex_composite_group_key_state **, char *, size_t);
    using CompositeGroupKeyCreateBoundedFunction = int32_t (*)(
        const int32_t *, int32_t, int32_t, int64_t, int64_t, int64_t,
        tqex_composite_group_key_state **, char *, size_t);
    using CompositeGroupKeyCreatePackedMixedFunction = int32_t (*)(
        const int32_t *,
        const tqex_composite_group_key_component_domain *, int32_t,
        int32_t, tqex_composite_group_key_state **, char *, size_t);
    using CompositeGroupKeyEncodeBatchFunction = int32_t (*)(
        tqex_composite_group_key_state *, tqex_batch_state *, const int32_t *, int32_t,
        int32_t *, char *, size_t);
    using CompositeGroupKeyActiveGroupCountFunction =
        int64_t (*)(const tqex_composite_group_key_state *);
    using CompositeGroupKeyCountFunction =
        int64_t (*)(const tqex_composite_group_key_state *);
    using CompositeGroupKeyExportDenseComponentFunction = int32_t (*)(
        const tqex_composite_group_key_state *, int32_t, int64_t, int64_t *, uint8_t *,
        int64_t, int64_t *, char *, size_t);
    using CompositeGroupKeyExportDenseStringComponentFunction = int32_t (*)(
        const tqex_composite_group_key_state *, int32_t, int64_t, int64_t *, int64_t,
        uint8_t *, int64_t, uint8_t *, int64_t, int64_t *, int64_t *, char *, size_t);
    using CompositeGroupKeyExportSelectedDenseComponentFunction = int32_t (*)(
        const tqex_composite_group_key_state *, int32_t, const int64_t *, int64_t,
        int64_t *, uint8_t *, int64_t, int64_t *, char *, size_t);
    using CompositeGroupKeyExportSelectedDenseStringComponentFunction = int32_t (*)(
        const tqex_composite_group_key_state *, int32_t, const int64_t *, int64_t,
        int64_t *, int64_t, uint8_t *, int64_t, uint8_t *, int64_t,
        int64_t *, int64_t *, char *, size_t);
    using CompositeGroupKeyExportSelectedDenseDictionaryCodesFunction = int32_t (*)(
        const tqex_composite_group_key_state *, int32_t, const int64_t *,
        int64_t, int32_t *, uint8_t *, int64_t, uint64_t *, int64_t *,
        int32_t *, int64_t *, char *, size_t);
    using CompositeGroupKeyDestroyFunction = void (*)(tqex_composite_group_key_state *);
    using RepresentativePayloadVersionFunction = uint32_t (*)(void);
    using RepresentativePayloadAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using RepresentativePayloadCreateFunction = int32_t (*)(
        const int32_t *, int32_t, int32_t, int32_t, int64_t, int64_t,
        int64_t, tqex_representative_payload_state **, char *, size_t);
    using RepresentativePayloadCaptureFunction = int32_t (*)(
        tqex_representative_payload_state *, const tqex_batch_state *,
        int32_t, const int32_t *, int32_t, int64_t, int64_t, char *,
        size_t);
    using RepresentativePayloadFinalizeValidationFunction = int32_t (*)(
        tqex_representative_payload_state *, char *, size_t);
    using RepresentativePayloadCountFunction = int64_t (*)(
        const tqex_representative_payload_state *);
    using RepresentativePayloadExportDenseComponentFunction = int32_t (*)(
        const tqex_representative_payload_state *, int32_t, int64_t,
        int64_t *, uint8_t *, int64_t, int64_t *, char *, size_t);
    using RepresentativePayloadExportDenseStringComponentFunction = int32_t (*)(
        const tqex_representative_payload_state *, int32_t, int64_t,
        int64_t *, int64_t, uint8_t *, int64_t, uint8_t *, int64_t,
        int64_t *, int64_t *, char *, size_t);
    using RepresentativePayloadExportSelectedFunction = int32_t (*)(
        const tqex_representative_payload_state *, const int64_t *, int64_t,
        int64_t, int64_t, tqex_representative_payload_selected_export **,
        char *, size_t);
    using RepresentativePayloadSelectedExportComponentViewFunction =
        int32_t (*)(
            const tqex_representative_payload_selected_export *, int32_t,
            tqex_representative_payload_selected_component_view *, char *,
            size_t);
    using RepresentativePayloadSelectedExportDestroyFunction = void (*)(
        tqex_representative_payload_selected_export *);
    using RepresentativePayloadDestroyFunction = void (*)(
        tqex_representative_payload_state *);
    using LinearVersionFunction = uint32_t (*)(void);
    using LinearAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using LinearCreateFunction = int32_t (*)(const tqex_linear_aggregate_spec *, int64_t, int32_t,
                                             int32_t, tqex_linear_aggregate_state **, char *,
                                             size_t);
    using LinearCreateFilteredFunction = int32_t (*)(
        const tqex_linear_aggregate_spec *, int64_t, int32_t, int32_t, int32_t,
        int64_t, double, tqex_linear_aggregate_state **, char *, size_t);
    using LinearUpdateFunction = int32_t (*)(tqex_linear_aggregate_state *, const void *, int64_t,
                                             const uint8_t *, char *, size_t);
    using LinearUpdateBatchFunction = int32_t (*)(tqex_linear_aggregate_state *,
                                                  const tqex_batch_state *, int32_t, char *,
                                                  size_t);
    using LinearUpdateBatchFilteredFunction = int32_t (*)(
        tqex_linear_aggregate_state *, const tqex_batch_state *, int32_t, char *, size_t);
    using LinearFinalizeFunction = int32_t (*)(tqex_linear_aggregate_state *,
                                               tqex_linear_aggregate_result *, int64_t, char *,
                                               size_t);
    using LinearDestroyFunction = void (*)(tqex_linear_aggregate_state *);
    using DecimalAffineVersionFunction = uint32_t (*)(void);
    using DecimalAffineAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using DecimalAffineCreateFunction = int32_t (*)(const tqex_decimal_affine_product_sum_spec *,
                                                    int32_t,
                                                    tqex_decimal_affine_product_sum_state **,
                                                    char *, size_t);
    using DecimalAffineUpdateBatchFunction = int32_t (*)(tqex_decimal_affine_product_sum_state *,
                                                         const tqex_batch_state *, int32_t,
                                                         int32_t, int32_t, char *, size_t);
    using DecimalAffineFinalizeFunction = int32_t (*)(tqex_decimal_affine_product_sum_state *,
                                                      tqex_decimal_affine_product_sum_result *,
                                                      char *, size_t);
    using DecimalAffineDestroyFunction = void (*)(tqex_decimal_affine_product_sum_state *);
    using BatchVersionFunction = uint32_t (*)(void);
    using BatchCreateFunction = int32_t (*)(int64_t, int32_t, tqex_batch_state **, char *, size_t);
    using BatchAddColumnFunction = int32_t (*)(tqex_batch_state *, const void *, int32_t,
                                               const uint8_t *, int32_t *, char *, size_t);
    using BatchAppendScalarFunction = int32_t (*)(tqex_batch_state *,
                                                  const tqex_batch_scalar_value *,
                                                  int32_t *, char *, size_t);
    using BatchDestroyFunction = void (*)(tqex_batch_state *);
    using BatchRowCountFunction = int64_t (*)(const tqex_batch_state *);
    using BatchColumnCountFunction = int32_t (*)(const tqex_batch_state *);
    using BatchDeviceIndexFunction = int32_t (*)(const tqex_batch_state *);
    using BatchExportSelectionFunction = int32_t (*)(const tqex_batch_state *, int64_t *,
                                                     int64_t, int64_t *, char *, size_t);
    using BatchResetSelectionFunction = int32_t (*)(tqex_batch_state *, char *, size_t);
    using BatchIntersectSelectionBoolSlotFunction = int32_t (*)(
        tqex_batch_state *, int32_t, char *, size_t);
    using BatchAddStringColumnFunction = int32_t (*)(tqex_batch_state *, const int64_t *,
                                                      const uint8_t *, int64_t, const uint8_t *,
                                                      const int32_t *, int32_t *, char *, size_t);
    using StringDictionaryVersionFunction = uint32_t (*)(void);
    using StringDictionaryAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using StringDictionaryCreateFunction = int32_t (*)(
        int64_t, int64_t, int64_t, int64_t, int32_t,
        tqex_string_dictionary_state **, char *, size_t);
    using StringDictionaryUpdateBatchFunction = int32_t (*)(
        tqex_string_dictionary_state *, const tqex_batch_state *, int32_t,
        int32_t, char *, size_t);
    using StringDictionaryFinalizeFunction = int32_t (*)(
        tqex_string_dictionary_state *, int64_t, char *, size_t);
    using StringDictionaryAttachBatchFunction = int32_t (*)(
        const tqex_string_dictionary_state *, tqex_batch_state *, int32_t,
        int32_t, int64_t, int64_t *, char *, size_t);
    using StringDictionaryEstimateLivePayloadFunction = int32_t (*)(
        const tqex_string_dictionary_state *, int32_t, int64_t, int64_t,
        int64_t *, char *, size_t);
    using StringDictionaryDomainInfoFunction = int32_t (*)(
        const tqex_string_dictionary_state *, tqex_dictionary_domain *, char *,
        size_t);
    using StringDictionaryExportSelectedFunction = int32_t (*)(
        const tqex_string_dictionary_state *, const int32_t *, const uint8_t *,
        int64_t, int64_t, tqex_string_dictionary_selected_export **, char *,
        size_t);
    using StringDictionarySelectedViewFunction = int32_t (*)(
        const tqex_string_dictionary_selected_export *,
        tqex_string_dictionary_selected_view *, char *, size_t);
    using StringDictionarySelectedDestroyFunction = void (*)(
        tqex_string_dictionary_selected_export *);
    using StringDictionaryInt32MetricFunction = int32_t (*)(
        const tqex_string_dictionary_state *);
    using StringDictionaryInt64MetricFunction = int64_t (*)(
        const tqex_string_dictionary_state *);
    using StringDictionaryDestroyFunction = void (*)(
        tqex_string_dictionary_state *);
    using FilterVersionFunction = uint32_t (*)(void);
    using FilterCreateFunction = int32_t (*)(const tqex_filter_clause *, int64_t, int32_t,
                                             int32_t, tqex_filter_state **, char *, size_t);
    using FilterEvaluateBatchFunction = int32_t (*)(const tqex_filter_state *, tqex_batch_state *,
                                                     const int32_t *, int64_t, char *, size_t);
    using FilterDestroyFunction = void (*)(tqex_filter_state *);
    using ExpressionVersionFunction = uint32_t (*)(void);
    using ExpressionCreateFunction = int32_t (*)(const tqex_expression_instruction *, int64_t,
                                                  const tqex_expression_output_spec *, int64_t,
                                                  tqex_expression_program **, char *, size_t);
    using ExpressionEvaluateBatchFunction = int32_t (*)(const tqex_expression_program *,
                                                        tqex_batch_state *, const int32_t *, int64_t,
                                                        int32_t *, int64_t, char *, size_t);
    using ExpressionDestroyFunction = void (*)(tqex_expression_program *);
    using FusedExpressionVersionFunction = uint32_t (*)(void);
    using FusedExpressionCreateFunction = int32_t (*)(
        const tqex_filter_clause *, int64_t, int32_t,
        const tqex_expression_instruction *, int64_t,
        const tqex_expression_output_spec *, int64_t,
        tqex_fused_expression_program **, char *, size_t);
    using FusedExpressionEvaluateBatchFunction = int32_t (*)(
        tqex_fused_expression_program *, tqex_batch_state *, const int32_t *, int64_t,
        const int32_t *, int64_t, int32_t *, int64_t, char *, size_t);
    using FusedExpressionDestroyFunction = void (*)(tqex_fused_expression_program *);
    using StringDistinctVersionFunction = uint32_t (*)(void);
    using StringDistinctAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using StringDistinctCreateFunction = int32_t (*)(int32_t, tqex_string_distinct_state **,
                                                     char *, size_t);
    using StringDistinctUpdateBatchFunction = int32_t (*)(tqex_string_distinct_state *,
                                                          const tqex_batch_state *, int32_t,
                                                          char *, size_t);
    using StringDistinctFinalizeFunction = int32_t (*)(const tqex_string_distinct_state *,
                                                       int64_t *, char *, size_t);
    using StringDistinctDestroyFunction = void (*)(tqex_string_distinct_state *);
    using StringVersionFunction = uint32_t (*)(void);
    using StringCreateFunction = int32_t (*)(const tqex_string_predicate *, int32_t,
                                             tqex_string_state **, char *, size_t);
    using StringEvaluateBatchFunction = int32_t (*)(const tqex_string_state *, tqex_batch_state *,
                                                     int32_t, char *, size_t);
    using StringEvaluateDictionaryBatchFunction = int32_t (*)(
        const tqex_string_state *, tqex_string_dictionary_state *,
        tqex_batch_state *, int32_t, int64_t, int32_t *, char *, size_t);
    using StringAppendBoolFunction = int32_t (*)(const tqex_string_state *, tqex_batch_state *,
                                                 int32_t, int32_t *, char *, size_t);
    using StringDestroyFunction = void (*)(tqex_string_state *);
    using StringTransformVersionFunction = uint32_t (*)(void);
    using StringTransformAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using StringTransformCreateFunction = int32_t (*)(
        const tqex_string_transform_spec *, int32_t,
        tqex_string_transform_state **, char *, size_t);
    using StringTransformEvaluateBatchFunction = int32_t (*)(
        const tqex_string_transform_state *, tqex_batch_state *, int32_t,
        int32_t *, char *, size_t);
    using StringTransformEvaluateDictionaryBatchFunction = int32_t (*)(
        const tqex_string_transform_state *, tqex_string_dictionary_state *,
        tqex_batch_state *, int32_t, int64_t, int32_t *, int32_t *, char *,
        size_t);
    using StringTransformPrepareDictionaryResultFunction = int32_t (*)(
        const tqex_string_transform_state *, tqex_string_dictionary_state *,
        const tqex_batch_state *, int32_t, int64_t,
        tqex_string_transform_dictionary_result **, char *, size_t);
    using StringTransformDictionaryApplyBatchFunction = int32_t (*)(
        const tqex_string_transform_dictionary_result *, tqex_batch_state *,
        int32_t, int32_t *, char *, size_t);
    using StringTransformDictionaryInfoFunction = int32_t (*)(
        const tqex_string_transform_dictionary_result *,
        tqex_string_transform_dictionary_info *, char *, size_t);
    using StringTransformDictionaryExportSelectedFunction = int32_t (*)(
        const tqex_string_transform_dictionary_result *, const int32_t *,
        const uint8_t *, int64_t, int64_t,
        tqex_string_transform_dictionary_selected_export **, char *, size_t);
    using StringTransformDictionarySelectedViewFunction = int32_t (*)(
        const tqex_string_transform_dictionary_selected_export *,
        tqex_string_transform_dictionary_selected_view *, char *, size_t);
    using StringTransformDictionarySelectedDestroyFunction = void (*)(
        tqex_string_transform_dictionary_selected_export *);
    using StringTransformDictionaryResultDestroyFunction = void (*)(
        tqex_string_transform_dictionary_result *);
    using StringTransformDestroyFunction = void (*)(tqex_string_transform_state *);
    using StringCaseVersionFunction = uint32_t (*)(void);
    using StringCaseAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using StringCaseCreateFunction = int32_t (*)(
        int32_t, tqex_string_case_state **, char *, size_t);
    using StringCaseEvaluateBatchFunction = int32_t (*)(
        const tqex_string_case_state *, tqex_batch_state *, int32_t, int32_t,
        int32_t, int32_t *, char *, size_t);
    using StringCasePrepareDictionaryResultFunction = int32_t (*)(
        const tqex_string_case_state *, tqex_string_dictionary_state *,
        const tqex_batch_state *, int32_t,
        const tqex_string_case_literal *, int64_t,
        tqex_string_case_dictionary_result **, char *, size_t);
    using StringCaseDictionaryApplyBatchFunction = int32_t (*)(
        const tqex_string_case_dictionary_result *, tqex_batch_state *,
        int32_t, int32_t, int32_t *, char *, size_t);
    using StringCaseDictionaryInfoFunction = int32_t (*)(
        const tqex_string_case_dictionary_result *,
        tqex_string_case_dictionary_info *, char *, size_t);
    using StringCaseDictionaryExportSelectedFunction = int32_t (*)(
        const tqex_string_case_dictionary_result *, const int32_t *,
        const uint8_t *, int64_t, int64_t,
        tqex_string_case_dictionary_selected_export **, char *, size_t);
    using StringCaseDictionarySelectedViewFunction = int32_t (*)(
        const tqex_string_case_dictionary_selected_export *,
        tqex_string_case_dictionary_selected_view *, char *, size_t);
    using StringCaseDictionarySelectedDestroyFunction = void (*)(
        tqex_string_case_dictionary_selected_export *);
    using StringCaseDictionaryResultDestroyFunction = void (*)(
        tqex_string_case_dictionary_result *);
    using StringCaseDestroyFunction = void (*)(tqex_string_case_state *);
    using HashJoinVersionFunction = uint32_t (*)(void);
    using HashJoinAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using HashJoinExecuteBatchProjectFunction = int32_t (*)(
        const tqex_batch_state *, const int32_t *, int64_t, const int32_t *, int64_t,
        const tqex_batch_state *, const int32_t *, int64_t, const int32_t *, int64_t,
        tqex_batch_state **, tqex_hash_join_result *, char *, size_t);
    using HashJoinStateCreateFunction = int32_t (*)(
        const int32_t *, int64_t, int32_t, int32_t, int64_t, int64_t, int32_t,
        tqex_hash_join_state **, char *, size_t);
    using HashJoinStateCreateBoundedFunction = int32_t (*)(
        const int32_t *, int64_t, int32_t, int32_t, int64_t, int64_t,
        int64_t, int32_t, tqex_hash_join_state **, char *, size_t);
    using HashJoinStateCreateBuildOutputBoundedFunction = int32_t (*)(
        const int32_t *, int64_t, int32_t, int32_t, int64_t, int64_t,
        int64_t, int32_t, tqex_hash_join_state **, char *, size_t);
    using HashJoinStateBuildUpdateBatchFunction = int32_t (*)(
        tqex_hash_join_state *, const tqex_batch_state *, const int32_t *, int64_t,
        const int32_t *, int64_t, char *, size_t);
    using HashJoinStateFinalizeBuildFunction = int32_t (*)(
        tqex_hash_join_state *, char *, size_t);
    using HashJoinStateProbeBatchProjectFunction = int32_t (*)(
        const tqex_hash_join_state *, const tqex_batch_state *, const int32_t *, int64_t,
        const int32_t *, int64_t, int32_t, int32_t, tqex_batch_state **,
        tqex_hash_join_result *, char *, size_t);
    using HashJoinStateProbeBatchProjectBoundedFunction = int32_t (*)(
        const tqex_hash_join_state *, const tqex_batch_state *,
        const int32_t *, int64_t, const int32_t *, int64_t, int32_t, int32_t,
        int64_t, int64_t, int64_t, tqex_batch_state **,
        tqex_hash_join_result *, char *, size_t);
    using HashJoinStateAccumulateBuildMatchesFunction = int32_t (*)(
        tqex_hash_join_state *, const tqex_batch_state *, const int32_t *,
        int64_t, int64_t, int64_t, tqex_hash_join_result *, char *, size_t);
    using HashJoinStateFinalizeBuildMatchesFunction = int32_t (*)(
        tqex_hash_join_state *, tqex_hash_join_result *, char *, size_t);
    using HashJoinStateProjectMatchedBuildWindowFunction = int32_t (*)(
        const tqex_hash_join_state *, int64_t, int64_t, int64_t, int64_t,
        tqex_batch_state **, int64_t *, int64_t *, int64_t *, char *, size_t);
    using HashJoinStateCountFunction = int64_t (*)(const tqex_hash_join_state *);
    using HashJoinStateDestroyFunction = void (*)(tqex_hash_join_state *);
    using SortVersionFunction = uint32_t (*)(void);
    using SortAvailableFunction = int32_t (*)(int32_t, char *, size_t);
    using SortRowIndicesFunction = int32_t (*)(const tqex_sort_key_spec *, int64_t, int64_t, int64_t,
                                               int64_t, int32_t, int64_t *, int64_t, int64_t *,
                                               char *, size_t);
    using SortRowIndicesBatchFunction = int32_t (*)(const tqex_batch_state *,
                                                    const tqex_sort_batch_key_spec *, int64_t,
                                                    int64_t, int64_t, int64_t *, int64_t, int64_t *,
                                                    char *, size_t);
    using BoundedSortRowIndicesBatchFunction = int32_t (*)(
        const tqex_batch_state *, const tqex_sort_batch_key_spec *, int64_t,
        int64_t, int64_t, int64_t *, int64_t, int64_t *, char *, size_t);
    using RowTopNBindDictionaryFunction = int32_t (*)(
        tqex_row_topn_state *, int32_t,
        const tqex_string_dictionary_state *, char *, size_t);

    NativeAggregateBackend() = default; // Value-initialized metadata-only handle; full operations go through Full().
    NativeAggregateBackend(void *handle_p, CreateFunction create_p, UpdateFunction update_p,
                           UpdateBatchFunction update_batch_p,
                           UpdateManyBatchFunction update_many_batch_p,
                           FinalizeFunction finalize_p,
                           DestroyFunction destroy_p, BatchCreateFunction batch_create_p,
                           BatchAddColumnFunction batch_add_column_p,
                           BatchAppendScalarFunction batch_append_scalar_p,
                           BatchAddStringColumnFunction batch_add_string_column_p,
                           BatchDestroyFunction batch_destroy_p, BatchRowCountFunction batch_row_count_p,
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
                           GroupedUpdateManyBatchFunction grouped_update_many_batch_p,
                           GroupedGatherBatchFunction grouped_gather_batch_p,
                           GroupedGatherSumGreaterThanBatchFunction
                               grouped_gather_sum_greater_than_batch_p,
                           GroupedFinalizeFunction grouped_finalize_p,
                           GroupedSelectTopNFunction grouped_select_topn_p,
                           GroupedSelectFilteredTopNFunction grouped_select_filtered_topn_p,
                           GroupedEstimateOrderedTopNWorkspaceFunction
                               grouped_estimate_ordered_topn_workspace_p,
                           GroupedSelectOrderedTopNFunction
                               grouped_select_ordered_topn_p,
                           GroupedFinalizeSelectedFunction grouped_finalize_selected_p,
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
                           GroupedStringMinCreateFunction grouped_string_min_create_p,
                           GroupedStringMinReserveFunction grouped_string_min_reserve_p,
                           GroupedStringMinUpdateBatchFunction grouped_string_min_update_batch_p,
                           GroupedStringMinFinalizeSelectedFunction
                               grouped_string_min_finalize_selected_p,
                           GroupedStringMinDestroyFunction grouped_string_min_destroy_p,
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
                           GroupKeyCreateBoundedFunction group_key_create_bounded_p,
                           GroupKeyEncodeBatchFunction group_key_encode_batch_p,
                           GroupKeyLookupBatchFunction group_key_lookup_batch_p,
                           GroupKeyActiveGroupCountFunction group_key_active_group_count_p,
                           GroupKeyNullGroupIdFunction group_key_null_group_id_p,
                           GroupKeyPayloadBytesFunction group_key_current_payload_bytes_p,
                           GroupKeyPayloadBytesFunction group_key_peak_payload_bytes_p,
                           GroupKeySelectTopNFunction group_key_select_topn_p,
                           GroupKeyExportDenseKeysFunction group_key_export_dense_keys_p,
                           GroupKeyExportDenseStringsFunction group_key_export_dense_strings_p,
                           GroupKeyDestroyFunction group_key_destroy_p,
                           CompositeGroupKeyVersionFunction composite_group_key_version_p,
                           CompositeGroupKeyAvailableFunction composite_group_key_available_p,
                           CompositeGroupKeyCreateFunction composite_group_key_create_p,
                           CompositeGroupKeyCreateBoundedFunction
                               composite_group_key_create_bounded_p,
                           CompositeGroupKeyEncodeBatchFunction composite_group_key_encode_batch_p,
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
                           CompositeGroupKeyDestroyFunction composite_group_key_destroy_p,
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
                           LinearCreateFilteredFunction linear_create_filtered_p,
                           LinearUpdateFunction linear_update_p,
                           LinearUpdateBatchFunction linear_update_batch_p,
                           LinearUpdateBatchFilteredFunction linear_update_batch_filtered_p,
                           LinearFinalizeFunction linear_finalize_p,
                           LinearDestroyFunction linear_destroy_p,
                           DecimalAffineCreateFunction decimal_affine_create_p,
                           DecimalAffineUpdateBatchFunction decimal_affine_update_batch_p,
                           DecimalAffineFinalizeFunction decimal_affine_finalize_p,
                           DecimalAffineDestroyFunction decimal_affine_destroy_p,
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
                           StringTransformCreateFunction string_transform_create_p,
                           StringTransformEvaluateBatchFunction
                               string_transform_evaluate_batch_p,
                           StringTransformEvaluateDictionaryBatchFunction
                               string_transform_evaluate_dictionary_batch_p,
                           StringTransformDestroyFunction string_transform_destroy_p,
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
                           HashJoinStateFinalizeBuildFunction hash_join_state_finalize_build_p,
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
                           HashJoinStateCountFunction hash_join_state_build_row_count_p,
                           HashJoinStateCountFunction
                               hash_join_state_allocated_build_capacity_p,
                           HashJoinStateCountFunction hash_join_state_index_run_count_p,
                           HashJoinStateCountFunction
                               hash_join_state_current_payload_bytes_p,
                           HashJoinStateCountFunction
                               hash_join_state_peak_payload_bytes_p,
                           HashJoinStateDestroyFunction hash_join_state_destroy_p,
                           SortRowIndicesFunction sort_row_indices_p,
                           SortRowIndicesBatchFunction sort_row_indices_batch_p,
                           BoundedSortRowIndicesBatchFunction
                               bounded_sort_row_indices_batch_p,
                           RowTopNBindDictionaryFunction
                               row_topn_bind_dictionary_p,
                           int32_t device_index_p, string path_p);

    void *handle;
    CreateFunction create;
    UpdateFunction update;
    UpdateBatchFunction update_batch;
    UpdateManyBatchFunction update_many_batch;
    FinalizeFunction finalize;
    DestroyFunction destroy;
    BatchCreateFunction batch_create;
    BatchAddColumnFunction batch_add_column;
    BatchAppendScalarFunction batch_append_scalar;
    BatchAddStringColumnFunction batch_add_string_column;
    BatchDestroyFunction batch_destroy;
    BatchRowCountFunction batch_row_count;
    BatchColumnCountFunction batch_column_count;
    BatchDeviceIndexFunction batch_device_index;
    BatchExportSelectionFunction batch_export_selection;
    BatchResetSelectionFunction batch_reset_selection;
    BatchIntersectSelectionBoolSlotFunction batch_intersect_selection_bool_slot;
    DictionaryCountOnceExportOrderedWindowFunction
        dictionary_count_once_export_ordered_window;
    NumericPairCountWindowExportFunction
        numeric_pair_count_window_export = nullptr;
    MultiKeyCountOnceExportFunction multi_key_count_once_export = nullptr;
    TemporalCountOnceExportFunction temporal_count_once_export = nullptr;
    StringDictionaryVersionFunction string_dictionary_version;
    StringDictionaryAvailableFunction string_dictionary_available;
    StringDictionaryCreateFunction string_dictionary_create;
    StringDictionaryUpdateBatchFunction string_dictionary_update_batch;
    StringDictionaryFinalizeFunction string_dictionary_finalize;
    StringDictionaryAttachBatchFunction string_dictionary_attach_batch;
    StringDictionaryEstimateLivePayloadFunction
        string_dictionary_estimate_live_payload;
    StringDictionaryDomainInfoFunction string_dictionary_domain_info;
    StringDictionaryExportSelectedFunction string_dictionary_export_selected;
    StringDictionarySelectedViewFunction string_dictionary_selected_view;
    StringDictionarySelectedDestroyFunction string_dictionary_selected_destroy;
    StringDictionaryInt32MetricFunction string_dictionary_phase;
    StringDictionaryInt32MetricFunction string_dictionary_device_index;
    StringDictionaryInt64MetricFunction string_dictionary_row_count;
    StringDictionaryInt64MetricFunction string_dictionary_category_count;
    StringDictionaryInt64MetricFunction string_dictionary_current_string_bytes;
    StringDictionaryInt64MetricFunction
        string_dictionary_current_live_payload_bytes;
    StringDictionaryInt64MetricFunction
        string_dictionary_peak_live_payload_bytes;
    StringDictionaryDestroyFunction string_dictionary_destroy;
    GroupedCreateFunction grouped_create;
    GroupedCreateBoundedFunction grouped_create_bounded;
    GroupedReserveFunction grouped_reserve;
    GroupedCountFunction grouped_active_group_count;
    GroupedCountFunction grouped_allocated_group_capacity;
    GroupedCountFunction grouped_max_group_count;
    GroupedUpdateFunction grouped_update;
    GroupedUpdateBatchFunction grouped_update_batch;
    GroupedUpdateManyBatchFunction grouped_update_many_batch;
    GroupedGatherBatchFunction grouped_gather_batch;
    GroupedGatherSumGreaterThanBatchFunction
        grouped_gather_sum_greater_than_batch;
    GroupedFinalizeFunction grouped_finalize;
    GroupedSelectTopNFunction grouped_select_topn;
    GroupedSelectFilteredTopNFunction grouped_select_filtered_topn;
    GroupedEstimateOrderedTopNWorkspaceFunction
        grouped_estimate_ordered_topn_workspace;
    GroupedSelectOrderedTopNFunction grouped_select_ordered_topn;
    GroupedFinalizeSelectedFunction grouped_finalize_selected;
    GroupedDistinctOnceCreateBatchFunction grouped_distinct_once_create_batch;
    GroupedDistinctOnceGroupCountFunction grouped_distinct_once_group_count;
    GroupedDistinctOnceExportCountOrderedFunction
        grouped_distinct_once_export_count_ordered;
    GroupedDistinctOnceDestroyFunction grouped_distinct_once_destroy;
    GroupedDictionaryDistinctOnceCreateBatchFunction
        grouped_dictionary_distinct_once_create_batch;
    GroupedDictionaryDistinctOnceRowCountFunction
        grouped_dictionary_distinct_once_row_count;
    GroupedDictionaryDistinctOnceExportCountFunction
        grouped_dictionary_distinct_once_export_count;
    GroupedDictionaryDistinctOnceDestroyFunction
        grouped_dictionary_distinct_once_destroy;
    GroupedDestroyFunction grouped_destroy;
    GroupedTopNPipelineCreateFunction grouped_topn_pipeline_create;
    GroupedTopNPipelinePrepareFunction grouped_topn_pipeline_prepare;
    GroupedTopNPipelineStateFunction grouped_topn_pipeline_capture;
    GroupedTopNPipelineStateFunction grouped_topn_pipeline_replay;
    GroupedTopNPipelineExportFunction grouped_topn_pipeline_export;
    GroupedTopNPipelineMetricsFunction grouped_topn_pipeline_metrics;
    GroupedTopNPipelineDestroyFunction grouped_topn_pipeline_destroy;
    GroupedStringMinCreateFunction grouped_string_min_create;
    GroupedStringMinReserveFunction grouped_string_min_reserve;
    GroupedStringMinUpdateBatchFunction grouped_string_min_update_batch;
    GroupedStringMinFinalizeSelectedFunction grouped_string_min_finalize_selected;
    GroupedStringMinDestroyFunction grouped_string_min_destroy;
    GroupKeyVersionFunction group_key_version;
    GroupKeyAvailableFunction group_key_available;
    GroupKeyUniqueCountCreateBatchFunction group_key_unique_count_create_batch;
    GroupKeyUniqueCountCreateProvenZeroBasedDomainFunction
        group_key_unique_count_create_batch_proven_zero_based_domain;
    GroupKeyUniqueCountValidGroupCountFunction
        group_key_unique_count_valid_group_count;
    GroupKeyUniqueCountHasNullFunction group_key_unique_count_has_null;
    GroupKeyUniqueCountNullCountFunction group_key_unique_count_null_count;
    GroupKeyUniqueCountExportFunction group_key_unique_count_export;
    GroupKeyUniqueCountExportOrderedFunction
        group_key_unique_count_export_ordered;
    GroupKeyUniqueCountExportOrderedWindowFunction
        group_key_unique_count_export_ordered_window;
    GroupKeyUniqueCountDestroyFunction group_key_unique_count_destroy;
    GroupKeyCreateFunction group_key_create;
    GroupKeyCreateBoundedFunction group_key_create_bounded;
    GroupKeyEncodeBatchFunction group_key_encode_batch;
    GroupKeyLookupBatchFunction group_key_lookup_batch;
    GroupKeyActiveGroupCountFunction group_key_active_group_count;
    GroupKeyNullGroupIdFunction group_key_null_group_id;
    GroupKeyPayloadBytesFunction group_key_current_payload_bytes;
    GroupKeyPayloadBytesFunction group_key_peak_payload_bytes;
    GroupKeySelectTopNFunction group_key_select_topn;
    GroupKeyExportDenseKeysFunction group_key_export_dense_keys;
    GroupKeyExportDenseStringsFunction group_key_export_dense_strings;
    GroupKeyDestroyFunction group_key_destroy;
    CompositeGroupKeyVersionFunction composite_group_key_version;
    CompositeGroupKeyAvailableFunction composite_group_key_available;
    CompositeGroupKeyCreateFunction composite_group_key_create;
    CompositeGroupKeyCreatePackedMixedFunction
        composite_group_key_create_packed_mixed = nullptr;
    CompositeGroupKeyCreateBoundedFunction composite_group_key_create_bounded;
    CompositeGroupKeyEncodeBatchFunction composite_group_key_encode_batch;
    CompositeGroupKeyActiveGroupCountFunction composite_group_key_active_group_count;
    CompositeGroupKeyCountFunction composite_group_key_current_string_bytes;
    CompositeGroupKeyCountFunction composite_group_key_current_payload_bytes;
    CompositeGroupKeyCountFunction composite_group_key_peak_payload_bytes;
    CompositeGroupKeyExportDenseComponentFunction composite_group_key_export_dense_component;
    CompositeGroupKeyExportDenseStringComponentFunction
        composite_group_key_export_dense_string_component;
    CompositeGroupKeyExportSelectedDenseComponentFunction
        composite_group_key_export_selected_dense_component;
    CompositeGroupKeyExportSelectedDenseStringComponentFunction
        composite_group_key_export_selected_dense_string_component;
    CompositeGroupKeyExportSelectedDenseDictionaryCodesFunction
        composite_group_key_export_selected_dense_dictionary_codes = nullptr;
    CompositeGroupKeyDestroyFunction composite_group_key_destroy;
    RepresentativePayloadCreateFunction representative_payload_create;
    RepresentativePayloadCaptureFunction representative_payload_capture;
    RepresentativePayloadFinalizeValidationFunction
        representative_payload_finalize_validation;
    RepresentativePayloadCountFunction
        representative_payload_active_group_count;
    RepresentativePayloadCountFunction
        representative_payload_current_string_bytes;
    RepresentativePayloadCountFunction
        representative_payload_current_live_payload_bytes;
    RepresentativePayloadCountFunction
        representative_payload_peak_live_payload_bytes;
    RepresentativePayloadExportDenseComponentFunction
        representative_payload_export_dense_component;
    RepresentativePayloadExportDenseStringComponentFunction
        representative_payload_export_dense_string_component;
    RepresentativePayloadExportSelectedFunction
        representative_payload_export_selected;
    RepresentativePayloadSelectedExportComponentViewFunction
        representative_payload_selected_export_component_view;
    RepresentativePayloadSelectedExportDestroyFunction
        representative_payload_selected_export_destroy;
    RepresentativePayloadDestroyFunction representative_payload_destroy;
    LinearCreateFunction linear_create;
    LinearCreateFilteredFunction linear_create_filtered;
    LinearUpdateFunction linear_update;
    LinearUpdateBatchFunction linear_update_batch;
    LinearUpdateBatchFilteredFunction linear_update_batch_filtered;
    LinearFinalizeFunction linear_finalize;
    LinearDestroyFunction linear_destroy;
    DecimalAffineCreateFunction decimal_affine_create;
    DecimalAffineUpdateBatchFunction decimal_affine_update_batch;
    DecimalAffineFinalizeFunction decimal_affine_finalize;
    DecimalAffineDestroyFunction decimal_affine_destroy;
    FilterCreateFunction filter_create;
    FilterEvaluateBatchFunction filter_evaluate_batch;
    FilterDestroyFunction filter_destroy;
    ExpressionCreateFunction expression_create;
    ExpressionEvaluateBatchFunction expression_evaluate_batch;
    ExpressionDestroyFunction expression_destroy;
    FusedExpressionVersionFunction fused_expression_version;
    FusedExpressionCreateFunction fused_expression_create;
    FusedExpressionEvaluateBatchFunction fused_expression_evaluate_batch;
    FusedExpressionDestroyFunction fused_expression_destroy;
    StringDistinctCreateFunction string_distinct_create;
    StringDistinctUpdateBatchFunction string_distinct_update_batch;
    StringDistinctFinalizeFunction string_distinct_finalize;
    StringDistinctDestroyFunction string_distinct_destroy;
    StringCreateFunction string_create;
    StringEvaluateBatchFunction string_evaluate_batch;
    StringEvaluateDictionaryBatchFunction string_evaluate_dictionary_batch;
    StringAppendBoolFunction string_append_bool;
    StringDestroyFunction string_destroy;
    StringTransformCreateFunction string_transform_create;
    StringTransformEvaluateBatchFunction string_transform_evaluate_batch;
    StringTransformEvaluateDictionaryBatchFunction
        string_transform_evaluate_dictionary_batch;
    StringTransformPrepareDictionaryResultFunction
        string_transform_prepare_dictionary_result = nullptr;
    StringTransformDictionaryApplyBatchFunction
        string_transform_dictionary_apply_codes_batch = nullptr;
    StringTransformDictionaryApplyBatchFunction
        string_transform_dictionary_apply_source_lengths_batch = nullptr;
    StringTransformDictionaryInfoFunction
        string_transform_dictionary_result_info = nullptr;
    StringTransformDictionaryExportSelectedFunction
        string_transform_dictionary_export_selected = nullptr;
    StringTransformDictionarySelectedViewFunction
        string_transform_dictionary_selected_view = nullptr;
    StringTransformDictionarySelectedDestroyFunction
        string_transform_dictionary_selected_destroy = nullptr;
    StringTransformDictionaryResultDestroyFunction
        string_transform_dictionary_result_destroy = nullptr;
    StringTransformDestroyFunction string_transform_destroy;
    StringCaseCreateFunction string_case_create;
    StringCaseEvaluateBatchFunction string_case_evaluate_batch;
    StringCasePrepareDictionaryResultFunction
        string_case_prepare_dictionary_result = nullptr;
    StringCaseDictionaryApplyBatchFunction
        string_case_dictionary_apply_codes_batch = nullptr;
    StringCaseDictionaryInfoFunction
        string_case_dictionary_result_info = nullptr;
    StringCaseDictionaryExportSelectedFunction
        string_case_dictionary_export_selected = nullptr;
    StringCaseDictionarySelectedViewFunction
        string_case_dictionary_selected_view = nullptr;
    StringCaseDictionarySelectedDestroyFunction
        string_case_dictionary_selected_destroy = nullptr;
    StringCaseDictionaryResultDestroyFunction
        string_case_dictionary_result_destroy = nullptr;
    StringCaseDestroyFunction string_case_destroy;
    HashJoinVersionFunction hash_join_version;
    HashJoinAvailableFunction hash_join_available;
    HashJoinExecuteBatchProjectFunction hash_join_execute_batch_project;
    HashJoinStateCreateFunction hash_join_state_create;
    HashJoinStateCreateBoundedFunction hash_join_state_create_bounded;
    HashJoinStateCreateBuildOutputBoundedFunction
        hash_join_state_create_build_output_bounded;
    HashJoinStateBuildUpdateBatchFunction hash_join_state_build_update_batch;
    HashJoinStateFinalizeBuildFunction hash_join_state_finalize_build;
    HashJoinStateProbeBatchProjectFunction hash_join_state_probe_batch_project;
    HashJoinStateProbeBatchProjectBoundedFunction
        hash_join_state_probe_batch_project_bounded;
    HashJoinStateAccumulateBuildMatchesFunction
        hash_join_state_accumulate_build_matches;
    HashJoinStateFinalizeBuildMatchesFunction
        hash_join_state_finalize_build_matches;
    HashJoinStateProjectMatchedBuildWindowFunction
        hash_join_state_project_matched_build_window;
    HashJoinStateCountFunction hash_join_state_build_row_count;
    HashJoinStateCountFunction hash_join_state_allocated_build_capacity;
    HashJoinStateCountFunction hash_join_state_index_run_count;
    HashJoinStateCountFunction hash_join_state_current_payload_bytes;
    HashJoinStateCountFunction hash_join_state_peak_payload_bytes;
    HashJoinStateDestroyFunction hash_join_state_destroy;
    SortRowIndicesFunction sort_row_indices;
    SortRowIndicesBatchFunction sort_row_indices_batch;
    BoundedSortRowIndicesBatchFunction bounded_sort_row_indices_batch;
    RowTopNBindDictionaryFunction row_topn_bind_dictionary;
    int32_t device_index;
    string path;
};

int32_t ResolveNativeAggregateDevice(const string &device, string &error);

} // namespace tqex
} // namespace duckdb
