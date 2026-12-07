// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <future>
#include <memory>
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
struct CAbiBridgeSymbols;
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

} // namespace tqex
} // namespace duckdb
