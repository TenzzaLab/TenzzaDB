// SPDX-License-Identifier: Apache-2.0
// Modular resident GPU leaf multi-aggregate / Top-N subtree matcher & executor
// integrated cleanly into FragmentPushdown::RewriteMixedMode and PhysicalGpuFragmentSource.
// Schema-agnostic, strict -std=c++11, zero LibTorch dependency.
#pragma once

#include "tqex_gpu_column_store_c_api.h"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/logical_operator.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace duckdb {

class ClientContext;
class ExecutionContext;

namespace tqex {

class TqexClientContextState;

struct SubtreeMultiAggColRef {
    uint32_t storage_oid;
    LogicalType logical_type;

    SubtreeMultiAggColRef() : storage_oid(0) {}
};

enum class SubtreeMultiAggKeyWrapperKind : uint8_t {
    NONE = 0,
    COMPRESS_INTEGRAL = 1,
    CASE_MAP = 2,
};

struct SubtreeMultiAggKeyOutput {
    tqex_gpu_store::TqexGpuMultiAggKey gpu_key;
    LogicalType col_type;
    LogicalType output_type;
    SubtreeMultiAggKeyWrapperKind wrapper_kind;
    int64_t compress_min_val;
    Value case_true_val;
    Value case_false_val;

    SubtreeMultiAggKeyOutput()
        : gpu_key(),
          wrapper_kind(SubtreeMultiAggKeyWrapperKind::NONE),
          compress_min_val(0) {}
};

struct SubtreeMultiAggAggOutput {
    tqex_gpu_store::TqexGpuMultiAggSpec gpu_agg;
    LogicalType col_type;
    LogicalType output_type;
    bool null_on_empty;
    bool compress_integral;
    int64_t compress_min_val;

    SubtreeMultiAggAggOutput()
        : gpu_agg(),
          null_on_empty(true),
          compress_integral(false),
          compress_min_val(0) {}
};

struct SubtreeMultiAggTopNSlot {
    bool is_count;
    LogicalType output_type;
    bool compress_integral;
    int64_t compress_min_val;

    SubtreeMultiAggTopNSlot()
        : is_count(false), compress_integral(false), compress_min_val(0) {}
};

struct FragmentSubtreeMultiAggSpec {
    unique_ptr<FunctionData> bind_data;
    string table_name;
    uint64_t expected_row_count;

    // Pattern B (TOP_N over single-key COUNT(*)) vs Pattern A (general grouped fixed multi-agg)
    bool is_topn_count;
    uint32_t topn_limit;
    uint32_t topn_offset;
    bool topn_has_filter_ne;
    int64_t topn_filter_ne_val;
    uint32_t topn_key_storage_oid;
    LogicalType topn_key_col_type;
    vector<SubtreeMultiAggTopNSlot> topn_outputs;

    // Deduplicated fixed columns required from the read-only base table
    vector<SubtreeMultiAggColRef> required_cols;

    // Pattern A specs (also populated for Pattern B so multi-agg / CPU fallback is unified)
    vector<tqex_gpu_store::TqexGpuMultiAggFilter> filters;
    vector<LogicalType> filter_col_types;
    vector<SubtreeMultiAggKeyOutput> keys;
    vector<SubtreeMultiAggAggOutput> aggs;

    FragmentSubtreeMultiAggSpec()
        : expected_row_count(0),
          is_topn_count(false),
          topn_limit(0),
          topn_offset(0),
          topn_has_filter_ne(false),
          topn_filter_ne_val(0),
          topn_key_storage_oid(0) {}
};

// Inspects `op` to determine if it is an eligible read-only leaf multi-agg or Top-N subtree
// meeting the configured row-count threshold (`TQEX_GPU_SUBTREE_MIN_ROWS`).
bool TryMatchLeafSubtreeMultiAgg(ClientContext &context, LogicalOperator &op,
                                 shared_ptr<const FragmentSubtreeMultiAggSpec> &spec_out,
                                 vector<ColumnBinding> &bindings_out,
                                 vector<LogicalType> &types_out,
                                 idx_t &estimated_rows_out);

// Executes a matched leaf resident GPU multi-aggregate / Top-N subtree via
// FastGpuColumnStoreAPI() (`res_grouped_fixed_multi_agg`, `res_distinct_i64`,
// `res_fixed_count_topn`), with fail-safe in-process CPU fallback on VRAM exhaustion/error.
void ExecuteFragmentSubtreeMultiAgg(ExecutionContext &exec_ctx,
                                    const FragmentSubtreeMultiAggSpec &spec,
                                    ColumnDataCollection &out_collection,
                                    bool &used_cpu_fallback_out,
                                    TqexClientContextState *hook_state);

} // namespace tqex
} // namespace duckdb
