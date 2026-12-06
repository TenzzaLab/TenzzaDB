// SPDX-License-Identifier: Apache-2.0
// General DuckDB logical/physical subtree pushdown onto the resident GPU column store.
// Schema-agnostic: inspects only standard DuckDB post-optimizer logical operators and
// fixed-width column types; never encodes table, column, or benchmark identities.
#pragma once

#include "tqex_gpu_column_store_c_api.h"

#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"

namespace duckdb {
namespace tqex {

class TqexClientContextState;

struct TqexSubtreeColumnRef {
    uint32_t storage_oid = 0;
    LogicalType logical_type;
};

enum class TqexSubtreeKeyWrapperKind : uint8_t {
    NONE = 0,
    COMPRESS_INTEGRAL = 1,
    CASE_MAP = 2,
};

struct TqexSubtreeKeyOutput {
    tqex_gpu_store::TqexGpuMultiAggKey gpu_key {};
    LogicalType col_type;
    LogicalType output_type;
    TqexSubtreeKeyWrapperKind wrapper_kind = TqexSubtreeKeyWrapperKind::NONE;
    int64_t compress_min_val = 0;
    Value case_true_val;
    Value case_false_val;
};

struct TqexSubtreeAggOutput {
    tqex_gpu_store::TqexGpuMultiAggSpec gpu_agg {};
    LogicalType col_type;
    LogicalType output_type;
    bool null_on_empty = true;
    bool compress_integral = false;
    int64_t compress_min_val = 0;
};

struct TqexSubtreeTopNOutputSlot {
    bool is_count = false;
    LogicalType output_type;
    bool compress_integral = false;
    int64_t compress_min_val = 0;
};

struct TqexSubtreeSpec {
    unique_ptr<FunctionData> bind_data;
    string table_name;
    uint64_t expected_row_count = 0;

    // Pattern B (TOP_N over single-key COUNT(*)) vs Pattern A (general grouped fixed multi-agg)
    bool is_topn_count = false;
    uint32_t topn_limit = 0;
    uint32_t topn_offset = 0;
    bool topn_has_filter_ne = false;
    int64_t topn_filter_ne_val = 0;
    uint32_t topn_key_storage_oid = 0;
    LogicalType topn_key_col_type;
    vector<TqexSubtreeTopNOutputSlot> topn_outputs;

    // Deduplicated set of fixed columns needed from the read-only base table
    vector<TqexSubtreeColumnRef> required_cols;

    // Pattern A specs (also populated for Pattern B so multi-agg / CPU fallback is unified)
    vector<tqex_gpu_store::TqexGpuMultiAggFilter> filters;
    vector<LogicalType> filter_col_types;
    vector<TqexSubtreeKeyOutput> keys;
    vector<TqexSubtreeAggOutput> aggs;
};

class LogicalTqexSubtree : public LogicalExtensionOperator {
public:
    LogicalTqexSubtree(vector<ColumnBinding> output_bindings_p,
                       vector<LogicalType> output_types_p,
                       idx_t estimated_rows_p,
                       shared_ptr<const TqexSubtreeSpec> spec_p,
                       shared_ptr<TqexClientContextState> hook_state_p);

    PhysicalOperator &CreatePlan(ClientContext &context,
                                 PhysicalPlanGenerator &planner) override;

    vector<ColumnBinding> GetColumnBindings() override;
    void ResolveColumnBindings(ColumnBindingResolver &res,
                               vector<ColumnBinding> &bindings) override;
    vector<idx_t> GetTableIndex() const override;
    idx_t EstimateCardinality(ClientContext &context) override;
    string GetName() const override;
    string GetExtensionName() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;
    bool SupportSerialization() const override {
        return false;
    }

protected:
    void ResolveTypes() override;

private:
    vector<ColumnBinding> output_bindings;
    vector<LogicalType> output_types;
    idx_t estimated_rows;
    shared_ptr<const TqexSubtreeSpec> spec;
    shared_ptr<TqexClientContextState> hook_state;
};

class PhysicalTqexSubtree : public PhysicalOperator {
public:
    PhysicalTqexSubtree(vector<LogicalType> types_p,
                        idx_t estimated_cardinality_p,
                        shared_ptr<const TqexSubtreeSpec> spec_p,
                        shared_ptr<TqexClientContextState> hook_state_p);

    string GetName() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;
    unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &context) const override;
    SourceResultType GetData(ExecutionContext &context, DataChunk &chunk,
                             OperatorSourceInput &input) const override;
    bool IsSource() const override {
        return true;
    }
    bool ParallelSource() const override {
        return spec && !spec->is_topn_count && !spec->keys.empty();
    }

private:
    shared_ptr<const TqexSubtreeSpec> spec;
    shared_ptr<TqexClientContextState> hook_state;
};

// Walk a DuckDB post-optimizer logical plan and replace eligible >= min_rows leaf
// aggregation / Top-N subtrees with childless LogicalTqexSubtree operators.
// Returns the number of replaced subtrees.
size_t TryPushDownGpuSubtrees(ClientContext &context,
                              unique_ptr<LogicalOperator> &plan,
                              shared_ptr<TqexClientContextState> hook_state);

// Returns true if the physical plan (including PREPARE/EXECUTE wrappers) contains
// at least one PhysicalTqexSubtree leaf operator.
bool PhysicalPlanContainsGpuSubtree(const PhysicalOperator &op);

} // namespace tqex
} // namespace duckdb
