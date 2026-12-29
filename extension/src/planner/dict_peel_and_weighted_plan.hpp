// SPDX-License-Identifier: Apache-2.0
// Pure planner-side AST analysis and synthetic ExecNode builders for:
//   - Layer 1A: Generic Single-Column Dictionary Peeling (EvaluateExprOnGpu)
//   - Layer 1B: Compressed-Domain Weighted Pre-Reduction (GpuAggSink)
// Strict -std=c++11; SC-12 pure (ZERO executor/ or optimizer/ includes);
// ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.
#pragma once

#include "plan/exec_ir.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace duckdb {
namespace tenzza {

// ---------------------------------------------------------------------------
// Layer 1A: Generic Single-Column Dictionary Peeling AST Helpers
// ---------------------------------------------------------------------------

// Returns true iff `expr` is a non-trivial, deterministic, binary-collated expression
// returning a scalar gatherable type (fixed scalar or VARCHAR; excludes nested types)
// whose column references resolve exclusively to ONE input slot `single_slot_out`.
bool IsExprEligibleForDictPeel(const Expression &expr,
                               const vector<ColumnBinding> &bindings,
                               size_t col_count,
                               size_t &single_slot_out);

// Clones `expr` and remaps every BoundReferenceExpression with `index == from_slot`
// to `to_slot` so the cloned expression evaluates safely over a 1-column dictionary table.
unique_ptr<Expression> CloneExprWithBoundRefRemap(const Expression &expr,
                                                  size_t from_slot,
                                                  size_t to_slot);

// ---------------------------------------------------------------------------
// Layer 1B: Compressed-Domain Weighted Pre-Reduction AST Plan & Builder
// ---------------------------------------------------------------------------

enum class WeightedAggKind : uint8_t {
    COUNT_STAR = 0,
    COUNT_EXPR = 1,
    SUM_EXACT = 2,
    AVG_EXACT = 3,
    WEIGHT_INVARIANT = 4,
    COUNT_DISTINCT_SINGLE_SHOT = 5
};

struct WeightedAggItemPlan {
    WeightedAggKind kind;
    size_t orig_agg_idx;
    size_t synth_agg_idx0;
    size_t synth_agg_idx1;
    size_t synth_input_col0;
    size_t synth_input_col1;
    LogicalType orig_arg_type;
    LogicalType orig_return_type;
    LogicalType widened_sum_type;
    bool has_filter;
    bool is_extended_op;

    WeightedAggItemPlan()
        : kind(WeightedAggKind::COUNT_STAR),
          orig_agg_idx(0u),
          synth_agg_idx0(0u),
          synth_agg_idx1(0u),
          synth_input_col0(0u),
          synth_input_col1(0u),
          orig_arg_type(LogicalType::INVALID),
          orig_return_type(LogicalType::BIGINT),
          widened_sum_type(LogicalType::HUGEINT),
          has_filter(false),
          is_extended_op(false) {}
};

struct WeightedDomainAggPlan {
    size_t single_base_slot;
    bool all_decomposable;
    size_t total_synth_aggs;
    bool has_extended_aggs;
    std::vector<WeightedAggItemPlan> items;
    AotGateClass aot_gate_class;

    WeightedDomainAggPlan()
        : single_base_slot(0u),
          all_decomposable(true),
          total_synth_aggs(0u),
          has_extended_aggs(false),
          aot_gate_class(AotGateClass::ShapeOrEncodingOnly) {}
};

// Pure AST analyzer determining whether `agg_node` (above 0..4 peeled PROJECTION layers
// over `base_child`) is strictly weight-homomorphic over ONE base binary-collated VARCHAR
// column `out.single_base_slot`.
bool AnalyzeWeightedDomainAggPlan(const ExecNode &agg_node,
                                  const std::vector<const ExecNode *> &peeled_projs,
                                  const ExecNode &base_child,
                                  WeightedDomainAggPlan &out);

// Synthesizes a rewritten AGGREGATE ExecNode over `(agg_in_cols..., synth_agg_inputs...)`
// with a matching 1-element synthetic schema child, cleared aggregate FILTERs, BoundReference
// aggregate inputs (zero DuckDB catalog lookups), and extended_agg_specs when extended ops
// are present. Populates `wplan.items[i].synth_input_col{0,1}`.
void BuildSyntheticWeightedAggNode(const ExecNode &orig_agg_node,
                                   WeightedDomainAggPlan &wplan,
                                   const vector<LogicalType> &agg_in_types,
                                   const vector<ColumnBinding> &agg_in_bindings,
                                   ExecNode &synth_out);

} // namespace tenzza
} // namespace duckdb
