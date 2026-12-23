// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for bit-exact DuckDB 1.3.0 HLL (APPROX_COUNT_DISTINCT),
// PRODUCT, ENTROPY, native create_sort_key ordered ARG_MIN/ARG_MAX, ordered
// ANY_VALUE/ARBITRARY/FIRST/LAST, ordered MODE / WITHIN GROUP, and non-DOUBLE
// multi-point QUANTILE_CONT (DECIMAL, DATE, TIMESTAMP, FLOAT, HUGEINT).
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/fragment_executor.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

struct CreateSortKeyItem {
    const Expression *expr;
    bool desc;
    bool nulls_first;

    CreateSortKeyItem() : expr(nullptr), desc(false), nulls_first(false) {}
    CreateSortKeyItem(const Expression *e, bool d, bool nf)
        : expr(e), desc(d), nulls_first(nf) {}
};

// Matches DuckDB's `create_sort_key(k0, '<dir0>', [k1, '<dir1>', ...])` scalar expression.
bool TryMatchCreateSortKeyArg(const Expression &expr, std::vector<CreateSortKeyItem> &out_items);

// Returns true iff `type` has a 100% bit-exact DuckDB 1.3.0 GPU HLL hash implementation.
bool IsSupportedHllInputType(const LogicalType &type);

// Returns true iff `ba` is a multi-point QUANTILE_CONT returning a non-DOUBLE/special LIST
// (DECIMAL, DATE, TIMESTAMP, TIMESTAMP_TZ, TIME, FLOAT, HUGEINT) handled via batched
// `TENZZA_AGG_OP_QUANTILE_CONT` + GPU list packing.
bool IsNonDoubleMultiQuantileCont(const BoundAggregateExpression &ba);

// Returns true iff `ba` returns 0 / 0.0 (non-NULL) instead of NULL on empty/all-NULL groups
// (COUNT, COUNT_STAR, APPROX_COUNT_DISTINCT, HLL, ENTROPY).
bool IsZeroOnEmptyAggregate(const BoundAggregateExpression &ba);

// Allocates a `row_count`-row GPU column containing the empty-group default for `ba`
// (`0` BIGINT for COUNT/HLL, `0.0` DOUBLE for ENTROPY, or all-NULL otherwise).
DeviceColumn MakeEmptyAggDefaultColumnOnGpu(ExecRuntimeState &state,
                                            const BoundAggregateExpression &ba,
                                            uint64_t row_count);

// Returns true iff `ba` is executed by `ops_agg_hll_ext` (HLL, PRODUCT, ENTROPY,
// `create_sort_key` ARG_MIN/ARG_MAX, ordered ANY_VALUE/ARBITRARY/FIRST/LAST,
// ordered MODE / WITHIN GROUP, or non-DOUBLE multi-point QUANTILE_CONT).
bool IsHllExtAggregate(const BoundAggregateExpression &ba);

// Fast single-pass `tenzza_agg_eval_ext` path for pure native HLL/PRODUCT/ENTROPY
// aggregate nodes without grouping sets, custom DISTINCT, or >16 keys.
bool TryExecuteFastNativeHllExtNode(ExecRuntimeState &state, const ExecNode &node,
                                    DeviceTable &out_table,
                                    DeviceTable *precomputed_input_or_null);

// Executes a single `IsHllExtAggregate` expression over compacted `input` grouped by
// 0-based `dense_gid` in `[0 .. total_groups - 1]` (or ungrouped when `is_ungrouped`).
DeviceColumn RunSingleHllExtAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     const DeviceColumn &dense_gid, uint64_t total_groups,
                                     bool is_ungrouped, const BoundAggregateExpression &ba);

} // namespace tenzza
} // namespace duckdb
