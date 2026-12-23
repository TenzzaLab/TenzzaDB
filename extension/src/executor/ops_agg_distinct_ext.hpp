// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for general DISTINCT aggregates (STDDEV/VAR/MEDIAN/QUANTILE/
// MODE/BIT_XOR/FSUM/FAVG, multi-argument COUNT(DISTINCT a, b, ...)), idempotent DISTINCT
// normalization (MIN/MAX/BIT_AND/BIT_OR/BOOL_AND/BOOL_OR/ANY_VALUE), and order-insensitive
// ORDER BY normalization inside aggregates.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/fragment_executor.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Returns true if the aggregate result is mathematically invariant to input row ordering.
bool IsOrderInsensitiveAggName(const std::string &lower_name);

// Returns true if DISTINCT is mathematically a no-op for the aggregate function.
bool IsIdempotentDistinctAggName(const std::string &lower_name);

// Returns true if `ba` requires GPU-side (group_keys, value_cols) deduplication before
// running the underlying aggregate kernel (e.g., STDDEV/VAR/MEDIAN/QUANTILE/MODE/BIT_XOR/
// FSUM/FAVG(DISTINCT ...) or multi-arg COUNT(DISTINCT a, b, ...)).
bool IsCustomDistinctAggregate(const BoundAggregateExpression &ba);

// Returns true if `node` contains any custom DISTINCT aggregate, idempotent DISTINCT
// aggregate, or order-insensitive aggregate carrying a no-op ORDER BY modifier.
bool NeedsCustomDistinctAggExec(const ExecNode &node);

// Deduplicates `key_cols` on GPU (NULL-safe via IS NOT DISTINCT FROM) and returns
// representative row indices `d_rep_ids_out[0 .. num_unique_out - 1]`.
bool RunRepRowDedupOnGpu(ExecRuntimeState &state, const std::vector<DeviceColumn> &key_cols,
                         uint64_t num_rows, DeviceBuffer &d_rep_ids_out,
                         uint64_t &num_unique_out);

// Assigns exact 0-based dense BIGINT group IDs in [0 .. num_groups_out - 1] on GPU for
// every row in `key_cols` (NULL-safe via IS NOT DISTINCT FROM) and returns the matching
// representative unique key columns `unique_keys_out` indexed by group ID.
bool AssignDenseGroupIdsOnGpu(ExecRuntimeState &state,
                              const std::vector<DeviceColumn> &key_cols,
                              uint64_t num_rows,
                              DeviceColumn &dense_gid_out,
                              std::vector<DeviceColumn> &unique_keys_out,
                              uint64_t &num_groups_out);

// Aligns a per-subgroup column `sub_val_col` (keyed by unique 0-based `sub_gid_col` in
// [0 .. total_groups - 1]) onto the full `[0 .. total_groups - 1]` group vector on GPU.
// Missing groups become 0 when `fill_zero_if_missing` is true, or NULL otherwise.
DeviceColumn AlignColumnByDenseGroupIdOnGpu(ExecRuntimeState &state,
                                            const DeviceColumn &sub_gid_col,
                                            const DeviceColumn &sub_val_col,
                                            uint64_t total_groups,
                                            const LogicalType &target_type,
                                            bool fill_zero_if_missing);

// Intercepts AGGREGATE ExecNodes requiring custom DISTINCT deduplication, idempotent
// DISTINCT stripping, or order-insensitive ORDER BY stripping. Returns false immediately
// (leaving `precomputed_input_or_null` untouched) for all other aggregate nodes.
bool TryExecuteCustomDistinctAggregateNode(ExecRuntimeState &state,
                                           const ExecNode &node,
                                           DeviceTable &out_table,
                                           DeviceTable *precomputed_input_or_null = nullptr);

} // namespace tenzza
} // namespace duckdb
