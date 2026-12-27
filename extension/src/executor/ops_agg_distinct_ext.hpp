// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for general DISTINCT aggregates (STDDEV/VAR/MEDIAN/QUANTILE/
// MODE/BIT_XOR/FSUM/FAVG, multi-argument COUNT(DISTINCT a, b, ...)), idempotent DISTINCT
// normalization, and order-insensitive ORDER BY normalization inside aggregates.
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

bool IsOrderInsensitiveAggName(const std::string &lower_name);
bool IsIdempotentDistinctAggName(const std::string &lower_name);
bool IsCustomDistinctAggregate(const BoundAggregateExpression &ba);
bool NeedsCustomDistinctAggExec(const ExecNode &node);

// Deduplicates `key_cols` on GPU (NULL-safe via IS NOT DISTINCT FROM) and returns
// representative row indices `d_rep_ids_out[0 .. num_unique_out - 1]`.
bool RunRepRowDedupOnGpu(ExecRuntimeState &state, const std::vector<DeviceColumn> &key_cols,
                         uint64_t num_rows, DeviceBuffer &d_rep_ids_out,
                         uint64_t &num_unique_out);

// Assigns exact 0-based dense BIGINT group IDs in [0 .. num_groups_out - 1] on GPU for
// every row in `key_cols` (NULL-safe via IS NOT DISTINCT FROM) and returns representative
// unique key columns `unique_keys_out` indexed by group ID.
bool AssignDenseGroupIdsOnGpu(ExecRuntimeState &state,
                              const std::vector<DeviceColumn> &key_cols,
                              uint64_t num_rows,
                              DeviceColumn &dense_gid_out,
                              std::vector<DeviceColumn> &unique_keys_out,
                              uint64_t &num_groups_out);

// Aligns `sub_val_col` (keyed by 0-based `sub_gid_col`) onto `[0 .. total_groups - 1]` on GPU.
DeviceColumn AlignColumnByDenseGroupIdOnGpu(ExecRuntimeState &state,
                                            const DeviceColumn &sub_gid_col,
                                            const DeviceColumn &sub_val_col,
                                            uint64_t total_groups,
                                            const LogicalType &target_type,
                                            bool fill_zero_if_missing);

// Executes AGGREGATE ExecNodes requiring custom DISTINCT deduplication, idempotent
// DISTINCT stripping, or order-insensitive ORDER BY stripping.
bool ExecuteCustomDistinctAggregateNode(ExecRuntimeState &state,
                                        const ExecNode &node,
                                        DeviceTable &out_table,
                                        DeviceTable *precomputed_input_or_null = nullptr);

inline bool TryExecuteCustomDistinctAggregateNode(ExecRuntimeState &s, const ExecNode &n, DeviceTable &o, DeviceTable *in = nullptr) { return ExecuteCustomDistinctAggregateNode(s, n, o, in); } // ZT-TEMP-ALIAS

} // namespace tenzza
} // namespace duckdb
