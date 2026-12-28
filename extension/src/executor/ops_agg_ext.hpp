// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for extended aggregates, mixed standard + extended aggregates,
// universal per-aggregate FILTER (WHERE ...), GROUPING SETS / ROLLUP / CUBE + GROUPING(...)
// bitmask materialization, and reusable multi-table GPU concatenation.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "tenzza_agg_api.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"

#include <cstdint>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace agg_sink_detail {
bool PrepareDenseGidFollowupTable(ExecRuntimeState &state, const DeviceTable &work_table,
                                  const std::vector<TenzzaAggKeySpec> &key_specs,
                                  const std::vector<DeviceColumn> &batch0_keys, uint64_t num_groups,
                                  const std::vector<TenzzaAggSpec> &all_aggs,
                                  const std::vector<TenzzaAggExtSpec> *all_exts_opt, size_t tail_off,
                                  DeviceTable &gid_work_out, std::vector<TenzzaAggKeySpec> &gid_kspecs_out);
void AlignAndAppendDenseGidBatch(ExecRuntimeState &state, const DeviceColumn &batch_gid_key, uint64_t num_groups,
                                 DeviceColumn &arange_cache, std::vector<DeviceColumn> &batch_aggs, std::vector<DeviceColumn> &out_aggs);
} // namespace agg_sink_detail

// Concatenates zero or more flat/ref GPU tables vertically on GPU VRAM without CPU round-trips.
DeviceTable ConcatDeviceTablesOnGpu(ExecRuntimeState &state,
                                    std::vector<DeviceTable> &tables,
                                    const vector<LogicalType> &output_types,
                                    const vector<ColumnBinding> &output_bindings);

// Executes LogicalAggregate nodes containing extended aggregate ops, mixed standard +
// extended aggregates with universal per-aggregate FILTER, and/or GROUPING SETS / ROLLUP / CUBE.
bool ExecuteExtendedOrGroupingSetsAggregate(ExecRuntimeState &state,
                                            const ExecNode &node,
                                            DeviceTable &out_table,
                                            DeviceTable *precomputed_input_or_null = nullptr,
                                            uint64_t measured_group_hint = 0ULL);

} // namespace tenzza
} // namespace duckdb
