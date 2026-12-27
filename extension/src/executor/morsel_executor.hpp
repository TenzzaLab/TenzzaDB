// SPDX-License-Identifier: Apache-2.0
// RowGroup-aligned MorselPipeline executor (1M..4M streaming scan/filter/proj/agg)
// integrated with libtenzza_engine StreamRing and CancellationToken, plus zero-overhead
// adaptive resident fast-path bypass when full tables comfortably fit in VRAM.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"

#include <cstdint>

namespace duckdb {

class ClientContext;

namespace tenzza {

namespace ops_detail {
struct GroupedAggExecOptions;
}

// Returns configured morsel row target from `SET tenzza_morsel_rows` or `TENZZA_MORSEL_ROWS`
// (0 = automatic / adaptive VRAM-resident fast path).
uint64_t GetConfiguredMorselRows(ClientContext &context);

// Streams a linear unary pipeline (`[PROJECTION | FILTER]* -> SEQ_SCAN`) in bounded morsels.
bool ExecuteMorselScanFilterProjPipeline(ExecRuntimeState &state, const ExecNode &root_node,
                                         DeviceTable &out_table);

// Streams an `AGGREGATE -> [PROJECTION | FILTER]* -> SEQ_SCAN` pipeline in bounded morsels
// with partial GPU aggregation per morsel + rolling GPU merge aggregation.
bool ExecuteMorselAggregatePipeline(ExecRuntimeState &state, const ExecNode &agg_node,
                                    DeviceTable &out_table,
                                    const ops_detail::GroupedAggExecOptions *override_opts = nullptr);

inline bool TryExecuteMorselScanFilterProjPipeline(ExecRuntimeState &s, const ExecNode &r, DeviceTable &o) { return ExecuteMorselScanFilterProjPipeline(s, r, o); } // ZT-TEMP-ALIAS
inline bool TryExecuteMorselAggregatePipeline(ExecRuntimeState &s, const ExecNode &a, DeviceTable &o, const ops_detail::GroupedAggExecOptions *opt = nullptr) { return ExecuteMorselAggregatePipeline(s, a, o, opt); } // ZT-TEMP-ALIAS

} // namespace tenzza
} // namespace duckdb
