// SPDX-License-Identifier: Apache-2.0
// Modular resident GPU leaf multi-aggregate / Top-N subtree matcher & executor
// integrated cleanly into FragmentPushdown::RewriteMixedMode and PhysicalGpuFragmentSource.
// Schema-agnostic, strict -std=c++11, pure native dependency.
#pragma once

#include "plan/exec_ir.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_agg_api.h"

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

namespace tenzza {

class TenzzaClientContextState;

// Executes a matched leaf resident GPU multi-aggregate / Top-N subtree via
// FastGpuColumnStoreAPI() (`res_grouped_fixed_multi_agg`, `res_distinct_i64`,
// `res_fixed_count_topn`), with fail-safe in-process CPU fallback on VRAM exhaustion/error.
void ExecuteFragmentSubtreeMultiAgg(ExecutionContext &exec_ctx,
                                    const FragmentSubtreeMultiAggSpec &spec,
                                    ColumnDataCollection &out_collection,
                                    bool &used_cpu_fallback_out,
                                    TenzzaClientContextState *hook_state);

} // namespace tenzza
} // namespace duckdb
