// SPDX-License-Identifier: Apache-2.0
// Thin deterministic C ABI bridge for GPU-Based Scheduler ([OWNER:EXECUTOR_EXEC]).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO Try*; ZERO SC-19b; ZERO SC-18c.
#pragma once

#include "executor/aqe_runtime.hpp"
#include "executor/pipeline_executor.hpp"
#include "tenzza_primitives_api.h"

#include <string>

namespace duckdb {
namespace tenzza {

struct GpuSchedulerExecOutcome {
    bool executed_on_gpu_scheduler = false, is_gpu_policy_fallback = false;
    std::string fallback_reason, variant_id, operator_family;
    TenzzaGpuSchedulerStats stats{};
};

bool ExecuteViaGpuSchedulerIfSelected(ExecutionContext &exec_ctx, const GpuPipelineGraph &graph,
                                      const ExecNode &root, DeviceId device_id, const PipelineExecOptions &opts,
                                      ColumnDataCollection &out_collection, ExecutionStats &stats_out,
                                      TenzzaClientContextState *hook_state, AqeRuntimeDriver *aqe_driver_opt,
                                      GpuProfileCollector *profile_opt, GpuSchedulerExecOutcome &out);

} // namespace tenzza
} // namespace duckdb
