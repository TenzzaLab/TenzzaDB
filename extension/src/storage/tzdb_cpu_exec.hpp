// SPDX-License-Identifier: Apache-2.0
// Cost-based compressed-domain parallel CPU executor for small/pruned `.tzdb` queries.
// Strict -std=c++11; zero GPU library loads; zero NativePlan dependencies.
#pragma once

#include "duckdb/common/enums/operator_result_type.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/main/client_context.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "tenzza_execution_mode.hpp"

namespace duckdb {
namespace tenzza {

bool IsSmallTzdbCpuPlanEligible(ClientContext &context, const TzdbCpuPlan &plan,
                                TenzzaExecutionMode mode);

bool TryExecuteSmallTzdbOnCpu(ExecutionContext &context, const TzdbCpuPlan &plan,
                              DataChunk &chunk, TzdbCpuSourceState &state,
                              SourceResultType &out_result);

} // namespace tenzza
} // namespace duckdb
