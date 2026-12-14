// SPDX-License-Identifier: Apache-2.0
// Cost-based compressed-domain parallel CPU executor for small/pruned `.tzdb` queries.
// Strict -std=c++11; zero GPU library loads; zero patches to third_party/duckdb.
#pragma once

#include "duckdb/common/enums/operator_result_type.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/main/client_context.hpp"
#include "tqex/native_plan.hpp"
#include "tqex_execution_mode.hpp"

namespace duckdb {
namespace tqex {

namespace exec_detail {
class TqexExecutionSourceState;
} // namespace exec_detail

bool IsSmallTzdbCpuPlanEligible(ClientContext &context, const NativePlan &plan,
                                TqexExecutionMode mode);

bool TryExecuteSmallTzdbOnCpu(ExecutionContext &context, const NativePlan &plan,
                              DataChunk &chunk, exec_detail::TqexExecutionSourceState &state,
                              SourceResultType &out_result);

} // namespace tqex
} // namespace duckdb
