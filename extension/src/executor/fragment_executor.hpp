// SPDX-License-Identifier: Apache-2.0
// Native GPU relational fragment executor over libtenzza_engine.so.
// Lowers DuckDB post-optimizer LogicalOperator trees into self-contained ExecNode
// trees and executes Scan/Filter/Project/Expr(E1..E4)/String(S1..S5)/Agg(A0..A8)/
// Join(J1..J6)/Sort(SortV2)/Window(NativeWindow)/SetOps(NativeSetOps)/DelimJoin/CTE/Limit/
// Distinct/Parquet/Vortex purely on GPU VRAM without ever loading libtenzza_engine.so.
// Strict -std=c++11.
#pragma once

#include "plan/exec_ir.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "executor/direct_storage_gpu_scan.hpp"
#include "storage/compressed_storage_source.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_window_api.h"
#include "tenzza_setop_api.h"

#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/enums/logical_operator_type.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/group_by_node.hpp"
#include "duckdb/planner/bound_query_node.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/joinside.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class ExecutionContext;

namespace tenzza {

class TenzzaClientContextState;

// Executes a lowered ExecNode tree end-to-end on GPU VRAM using ONLY libtenzza_engine.so.
// Honors `forced_variant` honestly (actually dispatches that GPU variant hint and throws
// NotImplementedException if the forced variant was ineligible or could not execute).
void ExecuteExecTreeOnGpu(ExecutionContext &exec_ctx, const ExecNode &root,
                             const std::string &forced_variant, int32_t device_id,
                             ColumnDataCollection &out_collection, ExecutionStats &stats_out,
                             TenzzaClientContextState *hook_state);

} // namespace tenzza
} // namespace duckdb
