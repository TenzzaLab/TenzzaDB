// SPDX-License-Identifier: Apache-2.0
// Post-DuckDB GPU Optimizer Pass:
//   1. Strips DuckDB CPU-only __internal_compress_* / __internal_decompress_* shells when safe.
//   2. Performs GPU-cost-guided join reordering (smaller build side on right for INNER joins).
//   3. Detects multi-way Star-Join ZeroMat & build-side SIP pushdown opportunities.
//   4. Annotates ExecNode trees for DagCteCache (duplicated/subsumed subtrees) & Plan-Scoped CSE.
// Strict -std=c++11.
#pragma once

#include "duckdb/common/unique_ptr.hpp"

#include <cstdint>

namespace duckdb {

class ClientContext;
class LogicalOperator;

namespace tenzza {

struct ExecNode;

struct GpuPostOptStats {
    uint32_t compress_shells_stripped;
    uint32_t small_in_joins_folded;
    uint32_t projections_collapsed;
    uint32_t joins_reordered;
    uint32_t star_zeromat_marked;
    uint32_t sip_pushdowns_marked;
    uint32_t dag_cte_shared_nodes;
    uint32_t cse_subexprs_deduped;

    GpuPostOptStats()
        : compress_shells_stripped(0u),
          small_in_joins_folded(0u),
          projections_collapsed(0u),
          joins_reordered(0u),
          star_zeromat_marked(0u),
          sip_pushdowns_marked(0u),
          dag_cte_shared_nodes(0u),
          cse_subexprs_deduped(0u) {}
};

// Runs post-DuckDB logical rewrites on `plan` (strip CPU compress shells + GPU join reordering).
// Safe & semantics-preserving: never alters output schema, column bindings, or SQL semantics.
void RunGpuPostOptimizer(ClientContext &context,
                         unique_ptr<LogicalOperator> &plan,
                         int32_t device_id,
                         GpuPostOptStats *stats_out = nullptr);

// Annotates lowered ExecNode tree with hardware-cost Star-ZeroMat / SIP hints and
// structural DAG CTE sharing + plan-scoped CSE metadata.
void RunExecTreePostOptimizer(ExecNode &root,
                              int32_t device_id,
                              GpuPostOptStats *stats_out = nullptr);

} // namespace tenzza
} // namespace duckdb
