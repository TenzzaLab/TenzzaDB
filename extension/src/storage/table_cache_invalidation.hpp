// SPDX-License-Identifier: Apache-2.0
// Incremental per-table GPU cache invalidation and clean checkpoint tracking
// for writable and read-only persistent DuckDB tables (strict -std=c++11).
#pragma once

#include "duckdb/common/enums/statement_type.hpp"
#include "duckdb/common/string.hpp"
#include "duckdb/planner/logical_operator.hpp"

#include <cstdint>

namespace duckdb {

class ClientContext;
class DuckTableEntry;
class PhysicalOperator;

namespace tenzza {

typedef uint64_t CommittedEpoch;

struct TableCacheInvalidationStats {
    uint64_t table_invalidations;
    uint64_t database_invalidations;
    uint64_t bytes_invalidated;
    uint64_t oom_evictions;
    uint64_t oom_bytes_freed;

    TableCacheInvalidationStats()
        : table_invalidations(0ULL),
          database_invalidations(0ULL),
          bytes_invalidated(0ULL),
          oom_evictions(0ULL),
          oom_bytes_freed(0ULL) {}
};

// Computes a versioned GPU table identity hash incorporating the table's
// incremental mutation epoch, and registers it for targeted invalidation.
uint64_t ComputeVersionedGpuTableHash(DuckTableEntry &dt);

// Plan-time eligibility check (no ClientContext required) for whether `dt` is either
// read-only persistent or a cleanly checkpointed, unmodified writable persistent table.
bool IsTableEligibleForFastGpuStorePlan(DuckTableEntry &dt);

// Returns true iff `dt` is clean and safe for resident compressed GPU column caching:
//   - Always true for read-only checkpointed persistent DuckDB tables with 0 WAL & 0 local storage.
//   - Also true for writable persistent DuckDB tables that have been cleanly checkpointed
//     and have NOT been mutated since their last clean checkpoint (tracked incrementally per table).
bool IsTableCleanForGpuResidentCache(ClientContext &ctx, DuckTableEntry &dt);

// Incrementally invalidates ONLY the cached GPU columns/sparse-RGs belonging to `table_name`
// in `(db_path, schema_name)`, leaving all unrelated tables GPU-resident.
uint64_t InvalidateGpuTableCache(const std::string &db_path, const std::string &schema_name,
                                 const std::string &table_name);

// Invalidates all tracked tables belonging to `db_path` (sparing unrelated attached databases).
uint64_t InvalidateGpuDatabaseCache(const std::string &db_path);

// Returns true iff `plan` contains any DML/DDL operator (including under RETURNING projections).
bool PlanContainsDml(const LogicalOperator &plan);

// Invoked on DML/DDL/checkpoint statement barriers to keep GPU caches strictly coherent.
void HandleDmlOrDdlCacheBarrier(ClientContext &context, const LogicalOperator *plan_or_null,
                                StatementType stmt_type);

// Invoked on EXECUTE of prepared statements to surgically invalidate DML target tables.
void HandlePreparedDmlCacheBarrier(ClientContext &context, const PhysicalOperator &root,
                                   StatementType stmt_type);

// Evicts unpinned LRU resident GPU columns to reclaim at least `target_free_bytes` VRAM
// during OOM recovery without touching libtenzza_engine.so.
uint64_t EvictGpuResidentCacheForOom(uint64_t target_free_bytes);

// Returns process-wide incremental invalidation and OOM eviction telemetry.
TableCacheInvalidationStats GetTableCacheInvalidationStats();

} // namespace tenzza
} // namespace duckdb
