// SPDX-License-Identifier: Apache-2.0
// Incremental per-table GPU cache invalidation, clean checkpoint tracking, and
// minimalist DuckDB 1.3.0 MVCC visibility boundary (SC-18b) for writable,
// read-only, and .tzdb-companion tables (strict -std=c++11).
// ZERO includes of executor/, optimizer/, or planner/.
#pragma once

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/enums/statement_type.hpp"
#include "duckdb/common/string.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table_storage_info.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <cstdint>

namespace duckdb {

class ClientContext;
class PhysicalOperator;

namespace tenzza {

typedef uint64_t CommittedEpoch;

// Minimalist MVCC boundary status governing whether a DuckDB table (including
// .tzdb-attached companion tables) may safely enter the immutable RESIDENT_STORE
// fast path or MUST route through DUCKDB_MVCC_STREAM (100% DuckDB MVCC visibility).
enum class TableMvccCacheStatus : uint8_t {
    CLEAN_COMMITTED = 0,
    DIRTY_UNCOMMITTED_TX = 1,
    UNCHECKPOINTED_OR_INMEMORY = 2
};

struct TableMvccSnapshot {
    TableMvccCacheStatus status;
    CommittedEpoch committed_epoch;

    TableMvccSnapshot()
        : status(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY),
          committed_epoch(0ULL) {}

    TableMvccSnapshot(TableMvccCacheStatus status_p, CommittedEpoch epoch_p)
        : status(status_p), committed_epoch(epoch_p) {}
};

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

// Authoritative minimalist MVCC visibility boundary (SC-18b) applied before entering
// `RESIDENT_STORE` (covering BOTH plain persistent DuckDB tables AND `.tzdb`-attached
// companion tables):
//   1. Deleted catalog entry -> DIRTY_UNCOMMITTED_TX.
//   2. Uncommitted LocalStorage rows (INSERT/append) -> DIRTY_UNCOMMITTED_TX.
//   3. Any RowGroup partition with count_type != COUNT_EXACT (uncommitted or
//      uncheckpointed DELETE / version_info) -> DIRTY_UNCOMMITTED_TX.
//   4. Any ColumnSegmentInfo with has_updates (uncommitted or uncheckpointed UPDATE)
//      -> DIRTY_UNCOMMITTED_TX; any !persistent segment -> UNCHECKPOINTED_OR_INMEMORY.
//   5. Delegates final WAL/checkpoint/epoch verification to IsTableCleanForGpuResidentCache
//      and returns {CLEAN_COMMITTED, ComputeVersionedGpuTableHash(dt)} ONLY when 100% clean.
inline TableMvccSnapshot CheckTableMvccForResidentCache(ClientContext &ctx, DuckTableEntry &dt) {
    if (dt.deleted) {
        return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
    }
    DuckTransaction &tx = DuckTransaction::Get(ctx, dt.catalog);
    DataTable &storage = dt.GetStorage();
    if (!storage.IsMainTable() || !storage.IsRoot()) {
        return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
    }
    if (LocalStorage::Get(tx).Find(storage)) {
        return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
    }
    const uint64_t total_rows = static_cast<uint64_t>(storage.GetTotalRows());
    if (total_rows > 0ULL) {
        const vector<PartitionStatistics> pstats = storage.GetPartitionStats(ctx);
        uint64_t part_rows = 0ULL;
        for (size_t i = 0u; i < pstats.size(); ++i) {
            if (pstats[i].count_type != CountType::COUNT_EXACT) {
                return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
            }
            part_rows += static_cast<uint64_t>(pstats[i].count);
        }
        if (part_rows != total_rows) {
            return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
        }
        const vector<ColumnSegmentInfo> segs = storage.GetColumnSegmentInfo();
        for (size_t i = 0u; i < segs.size(); ++i) {
            const ColumnSegmentInfo &s = segs[i];
            if (s.has_updates) {
                return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
            }
            if (!s.persistent) {
                return TableMvccSnapshot(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY, 0ULL);
            }
        }
    }
    if (IsTableCleanForGpuResidentCache(ctx, dt)) {
        return TableMvccSnapshot(TableMvccCacheStatus::CLEAN_COMMITTED,
                                 ComputeVersionedGpuTableHash(dt));
    }
    return TableMvccSnapshot(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY, 0ULL);
}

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
