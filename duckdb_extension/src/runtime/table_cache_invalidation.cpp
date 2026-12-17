// SPDX-License-Identifier: Apache-2.0
// Incremental per-table GPU cache invalidation and authoritative DuckDB MVCC
// clean-checkpoint verification for writable and read-only persistent tables
// (strict -std=c++11).

#include "runtime/table_cache_invalidation.hpp"

#include "runtime/c_abi_bridge.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "tqex_gpu_column_store_c_api.h"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/operator/helper/physical_execute.hpp"
#include "duckdb/execution/operator/helper/physical_prepare.hpp"
#include "duckdb/execution/operator/persistent/physical_delete.hpp"
#include "duckdb/execution/operator/persistent/physical_insert.hpp"
#include "duckdb/execution/operator/persistent/physical_update.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/planner/operator/logical_create_table.hpp"
#include "duckdb/planner/operator/logical_delete.hpp"
#include "duckdb/planner/operator/logical_insert.hpp"
#include "duckdb/planner/operator/logical_update.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/storage/table_storage_info.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tqex {

namespace {

typedef const tqex_gpu_store::GpuColumnStoreAPI *(*GpuColumnStoreApiFn)();

const tqex_gpu_store::GpuColumnStoreAPI *ResolveFastGpuColumnStoreApi() {
    if (NativeAggregateBackend::IsFastScanReadyNow()) {
        if (const auto *api = NativeAggregateBackend::FastGpuColumnStoreAPI()) {
            return api;
        }
    }
#if !defined(_WIN32)
    static std::mutex mu;
    static const tqex_gpu_store::GpuColumnStoreAPI *cached = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (cached != nullptr) {
        return cached;
    }
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    if (!papi.library_loaded || papi.library_path.empty()) {
        return nullptr;
    }
    void *h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (!h) {
        return nullptr;
    }
    void *raw = dlsym(h, "tqex_gpu_column_store_v1");
    if (raw) {
        GpuColumnStoreApiFn fn = nullptr;
        std::memcpy(&fn, &raw, sizeof(fn));
        if (fn) {
            cached = fn();
        }
    }
    return cached;
#else
    return nullptr;
#endif
}

bool WritableResidentCacheEnabled() {
    const char *env = std::getenv("TQEX_WRITABLE_RESIDENT_CACHE");
    if (env && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    return true;
}

struct TableKey {
    std::string db_path;
    std::string schema;
    std::string table;

    std::string Canonical() const {
        return db_path + "\x1f" + StringUtil::Lower(schema) + "\x1f" + StringUtil::Lower(table);
    }
};

struct TrackedTableState {
    std::string db_path;
    uint64_t epoch;
    bool clean_checkpointed;
    bool dirty_since_checkpoint;
    uint64_t checkpoint_rows;
    uintptr_t checkpoint_storage_ptr;
    uint64_t checkpoint_storage_fingerprint;
    std::unordered_set<uint64_t> active_hashes;

    TrackedTableState()
        : epoch(0ULL),
          clean_checkpointed(false),
          dirty_since_checkpoint(false),
          checkpoint_rows(0ULL),
          checkpoint_storage_ptr(0),
          checkpoint_storage_fingerprint(0ULL) {}
};

struct MutationRegistryState {
    std::mutex mu;
    std::unordered_map<std::string, TrackedTableState> tables;
    TableCacheInvalidationStats stats;
};

MutationRegistryState &Registry() {
    static MutationRegistryState reg;
    return reg;
}

void MixU64(uint64_t &h, uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
}

void MixString(uint64_t &h, const std::string &s) {
    for (size_t i = 0; i < s.size(); ++i) {
        h ^= static_cast<unsigned char>(s[i]);
        h *= 0x100000001B3ULL;
    }
    h ^= 0xFFu;
    h *= 0x100000001B3ULL;
}

uint64_t MixBaseHash(const std::string &db_path, const std::string &schema,
                     const std::string &table, uintptr_t storage_ptr, uint64_t epoch) {
    uint64_t h = 0xCBF29CE484222325ULL;
    MixString(h, db_path);
    MixString(h, schema);
    MixString(h, table);
    h ^= static_cast<uint64_t>(storage_ptr);
    h *= 0xBF58476D1CE4E5B9ULL;
    if (epoch != 0ULL) {
        h ^= epoch * 0x9E3779B97F4A7C15ULL;
        h *= 0x94D049BB133111EBULL;
    }
    return h ^ (h >> 31);
}

// Authoritative DuckDB 1.3.0 storage cleanliness & MVCC verification for writable
// persistent tables. Inspects DuckDB's own PartitionStatistics and ColumnSegmentInfo:
//   1. Rejects any table with LocalStorage uncommitted inserts (when ctx != nullptr).
//   2. Rejects any RowGroup with CountType::COUNT_APPROXIMATE (which DuckDB sets whenever
//      RowGroup::version_info != nullptr or HasUnloadedDeletes() — covering EVERY
//      uncommitted or committed DELETE and post-checkpoint INSERT across ALL connections,
//      cursors, prepared statements, and RETURNING clauses).
//   3. Rejects any ColumnData with has_updates == true (covering EVERY uncommitted or
//      committed UPDATE) or persistent == false (covering transient appended segments).
//   4. Computes a deterministic storage fingerprint over all persistent block IDs,
//      offsets, row counts, and segment stats so any CHECKPOINT rewrite invalidates old
//      GPU cache entries automatically.
bool InspectWritableTableStorageClean(ClientContext *ctx_or_null, DuckTableEntry &dt,
                                      uint64_t &fingerprint_out) {
    fingerprint_out = 0ULL;
    DataTable &storage = dt.GetStorage();
    if (!storage.IsMainTable() || !storage.IsRoot()) {
        return false;
    }
    const uint64_t total_rows = static_cast<uint64_t>(storage.GetTotalRows());
    if (ctx_or_null != nullptr) {
        if (LocalStorage::Get(DuckTransaction::Get(*ctx_or_null, dt.catalog)).Find(storage)) {
            return false;
        }
        const vector<PartitionStatistics> pstats = storage.GetPartitionStats(*ctx_or_null);
        uint64_t part_rows = 0ULL;
        for (size_t i = 0; i < pstats.size(); ++i) {
            if (pstats[i].count_type != CountType::COUNT_EXACT) {
                return false;
            }
            part_rows += static_cast<uint64_t>(pstats[i].count);
        }
        if (part_rows != total_rows) {
            return false;
        }
    }

    const vector<ColumnSegmentInfo> segs = storage.GetColumnSegmentInfo();
    if (total_rows > 0ULL && segs.empty()) {
        return false;
    }
    uint64_t fp = 0xCBF29CE484222325ULL;
    MixU64(fp, total_rows);
    MixU64(fp, static_cast<uint64_t>(storage.ColumnCount()));
    for (size_t i = 0; i < segs.size(); ++i) {
        const ColumnSegmentInfo &s = segs[i];
        if (s.has_updates || !s.persistent) {
            return false;
        }
        MixU64(fp, static_cast<uint64_t>(s.row_group_index));
        MixU64(fp, static_cast<uint64_t>(s.column_id));
        MixU64(fp, static_cast<uint64_t>(s.segment_idx));
        MixU64(fp, static_cast<uint64_t>(s.segment_start));
        MixU64(fp, static_cast<uint64_t>(s.segment_count));
        MixU64(fp, static_cast<uint64_t>(s.block_id));
        MixU64(fp, static_cast<uint64_t>(s.block_offset));
        for (size_t b = 0; b < s.additional_blocks.size(); ++b) {
            MixU64(fp, static_cast<uint64_t>(s.additional_blocks[b]));
        }
        MixString(fp, s.segment_stats);
        MixString(fp, s.segment_info);
    }
    fingerprint_out = fp;
    return true;
}

void RecordTableKey(const TableCatalogEntry &tbl, std::vector<TableKey> &out) {
    if (!tbl.IsDuckTable()) {
        return;
    }
    auto &dt = const_cast<TableCatalogEntry &>(tbl).Cast<DuckTableEntry>();
    TableKey k;
    k.db_path = dt.ParentCatalog().GetAttached().GetStorageManager().GetDBPath();
    k.schema = dt.schema.name;
    k.table = dt.name;
    out.push_back(std::move(k));
}

void CollectDmlTargetTables(const LogicalOperator &op, std::vector<TableKey> &out) {
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_INSERT:
        RecordTableKey(op.Cast<LogicalInsert>().table, out);
        break;
    case LogicalOperatorType::LOGICAL_UPDATE:
        RecordTableKey(op.Cast<LogicalUpdate>().table, out);
        break;
    case LogicalOperatorType::LOGICAL_DELETE:
        RecordTableKey(op.Cast<LogicalDelete>().table, out);
        break;
    case LogicalOperatorType::LOGICAL_CREATE_TABLE: {
        const auto &ct = op.Cast<LogicalCreateTable>();
        if (ct.info) {
            TableKey k;
            k.db_path = ct.schema.ParentCatalog().GetAttached().GetStorageManager().GetDBPath();
            k.schema = ct.schema.name;
            k.table = ct.info->Base().table;
            out.push_back(std::move(k));
        }
        break;
    }
    default:
        break;
    }

    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            CollectDmlTargetTables(*op.children[i], out);
        }
    }
}

void CollectPhysicalDmlTargetTables(const PhysicalOperator &op, std::vector<TableKey> &out) {
    switch (op.type) {
    case PhysicalOperatorType::INSERT: {
        const auto &ins = op.Cast<PhysicalInsert>();
        if (ins.insert_table) {
            RecordTableKey(*ins.insert_table, out);
        }
        break;
    }
    case PhysicalOperatorType::UPDATE:
        RecordTableKey(op.Cast<PhysicalUpdate>().tableref, out);
        break;
    case PhysicalOperatorType::DELETE_OPERATOR:
        RecordTableKey(op.Cast<PhysicalDelete>().tableref, out);
        break;
    case PhysicalOperatorType::EXECUTE:
        CollectPhysicalDmlTargetTables(op.Cast<PhysicalExecute>().plan, out);
        return;
    case PhysicalOperatorType::PREPARE: {
        const auto &prep = op.Cast<PhysicalPrepare>();
        if (prep.prepared && prep.prepared->physical_plan) {
            CollectPhysicalDmlTargetTables(prep.prepared->physical_plan->Root(), out);
        }
        return;
    }
    default:
        break;
    }
    const auto kids = op.GetChildren();
    for (size_t i = 0; i < kids.size(); ++i) {
        CollectPhysicalDmlTargetTables(kids[i].get(), out);
    }
}

void InvalidateHashListInGpuStore(const std::vector<uint64_t> &hashes, uint64_t &freed_out) {
    freed_out = 0ULL;
    if (hashes.empty()) {
        return;
    }
    const tqex_gpu_store::GpuColumnStoreAPI *store = ResolveFastGpuColumnStoreApi();
    if (!store || !store->invalidate_table) {
        return;
    }
    for (size_t i = 0; i < hashes.size(); ++i) {
        uint64_t freed = 0ULL;
        if (store->invalidate_table(hashes[i], &freed) == 0) {
            freed_out += freed;
        }
    }
}

} // namespace

bool PlanContainsDml(const LogicalOperator &plan) {
    switch (plan.type) {
    case LogicalOperatorType::LOGICAL_INSERT:
    case LogicalOperatorType::LOGICAL_UPDATE:
    case LogicalOperatorType::LOGICAL_DELETE:
    case LogicalOperatorType::LOGICAL_CREATE_TABLE:
        return true;
    default:
        break;
    }
    for (size_t i = 0; i < plan.children.size(); ++i) {
        if (plan.children[i] && PlanContainsDml(*plan.children[i])) {
            return true;
        }
    }
    return false;
}

uint64_t ComputeVersionedGpuTableHash(DuckTableEntry &dt) {
    const std::string db_path = dt.ParentCatalog().GetAttached().GetStorageManager().GetDBPath();
    const TableKey k{db_path, dt.schema.name, dt.name};
    const std::string canonical = k.Canonical();
    std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(dt);
    if (tz) {
        const uint64_t h = tz->table_hash();
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        TrackedTableState &st = reg.tables[canonical];
        st.db_path = db_path;
        st.active_hashes.insert(h);
        return h;
    }
    const uintptr_t storage_ptr = reinterpret_cast<uintptr_t>(&dt.GetStorage());

    auto &reg = Registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    TrackedTableState &st = reg.tables[canonical];
    st.db_path = db_path;
    const uint64_t h = MixBaseHash(db_path, dt.schema.name, dt.name, storage_ptr, st.epoch);
    st.active_hashes.insert(h);
    return h;
}

bool IsTableEligibleForFastGpuStorePlan(DuckTableEntry &dt) {
    if (!dt.deleted && FindTzdbForDuckTable(dt)) {
        return true;
    }
    auto &attached = dt.ParentCatalog().GetAttached();
    if (attached.IsReadOnly()) {
        return true;
    }
    if (!WritableResidentCacheEnabled()) {
        return false;
    }
    auto &manager = attached.GetStorageManager();
    if (!dynamic_cast<SingleFileStorageManager *>(&manager) || !manager.IsLoaded() ||
        manager.InMemory()) {
        return false;
    }
    uint64_t storage_fp = 0ULL;
    if (!InspectWritableTableStorageClean(nullptr, dt, storage_fp)) {
        return false;
    }
    const std::string db_path = manager.GetDBPath();
    const TableKey k{db_path, dt.schema.name, dt.name};
    const std::string canonical = k.Canonical();
    auto &reg = Registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.tables.find(canonical);
    if (it != reg.tables.end() && it->second.dirty_since_checkpoint &&
        it->second.checkpoint_storage_fingerprint == storage_fp) {
        return false;
    }
    return true;
}

bool IsTableCleanForGpuResidentCache(ClientContext &ctx, DuckTableEntry &dt) {
    if (!dt.deleted && FindTzdbForDuckTable(ctx, dt)) {
        if (LocalStorage::Get(DuckTransaction::Get(ctx, dt.catalog)).Find(dt.GetStorage())) {
            return false;
        }
        return true;
    }
    auto &attached = dt.ParentCatalog().GetAttached();
    auto &manager = attached.GetStorageManager();
    if (!dynamic_cast<SingleFileStorageManager *>(&manager) || !manager.IsLoaded() ||
        manager.InMemory()) {
        return false;
    }
    if (attached.IsReadOnly()) {
        if (manager.GetWALSize() != 0) {
            return false;
        }
        return !LocalStorage::Get(DuckTransaction::Get(ctx, dt.catalog)).Find(dt.GetStorage());
    }
    if (!WritableResidentCacheEnabled()) {
        return false;
    }

    const std::string db_path = manager.GetDBPath();
    const TableKey k{db_path, dt.schema.name, dt.name};
    const std::string canonical = k.Canonical();
    const uint64_t total_rows = static_cast<uint64_t>(dt.GetStorage().GetTotalRows());
    const uintptr_t storage_ptr = reinterpret_cast<uintptr_t>(&dt.GetStorage());

    uint64_t storage_fp = 0ULL;
    const bool storage_clean = InspectWritableTableStorageClean(&ctx, dt, storage_fp);

    std::vector<uint64_t> stale_hashes;
    if (!storage_clean) {
        {
            auto &reg = Registry();
            std::lock_guard<std::mutex> lk(reg.mu);
            TrackedTableState &st = reg.tables[canonical];
            st.db_path = db_path;
            st.dirty_since_checkpoint = true;
            st.clean_checkpointed = false;
            if (!st.active_hashes.empty()) {
                ++st.epoch;
                stale_hashes.assign(st.active_hashes.begin(), st.active_hashes.end());
                st.active_hashes.clear();
                ++reg.stats.table_invalidations;
            }
        }
        uint64_t freed = 0ULL;
        InvalidateHashListInGpuStore(stale_hashes, freed);
        if (freed > 0ULL) {
            auto &reg = Registry();
            std::lock_guard<std::mutex> lk(reg.mu);
            reg.stats.bytes_invalidated += freed;
        }
        return false;
    }

    // Authoritative DuckDB storage check proved:
    //   - 0 LocalStorage rows, 0 uncommitted/committed deletes (all RowGroups COUNT_EXACT),
    //   - 0 uncommitted/committed updates (all ColumnSegmentInfo !has_updates && persistent).
    // If this table was previously dirty or its checkpointed storage layout changed,
    // bump epoch and evict stale GPU entries before caching the clean post-checkpoint snapshot.
    {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        TrackedTableState &st = reg.tables[canonical];
        st.db_path = db_path;
        const bool snapshot_changed =
            st.dirty_since_checkpoint || !st.clean_checkpointed ||
            st.checkpoint_rows != total_rows || st.checkpoint_storage_ptr != storage_ptr ||
            st.checkpoint_storage_fingerprint != storage_fp;
        if (snapshot_changed) {
            if (!st.active_hashes.empty()) {
                ++st.epoch;
                stale_hashes.assign(st.active_hashes.begin(), st.active_hashes.end());
                st.active_hashes.clear();
                ++reg.stats.table_invalidations;
            }
            st.clean_checkpointed = true;
            st.dirty_since_checkpoint = false;
            st.checkpoint_rows = total_rows;
            st.checkpoint_storage_ptr = storage_ptr;
            st.checkpoint_storage_fingerprint = storage_fp;
        }
    }
    if (!stale_hashes.empty()) {
        uint64_t freed = 0ULL;
        InvalidateHashListInGpuStore(stale_hashes, freed);
        if (freed > 0ULL) {
            auto &reg = Registry();
            std::lock_guard<std::mutex> lk(reg.mu);
            reg.stats.bytes_invalidated += freed;
        }
    }
    return true;
}

uint64_t InvalidateGpuTableCache(const std::string &db_path, const std::string &schema_name,
                                 const std::string &table_name) {
    const TableKey k{db_path, schema_name, table_name};
    const std::string canonical = k.Canonical();
    std::vector<uint64_t> hashes_to_evict;
    std::unordered_set<uint64_t> seen_hashes;
    {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        TrackedTableState &st = reg.tables[canonical];
        st.db_path = db_path;
        ++st.epoch;
        st.dirty_since_checkpoint = true;
        st.clean_checkpointed = false;
        for (std::unordered_set<uint64_t>::const_iterator it = st.active_hashes.begin();
             it != st.active_hashes.end(); ++it) {
            if (seen_hashes.insert(*it).second) {
                hashes_to_evict.push_back(*it);
            }
        }
        st.active_hashes.clear();
        ++reg.stats.table_invalidations;
    }
    const std::vector<uint64_t> tz_hashes =
        TzdbRegistry::Instance().InvalidateTable(db_path, table_name);
    for (size_t i = 0u; i < tz_hashes.size(); ++i) {
        if (seen_hashes.insert(tz_hashes[i]).second) {
            hashes_to_evict.push_back(tz_hashes[i]);
        }
    }
    uint64_t freed = 0ULL;
    InvalidateHashListInGpuStore(hashes_to_evict, freed);
    if (freed > 0ULL) {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.stats.bytes_invalidated += freed;
    }
    return freed;
}

uint64_t InvalidateGpuDatabaseCache(const std::string &db_path) {
    std::vector<uint64_t> hashes_to_evict;
    std::unordered_set<uint64_t> seen_hashes;
    {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        for (auto it = reg.tables.begin(); it != reg.tables.end(); ++it) {
            if (!db_path.empty() && it->second.db_path != db_path) {
                continue;
            }
            ++it->second.epoch;
            it->second.dirty_since_checkpoint = true;
            it->second.clean_checkpointed = false;
            for (std::unordered_set<uint64_t>::const_iterator hit =
                     it->second.active_hashes.begin();
                 hit != it->second.active_hashes.end(); ++hit) {
                if (seen_hashes.insert(*hit).second) {
                    hashes_to_evict.push_back(*hit);
                }
            }
            it->second.active_hashes.clear();
        }
        ++reg.stats.database_invalidations;
    }
    const std::vector<uint64_t> tz_hashes = TzdbRegistry::Instance().InvalidateDatabase(db_path);
    for (size_t i = 0u; i < tz_hashes.size(); ++i) {
        if (seen_hashes.insert(tz_hashes[i]).second) {
            hashes_to_evict.push_back(tz_hashes[i]);
        }
    }
    uint64_t freed = 0ULL;
    InvalidateHashListInGpuStore(hashes_to_evict, freed);
    if (freed > 0ULL) {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.stats.bytes_invalidated += freed;
    }
    return freed;
}

void HandleDmlOrDdlCacheBarrier(ClientContext &context, const LogicalOperator *plan_or_null,
                                StatementType stmt_type) {
    switch (stmt_type) {
    case StatementType::SELECT_STATEMENT:
    case StatementType::PREPARE_STATEMENT:
    case StatementType::EXECUTE_STATEMENT:
    case StatementType::EXPLAIN_STATEMENT:
    case StatementType::SET_STATEMENT:
    case StatementType::PRAGMA_STATEMENT:
    case StatementType::VARIABLE_SET_STATEMENT:
        return;
    default:
        break;
    }

    if (plan_or_null) {
        std::vector<TableKey> targets;
        CollectDmlTargetTables(*plan_or_null, targets);
        if (!targets.empty()) {
            for (size_t i = 0; i < targets.size(); ++i) {
                InvalidateGpuTableCache(targets[i].db_path, targets[i].schema, targets[i].table);
            }
            return;
        }
    }

    if (stmt_type == StatementType::INSERT_STATEMENT ||
        stmt_type == StatementType::UPDATE_STATEMENT ||
        stmt_type == StatementType::DELETE_STATEMENT ||
        stmt_type == StatementType::ALTER_STATEMENT ||
        stmt_type == StatementType::DROP_STATEMENT ||
        stmt_type == StatementType::CREATE_STATEMENT ||
        stmt_type == StatementType::COPY_STATEMENT ||
        stmt_type == StatementType::COPY_DATABASE_STATEMENT ||
        stmt_type == StatementType::VACUUM_STATEMENT ||
        stmt_type == StatementType::ATTACH_STATEMENT ||
        stmt_type == StatementType::DETACH_STATEMENT) {
        std::string active_db_path;
        try {
            active_db_path =
                Catalog::GetCatalog(context, INVALID_CATALOG).GetAttached().GetStorageManager().GetDBPath();
        } catch (...) {
            active_db_path.clear();
        }
        InvalidateGpuDatabaseCache(active_db_path);
    }
}

void HandlePreparedDmlCacheBarrier(ClientContext &context, const PhysicalOperator &root,
                                   StatementType stmt_type) {
    std::vector<TableKey> targets;
    CollectPhysicalDmlTargetTables(root, targets);
    if (!targets.empty()) {
        for (size_t i = 0; i < targets.size(); ++i) {
            InvalidateGpuTableCache(targets[i].db_path, targets[i].schema, targets[i].table);
        }
        return;
    }
    if (stmt_type == StatementType::INSERT_STATEMENT ||
        stmt_type == StatementType::UPDATE_STATEMENT ||
        stmt_type == StatementType::DELETE_STATEMENT ||
        stmt_type == StatementType::ALTER_STATEMENT ||
        stmt_type == StatementType::DROP_STATEMENT ||
        stmt_type == StatementType::COPY_STATEMENT ||
        stmt_type == StatementType::COPY_DATABASE_STATEMENT ||
        stmt_type == StatementType::VACUUM_STATEMENT) {
        HandleDmlOrDdlCacheBarrier(context, nullptr, stmt_type);
    }
}

uint64_t EvictGpuResidentCacheForOom(uint64_t target_free_bytes) {
    const tqex_gpu_store::GpuColumnStoreAPI *store = ResolveFastGpuColumnStoreApi();
    if (!store || !store->evict_to_free) {
        return 0ULL;
    }
    uint64_t freed = 0ULL;
    if (store->evict_to_free(target_free_bytes, &freed) != 0) {
        return 0ULL;
    }
    if (freed > 0ULL) {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        ++reg.stats.oom_evictions;
        reg.stats.oom_bytes_freed += freed;
    }
    return freed;
}

TableCacheInvalidationStats GetTableCacheInvalidationStats() {
    auto &reg = Registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    return reg.stats;
}

} // namespace tqex
} // namespace duckdb
