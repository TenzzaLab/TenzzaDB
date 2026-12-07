// SPDX-License-Identifier: Apache-2.0
// Incremental per-table GPU cache invalidation and clean checkpoint tracking
// for writable and read-only persistent DuckDB tables (strict -std=c++11).

#include "runtime/table_cache_invalidation.hpp"

#include "runtime/tcr_primitives_api.hpp"
#include "tqex_gpu_column_store_c_api.h"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/planner/operator/logical_create_table.hpp"
#include "duckdb/planner/operator/logical_delete.hpp"
#include "duckdb/planner/operator/logical_insert.hpp"
#include "duckdb/planner/operator/logical_update.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_manager.hpp"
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
#if !defined(_WIN32)
    static std::mutex mu;
    static bool resolved = false;
    static const tqex_gpu_store::GpuColumnStoreAPI *cached = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (resolved) {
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
            resolved = (cached != nullptr);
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
    std::unordered_set<uint64_t> active_hashes;

    TrackedTableState()
        : epoch(0ULL),
          clean_checkpointed(false),
          dirty_since_checkpoint(false),
          checkpoint_rows(0ULL),
          checkpoint_storage_ptr(0) {}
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

uint64_t MixBaseHash(const std::string &db_path, const std::string &schema,
                     const std::string &table, uintptr_t storage_ptr, uint64_t epoch) {
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix_str = [&](const std::string &s) {
        for (size_t i = 0; i < s.size(); ++i) {
            h ^= static_cast<unsigned char>(s[i]);
            h *= 0x100000001B3ULL;
        }
        h ^= 0xFFu;
        h *= 0x100000001B3ULL;
    };
    mix_str(db_path);
    mix_str(schema);
    mix_str(table);
    h ^= static_cast<uint64_t>(storage_ptr);
    h *= 0xBF58476D1CE4E5B9ULL;
    if (epoch != 0ULL) {
        h ^= epoch * 0x9E3779B97F4A7C15ULL;
        h *= 0x94D049BB133111EBULL;
    }
    return h ^ (h >> 31);
}

void CollectDmlTargetTables(const LogicalOperator &op, std::vector<TableKey> &out) {
    auto record_table = [&](TableCatalogEntry &tbl) {
        if (!tbl.IsDuckTable()) {
            return;
        }
        auto &dt = tbl.Cast<DuckTableEntry>();
        TableKey k;
        k.db_path = dt.ParentCatalog().GetAttached().GetStorageManager().GetDBPath();
        k.schema = dt.schema.name;
        k.table = dt.name;
        out.push_back(std::move(k));
    };

    switch (op.type) {
    case LogicalOperatorType::LOGICAL_INSERT:
        record_table(op.Cast<LogicalInsert>().table);
        break;
    case LogicalOperatorType::LOGICAL_UPDATE:
        record_table(op.Cast<LogicalUpdate>().table);
        break;
    case LogicalOperatorType::LOGICAL_DELETE:
        record_table(op.Cast<LogicalDelete>().table);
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

uint64_t ComputeVersionedGpuTableHash(DuckTableEntry &dt) {
    const std::string db_path = dt.ParentCatalog().GetAttached().GetStorageManager().GetDBPath();
    const TableKey k{db_path, dt.schema.name, dt.name};
    const std::string canonical = k.Canonical();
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
    auto &attached = dt.ParentCatalog().GetAttached();
    if (attached.IsReadOnly()) {
        return true;
    }
    if (!WritableResidentCacheEnabled()) {
        return false;
    }
    auto &manager = attached.GetStorageManager();
    if (!dynamic_cast<SingleFileStorageManager *>(&manager) || !manager.IsLoaded() ||
        manager.InMemory() || !dt.GetStorage().IsMainTable()) {
        return false;
    }
    const idx_t wal_size = manager.GetWALSize();
    const std::string db_path = manager.GetDBPath();
    const TableKey k{db_path, dt.schema.name, dt.name};
    const std::string canonical = k.Canonical();
    const uint64_t total_rows = static_cast<uint64_t>(dt.GetStorage().GetTotalRows());
    const uintptr_t storage_ptr = reinterpret_cast<uintptr_t>(&dt.GetStorage());

    auto &reg = Registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.tables.find(canonical);
    if (wal_size == 0) {
        if (it != reg.tables.end() && it->second.dirty_since_checkpoint) {
            return true;
        }
        return true;
    }
    if (it == reg.tables.end()) {
        return false;
    }
    const TrackedTableState &st = it->second;
    return st.clean_checkpointed && !st.dirty_since_checkpoint &&
           st.checkpoint_rows == total_rows && st.checkpoint_storage_ptr == storage_ptr;
}

bool IsTableCleanForGpuResidentCache(ClientContext &ctx, DuckTableEntry &dt) {
    auto &attached = dt.ParentCatalog().GetAttached();
    auto &manager = attached.GetStorageManager();
    if (!dynamic_cast<SingleFileStorageManager *>(&manager) || !manager.IsLoaded() ||
        manager.InMemory()) {
        return false;
    }
    if (LocalStorage::Get(DuckTransaction::Get(ctx, dt.catalog)).Find(dt.GetStorage())) {
        return false;
    }
    const bool is_ro = attached.IsReadOnly();
    const idx_t wal_size = manager.GetWALSize();
    if (is_ro) {
        return wal_size == 0;
    }
    if (!WritableResidentCacheEnabled()) {
        return false;
    }
    if (!dt.GetStorage().IsMainTable()) {
        return false;
    }

    const std::string db_path = manager.GetDBPath();
    const TableKey k{db_path, dt.schema.name, dt.name};
    const std::string canonical = k.Canonical();
    const uint64_t total_rows = static_cast<uint64_t>(dt.GetStorage().GetTotalRows());
    const uintptr_t storage_ptr = reinterpret_cast<uintptr_t>(&dt.GetStorage());

    auto &reg = Registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    TrackedTableState &st = reg.tables[canonical];
    st.db_path = db_path;

    if (wal_size == 0) {
        // Clean checkpoint state (0 WAL, 0 local storage): safe for resident GPU caching.
        if (st.dirty_since_checkpoint || !st.clean_checkpointed ||
            st.checkpoint_rows != total_rows || st.checkpoint_storage_ptr != storage_ptr) {
            if (!st.active_hashes.empty() &&
                (st.dirty_since_checkpoint || st.checkpoint_rows != total_rows ||
                 st.checkpoint_storage_ptr != storage_ptr)) {
                ++st.epoch;
            }
            st.clean_checkpointed = true;
            st.dirty_since_checkpoint = false;
            st.checkpoint_rows = total_rows;
            st.checkpoint_storage_ptr = storage_ptr;
        }
        return true;
    }

    // WAL > 0 because some table in this database was written since last CHECKPOINT.
    // An unmodified sibling table whose checkpoint snapshot and storage pointer match
    // remains 100% clean and keeps its resident GPU columns without unnecessary eviction.
    return st.clean_checkpointed && !st.dirty_since_checkpoint &&
           st.checkpoint_rows == total_rows && st.checkpoint_storage_ptr == storage_ptr;
}

uint64_t InvalidateGpuTableCache(const std::string &db_path, const std::string &schema_name,
                                 const std::string &table_name) {
    const TableKey k{db_path, schema_name, table_name};
    const std::string canonical = k.Canonical();
    std::vector<uint64_t> hashes_to_evict;
    {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        TrackedTableState &st = reg.tables[canonical];
        st.db_path = db_path;
        ++st.epoch;
        st.dirty_since_checkpoint = true;
        st.clean_checkpointed = false;
        hashes_to_evict.assign(st.active_hashes.begin(), st.active_hashes.end());
        st.active_hashes.clear();
        ++reg.stats.table_invalidations;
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
            hashes_to_evict.insert(hashes_to_evict.end(), it->second.active_hashes.begin(),
                                   it->second.active_hashes.end());
            it->second.active_hashes.clear();
        }
        ++reg.stats.database_invalidations;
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

    // For broad DDL/COPY/DROP/ALTER/TRUNCATE/TRANSACTION/CHECKPOINT statements whose target
    // table is not in a DML logical plan, invalidate tracked tables for the active database.
    if (stmt_type == StatementType::INSERT_STATEMENT ||
        stmt_type == StatementType::UPDATE_STATEMENT ||
        stmt_type == StatementType::DELETE_STATEMENT ||
        stmt_type == StatementType::ALTER_STATEMENT ||
        stmt_type == StatementType::DROP_STATEMENT ||
        stmt_type == StatementType::CREATE_STATEMENT ||
        stmt_type == StatementType::COPY_STATEMENT ||
        stmt_type == StatementType::COPY_DATABASE_STATEMENT ||
        stmt_type == StatementType::TRANSACTION_STATEMENT ||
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
