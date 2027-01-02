// SPDX-License-Identifier: Apache-2.0
// Incremental per-table GPU cache invalidation and authoritative DuckDB MVCC
// clean-checkpoint verification for writable and read-only persistent tables
// (strict -std=c++11).

#include "storage/table_cache_invalidation.hpp"

#include "abi/engine_loader.hpp"
#include "compat/duckdb_host_cast.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/checksum.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/operator/helper/physical_execute.hpp"
#include "duckdb/execution/operator/helper/physical_prepare.hpp"
#include "duckdb/execution/operator/persistent/physical_batch_insert.hpp"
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
#include "duckdb/storage/block_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_info.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/storage/table_storage_info.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/duck_transaction_manager.hpp"
#include "duckdb/transaction/local_storage.hpp"
#include "duckdb/transaction/transaction_manager.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

typedef const TenzzaColumnStoreAPI *(*GpuColumnStoreApiFn)();

const TenzzaColumnStoreAPI *ResolveFastGpuColumnStoreApi() {
    if (NativeEngineBackend::IsFastScanReadyNow()) {
        if (const auto *api = NativeEngineBackend::FastGpuColumnStoreAPI()) {
            return api;
        }
    }
    GpuColumnStoreApiFn fn =
        ResolveEngineSymbolIfLoaded<GpuColumnStoreApiFn>("tenzza_storage_column_store_api");
    return (fn != nullptr) ? fn() : nullptr;
}

bool WritableResidentCacheEnabled() {
    const char *env = std::getenv("TENZZA_WRITABLE_RESIDENT_CACHE");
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
    uint64_t checkpoint_dml_barrier_epoch;
    idx_t checkpoint_catalog_version;
    uint64_t checkpoint_header_iteration;
    bool has_checkpoint_header_iteration;
    transaction_t clean_certified_min_start_time;
    std::unordered_set<uint64_t> active_hashes;

    TrackedTableState()
        : epoch(0ULL),
          clean_checkpointed(false),
          dirty_since_checkpoint(false),
          checkpoint_rows(0ULL),
          checkpoint_storage_ptr(0),
          checkpoint_storage_fingerprint(0ULL),
          checkpoint_dml_barrier_epoch(0ULL),
          checkpoint_catalog_version(0),
          checkpoint_header_iteration(0ULL),
          has_checkpoint_header_iteration(false),
          clean_certified_min_start_time(0) {}
};

#if !defined(_WIN32)
struct HeaderFdEntry {
    int fd;
    dev_t dev;
    ino_t ino;

    HeaderFdEntry(int fd_in, dev_t dev_in, ino_t ino_in) : fd(fd_in), dev(dev_in), ino(ino_in) {}
    ~HeaderFdEntry() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    HeaderFdEntry(const HeaderFdEntry &) = delete;
    HeaderFdEntry &operator=(const HeaderFdEntry &) = delete;
};

struct HeaderFdCache {
    std::mutex mu;
    std::unordered_map<std::string, std::shared_ptr<HeaderFdEntry>> entries;
};

HeaderFdCache &DbHeaderFdCache() {
    static HeaderFdCache cache;
    return cache;
}

void EvictDbHeaderFd(const std::string &db_path) {
    if (db_path.empty()) {
        return;
    }
    auto &cache = DbHeaderFdCache();
    std::lock_guard<std::mutex> lk(cache.mu);
    cache.entries.erase(db_path);
}

bool ParseDuckDbHeaderIteration(uint8_t *hdr_base, uint64_t &iter_out) {
    const size_t kHdrSize = static_cast<size_t>(Storage::FILE_HEADER_SIZE);
    const size_t kBlkHdr = static_cast<size_t>(Storage::DEFAULT_BLOCK_HEADER_SIZE);
    uint64_t stored_csum = 0ULL;
    std::memcpy(&stored_csum, hdr_base, sizeof(uint64_t));
    const uint64_t computed_csum = Checksum(hdr_base + kBlkHdr, kHdrSize - kBlkHdr);
    if (stored_csum != computed_csum) {
        return false;
    }
    std::memcpy(&iter_out, hdr_base + kBlkHdr, sizeof(uint64_t));
    return true;
}
#else
void EvictDbHeaderFd(const std::string &) {}
#endif

// O(1) authoritative DuckDB checkpoint epoch reader (~1 us from OS page cache).
// Reads both alternating persisted DatabaseHeader pages (h1 at FILE_HEADER_SIZE,
// h2 at FILE_HEADER_SIZE * 2), verifies each header's DuckDB checksum, and returns
// max(h1.iteration, h2.iteration). Fails closed (returns false) for remote, encrypted,
// non-default block-header, non-POSIX, or mid-write/corrupt header states.
bool ReadDuckDbCheckpointHeaderIteration(StorageManager &manager, uint64_t &iter_out) {
    iter_out = 0ULL;
#if defined(_WIN32)
    (void)manager;
    return false;
#else
    if (!IsPersistentSingleFileStorage(manager.GetAttached())) {
        return false;
    }
    BlockManager &bm = manager.GetBlockManager();
    if (bm.IsRemote() || bm.InMemory()) {
        return false;
    }
    if (bm.GetBlockHeaderSize() != Storage::DEFAULT_BLOCK_HEADER_SIZE) {
        return false;
    }
    const std::string db_path = manager.GetDBPath();
    if (db_path.empty()) {
        return false;
    }
    struct stat st_path;
    if (::stat(db_path.c_str(), &st_path) != 0 || !S_ISREG(st_path.st_mode)) {
        return false;
    }
    const size_t kHdrSize = static_cast<size_t>(Storage::FILE_HEADER_SIZE);
    if (st_path.st_size < static_cast<off_t>(kHdrSize * 3u)) {
        return false;
    }

    std::shared_ptr<HeaderFdEntry> holder;
    {
        auto &cache = DbHeaderFdCache();
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.entries.find(db_path);
        if (it != cache.entries.end() && it->second &&
            it->second->dev == st_path.st_dev && it->second->ino == st_path.st_ino) {
            holder = it->second;
        }
    }
    if (!holder) {
        const int fd = ::open(db_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return false;
        }
        struct stat st_fd;
        if (::fstat(fd, &st_fd) != 0 || !S_ISREG(st_fd.st_mode) ||
            st_fd.st_size < static_cast<off_t>(kHdrSize * 3u)) {
            ::close(fd);
            return false;
        }
        holder = std::make_shared<HeaderFdEntry>(fd, st_fd.st_dev, st_fd.st_ino);
        auto &cache = DbHeaderFdCache();
        std::lock_guard<std::mutex> lk(cache.mu);
        if (cache.entries.size() >= 64u && cache.entries.find(db_path) == cache.entries.end()) {
            cache.entries.erase(cache.entries.begin());
        }
        cache.entries[db_path] = holder;
    }

    const size_t kTwoHdrs = kHdrSize * 2u;
    uint8_t buf[Storage::FILE_HEADER_SIZE * 2u];
    size_t got = 0u;
    while (got < kTwoHdrs) {
        const ssize_t n = ::pread(holder->fd, buf + got, kTwoHdrs - got,
                                  static_cast<off_t>(kHdrSize + got));
        if (n <= 0) {
            return false;
        }
        got += static_cast<size_t>(n);
    }
    uint64_t iter1 = 0ULL;
    uint64_t iter2 = 0ULL;
    if (!ParseDuckDbHeaderIteration(buf, iter1) ||
        !ParseDuckDbHeaderIteration(buf + kHdrSize, iter2)) {
        return false;
    }
    iter_out = (iter1 >= iter2) ? iter1 : iter2;
    return true;
#endif
}

struct MutationRegistryState {
    std::mutex mu;
    std::unordered_map<std::string, TrackedTableState> tables;
    uint64_t dml_barrier_epoch;
    TableCacheInvalidationStats stats;

    MutationRegistryState() : dml_barrier_epoch(0ULL) {}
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
uint64_t ComputeVersionedHashLocked(TrackedTableState &st,
                                    const std::shared_ptr<TzdbTableHandle> &tz,
                                    const std::string &db_path,
                                    const std::string &schema_name,
                                    const std::string &table_name,
                                    uintptr_t storage_ptr) {
    st.db_path = db_path;
    const uint64_t h = tz ? tz->table_hash()
                          : MixBaseHash(db_path, schema_name, table_name, storage_ptr, st.epoch);
    st.active_hashes.insert(h);
    return h;
}

bool InspectWritableTableStorageClean(ClientContext *ctx_or_null, DuckTableEntry &dt,
                                      uint64_t &fingerprint_out,
                                      TableMvccCacheStatus *dirty_status_out = nullptr) {
    fingerprint_out = 0ULL;
    auto set_status = [&](TableMvccCacheStatus s) {
        if (dirty_status_out) {
            *dirty_status_out = s;
        }
    };
    if (dt.deleted) {
        set_status(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX);
        return false;
    }
    DataTable &storage = dt.GetStorage();
    if (!storage.IsMainTable() || !storage.IsRoot()) {
        set_status(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX);
        return false;
    }
    const uint64_t total_rows = static_cast<uint64_t>(storage.GetTotalRows());
    if (ctx_or_null != nullptr) {
        if (LocalStorage::Get(DuckTransaction::Get(*ctx_or_null, dt.catalog)).Find(storage)) {
            set_status(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX);
            return false;
        }
        if (total_rows > 0ULL) {
            const vector<PartitionStatistics> pstats = storage.GetPartitionStats(*ctx_or_null);
            uint64_t part_rows = 0ULL;
            for (size_t i = 0; i < pstats.size(); ++i) {
                if (pstats[i].count_type != CountType::COUNT_EXACT) {
                    set_status(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX);
                    return false;
                }
                part_rows += static_cast<uint64_t>(pstats[i].count);
            }
            if (part_rows != total_rows) {
                set_status(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX);
                return false;
            }
        }
    }

    const vector<ColumnSegmentInfo> segs = storage.GetColumnSegmentInfo();
    if (total_rows > 0ULL && segs.empty()) {
        set_status(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY);
        return false;
    }
    uint64_t fp = 0xCBF29CE484222325ULL;
    MixU64(fp, total_rows);
    MixU64(fp, static_cast<uint64_t>(storage.ColumnCount()));
    for (size_t i = 0; i < segs.size(); ++i) {
        const ColumnSegmentInfo &s = segs[i];
        if (s.has_updates) {
            set_status(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX);
            return false;
        }
        if (!s.persistent) {
            set_status(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY);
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
    DuckTableEntry *dt = TryAsDuckTableEntry(&const_cast<TableCatalogEntry &>(tbl));
    if (!dt) {
        return;
    }
    std::string db_path;
    if (!TryGetDuckStorageDbPath(dt->ParentCatalog().GetAttached(), db_path)) {
        return;
    }
    TableKey k;
    k.db_path = std::move(db_path);
    k.schema = dt->schema.name;
    k.table = dt->name;
    out.push_back(std::move(k));
}

void RecordSchemaTableKey(const SchemaCatalogEntry &schema, const std::string &table_name,
                          std::vector<TableKey> &out, bool *unresolved_out = nullptr) {
    std::string db_path;
    if (!TryGetDuckStorageDbPath(
            const_cast<AttachedDatabase &>(schema.ParentCatalog().GetAttached()), db_path)) {
        if (unresolved_out) {
            *unresolved_out = true;
        }
        return;
    }
    TableKey k;
    k.db_path = std::move(db_path);
    k.schema = schema.name;
    k.table = table_name;
    out.push_back(std::move(k));
}

void CollectDmlTargetTables(const LogicalOperator &op, std::vector<TableKey> &out) {
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_INSERT:
        RecordTableKey(static_cast<const LogicalInsert &>(op).table, out);
        break;
    case LogicalOperatorType::LOGICAL_UPDATE:
        RecordTableKey(static_cast<const LogicalUpdate &>(op).table, out);
        break;
    case LogicalOperatorType::LOGICAL_DELETE:
        RecordTableKey(static_cast<const LogicalDelete &>(op).table, out);
        break;
    case LogicalOperatorType::LOGICAL_CREATE_TABLE: {
        const auto &ct = static_cast<const LogicalCreateTable &>(op);
        if (ct.info) {
            RecordSchemaTableKey(ct.schema, ct.info->Base().table, out);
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

void CollectPhysicalDmlTargetTables(ClientContext &context, const PhysicalOperator &op,
                                    int &all_duck_catalogs_state, std::vector<TableKey> &out,
                                    bool &saw_unresolved_dml) {
    auto ensure_all_duck_catalogs = [&]() -> bool {
        if (all_duck_catalogs_state < 0) {
            all_duck_catalogs_state = AllAttachedCatalogsAreDuckCatalogs(context) ? 1 : 0;
        }
        return all_duck_catalogs_state == 1;
    };
    switch (op.type) {
    case PhysicalOperatorType::INSERT:
    case PhysicalOperatorType::CREATE_TABLE_AS: {
        if (!ensure_all_duck_catalogs()) {
            saw_unresolved_dml = true;
            break;
        }
        const auto &ins = static_cast<const PhysicalInsert &>(op);
        if (ins.insert_table) {
            RecordTableKey(*ins.insert_table, out);
        } else if (ins.schema && ins.info) {
            RecordSchemaTableKey(*ins.schema, ins.info->Base().table, out, &saw_unresolved_dml);
        } else {
            saw_unresolved_dml = true;
        }
        break;
    }
    case PhysicalOperatorType::BATCH_INSERT:
    case PhysicalOperatorType::BATCH_CREATE_TABLE_AS: {
        if (!ensure_all_duck_catalogs()) {
            saw_unresolved_dml = true;
            break;
        }
        const auto &bins = static_cast<const PhysicalBatchInsert &>(op);
        if (bins.insert_table) {
            RecordTableKey(*bins.insert_table, out);
        } else if (bins.schema && bins.info) {
            RecordSchemaTableKey(*bins.schema, bins.info->Base().table, out, &saw_unresolved_dml);
        } else {
            saw_unresolved_dml = true;
        }
        break;
    }
    case PhysicalOperatorType::UPDATE:
        if (!ensure_all_duck_catalogs()) {
            saw_unresolved_dml = true;
        } else {
            RecordTableKey(static_cast<const PhysicalUpdate &>(op).tableref, out);
        }
        break;
    case PhysicalOperatorType::DELETE_OPERATOR:
        if (!ensure_all_duck_catalogs()) {
            saw_unresolved_dml = true;
        } else {
            RecordTableKey(static_cast<const PhysicalDelete &>(op).tableref, out);
        }
        break;
    case PhysicalOperatorType::EXECUTE:
        CollectPhysicalDmlTargetTables(context, static_cast<const PhysicalExecute &>(op).plan,
                                       all_duck_catalogs_state, out, saw_unresolved_dml);
        return;
    case PhysicalOperatorType::PREPARE: {
        const auto &prep = static_cast<const PhysicalPrepare &>(op);
        if (prep.prepared && prep.prepared->physical_plan) {
            CollectPhysicalDmlTargetTables(context, prep.prepared->physical_plan->Root(),
                                           all_duck_catalogs_state, out, saw_unresolved_dml);
        }
        return;
    }
    default:
        break;
    }
    const auto kids = op.GetChildren();
    for (size_t i = 0; i < kids.size(); ++i) {
        CollectPhysicalDmlTargetTables(context, kids[i].get(), all_duck_catalogs_state, out,
                                       saw_unresolved_dml);
    }
}

void InvalidateHashListInGpuStore(const std::vector<uint64_t> &hashes, uint64_t &freed_out) {
    freed_out = 0ULL;
    if (hashes.empty()) {
        return;
    }
    const TenzzaColumnStoreAPI *store = ResolveFastGpuColumnStoreApi();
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
    if (!IsPersistentSingleFileStorage(attached)) {
        return false;
    }
    auto &manager = attached.GetStorageManager();
    DataTable &storage = dt.GetStorage();
    const std::string db_path = manager.GetDBPath();
    const TableKey k{db_path, dt.schema.name, dt.name};
    const std::string canonical = k.Canonical();
    const uint64_t total_rows = static_cast<uint64_t>(storage.GetTotalRows());
    const uintptr_t storage_ptr = reinterpret_cast<uintptr_t>(&storage);
    uint64_t header_iter = 0ULL;
    const bool has_header_iter = ReadDuckDbCheckpointHeaderIteration(manager, header_iter);
    if (!dt.deleted && storage.IsMainTable() && storage.IsRoot() && manager.GetWALSize() == 0 &&
        has_header_iter) {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.tables.find(canonical);
        if (it != reg.tables.end() && it->second.clean_checkpointed &&
            !it->second.dirty_since_checkpoint && it->second.checkpoint_rows == total_rows &&
            it->second.checkpoint_storage_ptr == storage_ptr &&
            it->second.checkpoint_dml_barrier_epoch == reg.dml_barrier_epoch &&
            it->second.has_checkpoint_header_iteration &&
            it->second.checkpoint_header_iteration == header_iter) {
            return true;
        }
    }
    uint64_t storage_fp = 0ULL;
    if (!InspectWritableTableStorageClean(nullptr, dt, storage_fp)) {
        return false;
    }
    auto &reg = Registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.tables.find(canonical);
    if (it != reg.tables.end() && it->second.dirty_since_checkpoint &&
        it->second.checkpoint_storage_fingerprint == storage_fp &&
        (!has_header_iter || !it->second.has_checkpoint_header_iteration ||
         it->second.checkpoint_header_iteration == header_iter)) {
        return false;
    }
    return true;
}

TableMvccSnapshot CheckTableMvccForResidentCache(ClientContext &ctx, DuckTableEntry &dt) {
    if (dt.deleted) {
        return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
    }
    DataTable &storage = dt.GetStorage();
    if (!storage.IsMainTable() || !storage.IsRoot()) {
        return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
    }
    DuckTransaction &tx = DuckTransaction::Get(ctx, dt.catalog);
    if (LocalStorage::Get(tx).Find(storage)) {
        return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
    }

    auto &attached = dt.ParentCatalog().GetAttached();
    const bool is_sf = HasSingleFileStorageManager(attached);
    if (!is_sf) {
        return TableMvccSnapshot(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY, 0ULL);
    }
    auto &manager = attached.GetStorageManager();
    const bool persistent_loaded = IsPersistentSingleFileStorage(attached);
    const idx_t wal_size = persistent_loaded ? manager.GetWALSize() : 0;
    const std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt);
    const uint64_t total_rows = static_cast<uint64_t>(storage.GetTotalRows());
    const bool tx_changes_made = tx.ChangesMade();
    const std::string db_path = manager.GetDBPath();
    const TableKey k{db_path, dt.schema.name, dt.name};
    const std::string canonical = k.Canonical();
    const uintptr_t storage_ptr = reinterpret_cast<uintptr_t>(&storage);

    // 1. O(1) fast path for read-only persistent tables (plain DuckDB or .tzdb companion).
    if (attached.IsReadOnly()) {
        if (tx_changes_made) {
            return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
        }
        if (!tz && !persistent_loaded) {
            return TableMvccSnapshot(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY, 0ULL);
        }
        if (is_sf && wal_size != 0) {
            return TableMvccSnapshot(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY, 0ULL);
        }
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        TrackedTableState &st = reg.tables[canonical];
        const uint64_t h = ComputeVersionedHashLocked(
            st, tz, db_path, dt.schema.name, dt.name, storage_ptr);
        return TableMvccSnapshot(TableMvccCacheStatus::CLEAN_COMMITTED, h);
    }

    // 2. O(1) fast path for 0-row `.tzdb` companion shells (uncommitted INSERT already
    //    rejected above via LocalStorage::Find; committed INSERT raises total_rows > 0).
    if (tz && total_rows == 0ULL) {
        if (is_sf && wal_size != 0) {
            return TableMvccSnapshot(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY, 0ULL);
        }
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        TrackedTableState &st = reg.tables[canonical];
        const uint64_t h = ComputeVersionedHashLocked(
            st, tz, db_path, dt.schema.name, dt.name, storage_ptr);
        return TableMvccSnapshot(TableMvccCacheStatus::CLEAN_COMMITTED, h);
    }

    // 3. Writable persistent tables (both plain DuckDB AND populated `.tzdb` companions).
    if (!persistent_loaded) {
        return TableMvccSnapshot(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY, 0ULL);
    }
    if (!tz && !WritableResidentCacheEnabled()) {
        return TableMvccSnapshot(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY, 0ULL);
    }

    DuckTransactionManager *tx_mgr = TryAsDuckTransactionManager(TransactionManager::Get(attached));
    const idx_t wal_before = wal_size;
    const uint64_t total_rows_before = total_rows;
    const idx_t cat_ver_before = tx_mgr ? tx_mgr->GetCatalogVersion(tx) : 0;
    uint64_t header_iter_before = 0ULL;
    const bool has_header_iter_before =
        ReadDuckDbCheckpointHeaderIteration(manager, header_iter_before);

    // 3a. Snapshot barrier_before strictly before 3b AND perform O(1) clean-checkpointed
    //     cache lookup when no DML/DDL barrier, WAL write, persisted header iteration
    //     advance, local tx change, row-count change, or catalog-version advance occurred.
    uint64_t barrier_before = 0ULL;
    {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        barrier_before = reg.dml_barrier_epoch;
        if (!tx_changes_made && wal_before == 0 && has_header_iter_before) {
            auto it = reg.tables.find(canonical);
            if (it != reg.tables.end()) {
                TrackedTableState &st = it->second;
                if (st.clean_checkpointed && !st.dirty_since_checkpoint &&
                    st.checkpoint_rows == total_rows_before &&
                    st.checkpoint_storage_ptr == storage_ptr &&
                    st.checkpoint_dml_barrier_epoch == barrier_before &&
                    st.checkpoint_catalog_version == cat_ver_before &&
                    st.has_checkpoint_header_iteration &&
                    st.checkpoint_header_iteration == header_iter_before) {
                    if (st.clean_certified_min_start_time > 0 &&
                        tx.start_time < st.clean_certified_min_start_time) {
                        return TableMvccSnapshot(TableMvccCacheStatus::DIRTY_UNCOMMITTED_TX, 0ULL);
                    }
                    const uint64_t h = ComputeVersionedHashLocked(
                        st, tz, db_path, dt.schema.name, dt.name, storage_ptr);
                    return TableMvccSnapshot(TableMvccCacheStatus::CLEAN_COMMITTED, h);
                }
            }
        }
    }

    // 3b. Authoritative cold / post-DML storage inspection (runs once per clean epoch).
    uint64_t storage_fp = 0ULL;
    TableMvccCacheStatus dirty_status = TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY;
    const bool storage_clean =
        InspectWritableTableStorageClean(&ctx, dt, storage_fp, &dirty_status);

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
        return TableMvccSnapshot(dirty_status, 0ULL);
    }

    // Re-read post-inspection invariants strictly after InspectWritableTableStorageClean
    // so any concurrent DML, WAL commit, or CHECKPOINT causes fail-closed rejection
    // rather than certifying stale state.
    const idx_t wal_after = manager.GetWALSize();
    const uint64_t total_rows_after = static_cast<uint64_t>(storage.GetTotalRows());
    const idx_t cat_ver_after = tx_mgr ? tx_mgr->GetCatalogVersion(tx) : 0;
    uint64_t header_iter_after = 0ULL;
    const bool has_header_iter_after =
        ReadDuckDbCheckpointHeaderIteration(manager, header_iter_after);

    uint64_t committed_hash = 0ULL;
    bool certified = false;
    {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        const bool can_certify_clean =
            (reg.dml_barrier_epoch == barrier_before) && !tx_changes_made &&
            (wal_before == 0) && (wal_after == 0) &&
            has_header_iter_before && has_header_iter_after &&
            (header_iter_after == header_iter_before) &&
            (total_rows_after == total_rows_before) &&
            (cat_ver_after == cat_ver_before);
        if (can_certify_clean) {
            TrackedTableState &st = reg.tables[canonical];
            st.db_path = db_path;
            const bool was_dirty = st.dirty_since_checkpoint;
            const bool prev_had_fingerprint = (st.checkpoint_storage_fingerprint != 0ULL);
            const bool header_iter_changed =
                !st.has_checkpoint_header_iteration ||
                st.checkpoint_header_iteration != header_iter_after;
            const bool snapshot_changed =
                was_dirty || !st.clean_checkpointed || st.checkpoint_rows != total_rows_after ||
                st.checkpoint_storage_ptr != storage_ptr ||
                st.checkpoint_storage_fingerprint != storage_fp || header_iter_changed;
            if (snapshot_changed) {
                if (!st.active_hashes.empty()) {
                    ++st.epoch;
                    stale_hashes.assign(st.active_hashes.begin(), st.active_hashes.end());
                    st.active_hashes.clear();
                    ++reg.stats.table_invalidations;
                }
                st.checkpoint_rows = total_rows_after;
                st.checkpoint_storage_ptr = storage_ptr;
                st.checkpoint_storage_fingerprint = storage_fp;
                if (was_dirty || prev_had_fingerprint) {
                    st.clean_certified_min_start_time =
                        std::max(st.clean_certified_min_start_time, tx.start_time);
                }
            }
            st.clean_checkpointed = true;
            st.dirty_since_checkpoint = false;
            st.checkpoint_dml_barrier_epoch = barrier_before;
            st.checkpoint_catalog_version = cat_ver_after;
            st.checkpoint_header_iteration = header_iter_after;
            st.has_checkpoint_header_iteration = true;
            committed_hash = ComputeVersionedHashLocked(
                st, tz, db_path, dt.schema.name, dt.name, storage_ptr);
            certified = true;
        }
    }
    if (!certified) {
        return TableMvccSnapshot(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY, 0ULL);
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
    return TableMvccSnapshot(TableMvccCacheStatus::CLEAN_COMMITTED, committed_hash);
}

bool IsTableCleanForGpuResidentCache(ClientContext &ctx, DuckTableEntry &dt) {
    return CheckTableMvccForResidentCache(ctx, dt).status == TableMvccCacheStatus::CLEAN_COMMITTED;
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
        ++reg.dml_barrier_epoch;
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
    EvictDbHeaderFd(db_path);
    std::vector<uint64_t> hashes_to_evict;
    std::unordered_set<uint64_t> seen_hashes;
    {
        auto &reg = Registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        ++reg.dml_barrier_epoch;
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
            auto &attached = Catalog::GetCatalog(context, INVALID_CATALOG).GetAttached();
            TryGetDuckStorageDbPath(attached, active_db_path);
        } catch (...) {
            active_db_path.clear();
        }
        InvalidateGpuDatabaseCache(active_db_path);
    }
}

void HandlePreparedDmlCacheBarrier(ClientContext &context, const PhysicalOperator &root,
                                   StatementType stmt_type) {
    int all_duck_catalogs_state = -1;
    std::vector<TableKey> targets;
    bool saw_unresolved_dml = false;
    CollectPhysicalDmlTargetTables(context, root, all_duck_catalogs_state, targets,
                                   saw_unresolved_dml);
    if (saw_unresolved_dml) {
        InvalidateGpuDatabaseCache(std::string());
        return;
    }
    if (!targets.empty()) {
        for (size_t i = 0; i < targets.size(); ++i) {
            InvalidateGpuTableCache(targets[i].db_path, targets[i].schema, targets[i].table);
        }
        return;
    }
    if (stmt_type == StatementType::INSERT_STATEMENT ||
        stmt_type == StatementType::UPDATE_STATEMENT ||
        stmt_type == StatementType::DELETE_STATEMENT ||
        stmt_type == StatementType::CREATE_STATEMENT ||
        stmt_type == StatementType::ALTER_STATEMENT ||
        stmt_type == StatementType::DROP_STATEMENT ||
        stmt_type == StatementType::COPY_STATEMENT ||
        stmt_type == StatementType::COPY_DATABASE_STATEMENT ||
        stmt_type == StatementType::VACUUM_STATEMENT) {
        HandleDmlOrDdlCacheBarrier(context, nullptr, stmt_type);
    }
}

uint64_t EvictGpuResidentCacheForOom(uint64_t target_free_bytes) {
    const TenzzaColumnStoreAPI *store = ResolveFastGpuColumnStoreApi();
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

} // namespace tenzza
} // namespace duckdb
