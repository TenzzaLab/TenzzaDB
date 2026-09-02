// SPDX-License-Identifier: Apache-2.0
#include "tqex/resident_column_page_cache.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <condition_variable>
#include <limits>
#include <list>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#ifdef TQEX_RESIDENT_COLUMN_PAGE_CACHE_TEST_MAIN
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <thread>
#endif

namespace duckdb {
namespace tqex {

namespace {

template <class T>
void HashCombine(size_t &seed, const T &value) {
    seed ^= std::hash<T> {}(value) + 0x9e3779b97f4a7c15ULL +
            (seed << 6U) + (seed >> 2U);
}

void HashSnapshot(size_t &seed,
                  const ResidentColumnPageSnapshot &snapshot) {
    HashCombine(seed, snapshot.catalog_oid);
    HashCombine(seed, snapshot.catalog_version);
    HashCombine(seed, snapshot.table_oid);
    HashCombine(seed, snapshot.table_timestamp);
    HashCombine(seed, snapshot.storage_identity);
}

struct ResidentColumnPageManifestKeyHash {
    size_t operator()(const ResidentColumnPageManifestKey &key) const {
        size_t seed = 0;
        HashSnapshot(seed, key.snapshot);
        HashCombine(seed, key.device_index);
        HashCombine(seed, key.backend_instance);
        HashCombine(seed, key.backend_library);
        HashCombine(seed, key.page_abi_version);
        HashCombine(seed, key.layout_version);
        HashCombine(seed, key.page_rows);
        return seed;
    }
};

void HashManifestKey(size_t &seed,
                     const ResidentColumnPageManifestKey &key) {
    HashCombine(seed, ResidentColumnPageManifestKeyHash {}(key));
}

struct ResidentColumnPageDomainKeyHash {
    size_t operator()(const ResidentColumnPageDomainKey &key) const {
        size_t seed = 0;
        HashManifestKey(seed, key.manifest);
        HashCombine(seed, key.physical_column_path.size());
        for (const auto component : key.physical_column_path) {
            HashCombine(seed, component);
        }
        HashCombine(seed, key.logical_type);
        HashCombine(seed, key.scalar_type);
        HashCombine(seed, key.rowid);
        return seed;
    }
};

struct ResidentColumnPageKeyHash {
    size_t operator()(const ResidentColumnPageKey &key) const {
        size_t seed = ResidentColumnPageDomainKeyHash {}(key.domain);
        HashCombine(seed, key.page_ordinal);
        return seed;
    }
};

idx_t CheckedAdd(idx_t left, idx_t right, const char *what) {
    if (right > std::numeric_limits<idx_t>::max() - left) {
        throw OutOfRangeException("%s exceeds the resident byte range", what);
    }
    return left + right;
}

bool SameManifestDomainIgnoringSnapshot(
    const ResidentColumnPageManifestKey &left,
    const ResidentColumnPageManifestKey &right) {
    return left.snapshot.catalog_oid == right.snapshot.catalog_oid &&
           left.snapshot.table_oid == right.snapshot.table_oid &&
           left.device_index == right.device_index &&
           left.backend_instance == right.backend_instance &&
           left.backend_library == right.backend_library &&
           left.page_abi_version == right.page_abi_version &&
           left.layout_version == right.layout_version &&
           left.page_rows == right.page_rows;
}

bool ValidateManifest(const ResidentColumnPageManifest &manifest,
                      const ResidentColumnPageManifestKey &key) {
    if (manifest.key != key || key.page_rows != TQEX_RESIDENT_COLUMN_PAGE_ROWS ||
        manifest.total_rows == 0 || manifest.page_row_counts.empty()) {
        return false;
    }
    idx_t total_rows = 0;
    for (idx_t page = 0; page < manifest.page_row_counts.size(); ++page) {
        const auto row_count = manifest.page_row_counts[page];
        const auto final_page = page + 1 == manifest.page_row_counts.size();
        if (row_count == 0 || row_count > key.page_rows ||
            (!final_page && row_count != key.page_rows)) {
            return false;
        }
        total_rows = CheckedAdd(total_rows, row_count,
                                "resident column manifest rows");
    }
    return total_rows == manifest.total_rows;
}

bool ValidateColumns(
    const ResidentColumnPageManifestKey &manifest_key,
    const std::vector<ResidentColumnPageDomainKey> &columns) {
    if (columns.empty()) {
        return false;
    }
    std::unordered_set<ResidentColumnPageDomainKey,
                       ResidentColumnPageDomainKeyHash>
        unique;
    for (const auto &column : columns) {
        if (column.manifest != manifest_key ||
            column.physical_column_path.empty() ||
            column.logical_type.empty() || !unique.insert(column).second) {
            return false;
        }
    }
    return true;
}

} // namespace

ResidentColumnPagePolicy ParseResidentColumnPagePolicy(
    const std::string &value) {
    const auto normalized = StringUtil::Lower(value);
    if (normalized == "off") {
        return ResidentColumnPagePolicy::OFF;
    }
    if (normalized == "gpu") {
        return ResidentColumnPagePolicy::GPU;
    }
    if (normalized == "all") {
        return ResidentColumnPagePolicy::ALL;
    }
    throw InvalidInputException(
        "invalid tqex_resident_column_cache '%s'; expected off, gpu, or all",
        value);
}

const char *ResidentColumnPagePolicyName(ResidentColumnPagePolicy policy) {
    switch (policy) {
    case ResidentColumnPagePolicy::OFF:
        return "off";
    case ResidentColumnPagePolicy::GPU:
        return "gpu";
    case ResidentColumnPagePolicy::ALL:
        return "all";
    }
    throw InternalException("unknown resident column page cache policy");
}

ResidentColumnPagePolicy GetResidentColumnPagePolicy(ClientContext &context) {
    Value value;
    if (!context.TryGetCurrentSetting("tqex_resident_column_cache", value) ||
        value.IsNull()) {
        return ResidentColumnPagePolicy::GPU;
    }
    return ParseResidentColumnPagePolicy(value.ToString());
}

const char *ResidentColumnPageReasonName(ResidentColumnPageReason reason) {
    switch (reason) {
    case ResidentColumnPageReason::HIT:
        return "HIT";
    case ResidentColumnPageReason::BUILT:
        return "BUILT";
    case ResidentColumnPageReason::DISABLED:
        return "DISABLED";
    case ResidentColumnPageReason::INELIGIBLE_SNAPSHOT:
        return "INELIGIBLE_SNAPSHOT";
    case ResidentColumnPageReason::STALE_SNAPSHOT:
        return "STALE_SNAPSHOT";
    case ResidentColumnPageReason::MISSING_MANIFEST:
        return "MISSING_MANIFEST";
    case ResidentColumnPageReason::INCOMPLETE:
        return "INCOMPLETE";
    case ResidentColumnPageReason::BUDGET_REJECTED:
        return "BUDGET_REJECTED";
    case ResidentColumnPageReason::BUILD_FAILED:
        return "BUILD_FAILED";
    }
    return "BUILD_FAILED";
}

bool ResidentColumnPageSnapshot::operator==(
    const ResidentColumnPageSnapshot &other) const {
    return catalog_oid == other.catalog_oid &&
           catalog_version == other.catalog_version &&
           table_oid == other.table_oid &&
           table_timestamp == other.table_timestamp &&
           storage_identity == other.storage_identity;
}

bool ResidentColumnPageManifestKey::operator==(
    const ResidentColumnPageManifestKey &other) const {
    return snapshot == other.snapshot && device_index == other.device_index &&
           backend_instance == other.backend_instance &&
           backend_library == other.backend_library &&
           page_abi_version == other.page_abi_version &&
           layout_version == other.layout_version &&
           page_rows == other.page_rows;
}

bool ResidentColumnPageDomainKey::operator==(
    const ResidentColumnPageDomainKey &other) const {
    return manifest == other.manifest &&
           physical_column_path == other.physical_column_path &&
           logical_type == other.logical_type &&
           scalar_type == other.scalar_type && rowid == other.rowid;
}

bool ResidentColumnPageKey::operator==(
    const ResidentColumnPageKey &other) const {
    return domain == other.domain && page_ordinal == other.page_ordinal;
}

ResidentColumnPageManifestKeyResult TryMakeResidentColumnPageManifestKey(
    ClientContext &context, TableCatalogEntry &table, bool sequential_scan,
    bool sampled, int32_t device_index, uintptr_t backend_instance,
    const std::string &backend_library, uint32_t page_abi_version,
    uint32_t layout_version) {
    ResidentColumnPageManifestKeyResult result;
    if (!sequential_scan || sampled || !context.transaction.IsAutoCommit() ||
        !table.IsDuckTable() || table.deleted ||
        !table.ParentCatalog().GetAttached().IsReadOnly()) {
        result.detail =
            "resident column pages require an autocommit read-only base seq_scan";
        return result;
    }
    auto catalog_version = table.ParentCatalog().GetCatalogVersion(context);
    if (!catalog_version.IsValid()) {
        result.detail =
            "resident column pages require a versioned DuckDB catalog";
        return result;
    }
    auto &storage = table.Cast<DuckTableEntry>().GetStorage();
    if (!storage.IsRoot()) {
        result.reason = ResidentColumnPageReason::STALE_SNAPSHOT;
        result.detail =
            "resident column page table storage is not the current root";
        return result;
    }
    if (backend_library.empty() || backend_instance == 0 || device_index < 0 ||
        page_abi_version == 0 || layout_version == 0) {
        result.detail = "resident column page backend identity is incomplete";
        return result;
    }

    result.eligible = true;
    result.reason = ResidentColumnPageReason::DISABLED;
    result.key.snapshot.catalog_oid = table.ParentCatalog().GetOid();
    result.key.snapshot.catalog_version = catalog_version.GetIndex();
    result.key.snapshot.table_oid = table.oid;
    result.key.snapshot.table_timestamp = table.timestamp.load();
    result.key.snapshot.storage_identity =
        reinterpret_cast<uintptr_t>(&storage);
    result.key.device_index = device_index;
    result.key.backend_instance = backend_instance;
    result.key.backend_library = backend_library;
    result.key.page_abi_version = page_abi_version;
    result.key.layout_version = layout_version;
    result.key.page_rows = TQEX_RESIDENT_COLUMN_PAGE_ROWS;
    return result;
}

ResidentColumnPageDomainKeyResult TryMakeResidentColumnPageDomainKey(
    const ResidentColumnPageManifestKey &manifest, TableCatalogEntry &table,
    const ColumnIndex &column_id, const LogicalType &logical_type,
    int32_t scalar_type) {
    ResidentColumnPageDomainKeyResult result;
    result.key.manifest = manifest;
    result.key.logical_type = logical_type.ToString();
    result.key.scalar_type = scalar_type;
    if (!table.IsDuckTable() || table.deleted ||
        manifest.page_rows != TQEX_RESIDENT_COLUMN_PAGE_ROWS ||
        manifest.backend_instance == 0 || manifest.backend_library.empty() ||
        manifest.device_index < 0 || column_id.IsEmptyColumn()) {
        result.detail = "resident column page domain identity is incomplete";
        return result;
    }
    auto &storage = table.Cast<DuckTableEntry>().GetStorage();
    if (!storage.IsRoot() ||
        manifest.snapshot.catalog_oid != table.ParentCatalog().GetOid() ||
        manifest.snapshot.table_oid != table.oid ||
        manifest.snapshot.table_timestamp != table.timestamp.load() ||
        manifest.snapshot.storage_identity !=
            reinterpret_cast<uintptr_t>(&storage)) {
        result.reason = ResidentColumnPageReason::STALE_SNAPSHOT;
        result.detail =
            "resident column page domain does not match the live table snapshot";
        return result;
    }
    if (column_id.IsRowIdColumn()) {
        result.key.physical_column_path = {COLUMN_IDENTIFIER_ROW_ID};
        result.key.rowid = true;
    } else {
        if (column_id.IsVirtualColumn()) {
            result.detail =
                "resident column pages require a physical column or ROWID";
            return result;
        }
        const auto &column = table.GetColumn(column_id.ToLogical());
        if (column.Generated()) {
            result.detail =
                "resident column pages do not admit generated columns";
            return result;
        }
        result.key.physical_column_path.push_back(column.Physical().index);
        for (const auto &child : column_id.GetChildIndexes()) {
            result.key.physical_column_path.push_back(
                child.GetPrimaryIndex());
        }
    }
    result.eligible = true;
    result.reason = ResidentColumnPageReason::DISABLED;
    return result;
}

ResidentColumnPagePayload::ResidentColumnPagePayload(
    tqex_column_page *page_p, ResidentColumnPageDestroyFunction destroy_p,
    shared_ptr<void> lifetime_anchor_p, idx_t row_count_p,
    int32_t device_index_p, int32_t scalar_type_p, idx_t resident_bytes_p)
    : page(page_p), destroy(destroy_p),
      lifetime_anchor(std::move(lifetime_anchor_p)), row_count(row_count_p),
      device_index(device_index_p), scalar_type(scalar_type_p),
      resident_bytes(resident_bytes_p) {
    if (!page || !destroy || row_count == 0 || resident_bytes == 0) {
        if (page && destroy) {
            destroy(page);
            page = nullptr;
        }
        throw InvalidInputException(
            "resident column page payload metadata is incomplete");
    }
}

ResidentColumnPagePayload::~ResidentColumnPagePayload() {
    if (page) {
        destroy(page);
        page = nullptr;
    }
}

tqex_column_page *ResidentColumnPagePayload::Page() const {
    return page;
}

idx_t ResidentColumnPagePayload::RowCount() const {
    return row_count;
}

int32_t ResidentColumnPagePayload::DeviceIndex() const {
    return device_index;
}

int32_t ResidentColumnPagePayload::ScalarType() const {
    return scalar_type;
}

idx_t ResidentColumnPagePayload::ResidentBytes() const {
    return resident_bytes;
}

class ResidentColumnPageEntry {
public:
    ResidentColumnPageEntry(ResidentColumnPageKey key_p,
                            shared_ptr<ResidentColumnPagePayload> payload_p,
                            ResidentCacheReservation reservation_p)
        : key(std::move(key_p)), payload(std::move(payload_p)),
          reservation(std::move(reservation_p)) {
    }

    ResidentColumnPageKey key;
    shared_ptr<const ResidentColumnPagePayload> payload;
    ResidentCacheReservation reservation;
};

class ResidentColumnPageFlight {
public:
    mutable std::mutex lock;
    std::condition_variable condition;
    bool done = false;
    ResidentColumnPageScanHandle handle;
    ResidentColumnPageReason reason = ResidentColumnPageReason::BUILD_FAILED;
};

class ResidentColumnPagePendingBuild {
public:
    struct StagedPage {
        shared_ptr<ResidentColumnPagePayload> payload;
        ResidentCacheReservation reservation;
    };

    mutable std::mutex lock;
    std::unordered_map<ResidentColumnPageKey, StagedPage,
                       ResidentColumnPageKeyHash>
        pages;
    ResidentColumnPageReason reason = ResidentColumnPageReason::DISABLED;
};

ResidentColumnPageScanHandle::ResidentColumnPageScanHandle() = default;

bool ResidentColumnPageScanHandle::Valid() const {
    return valid;
}

const ResidentColumnPageManifest &ResidentColumnPageScanHandle::Manifest()
    const {
    if (!valid) {
        throw InternalException("resident column page handle has no manifest");
    }
    return manifest;
}

idx_t ResidentColumnPageScanHandle::ColumnCount() const {
    return valid ? columns.size() : 0;
}

idx_t ResidentColumnPageScanHandle::PageCount() const {
    return valid ? manifest.page_row_counts.size() : 0;
}

const ResidentColumnPageDomainKey &ResidentColumnPageScanHandle::Column(
    idx_t column_index) const {
    if (!valid || column_index >= columns.size()) {
        throw InternalException("resident column page column index is invalid");
    }
    return columns[column_index];
}

const shared_ptr<const ResidentColumnPagePayload> &
ResidentColumnPageScanHandle::Page(idx_t column_index,
                                   idx_t page_ordinal) const {
    if (!valid || column_index >= columns.size() ||
        page_ordinal >= PageCount()) {
        throw InternalException("resident column page ordinal is invalid");
    }
    const auto &entry = entries[column_index * PageCount() + page_ordinal];
    return entry->payload;
}

idx_t ResidentColumnPageScanHandle::ResidentBytes() const {
    return valid ? resident_bytes : 0;
}

struct ResidentColumnPageRegistry::Impl {
    struct Record {
        shared_ptr<ResidentColumnPageEntry> entry;
        std::list<ResidentColumnPageKey>::iterator lru;
    };

    explicit Impl(shared_ptr<ResidentCacheLedger> ledger_p)
        : ledger(std::move(ledger_p)) {
    }

    mutable std::mutex lock;
    shared_ptr<ResidentCacheLedger> ledger;
    std::unordered_map<ResidentColumnPageManifestKey,
                       ResidentColumnPageManifest,
                       ResidentColumnPageManifestKeyHash>
        manifests;
    std::unordered_map<ResidentColumnPageKey, Record,
                       ResidentColumnPageKeyHash>
        entries;
    std::unordered_map<ResidentColumnPageManifestKey,
                       shared_ptr<ResidentColumnPageFlight>,
                       ResidentColumnPageManifestKeyHash>
        flights;
    std::list<ResidentColumnPageKey> lru;
    std::unordered_set<ResidentColumnPageKey, ResidentColumnPageKeyHash>
        query_entries;
    ResidentColumnPageCacheMetrics metrics;
};

ResidentColumnPageRegistry::ResidentColumnPageRegistry(
    shared_ptr<ResidentCacheLedger> ledger) {
    if (!ledger) {
        throw InvalidInputException(
            "resident column page registry requires one shared ledger");
    }
    impl = make_uniq<Impl>(std::move(ledger));
}

ResidentColumnPageRegistry::~ResidentColumnPageRegistry() {
    Clear();
}

void ResidentColumnPageRegistry::BeginQuery() {
    std::lock_guard<std::mutex> guard(impl->lock);
    impl->query_entries.clear();
    impl->metrics.last_query_hit = false;
    impl->metrics.last_reason = ResidentColumnPageReason::DISABLED;
    impl->metrics.query_bytes = 0;
    impl->metrics.pages_requested = 0;
    impl->metrics.pages_hit = 0;
    impl->metrics.pages_built = 0;
    impl->metrics.columns_requested = 0;
    impl->metrics.columns_hit = 0;
}

ResidentColumnPageScanHandle ResidentColumnPageRegistry::Acquire(
    const ResidentColumnPageManifestKey &manifest_key,
    const std::vector<ResidentColumnPageDomainKey> &columns,
    idx_t current_query_live_bytes) {
    if (!ValidateColumns(manifest_key, columns)) {
        std::lock_guard<std::mutex> guard(impl->lock);
        impl->metrics.misses++;
        impl->metrics.last_reason = ResidentColumnPageReason::INCOMPLETE;
        return {};
    }
    bool counted_request = false;
    while (true) {
        shared_ptr<ResidentColumnPageEntry> victim;
        ResidentColumnPageScanHandle result;
        {
            std::lock_guard<std::mutex> guard(impl->lock);
            auto manifest = impl->manifests.find(manifest_key);
            if (manifest == impl->manifests.end()) {
                impl->metrics.misses++;
                impl->metrics.columns_requested = CheckedAdd(
                    impl->metrics.columns_requested, columns.size(),
                    "resident column requested columns");
                bool stale = false;
                for (const auto &candidate : impl->manifests) {
                    if (SameManifestDomainIgnoringSnapshot(candidate.first,
                                                           manifest_key)) {
                        stale = true;
                        break;
                    }
                }
                impl->metrics.last_reason =
                    stale ? ResidentColumnPageReason::STALE_SNAPSHOT
                          : ResidentColumnPageReason::MISSING_MANIFEST;
                return {};
            }
            const auto page_count = manifest->second.page_row_counts.size();
            if (!counted_request) {
                impl->metrics.columns_requested = CheckedAdd(
                    impl->metrics.columns_requested, columns.size(),
                    "resident column requested columns");
                impl->metrics.pages_requested = CheckedAdd(
                    impl->metrics.pages_requested,
                    columns.size() * page_count,
                    "resident column requested pages");
                counted_request = true;
            }
            result.manifest = manifest->second;
            result.columns = columns;
            result.entries.reserve(columns.size() * page_count);
            bool complete = true;
            for (const auto &column : columns) {
                for (idx_t page = 0; page < page_count; ++page) {
                    ResidentColumnPageKey key {column, page};
                    auto found = impl->entries.find(key);
                    if (found == impl->entries.end()) {
                        complete = false;
                        break;
                    }
                    result.entries.push_back(found->second.entry);
                }
                if (!complete) {
                    break;
                }
            }
            if (!complete) {
                impl->metrics.misses++;
                impl->metrics.last_reason =
                    ResidentColumnPageReason::INCOMPLETE;
                return {};
            }
            if (impl->ledger->CanAdmitQueryLive(current_query_live_bytes)) {
                for (const auto &entry : result.entries) {
                    auto found = impl->entries.find(entry->key);
                    D_ASSERT(found != impl->entries.end());
                    impl->lru.splice(impl->lru.begin(), impl->lru,
                                      found->second.lru);
                    result.resident_bytes = CheckedAdd(
                        result.resident_bytes,
                        entry->payload->ResidentBytes(),
                        "resident column scan handle bytes");
                    if (impl->query_entries.insert(entry->key).second) {
                        impl->metrics.query_bytes = CheckedAdd(
                            impl->metrics.query_bytes,
                            entry->payload->ResidentBytes(),
                            "resident column query bytes");
                    }
                }
                result.valid = true;
                impl->metrics.hits++;
                impl->metrics.pages_hit = CheckedAdd(
                    impl->metrics.pages_hit, result.entries.size(),
                    "resident column hit pages");
                impl->metrics.columns_hit = CheckedAdd(
                    impl->metrics.columns_hit, columns.size(),
                    "resident column hit columns");
                impl->metrics.last_query_hit = true;
                impl->metrics.last_reason = ResidentColumnPageReason::HIT;
                return result;
            }
            std::unordered_set<ResidentColumnPageKey,
                               ResidentColumnPageKeyHash>
                requested;
            for (const auto &entry : result.entries) {
                requested.insert(entry->key);
            }
            for (auto cursor = impl->lru.rbegin();
                 cursor != impl->lru.rend(); ++cursor) {
                if (requested.find(*cursor) != requested.end()) {
                    continue;
                }
                auto found = impl->entries.find(*cursor);
                if (found == impl->entries.end()) {
                    continue;
                }
                auto &entry = found->second.entry;
                if (entry.use_count() != 1) {
                    continue;
                }
                victim = std::move(entry);
                impl->metrics.resident_bytes -=
                    victim->payload->ResidentBytes();
                impl->lru.erase(found->second.lru);
                impl->entries.erase(found);
                impl->metrics.evictions++;
                break;
            }
            if (!victim) {
                impl->metrics.admission_rejections++;
                impl->metrics.last_reason =
                    ResidentColumnPageReason::BUDGET_REJECTED;
                return {};
            }
        }
        victim.reset();
    }
}

ResidentColumnPageBuildLease::ResidentColumnPageBuildLease() = default;

ResidentColumnPageBuildLease::ResidentColumnPageBuildLease(
    shared_ptr<ResidentColumnPageRegistry> registry_p,
    ResidentColumnPageManifestKey manifest_key_p,
    std::vector<ResidentColumnPageDomainKey> columns_p,
    shared_ptr<ResidentColumnPageFlight> flight_p,
    shared_ptr<ResidentColumnPagePendingBuild> pending_p, bool owner_p,
    ResidentColumnPageReason reason_p)
    : registry(std::move(registry_p)),
      manifest_key(std::move(manifest_key_p)),
      columns(std::move(columns_p)), flight(std::move(flight_p)),
      pending(std::move(pending_p)), owner(owner_p), reason(reason_p) {
}

ResidentColumnPageBuildLease::ResidentColumnPageBuildLease(
    ResidentColumnPageBuildLease &&other) noexcept
    : registry(std::move(other.registry)),
      manifest_key(std::move(other.manifest_key)),
      columns(std::move(other.columns)), flight(std::move(other.flight)),
      pending(std::move(other.pending)), owner(other.owner),
      finished(other.finished), reason(other.reason) {
    other.owner = false;
    other.finished = true;
}

ResidentColumnPageBuildLease &ResidentColumnPageBuildLease::operator=(
    ResidentColumnPageBuildLease &&other) noexcept {
    if (this != &other) {
        if (owner && !finished && registry) {
            registry->Abort(manifest_key, flight,
                            ResidentColumnPageReason::BUILD_FAILED);
        }
        registry = std::move(other.registry);
        manifest_key = std::move(other.manifest_key);
        columns = std::move(other.columns);
        flight = std::move(other.flight);
        pending = std::move(other.pending);
        owner = other.owner;
        finished = other.finished;
        reason = other.reason;
        other.owner = false;
        other.finished = true;
    }
    return *this;
}

ResidentColumnPageBuildLease::~ResidentColumnPageBuildLease() {
    if (owner && !finished && registry) {
        registry->Abort(manifest_key, flight,
                        ResidentColumnPageReason::BUILD_FAILED);
    }
}

bool ResidentColumnPageBuildLease::Valid() const {
    return static_cast<bool>(flight);
}

bool ResidentColumnPageBuildLease::IsOwner() const {
    return Valid() && owner;
}

ResidentColumnPageReason ResidentColumnPageBuildLease::Reason() const {
    return reason;
}

bool ResidentColumnPageBuildLease::StagePage(
    idx_t column_index, idx_t page_ordinal,
    shared_ptr<ResidentColumnPagePayload> payload,
    idx_t current_query_live_bytes) {
    if (!owner || finished || !registry || !pending ||
        column_index >= columns.size()) {
        return false;
    }
    ResidentColumnPageKey key {columns[column_index], page_ordinal};
    if (registry->StagePage(pending, key, std::move(payload),
                            current_query_live_bytes)) {
        return true;
    }
    {
        std::lock_guard<std::mutex> guard(pending->lock);
        reason = pending->reason;
    }
    Abort(reason);
    return false;
}

bool ResidentColumnPageBuildLease::Publish(
    ResidentColumnPageManifest manifest) {
    if (!owner || finished || !registry || !pending) {
        return false;
    }
    const auto succeeded = registry->Publish(
        manifest_key, columns, flight, pending, std::move(manifest));
    finished = true;
    if (succeeded) {
        reason = ResidentColumnPageReason::BUILT;
    } else {
        std::lock_guard<std::mutex> guard(pending->lock);
        reason = pending->reason == ResidentColumnPageReason::DISABLED
                     ? ResidentColumnPageReason::BUILD_FAILED
                     : pending->reason;
    }
    pending.reset();
    flight.reset();
    registry.reset();
    return succeeded;
}

ResidentColumnPageScanHandle ResidentColumnPageBuildLease::Wait(
    idx_t current_query_live_bytes) {
    (void)current_query_live_bytes;
    if (owner || finished || !flight) {
        return {};
    }
    std::unique_lock<std::mutex> guard(flight->lock);
    flight->condition.wait(guard, [&] { return flight->done; });
    auto result = flight->handle;
    reason = flight->reason;
    finished = true;
    guard.unlock();
    flight.reset();
    registry.reset();
    return result;
}

void ResidentColumnPageBuildLease::Abort(ResidentColumnPageReason reason_p) {
    if (!owner || finished || !registry) {
        return;
    }
    registry->Abort(manifest_key, flight, reason_p);
    pending.reset();
    finished = true;
    reason = reason_p;
    flight.reset();
    registry.reset();
}

ResidentColumnPageBuildLease ResidentColumnPageRegistry::BeginBuild(
    const ResidentColumnPageManifestKey &manifest_key,
    const std::vector<ResidentColumnPageDomainKey> &columns) {
    if (!ValidateColumns(manifest_key, columns)) {
        return ResidentColumnPageBuildLease(
            {}, manifest_key, columns, {}, {}, false,
            ResidentColumnPageReason::INCOMPLETE);
    }
    std::lock_guard<std::mutex> guard(impl->lock);
    auto pending = impl->flights.find(manifest_key);
    if (pending != impl->flights.end()) {
        return ResidentColumnPageBuildLease(
            shared_from_this(), manifest_key, columns, pending->second, {},
            false, ResidentColumnPageReason::INCOMPLETE);
    }
    auto manifest = impl->manifests.find(manifest_key);
    if (manifest != impl->manifests.end()) {
        ResidentColumnPageScanHandle handle;
        handle.manifest = manifest->second;
        handle.columns = columns;
        const auto page_count = manifest->second.page_row_counts.size();
        handle.entries.reserve(columns.size() * page_count);
        for (const auto &column : columns) {
            for (idx_t page = 0; page < page_count; ++page) {
                auto found = impl->entries.find({column, page});
                if (found == impl->entries.end()) {
                    handle.entries.clear();
                    break;
                }
                handle.entries.push_back(found->second.entry);
                handle.resident_bytes = CheckedAdd(
                    handle.resident_bytes,
                    found->second.entry->payload->ResidentBytes(),
                    "resident column build-hit bytes");
            }
            if (handle.entries.empty()) {
                break;
            }
        }
        if (handle.entries.size() == columns.size() * page_count) {
            handle.valid = true;
            auto completed = shared_ptr<ResidentColumnPageFlight>(
                new ResidentColumnPageFlight());
            completed->done = true;
            completed->handle = std::move(handle);
            completed->reason = ResidentColumnPageReason::HIT;
            return ResidentColumnPageBuildLease(
                shared_from_this(), manifest_key, columns,
                std::move(completed), {}, false,
                ResidentColumnPageReason::HIT);
        }
    }
    auto flight = shared_ptr<ResidentColumnPageFlight>(
        new ResidentColumnPageFlight());
    auto staged = shared_ptr<ResidentColumnPagePendingBuild>(
        new ResidentColumnPagePendingBuild());
    impl->flights.emplace(manifest_key, flight);
    return ResidentColumnPageBuildLease(
        shared_from_this(), manifest_key, columns, std::move(flight),
        std::move(staged), true, ResidentColumnPageReason::INCOMPLETE);
}

bool ResidentColumnPageRegistry::StagePage(
    const shared_ptr<ResidentColumnPagePendingBuild> &pending,
    const ResidentColumnPageKey &key,
    shared_ptr<ResidentColumnPagePayload> payload,
    idx_t current_query_live_bytes) {
    if (!pending || !payload || key.page_ordinal == DConstants::INVALID_INDEX ||
        payload->DeviceIndex() != key.domain.manifest.device_index ||
        payload->ScalarType() != key.domain.scalar_type ||
        payload->RowCount() > key.domain.manifest.page_rows) {
        if (pending) {
            std::lock_guard<std::mutex> guard(pending->lock);
            pending->reason = ResidentColumnPageReason::BUILD_FAILED;
        }
        return false;
    }
    ResidentCacheReservation reservation;
    while (!(reservation = impl->ledger->TryReserve(
                 ResidentCacheClass::COLUMN_PAGE,
                 payload->ResidentBytes(), current_query_live_bytes))
                .Valid()) {
        shared_ptr<ResidentColumnPageEntry> victim;
        {
            std::lock_guard<std::mutex> guard(impl->lock);
            for (auto cursor = impl->lru.rbegin();
                 cursor != impl->lru.rend(); ++cursor) {
                auto found = impl->entries.find(*cursor);
                if (found == impl->entries.end()) {
                    continue;
                }
                auto &entry = found->second.entry;
                if (entry.use_count() != 1) {
                    continue;
                }
                victim = std::move(entry);
                impl->metrics.resident_bytes -=
                    victim->payload->ResidentBytes();
                impl->lru.erase(found->second.lru);
                impl->entries.erase(found);
                impl->metrics.evictions++;
                break;
            }
        }
        if (!victim) {
            std::lock_guard<std::mutex> guard(pending->lock);
            pending->reason = ResidentColumnPageReason::BUDGET_REJECTED;
            return false;
        }
        victim.reset();
    }
    std::lock_guard<std::mutex> guard(pending->lock);
    if (pending->pages.find(key) != pending->pages.end()) {
        pending->reason = ResidentColumnPageReason::BUILD_FAILED;
        return false;
    }
    pending->pages.emplace(
        key, ResidentColumnPagePendingBuild::StagedPage {
                 std::move(payload), std::move(reservation)});
    return true;
}

bool ResidentColumnPageRegistry::Publish(
    const ResidentColumnPageManifestKey &manifest_key,
    const std::vector<ResidentColumnPageDomainKey> &columns,
    const shared_ptr<ResidentColumnPageFlight> &flight,
    const shared_ptr<ResidentColumnPagePendingBuild> &pending,
    ResidentColumnPageManifest manifest) {
    if (!flight || !pending || !ValidateManifest(manifest, manifest_key) ||
        !ValidateColumns(manifest_key, columns)) {
        Abort(manifest_key, flight,
              ResidentColumnPageReason::BUILD_FAILED);
        return false;
    }
    std::unordered_map<ResidentColumnPageKey,
                       ResidentColumnPagePendingBuild::StagedPage,
                       ResidentColumnPageKeyHash>
        staged;
    {
        std::lock_guard<std::mutex> guard(pending->lock);
        const auto expected_pages =
            columns.size() * manifest.page_row_counts.size();
        if (pending->pages.size() != expected_pages) {
            pending->reason = ResidentColumnPageReason::INCOMPLETE;
            Abort(manifest_key, flight,
                  ResidentColumnPageReason::INCOMPLETE);
            return false;
        }
        for (const auto &column : columns) {
            for (idx_t page = 0; page < manifest.page_row_counts.size();
                 ++page) {
                ResidentColumnPageKey key {column, page};
                auto found = pending->pages.find(key);
                if (found == pending->pages.end() ||
                    !found->second.payload ||
                    !found->second.reservation.Valid() ||
                    found->second.payload->RowCount() !=
                        manifest.page_row_counts[page] ||
                    found->second.payload->DeviceIndex() !=
                        manifest_key.device_index ||
                    found->second.payload->ScalarType() !=
                        column.scalar_type ||
                    found->second.payload->ResidentBytes() !=
                        found->second.reservation.Bytes()) {
                    pending->reason = ResidentColumnPageReason::BUILD_FAILED;
                    Abort(manifest_key, flight,
                          ResidentColumnPageReason::BUILD_FAILED);
                    return false;
                }
            }
        }
        staged = std::move(pending->pages);
    }
    for (auto &page : staged) {
        if (!page.second.reservation.Commit()) {
            Abort(manifest_key, flight,
                  ResidentColumnPageReason::BUILD_FAILED);
            return false;
        }
    }
    std::vector<shared_ptr<ResidentColumnPageEntry>> new_entries;
    new_entries.reserve(staged.size());
    for (const auto &column : columns) {
        for (idx_t page = 0; page < manifest.page_row_counts.size(); ++page) {
            ResidentColumnPageKey key {column, page};
            auto found = staged.find(key);
            new_entries.push_back(shared_ptr<ResidentColumnPageEntry>(
                new ResidentColumnPageEntry(
                    key, std::move(found->second.payload),
                    std::move(found->second.reservation))));
        }
    }

    ResidentColumnPageScanHandle handle;
    handle.manifest = manifest;
    handle.columns = columns;
    std::vector<shared_ptr<ResidentColumnPageEntry>> displaced;
    {
        std::lock_guard<std::mutex> guard(impl->lock);
        auto active = impl->flights.find(manifest_key);
        if (active == impl->flights.end() || active->second != flight) {
            return false;
        }
        impl->entries.reserve(impl->entries.size() + new_entries.size());
        impl->manifests[manifest_key] = manifest;
        for (const auto &entry : new_entries) {
            auto existing = impl->entries.find(entry->key);
            if (existing != impl->entries.end()) {
                impl->metrics.resident_bytes -=
                    existing->second.entry->payload->ResidentBytes();
                displaced.push_back(std::move(existing->second.entry));
                impl->lru.erase(existing->second.lru);
                impl->entries.erase(existing);
            }
            impl->lru.push_front(entry->key);
            impl->entries.emplace(
                entry->key, Impl::Record {entry, impl->lru.begin()});
            impl->metrics.resident_bytes = CheckedAdd(
                impl->metrics.resident_bytes,
                entry->payload->ResidentBytes(),
                "resident column page cache bytes");
            if (impl->query_entries.insert(entry->key).second) {
                impl->metrics.query_bytes = CheckedAdd(
                    impl->metrics.query_bytes,
                    entry->payload->ResidentBytes(),
                    "resident column build query bytes");
            }
            handle.resident_bytes = CheckedAdd(
                handle.resident_bytes, entry->payload->ResidentBytes(),
                "resident column publication handle bytes");
            handle.entries.push_back(entry);
        }
        handle.valid = true;
        impl->flights.erase(active);
        impl->metrics.builds++;
        impl->metrics.pages_built = CheckedAdd(
            impl->metrics.pages_built, new_entries.size(),
            "resident column built pages");
        impl->metrics.peak_bytes =
            std::max(impl->metrics.peak_bytes,
                     impl->metrics.resident_bytes);
        impl->metrics.last_reason = ResidentColumnPageReason::BUILT;
    }
    {
        std::lock_guard<std::mutex> guard(flight->lock);
        flight->handle = std::move(handle);
        flight->reason = ResidentColumnPageReason::BUILT;
        flight->done = true;
    }
    flight->condition.notify_all();
    displaced.clear();
    return true;
}

void ResidentColumnPageRegistry::Abort(
    const ResidentColumnPageManifestKey &manifest_key,
    const shared_ptr<ResidentColumnPageFlight> &flight,
    ResidentColumnPageReason reason) {
    if (!flight) {
        return;
    }
    {
        std::lock_guard<std::mutex> guard(impl->lock);
        auto pending = impl->flights.find(manifest_key);
        if (pending != impl->flights.end() && pending->second == flight) {
            impl->flights.erase(pending);
        }
        impl->metrics.last_reason = reason;
        if (reason == ResidentColumnPageReason::BUDGET_REJECTED) {
            impl->metrics.admission_rejections++;
        }
    }
    {
        std::lock_guard<std::mutex> guard(flight->lock);
        if (!flight->done) {
            flight->reason = reason;
            flight->done = true;
        }
    }
    flight->condition.notify_all();
}

ResidentColumnPageCacheMetrics ResidentColumnPageRegistry::Metrics() const {
    std::lock_guard<std::mutex> guard(impl->lock);
    auto result = impl->metrics;
    const auto ledger = impl->ledger->Snapshot();
    result.requested_peak_bytes =
        std::max(result.requested_peak_bytes,
                 ledger.requested_peak_bytes);
    result.available_bytes = ledger.available_bytes;
    result.reserved_headroom_bytes = ledger.execution_headroom_bytes;
    return result;
}

void ResidentColumnPageRegistry::Clear() {
    std::vector<shared_ptr<ResidentColumnPageEntry>> entries;
    std::vector<shared_ptr<ResidentColumnPageFlight>> flights;
    {
        std::lock_guard<std::mutex> guard(impl->lock);
        entries.reserve(impl->entries.size());
        for (auto &entry : impl->entries) {
            entries.push_back(std::move(entry.second.entry));
        }
        flights.reserve(impl->flights.size());
        for (auto &flight : impl->flights) {
            flights.push_back(flight.second);
        }
        impl->entries.clear();
        impl->manifests.clear();
        impl->flights.clear();
        impl->lru.clear();
        impl->query_entries.clear();
        impl->metrics.resident_bytes = 0;
        impl->metrics.query_bytes = 0;
    }
    for (auto &flight : flights) {
        {
            std::lock_guard<std::mutex> guard(flight->lock);
            flight->reason = ResidentColumnPageReason::BUILD_FAILED;
            flight->done = true;
        }
        flight->condition.notify_all();
    }
    entries.clear();
}

} // namespace tqex
} // namespace duckdb

#ifdef TQEX_RESIDENT_COLUMN_PAGE_CACHE_TEST_MAIN
namespace {

using namespace duckdb;
using namespace duckdb::tqex;

struct FakePage {
    idx_t id;
    std::atomic<idx_t> *destroyed;
};

void DestroyFakePage(tqex_column_page *page) {
    auto fake = reinterpret_cast<FakePage *>(page);
    fake->destroyed->fetch_add(1);
    delete fake;
}

void Require(bool condition, const char *message) {
    if (!condition) {
        std::cerr << message << std::endl;
        std::exit(1);
    }
}

ResidentColumnPageManifestKey TestManifestKey(idx_t snapshot) {
    ResidentColumnPageManifestKey key;
    key.snapshot.catalog_oid = 1;
    key.snapshot.catalog_version = snapshot;
    key.snapshot.table_oid = 2;
    key.snapshot.table_timestamp = 3;
    key.snapshot.storage_identity = 4;
    key.device_index = 0;
    key.backend_instance = 5;
    key.backend_library = "test";
    return key;
}

ResidentColumnPageDomainKey TestColumn(
    const ResidentColumnPageManifestKey &manifest, idx_t column,
    int32_t scalar_type = 7) {
    ResidentColumnPageDomainKey key;
    key.manifest = manifest;
    key.physical_column_path = {column};
    key.logical_type = "BIGINT";
    key.scalar_type = scalar_type;
    return key;
}

ResidentColumnPageManifest TestManifest(
    const ResidentColumnPageManifestKey &key,
    std::vector<idx_t> row_counts) {
    ResidentColumnPageManifest manifest;
    manifest.key = key;
    manifest.page_row_counts = std::move(row_counts);
    for (const auto rows : manifest.page_row_counts) {
        manifest.total_rows += rows;
    }
    return manifest;
}

shared_ptr<ResidentColumnPagePayload> TestPayload(
    idx_t id, idx_t rows, idx_t bytes, std::atomic<idx_t> &destroyed,
    int32_t scalar_type = 7) {
    auto page = reinterpret_cast<tqex_column_page *>(
        new FakePage {id, &destroyed});
    return shared_ptr<ResidentColumnPagePayload>(
        new ResidentColumnPagePayload(page, DestroyFakePage, {}, rows, 0,
                                      scalar_type, bytes));
}

idx_t PayloadId(const ResidentColumnPageScanHandle &handle,
                idx_t column, idx_t page) {
    return reinterpret_cast<FakePage *>(handle.Page(column, page)->Page())->id;
}

} // namespace

int main() {
    Require(ParseResidentColumnPagePolicy("OFF") ==
                    ResidentColumnPagePolicy::OFF &&
                ParseResidentColumnPagePolicy("gpu") ==
                    ResidentColumnPagePolicy::GPU &&
                ParseResidentColumnPagePolicy("ALL") ==
                    ResidentColumnPagePolicy::ALL,
            "resident column page policy parsing differs");
    bool invalid_policy_rejected = false;
    try {
        ParseResidentColumnPagePolicy("required");
    } catch (const InvalidInputException &) {
        invalid_policy_rejected = true;
    }
    Require(invalid_policy_rejected,
            "invalid resident column page policy was accepted");

    bool null_ledger_rejected = false;
    try {
        auto invalid = shared_ptr<ResidentColumnPageRegistry>(
            new ResidentColumnPageRegistry({}));
        (void)invalid;
    } catch (const InvalidInputException &) {
        null_ledger_rejected = true;
    }
    Require(null_ledger_rejected, "null shared ledger was accepted");

    std::atomic<idx_t> invalid_destroyed {0};
    bool invalid_payload_rejected = false;
    try {
        auto invalid_page = reinterpret_cast<tqex_column_page *>(
            new FakePage {0, &invalid_destroyed});
        auto invalid_payload = shared_ptr<ResidentColumnPagePayload>(
            new ResidentColumnPagePayload(invalid_page, DestroyFakePage, {},
                                          0, 0, 7, 1));
        (void)invalid_payload;
    } catch (const InvalidInputException &) {
        invalid_payload_rejected = true;
    }
    Require(invalid_payload_rejected && invalid_destroyed.load() == 1,
            "invalid resident payload did not destroy its handle once");

    std::atomic<idx_t> destroyed {0};
    auto manifest_key = TestManifestKey(1);
    auto columns = std::vector<ResidentColumnPageDomainKey> {
        TestColumn(manifest_key, 0), TestColumn(manifest_key, 1)};
    auto ledger = shared_ptr<ResidentCacheLedger>(
        new ResidentCacheLedger(100, 50, 150));
    auto registry = shared_ptr<ResidentColumnPageRegistry>(
        new ResidentColumnPageRegistry(ledger));

    auto incomplete = registry->BeginBuild(manifest_key, columns);
    Require(incomplete.IsOwner(), "incomplete build did not own flight");
    Require(incomplete.StagePage(
                0, 0, TestPayload(1, TQEX_RESIDENT_COLUMN_PAGE_ROWS, 10,
                                  destroyed)),
            "incomplete page staging failed");
    Require(!incomplete.Publish(TestManifest(
                manifest_key, {TQEX_RESIDENT_COLUMN_PAGE_ROWS, 10})),
            "incomplete multi-column build was published");
    Require(!registry->Acquire(manifest_key, columns).Valid(),
            "incomplete build became visible");
    Require(destroyed.load() == 1,
            "aborted staged payload was not destroyed exactly once");

    auto owner = registry->BeginBuild(manifest_key, columns);
    auto waiter = registry->BeginBuild(manifest_key, columns);
    Require(owner.IsOwner() && waiter.Valid() && !waiter.IsOwner(),
            "manifest build did not use one single flight");
    const std::vector<idx_t> rows {TQEX_RESIDENT_COLUMN_PAGE_ROWS, 10};
    idx_t id = 10;
    for (idx_t column = 0; column < columns.size(); ++column) {
        for (idx_t page = 0; page < rows.size(); ++page) {
            Require(owner.StagePage(
                        column, page,
                        TestPayload(id++, rows[page], 10, destroyed)),
                    "complete page staging failed");
        }
    }
    ResidentColumnPageScanHandle waited;
    std::thread wait_thread([&] { waited = waiter.Wait(); });
    Require(owner.Publish(TestManifest(manifest_key, rows)),
            "complete page set publication failed");
    wait_thread.join();
    Require(waited.Valid() && waited.ColumnCount() == 2 &&
                waited.PageCount() == 2 && PayloadId(waited, 0, 0) == 10 &&
                PayloadId(waited, 0, 1) == 11 &&
                PayloadId(waited, 1, 0) == 12 &&
                PayloadId(waited, 1, 1) == 13,
            "published pages were not acquired in column/page order");
    waited = {};
    auto warm = registry->Acquire(manifest_key, columns);
    Require(warm.Valid() && warm.ResidentBytes() == 40,
            "warm resident column acquisition failed");
    warm = {};

    auto pinned_key = TestManifestKey(2);
    auto pinned_column =
        std::vector<ResidentColumnPageDomainKey> {TestColumn(pinned_key, 0)};
    auto pinned_owner = registry->BeginBuild(pinned_key, pinned_column);
    Require(pinned_owner.StagePage(
                0, 0, TestPayload(20, 1, 60, destroyed)),
            "pinned-page build staging failed");
    Require(pinned_owner.Publish(TestManifest(pinned_key, {1})),
            "pinned-page build publication failed");
    auto pin = registry->Acquire(pinned_key, pinned_column);

    auto replacement_key = TestManifestKey(3);
    auto replacement_column = std::vector<ResidentColumnPageDomainKey> {
        TestColumn(replacement_key, 0)};
    auto blocked = registry->BeginBuild(replacement_key, replacement_column);
    Require(!blocked.StagePage(0, 0,
                               TestPayload(21, 1, 50, destroyed)) &&
                blocked.Reason() ==
                    ResidentColumnPageReason::BUDGET_REJECTED,
            "pinned page did not block LRU admission");
    pin = {};
    auto replacement =
        registry->BeginBuild(replacement_key, replacement_column);
    Require(replacement.StagePage(
                0, 0, TestPayload(22, 1, 50, destroyed)),
            "unpinned LRU was not evicted");
    Require(replacement.Publish(TestManifest(replacement_key, {1})),
            "replacement page publication failed");
    Require(registry->Metrics().evictions >= 1,
            "page-level LRU eviction was not counted");

    registry->Clear();
    auto shared_ledger = shared_ptr<ResidentCacheLedger>(
        new ResidentCacheLedger(100, 50, 150));
    auto external = shared_ledger->TryReserve(
        ResidentCacheClass::VARCHAR_DICTIONARY, 80);
    Require(external.Valid() && external.Commit(),
            "external dictionary reservation failed");
    auto shared_registry = shared_ptr<ResidentColumnPageRegistry>(
        new ResidentColumnPageRegistry(shared_ledger));
    auto shared_key = TestManifestKey(4);
    auto shared_column = std::vector<ResidentColumnPageDomainKey> {
        TestColumn(shared_key, 0)};
    auto shared_build = shared_registry->BeginBuild(shared_key, shared_column);
    Require(!shared_build.StagePage(
                0, 0, TestPayload(30, 1, 21, destroyed)) &&
                shared_build.Reason() ==
                    ResidentColumnPageReason::BUDGET_REJECTED &&
                shared_ledger->Snapshot().resident_bytes == 80,
            "column page admission ignored the shared resident ledger");
    external.Reset();
    shared_registry->Clear();
    registry->Clear();
    Require(ledger->Snapshot().resident_bytes == 0,
            "registry clear leaked committed page bytes");
    return 0;
}
#endif
