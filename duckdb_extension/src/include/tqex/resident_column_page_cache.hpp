#pragma once

#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex_batch_c_api.h"

#include "duckdb/common/column_index.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {

class ClientContext;
class TableCatalogEntry;

namespace tqex {

class ResidentColumnPageEntry;
class ResidentColumnPageFlight;
class ResidentColumnPagePendingBuild;
class ResidentColumnPageRegistry;

constexpr idx_t TQEX_RESIDENT_COLUMN_PAGE_ROWS =
    2ULL * 1024ULL * 1024ULL;
constexpr uint32_t TQEX_RESIDENT_COLUMN_PAGE_ABI_VERSION =
    TQEX_BATCH_C_API_VERSION;
constexpr uint32_t TQEX_RESIDENT_COLUMN_PAGE_LAYOUT_VERSION = 1;

enum class ResidentColumnPagePolicy : uint8_t {
    OFF,
    GPU,
    ALL,
};

enum class ResidentColumnPageReason : uint8_t {
    HIT,
    BUILT,
    DISABLED,
    INELIGIBLE_SNAPSHOT,
    STALE_SNAPSHOT,
    MISSING_MANIFEST,
    INCOMPLETE,
    BUDGET_REJECTED,
    BUILD_FAILED,
};

ResidentColumnPagePolicy ParseResidentColumnPagePolicy(
    const std::string &value);
const char *ResidentColumnPagePolicyName(ResidentColumnPagePolicy policy);
ResidentColumnPagePolicy GetResidentColumnPagePolicy(ClientContext &context);
const char *ResidentColumnPageReasonName(ResidentColumnPageReason reason);

struct ResidentColumnPageSnapshot {
    idx_t catalog_oid = DConstants::INVALID_INDEX;
    idx_t catalog_version = DConstants::INVALID_INDEX;
    idx_t table_oid = DConstants::INVALID_INDEX;
    transaction_t table_timestamp = 0;
    uintptr_t storage_identity = 0;

    bool operator==(const ResidentColumnPageSnapshot &other) const;
    bool operator!=(const ResidentColumnPageSnapshot &other) const {
        return !(*this == other);
    }
};

struct ResidentColumnPageManifestKey {
    ResidentColumnPageSnapshot snapshot;
    int32_t device_index = -1;
    uintptr_t backend_instance = 0;
    std::string backend_library;
    uint32_t page_abi_version = TQEX_RESIDENT_COLUMN_PAGE_ABI_VERSION;
    uint32_t layout_version = TQEX_RESIDENT_COLUMN_PAGE_LAYOUT_VERSION;
    idx_t page_rows = TQEX_RESIDENT_COLUMN_PAGE_ROWS;

    bool operator==(const ResidentColumnPageManifestKey &other) const;
    bool operator!=(const ResidentColumnPageManifestKey &other) const {
        return !(*this == other);
    }
};

struct ResidentColumnPageManifest {
    ResidentColumnPageManifestKey key;
    idx_t total_rows = 0;
    std::vector<idx_t> page_row_counts;
};

struct ResidentColumnPageDomainKey {
    ResidentColumnPageManifestKey manifest;
    std::vector<idx_t> physical_column_path;
    std::string logical_type;
    int32_t scalar_type = 0;
    bool rowid = false;

    bool operator==(const ResidentColumnPageDomainKey &other) const;
    bool operator!=(const ResidentColumnPageDomainKey &other) const {
        return !(*this == other);
    }
};

struct ResidentColumnPageKey {
    ResidentColumnPageKey() = default;
    ResidentColumnPageKey(ResidentColumnPageDomainKey domain_p,
                          idx_t page_ordinal_p)
        : domain(std::move(domain_p)), page_ordinal(page_ordinal_p) {
    }

    ResidentColumnPageDomainKey domain;
    idx_t page_ordinal = DConstants::INVALID_INDEX;

    bool operator==(const ResidentColumnPageKey &other) const;
    bool operator!=(const ResidentColumnPageKey &other) const {
        return !(*this == other);
    }
};

struct ResidentColumnPageManifestKeyResult {
    bool eligible = false;
    ResidentColumnPageManifestKey key;
    ResidentColumnPageReason reason =
        ResidentColumnPageReason::INELIGIBLE_SNAPSHOT;
    std::string detail;
};

struct ResidentColumnPageDomainKeyResult {
    bool eligible = false;
    ResidentColumnPageDomainKey key;
    ResidentColumnPageReason reason =
        ResidentColumnPageReason::INELIGIBLE_SNAPSHOT;
    std::string detail;
};

ResidentColumnPageManifestKeyResult TryMakeResidentColumnPageManifestKey(
    ClientContext &context, TableCatalogEntry &table, bool sequential_scan,
    bool sampled, int32_t device_index, uintptr_t backend_instance,
    const std::string &backend_library,
    uint32_t page_abi_version = TQEX_RESIDENT_COLUMN_PAGE_ABI_VERSION,
    uint32_t layout_version = TQEX_RESIDENT_COLUMN_PAGE_LAYOUT_VERSION);

ResidentColumnPageDomainKeyResult TryMakeResidentColumnPageDomainKey(
    const ResidentColumnPageManifestKey &manifest, TableCatalogEntry &table,
    const ColumnIndex &column_id, const LogicalType &logical_type,
    int32_t scalar_type);

using ResidentColumnPageDestroyFunction = void (*)(tqex_column_page *page);

class ResidentColumnPagePayload {
public:
    ResidentColumnPagePayload(
        tqex_column_page *page, ResidentColumnPageDestroyFunction destroy,
        shared_ptr<void> lifetime_anchor, idx_t row_count,
        int32_t device_index, int32_t scalar_type, idx_t resident_bytes);
    ResidentColumnPagePayload(const ResidentColumnPagePayload &) = delete;
    ResidentColumnPagePayload &operator=(
        const ResidentColumnPagePayload &) = delete;
    ~ResidentColumnPagePayload();

    tqex_column_page *Page() const;
    idx_t RowCount() const;
    int32_t DeviceIndex() const;
    int32_t ScalarType() const;
    idx_t ResidentBytes() const;

private:
    tqex_column_page *page;
    ResidentColumnPageDestroyFunction destroy;
    shared_ptr<void> lifetime_anchor;
    idx_t row_count;
    int32_t device_index;
    int32_t scalar_type;
    idx_t resident_bytes;
};

class ResidentColumnPageScanHandle {
public:
    ResidentColumnPageScanHandle();

    bool Valid() const;
    const ResidentColumnPageManifest &Manifest() const;
    idx_t ColumnCount() const;
    idx_t PageCount() const;
    const ResidentColumnPageDomainKey &Column(idx_t column_index) const;
    const shared_ptr<const ResidentColumnPagePayload> &Page(
        idx_t column_index, idx_t page_ordinal) const;
    idx_t ResidentBytes() const;

private:
    ResidentColumnPageManifest manifest;
    std::vector<ResidentColumnPageDomainKey> columns;
    std::vector<shared_ptr<const ResidentColumnPageEntry>> entries;
    idx_t resident_bytes = 0;
    bool valid = false;

    friend class ResidentColumnPageRegistry;
};

class ResidentColumnPageBuildLease {
public:
    ResidentColumnPageBuildLease();
    ResidentColumnPageBuildLease(ResidentColumnPageBuildLease &&other) noexcept;
    ResidentColumnPageBuildLease &operator=(
        ResidentColumnPageBuildLease &&other) noexcept;
    ResidentColumnPageBuildLease(const ResidentColumnPageBuildLease &) = delete;
    ResidentColumnPageBuildLease &operator=(
        const ResidentColumnPageBuildLease &) = delete;
    ~ResidentColumnPageBuildLease();

    bool Valid() const;
    bool IsOwner() const;
    ResidentColumnPageReason Reason() const;
    bool StagePage(idx_t column_index, idx_t page_ordinal,
                   shared_ptr<ResidentColumnPagePayload> payload,
                   idx_t current_query_live_bytes = 0);
    bool Publish(ResidentColumnPageManifest manifest);
    ResidentColumnPageScanHandle Wait(
        idx_t current_query_live_bytes = 0);
    void Abort(ResidentColumnPageReason reason =
                   ResidentColumnPageReason::BUILD_FAILED);

private:
    ResidentColumnPageBuildLease(
        shared_ptr<ResidentColumnPageRegistry> registry,
        ResidentColumnPageManifestKey manifest_key,
        std::vector<ResidentColumnPageDomainKey> columns,
        shared_ptr<ResidentColumnPageFlight> flight,
        shared_ptr<ResidentColumnPagePendingBuild> pending, bool owner,
        ResidentColumnPageReason reason);

    shared_ptr<ResidentColumnPageRegistry> registry;
    ResidentColumnPageManifestKey manifest_key;
    std::vector<ResidentColumnPageDomainKey> columns;
    shared_ptr<ResidentColumnPageFlight> flight;
    shared_ptr<ResidentColumnPagePendingBuild> pending;
    bool owner = false;
    bool finished = false;
    ResidentColumnPageReason reason =
        ResidentColumnPageReason::BUILD_FAILED;

    friend class ResidentColumnPageRegistry;
};

struct ResidentColumnPageCacheMetrics {
    bool last_query_hit = false;
    ResidentColumnPageReason last_reason =
        ResidentColumnPageReason::DISABLED;
    idx_t hits = 0;
    idx_t misses = 0;
    idx_t builds = 0;
    idx_t admission_rejections = 0;
    idx_t evictions = 0;
    idx_t resident_bytes = 0;
    idx_t query_bytes = 0;
    idx_t peak_bytes = 0;
    idx_t requested_peak_bytes = 0;
    idx_t available_bytes = 0;
    idx_t reserved_headroom_bytes = 0;
    idx_t pages_requested = 0;
    idx_t pages_hit = 0;
    idx_t pages_built = 0;
    idx_t columns_requested = 0;
    idx_t columns_hit = 0;
};

class ResidentColumnPageRegistry
    : public enable_shared_from_this<ResidentColumnPageRegistry> {
public:
    explicit ResidentColumnPageRegistry(shared_ptr<ResidentCacheLedger> ledger);
    ~ResidentColumnPageRegistry();

    void BeginQuery();
    ResidentColumnPageScanHandle Acquire(
        const ResidentColumnPageManifestKey &manifest_key,
        const std::vector<ResidentColumnPageDomainKey> &columns,
        idx_t current_query_live_bytes = 0);
    ResidentColumnPageBuildLease BeginBuild(
        const ResidentColumnPageManifestKey &manifest_key,
        const std::vector<ResidentColumnPageDomainKey> &columns);
    ResidentColumnPageCacheMetrics Metrics() const;
    void Clear();

private:
    struct Impl;
    unique_ptr<Impl> impl;

    bool StagePage(
        const shared_ptr<ResidentColumnPagePendingBuild> &pending,
        const ResidentColumnPageKey &key,
        shared_ptr<ResidentColumnPagePayload> payload,
        idx_t current_query_live_bytes);
    bool Publish(
        const ResidentColumnPageManifestKey &manifest_key,
        const std::vector<ResidentColumnPageDomainKey> &columns,
        const shared_ptr<ResidentColumnPageFlight> &flight,
        const shared_ptr<ResidentColumnPagePendingBuild> &pending,
        ResidentColumnPageManifest manifest);
    void Abort(
        const ResidentColumnPageManifestKey &manifest_key,
        const shared_ptr<ResidentColumnPageFlight> &flight,
        ResidentColumnPageReason reason);

    friend class ResidentColumnPageBuildLease;
};

} // namespace tqex
} // namespace duckdb
