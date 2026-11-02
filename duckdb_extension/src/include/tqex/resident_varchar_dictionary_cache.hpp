#pragma once

#include "duckdb/common/column_index.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class TableCatalogEntry;

namespace tqex {

class NativeStringDictionaryProgram;
class NativeAggregateBackend;
class ResidentVarcharDictionaryEntry;
class ResidentVarcharDictionaryFlight;
class ResidentVarcharDictionaryRegistry;
class ResidentCacheLedger;
class ResidentCacheReservation;
class ResidentQueryLiveReservation;

constexpr idx_t TQEX_RESIDENT_TOTAL_LIVE_BYTES =
    6ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr idx_t TQEX_RESIDENT_CACHE_CAP_BYTES =
    4ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr idx_t TQEX_RESIDENT_EXECUTION_HEADROOM_BYTES =
    2ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr uint32_t TQEX_RESIDENT_VARCHAR_DICTIONARY_ABI_VERSION = 1;
constexpr uint32_t TQEX_RESIDENT_VARCHAR_EXACT_BINARY_LEX_V1 = 1;

inline idx_t TqexResidentEnvBytes(const char *name, idx_t fallback,
                                  idx_t maximum) {
    const auto *raw = std::getenv(name);
    if (!raw || !*raw) {
        return fallback;
    }
    char *end = nullptr;
    errno = 0;
    const auto parsed = std::strtoull(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || parsed == 0) {
        return fallback;
    }
    return parsed > maximum ? maximum : static_cast<idx_t>(parsed);
}
inline idx_t TqexResidentCacheCapBytes() {
    static const idx_t value = TqexResidentEnvBytes(
        "TQEX_RESIDENT_CACHE_CAP_BYTES", TQEX_RESIDENT_CACHE_CAP_BYTES,
        64ULL * 1024ULL * 1024ULL * 1024ULL);
    return value;
}
inline idx_t TqexResidentExecutionHeadroomBytes() {
    static const idx_t value = TqexResidentEnvBytes(
        "TQEX_RESIDENT_EXECUTION_HEADROOM_BYTES",
        TQEX_RESIDENT_EXECUTION_HEADROOM_BYTES,
        16ULL * 1024ULL * 1024ULL * 1024ULL);
    return value;
}
inline idx_t TqexResidentTotalLiveBytes() {
    static const idx_t value = TqexResidentEnvBytes(
        "TQEX_RESIDENT_TOTAL_LIVE_BYTES", TQEX_RESIDENT_TOTAL_LIVE_BYTES,
        128ULL * 1024ULL * 1024ULL * 1024ULL);
    return value;
}

enum class ResidentCacheClass : uint8_t {
    STAGE_SCAN,
    VARCHAR_DICTIONARY,
    COLUMN_PAGE,
    Q6_SCAN = COLUMN_PAGE,
    JOINED_RESULT,
    GROUPED_TOPN_PIPELINE,
};

enum class ResidentVarcharDictionaryReason : uint8_t {
    HIT,
    BUILT,
    DISABLED,
    INELIGIBLE_SNAPSHOT,
    UNSUPPORTED_COLLATION,
    STALE_SNAPSHOT,
    BUDGET_REJECTED,
    BUILD_FAILED,
};

enum class ResidentVarcharDictionaryPolicy : uint8_t {
    OFF,
    AUTO,
    REQUIRED,
};

ResidentVarcharDictionaryPolicy ParseResidentVarcharDictionaryPolicy(
    const std::string &value);
const char *ResidentVarcharDictionaryPolicyName(
    ResidentVarcharDictionaryPolicy policy);
ResidentVarcharDictionaryPolicy GetResidentVarcharDictionaryPolicy(
    ClientContext &context);
void ThrowResidentVarcharDictionaryAdmissionUnavailable(
    ResidentVarcharDictionaryReason reason, const std::string &detail);

const char *ResidentVarcharDictionaryReasonName(
    ResidentVarcharDictionaryReason reason);

struct ResidentVarcharDictionarySnapshot {
    idx_t catalog_oid = DConstants::INVALID_INDEX;
    idx_t catalog_version = DConstants::INVALID_INDEX;
    idx_t table_oid = DConstants::INVALID_INDEX;
    transaction_t table_timestamp = 0;
    uintptr_t storage_identity = 0;

    bool operator==(const ResidentVarcharDictionarySnapshot &other) const;
    bool operator!=(const ResidentVarcharDictionarySnapshot &other) const {
        return !(*this == other);
    }
};

struct ResidentVarcharDictionaryKey {
    ResidentVarcharDictionarySnapshot snapshot;
    std::vector<idx_t> physical_column_path;
    std::string logical_type;
    std::string collation;
    int32_t device_index = -1;
    uintptr_t backend_instance = 0;
    std::string backend_library;
    uint32_t dictionary_abi_version =
        TQEX_RESIDENT_VARCHAR_DICTIONARY_ABI_VERSION;
    uint32_t code_semantics_version =
        TQEX_RESIDENT_VARCHAR_EXACT_BINARY_LEX_V1;

    bool operator==(const ResidentVarcharDictionaryKey &other) const;
    bool operator!=(const ResidentVarcharDictionaryKey &other) const {
        return !(*this == other);
    }
};

struct ResidentVarcharDictionaryKeyResult {
    bool eligible = false;
    ResidentVarcharDictionaryKey key;
    ResidentVarcharDictionaryReason reason =
        ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT;
    std::string detail;
};

// The key always describes the full physical column domain. A scan with a
// pushed predicate may only *acquire* an existing full-domain handle; it must
// not publish a partial build under this key. That hit-only admission is
// enforced by InitializeVarcharDictionaryRequests in the executor.
ResidentVarcharDictionaryKeyResult TryMakeResidentVarcharDictionaryKey(
    ClientContext &context, TableCatalogEntry &table,
    const ColumnIndex &column_id, const LogicalType &logical_type,
    const std::string &bound_collation, bool sequential_scan,
    int32_t device_index, uintptr_t backend_instance,
    const std::string &backend_library,
    uint32_t dictionary_abi_version =
        TQEX_RESIDENT_VARCHAR_DICTIONARY_ABI_VERSION,
    uint32_t code_semantics_version =
        TQEX_RESIDENT_VARCHAR_EXACT_BINARY_LEX_V1);

struct ResidentCacheLedgerSnapshot {
    idx_t resident_bytes = 0;
    idx_t reserved_bytes = 0;
    idx_t active_query_bytes = 0;
    idx_t peak_resident_bytes = 0;
    idx_t requested_peak_bytes = 0;
    idx_t available_bytes = 0;
    idx_t resident_cap_bytes = 0;
    idx_t execution_headroom_bytes = 0;
    idx_t total_live_budget_bytes = 0;
};

class ResidentCacheReservation {
public:
    ResidentCacheReservation();
    ResidentCacheReservation(ResidentCacheReservation &&other) noexcept;
    ResidentCacheReservation &operator=(
        ResidentCacheReservation &&other) noexcept;
    ResidentCacheReservation(const ResidentCacheReservation &) = delete;
    ResidentCacheReservation &operator=(
        const ResidentCacheReservation &) = delete;
    ~ResidentCacheReservation();

    bool Valid() const;
    bool Committed() const;
    idx_t Bytes() const;
    bool Shrink(idx_t actual_bytes);
    bool Commit();
    void Reset();

private:
    struct State;
    ResidentCacheReservation(shared_ptr<State> state_p,
                             ResidentCacheClass cache_class_p,
                             idx_t bytes_p);

    shared_ptr<State> state;
    ResidentCacheClass cache_class =
        ResidentCacheClass::VARCHAR_DICTIONARY;
    idx_t bytes = 0;
    bool committed = false;

    friend class ResidentCacheLedger;
    friend class ResidentQueryLiveReservation;
};

class ResidentQueryLiveReservation {
public:
    ResidentQueryLiveReservation();
    ResidentQueryLiveReservation(
        ResidentQueryLiveReservation &&other) noexcept;
    ResidentQueryLiveReservation &operator=(
        ResidentQueryLiveReservation &&other) noexcept;
    ResidentQueryLiveReservation(
        const ResidentQueryLiveReservation &) = delete;
    ResidentQueryLiveReservation &operator=(
        const ResidentQueryLiveReservation &) = delete;
    ~ResidentQueryLiveReservation();

    bool Valid() const;
    idx_t Bytes() const;
    bool Shrink(idx_t actual_bytes);
    void Reset();

private:
    ResidentQueryLiveReservation(
        shared_ptr<ResidentCacheReservation::State> state_p,
        idx_t bytes_p);

    shared_ptr<ResidentCacheReservation::State> state;
    idx_t bytes = 0;

    friend class ResidentCacheLedger;
};

class ResidentCacheLedger {
public:
    explicit ResidentCacheLedger(
        idx_t resident_cap_bytes = TqexResidentCacheCapBytes(),
        idx_t execution_headroom_bytes =
            TqexResidentExecutionHeadroomBytes(),
        idx_t total_live_budget_bytes = TqexResidentTotalLiveBytes());
    ~ResidentCacheLedger();

    ResidentCacheReservation TryReserve(
        ResidentCacheClass cache_class, idx_t requested_bytes,
        idx_t current_query_live_bytes = 0);
    ResidentQueryLiveReservation TryReserveQueryLive(
        idx_t requested_bytes, idx_t current_unreserved_query_live_bytes = 0);
    bool CanAdmitQueryLive(idx_t current_query_live_bytes) const;
    ResidentCacheLedgerSnapshot Snapshot() const;

private:
    shared_ptr<ResidentCacheReservation::State> state;
};

struct ResidentVarcharDictionaryPublication {
    shared_ptr<NativeAggregateBackend> backend;
    shared_ptr<NativeStringDictionaryProgram> program;
    uint64_t dictionary_id = 0;
    int64_t cardinality = 0;
    int32_t semantics = 0;
    int32_t device_index = -1;
    idx_t resident_bytes = 0;
};

class ResidentVarcharDictionaryHandle {
public:
    ResidentVarcharDictionaryHandle();

    bool Valid() const;
    const ResidentVarcharDictionaryKey &Key() const;
    const shared_ptr<NativeAggregateBackend> &Backend() const;
    const shared_ptr<NativeStringDictionaryProgram> &Program() const;
    uint64_t DictionaryId() const;
    int64_t Cardinality() const;
    int32_t Semantics() const;
    int32_t DeviceIndex() const;
    idx_t ResidentBytes() const;

private:
    explicit ResidentVarcharDictionaryHandle(
        shared_ptr<const ResidentVarcharDictionaryEntry> entry_p);

    shared_ptr<const ResidentVarcharDictionaryEntry> entry;

    friend class ResidentVarcharDictionaryRegistry;
    friend class ResidentVarcharDictionaryBuildLease;
};

class ResidentVarcharDictionaryBuildLease {
public:
    ResidentVarcharDictionaryBuildLease();
    ResidentVarcharDictionaryBuildLease(
        ResidentVarcharDictionaryBuildLease &&other) noexcept;
    ResidentVarcharDictionaryBuildLease &operator=(
        ResidentVarcharDictionaryBuildLease &&other) noexcept;
    ResidentVarcharDictionaryBuildLease(
        const ResidentVarcharDictionaryBuildLease &) = delete;
    ResidentVarcharDictionaryBuildLease &operator=(
        const ResidentVarcharDictionaryBuildLease &) = delete;
    ~ResidentVarcharDictionaryBuildLease();

    bool Valid() const;
    bool IsOwner() const;
    idx_t ReservedBytes() const;
    ResidentVarcharDictionaryReason Reason() const;
    ResidentVarcharDictionaryHandle Wait();
    bool Publish(ResidentVarcharDictionaryPublication publication);
    void Abort(ResidentVarcharDictionaryReason reason =
                   ResidentVarcharDictionaryReason::BUILD_FAILED);

private:
    ResidentVarcharDictionaryBuildLease(
        shared_ptr<ResidentVarcharDictionaryRegistry> registry_p,
        ResidentVarcharDictionaryKey key_p,
        shared_ptr<ResidentVarcharDictionaryFlight> flight_p,
        ResidentCacheReservation reservation_p, bool owner_p,
        ResidentVarcharDictionaryReason reason_p);

    shared_ptr<ResidentVarcharDictionaryRegistry> registry;
    ResidentVarcharDictionaryKey key;
    shared_ptr<ResidentVarcharDictionaryFlight> flight;
    ResidentCacheReservation reservation;
    bool owner = false;
    bool finished = false;
    ResidentVarcharDictionaryReason reason =
        ResidentVarcharDictionaryReason::BUILD_FAILED;

    friend class ResidentVarcharDictionaryRegistry;
};

struct ResidentVarcharDictionaryCacheMetrics {
    bool last_query_hit = false;
    ResidentVarcharDictionaryReason last_reason =
        ResidentVarcharDictionaryReason::DISABLED;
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
    idx_t columns_requested = 0;
    idx_t columns_hit = 0;
};

class ResidentVarcharDictionaryRegistry
    : public enable_shared_from_this<
          ResidentVarcharDictionaryRegistry> {
public:
    explicit ResidentVarcharDictionaryRegistry(
        shared_ptr<ResidentCacheLedger> ledger_p);
    ~ResidentVarcharDictionaryRegistry();

    void BeginQuery();
    ResidentVarcharDictionaryHandle Acquire(
        const ResidentVarcharDictionaryKey &key,
        idx_t current_query_live_bytes = 0);
    ResidentVarcharDictionaryBuildLease BeginBuild(
        const ResidentVarcharDictionaryKey &key, idx_t requested_bytes,
        idx_t current_query_live_bytes = 0);
    // Account an observed native payload high-water mark. This transfers no
    // transient query lease: the entry owns additional committed reservations
    // until its final handle is released. Failure preserves prior accounting.
    // Callers must serialize producers and pass a freshly observed native
    // current_live_payload_bytes; this does not authorize unreserved growth.
    bool EnsurePayloadAccounted(const ResidentVarcharDictionaryHandle &handle,
                                int64_t current_live_payload_bytes, string &reason);
    void RecordAdmissionUnavailable(
        ResidentVarcharDictionaryReason reason,
        idx_t requested_bytes = 0);
    ResidentVarcharDictionaryCacheMetrics Metrics() const;
    void Clear();

private:
    struct Impl;
    unique_ptr<Impl> impl;

    bool Publish(
        const ResidentVarcharDictionaryKey &key,
        const shared_ptr<ResidentVarcharDictionaryFlight> &flight,
        ResidentCacheReservation reservation,
        ResidentVarcharDictionaryPublication publication);
    void Abort(
        const ResidentVarcharDictionaryKey &key,
        const shared_ptr<ResidentVarcharDictionaryFlight> &flight,
        ResidentVarcharDictionaryReason reason);

    friend class ResidentVarcharDictionaryBuildLease;
};

} // namespace tqex
} // namespace duckdb
