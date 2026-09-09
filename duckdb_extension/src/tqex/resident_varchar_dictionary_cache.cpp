// SPDX-License-Identifier: Apache-2.0
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex/native_aggregate_backend.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <list>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#ifdef TQEX_RESIDENT_VARCHAR_DICTIONARY_CACHE_TEST_MAIN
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

struct ResidentVarcharDictionaryKeyHash {
    size_t operator()(const ResidentVarcharDictionaryKey &key) const {
        size_t seed = 0;
        HashCombine(seed, key.snapshot.catalog_oid);
        HashCombine(seed, key.snapshot.catalog_version);
        HashCombine(seed, key.snapshot.table_oid);
        HashCombine(seed, key.snapshot.table_timestamp);
        HashCombine(seed, key.snapshot.storage_identity);
        for (const auto component : key.physical_column_path) {
            HashCombine(seed, component);
        }
        HashCombine(seed, key.logical_type);
        HashCombine(seed, key.collation);
        HashCombine(seed, key.device_index);
        HashCombine(seed, key.backend_instance);
        HashCombine(seed, key.backend_library);
        HashCombine(seed, key.dictionary_abi_version);
        HashCombine(seed, key.code_semantics_version);
        return seed;
    }
};

bool SameDomainIgnoringSnapshot(const ResidentVarcharDictionaryKey &left,
                                const ResidentVarcharDictionaryKey &right) {
    return left.physical_column_path == right.physical_column_path &&
           left.logical_type == right.logical_type &&
           left.collation == right.collation &&
           left.device_index == right.device_index &&
           left.backend_instance == right.backend_instance &&
           left.backend_library == right.backend_library &&
           left.dictionary_abi_version == right.dictionary_abi_version &&
           left.code_semantics_version == right.code_semantics_version;
}

bool PublicationMatchesObservedDomain(
    const ResidentVarcharDictionaryPublication &publication,
    const ResidentVarcharDictionaryKey &key,
    const NativeStringDictionaryDomain &domain,
    const NativeStringDictionaryMetrics &metrics,
    int32_t backend_device_index) {
    return publication.dictionary_id != 0 && publication.cardinality >= 0 &&
           publication.semantics ==
               TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
           publication.device_index == key.device_index &&
           publication.device_index == backend_device_index &&
           domain.id == publication.dictionary_id &&
           domain.cardinality == publication.cardinality &&
           domain.semantics == publication.semantics &&
           domain.device_index == publication.device_index &&
           metrics.device_index == publication.device_index &&
           metrics.current_live_payload_bytes >= 0 &&
           NumericCast<idx_t>(metrics.current_live_payload_bytes) ==
               publication.resident_bytes;
}

idx_t CheckedAdd(idx_t left, idx_t right, const char *what) {
    if (right > std::numeric_limits<idx_t>::max() - left) {
        throw OutOfRangeException("%s exceeds the resident byte range", what);
    }
    return left + right;
}

} // namespace

const char *ResidentVarcharDictionaryReasonName(
    ResidentVarcharDictionaryReason reason) {
    switch (reason) {
    case ResidentVarcharDictionaryReason::HIT:
        return "HIT";
    case ResidentVarcharDictionaryReason::BUILT:
        return "BUILT";
    case ResidentVarcharDictionaryReason::DISABLED:
        return "DISABLED";
    case ResidentVarcharDictionaryReason::INELIGIBLE_SNAPSHOT:
        return "INELIGIBLE_SNAPSHOT";
    case ResidentVarcharDictionaryReason::UNSUPPORTED_COLLATION:
        return "UNSUPPORTED_COLLATION";
    case ResidentVarcharDictionaryReason::STALE_SNAPSHOT:
        return "STALE_SNAPSHOT";
    case ResidentVarcharDictionaryReason::BUDGET_REJECTED:
        return "BUDGET_REJECTED";
    case ResidentVarcharDictionaryReason::BUILD_FAILED:
        return "BUILD_FAILED";
    }
    return "BUILD_FAILED";
}

ResidentVarcharDictionaryPolicy ParseResidentVarcharDictionaryPolicy(
    const std::string &value) {
    const auto normalized = StringUtil::Lower(value);
    if (normalized == "off") {
        return ResidentVarcharDictionaryPolicy::OFF;
    }
    if (normalized == "auto") {
        return ResidentVarcharDictionaryPolicy::AUTO;
    }
    if (normalized == "required") {
        return ResidentVarcharDictionaryPolicy::REQUIRED;
    }
    throw InvalidInputException(
        "invalid tqex_string_dictionary_cache '%s'; expected off, auto, or required",
        value);
}

const char *ResidentVarcharDictionaryPolicyName(
    ResidentVarcharDictionaryPolicy policy) {
    switch (policy) {
    case ResidentVarcharDictionaryPolicy::OFF:
        return "off";
    case ResidentVarcharDictionaryPolicy::AUTO:
        return "auto";
    case ResidentVarcharDictionaryPolicy::REQUIRED:
        return "required";
    }
    throw InternalException(
        "unknown resident VARCHAR dictionary cache policy");
}

ResidentVarcharDictionaryPolicy GetResidentVarcharDictionaryPolicy(
    ClientContext &context) {
    Value value;
    if (!context.TryGetCurrentSetting("tqex_string_dictionary_cache", value) ||
        value.IsNull()) {
        return ResidentVarcharDictionaryPolicy::AUTO;
    }
    return ParseResidentVarcharDictionaryPolicy(value.ToString());
}

void ThrowResidentVarcharDictionaryAdmissionUnavailable(
    ResidentVarcharDictionaryReason reason, const std::string &detail) {
    throw InvalidInputException(
        "LEX_CACHE_ADMISSION_UNAVAILABLE: %s%s%s",
        ResidentVarcharDictionaryReasonName(reason),
        detail.empty() ? "" : ": ", detail);
}

bool ResidentVarcharDictionarySnapshot::operator==(
    const ResidentVarcharDictionarySnapshot &other) const {
    return catalog_oid == other.catalog_oid &&
           catalog_version == other.catalog_version &&
           table_oid == other.table_oid &&
           table_timestamp == other.table_timestamp &&
           storage_identity == other.storage_identity;
}

bool ResidentVarcharDictionaryKey::operator==(
    const ResidentVarcharDictionaryKey &other) const {
    return snapshot == other.snapshot &&
           physical_column_path == other.physical_column_path &&
           logical_type == other.logical_type &&
           collation == other.collation &&
           device_index == other.device_index &&
           backend_instance == other.backend_instance &&
           backend_library == other.backend_library &&
           dictionary_abi_version == other.dictionary_abi_version &&
           code_semantics_version == other.code_semantics_version;
}

ResidentVarcharDictionaryKeyResult TryMakeResidentVarcharDictionaryKey(
    ClientContext &context, TableCatalogEntry &table,
    const ColumnIndex &column_id, const LogicalType &logical_type,
    const std::string &bound_collation, bool sequential_scan, bool sampled,
    int32_t device_index, uintptr_t backend_instance,
    const std::string &backend_library, uint32_t dictionary_abi_version,
    uint32_t code_semantics_version) {
    ResidentVarcharDictionaryKeyResult result;
    if (!sequential_scan || sampled || !context.transaction.IsAutoCommit() ||
        !table.IsDuckTable() || table.deleted ||
        !table.ParentCatalog().GetAttached().IsReadOnly()) {
        result.detail =
            "resident VARCHAR dictionary requires an autocommit read-only base seq_scan";
        return result;
    }
    if (column_id.IsVirtualColumn() || column_id.HasChildren() ||
        logical_type.id() != LogicalTypeId::VARCHAR) {
        result.detail =
            "resident VARCHAR dictionary requires one direct physical VARCHAR column";
        return result;
    }
    const auto effective_collation = bound_collation.empty()
                                         ? StringType::GetCollation(logical_type)
                                         : bound_collation;
    if (!effective_collation.empty() &&
        !StringUtil::CIEquals(effective_collation, "binary")) {
        result.reason =
            ResidentVarcharDictionaryReason::UNSUPPORTED_COLLATION;
        result.detail =
            "resident VARCHAR dictionary supports exact binary collation only";
        return result;
    }
    auto catalog_version = table.ParentCatalog().GetCatalogVersion(context);
    if (!catalog_version.IsValid()) {
        result.detail =
            "resident VARCHAR dictionary requires a versioned DuckDB catalog";
        return result;
    }
    const auto logical_index = column_id.ToLogical();
    const auto &column = table.GetColumn(logical_index);
    if (column.Generated()) {
        result.detail =
            "resident VARCHAR dictionary does not admit generated columns";
        return result;
    }
    auto &storage = table.Cast<DuckTableEntry>().GetStorage();
    if (!storage.IsRoot()) {
        result.reason = ResidentVarcharDictionaryReason::STALE_SNAPSHOT;
        result.detail =
            "resident VARCHAR dictionary table storage is not the current root";
        return result;
    }

    result.eligible = true;
    result.reason = ResidentVarcharDictionaryReason::DISABLED;
    result.key.snapshot.catalog_oid = table.ParentCatalog().GetOid();
    result.key.snapshot.catalog_version = catalog_version.GetIndex();
    result.key.snapshot.table_oid = table.oid;
    result.key.snapshot.table_timestamp = table.timestamp.load();
    result.key.snapshot.storage_identity =
        reinterpret_cast<uintptr_t>(&storage);
    result.key.physical_column_path = {column.Physical().index};
    result.key.logical_type = logical_type.ToString();
    result.key.collation = effective_collation.empty() ? "binary"
                                                        : effective_collation;
    result.key.device_index = device_index;
    result.key.backend_instance = backend_instance;
    result.key.backend_library = backend_library;
    result.key.dictionary_abi_version = dictionary_abi_version;
    result.key.code_semantics_version = code_semantics_version;
    return result;
}

struct ResidentCacheReservation::State {
    State(idx_t resident_cap_bytes_p, idx_t execution_headroom_bytes_p,
          idx_t total_live_budget_bytes_p)
        : resident_cap_bytes(resident_cap_bytes_p),
          execution_headroom_bytes(execution_headroom_bytes_p),
          total_live_budget_bytes(total_live_budget_bytes_p) {
    }

    mutable std::mutex lock;
    idx_t resident_bytes = 0;
    idx_t reserved_bytes = 0;
    idx_t active_query_bytes = 0;
    idx_t peak_resident_bytes = 0;
    idx_t requested_peak_bytes = 0;
    const idx_t resident_cap_bytes;
    const idx_t execution_headroom_bytes;
    const idx_t total_live_budget_bytes;
};

ResidentCacheReservation::ResidentCacheReservation() = default;

ResidentCacheReservation::ResidentCacheReservation(
    shared_ptr<State> state_p, ResidentCacheClass cache_class_p,
    idx_t bytes_p)
    : state(std::move(state_p)), cache_class(cache_class_p), bytes(bytes_p) {
}

ResidentCacheReservation::ResidentCacheReservation(
    ResidentCacheReservation &&other) noexcept
    : state(std::move(other.state)), cache_class(other.cache_class),
      bytes(other.bytes), committed(other.committed) {
    other.bytes = 0;
    other.committed = false;
}

ResidentCacheReservation &ResidentCacheReservation::operator=(
    ResidentCacheReservation &&other) noexcept {
    if (this != &other) {
        Reset();
        state = std::move(other.state);
        cache_class = other.cache_class;
        bytes = other.bytes;
        committed = other.committed;
        other.bytes = 0;
        other.committed = false;
    }
    return *this;
}

ResidentCacheReservation::~ResidentCacheReservation() {
    Reset();
}

bool ResidentCacheReservation::Valid() const {
    return state && bytes > 0;
}

bool ResidentCacheReservation::Committed() const {
    return Valid() && committed;
}

idx_t ResidentCacheReservation::Bytes() const {
    return bytes;
}

bool ResidentCacheReservation::Shrink(idx_t actual_bytes) {
    if (!Valid() || actual_bytes == 0 || actual_bytes > bytes) {
        return false;
    }
    std::lock_guard<std::mutex> guard(state->lock);
    const auto released = bytes - actual_bytes;
    if (committed) {
        state->resident_bytes -= released;
    } else {
        state->reserved_bytes -= released;
    }
    bytes = actual_bytes;
    return true;
}

bool ResidentCacheReservation::Commit() {
    if (!Valid() || committed) {
        return false;
    }
    std::lock_guard<std::mutex> guard(state->lock);
    if (bytes > state->reserved_bytes) {
        return false;
    }
    state->reserved_bytes -= bytes;
    state->resident_bytes += bytes;
    state->peak_resident_bytes =
        std::max(state->peak_resident_bytes, state->resident_bytes);
    committed = true;
    return true;
}

void ResidentCacheReservation::Reset() {
    if (!state || bytes == 0) {
        state.reset();
        bytes = 0;
        committed = false;
        return;
    }
    {
        std::lock_guard<std::mutex> guard(state->lock);
        if (committed) {
            state->resident_bytes -= bytes;
        } else {
            state->reserved_bytes -= bytes;
        }
    }
    state.reset();
    bytes = 0;
    committed = false;
}

ResidentQueryLiveReservation::ResidentQueryLiveReservation() = default;

ResidentQueryLiveReservation::ResidentQueryLiveReservation(
    shared_ptr<ResidentCacheReservation::State> state_p, idx_t bytes_p)
    : state(std::move(state_p)), bytes(bytes_p) {
}

ResidentQueryLiveReservation::ResidentQueryLiveReservation(
    ResidentQueryLiveReservation &&other) noexcept
    : state(std::move(other.state)), bytes(other.bytes) {
    other.bytes = 0;
}

ResidentQueryLiveReservation &ResidentQueryLiveReservation::operator=(
    ResidentQueryLiveReservation &&other) noexcept {
    if (this != &other) {
        Reset();
        state = std::move(other.state);
        bytes = other.bytes;
        other.bytes = 0;
    }
    return *this;
}

ResidentQueryLiveReservation::~ResidentQueryLiveReservation() {
    Reset();
}

bool ResidentQueryLiveReservation::Valid() const {
    return state && bytes > 0;
}

idx_t ResidentQueryLiveReservation::Bytes() const {
    return bytes;
}

bool ResidentQueryLiveReservation::Shrink(idx_t actual_bytes) {
    if (!Valid() || actual_bytes == 0 || actual_bytes > bytes) {
        return false;
    }
    std::lock_guard<std::mutex> guard(state->lock);
    state->active_query_bytes -= bytes - actual_bytes;
    bytes = actual_bytes;
    return true;
}

void ResidentQueryLiveReservation::Reset() {
    if (state && bytes > 0) {
        std::lock_guard<std::mutex> guard(state->lock);
        state->active_query_bytes -= bytes;
    }
    state.reset();
    bytes = 0;
}

ResidentCacheLedger::ResidentCacheLedger(
    idx_t resident_cap_bytes, idx_t execution_headroom_bytes,
    idx_t total_live_budget_bytes) {
    if (resident_cap_bytes == 0 || total_live_budget_bytes == 0 ||
        execution_headroom_bytes > total_live_budget_bytes ||
        resident_cap_bytes >
            total_live_budget_bytes - execution_headroom_bytes) {
        throw InvalidInputException(
            "resident cache ledger budget does not preserve execution headroom");
    }
    state = shared_ptr<ResidentCacheReservation::State>(
        new ResidentCacheReservation::State(
            resident_cap_bytes, execution_headroom_bytes,
            total_live_budget_bytes));
}

ResidentCacheLedger::~ResidentCacheLedger() = default;

ResidentCacheReservation ResidentCacheLedger::TryReserve(
    ResidentCacheClass cache_class, idx_t requested_bytes,
    idx_t current_query_live_bytes) {
    if (requested_bytes == 0) {
        return {};
    }
    std::lock_guard<std::mutex> guard(state->lock);
    const auto used = CheckedAdd(state->resident_bytes,
                                 state->reserved_bytes,
                                 "resident cache ledger usage");
    state->requested_peak_bytes =
        std::max(state->requested_peak_bytes,
                 CheckedAdd(used, requested_bytes,
                            "resident cache requested peak"));
    if (used > state->resident_cap_bytes ||
        requested_bytes > state->resident_cap_bytes - used ||
        current_query_live_bytes > state->total_live_budget_bytes ||
        state->active_query_bytes >
            state->total_live_budget_bytes - current_query_live_bytes ||
        used + requested_bytes > state->total_live_budget_bytes -
                                     current_query_live_bytes -
                                     state->active_query_bytes) {
        return {};
    }
    state->reserved_bytes += requested_bytes;
    return ResidentCacheReservation(state, cache_class, requested_bytes);
}

ResidentQueryLiveReservation ResidentCacheLedger::TryReserveQueryLive(
    idx_t requested_bytes, idx_t current_unreserved_query_live_bytes) {
    if (requested_bytes == 0) {
        return {};
    }
    std::lock_guard<std::mutex> guard(state->lock);
    const auto cache_bytes = CheckedAdd(
        state->resident_bytes, state->reserved_bytes,
        "resident cache bytes during query admission");
    if (current_unreserved_query_live_bytes >
            state->total_live_budget_bytes ||
        state->active_query_bytes > state->total_live_budget_bytes -
                                        current_unreserved_query_live_bytes ||
        cache_bytes > state->total_live_budget_bytes -
                          current_unreserved_query_live_bytes -
                          state->active_query_bytes ||
        requested_bytes > state->total_live_budget_bytes -
                              current_unreserved_query_live_bytes -
                              state->active_query_bytes - cache_bytes) {
        return {};
    }
    state->active_query_bytes += requested_bytes;
    return ResidentQueryLiveReservation(state, requested_bytes);
}

bool ResidentCacheLedger::CanAdmitQueryLive(
    idx_t current_query_live_bytes) const {
    std::lock_guard<std::mutex> guard(state->lock);
    if (current_query_live_bytes > state->total_live_budget_bytes ||
        state->active_query_bytes >
            state->total_live_budget_bytes - current_query_live_bytes) {
        return false;
    }
    const auto cache_bytes = state->resident_bytes + state->reserved_bytes;
    return cache_bytes <= state->total_live_budget_bytes -
                              current_query_live_bytes -
                              state->active_query_bytes;
}

ResidentCacheLedgerSnapshot ResidentCacheLedger::Snapshot() const {
    std::lock_guard<std::mutex> guard(state->lock);
    ResidentCacheLedgerSnapshot result;
    result.resident_bytes = state->resident_bytes;
    result.reserved_bytes = state->reserved_bytes;
    result.active_query_bytes = state->active_query_bytes;
    result.peak_resident_bytes = state->peak_resident_bytes;
    result.requested_peak_bytes = state->requested_peak_bytes;
    const auto used = state->resident_bytes + state->reserved_bytes;
    const auto cache_available = used >= state->resident_cap_bytes
                                     ? 0
                                     : state->resident_cap_bytes - used;
    const auto live_used = CheckedAdd(
        used, state->active_query_bytes,
        "resident cache ledger live usage");
    const auto live_available = live_used >= state->total_live_budget_bytes
                                    ? 0
                                    : state->total_live_budget_bytes -
                                          live_used;
    result.available_bytes = std::min(cache_available, live_available);
    result.resident_cap_bytes = state->resident_cap_bytes;
    result.execution_headroom_bytes = state->execution_headroom_bytes;
    result.total_live_budget_bytes = state->total_live_budget_bytes;
    return result;
}

class ResidentVarcharDictionaryEntry {
public:
    ResidentVarcharDictionaryEntry(
        ResidentVarcharDictionaryKey key_p,
        ResidentVarcharDictionaryPublication publication_p,
        ResidentCacheReservation reservation_p)
        : key(std::move(key_p)), publication(std::move(publication_p)),
          accounted_bytes(publication.resident_bytes),
          reservation(std::move(reservation_p)) {
    }

    ~ResidentVarcharDictionaryEntry() {
        // Keep all charges alive while the native dictionary releases its
        // original and derived tensors; backend owns its destroy callback.
        publication.program.reset();
        publication.backend.reset();
        payload_growth_reservations.clear();
        reservation.Reset();
    }

    idx_t AccountedBytes() const {
        return accounted_bytes.load(std::memory_order_acquire);
    }

    ResidentVarcharDictionaryKey key;
    ResidentVarcharDictionaryPublication publication;
    std::atomic<idx_t> accounted_bytes;
    // Mutated only under the owning registry lock. Handle reads use the
    // atomic high-water mark and cannot observe a partially published charge.
    vector<ResidentCacheReservation> payload_growth_reservations;
    ResidentCacheReservation reservation;
};

class ResidentVarcharDictionaryFlight {
public:
    mutable std::mutex lock;
    std::condition_variable condition;
    bool done = false;
    shared_ptr<const ResidentVarcharDictionaryEntry> entry;
    ResidentVarcharDictionaryReason reason =
        ResidentVarcharDictionaryReason::BUILD_FAILED;
};

ResidentVarcharDictionaryHandle::ResidentVarcharDictionaryHandle() = default;

ResidentVarcharDictionaryHandle::ResidentVarcharDictionaryHandle(
    shared_ptr<const ResidentVarcharDictionaryEntry> entry_p)
    : entry(std::move(entry_p)) {
}

bool ResidentVarcharDictionaryHandle::Valid() const {
    return static_cast<bool>(entry);
}

const ResidentVarcharDictionaryKey &ResidentVarcharDictionaryHandle::Key()
    const {
    if (!entry) {
        throw InternalException(
            "resident VARCHAR dictionary handle has no key");
    }
    return entry->key;
}

const shared_ptr<NativeAggregateBackend> &
ResidentVarcharDictionaryHandle::Backend() const {
    if (!entry) {
        throw InternalException(
            "resident VARCHAR dictionary handle has no backend");
    }
    return entry->publication.backend;
}

const shared_ptr<NativeStringDictionaryProgram> &
ResidentVarcharDictionaryHandle::Program() const {
    if (!entry) {
        throw InternalException(
            "resident VARCHAR dictionary handle has no program");
    }
    return entry->publication.program;
}

uint64_t ResidentVarcharDictionaryHandle::DictionaryId() const {
    return entry ? entry->publication.dictionary_id : 0;
}

int64_t ResidentVarcharDictionaryHandle::Cardinality() const {
    return entry ? entry->publication.cardinality : 0;
}

int32_t ResidentVarcharDictionaryHandle::Semantics() const {
    return entry ? entry->publication.semantics : 0;
}

int32_t ResidentVarcharDictionaryHandle::DeviceIndex() const {
    return entry ? entry->publication.device_index : -1;
}

idx_t ResidentVarcharDictionaryHandle::ResidentBytes() const {
    return entry ? entry->AccountedBytes() : 0;
}

struct ResidentVarcharDictionaryRegistry::Impl {
    struct Record {
        shared_ptr<ResidentVarcharDictionaryEntry> entry;
        std::list<ResidentVarcharDictionaryKey>::iterator lru;
    };

    explicit Impl(shared_ptr<ResidentCacheLedger> ledger_p)
        : ledger(std::move(ledger_p)) {
    }

    mutable std::mutex lock;
    shared_ptr<ResidentCacheLedger> ledger;
    std::unordered_map<ResidentVarcharDictionaryKey, Record,
                       ResidentVarcharDictionaryKeyHash>
        entries;
    std::unordered_map<ResidentVarcharDictionaryKey,
                       shared_ptr<ResidentVarcharDictionaryFlight>,
                       ResidentVarcharDictionaryKeyHash>
        flights;
    std::list<ResidentVarcharDictionaryKey> lru;
    std::unordered_set<ResidentVarcharDictionaryKey,
                       ResidentVarcharDictionaryKeyHash>
        query_entries;
    ResidentVarcharDictionaryCacheMetrics metrics;
};

ResidentVarcharDictionaryRegistry::ResidentVarcharDictionaryRegistry(
    shared_ptr<ResidentCacheLedger> ledger_p) {
    if (!ledger_p) {
        throw InvalidInputException(
            "resident VARCHAR dictionary registry requires one shared ledger");
    }
    impl = make_uniq<Impl>(std::move(ledger_p));
}

ResidentVarcharDictionaryRegistry::~ResidentVarcharDictionaryRegistry() {
    Clear();
}

void ResidentVarcharDictionaryRegistry::BeginQuery() {
    std::lock_guard<std::mutex> guard(impl->lock);
    impl->query_entries.clear();
    impl->metrics.last_query_hit = false;
    impl->metrics.last_reason = ResidentVarcharDictionaryReason::DISABLED;
    impl->metrics.query_bytes = 0;
    impl->metrics.columns_requested = 0;
    impl->metrics.columns_hit = 0;
}

ResidentVarcharDictionaryHandle ResidentVarcharDictionaryRegistry::Acquire(
    const ResidentVarcharDictionaryKey &key,
    idx_t current_query_live_bytes) {
    bool counted_request = false;
    while (true) {
        shared_ptr<ResidentVarcharDictionaryEntry> victim;
        {
            std::lock_guard<std::mutex> guard(impl->lock);
            if (!counted_request) {
                impl->metrics.columns_requested++;
                counted_request = true;
            }
            auto found = impl->entries.find(key);
            if (found == impl->entries.end()) {
                impl->metrics.misses++;
                bool stale = false;
                for (const auto &candidate : impl->entries) {
                    if (SameDomainIgnoringSnapshot(candidate.first, key)) {
                        stale = true;
                        break;
                    }
                }
                if (stale) {
                    impl->metrics.last_reason =
                        ResidentVarcharDictionaryReason::STALE_SNAPSHOT;
                }
                return {};
            }
            if (impl->ledger->CanAdmitQueryLive(
                    current_query_live_bytes)) {
                impl->lru.splice(impl->lru.begin(), impl->lru,
                                  found->second.lru);
                impl->metrics.hits++;
                impl->metrics.columns_hit++;
                impl->metrics.last_query_hit = true;
                impl->metrics.last_reason =
                    ResidentVarcharDictionaryReason::HIT;
                if (impl->query_entries.insert(key).second) {
                    impl->metrics.query_bytes = CheckedAdd(
                        impl->metrics.query_bytes,
                        found->second.entry->AccountedBytes(),
                        "resident VARCHAR dictionary query bytes");
                }
                return ResidentVarcharDictionaryHandle(
                    found->second.entry);
            }
            for (auto cursor = impl->lru.rbegin();
                 cursor != impl->lru.rend(); ++cursor) {
                if (*cursor == key) {
                    continue;
                }
                auto candidate = impl->entries.find(*cursor);
                if (candidate == impl->entries.end() ||
                    candidate->second.entry.use_count() != 1) {
                    continue;
                }
                victim = std::move(candidate->second.entry);
                impl->metrics.resident_bytes -=
                    victim->AccountedBytes();
                impl->lru.erase(candidate->second.lru);
                impl->entries.erase(candidate);
                impl->metrics.evictions++;
                break;
            }
            if (!victim) {
                impl->metrics.admission_rejections++;
                impl->metrics.last_reason =
                    ResidentVarcharDictionaryReason::BUDGET_REJECTED;
                return {};
            }
        }
        victim.reset();
    }
}

ResidentVarcharDictionaryBuildLease::ResidentVarcharDictionaryBuildLease() =
    default;

ResidentVarcharDictionaryBuildLease::ResidentVarcharDictionaryBuildLease(
    shared_ptr<ResidentVarcharDictionaryRegistry> registry_p,
    ResidentVarcharDictionaryKey key_p,
    shared_ptr<ResidentVarcharDictionaryFlight> flight_p,
    ResidentCacheReservation reservation_p, bool owner_p,
    ResidentVarcharDictionaryReason reason_p)
    : registry(std::move(registry_p)), key(std::move(key_p)),
      flight(std::move(flight_p)), reservation(std::move(reservation_p)),
      owner(owner_p), reason(reason_p) {
}

ResidentVarcharDictionaryBuildLease::ResidentVarcharDictionaryBuildLease(
    ResidentVarcharDictionaryBuildLease &&other) noexcept
    : registry(std::move(other.registry)), key(std::move(other.key)),
      flight(std::move(other.flight)),
      reservation(std::move(other.reservation)), owner(other.owner),
      finished(other.finished), reason(other.reason) {
    other.owner = false;
    other.finished = true;
}

ResidentVarcharDictionaryBuildLease &
ResidentVarcharDictionaryBuildLease::operator=(
    ResidentVarcharDictionaryBuildLease &&other) noexcept {
    if (this != &other) {
        if (owner && !finished && registry) {
            registry->Abort(key, flight,
                            ResidentVarcharDictionaryReason::BUILD_FAILED);
        }
        registry = std::move(other.registry);
        key = std::move(other.key);
        flight = std::move(other.flight);
        reservation = std::move(other.reservation);
        owner = other.owner;
        finished = other.finished;
        reason = other.reason;
        other.owner = false;
        other.finished = true;
    }
    return *this;
}

ResidentVarcharDictionaryBuildLease::~ResidentVarcharDictionaryBuildLease() {
    if (owner && !finished && registry) {
        registry->Abort(key, flight,
                        ResidentVarcharDictionaryReason::BUILD_FAILED);
    }
}

bool ResidentVarcharDictionaryBuildLease::Valid() const {
    return static_cast<bool>(flight);
}

bool ResidentVarcharDictionaryBuildLease::IsOwner() const {
    return Valid() && owner;
}

idx_t ResidentVarcharDictionaryBuildLease::ReservedBytes() const {
    return reservation.Bytes();
}

ResidentVarcharDictionaryReason
ResidentVarcharDictionaryBuildLease::Reason() const {
    return reason;
}

ResidentVarcharDictionaryHandle
ResidentVarcharDictionaryBuildLease::Wait() {
    if (!flight) {
        return {};
    }
    std::unique_lock<std::mutex> guard(flight->lock);
    flight->condition.wait(guard, [&] { return flight->done; });
    reason = flight->reason;
    auto result = ResidentVarcharDictionaryHandle(flight->entry);
    guard.unlock();
    flight.reset();
    registry.reset();
    return result;
}

bool ResidentVarcharDictionaryBuildLease::Publish(
    ResidentVarcharDictionaryPublication publication) {
    if (!owner || finished || !registry) {
        return false;
    }
    auto succeeded = registry->Publish(
        key, flight, std::move(reservation), std::move(publication));
    finished = true;
    reason = succeeded ? ResidentVarcharDictionaryReason::BUILT
                       : ResidentVarcharDictionaryReason::BUILD_FAILED;
    flight.reset();
    registry.reset();
    return succeeded;
}

void ResidentVarcharDictionaryBuildLease::Abort(
    ResidentVarcharDictionaryReason reason_p) {
    if (!owner || finished || !registry) {
        return;
    }
    registry->Abort(key, flight, reason_p);
    reservation.Reset();
    finished = true;
    reason = reason_p;
    flight.reset();
    registry.reset();
}

ResidentVarcharDictionaryBuildLease
ResidentVarcharDictionaryRegistry::BeginBuild(
    const ResidentVarcharDictionaryKey &key, idx_t requested_bytes,
    idx_t current_query_live_bytes) {
    {
        std::lock_guard<std::mutex> guard(impl->lock);
        auto existing = impl->entries.find(key);
        if (existing != impl->entries.end()) {
            auto flight =
                shared_ptr<ResidentVarcharDictionaryFlight>(
                    new ResidentVarcharDictionaryFlight());
            flight->done = true;
            flight->entry = existing->second.entry;
            flight->reason = ResidentVarcharDictionaryReason::HIT;
            return ResidentVarcharDictionaryBuildLease(
                shared_from_this(), key, std::move(flight), {}, false,
                ResidentVarcharDictionaryReason::HIT);
        }
        auto pending = impl->flights.find(key);
        if (pending != impl->flights.end()) {
            return ResidentVarcharDictionaryBuildLease(
                shared_from_this(), key, pending->second, {}, false,
                ResidentVarcharDictionaryReason::DISABLED);
        }
    }

    ResidentCacheReservation reservation;
    while (!(reservation = impl->ledger->TryReserve(
                 ResidentCacheClass::VARCHAR_DICTIONARY, requested_bytes,
                 current_query_live_bytes))
                .Valid()) {
        shared_ptr<ResidentVarcharDictionaryEntry> victim;
        {
            std::lock_guard<std::mutex> guard(impl->lock);
            for (auto cursor = impl->lru.rbegin();
                 cursor != impl->lru.rend(); ++cursor) {
                auto found = impl->entries.find(*cursor);
                if (found == impl->entries.end() ||
                    found->second.entry.use_count() != 1) {
                    continue;
                }
                victim = std::move(found->second.entry);
                impl->metrics.resident_bytes -=
                    victim->AccountedBytes();
                impl->lru.erase(found->second.lru);
                impl->entries.erase(found);
                impl->metrics.evictions++;
                break;
            }
        }
        if (!victim) {
            std::lock_guard<std::mutex> guard(impl->lock);
            impl->metrics.admission_rejections++;
            impl->metrics.last_reason =
                ResidentVarcharDictionaryReason::BUDGET_REJECTED;
            return ResidentVarcharDictionaryBuildLease(
                {}, key, {}, {}, false,
                ResidentVarcharDictionaryReason::BUDGET_REJECTED);
        }
        victim.reset();
    }

    std::lock_guard<std::mutex> guard(impl->lock);
    auto existing = impl->entries.find(key);
    if (existing != impl->entries.end()) {
        reservation.Reset();
        auto flight = shared_ptr<ResidentVarcharDictionaryFlight>(
            new ResidentVarcharDictionaryFlight());
        flight->done = true;
        flight->entry = existing->second.entry;
        flight->reason = ResidentVarcharDictionaryReason::HIT;
        return ResidentVarcharDictionaryBuildLease(
            shared_from_this(), key, std::move(flight), {}, false,
            ResidentVarcharDictionaryReason::HIT);
    }
    auto pending = impl->flights.find(key);
    if (pending != impl->flights.end()) {
        reservation.Reset();
        return ResidentVarcharDictionaryBuildLease(
            shared_from_this(), key, pending->second, {}, false,
            ResidentVarcharDictionaryReason::DISABLED);
    }
    auto flight = shared_ptr<ResidentVarcharDictionaryFlight>(
        new ResidentVarcharDictionaryFlight());
    impl->flights.emplace(key, flight);
    return ResidentVarcharDictionaryBuildLease(
        shared_from_this(), key, std::move(flight), std::move(reservation),
        true, ResidentVarcharDictionaryReason::DISABLED);
}

bool ResidentVarcharDictionaryRegistry::Publish(
    const ResidentVarcharDictionaryKey &key,
    const shared_ptr<ResidentVarcharDictionaryFlight> &flight,
    ResidentCacheReservation reservation,
    ResidentVarcharDictionaryPublication publication) {
    if (!flight || !reservation.Valid() || !publication.backend ||
        !publication.program || publication.dictionary_id == 0 ||
        publication.cardinality < 0 ||
        publication.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        publication.device_index != key.device_index ||
        publication.resident_bytes == 0) {
        Abort(key, flight,
              ResidentVarcharDictionaryReason::BUILD_FAILED);
        return false;
    }
    try {
#if defined(TQEX_RESIDENT_VARCHAR_DICTIONARY_CACHE_TEST_MAIN) || \
    defined(TQEX_RESIDENT_CACHE_LEDGER_STANDALONE)
        NativeStringDictionaryDomain domain;
        domain.id = publication.dictionary_id;
        domain.cardinality = publication.cardinality;
        domain.semantics = publication.semantics;
        domain.device_index = publication.device_index;
        NativeStringDictionaryMetrics metrics;
        metrics.device_index = publication.device_index;
        metrics.current_live_payload_bytes =
            NumericCast<int64_t>(publication.resident_bytes);
        const auto backend_device_index = publication.device_index;
#else
        const auto domain = publication.backend->StringDictionaryDomainInfo(
            *publication.program);
        const auto metrics = publication.backend->StringDictionaryMetrics(
            *publication.program);
        const auto backend_device_index = publication.backend->DeviceIndex();
#endif
        if (!PublicationMatchesObservedDomain(
                publication, key, domain, metrics, backend_device_index) ||
            !reservation.Shrink(publication.resident_bytes) ||
            !reservation.Commit()) {
            Abort(key, flight,
                  ResidentVarcharDictionaryReason::BUILD_FAILED);
            return false;
        }
    } catch (...) {
        Abort(key, flight,
              ResidentVarcharDictionaryReason::BUILD_FAILED);
        throw;
    }
    auto entry = shared_ptr<ResidentVarcharDictionaryEntry>(
        new ResidentVarcharDictionaryEntry(
            key, std::move(publication), std::move(reservation)));
    {
        std::lock_guard<std::mutex> guard(impl->lock);
        auto pending = impl->flights.find(key);
        if (pending == impl->flights.end() || pending->second != flight) {
            return false;
        }
        impl->flights.erase(pending);
        impl->lru.push_front(key);
        impl->entries.emplace(
            key, Impl::Record {entry, impl->lru.begin()});
        impl->metrics.builds++;
        impl->metrics.last_reason =
            ResidentVarcharDictionaryReason::BUILT;
        impl->metrics.resident_bytes = CheckedAdd(
            impl->metrics.resident_bytes, entry->AccountedBytes(),
            "resident VARCHAR dictionary cache bytes");
        impl->metrics.peak_bytes =
            std::max(impl->metrics.peak_bytes,
                     impl->metrics.resident_bytes);
        if (impl->query_entries.insert(key).second) {
            impl->metrics.query_bytes = CheckedAdd(
                impl->metrics.query_bytes,
                entry->AccountedBytes(),
                "resident VARCHAR dictionary query bytes");
        }
    }
    {
        std::lock_guard<std::mutex> guard(flight->lock);
        flight->entry = entry;
        flight->reason = ResidentVarcharDictionaryReason::BUILT;
        flight->done = true;
    }
    flight->condition.notify_all();
    return true;
}

void ResidentVarcharDictionaryRegistry::Abort(
    const ResidentVarcharDictionaryKey &key,
    const shared_ptr<ResidentVarcharDictionaryFlight> &flight,
    ResidentVarcharDictionaryReason reason) {
    if (!flight) {
        return;
    }
    {
        std::lock_guard<std::mutex> guard(impl->lock);
        auto pending = impl->flights.find(key);
        if (pending != impl->flights.end() && pending->second == flight) {
            impl->flights.erase(pending);
        }
        impl->metrics.last_reason = reason;
        if (reason == ResidentVarcharDictionaryReason::BUDGET_REJECTED) {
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

bool ResidentVarcharDictionaryRegistry::EnsurePayloadAccounted(
    const ResidentVarcharDictionaryHandle &handle,
    int64_t current_live_payload_bytes, string &reason) {
    reason.clear();
    if (!handle.entry || current_live_payload_bytes < 0) {
        throw InvalidInputException("DICTIONARY_PAYLOAD_INVALID_OBSERVATION");
    }
    std::lock_guard<std::mutex> guard(impl->lock);
    const auto found = impl->entries.find(handle.entry->key);
    if (found == impl->entries.end()) {
        reason = "DICTIONARY_PAYLOAD_ENTRY_NOT_REGISTERED";
        return false;
    }
    if (found->second.entry.get() != handle.entry.get()) {
        throw InvalidInputException("DICTIONARY_PAYLOAD_ENTRY_MISMATCH");
    }
    auto &entry = *found->second.entry;
    const auto observed = NumericCast<idx_t>(current_live_payload_bytes);
    const auto paid = entry.AccountedBytes();
    if (observed <= paid) {
        reason = "DICTIONARY_PAYLOAD_ALREADY_ACCOUNTED";
        return true;
    }
    const auto delta = observed - paid;
    const auto next_resident = CheckedAdd(impl->metrics.resident_bytes, delta,
                                          "dictionary payload resident bytes");
    const auto queried = impl->query_entries.count(entry.key) != 0;
    const auto next_query = queried
        ? CheckedAdd(impl->metrics.query_bytes, delta, "dictionary payload query bytes")
        : impl->metrics.query_bytes;
    // Reserve vector capacity before committing ledger ownership, so publishing
    // the noexcept reservation move and high-water mark cannot allocate.
    entry.payload_growth_reservations.reserve(entry.payload_growth_reservations.size() + 1);
    auto additional = impl->ledger->TryReserve(ResidentCacheClass::VARCHAR_DICTIONARY, delta);
    if (!additional.Valid() || !additional.Commit()) {
        impl->metrics.admission_rejections++;
        impl->metrics.last_reason = ResidentVarcharDictionaryReason::BUDGET_REJECTED;
        reason = "DICTIONARY_PAYLOAD_BUDGET_REJECTED";
        return false;
    }
    entry.payload_growth_reservations.push_back(std::move(additional));
    entry.accounted_bytes.store(observed, std::memory_order_release);
    impl->metrics.resident_bytes = next_resident;
    impl->metrics.query_bytes = next_query;
    impl->metrics.peak_bytes = std::max(impl->metrics.peak_bytes, next_resident);
    reason = "DICTIONARY_PAYLOAD_ACCOUNTED";
    return true;
}

void ResidentVarcharDictionaryRegistry::RecordAdmissionUnavailable(
    ResidentVarcharDictionaryReason reason, idx_t requested_bytes) {
    std::lock_guard<std::mutex> guard(impl->lock);
    impl->metrics.columns_requested++;
    impl->metrics.misses++;
    impl->metrics.admission_rejections++;
    impl->metrics.last_reason = reason;
    impl->metrics.requested_peak_bytes =
        std::max(impl->metrics.requested_peak_bytes, requested_bytes);
}

ResidentVarcharDictionaryCacheMetrics
ResidentVarcharDictionaryRegistry::Metrics() const {
    std::lock_guard<std::mutex> guard(impl->lock);
    auto result = impl->metrics;
    const auto ledger = impl->ledger->Snapshot();
    result.requested_peak_bytes =
        std::max(result.requested_peak_bytes,
                 ledger.requested_peak_bytes);
    result.available_bytes = ledger.available_bytes;
    result.reserved_headroom_bytes =
        ledger.execution_headroom_bytes;
    return result;
}

void ResidentVarcharDictionaryRegistry::Clear() {
    std::vector<shared_ptr<ResidentVarcharDictionaryEntry>> entries;
    std::vector<shared_ptr<ResidentVarcharDictionaryFlight>> flights;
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
        impl->flights.clear();
        impl->lru.clear();
        impl->query_entries.clear();
        impl->metrics.resident_bytes = 0;
        impl->metrics.query_bytes = 0;
    }
    for (auto &flight : flights) {
        {
            std::lock_guard<std::mutex> guard(flight->lock);
            flight->reason = ResidentVarcharDictionaryReason::BUILD_FAILED;
            flight->done = true;
        }
        flight->condition.notify_all();
    }
    entries.clear();
}

} // namespace tqex
} // namespace duckdb

#ifdef TQEX_RESIDENT_VARCHAR_DICTIONARY_CACHE_TEST_MAIN
namespace {

using namespace duckdb;
using namespace duckdb::tqex;

void Require(bool condition, const char *message) {
    if (!condition) {
        std::cerr << message << std::endl;
        std::exit(1);
    }
}

ResidentVarcharDictionaryKey TestKey(idx_t snapshot, idx_t column = 0,
                                     int32_t device = 0) {
    ResidentVarcharDictionaryKey key;
    key.snapshot.catalog_oid = 1;
    key.snapshot.catalog_version = snapshot;
    key.snapshot.table_oid = 2;
    key.snapshot.table_timestamp = 3;
    key.snapshot.storage_identity = 4;
    key.physical_column_path = {column};
    key.logical_type = "VARCHAR";
    key.collation = "binary";
    key.device_index = device;
    key.backend_instance = 5;
    key.backend_library = "test";
    return key;
}

shared_ptr<NativeStringDictionaryProgram> FakeProgram(uintptr_t value) {
    return shared_ptr<NativeStringDictionaryProgram>(
        reinterpret_cast<NativeStringDictionaryProgram *>(value),
        [](NativeStringDictionaryProgram *) {});
}

shared_ptr<NativeAggregateBackend> FakeBackend(uintptr_t value) {
    // NativeAggregateBackend inherits enable_shared_from_this: constructing a
    // shared_ptr directly from a sentinel would dereference its nonexistent
    // weak_this, even with a noop deleter. Aliasing a real marker owner avoids
    // that constructor path. Tests use this pointer only as identity; the
    // TEST_MAIN publication branch must never call backend methods through it.
    auto owner = make_shared_ptr<uintptr_t>(value);
    return shared_ptr<NativeAggregateBackend>(
        owner, reinterpret_cast<NativeAggregateBackend *>(value));
}

ResidentVarcharDictionaryPublication TestPublication(idx_t bytes,
                                                      uint64_t id = 1) {
    ResidentVarcharDictionaryPublication publication;
    publication.backend = FakeBackend(id + 100);
    publication.program = FakeProgram(id);
    publication.dictionary_id = id;
    publication.cardinality = 10;
    publication.semantics = 2;
    publication.device_index = 0;
    publication.resident_bytes = bytes;
    return publication;
}

} // namespace

int main() {
    Require(ParseResidentVarcharDictionaryPolicy("OFF") ==
                ResidentVarcharDictionaryPolicy::OFF &&
                ParseResidentVarcharDictionaryPolicy("auto") ==
                    ResidentVarcharDictionaryPolicy::AUTO &&
                ParseResidentVarcharDictionaryPolicy("required") ==
                    ResidentVarcharDictionaryPolicy::REQUIRED,
            "resident dictionary policy parsing differs");
    bool required_error_stable = false;
    try {
        ThrowResidentVarcharDictionaryAdmissionUnavailable(
            ResidentVarcharDictionaryReason::BUDGET_REJECTED,
            "test admission");
    } catch (const InvalidInputException &error) {
        required_error_stable =
            std::string(error.what()).find(
                "LEX_CACHE_ADMISSION_UNAVAILABLE") != std::string::npos;
    }
    Require(required_error_stable,
            "required cache admission error is not stable");

    auto key = TestKey(1);
    Require(key == TestKey(1), "equal typed keys differ");
    Require(key != TestKey(2), "snapshot change did not change key");
    Require(key != TestKey(1, 1), "column change did not change key");
    Require(key != TestKey(1, 0, 1), "device change did not change key");

    bool null_ledger_rejected = false;
    try {
        auto invalid = shared_ptr<ResidentVarcharDictionaryRegistry>(
            new ResidentVarcharDictionaryRegistry(
                shared_ptr<ResidentCacheLedger>()));
        (void)invalid;
    } catch (const InvalidInputException &) {
        null_ledger_rejected = true;
    }
    Require(null_ledger_rejected, "null shared ledger was accepted");

    auto exact_ledger = shared_ptr<ResidentCacheLedger>(
        new ResidentCacheLedger(100, 50, 150));
    auto exact = exact_ledger->TryReserve(
        ResidentCacheClass::VARCHAR_DICTIONARY, 100);
    Require(exact.Valid(), "exact resident budget was rejected");
    Require(!exact_ledger
                 ->TryReserve(ResidentCacheClass::STAGE_SCAN, 1)
                 .Valid(),
            "resident budget plus one was admitted");
    Require(exact.Shrink(80) && exact.Commit(),
            "reservation shrink/commit failed");
    Require(exact_ledger->Snapshot().resident_bytes == 80,
            "committed resident bytes differ");
    exact.Reset();
    Require(exact_ledger->Snapshot().resident_bytes == 0,
            "reservation release leaked bytes");
    auto committed = exact_ledger->TryReserve(
        ResidentCacheClass::STAGE_SCAN, 80);
    Require(committed.Valid() && committed.Commit(),
            "external cache reservation failed");
    auto query_live = exact_ledger->TryReserveQueryLive(70);
    Require(query_live.Valid() &&
                exact_ledger->Snapshot().active_query_bytes == 70 &&
                exact_ledger->Snapshot().available_bytes == 0,
            "exact query-live budget was rejected");
    Require(!exact_ledger->TryReserveQueryLive(1).Valid(),
            "query-live budget plus one was admitted");
    query_live.Reset();
    committed.Reset();

    auto ledger = shared_ptr<ResidentCacheLedger>(
        new ResidentCacheLedger(100, 50, 150));
    auto registry = shared_ptr<ResidentVarcharDictionaryRegistry>(
        new ResidentVarcharDictionaryRegistry(ledger));
    registry->BeginQuery();
    Require(!registry->Acquire(key).Valid(), "cold acquire unexpectedly hit");
    auto owner = registry->BeginBuild(key, 60);
    Require(owner.Valid() && owner.IsOwner() && owner.ReservedBytes() == 60,
            "cold build did not own an atomic reservation");
    auto waiter = registry->BeginBuild(key, 60);
    Require(waiter.Valid() && !waiter.IsOwner(),
            "same-key build did not join single flight");
    ResidentVarcharDictionaryHandle waited;
    std::thread wait_thread([&] { waited = waiter.Wait(); });
    Require(owner.Publish(TestPublication(60)),
            "dictionary publication failed");
    wait_thread.join();
    Require(waited.Valid() && waited.DictionaryId() == 1,
            "single-flight waiter did not receive publication");
    waited = {};
    for (idx_t iteration = 0; iteration < 10; ++iteration) {
        auto hit = registry->Acquire(key);
        Require(hit.Valid() && hit.ResidentBytes() == 60,
                "warm dictionary acquire failed");
    }
    Require(registry->Metrics().resident_bytes == 60,
            "warm hits changed resident bytes");
    auto exact_query_hit = registry->Acquire(key, 90);
    Require(exact_query_hit.Valid(),
            "exact six-GiB-equivalent query admission was rejected");
    exact_query_hit = {};
    Require(!registry->Acquire(key, 91).Valid(),
            "query admission plus one pinned a resident entry");

    auto validation = TestPublication(60, 9);
    NativeStringDictionaryDomain observed_domain;
    observed_domain.id = validation.dictionary_id;
    observed_domain.cardinality = validation.cardinality;
    observed_domain.semantics = validation.semantics;
    observed_domain.device_index = validation.device_index;
    NativeStringDictionaryMetrics observed_metrics;
    observed_metrics.device_index = validation.device_index;
    observed_metrics.current_live_payload_bytes =
        NumericCast<int64_t>(validation.resident_bytes);
    Require(PublicationMatchesObservedDomain(
                validation, key, observed_domain, observed_metrics, 0),
            "exact observed dictionary domain was rejected");
    observed_domain.id++;
    Require(!PublicationMatchesObservedDomain(
                validation, key, observed_domain, observed_metrics, 0),
            "dictionary id mismatch was accepted");

    auto shared_ledger = shared_ptr<ResidentCacheLedger>(
        new ResidentCacheLedger(100, 50, 150));
    auto external_cache = shared_ledger->TryReserve(
        ResidentCacheClass::STAGE_SCAN, 80);
    Require(external_cache.Valid() && external_cache.Commit(),
            "external cache did not reserve shared ledger bytes");
    auto shared_registry = shared_ptr<ResidentVarcharDictionaryRegistry>(
        new ResidentVarcharDictionaryRegistry(shared_ledger));
    Require(!shared_registry->BeginBuild(TestKey(5), 21).Valid(),
            "dictionary registry ignored external resident cache bytes");
    external_cache.Reset();
    auto after_external_release =
        shared_registry->BeginBuild(TestKey(5), 21);
    Require(after_external_release.IsOwner(),
            "released external cache bytes remained reserved");
    auto null_program = TestPublication(21, 5);
    null_program.program.reset();
    Require(!after_external_release.Publish(std::move(null_program)),
            "null dictionary program was published");

    auto pinned = registry->Acquire(key);
    auto blocked = registry->BeginBuild(TestKey(1, 1), 50);
    Require(!blocked.Valid() &&
                blocked.Reason() ==
                    ResidentVarcharDictionaryReason::BUDGET_REJECTED,
            "active pin did not protect entry from eviction");
    pinned = {};
    auto replacement = registry->BeginBuild(TestKey(1, 1), 50);
    Require(replacement.IsOwner(), "unpinned LRU was not evicted");
    Require(replacement.Publish(TestPublication(50, 2)),
            "replacement dictionary publication failed");
    Require(registry->Metrics().evictions == 1,
            "LRU eviction counter differs");

    auto failed_owner = registry->BeginBuild(TestKey(1, 2), 40);
    Require(failed_owner.IsOwner(), "failed build did not own flight");
    auto failed_waiter = registry->BeginBuild(TestKey(1, 2), 40);
    failed_owner.Abort();
    Require(!failed_waiter.Wait().Valid() &&
                failed_waiter.Reason() ==
                    ResidentVarcharDictionaryReason::BUILD_FAILED,
            "aborted single flight was published");

    registry->Clear();
    Require(registry->Metrics().resident_bytes == 0,
            "registry clear retained resident bytes");

    // Dictionary-derived payload charges belong to the publication entry,
    // survive Clear while a handle pins it, and publish atomically once.
    auto payload_ledger = shared_ptr<ResidentCacheLedger>(new ResidentCacheLedger(100, 50, 150));
    auto payload_registry = shared_ptr<ResidentVarcharDictionaryRegistry>(
        new ResidentVarcharDictionaryRegistry(payload_ledger));
    const auto payload_key = TestKey(77);
    bool program_released_while_paid = false;
    auto payload = TestPublication(40, 77);
    payload.program = shared_ptr<NativeStringDictionaryProgram>(
        reinterpret_cast<NativeStringDictionaryProgram *>(uintptr_t(77)),
        [&](NativeStringDictionaryProgram *) {
            program_released_while_paid = payload_ledger->Snapshot().resident_bytes == 100;
        });
    auto payload_builder = payload_registry->BeginBuild(payload_key, 40);
    Require(payload_builder.Publish(std::move(payload)), "payload accounting publication failed");
    auto payload_handle = payload_registry->Acquire(payload_key);
    string payload_reason;
    Require(payload_registry->EnsurePayloadAccounted(payload_handle, 60, payload_reason) &&
                payload_handle.ResidentBytes() == 60 && payload_ledger->Snapshot().resident_bytes == 60,
            "payload increment was not owned by the dictionary entry");
    std::atomic<int> payload_successes {0};
    std::vector<std::thread> payload_threads;
    for (int index = 0; index < 8; ++index) {
        payload_threads.emplace_back([&] {
            string reason;
            if (payload_registry->EnsurePayloadAccounted(payload_handle, 80, reason)) {
                ++payload_successes;
            }
        });
    }
    for (auto &thread : payload_threads) thread.join();
    Require(payload_successes == 8 && payload_handle.ResidentBytes() == 80 &&
                payload_registry->Metrics().resident_bytes == 80 &&
                payload_registry->Metrics().query_bytes == 80 &&
                payload_ledger->Snapshot().resident_bytes == 80,
            "concurrent payload observations double charged or lost metrics");
    Require(payload_registry->EnsurePayloadAccounted(payload_handle, 60, payload_reason) &&
                payload_handle.ResidentBytes() == 80,
            "smaller payload observation refunded the safe high-water mark");
    Require(!payload_registry->EnsurePayloadAccounted(payload_handle, 101, payload_reason) &&
                payload_reason == "DICTIONARY_PAYLOAD_BUDGET_REJECTED" &&
                payload_handle.ResidentBytes() == 80 && payload_ledger->Snapshot().reserved_bytes == 0,
            "payload budget miss changed the paid high-water mark");
    auto active_payload_query = payload_ledger->TryReserveQueryLive(60);
    Require(active_payload_query.Valid() &&
                !payload_registry->EnsurePayloadAccounted(payload_handle, 100, payload_reason),
            "payload accounting bypassed shared active-query budget");
    active_payload_query.Reset();
    payload_registry->BeginQuery();
    Require(payload_registry->EnsurePayloadAccounted(payload_handle, 100, payload_reason) &&
                payload_registry->Metrics().query_bytes == 0,
            "unqueried payload increment changed current query accounting");
    auto second_payload_handle = payload_registry->Acquire(payload_key);
    Require(second_payload_handle.ResidentBytes() == 100 &&
                payload_registry->Metrics().query_bytes == 100,
            "acquire did not observe the final paid high-water mark");
    bool negative_rejected = false;
    try {
        payload_registry->EnsurePayloadAccounted(payload_handle, -1, payload_reason);
    } catch (const InvalidInputException &) {
        negative_rejected = true;
    }
    Require(negative_rejected, "negative payload observation was accepted");
    auto foreign_ledger = shared_ptr<ResidentCacheLedger>(new ResidentCacheLedger(100, 50, 150));
    auto foreign_registry = shared_ptr<ResidentVarcharDictionaryRegistry>(new ResidentVarcharDictionaryRegistry(foreign_ledger));
    auto foreign_builder = foreign_registry->BeginBuild(payload_key, 40);
    Require(foreign_builder.Publish(TestPublication(40, 77)), "foreign entry publication failed");
    auto foreign_handle = foreign_registry->Acquire(payload_key);
    bool foreign_rejected = false;
    try {
        payload_registry->EnsurePayloadAccounted(foreign_handle, 80, payload_reason);
    } catch (const InvalidInputException &) {
        foreign_rejected = true;
    }
    Require(foreign_rejected, "same-domain foreign owner was accepted for payload charging");
    payload_registry->Clear();
    Require(payload_registry->Metrics().resident_bytes == 0 &&
                payload_ledger->Snapshot().resident_bytes == 100 && payload_handle.ResidentBytes() == 100,
            "Clear released payload leases still pinned by live handles");
    Require(!payload_registry->EnsurePayloadAccounted(payload_handle, 100, payload_reason) &&
                payload_reason == "DICTIONARY_PAYLOAD_ENTRY_NOT_REGISTERED",
            "detached payload entry was unexpectedly republished");
    payload_handle = {};
    Require(payload_ledger->Snapshot().resident_bytes == 100,
            "one handle release dropped another handle's payload leases");
    second_payload_handle = {};
    Require(payload_ledger->Snapshot().resident_bytes == 0 && program_released_while_paid,
            "last payload handle leaked charges or released them before native tensors");
    return 0;
}
#endif
