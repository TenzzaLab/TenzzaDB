// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/string_case_category_cache.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "duckdb/common/numeric_utils.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace duckdb {
namespace tqex {
namespace {
constexpr int64_t MAX_CATEGORY_PAYLOAD = 64LL << 20;

bool SameSource(const ResidentVarcharDictionaryHandle &a, const ResidentVarcharDictionaryHandle &b) {
    return a.Valid() && b.Valid() && a.Key() == b.Key() &&
        a.Program().get() == b.Program().get() && a.DictionaryId() == b.DictionaryId() &&
        a.Cardinality() == b.Cardinality() && a.Semantics() == b.Semantics() &&
        a.DeviceIndex() == b.DeviceIndex() &&
        a.Backend()->ModuleIdentity() == b.Backend()->ModuleIdentity();
}

bool ValidPayload(const NativeStringCaseDictionaryResult &prepared,
                  const ResidentVarcharDictionaryHandle &source) {
    const auto &info = prepared.Info();
    const auto cardinality = source.Cardinality();
    const auto bytes = static_cast<__int128>(cardinality + 2) * 8 +
                       static_cast<__int128>(cardinality) * 4;
    return info.source_domain.id == source.DictionaryId() &&
        info.source_domain.cardinality == cardinality && info.source_domain.semantics == source.Semantics() &&
        info.source_domain.device_index == source.DeviceIndex() &&
        info.constant_dictionary_code == 0 && info.derived_semantics == source.Semantics() &&
        info.lineage_version == TQEX_STRING_CASE_DICTIONARY_LINEAGE_VERSION &&
        info.derived_domain_id != 0 && info.derived_cardinality > 0 &&
        info.derived_string_bytes >= 0 &&
        (info.reused_source_domain
            ? info.derived_domain_id == source.DictionaryId() && info.derived_cardinality == cardinality &&
              info.resident_payload_bytes == 0
            : info.derived_domain_id != source.DictionaryId() && info.derived_cardinality == cardinality + 1 &&
              info.resident_payload_bytes > 0 && static_cast<__int128>(info.resident_payload_bytes) == bytes);
}

shared_ptr<NativeStringCaseDictionaryResult> Alias(const shared_ptr<NativeStringCaseCategoryCache> &cache) {
    return shared_ptr<NativeStringCaseDictionaryResult>(cache, cache->prepared.get());
}
} // namespace

idx_t NativeStringCaseCategoryCache::OwnedBytes() const {
    return prepared ? NumericCast<idx_t>(prepared->Info().resident_payload_bytes) : 0;
}

shared_ptr<NativeStringCaseDictionaryResult> TryGetCachedStringCaseCategoryPayload(
    const shared_ptr<NativeAggregateBackend> &backend, const NativeStringCaseProgram &case_program,
    const ResidentVarcharDictionaryHandle &source_handle,
    const vector<ResidentVarcharDictionaryHandle> &parent_pins,
    const tqex_batch_state *batch, int32_t source_slot,
    ResidentCacheLedger &ledger, shared_ptr<NativeStringCaseCategoryCache> &cache, string &reason) {
    reason.clear();
    if (!backend || !backend->SupportsStringCaseDictionaryResult()) {
        reason = "CASE_CATEGORY_CAPABILITY_UNAVAILABLE";
        return nullptr;
    }
    // Category metadata does not depend on the WHEN predicate, but it still
    // belongs to the CASE program's device. Enforce the original preparation
    // precondition before either a hit or a miss can return a payload.
    if (case_program.DeviceIndex() != backend->DeviceIndex())
        throw InvalidInputException("CASE_CATEGORY_PROGRAM_DEVICE_MISMATCH");
    if (!batch || source_slot < 0 || !source_handle.Valid() ||
        source_handle.DictionaryId() == 0 || source_handle.Cardinality() < 0 ||
        source_handle.Cardinality() > std::numeric_limits<int32_t>::max() ||
        source_handle.Semantics() != TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        source_handle.DeviceIndex() != backend->DeviceIndex() ||
        source_handle.Backend()->ModuleIdentity() != backend->ModuleIdentity()) {
        reason = "CASE_CATEGORY_SOURCE_UNAVAILABLE";
        return nullptr;
    }
    const auto pinned = std::find_if(parent_pins.begin(), parent_pins.end(),
        [&](const ResidentVarcharDictionaryHandle &candidate) { return SameSource(candidate, source_handle); });
    if (pinned == parent_pins.end()) {
        reason = "CASE_CATEGORY_SOURCE_NOT_PINNED";
        return nullptr;
    }
    string signature = "case-category:empty:0:lineage=" +
        std::to_string(TQEX_STRING_CASE_DICTIONARY_LINEAGE_VERSION);
    signature += ":backend=" + std::to_string(reinterpret_cast<uintptr_t>(backend.get()));
    signature += ":module=" + std::to_string(backend->ModuleIdentity());
    signature += ":device=" + std::to_string(backend->DeviceIndex());
    signature += ":source_program=" + std::to_string(reinterpret_cast<uintptr_t>(source_handle.Program().get()));
    signature += ":domain=" + std::to_string(source_handle.DictionaryId()) +
                 ":" + std::to_string(source_handle.Cardinality()) + ":" + std::to_string(source_handle.Semantics());
    signature += ":source_slot=" + std::to_string(source_slot);
    // The complete snapshot/column/type/collation/module key participates via
    // SameSource, not a lossy textual concatenation of its string components.
    if (cache && cache->signature == signature && SameSource(cache->source_handle, source_handle)) {
        if (!cache->prepared || !ValidPayload(*cache->prepared, source_handle))
            throw InternalException("CASE_CATEGORY_INVALID_CACHED_PAYLOAD");
        const auto owned = cache->OwnedBytes();
        if ((owned == 0 && cache->reservation.Valid()) ||
            (owned > 0 && (!cache->reservation.Committed() || cache->reservation.Bytes() != owned)))
            throw InternalException("CASE_CATEGORY_INVALID_CACHED_LEASE");
        reason = "CASE_CATEGORY_HIT";
        return Alias(cache);
    }
    // Worst case is a new empty category: K+2 INT64 offsets and K INT32
    // remap entries. Base bytes are aliases held by the registry handle.
    const auto maximum = static_cast<__int128>(source_handle.Cardinality() + 2) * 8 +
                         static_cast<__int128>(source_handle.Cardinality()) * 4;
    const auto retained_limit = static_cast<int64_t>(std::min<__int128>(maximum, MAX_CATEGORY_PAYLOAD));
    // Native prepare first materializes cat({zeros(1), offsets}), then
    // arange(K).add(1). Its two non-overlapping extra live tensors are 8 bytes
    // and 4*K bytes respectively. Reserve the peak as well as retained output.
    // If maximum exceeds retained_limit, native rejects before either tensor
    // construction; this estimate remains conservative for source-domain reuse.
    const auto temporary_bytes = std::max<__int128>(8, static_cast<__int128>(source_handle.Cardinality()) * 4);
    const auto requested = static_cast<int64_t>(static_cast<__int128>(retained_limit) + temporary_bytes);
    auto lease = ledger.TryReserve(ResidentCacheClass::VARCHAR_DICTIONARY, NumericCast<idx_t>(requested));
    if (!lease.Valid()) {
        reason = "CASE_CATEGORY_LEASE_UNAVAILABLE";
        return nullptr;
    }
    // Source/domain validation remains native. Do not turn real errors into
    // successful cache misses. Locals release payload before its provisional
    // lease if preparation/metadata/publication throws.
    auto prepared = backend->PrepareStringCaseDictionaryResult(
        case_program, source_handle.Program(), batch, source_slot, "", retained_limit);
    if (!prepared || !ValidPayload(*prepared, source_handle))
        throw ExecutorException("CASE_CATEGORY_INVALID_PREPARED_PAYLOAD");
    const auto owned = prepared->Info().resident_payload_bytes;
    if (owned > retained_limit) throw ExecutorException("CASE_CATEGORY_RESERVATION_EXCEEDED");
    if (owned == 0) {
        // Shrink(0) and TryReserve(0) are invalid ledger operations. A reused
        // category domain owns no new tensor payload and needs no new lease.
        lease.Reset();
    } else if (!lease.Shrink(NumericCast<idx_t>(owned)) || !lease.Commit()) {
        reason = "CASE_CATEGORY_LEASE_COMMIT_FAILED";
        return nullptr;
    }
    auto next = make_shared_ptr<NativeStringCaseCategoryCache>();
    next->signature = std::move(signature);
    next->source_handle = source_handle;
    next->reservation = std::move(lease);
    next->prepared = std::move(prepared);
    cache = std::move(next);
    reason = "CASE_CATEGORY_BUILT";
    return Alias(cache);
}
} // namespace tqex
} // namespace duckdb
