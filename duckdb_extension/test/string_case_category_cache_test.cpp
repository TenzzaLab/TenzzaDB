// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/string_case_category_cache.hpp"
#include "tqex/native_aggregate_backend.hpp"

#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace duckdb;
using namespace duckdb::tqex;

namespace {
void Require(bool condition, const string &message) {
    if (!condition) throw std::runtime_error(message);
}

ResidentVarcharDictionaryHandle BuildSource(
    const shared_ptr<NativeAggregateBackend> &backend,
    const shared_ptr<ResidentVarcharDictionaryRegistry> &registry,
    bool has_empty, tqex_batch_state *&batch) {
    ResidentVarcharDictionaryKey key;
    key.snapshot.catalog_oid = 1;
    key.snapshot.catalog_version = 2;
    key.snapshot.table_oid = has_empty ? 3 : 4;
    key.snapshot.table_timestamp = 5;
    key.snapshot.storage_identity = 6;
    key.physical_column_path.push_back(0);
    key.logical_type = "VARCHAR";
    key.device_index = backend->DeviceIndex();
    key.backend_instance = backend->ModuleIdentity();
    key.backend_library = backend->Path();
    auto build_lease = registry->BeginBuild(key, 64ULL << 20);
    Require(build_lease.Valid() && build_lease.IsOwner(), "dictionary build reservation unavailable");
    vector<string> values {has_empty ? "" : "b", string("a\0b", 3), string("\xff", 1), "ignored-null"};
    vector<int64_t> offsets(1, 0), rows {0, 1, 2, 3};
    vector<uint8_t> bytes, validity {1, 1, 1, 0};
    for (const auto &value : values) {
        bytes.insert(bytes.end(), value.begin(), value.end());
        offsets.push_back(static_cast<int64_t>(bytes.size()));
    }
    batch = backend->CreateBatch(4);
    const auto row_slot = backend->AddBatchColumn(batch, rows.data(), TQEX_BATCH_SCALAR_INT64, nullptr);
    const auto string_slot = backend->AddBatchStringColumn(batch, offsets.data(), bytes.data(),
        static_cast<int64_t>(bytes.size()), validity.data(), nullptr);
    Require(string_slot == 1, "fixture string slot mismatch");
    auto program = backend->CreateStringDictionary(4, 4, static_cast<int64_t>(bytes.size()),
                                                    static_cast<int64_t>(build_lease.ReservedBytes()));
    backend->UpdateStringDictionaryFromBatch(*program, batch, row_slot, string_slot);
    backend->FinalizeStringDictionary(*program, 4);
    backend->AttachStringDictionaryToBatch(*program, batch, row_slot, string_slot, 64LL << 20);
    const auto domain = backend->StringDictionaryDomainInfo(*program);
    const auto metrics = backend->StringDictionaryMetrics(*program);
    ResidentVarcharDictionaryPublication publication;
    publication.backend = backend;
    publication.program = program;
    publication.dictionary_id = domain.id;
    publication.cardinality = domain.cardinality;
    publication.semantics = domain.semantics;
    publication.device_index = domain.device_index;
    publication.resident_bytes = static_cast<idx_t>(metrics.current_live_payload_bytes);
    Require(build_lease.Publish(std::move(publication)), "dictionary registry publication failed");
    return registry->Acquire(key);
}

void RunVariant(const shared_ptr<NativeAggregateBackend> &backend, bool has_empty) {
    auto ledger = make_shared_ptr<ResidentCacheLedger>(256ULL << 20, 128ULL << 20, 384ULL << 20);
    auto registry = make_shared_ptr<ResidentVarcharDictionaryRegistry>(ledger);
    tqex_batch_state *batch = nullptr;
    try {
        auto source = BuildSource(backend, registry, has_empty, batch);
        Require(source.Valid(), "source publication missing");
        vector<ResidentVarcharDictionaryHandle> parent_pins {source};
        const auto base_bytes = ledger->Snapshot().resident_bytes;
        Require(base_bytes == source.ResidentBytes(), "base dictionary lease mismatch");
        auto case_program = backend->CreateStringCase();
        shared_ptr<NativeStringCaseCategoryCache> cache;
        string reason;
        auto first = TryGetCachedStringCaseCategoryPayload(backend, *case_program, source,
            parent_pins, batch, 1, *ledger, cache, reason);
        Require(first && reason == "CASE_CATEGORY_BUILT", "category cache preparation failed: " + reason);
        const auto owned = has_empty ? idx_t(0) : static_cast<idx_t>(12 * source.Cardinality() + 16);
        Require(cache->OwnedBytes() == owned && ledger->Snapshot().resident_bytes == base_bytes + owned &&
            ledger->Snapshot().reserved_bytes == 0, "category retained/provisional accounting mismatch");
        Require(has_empty ? !cache->reservation.Valid() : cache->reservation.Committed(),
                "owned-zero/positive category lease mismatch");
        auto second = TryGetCachedStringCaseCategoryPayload(backend, *case_program, source,
            parent_pins, batch, 1, *ledger, cache, reason);
        Require(first.get() == second.get() && reason == "CASE_CATEGORY_HIT", "warm category payload was rebuilt");

        if (backend->DeviceIndex() >= 0) {
            NativeAggregateBackendRequirements cpu_requirements;
            cpu_requirements.string_case_dictionary_result = true;
            string cpu_error;
            auto cpu_backend = NativeAggregateBackend::Open(-1, cpu_requirements, cpu_error);
            Require(cpu_backend != nullptr, "CPU CASE fixture unavailable: " + cpu_error);
            auto cpu_case = cpu_backend->CreateStringCase();
            Require(cpu_case->DeviceIndex() == -1 && case_program->DeviceIndex() == backend->DeviceIndex(),
                    "CASE program device accessor is inconsistent");
            const auto before = ledger->Snapshot();
            const auto *cache_address = cache.get();
            shared_ptr<NativeStringCaseCategoryCache> fresh_cache;
            for (int mode = 0; mode < 2; ++mode) {
                bool rejected_device = false;
                try {
                    auto unexpected = TryGetCachedStringCaseCategoryPayload(backend, *cpu_case, source,
                        parent_pins, batch, 1, *ledger, mode == 0 ? fresh_cache : cache, reason);
                    (void)unexpected;
                } catch (const std::exception &error) {
                    rejected_device = string(error.what()).find("CASE_CATEGORY_PROGRAM_DEVICE_MISMATCH") != string::npos;
                }
                Require(rejected_device, "different-device CASE program was accepted on cache hit/miss");
                Require(!fresh_cache && cache.get() == cache_address && cache->prepared.get() == first.get(),
                        "device rejection replaced the existing category cache");
                const auto after = ledger->Snapshot();
                Require(after.resident_bytes == before.resident_bytes && after.reserved_bytes == before.reserved_bytes,
                        "device rejection changed the category ledger");
            }
            second = TryGetCachedStringCaseCategoryPayload(backend, *case_program, source,
                parent_pins, batch, 1, *ledger, cache, reason);
            Require(second.get() == first.get() && reason == "CASE_CATEGORY_HIT",
                    "matching-device hit failed after rejected CASE programs");
        }

        vector<ResidentVarcharDictionaryHandle> missing_pins;
        auto rejected = TryGetCachedStringCaseCategoryPayload(backend, *case_program, source,
            missing_pins, batch, 1, *ledger, cache, reason);
        Require(!rejected && reason == "CASE_CATEGORY_SOURCE_NOT_PINNED", "unaccounted source admitted");
        auto pressure = ledger->TryReserve(ResidentCacheClass::COLUMN_PAGE, ledger->Snapshot().available_bytes);
        Require(pressure.Valid() && pressure.Commit(), "fixture ledger pressure failed");
        shared_ptr<NativeStringCaseCategoryCache> uncached;
        rejected = TryGetCachedStringCaseCategoryPayload(backend, *case_program, source,
            parent_pins, batch, 1, *ledger, uncached, reason);
        Require(!rejected && !uncached && reason == "CASE_CATEGORY_LEASE_UNAVAILABLE", "lease rejection published a payload");
        second = TryGetCachedStringCaseCategoryPayload(backend, *case_program, source,
            parent_pins, batch, 1, *ledger, cache, reason);
        Require(second.get() == first.get() && reason == "CASE_CATEGORY_HIT", "cache hit reserved new memory");
        pressure.Reset();

        weak_ptr<NativeStringCaseCategoryCache> retained = cache;
        const auto info = first->Info();
        cache.reset();
        second.reset();
        parent_pins.clear();
        source = ResidentVarcharDictionaryHandle();
        registry->Clear();
        Require(!retained.expired() && ledger->Snapshot().resident_bytes == base_bytes + owned,
                "alias result outlived category/base ledger ownership");
        backend->DestroyBatch(batch);
        batch = nullptr;
        vector<int32_t> codes;
        for (int64_t i = 0; i < info.derived_cardinality; ++i) codes.push_back(static_cast<int32_t>(i));
        const auto selected = backend->ExportStringCaseDictionarySelected(*first, codes, {}, 1024);
        vector<string> expected {"", string("a\0b", 3)};
        if (!has_empty) expected.push_back("b");
        expected.push_back(string("\xff", 1));
        Require(selected.validity.size() == expected.size(), "cached category cardinality changed");
        for (size_t i = 0; i < expected.size(); ++i) {
            const auto length = selected.offsets[i + 1] - selected.offsets[i];
            const auto actual = length == 0 ? string() : string(
                reinterpret_cast<const char *>(selected.bytes.data()) + selected.offsets[i], static_cast<size_t>(length));
            Require(selected.validity[i] == 1 && actual == expected[i], "cached category bytes/empty changed");
        }
        first.reset();
        Require(retained.expired() && ledger->Snapshot().resident_bytes == 0 &&
            ledger->Snapshot().reserved_bytes == 0, "category/base leases leaked after final alias release");
    } catch (...) {
        if (batch) backend->DestroyBatch(batch);
        throw;
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        const int32_t device = argc > 1 && std::strcmp(argv[1], "cuda") == 0 ? 0 : -1;
        NativeAggregateBackendRequirements requirements;
        requirements.string_case_dictionary_result = true;
        string error;
        auto backend = NativeAggregateBackend::Open(device, requirements, error);
        Require(backend != nullptr, "backend unavailable: " + error);
        RunVariant(backend, false);
        RunVariant(backend, true);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
