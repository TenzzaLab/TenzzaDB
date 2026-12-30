// SPDX-License-Identifier: Apache-2.0
// Optional lease for immutable, physical 16-byte columns. Included only from
// primitives_core.hip. Narrow codecs and their storage references are separate.
#pragma once

#include "tenzza_primitives_api.h"
#include "storage/column_store_internal.hpp"

namespace tenzza::storage::internal {

struct GpuFlatBase128 {
    uint64_t open_id = 0;
    void *data = nullptr;
    const uint64_t *valid_bits = nullptr;

    ~GpuFlatBase128() {
        if (data) (void)hipFree(data);
    }
};

namespace {

using WideOwner = std::shared_ptr<GpuColEntry>;

inline bool BindWideLease(const WideOwner &entry, uint64_t open_id, TenzzaBase128Lease &out) {
    if (!entry || entry->layout != TENZZA_COL_FIXED_128 || !entry->flat128 ||
        entry->flat128->open_id != open_id) return false;
    out.owner = new WideOwner(entry);
    out.release = [](void *owner) { delete static_cast<WideOwner *>(owner); };
    out.values = entry->flat128->data;
    out.valid_bits = entry->flat128->valid_bits;
    return true;
}

// Avoid displacing compressed references obtained earlier in this scan.
// Only existing headroom in the ordinary, unified store budget is available.
inline bool FitsWideLocked(GpuStoreManager &store, size_t bytes) {
    const size_t limit = store.Budget();
    return bytes <= limit && store.used_bytes <= limit - bytes;
}

inline int32_t AcquireWide(const TenzzaColKey &key, uint64_t open_id, TenzzaFillBase128Fn fill,
                           void *context, TenzzaBase128Lease &out) {
    auto &store = Store();
    if (BindWideLease(store.Find(key), open_id, out)) return TENZZA_PRIM_OK;
    if (!fill) return 1;
    const size_t values = static_cast<size_t>(key.row_count) * sizeof(TenzzaI128);
    const size_t mask = static_cast<size_t>((key.row_count + 63u) / 64u) * sizeof(uint64_t);
    const size_t bytes = Align256(values + mask);
    ColUploadFlightGuard flight(key);
    const bool leader = flight.Begin() == UploadClaim::kLeader;
    // A follower can race an eviction. Never build without owning a flight.
    if (BindWideLease(store.Find(key), open_id, out)) {
        if (leader) flight.MarkSuccess();
        return TENZZA_PRIM_OK;
    }
    if (!leader) return 1;

    WideOwner stale;
    {
        tenzza::runtime::lock_order::ScopedLockLevel order(tenzza::runtime::lock_order::kStoreMu);
        std::unique_lock<std::shared_mutex> lk(store.mu);
        const auto it = store.cols.find(key);
        if (it != store.cols.end()) {
            // The storage pointer can be reused after the database was closed.
            if (!it->second->flat128 || it->second->flat128->open_id == open_id) return 1;
            stale = std::move(it->second);
            store.cols.erase(it);
            store.used_bytes -= stale->vram_bytes;
            ++store.eviction_count;
        }
        if (flight.flight->invalidated || !FitsWideLocked(store, bytes)) return 1;
        flight.flight->wide_open = open_id;
    }
    stale.reset();

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = TENZZA_COL_FIXED_128;
    entry->vram_bytes = bytes;
    entry->flat128 = std::make_shared<GpuFlatBase128>();
    auto &raw = *entry->flat128;
    raw.open_id = open_id;
    if (hipMalloc(&raw.data, bytes) != hipSuccess || raw.data == nullptr) {
        (void)hipGetLastError();
        raw.data = nullptr;
        DrainAllIdleScratchPools(0);
        if (hipMalloc(&raw.data, bytes) != hipSuccess || raw.data == nullptr) {
            (void)hipGetLastError();
            raw.data = nullptr;
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
    }
    auto *valid = reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(raw.data) + values);
    uint8_t has_nulls = 0u;
    const int32_t filled = fill(context, raw.data, valid, &has_nulls);
    // Small copies can return after recording their staging event. Publish
    // only after completion and also drain on cancellation before releasing.
    if (hipStreamSynchronize(nullptr) != hipSuccess) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    if (filled != TENZZA_PRIM_OK) return filled;
    raw.valid_bits = has_nulls ? valid : nullptr;

    {
        tenzza::runtime::lock_order::ScopedLockLevel order(tenzza::runtime::lock_order::kStoreMu);
        std::unique_lock<std::shared_mutex> lk(store.mu);
        // Admission is atomic with concurrent column uploads. On a race the
        // completed buffer remains private to this query via its lease.
        if (!flight.flight->invalidated && FitsWideLocked(store, bytes) &&
            store.cols.emplace(key, entry).second) {
            entry->last_use.store(store.NextTick(), std::memory_order_relaxed);
            store.used_bytes += bytes;
            store.last_col_layout = TENZZA_COL_FIXED_128;
            flight.MarkSuccess();
        }
    }
    return BindWideLease(entry, open_id, out) ? TENZZA_PRIM_OK : TENZZA_PRIM_ERR_INVALID_ARG;
}

} // namespace
} // namespace tenzza::storage::internal

extern "C" TENZZA_INTERNAL_EXPORT void tenzza_base128_retire(uint64_t open_id) {
    if (!open_id) return;
    using namespace tenzza::storage::internal;
    std::vector<WideOwner> retired;
    try {
        auto &store = Store();
        tenzza::runtime::lock_order::ScopedLockLevel order(tenzza::runtime::lock_order::kStoreMu);
        std::unique_lock<std::shared_mutex> lk(store.mu);
        for (auto &flight : store.in_flight_) {
            if (flight.second->wide_open == open_id) flight.second->invalidated = true;
        }
        for (auto it = store.cols.begin(); it != store.cols.end();) {
            const auto &raw = it->second->flat128;
            if (!raw || raw->open_id != open_id) {
                ++it;
                continue;
            }
            retired.push_back(std::move(it->second));
            store.used_bytes -= retired.back()->vram_bytes;
            ++store.eviction_count;
            it = store.cols.erase(it);
        }
    } catch (...) {
        // On host allocation failure the remaining old entries stay under
        // the ordinary LRU and cannot match a new database lifetime.
    }
    // The last reference can release device memory only after the lock.
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_base128_acquire(
    uint64_t table_hash, uint64_t row_count, uint32_t col_idx, uint64_t open_id,
    int32_t device_id, TenzzaFillBase128Fn fill, void *context, TenzzaBase128Lease *out) {
    if (!out) return TENZZA_PRIM_ERR_INVALID_ARG;
    *out = {};
    if (device_id != 0 || !open_id || !row_count || row_count > (1ULL << 30) ||
        col_idx == UINT32_MAX) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (row_count > (std::numeric_limits<size_t>::max() - 256u) / 17u)
        return TENZZA_PRIM_ERR_OVERFLOW;
    try {
        const int32_t status = tenzza::runtime::prim_core::ValidateDeviceFast(device_id, true);
        if (status != TENZZA_PRIM_OK) return status;
        const TenzzaColKey key{table_hash, row_count, col_idx, 0u};
        return tenzza::storage::internal::AcquireWide(key, open_id, fill, context, *out);
    } catch (...) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
}
