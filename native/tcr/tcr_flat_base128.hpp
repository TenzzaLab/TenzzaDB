// SPDX-License-Identifier: Apache-2.0
// Optional lease for immutable, physical 16-byte columns. Included only from
// tcr_primitives_core.hip. Narrow codecs and their storage references are separate.
#pragma once

#include "include/tqex_tcr_primitives_c_api.h"
#include "src/tqex_gpu_column_store_internal.hpp"

namespace tqex_gpu_store_internal {

struct GpuFlatBase128 {
    uint64_t open_id = 0;
    void *data = nullptr;
    const uint64_t *valid_bits = nullptr;

    ~GpuFlatBase128() {
        if (data) (void)tqex_tcr_device_free_v1(data, 0);
    }
};

namespace {

using WideOwner = std::shared_ptr<GpuColEntry>;

inline bool BindWideLease(const WideOwner &entry, uint64_t open_id, TqexTcrBase128Lease &out) {
    if (!entry || entry->layout != COL_FIXED_128 || !entry->flat128 ||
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

inline int32_t AcquireWide(const ColKey &key, uint64_t open_id, TqexTcrFillBase128Fn fill,
                           void *context, TqexTcrBase128Lease &out) {
    auto &store = Store();
    if (BindWideLease(store.Find(key), open_id, out)) return TQEX_TCR_OK;
    if (!fill) return 1;
    const size_t values = static_cast<size_t>(key.row_count) * sizeof(TqexTcrI128);
    const size_t mask = static_cast<size_t>((key.row_count + 63u) / 64u) * sizeof(uint64_t);
    const size_t bytes = Align256(values + mask);
    ColUploadFlightGuard flight(key);
    const bool leader = flight.Begin() == UploadClaim::kLeader;
    // A follower can race an eviction. Never build without owning a flight.
    if (BindWideLease(store.Find(key), open_id, out)) {
        if (leader) flight.MarkSuccess();
        return TQEX_TCR_OK;
    }
    if (!leader) return 1;

    WideOwner stale;
    {
        tqex_lock_order::ScopedLockLevel order(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(store.mu);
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
    entry->layout = COL_FIXED_128;
    entry->vram_bytes = bytes;
    entry->flat128 = std::make_shared<GpuFlatBase128>();
    auto &raw = *entry->flat128;
    raw.open_id = open_id;
    const int32_t allocated = tqex_tcr_device_alloc_v1(bytes, &raw.data, 0);
    if (allocated != TQEX_TCR_OK) return allocated;
    auto *valid = reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(raw.data) + values);
    uint8_t has_nulls = 0u;
    const int32_t filled = fill(context, raw.data, valid, &has_nulls);
    // Small copies can return after recording their staging event. Publish
    // only after completion and also drain on cancellation before releasing.
    if (hipStreamSynchronize(nullptr) != hipSuccess) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    if (filled != TQEX_TCR_OK) return filled;
    raw.valid_bits = has_nulls ? valid : nullptr;

    {
        tqex_lock_order::ScopedLockLevel order(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(store.mu);
        // Admission is atomic with concurrent column uploads. On a race the
        // completed buffer remains private to this query via its lease.
        if (!flight.flight->invalidated && FitsWideLocked(store, bytes) &&
            store.cols.emplace(key, entry).second) {
            entry->last_use = ++store.tick;
            store.used_bytes += bytes;
            store.last_col_layout = COL_FIXED_128;
            flight.MarkSuccess();
        }
    }
    return BindWideLease(entry, open_id, out) ? TQEX_TCR_OK : TQEX_TCR_ERR_INVALID_ARG;
}

} // namespace
} // namespace tqex_gpu_store_internal

extern "C" TQEX_TCR_INTERNAL_EXPORT void tqex_tcr_retire_base128_v1(uint64_t open_id) {
    if (!open_id) return;
    using namespace tqex_gpu_store_internal;
    std::vector<WideOwner> retired;
    try {
        auto &store = Store();
        tqex_lock_order::ScopedLockLevel order(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(store.mu);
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

extern "C" TQEX_TCR_INTERNAL_EXPORT int32_t tqex_tcr_acquire_base128_v1(
    uint64_t table_hash, uint64_t row_count, uint32_t col_idx, uint64_t open_id,
    int32_t device_id, TqexTcrFillBase128Fn fill, void *context, TqexTcrBase128Lease *out) {
    if (!out) return TQEX_TCR_ERR_INVALID_ARG;
    *out = {};
    if (device_id != 0 || !open_id || !row_count || row_count > (1ULL << 30) ||
        col_idx == UINT32_MAX) return TQEX_TCR_ERR_INVALID_ARG;
    if (row_count > (std::numeric_limits<size_t>::max() - 256u) / 17u)
        return TQEX_TCR_ERR_OVERFLOW;
    try {
        const int32_t status = tqex_tcr_core::ValidateDeviceFast(device_id, true);
        if (status != TQEX_TCR_OK) return status;
        const tqex_gpu_store::ColKey key{table_hash, row_count, col_idx, 0u};
        return tqex_gpu_store_internal::AcquireWide(key, open_id, fill, context, *out);
    } catch (...) {
        return TQEX_TCR_ERR_DEVICE_ALLOC;
    }
}
