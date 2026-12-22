#include "metal_memory.hpp"
#include "metal_context.hpp"
#include "../include/tenzza_primitives_api.h"
#include <algorithm>
#include <bit>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

namespace {
using Buffer = id<MTLBuffer>;
using Clock = std::chrono::steady_clock;
constexpr int32_t invalid = TENZZA_PRIM_ERR_INVALID_ARG;
constexpr int32_t oom = TENZZA_PRIM_ERR_DEVICE_ALLOC;
constexpr int32_t aborted = TENZZA_PRIM_ERR_CANCELLED;
std::atomic<uint64_t> sequence{1};

struct Block {
    Buffer buffer;
    uint64_t bytes, query;
    int32_t pool;
    void *average = nullptr;
};

struct MetalBufferRegistry {
    std::map<uintptr_t, Block> active;

    Buffer lookup(const void *ptr, size_t &offset, size_t length) const {
        offset = 0;
        auto address = reinterpret_cast<uintptr_t>(ptr);
        auto iter = active.upper_bound(address);
        if (iter == active.begin()) return nil;
        --iter;
        auto delta = address - iter->first;
        const auto &block = iter->second;
        if (delta >= block.bytes || length > block.bytes - delta) return nil;
        offset = delta;
        return block.buffer;
    }
};

std::atomic<bool> residencyDirty{false};
std::mutex residencyMutex;

API_AVAILABLE(macos(26.0))
id<MTLResidencySet> globalResidencySet() {
    static id<MTLResidencySet> set = []() -> id<MTLResidencySet> {
        auto dev = m8::device();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyMetal4]) return nil;
        auto desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = 512;
        NSError *error = nil;
        auto created = [dev newResidencySetWithDescriptor:desc error:&error];
        if (created) {
            [created commit];
            [created requestResidency];
        }
        return created;
    }();
    return set;
}

void residencyAddLocked(Buffer buf) {
    if (!buf) return;
    if (@available(macOS 26.0, *)) {
        if (auto set = globalResidencySet()) {
            std::lock_guard rlock(residencyMutex);
            [set addAllocation:buf];
            residencyDirty.store(true, std::memory_order_release);
        }
    }
}

void residencyRemoveLocked(Buffer buf) {
    if (!buf) return;
    if (@available(macOS 26.0, *)) {
        if (auto set = globalResidencySet()) {
            std::lock_guard rlock(residencyMutex);
            [set removeAllocation:buf];
            residencyDirty.store(true, std::memory_order_release);
        }
    }
}

struct Query { uint64_t quota, live; };
struct MetalMemoryArbitrator : MetalBufferRegistry {
    std::mutex mutex;
    TenzzaMemoryArbitratorStats stats{};
    uint64_t live = 0, peak = 0, committed = 0, limit = 0;
    std::map<uint64_t, Query> queries;
    std::multimap<uint64_t, Buffer> idle;
    std::map<uint64_t, Buffer> spills;

    uint64_t budget() const {
        auto dev = m8::device();
        auto total = [dev recommendedMaxWorkingSetSize];
        return limit ? std::min<uint64_t>(limit, total) : total;
    }

    uint64_t &counter(int32_t pool) {
        if (pool == TENZZA_MEM_POOL_STORE) return stats.store_live_bytes;
        if (pool == TENZZA_MEM_POOL_SCRATCH) return stats.scratch_live_bytes;
        return stats.query_live_bytes;
    }

    uint64_t trim(uint64_t keep) {
        auto &cached = stats.query_pool_cached_bytes;
        auto before = cached;
        while (cached > keep && !idle.empty()) {
            auto iter = std::prev(idle.end());
            residencyRemoveLocked(iter->second);
            cached -= iter->first;
            idle.erase(iter);
        }
        if (before != cached) ++stats.reclaim_tier1_count;
        return before - cached;
    }
};
MetalMemoryArbitrator memory;
std::mutex evictorMutex;
std::vector<m8::StoreEvictFn> storeEvictors;

uint64_t invokeStoreEvictors(uint64_t bytesNeeded) {
    std::vector<m8::StoreEvictFn> cbs;
    {
        std::lock_guard lock(evictorMutex);
        cbs = storeEvictors;
    }
    uint64_t totalFreed = 0;
    for (auto fn : cbs) {
        if (!fn) continue;
        uint64_t rem = bytesNeeded > totalFreed ? (bytesNeeded - totalFreed) : 0;
        if (!rem) break;
        totalFreed += fn(rem);
    }
    return totalFreed;
}

Buffer checked(const void *ptr, size_t bytes) {
    std::lock_guard lock(memory.mutex);
    size_t offset;
    return memory.lookup(ptr, offset, bytes);
}
}

void *m8::exchangeAverage(const void *owner, void *state) {
    std::lock_guard lock(memory.mutex);
    auto iter = memory.active.find(reinterpret_cast<uintptr_t>(owner));
    if (iter == memory.active.end()) return state;
    auto previous = iter->second.average;
    iter->second.average = state;
    return previous;
}

id<MTLBuffer> m8::resolve(const void *ptr, size_t &offset) {
    std::lock_guard lock(memory.mutex);
    return memory.lookup(ptr, offset, 1);
}

bool m8::resolveSpan(const void *ptr, size_t bytes, uint64_t &gpuAddress) {
    gpuAddress = 0;
    if (!bytes) return true;
    if (!ptr) return false;
    std::lock_guard lock(memory.mutex);
    size_t offset = 0;
    auto buf = memory.lookup(ptr, offset, bytes);
    if (!buf) return false;
    gpuAddress = buf.gpuAddress + offset;
    return true;
}

API_AVAILABLE(macos(26.0))
id<MTLResidencySet> m8::residencySet() {
    return globalResidencySet();
}

void m8::registerAllocation(id<MTLBuffer> buffer) {
    residencyAddLocked(buffer);
}

void m8::unregisterAllocation(id<MTLBuffer> buffer) {
    residencyRemoveLocked(buffer);
}

void m8::registerStoreEvictor(StoreEvictFn fn) {
    if (!fn) return;
    std::lock_guard lock(evictorMutex);
    storeEvictors.push_back(fn);
}

void m8::commitResidencyIfNeeded() {
    if (!residencyDirty.load(std::memory_order_acquire)) return;
    if (@available(macOS 26.0, *)) {
        if (auto set = globalResidencySet()) {
            std::lock_guard rlock(residencyMutex);
            if (residencyDirty.load(std::memory_order_relaxed)) {
                [set commit];
                residencyDirty.store(false, std::memory_order_release);
            }
        }
    }
}

extern "C" {
int32_t tenzza_mem_begin_query(int32_t dev, uint64_t quota, uint64_t *out) try {
    if (dev || !out) return invalid;
    std::lock_guard lock(memory.mutex);
    auto key = sequence++;
    memory.queries.emplace(key, Query{quota, 0});
    *out = key;
    return 0;
} catch (...) { return oom; }

int32_t tenzza_mem_end_query(uint64_t query) {
    std::lock_guard lock(memory.mutex);
    return memory.queries.erase(query) ? 0 : invalid;
}

int32_t tenzza_mem_alloc_for_query(uint64_t query, uint64_t bytes, int32_t pool,
                                   void **out, int32_t dev) try {
    if (!out) return invalid;
    *out = nullptr;
    if (dev || pool < 0 || pool > TENZZA_MEM_POOL_SCRATCH) return invalid;
    if (!bytes) return 0;
    auto gpu = m8::device();
    if (!gpu || bytes > gpu.maxBufferLength || bytes > UINT64_MAX - 255) return oom;
    uint64_t minCap = (bytes + 255) & ~uint64_t(255);
    std::unique_lock lock(memory.mutex);
    auto lease = memory.queries.find(query);
    if (query && lease == memory.queries.end()) return invalid;
    auto budget = memory.budget();
    if (minCap > budget) return oom;
    if (memory.committed > budget - minCap) {
        memory.trim(0);
    }
    if (memory.committed > budget - minCap) {
        uint64_t deficit = (memory.committed - (budget - minCap)) + (64ULL << 20);
        lock.unlock();
        if (m8::hasPendingWork()) m8::flush();
        invokeStoreEvictors(deficit);
        lock.lock();
        memory.trim(0);
        lease = memory.queries.find(query);
        if (query && lease == memory.queries.end()) return invalid;
        if (memory.committed > budget - minCap) return oom;
    }
    auto &stats = memory.stats;
    auto maxReuse = std::max<uint64_t>(minCap * 2, minCap + 65536);
    auto iter = memory.idle.lower_bound(minCap);
    uint64_t capacity = minCap;
    Buffer buffer = nil;
    if (iter != memory.idle.end() && iter->first <= maxReuse && iter->first <= budget - memory.committed) {
        capacity = iter->first;
        buffer = iter->second;
        memory.idle.erase(iter);
        stats.query_pool_cached_bytes -= capacity;
        ++stats.slab_reuse_count;
    } else {
        uint64_t rounded = minCap <= 4096 ? 4096 : (minCap <= (4ULL << 20) ? std::bit_ceil(minCap) : minCap);
        bool quotaTight = query && lease->second.quota && lease->second.live + bytes > lease->second.quota;
        if (!quotaTight && rounded <= budget / 16 && rounded <= budget - memory.committed) capacity = rounded;
        auto room = budget - capacity - memory.committed;
        if (quotaTight) room = 0;
        memory.trim(room);
        buffer = [gpu newBufferWithLength:capacity options:MTLResourceStorageModeShared];
        if (!buffer) return oom;
        residencyAddLocked(buffer);
        ++stats.driver_alloc_count;
    }
    void *ptr = buffer.contents;
    if (!ptr) return oom;
    memory.active.emplace(reinterpret_cast<uintptr_t>(ptr), Block{buffer, bytes, query, pool});
    if (query) lease->second.live += bytes;
    memory.committed += capacity;
    memory.live += bytes;
    memory.peak = std::max(memory.live, memory.peak);
    memory.counter(pool) += bytes;
    stats.query_peak_bytes = std::max(stats.query_peak_bytes, stats.query_live_bytes);
    *out = ptr;
    return 0;
} catch (...) { return oom; }

int32_t tenzza_mem_free_for_query(uint64_t query, void *ptr, int32_t dev) {
    if (!ptr) return 0;
    if (m8::hasPendingWork()) m8::flush();
    std::unique_lock lock(memory.mutex);
    auto iter = memory.active.find(reinterpret_cast<uintptr_t>(ptr));
    if (dev || iter == memory.active.end()) return invalid;
    auto block = iter->second;
    if (query && block.query != query) return invalid;
    auto lease = memory.queries.find(block.query);
    if (lease != memory.queries.end()) lease->second.live -= block.bytes;
    memory.active.erase(iter);
    memory.live -= block.bytes;
    memory.counter(block.pool) -= block.bytes;
    auto capacity = block.buffer.length;
    memory.committed -= capacity;
    try {
        memory.idle.emplace(capacity, block.buffer);
        memory.stats.query_pool_cached_bytes += capacity;
        memory.trim(memory.budget() / 4);
    } catch (...) {}
    lock.unlock();
    return block.average ? tenzza_mem_free_for_query(0, block.average, dev) : 0;
}

}
namespace m8 {
int32_t allocStore(size_t bytes, void **out) {
    if (!out) return invalid;
    *out = nullptr;
    if (!bytes) return 0;
    uint64_t minCap = (uint64_t(bytes) + 255ull) & ~255ull;
    uint64_t deficit = 0;
    {
        std::lock_guard lock(memory.mutex);
        uint64_t budget = memory.budget();
        uint64_t storeCap = (budget / 100ull) * 55ull;
        if (memory.stats.store_live_bytes + minCap > storeCap) {
            uint64_t over = (memory.stats.store_live_bytes + minCap) - storeCap;
            deficit = over + (128ull << 20);
        }
    }
    if (deficit) {
        if (m8::hasPendingWork()) m8::flush();
        invokeStoreEvictors(deficit);
    }
    return tenzza_mem_alloc_for_query(0, bytes, TENZZA_MEM_POOL_STORE, out, 0);
}
}
extern "C" {

int32_t tenzza_device_alloc(uint64_t bytes, void **out, int32_t dev) {
    return tenzza_mem_alloc_for_query(0, bytes, TENZZA_MEM_POOL_QUERY, out, dev);
}
int32_t tenzza_device_free(void *ptr, int32_t dev) {
    return tenzza_mem_free_for_query(0, ptr, dev);
}
int32_t tenzza_device_sync(int32_t dev) {
    if (dev) return invalid;
    return m8::flush() ? 0 : oom;
}

int32_t tenzza_device_vram_stats(uint64_t *live, uint64_t *peak) {
    std::lock_guard lock(memory.mutex);
    if (live) *live = memory.live;
    if (peak) *peak = memory.peak;
    return live || peak ? 0 : invalid;
}
void tenzza_pool_trim(size_t keep) {
    std::lock_guard lock(memory.mutex);
    memory.trim(keep);
}
uint64_t tenzza_pool_idle_bytes(int32_t dev) {
    std::lock_guard lock(memory.mutex);
    return dev ? 0 : memory.stats.query_pool_cached_bytes;
}
int32_t tenzza_mem_arbitrator_stats(int32_t dev, TenzzaMemoryArbitratorStats *out) {
    if (dev || !out) return invalid;
    std::lock_guard lock(memory.mutex);
    *out = memory.stats;
    out->unified_memory = 1;
    out->total_vram_bytes = [m8::device() recommendedMaxWorkingSetSize];
    out->effective_budget_bytes = memory.budget();
    return 0;
}
int32_t tenzza_mem_set_budget(int32_t dev, uint64_t bytes) {
    if (dev) return invalid;
    std::lock_guard lock(memory.mutex);
    memory.limit = bytes;
    auto budget = memory.budget();
    memory.trim(budget - std::min(budget, memory.committed));
    return 0;
}
int32_t tenzza_mem_reclaim(int32_t dev, uint64_t target, uint64_t *out) {
    if (dev || !out) return invalid;
    std::lock_guard lock(memory.mutex);
    auto cached = memory.stats.query_pool_cached_bytes;
    *out = memory.trim(cached > target ? cached - target : 0);
    return 0;
}

int32_t tenzza_memcpy_h2d(void *dst, const void *src, uint64_t bytes, int32_t dev) {
    if (!bytes) return 0;
    if (m8::hasPendingWork()) m8::flush();
    if (dev || !src || !checked(dst, bytes)) return invalid;
    std::memmove(dst, src, bytes);
    return 0;
}
int32_t tenzza_memcpy_d2h(void *dst, const void *src, uint64_t bytes, int32_t dev) {
    if (!bytes) return 0;
    if (m8::hasPendingWork()) m8::flush();
    if (dev || !dst || !checked(src, bytes)) return invalid;
    std::memmove(dst, src, bytes);
    return 0;
}
int32_t tenzza_device_memset(void *dst, int32_t value, uint64_t bytes, int32_t dev) {
    if (!bytes) return 0;
    if (m8::hasPendingWork()) m8::flush();
    if (dev || !checked(dst, bytes)) return invalid;
    std::memset(dst, value, bytes);
    return 0;
}
int32_t tenzza_memcpy_d2h_batch(const TenzzaD2HSpan *spans, uint32_t count, int32_t dev) {
    if (count && !spans) return invalid;
    for (uint32_t index = 0; index < count; ++index) {
        auto span = spans[index];
        auto rc = tenzza_memcpy_d2h(span.host_dst, span.device_src, span.bytes, dev);
        if (rc) return rc;
    }
    return 0;
}

int32_t tenzza_host_spill_out(const void *src, uint64_t bytes, int32_t dev,
                              TenzzaSpillHandle *out) try {
    if (!out || dev || !bytes || !checked(src, bytes)) return invalid;
    if (m8::hasPendingWork()) m8::flush();
    Buffer backing = [m8::device() newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
    if (!backing) return oom;
    std::lock_guard lock(memory.mutex);
    auto key = sequence++;
    memory.spills.emplace(key, backing);
    auto &stats = memory.stats;
    stats.host_spill_live_bytes += bytes;
    stats.host_spill_peak_bytes = std::max(stats.host_spill_peak_bytes, stats.host_spill_live_bytes);
    stats.spill_out_bytes_total += bytes;
    *out = {key, bytes, dev, TENZZA_SPILL_TIER_PINNED_HOST};
    return 0;
} catch (...) { return oom; }

int32_t tenzza_host_spill_in(const TenzzaSpillHandle *handle, void *dst, int32_t dev) {
    if (!handle || dev || handle->device_id || !checked(dst, handle->bytes)) return invalid;
    if (m8::hasPendingWork()) m8::flush();
    std::lock_guard lock(memory.mutex);
    auto iter = memory.spills.find(handle->id);
    if (iter == memory.spills.end() || [iter->second length] != handle->bytes) return invalid;
    std::memcpy(dst, [iter->second contents], handle->bytes);
    memory.stats.spill_in_bytes_total += handle->bytes;
    return 0;
}
int32_t tenzza_host_spill_release(const TenzzaSpillHandle *handle) {
    if (!handle) return invalid;
    std::lock_guard lock(memory.mutex);
    auto iter = memory.spills.find(handle->id);
    if (iter == memory.spills.end()) return invalid;
    memory.stats.host_spill_live_bytes -= [iter->second length];
    memory.spills.erase(iter);
    return 0;
}
}

namespace {
struct Token {
    std::atomic<uint64_t> handle{0};
    std::atomic<unsigned> readers{0};
    uint32_t *flag = nullptr;
};
std::array<Token, 4096> tokens;
std::mutex tokenMutex;
thread_local uint64_t boundToken = 0;

struct TokenRead {
    Token &slot;
    uint32_t *flag;
    explicit TokenRead(uint64_t handle) : slot(tokens[handle % tokens.size()]) {
        ++slot.readers;
        flag = handle && slot.handle.load() == handle ? slot.flag : nullptr;
    }
    ~TokenRead() { --slot.readers; }
};
std::mutex ringMutex;
struct StreamRing {
    uint32_t count;
    std::array<uint32_t, 3> slots{0, 1, 2};
};
std::map<uint64_t, StreamRing> rings;
std::mutex gateMutex;
std::condition_variable released;
TenzzaAdmissionStats admission{};
std::map<uint64_t, uint64_t> grants;
constexpr uint64_t rowGroup = 262144;
uint64_t morselRows(uint64_t bytes, uint64_t width) {
    auto groups = bytes / width / rowGroup;
    return std::clamp<uint64_t>(groups, 1, 16) * rowGroup;
}
}

bool m8::cancelled() {
    return boundToken && tenzza_cancel_token_is_cancelled(boundToken);
}

extern "C" {
int32_t tenzza_cancel_token_create(int32_t dev, uint64_t *out) {
    if (!out || dev) return invalid;
    *out = 0;
    std::lock_guard lock(tokenMutex);
    for (size_t index = 0; index < tokens.size(); ++index) {
        auto &slot = tokens[index];
        if (slot.handle.load()) continue;
        void *ptr = nullptr;
        auto rc = tenzza_device_alloc(sizeof(uint32_t), &ptr, dev);
        if (rc) return rc;
        slot.flag = static_cast<uint32_t *>(ptr);
        *slot.flag = 0;
        *out = sequence++ * tokens.size() + index;
        slot.handle.store(*out);
        return 0;
    }
    return oom;
}
int32_t tenzza_cancel_token_trigger(uint64_t handle) {
    TokenRead token(handle);
    if (!token.flag) return invalid;
    std::atomic_ref<uint32_t>(*token.flag).store(1);
    return 0;
}
int32_t tenzza_cancel_token_is_cancelled(uint64_t handle) {
    TokenRead token(handle);
    return token.flag && std::atomic_ref<uint32_t>(*token.flag).load();
}
int32_t tenzza_cancel_token_device_flag(uint64_t handle, const volatile uint32_t **out) {
    if (!out) return invalid;
    TokenRead token(handle);
    *out = token.flag;
    return token.flag ? 0 : invalid;
}
int32_t tenzza_cancel_token_bind_thread(uint64_t handle) {
    if (handle && !TokenRead(handle).flag) return invalid;
    boundToken = handle;
    return 0;
}
int32_t tenzza_cancel_token_destroy(uint64_t handle) {
    if (!handle) return 0;
    std::lock_guard lock(tokenMutex);
    auto &slot = tokens[handle % tokens.size()];
    if (slot.handle.load() != handle) return invalid;
    slot.handle.store(0);
    while (slot.readers.load()) std::this_thread::yield();
    if (boundToken == handle) boundToken = 0;
    return tenzza_device_free(slot.flag, 0);
}

int32_t tenzza_memcpy_d2h_pinned_batch(int32_t dev, void *const *dst, const void *const *src,
                                       const uint64_t *sizes, uint32_t count, uint64_t token) {
    if (dev || (count && (!dst || !src || !sizes))) return invalid;
    if (m8::hasPendingWork()) m8::flush();
    for (uint32_t index = 0; index < count; ++index) {
        if (tenzza_cancel_token_is_cancelled(token)) return aborted;
        if (!sizes[index]) continue;
        if (!dst[index] || !checked(src[index], sizes[index])) return invalid;
        for (uint64_t pos = 0; pos < sizes[index];) {
            if (tenzza_cancel_token_is_cancelled(token)) return aborted;
            auto chunk = std::min<uint64_t>(1 << 20, sizes[index] - pos);
            std::memcpy(static_cast<char *>(dst[index]) + pos,
                        static_cast<const char *>(src[index]) + pos, chunk);
            pos += chunk;
        }
    }
    return 0;
}

int32_t tenzza_stream_ring_create(int32_t dev, uint32_t count, uint64_t *out) try {
    if (dev || count < 2 || count > 3 || !out) return invalid;
    std::lock_guard lock(ringMutex);
    auto key = sequence++;
    rings.emplace(key, StreamRing{count});
    *out = key;
    return 0;
} catch (...) { return oom; }
int32_t tenzza_stream_ring_get_stream(uint64_t handle, uint32_t slot, TenzzaStream *out) {
    std::lock_guard lock(ringMutex);
    auto iter = rings.find(handle);
    if (!out || iter == rings.end() || slot >= iter->second.count) return invalid;
    *out = &iter->second.slots[slot];
    return 0;
}
int32_t tenzza_stream_ring_record_and_wait(uint64_t handle, uint32_t slot, uint64_t token) {
    TenzzaStream stream;
    if (tenzza_stream_ring_get_stream(handle, slot, &stream)) return invalid;
    return tenzza_cancel_token_is_cancelled(token) ? aborted : 0;
}
int32_t tenzza_stream_ring_sync_all(uint64_t handle, uint64_t token) {
    return tenzza_stream_ring_record_and_wait(handle, 0, token);
}
int32_t tenzza_stream_ring_destroy(uint64_t handle) {
    std::lock_guard lock(ringMutex);
    return !handle || rings.erase(handle) ? 0 : invalid;
}

int32_t tenzza_morsel_plan_compute(int32_t dev, uint64_t rows, uint32_t width,
                                   uint8_t resident, uint8_t force, TenzzaMorselPlan *out) {
    if (dev || !out || !width) return invalid;
    if (rows > UINT64_MAX / width) return TENZZA_PRIM_ERR_OVERFLOW;
    std::lock_guard lock(memory.mutex);
    auto budget = memory.budget();
    auto available = budget - std::min(memory.committed, budget);
    *out = {};
    out->total_rows = rows;
    out->estimated_vram_bytes = rows * width;
    out->available_vram_bytes = available;
    out->force_morsel_mode = force;
    out->adaptive_resident_fast_path = resident && !force && rows * width <= available;
    out->num_streams = available / width >= 12 * rowGroup ? 3 : 2;
    out->morsel_rows = out->adaptive_resident_fast_path ? rows :
        morselRows(available / out->num_streams, width);
    return 0;
}

int32_t tenzza_admission_acquire(int32_t dev, const TenzzaAdmissionRequest *req,
                                 TenzzaAdmissionGrant *out) try {
    if (dev || !req || !out) return invalid;
    *out = {};
    auto deadline = Clock::now() + std::chrono::milliseconds(req->timeout_ms);
    std::unique_lock lock(gateMutex);
    bool waited = false;
    for (;;) {
        if (tenzza_cancel_token_is_cancelled(req->cancel_token_handle)) {
            if (waited) ++admission.cancelled_while_waiting;
            return aborted;
        }
        TenzzaMemoryArbitratorStats stats{};
        tenzza_mem_arbitrator_stats(dev, &stats);
        auto budget = stats.effective_budget_bytes;
        budget -= std::min(budget, stats.store_live_bytes);
        auto available = budget - std::min(budget, admission.reserved_vram_bytes);
        auto amount = req->estimated_vram_bytes;
        bool spill = amount > available && req->allow_morsel_spill && available;
        if (spill || amount <= available) {
            if (spill) amount = std::min(available, std::max<uint64_t>(1, budget / 4));
            auto key = sequence++;
            grants.emplace(key, amount);
            out->grant_id = key;
            out->granted_vram_bytes = amount;
            if (spill) {
                out->lane = TENZZA_ADMISSION_LANE_MORSEL_SPILL;
                out->use_morsel_pipeline = 1;
                out->recommended_morsel_rows = morselRows(amount, 64);
                ++admission.morsel_spill_admitted;
                ++admission.heavy_lane_admitted;
            } else if (amount <= std::min<uint64_t>(512ULL << 20, budget / 4)) {
                out->lane = TENZZA_ADMISSION_LANE_FAST;
                ++admission.fast_lane_admitted;
            } else {
                out->lane = TENZZA_ADMISSION_LANE_HEAVY;
                ++admission.heavy_lane_admitted;
            }
            ++admission.active_grants;
            admission.reserved_vram_bytes += amount;
            return 0;
        }
        if (!admission.active_grants || (req->timeout_ms && Clock::now() >= deadline)) return oom;
        if (!waited) ++admission.total_wait_events;
        waited = true;
        ++admission.queued_waiters;
        released.wait_for(lock, std::chrono::milliseconds(1));
        --admission.queued_waiters;
    }
} catch (...) { return oom; }
int32_t tenzza_admission_release(int32_t dev, uint64_t key) {
    if (!key) return 0;
    std::lock_guard lock(gateMutex);
    auto iter = grants.find(key);
    if (dev || iter == grants.end()) return invalid;
    admission.reserved_vram_bytes -= iter->second;
    --admission.active_grants;
    grants.erase(iter);
    released.notify_all();
    return 0;
}
int32_t tenzza_admission_stats(int32_t dev, TenzzaAdmissionStats *out) {
    if (dev || !out) return invalid;
    std::lock_guard lock(gateMutex);
    *out = admission;
    return 0;
}
}

namespace {
using Record = TenzzaProfilerNodeRecord;
struct Span {
    uint32_t node;
    int32_t kind;
    Clock::time_point start;
};
struct Profile {
    std::vector<Record> nodes;
    std::map<uint32_t, Span> spans;
    uint32_t next = 1;
    bool ended = false;

    Record &node(uint32_t key) {
        for (auto &entry : nodes) if (entry.node_id == key) return entry;
        auto &entry = nodes.emplace_back();
        entry.node_id = key;
        return entry;
    }
};
std::mutex profileMutex;
std::map<uint64_t, Profile> profiles;
std::atomic<bool> enabled{[] {
    auto value = std::getenv("TENZZA_PROFILE");
    return value && std::strcmp(value, "1") == 0;
}()};
constexpr std::array<double Record::*, 5> timings{
    &Record::gpu_kernel_ms, &Record::h2d_ms, &Record::d2h_ms,
    &Record::alloc_ms, &Record::sync_wait_ms};

struct BaseColumn {
    void *values = nullptr, *valid = nullptr;
    uint8_t nullable = 0;
    ~BaseColumn() {
        tenzza_device_free(values, 0);
        tenzza_device_free(valid, 0);
    }
};
using Lease = std::shared_ptr<BaseColumn>;
using ColumnKey = std::tuple<uint64_t, uint64_t, uint64_t, uint32_t>;
std::mutex columnMutex;
std::map<ColumnKey, Lease> columns;
uint64_t retireEpoch = 0;
}

extern "C" {
int32_t tenzza_profiler_set_enabled(int32_t value) {
    enabled.store(value != 0);
    return 0;
}
int32_t tenzza_profiler_is_enabled(void) { return enabled.load(); }
int32_t tenzza_profiler_begin_query(uint64_t *out) try {
    if (!out) return invalid;
    *out = 0;
    if (!enabled.load()) return 0;
    std::lock_guard lock(profileMutex);
    auto key = sequence++;
    profiles.try_emplace(key);
    *out = key;
    return 0;
} catch (...) { return oom; }
int32_t tenzza_profiler_end_query(uint64_t key, int32_t dev) {
    if (!key) return 0;
    std::lock_guard lock(profileMutex);
    auto iter = profiles.find(key);
    if (dev || iter == profiles.end()) return invalid;
    iter->second.ended = true;
    return 0;
}
int32_t tenzza_profiler_record_node(uint64_t key, const Record *record) try {
    if (!key || !enabled.load()) return 0;
    std::lock_guard lock(profileMutex);
    auto iter = profiles.find(key);
    if (!record || iter == profiles.end() || iter->second.ended) return invalid;
    auto &node = iter->second.node(record->node_id);
    auto merged = *record;
    for (auto field : timings) merged.*field += node.*field;
    node = merged;
    return 0;
} catch (...) { return oom; }
int32_t tenzza_profiler_begin_gpu_span(uint64_t key, uint32_t node, int32_t kind,
                                       TenzzaStream, uint32_t *out) try {
    if (!out) return invalid;
    *out = 0;
    if (!key || !enabled.load()) return 0;
    if (kind < 0 || static_cast<size_t>(kind) >= timings.size()) return invalid;
    std::lock_guard lock(profileMutex);
    auto iter = profiles.find(key);
    if (iter == profiles.end() || iter->second.ended) return invalid;
    auto &profile = iter->second;
    auto index = profile.next++;
    profile.spans.emplace(index, Span{node, kind, Clock::now()});
    *out = index;
    return 0;
} catch (...) { return oom; }
int32_t tenzza_profiler_end_gpu_span(uint64_t key, uint32_t index, TenzzaStream) try {
    if (!key || !index || !enabled.load()) return 0;
    auto stop = Clock::now();
    std::lock_guard lock(profileMutex);
    auto iter = profiles.find(key);
    if (iter == profiles.end() || iter->second.ended) return invalid;
    auto &profile = iter->second;
    auto found = profile.spans.find(index);
    if (found == profile.spans.end()) return invalid;
    auto span = found->second;
    profile.node(span.node).*timings[span.kind] +=
        std::chrono::duration<double, std::milli>(stop - span.start).count();
    profile.spans.erase(found);
    return 0;
} catch (...) { return oom; }
int32_t tenzza_profiler_get_nodes(uint64_t key, Record *out, uint32_t capacity, uint32_t *count) {
    if (!count) return invalid;
    *count = 0;
    if (!key) return 0;
    std::lock_guard lock(profileMutex);
    auto iter = profiles.find(key);
    if (iter == profiles.end()) return invalid;
    const auto &nodes = iter->second.nodes;
    *count = static_cast<uint32_t>(nodes.size());
    if (out) std::copy_n(nodes.begin(), std::min(*count, capacity), out);
    return 0;
}
int32_t tenzza_profiler_destroy(uint64_t key) {
    std::lock_guard lock(profileMutex);
    profiles.erase(key);
    return 0;
}

int32_t tenzza_base128_acquire(uint64_t table, uint64_t rows, uint32_t column, uint64_t catalog,
                               int32_t dev, TenzzaFillBase128Fn fill, void *context,
                               TenzzaBase128Lease *out) try {
    if (!out || !fill || dev) return invalid;
    *out = {};
    if (rows > UINT64_MAX / 16) return TENZZA_PRIM_ERR_OVERFLOW;
    ColumnKey key{catalog, table, rows, column};
    Lease lease;
    uint64_t epoch;
    {
        std::lock_guard lock(columnMutex);
        epoch = retireEpoch;
        auto iter = columns.find(key);
        if (iter != columns.end()) lease = iter->second;
    }
    if (!lease) {
        lease = std::make_shared<BaseColumn>();
        if (tenzza_mem_alloc_for_query(0, rows * 16, TENZZA_MEM_POOL_STORE, &lease->values, dev) ||
            tenzza_mem_alloc_for_query(0, ((rows + 63) / 64) * 8, TENZZA_MEM_POOL_STORE,
                                       &lease->valid, dev)) return oom;
        auto rc = fill(context, lease->values, static_cast<uint64_t *>(lease->valid), &lease->nullable);
        if (rc) return rc;
        std::lock_guard lock(columnMutex);
        if (catalog && epoch == retireEpoch) lease = columns.emplace(key, lease).first->second;
    }
    out->owner = new Lease(lease);
    out->release = [](void *owner) { delete static_cast<Lease *>(owner); };
    out->values = lease->values;
    out->valid_bits = lease->nullable ? static_cast<uint64_t *>(lease->valid) : nullptr;
    return 0;
} catch (...) { return oom; }
void tenzza_base128_retire(uint64_t catalog) {
    std::lock_guard lock(columnMutex);
    ++retireEpoch;
    std::erase_if(columns, [catalog](const auto &entry) { return std::get<0>(entry.first) == catalog; });
}
}
