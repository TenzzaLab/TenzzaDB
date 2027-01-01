#include "common/runtime_utils/memory_arbitrator_core.hpp"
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
#include <shared_mutex>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {
using Buffer = id<MTLBuffer>;
using Clock = std::chrono::steady_clock;
static inline void *bufferContentsNoAutorelease(Buffer buf) {
    if (!buf) return nullptr;
    void *p = nullptr;
    @autoreleasepool { p = buf.contents; }
    return p;
}

constexpr int32_t invalid = TENZZA_PRIM_ERR_INVALID_ARG;
constexpr int32_t oom = TENZZA_PRIM_ERR_DEVICE_ALLOC;
constexpr int32_t aborted = TENZZA_PRIM_ERR_CANCELLED;
std::atomic<uint64_t> sequence{1};
std::atomic<uint64_t> gQueryEpoch{1};
std::atomic<uint32_t> gActiveQueries{0};
std::atomic<uint64_t> gStoreLruClock{0};

constexpr uint64_t kMinSubClassBytes = 4096ull;
constexpr uint64_t kMaxSubClassBytes = 4ULL << 20;
constexpr size_t kNumSubClasses = 11u; // 4KiB .. 4MiB
constexpr uint64_t kResidentSlabBytes = 16ULL << 20;

struct Block {
    Buffer buffer;
    uint64_t bytes, query;
    int32_t pool;
    void *average = nullptr;
    int32_t slabId = -1;
    uint64_t subOffset = 0;
    uint64_t capacity = 0;
    bool isExternalUmaWrap = false;
    bool isExternalBacking = false;
};

size_t metalUmaPageSize() noexcept {
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0L) return 16384u; // Apple Silicon default 16 KiB vm_page_size
    const size_t sz = static_cast<size_t>(ps);
    return ((sz & (sz - 1u)) == 0u && sz >= 4096u) ? sz : 16384u;
}

struct ResidentSlab {
    Buffer buffer = nil;
    uintptr_t basePtr = 0;
    uint64_t gpuBase = 0;
    uint64_t totalBytes = 0;
    uint64_t cursor = 0;
    uint32_t liveCount = 0;
    uint64_t liveBytes = 0;
};

struct SubFreeSlot {
    int32_t slabId;
    uint64_t offset;
};

struct MetalBufferRegistry {
    std::map<uintptr_t, Block> active;

    bool lookupAlloc(const void *ptr, m8::ResolvedAlloc &out, size_t length) const {
        out = {};
        auto address = reinterpret_cast<uintptr_t>(ptr);
        auto iter = active.upper_bound(address);
        if (iter == active.begin()) return false;
        --iter;
        auto delta = address - iter->first;
        const auto &block = iter->second;
        if (delta >= block.bytes || length > block.bytes - delta) return false;
        out.buffer = block.buffer;
        out.offset = static_cast<size_t>(block.subOffset + delta);
        const uint64_t baseGpu = block.buffer.gpuAddress;
        out.gpuStart = baseGpu + block.subOffset;
        out.gpuEnd = out.gpuStart + (block.capacity ? block.capacity : block.buffer.length);
        return true;
    }

    Buffer lookup(const void *ptr, size_t &offset, size_t length) const {
        m8::ResolvedAlloc r{};
        if (!lookupAlloc(ptr, r, length)) {
            offset = 0;
            return nil;
        }
        offset = r.offset;
        return r.buffer;
    }
};

std::atomic<bool> residencyDirty{false};
std::atomic<uint64_t> residencyCommits{0};
std::mutex &residencyMutexRef() {
    static auto *m = new std::mutex();
    return *m;
}
#define residencyMutex (residencyMutexRef())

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
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            if (auto set = globalResidencySet()) {
                std::lock_guard rlock(residencyMutex);
                [set addAllocation:buf];
                residencyDirty.store(true, std::memory_order_release);
            }
        }
    }
}

void residencyRemoveLocked(Buffer buf) {
    if (!buf) return;
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            if (auto set = globalResidencySet()) {
                std::lock_guard rlock(residencyMutex);
                [set removeAllocation:buf];
                residencyDirty.store(true, std::memory_order_release);
            }
        }
    }
}

struct Query { uint64_t quota, live; };
uint64_t envU64(const char *name) {
    return tenzza::common::runtime_utils::ParseEnvU64OrZero(name);
}

struct MetalMemoryArbitrator : MetalBufferRegistry {
    mutable std::shared_mutex mutex;
    TenzzaMemoryArbitratorStats stats{};
    uint64_t live = 0, peak = 0, committed = 0, limit = 0;
    struct IdleEntry {
        Buffer buffer;
        uint64_t lruTick;
    };
    uint64_t idleClock = 0;
    std::map<uint64_t, Query> queries;
    std::multimap<uint64_t, IdleEntry> idle;
    std::map<uint64_t, Buffer> spills;
    std::vector<ResidentSlab> slabs;
    std::array<std::vector<SubFreeSlot>, kNumSubClasses> subFree;

    uint64_t hardCeiling() const {
        auto dev = m8::device();
        uint64_t total = [dev recommendedMaxWorkingSetSize];
        // Reserve 10% wired headroom below recommendedMaxWorkingSetSize for Metal command allocators,
        // pipelines, uniform rings, shader validation, and Apple Silicon UMA host pages.
        uint64_t ceil = (total * 90ull) / 100ull;
        if (uint64_t forceMb = envU64("TENZZA_GPU_VRAM_LIMIT_MB")) {
            ceil = std::min<uint64_t>(ceil, tenzza::common::runtime_utils::MiBToBytesClamped(forceMb));
        }
        if (uint64_t forceB = envU64("TENZZA_TEST_FORCE_GPU_OOM_BYTES")) {
            ceil = std::min<uint64_t>(ceil, forceB);
        }
        if (limit) {
            ceil = std::min<uint64_t>(ceil, limit);
        }
        return ceil;
    }

    uint64_t autoBudget() const {
        auto dev = m8::device();
        uint64_t total = [dev recommendedMaxWorkingSetSize];
        return (total * 85ull) / 100ull;
    }

    uint64_t explicitLimit() const {
        if (limit) return limit;
        uint64_t envMb = envU64("TENZZA_VRAM_BUDGET_MB");
        if (envMb > 0ull) return envMb << 20u;
        return 0ull;
    }

    uint64_t budget() const {
        uint64_t cap = autoBudget();
        uint64_t exp = explicitLimit();
        if (exp) return std::min<uint64_t>(exp, cap);
        return cap;
    }

    uint64_t storeBudget(uint64_t pinnedBytes) const {
        uint64_t b = budget();
        uint64_t envStore = envU64("TENZZA_GPU_STORE_BUDGET_BYTES");
        if (envStore >= (1ULL << 20)) {
            return std::min<uint64_t>(envStore, b);
        }
        uint64_t exp = explicitLimit();
        if (exp) {
            uint64_t base = (b * 80ull) / 100ull;
            uint64_t maxCap = (b * 90ull) / 100ull;
            return std::min<uint64_t>(maxCap, std::max<uint64_t>(base, pinnedBytes));
        }
        uint64_t base = (b * 78ull) / 100ull;
        uint64_t pinHeadroom = pinnedBytes
            ? (pinnedBytes + std::min<uint64_t>(512ULL << 20, b / 8ull))
            : 0ull;
        uint64_t maxCap = (b * 85ull) / 100ull;
        return std::min<uint64_t>(maxCap, std::max<uint64_t>(base, pinHeadroom));
    }

    uint64_t maxIdleKeepLocked(uint64_t b) const {
        uint64_t avail = b > committed ? (b - committed) : 0ull;
        uint64_t cap = std::min<uint64_t>(b / 4ull, 2048ULL << 20);
        return std::min<uint64_t>(avail, cap);
    }

    uint64_t &counter(int32_t pool) {
        if (pool == TENZZA_MEM_POOL_STORE) return stats.store_live_bytes;
        if (pool == TENZZA_MEM_POOL_SCRATCH) return stats.scratch_live_bytes;
        return stats.query_live_bytes;
    }

    static size_t subClassFor(uint64_t cap) {
        return static_cast<size_t>(std::countr_zero(cap) - 12);
    }

    void releaseSubBlock(int32_t slabId, uint64_t subOffset, uint64_t cap) {
        if (slabId < 0 || static_cast<size_t>(slabId) >= slabs.size()) return;
        auto &slab = slabs[static_cast<size_t>(slabId)];
        if (slab.liveCount > 0) --slab.liveCount;
        slab.liveBytes = slab.liveBytes >= cap ? (slab.liveBytes - cap) : 0;
        const size_t cls = subClassFor(cap);
        if (cls < kNumSubClasses) {
            subFree[cls].push_back(SubFreeSlot{slabId, subOffset});
        }
        stats.query_pool_cached_bytes += cap;
    }

    void purgeSlabFromFreeLists(int32_t slabId) {
        for (auto &vec : subFree) {
            std::erase_if(vec, [slabId](const SubFreeSlot &s) { return s.slabId == slabId; });
        }
    }

    uint64_t trim(uint64_t keep) {
        auto &cached = stats.query_pool_cached_bytes;
        auto before = cached;
        @autoreleasepool {
            while (cached > keep && !idle.empty()) {
                auto iter = idle.begin();
                if (keep > 0ull) {
                    auto oldest = idle.begin();
                    for (auto it = std::next(idle.begin()); it != idle.end(); ++it) {
                        if (it->second.lruTick < oldest->second.lruTick) oldest = it;
                    }
                    iter = oldest;
                }
                residencyRemoveLocked(iter->second.buffer);
                cached = cached >= iter->first ? (cached - iter->first) : 0;
                idle.erase(iter);
            }
            if (cached > keep) {
                for (size_t i = slabs.size(); i > 0 && cached > keep; --i) {
                    auto &slab = slabs[i - 1];
                    if (!slab.buffer || slab.liveCount != 0) continue;
                    purgeSlabFromFreeLists(static_cast<int32_t>(i - 1));
                    residencyRemoveLocked(slab.buffer);
                    cached = cached >= slab.totalBytes ? (cached - slab.totalBytes) : 0;
                    slab = ResidentSlab{};
                }
            }
        }
        if (before != cached) ++stats.reclaim_tier1_count;
        return before - cached;
    }
};
MetalMemoryArbitrator &memoryRef() {
    static auto *m = new MetalMemoryArbitrator();
    return *m;
}
std::mutex &evictorMutexRef() {
    static auto *m = new std::mutex();
    return *m;
}
std::vector<m8::StoreEvictFn> &storeEvictorsRef() {
    static auto *v = new std::vector<m8::StoreEvictFn>();
    return *v;
}
std::vector<m8::SoftCacheReclaimFn> &softCacheReclaimersRef() {
    static auto *v = new std::vector<m8::SoftCacheReclaimFn>();
    return *v;
}
#define memory (memoryRef())
#define evictorMutex (evictorMutexRef())
#define storeEvictors (storeEvictorsRef())
#define softCacheReclaimers (softCacheReclaimersRef())

uint64_t invokeSoftCacheReclaimers(uint64_t bytesNeeded) {
    if (!bytesNeeded) return 0;
    std::vector<m8::SoftCacheReclaimFn> cbs;
    {
        std::lock_guard lock(evictorMutex);
        cbs = softCacheReclaimers;
    }
    uint64_t totalFreed = 0;
    for (auto fn : cbs) {
        if (!fn) continue;
        uint64_t rem = bytesNeeded > totalFreed ? (bytesNeeded - totalFreed) : 0;
        if (!rem) break;
        totalFreed += fn(rem);
    }
    if (totalFreed > 0) {
        std::unique_lock lock(memory.mutex);
        ++memory.stats.reclaim_tier1_count;
    }
    return totalFreed;
}

uint64_t invokeStoreEvictors(uint64_t bytesNeeded) {
    if (!bytesNeeded) return 0;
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
    if (totalFreed > 0) {
        std::unique_lock lock(memory.mutex);
        ++memory.stats.reclaim_tier2_count;
    }
    return totalFreed;
}

bool checkedAlloc(const void *ptr, size_t bytes, m8::ResolvedAlloc &out) {
    std::shared_lock lock(memory.mutex);
    return memory.lookupAlloc(ptr, out, bytes);
}

bool checked(const void *ptr, size_t bytes) {
    m8::ResolvedAlloc r{};
    return checkedAlloc(ptr, bytes, r);
}
}

void *m8::exchangeAverage(const void *owner, void *state) {
    std::unique_lock lock(memory.mutex);
    auto iter = memory.active.find(reinterpret_cast<uintptr_t>(owner));
    if (iter == memory.active.end()) return state;
    auto previous = iter->second.average;
    iter->second.average = state;
    return previous;
}

id<MTLBuffer> m8::resolve(const void *ptr, size_t &offset) {
    std::shared_lock lock(memory.mutex);
    return memory.lookup(ptr, offset, 1);
}

bool m8::resolveAlloc(const void *ptr, ResolvedAlloc &out, size_t minBytes) {
    std::shared_lock lock(memory.mutex);
    return memory.lookupAlloc(ptr, out, minBytes);
}

bool m8::resolveSpan(const void *ptr, size_t bytes, uint64_t &gpuAddress) {
    gpuAddress = 0;
    if (!bytes) return true;
    if (!ptr) return false;
    ResolvedAlloc r{};
    {
        std::shared_lock lock(memory.mutex);
        if (!memory.lookupAlloc(ptr, r, bytes)) return false;
    }
    m8::trackPendingBuffer(r.buffer);
    m8::trackPendingRange(r.gpuStart, r.gpuEnd);
    gpuAddress = r.buffer.gpuAddress + r.offset;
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

uint64_t m8::activeQueryEpoch() {
    return gActiveQueries.load(std::memory_order_acquire) > 0u ? gQueryEpoch.load(std::memory_order_acquire) : 0ull;
}

uint64_t m8::nextStoreLruTick() {
    return gStoreLruClock.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
}

void m8::registerStoreEvictor(StoreEvictFn fn) {
    if (!fn) return;
    std::lock_guard lock(evictorMutex);
    storeEvictors.push_back(fn);
}

void m8::registerSoftCacheReclaimer(SoftCacheReclaimFn fn) {
    if (!fn) return;
    std::lock_guard lock(evictorMutex);
    softCacheReclaimers.push_back(fn);
}

void m8::recordStoreEvictionReclaim(uint64_t freedBytes) {
    if (!freedBytes) return;
    std::unique_lock lock(memory.mutex);
    ++memory.stats.reclaim_tier2_count;
}

void m8::retireDeferredBuffers(const DeferredBuffer *items, size_t count) {
    if (!items || !count) return;
    bool needCommit = false;
    {
        std::unique_lock lock(memory.mutex);
        const uint64_t b = memory.budget();
        for (size_t i = 0; i < count; ++i) {
            if (!items[i].buffer) continue;
            const uint64_t capacity = items[i].capacity;
            memory.committed = memory.committed >= capacity ? (memory.committed - capacity) : 0;
            if (items[i].slabId >= 0) {
                memory.releaseSubBlock(items[i].slabId, items[i].subOffset, capacity);
            } else if (items[i].pool == TENZZA_MEM_POOL_STORE && capacity >= (1ULL << 20)) {
                residencyRemoveLocked(items[i].buffer);
                needCommit = true;
            } else {
                try {
                    memory.idle.emplace(capacity, MetalMemoryArbitrator::IdleEntry{items[i].buffer, ++memory.idleClock});
                    memory.stats.query_pool_cached_bytes += capacity;
                } catch (...) {
                    residencyRemoveLocked(items[i].buffer);
                    needCommit = true;
                }
            }
        }
        uint64_t trimmed = memory.trim(memory.maxIdleKeepLocked(b));
        if (trimmed >= (64ULL << 20)) needCommit = true;
    }
    if (needCommit) commitResidencyIfNeeded();
}

uint64_t m8::residencyCommitCount() {
    return residencyCommits.load(std::memory_order_relaxed);
}

void m8::commitResidencyIfNeeded() {
    if (!residencyDirty.load(std::memory_order_acquire)) return;
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            if (auto set = globalResidencySet()) {
                std::lock_guard rlock(residencyMutex);
                if (residencyDirty.load(std::memory_order_relaxed)) {
                    [set commit];
                    residencyCommits.fetch_add(1, std::memory_order_relaxed);
                    residencyDirty.store(false, std::memory_order_release);
                }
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
    if (gActiveQueries.fetch_add(1u, std::memory_order_acq_rel) == 0u) {
        gQueryEpoch.fetch_add(1ull, std::memory_order_acq_rel);
    }
    *out = key;
    return 0;
} catch (...) { return oom; }

int32_t tenzza_mem_end_query(uint64_t query) {
    std::lock_guard lock(memory.mutex);
    if (!memory.queries.erase(query)) return invalid;
    uint32_t prev = gActiveQueries.load(std::memory_order_relaxed);
    while (prev > 0u && !gActiveQueries.compare_exchange_weak(prev, prev - 1u, std::memory_order_acq_rel)) {}
    return 0;
}

int32_t tenzza_mem_alloc_for_query(uint64_t query, uint64_t bytes, int32_t pool,
                                   void **out, int32_t dev) try { @autoreleasepool {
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
    const uint64_t hardCeil = memory.hardCeiling();
    if (minCap > hardCeil) return oom;
    const bool needHeadroom =
        (minCap > budget || memory.committed > budget - minCap) ||
        (memory.committed + memory.stats.query_pool_cached_bytes + minCap > budget) ||
        ([gpu currentAllocatedSize] + minCap > hardCeil);
    if (needHeadroom) {
        uint64_t avail = budget > (memory.committed + minCap) ? (budget - memory.committed - minCap) : 0ull;
        uint64_t keep = std::min<uint64_t>(avail, memory.maxIdleKeepLocked(budget));
        if ([gpu currentAllocatedSize] + minCap > hardCeil) keep = 0ull;
        uint64_t freedT1 = memory.trim(keep);
        if (freedT1 > 0ull) {
            lock.unlock();
            m8::commitResidencyIfNeeded();
            lock.lock();
            lease = memory.queries.find(query);
            if (query && lease == memory.queries.end()) return invalid;
        }
    }
    auto exceedsCap = [](uint64_t cur, uint64_t add, uint64_t cap) -> bool {
        return add > cap || cur > cap - add;
    };
    auto deficitOver = [](uint64_t cur, uint64_t add, uint64_t cap) -> uint64_t {
        if (add > cap) return cur + (add - cap);
        return (cur > cap - add) ? (cur - (cap - add)) : 0ull;
    };
    if (exceedsCap(memory.committed, minCap, budget) ||
        exceedsCap([gpu currentAllocatedSize], minCap, hardCeil)) {
        lock.unlock();
        if (m8::hasPendingWork() || m8::deferredFreeBytes() > 0) m8::flush();
        lock.lock();
        if (memory.trim(0) > 0ull) {
            lock.unlock();
            m8::commitResidencyIfNeeded();
            lock.lock();
        }
        // Tier 1.5: Reclaim detachable soft caches before ever evicting base resident columns.
        if (exceedsCap(memory.committed, minCap, budget) ||
            exceedsCap([gpu currentAllocatedSize], minCap, hardCeil)) {
            uint64_t d1 = deficitOver(memory.committed, minCap, budget);
            uint64_t d2 = deficitOver([gpu currentAllocatedSize], minCap, hardCeil);
            uint64_t deficit = std::max(d1, d2) + (32ULL << 20);
            lock.unlock();
            uint64_t softFreed = invokeSoftCacheReclaimers(deficit);
            if (softFreed > 0ull) {
                lock.lock();
                memory.trim(0);
                lock.unlock();
                m8::commitResidencyIfNeeded();
            }
            lock.lock();
        }
        // Tier 2: LRU base store eviction ONLY if Tier 1 + Tier 1.5 were insufficient.
        if (exceedsCap(memory.committed, minCap, budget) ||
            exceedsCap([gpu currentAllocatedSize], minCap, hardCeil)) {
            uint64_t d1 = deficitOver(memory.committed, minCap, budget);
            uint64_t d2 = deficitOver([gpu currentAllocatedSize], minCap, hardCeil);
            uint64_t deficit = std::max(d1, d2) + (64ULL << 20);
            lock.unlock();
            invokeStoreEvictors(deficit);
            lock.lock();
            memory.trim(0);
            lock.unlock();
            m8::commitResidencyIfNeeded();
            lock.lock();
        }
        lease = memory.queries.find(query);
        if (query && lease == memory.queries.end()) return invalid;
        // Soft TENZZA_VRAM_BUDGET_MB triggers aggressive Tier 1/1.5/2 reclaim above without
        // artificially OOMing transient query working buffers below physical hardCeiling
        // (matching CUDA MemoryArbitrator). Explicit hard limits (hardCeil / tenzza_mem_set_budget
        // / TENZZA_GPU_VRAM_LIMIT_MB / TENZZA_TEST_FORCE_GPU_OOM_BYTES) still fail closed cleanly!
        if (exceedsCap(memory.committed, minCap, hardCeil)) {
            ++memory.stats.reclaim_tier3_spill_count;
            return oom;
        }
    }
    auto &stats = memory.stats;
    const bool quotaTight = query && lease->second.quota && lease->second.live + bytes > lease->second.quota;
    uint64_t capacity = minCap;
    Buffer buffer = nil;
    int32_t slabId = -1;
    uint64_t subOffset = 0;
    void *ptr = nullptr;

    // Tier A: Pre-registered resident slab sub-allocator for transient query/scratch allocations <= 4 MiB.
    if (pool != TENZZA_MEM_POOL_STORE && !quotaTight && minCap <= kMaxSubClassBytes) {
        const uint64_t subCap = std::max<uint64_t>(kMinSubClassBytes, std::bit_ceil(minCap));
        const size_t cls = MetalMemoryArbitrator::subClassFor(subCap);
        if (memory.committed < budget && subCap <= budget - memory.committed) {
            if (!memory.subFree[cls].empty()) {
                SubFreeSlot slot = memory.subFree[cls].back();
                memory.subFree[cls].pop_back();
                auto &slab = memory.slabs[static_cast<size_t>(slot.slabId)];
                ++slab.liveCount;
                slab.liveBytes += subCap;
                stats.query_pool_cached_bytes =
                    stats.query_pool_cached_bytes >= subCap ? (stats.query_pool_cached_bytes - subCap) : 0;
                ++stats.slab_reuse_count;
                slabId = slot.slabId;
                subOffset = slot.offset;
                capacity = subCap;
                buffer = slab.buffer;
                ptr = reinterpret_cast<void *>(slab.basePtr + subOffset);
            } else {
                for (size_t i = 0; i < memory.slabs.size(); ++i) {
                    auto &slab = memory.slabs[i];
                    if (slab.buffer && slab.cursor + subCap <= slab.totalBytes) {
                        slabId = static_cast<int32_t>(i);
                        subOffset = slab.cursor;
                        slab.cursor += subCap;
                        ++slab.liveCount;
                        slab.liveBytes += subCap;
                        stats.query_pool_cached_bytes =
                            stats.query_pool_cached_bytes >= subCap ? (stats.query_pool_cached_bytes - subCap) : 0;
                        ++stats.slab_reuse_count;
                        capacity = subCap;
                        buffer = slab.buffer;
                        ptr = reinterpret_cast<void *>(slab.basePtr + subOffset);
                        break;
                    }
                }
                if (!buffer && budget >= (32ULL << 20)) {
                    const uint64_t slabSz = std::min<uint64_t>(kResidentSlabBytes, std::max<uint64_t>(subCap * 2, budget / 8));
                    const uint64_t availPhys = budget > memory.committed ? (budget - memory.committed) : 0;
                    if (slabSz >= subCap && slabSz <= availPhys) {
                        if (stats.query_pool_cached_bytes + slabSz > availPhys) {
                            memory.trim(availPhys - slabSz);
                        }
                        Buffer slabBuf = [gpu newBufferWithLength:slabSz options:MTLResourceStorageModeShared];
                        void *slabBase = bufferContentsNoAutorelease(slabBuf);
                        if (slabBuf && slabBase) {
                            residencyAddLocked(slabBuf);
                            ++stats.driver_alloc_count;
                            stats.query_pool_cached_bytes += slabSz;
                            int32_t newId = -1;
                            for (size_t i = 0; i < memory.slabs.size(); ++i) {
                                if (!memory.slabs[i].buffer) { newId = static_cast<int32_t>(i); break; }
                            }
                            ResidentSlab ns{};
                            ns.buffer = slabBuf;
                            ns.basePtr = reinterpret_cast<uintptr_t>(slabBase);
                            ns.gpuBase = slabBuf.gpuAddress;
                            ns.totalBytes = slabSz;
                            ns.cursor = subCap;
                            ns.liveCount = 1;
                            ns.liveBytes = subCap;
                            if (newId >= 0) {
                                memory.slabs[static_cast<size_t>(newId)] = ns;
                                slabId = newId;
                            } else {
                                slabId = static_cast<int32_t>(memory.slabs.size());
                                memory.slabs.push_back(ns);
                            }
                            subOffset = 0;
                            capacity = subCap;
                            buffer = slabBuf;
                            stats.query_pool_cached_bytes -= subCap;
                            ptr = reinterpret_cast<void *>(ns.basePtr);
                        }
                    }
                }
            }
        }
    }

    // Tier B: Standalone pooled buffers (for STORE pool, > 4 MiB buffers, or tight quota).
    if (!buffer) {
        const uint64_t maxReuse = (pool == TENZZA_MEM_POOL_STORE)
            ? (minCap + (minCap >> 4) + 4096ull)
            : (minCap + (minCap >> 2) + 65536ull);
        auto iter = memory.idle.lower_bound(minCap);
        if (iter != memory.idle.end() && iter->first <= maxReuse && memory.committed < hardCeil && iter->first <= hardCeil - memory.committed) {
            capacity = iter->first;
            buffer = iter->second.buffer;
            memory.idle.erase(iter);
            stats.query_pool_cached_bytes =
                stats.query_pool_cached_bytes >= capacity ? (stats.query_pool_cached_bytes - capacity) : 0;
            ++stats.slab_reuse_count;
        } else {
            uint64_t rounded = minCap;
            if (pool != TENZZA_MEM_POOL_STORE) {
                if (minCap <= 4096ull) {
                    rounded = 4096ull;
                } else if (minCap <= (4ULL << 20)) {
                    rounded = std::bit_ceil(minCap);
                } else if (minCap <= (512ULL << 20)) {
                    uint64_t step = std::bit_floor(minCap) >> 2u;
                    rounded = (minCap + step - 1ull) & ~(step - 1ull);
                }
            }
            if (!quotaTight && memory.committed < budget && rounded <= budget / 4 && rounded <= budget - memory.committed) capacity = rounded;
            uint64_t avail = budget > (memory.committed + capacity) ? (budget - memory.committed - capacity) : 0ull;
            uint64_t room = quotaTight ? 0ull : std::min<uint64_t>(avail, memory.maxIdleKeepLocked(budget));
            if ([gpu currentAllocatedSize] + capacity > hardCeil) room = 0ull;
            uint64_t trimmed = memory.trim(room);
            if (trimmed > 0ull) {
                lock.unlock();
                m8::commitResidencyIfNeeded();
                lock.lock();
                lease = memory.queries.find(query);
                if (query && lease == memory.queries.end()) return invalid;
            }
            buffer = [gpu newBufferWithLength:capacity options:MTLResourceStorageModeShared];
            if (!buffer) {
                lock.unlock();
                if (m8::hasPendingWork() || m8::deferredFreeBytes() > 0) m8::flush();
                {
                    std::unique_lock rlock(memory.mutex);
                    memory.trim(0);
                }
                m8::commitResidencyIfNeeded();
                invokeSoftCacheReclaimers(capacity + (32ULL << 20));
                invokeStoreEvictors(capacity + (64ULL << 20));
                {
                    std::unique_lock rlock(memory.mutex);
                    memory.trim(0);
                }
                m8::commitResidencyIfNeeded();
                buffer = [gpu newBufferWithLength:capacity options:MTLResourceStorageModeShared];
                lock.lock();
                lease = memory.queries.find(query);
                if (query && lease == memory.queries.end()) return invalid;
                if (!buffer) {
                    ++memory.stats.reclaim_tier3_spill_count;
                    return oom;
                }
            }
            residencyAddLocked(buffer);
            ++stats.driver_alloc_count;
        }
        ptr = bufferContentsNoAutorelease(buffer);
    }
    if (!ptr) return oom;
    memory.active.emplace(reinterpret_cast<uintptr_t>(ptr),
                          Block{buffer, bytes, query, pool, nullptr, slabId, subOffset, capacity,
                                false, false});
    if (query) lease->second.live += bytes;
    memory.committed += capacity;
    memory.live += bytes;
    memory.peak = std::max(memory.live, memory.peak);
    memory.counter(pool) += bytes;
    stats.query_peak_bytes = std::max(stats.query_peak_bytes, stats.query_live_bytes);
    *out = ptr;
    return 0;
} } catch (...) { return oom; }

int32_t tenzza_mem_free_for_query(uint64_t query, void *ptr, int32_t dev) { @autoreleasepool {
    if (!ptr) return 0;
    m8::clearValidRowIds(ptr);
    std::unique_lock lock(memory.mutex);
    auto iter = memory.active.find(reinterpret_cast<uintptr_t>(ptr));
    if (dev || iter == memory.active.end()) return invalid;
    auto block = iter->second;
    if (query && block.query != query) return invalid;
    const uint64_t capacity = block.capacity ? block.capacity : block.buffer.length;
    const uint64_t gpuStart = block.buffer.gpuAddress + block.subOffset;
    const uint64_t gpuEnd = gpuStart + capacity;
    const bool defer = m8::isRangePending(gpuStart, gpuEnd);
    memory.active.erase(iter);
    if (block.isExternalUmaWrap) {
        lock.unlock();
        // External caller-owned UMA buffer: flush pending GPU commands BEFORE returning so
        // the caller can safely free host_ptr without risking GPU use-after-free, and NEVER
        // recycle the external MTLBuffer into memory.idle or free caller-owned host_ptr.
        if (defer || m8::hasPendingWork()) {
            (void)m8::flush();
        }
        residencyRemoveLocked(block.buffer);
        @autoreleasepool { block.buffer = nil; }
        m8::commitResidencyIfNeeded();
        return block.average ? tenzza_mem_free_for_query(0, block.average, dev) : 0;
    }
    auto lease = memory.queries.find(block.query);
    if (lease != memory.queries.end()) lease->second.live -= block.bytes;
    memory.live -= block.bytes;
    memory.counter(block.pool) -= block.bytes;
    if (block.isExternalBacking) {
        memory.committed = memory.committed >= capacity ? (memory.committed - capacity) : 0;
        lock.unlock();
        if (defer || m8::hasPendingWork()) {
            (void)m8::flush();
        }
        residencyRemoveLocked(block.buffer);
        @autoreleasepool { block.buffer = nil; }
        m8::commitResidencyIfNeeded();
        return block.average ? tenzza_mem_free_for_query(0, block.average, dev) : 0;
    }
    bool needCommit = false;
    if (!defer) {
        const uint64_t b = memory.budget();
        memory.committed = memory.committed >= capacity ? (memory.committed - capacity) : 0;
        if (block.slabId >= 0) {
            memory.releaseSubBlock(block.slabId, block.subOffset, capacity);
            uint64_t trimmed = memory.trim(memory.maxIdleKeepLocked(b));
            if (trimmed >= (64ULL << 20)) needCommit = true;
        } else if (block.pool == TENZZA_MEM_POOL_STORE && capacity >= (1ULL << 20)) {
            residencyRemoveLocked(block.buffer);
            @autoreleasepool { block.buffer = nil; }
            needCommit = true;
        } else {
            try {
                memory.idle.emplace(capacity, MetalMemoryArbitrator::IdleEntry{block.buffer, ++memory.idleClock});
                memory.stats.query_pool_cached_bytes += capacity;
                uint64_t trimmed = memory.trim(memory.maxIdleKeepLocked(b));
                if (trimmed >= (64ULL << 20)) needCommit = true;
            } catch (...) {
                residencyRemoveLocked(block.buffer);
                @autoreleasepool { block.buffer = nil; }
                needCommit = true;
            }
        }
    }
    lock.unlock();
    if (defer) m8::deferFree(block.buffer, capacity, block.slabId, block.subOffset, block.pool);
    else if (needCommit) m8::commitResidencyIfNeeded();
    return block.average ? tenzza_mem_free_for_query(0, block.average, dev) : 0;
} }

}
namespace m8 {
int32_t allocStore(size_t bytes, void **out) {
    if (!out) return invalid;
    *out = nullptr;
    if (!bytes) return 0;
    const uint64_t minCap = (uint64_t(bytes) + 255ull) & ~255ull;
    const uint64_t pinnedBytes = m8::pinnedStoreBytes();
    auto dev = m8::device();

    // Tier 1: Reclaim idle query/slab buffers first whenever approaching store cap or physical ceiling.
    bool needTier15Or2 = false;
    uint64_t storeCap = 0;
    uint64_t budget = 0;
    uint64_t hardCeil = 0;
    {
        std::unique_lock lock(memory.mutex);
        budget = memory.budget();
        hardCeil = memory.hardCeiling();
        storeCap = memory.storeBudget(pinnedBytes);
        if (memory.committed + memory.stats.query_pool_cached_bytes + minCap > budget ||
            [dev currentAllocatedSize] + minCap > hardCeil ||
            memory.stats.store_live_bytes + minCap > storeCap) {
            uint64_t keep = memory.committed + minCap < budget
                ? std::min<uint64_t>(budget - memory.committed - minCap, memory.maxIdleKeepLocked(budget))
                : 0ull;
            if ([dev currentAllocatedSize] + minCap > hardCeil) keep = 0ull;
            uint64_t freedT1 = memory.trim(keep);
            if (freedT1 > 0ull) {
                lock.unlock();
                commitResidencyIfNeeded();
                lock.lock();
            }
        }
        needTier15Or2 =
            (memory.stats.store_live_bytes + minCap > storeCap) ||
            (memory.committed + minCap > budget) ||
            ([dev currentAllocatedSize] + minCap > hardCeil);
    }

    if (needTier15Or2) {
        if (m8::hasPendingWork() || m8::deferredFreeBytes() > 0) m8::flush();
        {
            std::unique_lock lock(memory.mutex);
            if (memory.trim(0) > 0ull) {
                lock.unlock();
                commitResidencyIfNeeded();
            }
        }
        // Tier 1.5: Reclaim detachable soft caches (widened views, lazy flats) BEFORE evicting base columns.
        uint64_t softDeficit = 0;
        {
            std::shared_lock lock(memory.mutex);
            if (memory.stats.store_live_bytes + minCap > storeCap) {
                softDeficit = std::max(softDeficit, (memory.stats.store_live_bytes + minCap) - storeCap);
            }
            if (memory.committed + minCap > budget) {
                softDeficit = std::max(softDeficit, (memory.committed + minCap) - budget);
            }
            uint64_t curDev = [dev currentAllocatedSize];
            if (curDev + minCap > hardCeil) {
                softDeficit = std::max(softDeficit, (curDev + minCap) - hardCeil);
            }
        }
        if (softDeficit > 0ull) {
            uint64_t softFreed = invokeSoftCacheReclaimers(softDeficit + std::min<uint64_t>(32ULL << 20, storeCap / 8ull));
            if (softFreed > 0ull) {
                std::unique_lock lock(memory.mutex);
                memory.trim(0);
                lock.unlock();
                commitResidencyIfNeeded();
            }
        }
        // Tier 2: LRU base column eviction ONLY if still over storeCap / budget / hardCeil.
        uint64_t evictDeficit = 0;
        {
            std::shared_lock lock(memory.mutex);
            if (memory.stats.store_live_bytes + minCap > storeCap) {
                evictDeficit = std::max(evictDeficit, (memory.stats.store_live_bytes + minCap) - storeCap);
            }
            if (memory.committed + minCap > budget) {
                evictDeficit = std::max(evictDeficit, (memory.committed + minCap) - budget);
            }
            uint64_t curDev = [dev currentAllocatedSize];
            if (curDev + minCap > hardCeil) {
                evictDeficit = std::max(evictDeficit, (curDev + minCap) - hardCeil);
            }
        }
        if (evictDeficit > 0ull) {
            uint64_t pad = std::min<uint64_t>(64ULL << 20, std::max<uint64_t>(minCap, storeCap / 8ull));
            invokeStoreEvictors(evictDeficit + pad);
            {
                std::unique_lock lock(memory.mutex);
                memory.trim(0);
            }
            commitResidencyIfNeeded();
        }
    }
    return tenzza_mem_alloc_for_query(0, bytes, TENZZA_MEM_POOL_STORE, out, 0);
}

int32_t registerExternalStoreBuffer(id<MTLBuffer> buffer, size_t bytes, void **out) {
    if (!buffer || !buffer.contents || !bytes || !out) return invalid;
    *out = nullptr;
    void *ptr = bufferContentsNoAutorelease(buffer);
    const uint64_t cap = buffer.length;
    residencyAddLocked(buffer);
    {
        std::unique_lock lock(memory.mutex);
        memory.active.emplace(reinterpret_cast<uintptr_t>(ptr),
                              Block{buffer, bytes, 0, TENZZA_MEM_POOL_STORE, nullptr, -1, 0, cap,
                                    false, true});
        memory.committed += cap;
        memory.live += bytes;
        memory.peak = std::max(memory.live, memory.peak);
        memory.stats.store_live_bytes += bytes;
    }
    *out = ptr;
    return 0;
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
    if (m8::deferredFreeBytes() > 0 && m8::hasPendingWork()) m8::flush();
    uint64_t freed = 0;
    {
        std::lock_guard lock(memory.mutex);
        freed = memory.trim(keep);
    }
    if (freed > 0) m8::commitResidencyIfNeeded();
}
uint64_t tenzza_pool_idle_bytes(int32_t dev) {
    std::lock_guard lock(memory.mutex);
    return dev ? 0 : memory.stats.query_pool_cached_bytes;
}
int32_t tenzza_mem_arbitrator_stats(int32_t dev, TenzzaMemoryArbitratorStats *out) {
    if (dev || !out) return invalid;
    const uint64_t pinned = m8::pinnedStoreBytes();
    std::lock_guard lock(memory.mutex);
    *out = memory.stats;
    out->store_pinned_bytes = pinned;
    out->unified_memory = 1;
    out->total_vram_bytes = [m8::device() recommendedMaxWorkingSetSize];
    out->effective_budget_bytes = memory.budget();
    return 0;
}
int32_t tenzza_mem_set_budget(int32_t dev, uint64_t bytes) {
    if (dev) return invalid;
    if (m8::deferredFreeBytes() > 0 && m8::hasPendingWork()) m8::flush();
    const uint64_t pinned = m8::pinnedStoreBytes();
    uint64_t storeOver = 0;
    {
        std::lock_guard lock(memory.mutex);
        memory.limit = bytes;
        auto budget = memory.budget();
        memory.trim(memory.maxIdleKeepLocked(budget));
        if (bytes > 0) {
            uint64_t storeCap = memory.storeBudget(pinned);
            if (memory.stats.store_live_bytes > storeCap) {
                storeOver = memory.stats.store_live_bytes - storeCap;
            }
            if (memory.committed > budget) {
                storeOver = std::max(storeOver, memory.committed - budget);
            }
        }
    }
    if (storeOver > 0) {
        if (m8::hasPendingWork()) m8::flush();
        uint64_t softFreed = invokeSoftCacheReclaimers(storeOver);
        if (softFreed < storeOver) {
            invokeStoreEvictors(storeOver - softFreed);
        }
        std::lock_guard lock(memory.mutex);
        memory.trim(memory.maxIdleKeepLocked(memory.budget()));
    }
    m8::commitResidencyIfNeeded();
    return 0;
}
int32_t tenzza_mem_reclaim(int32_t dev, uint64_t target, uint64_t *out) {
    if (dev || !out) return invalid;
    *out = 0;
    if (m8::deferredFreeBytes() > 0 && m8::hasPendingWork()) m8::flush();
    uint64_t freed = 0;
    {
        std::lock_guard lock(memory.mutex);
        auto cached = memory.stats.query_pool_cached_bytes;
        freed += memory.trim(cached > target ? cached - target : 0);
    }
    if (freed < target) {
        if (m8::hasPendingWork()) m8::flush();
        freed += invokeSoftCacheReclaimers(target - freed);
    }
    if (freed < target) {
        freed += invokeStoreEvictors(target - freed);
        std::lock_guard lock(memory.mutex);
        memory.trim(memory.maxIdleKeepLocked(memory.budget()));
    }
    m8::commitResidencyIfNeeded();
    *out = freed;
    return 0;
}

int32_t tenzza_memcpy_h2d(void *dst, const void *src, uint64_t bytes, int32_t dev) {
    if (!bytes) return 0;
    m8::ResolvedAlloc r{};
    if (dev || !src || !checkedAlloc(dst, bytes, r)) return invalid;
    if (m8::isRangePending(r.gpuStart, r.gpuEnd) && !m8::flush()) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    m8::clearValidRowIds(dst);
    if (dst != src) std::memmove(dst, src, bytes);
    return 0;
}
int32_t tenzza_memcpy_d2h(void *dst, const void *src, uint64_t bytes, int32_t dev) {
    if (!bytes) return 0;
    m8::ResolvedAlloc r{};
    if (dev || !dst || !checkedAlloc(src, bytes, r)) return invalid;
    if (m8::isRangePending(r.gpuStart, r.gpuEnd) && !m8::flush()) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    if (dst != src) std::memmove(dst, src, bytes);
    return 0;
}
int32_t tenzza_device_memset(void *dst, int32_t value, uint64_t bytes, int32_t dev) {
    if (!bytes) return 0;
    m8::ResolvedAlloc r{};
    if (dev || !checkedAlloc(dst, bytes, r)) return invalid;
    m8::clearValidRowIds(dst);
    if (m8::isRangePending(r.gpuStart, r.gpuEnd) || (m8::hasPendingWork() && bytes >= 65536)) {
        return m8::fillByte(dst, static_cast<uint8_t>(value), static_cast<size_t>(bytes)) ? 0 : oom;
    }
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
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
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
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    std::lock_guard lock(memory.mutex);
    auto iter = memory.spills.find(handle->id);
    if (iter == memory.spills.end() || [iter->second length] != handle->bytes) return invalid;
    std::memcpy(dst, bufferContentsNoAutorelease(iter->second), handle->bytes);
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
    if (m8::hasPendingWork()) m8::flush();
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
    if (!out || dev) return invalid;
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
        if (!fill) return 1;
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

int32_t tenzza_device_wrap_host_uma(void *host_ptr, uint64_t bytes,
                                    int32_t device_id, void **d_ptr_out) try { @autoreleasepool {
    if (d_ptr_out != nullptr) *d_ptr_out = nullptr;
    if (host_ptr == nullptr || d_ptr_out == nullptr || bytes == 0ULL || device_id != 0) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    id<MTLDevice> dev = m8::device();
    if (!dev || ![dev hasUnifiedMemory]) {
        return TENZZA_PRIM_ERR_UNSUPPORTED;
    }
    if (bytes > dev.maxBufferLength) {
        return TENZZA_PRIM_ERR_UNSUPPORTED;
    }
    const size_t pageSz = metalUmaPageSize();
    const uintptr_t pageMask = static_cast<uintptr_t>(pageSz - 1u);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    const uintptr_t alignedBase = addr & ~pageMask;
    const size_t subOff = static_cast<size_t>(addr - alignedBase);
    if (bytes > UINT64_MAX - static_cast<uint64_t>(pageSz)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    const uint64_t alignedLen =
        (static_cast<uint64_t>(subOff) + bytes + static_cast<uint64_t>(pageMask)) &
        ~static_cast<uint64_t>(pageMask);
    // Strict fail-closed alignment gate: Apple Metal newBufferWithBytesNoCopy requires a
    // vm_page_size-aligned base address and page-multiple byte length. Rounding up an unaligned
    // host allocation could map an unmapped trailing page and cause SIGBUS / validation fault.
    if (subOff != 0u || alignedLen != bytes) {
        return TENZZA_PRIM_ERR_UNSUPPORTED;
    }

    auto hasOverlapLocked = [&](uintptr_t startAddr, uint64_t len) -> bool {
        if (len > UINTPTR_MAX - startAddr) return true;
        auto it = memory.active.upper_bound(startAddr);
        if (it != memory.active.begin()) {
            auto prev = std::prev(it);
            if (prev->second.bytes > startAddr - prev->first) return true;
        }
        return (it != memory.active.end() && it->first < startAddr + static_cast<uintptr_t>(len));
    };
    {
        std::shared_lock slock(memory.mutex);
        if (hasOverlapLocked(addr, bytes)) {
            return TENZZA_PRIM_ERR_UNSUPPORTED;
        }
    }

    Buffer wrapped = [dev newBufferWithBytesNoCopy:host_ptr
                                            length:static_cast<NSUInteger>(alignedLen)
                                           options:MTLResourceStorageModeShared
                                       deallocator:nil];
    if (!wrapped || bufferContentsNoAutorelease(wrapped) != host_ptr) {
        return TENZZA_PRIM_ERR_UNSUPPORTED;
    }

    {
        std::unique_lock lock(memory.mutex);
        if (hasOverlapLocked(addr, bytes)) {
            return TENZZA_PRIM_ERR_UNSUPPORTED;
        }
        memory.active.emplace(
            addr,
            Block{wrapped, bytes, 0ULL, TENZZA_MEM_POOL_QUERY, nullptr, -1, 0ULL, alignedLen,
                  true, true});
    }
    residencyAddLocked(wrapped);
    m8::commitResidencyIfNeeded();
    *d_ptr_out = host_ptr;
    return TENZZA_PRIM_OK;
} } catch (...) { return oom; }
}
