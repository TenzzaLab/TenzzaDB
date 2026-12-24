#pragma once
#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

namespace m8 {
struct ResolvedAlloc {
    id<MTLBuffer> buffer = nil;
    size_t offset = 0;
    uint64_t gpuStart = 0;
    uint64_t gpuEnd = 0;
};
id<MTLBuffer> resolve(const void *ptr, size_t &offset);
bool resolveAlloc(const void *ptr, ResolvedAlloc &out, size_t minBytes = 1);
bool resolveSpan(const void *ptr, size_t bytes, uint64_t &gpuAddress);
bool cancelled();
void *exchangeAverage(const void *owner, void *state);
void registerAllocation(id<MTLBuffer> buffer);
void unregisterAllocation(id<MTLBuffer> buffer);
using StoreEvictFn = uint64_t (*)(uint64_t bytesNeeded);
using SoftCacheReclaimFn = uint64_t (*)(uint64_t bytesNeeded);
void registerStoreEvictor(StoreEvictFn fn);
void registerSoftCacheReclaimer(SoftCacheReclaimFn fn);
uint64_t pinnedStoreBytes();
uint64_t activeQueryEpoch();
uint64_t nextStoreLruTick();
int32_t allocStore(size_t bytes, void **out);
int32_t registerExternalStoreBuffer(id<MTLBuffer> buffer, size_t bytes, void **out);
void recordStoreEvictionReclaim(uint64_t freedBytes);
struct DeferredBuffer {
    id<MTLBuffer> buffer;
    uint64_t capacity;
    int32_t slabId = -1;
    uint64_t subOffset = 0;
    int32_t pool = 0;
};
void retireDeferredBuffers(const DeferredBuffer *items, size_t count);
void commitResidencyIfNeeded();
uint64_t residencyCommitCount();
API_AVAILABLE(macos(26.0))
id<MTLResidencySet> residencySet();
}
