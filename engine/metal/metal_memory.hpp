#pragma once
#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

namespace m8 {
id<MTLBuffer> resolve(const void *ptr, size_t &offset);
bool resolveSpan(const void *ptr, size_t bytes, uint64_t &gpuAddress);
bool cancelled();
void *exchangeAverage(const void *owner, void *state);
void registerAllocation(id<MTLBuffer> buffer);
void unregisterAllocation(id<MTLBuffer> buffer);
using StoreEvictFn = uint64_t (*)(uint64_t bytesNeeded);
void registerStoreEvictor(StoreEvictFn fn);
int32_t allocStore(size_t bytes, void **out);
void commitResidencyIfNeeded();
API_AVAILABLE(macos(26.0))
id<MTLResidencySet> residencySet();
}
