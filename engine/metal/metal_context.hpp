#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <initializer_list>
#include <memory>
#include <string>
#include "tenzza_version.h"
#include "tenzza_types.h"
#include "tenzza_expr_api.h"

namespace m8 {
std::shared_ptr<void> pinFixed(TenzzaColumnView &view);
id<MTLDevice> device();
bool specializationsDisabled(const TenzzaExprProgramDesc *prog = nullptr);
bool shaderValidationEnabled();
const char *softMathSource();

struct BatchScope {
    BatchScope();
    ~BatchScope();
    BatchScope(const BatchScope &) = delete;
    BatchScope &operator=(const BatchScope &) = delete;
};

struct DeferredBuffer;
bool hasPendingWork();
void trackPendingBuffer(id<MTLBuffer> buffer);
void trackPendingRange(uint64_t gpuStart, uint64_t gpuEnd);
bool inBatch();
bool isBufferPending(id<MTLBuffer> buffer);
bool isRangePending(uint64_t gpuStart, uint64_t gpuEnd);
bool isPtrPending(const void *ptr);
bool flush();
bool flushIfPending(const void *ptr);
bool flushIfAnyPending(std::initializer_list<const void *> ptrs);
bool fillZero(void *ptr, size_t bytes);
bool fillByte(void *ptr, uint8_t value, size_t bytes);
void retainForPendingWork(std::shared_ptr<void> ref);
void deferFree(id<MTLBuffer> buffer, uint64_t capacity, int32_t slabId = -1, uint64_t subOffset = 0, int32_t pool = 0);
uint64_t deferredFreeBytes();
void markValidRowIds(const void *ptr, uint64_t count, uint64_t maxRowExclusive);
bool isRowIdsValidFor(const void *ptr, uint64_t count, uint64_t srcRows);
void clearValidRowIds(const void *ptr);

bool dispatch(const char *kernel, size_t threads, std::initializer_list<const void *> buffers,
              const void *params = nullptr, size_t bytes = 0, bool barrier = true);
bool dispatchRW(const char *kernel, size_t threads, std::initializer_list<const void *> buffers,
                uint32_t writeMask, const void *params = nullptr, size_t bytes = 0);
bool dispatchGroups(const char *kernel, size_t groups, size_t groupSize,
                    std::initializer_list<const void *> buffers,
                    const void *params = nullptr, size_t bytes = 0, bool barrier = true);
bool dispatchGroupsRW(const char *kernel, size_t groups, size_t groupSize,
                      std::initializer_list<const void *> buffers, uint32_t writeMask,
                      const void *params = nullptr, size_t bytes = 0);
bool dispatchIndirect(const char *kernel, const void *indirectArgsPtr, size_t groupSize,
                      std::initializer_list<const void *> buffers,
                      const void *params = nullptr, size_t bytes = 0, bool barrier = true);

id<MTLComputePipelineState> getPipeline(const char *name);
id<MTLComputePipelineState> findCompiledKernel(const std::string &cacheKey);
id<MTLComputePipelineState> compileKernel(const std::string &cacheKey, const char *mslSource,
                                          const char *fnName, bool *cacheHitOut = nullptr);
void clearCompiledKernelCache();
size_t compiledKernelCount();
bool dispatchPipeline(id<MTLComputePipelineState> state, size_t count, size_t groupSize, bool isGroups,
                      std::initializer_list<const void *> buffers,
                      const void *params = nullptr, size_t bytes = 0, bool barrier = true);
bool dispatchPipelineIndirect(id<MTLComputePipelineState> state, const void *indirectArgsPtr, size_t groupSize,
                              std::initializer_list<const void *> buffers,
                              const void *params = nullptr, size_t bytes = 0, bool barrier = true);
}
