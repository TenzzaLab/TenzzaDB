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
const char *softMathSource();

struct BatchScope {
    BatchScope();
    ~BatchScope();
    BatchScope(const BatchScope &) = delete;
    BatchScope &operator=(const BatchScope &) = delete;
};

bool hasPendingWork();
bool flush();
bool fillZero(void *ptr, size_t bytes);

bool dispatch(const char *kernel, size_t threads, std::initializer_list<const void *> buffers,
              const void *params = nullptr, size_t bytes = 0, bool barrier = true);
bool dispatchGroups(const char *kernel, size_t groups, size_t groupSize,
                    std::initializer_list<const void *> buffers,
                    const void *params = nullptr, size_t bytes = 0, bool barrier = true);

id<MTLComputePipelineState> compileKernel(const std::string &cacheKey, const char *mslSource,
                                          const char *fnName, bool *cacheHitOut = nullptr);
void clearCompiledKernelCache();
size_t compiledKernelCount();
bool dispatchPipeline(id<MTLComputePipelineState> state, size_t count, size_t groupSize, bool isGroups,
                      std::initializer_list<const void *> buffers,
                      const void *params = nullptr, size_t bytes = 0, bool barrier = true);
}
