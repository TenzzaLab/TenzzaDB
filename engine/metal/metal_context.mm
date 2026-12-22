#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_source.hpp"
#include "tenzza_primitives_api.h"
#include <array>
#include <cstring>
#include <mutex>
#include <string>
#include <cstdlib>
#include <unordered_map>

namespace m8 {
id<MTLDevice> device() {
    static id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    return gpu;
}

static bool hasMetal4() {
    static bool supported = [] {
        if (@available(macOS 26.0, *)) {
            return device() && [device() supportsFamily:MTLGPUFamilyMetal4];
        }
        return false;
    }();
    return supported;
}

API_AVAILABLE(macos(26.0))
static id<MTL4Compiler> sharedCompiler4() {
    static id<MTL4Compiler> compiler = [] {
        NSError *error = nil;
        auto desc = [MTL4CompilerDescriptor new];
        auto created = [device() newCompilerWithDescriptor:desc error:&error];
        if (!created) NSLog(@"Metal4 compiler: %@", error);
        return created;
    }();
    return compiler;
}

API_AVAILABLE(macos(26.0))
static id<MTL4CommandQueue> sharedQueue4() {
    static id<MTL4CommandQueue> queue = [] {
        auto created = [device() newMTL4CommandQueue];
        if (created) {
            if (auto res = residencySet()) [created addResidencySet:res];
        }
        return created;
    }();
    return queue;
}

static id<MTLLibrary> compile() {
    NSError *error = nil;
    id<MTLLibrary> library = nil;
    NSString *text = [NSString stringWithUTF8String:source];
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            if (auto compiler = sharedCompiler4()) {
                auto desc = [MTL4LibraryDescriptor new];
                desc.source = text;
                library = [compiler newLibraryWithDescriptor:desc error:&error];
            }
        }
    }
    if (!library && !error) library = [device() newLibraryWithSource:text options:nil error:&error];
    if (!library) NSLog(@"Metal library: %@", error);
    return library;
}

using Pipeline = id<MTLComputePipelineState>;
using Buffers = std::array<id<MTLBuffer>, 31>;
using Offsets = std::array<size_t, 31>;

static Pipeline pipeline(const char *name) {
    static auto library = compile();
    static std::mutex lock;
    static std::unordered_map<std::string, Pipeline> cache;
    std::lock_guard guard(lock);
    auto &state = cache[name];
    if (!state) {
        auto function = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!function) return nil;
        NSError *error = nil;
        state = [device() newComputePipelineStateWithFunction:function error:&error];
        if (!state) NSLog(@"Metal pipeline: %@", error);
    }
    return state;
}

static thread_local uint32_t t_disable_specializations = 0u;

bool specializationsDisabled(const TenzzaExprProgramDesc *prog) {
    if (t_disable_specializations != 0u) return true;
    if (prog != nullptr && (prog->flags & TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS) != 0u) {
        return true;
    }
    const char *env = std::getenv("TENZZA_DISABLE_SPECIALIZATIONS");
    if (!env || !env[0]) return false;
    if (env[0] == '1' && env[1] == '\0') return true;
    char low[8]{};
    size_t len = 0u;
    for (; env[len] != '\0' && len < 7u; ++len) {
        const unsigned char ch = static_cast<unsigned char>(env[len]);
        low[len] = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A'))
                                            : static_cast<char>(ch);
    }
    if (env[len] != '\0') return false;
    return std::strcmp(low, "true") == 0 || std::strcmp(low, "yes") == 0 ||
           std::strcmp(low, "on") == 0;
}

const char *softMathSource() {
    return softMathPreamble;
}

namespace {
std::mutex gJitCacheLock;
std::unordered_map<std::string, Pipeline> gJitCache;

NSString *jitArchivePathForKey(const std::string &cacheKey) {
    const char *dir = std::getenv("TENZZA_JIT_DISK_CACHE_DIR");
    if (!dir || !dir[0]) return nil;
    NSString *nsDir = [NSString stringWithUTF8String:dir];
    [[NSFileManager defaultManager] createDirectoryAtPath:nsDir
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];
    return [nsDir stringByAppendingPathComponent:
        [NSString stringWithFormat:@"metal4_%s.bin", cacheKey.c_str()]];
}
}

void clearCompiledKernelCache() {
    std::lock_guard guard(gJitCacheLock);
    gJitCache.clear();
}

size_t compiledKernelCount() {
    std::lock_guard guard(gJitCacheLock);
    return gJitCache.size();
}

Pipeline compileKernel(const std::string &cacheKey, const char *mslSource, const char *fnName,
                       bool *cacheHitOut) {
    @autoreleasepool {
        if (cacheHitOut) *cacheHitOut = false;
        {
            std::lock_guard guard(gJitCacheLock);
            auto it = gJitCache.find(cacheKey);
            if (it != gJitCache.end()) {
                if (cacheHitOut) *cacheHitOut = true;
                return it->second;
            }
        }
        NSError *error = nil;
        id<MTLLibrary> library = nil;
        NSString *text = [NSString stringWithUTF8String:mslSource];
        if (@available(macOS 26.0, *)) {
            if (hasMetal4()) {
                if (auto compiler = sharedCompiler4()) {
                    auto desc = [MTL4LibraryDescriptor new];
                    desc.source = text;
                    library = [compiler newLibraryWithDescriptor:desc error:&error];
                }
            }
        }
        if (!library && !error) library = [device() newLibraryWithSource:text options:nil error:&error];
        if (!library) {
            NSLog(@"Metal JIT library (%s): %@", cacheKey.c_str(), error);
            return nil;
        }
        auto fn = [library newFunctionWithName:[NSString stringWithUTF8String:fnName]];
        if (!fn) return nil;

        Pipeline state = nil;
        NSString *archivePath = jitArchivePathForKey(cacheKey);
        if (archivePath) {
            NSURL *url = [NSURL fileURLWithPath:archivePath];
            auto cpDesc = [MTLComputePipelineDescriptor new];
            cpDesc.computeFunction = fn;
            if ([[NSFileManager defaultManager] fileExistsAtPath:archivePath]) {
                auto archDesc = [MTLBinaryArchiveDescriptor new];
                archDesc.url = url;
                id<MTLBinaryArchive> arch = [device() newBinaryArchiveWithDescriptor:archDesc error:nil];
                if (arch) {
                    cpDesc.binaryArchives = @[arch];
                    state = [device() newComputePipelineStateWithDescriptor:cpDesc
                                                                    options:MTLPipelineOptionNone
                                                                 reflection:nil
                                                                      error:&error];
                }
            }
            if (!state) {
                error = nil;
                state = [device() newComputePipelineStateWithDescriptor:cpDesc
                                                                options:MTLPipelineOptionNone
                                                             reflection:nil
                                                                  error:&error];
                if (state) {
                    auto archDesc = [MTLBinaryArchiveDescriptor new];
                    id<MTLBinaryArchive> arch = [device() newBinaryArchiveWithDescriptor:archDesc error:nil];
                    if (arch && [arch addComputePipelineFunctionsWithDescriptor:cpDesc error:nil]) {
                        [arch serializeToURL:url error:nil];
                    }
                }
            }
        } else {
            state = [device() newComputePipelineStateWithFunction:fn error:&error];
        }
        if (!state) {
            NSLog(@"Metal JIT pipeline (%s): %@", cacheKey.c_str(), error);
            return nil;
        }
        std::lock_guard guard(gJitCacheLock);
        return gJitCache.emplace(cacheKey, state).first->second;
    }
}

namespace {
constexpr size_t kUniformRingBytes = 2u << 20;

struct API_AVAILABLE(macos(26.0)) Metal4ThreadState {
    id<MTL4CommandAllocator> allocator = nil;
    id<MTL4CommandBuffer> command = nil;
    id<MTL4ArgumentTable> table = nil;
    id<MTLBuffer> uniformBuf = nil;
    id<MTL4ComputeCommandEncoder> encoder = nil;
    id<MTLSharedEvent> event = nil;
    uint64_t signalValue = 0;
    size_t uniformOffset = 0;
    MTLStages pendingStages = 0;
    uint32_t batchDepth = 0;
    bool failed = false;
    bool ready = false;

    bool init() {
        if (ready) return true;
        auto dev = device();
        auto queue = sharedQueue4();
        if (!dev || !queue) return false;
        allocator = [dev newCommandAllocator];
        command = [dev newCommandBuffer];
        auto desc = [MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount = 31;
        NSError *error = nil;
        table = [dev newArgumentTableWithDescriptor:desc error:&error];
        uniformBuf = [dev newBufferWithLength:kUniformRingBytes options:MTLResourceStorageModeShared];
        event = [dev newSharedEvent];
        if (!allocator || !command || !table || !uniformBuf || !event) return false;
        registerAllocation(uniformBuf);
        ready = true;
        return true;
    }

    ~Metal4ThreadState() {
        if (encoder) flushNow();
        if (uniformBuf) unregisterAllocation(uniformBuf);
    }

    bool ensureEncoder() {
        if (encoder) return true;
        if (!init()) return false;
        [allocator reset];
        [command beginCommandBufferWithAllocator:allocator];
        encoder = [command computeCommandEncoder];
        if (!encoder) return false;
        uniformOffset = 0;
        pendingStages = 0;
        failed = false;
        return true;
    }

    bool flushNow() {
        if (!encoder) return !failed;
        [encoder endEncoding];
        encoder = nil;
        [command endCommandBuffer];
        commitResidencyIfNeeded();
        id<MTL4CommandBuffer> batch[] = {command};
        auto queue = sharedQueue4();
        [queue commit:batch count:1];
        uint64_t target = ++signalValue;
        [queue signalEvent:event value:target];
        bool success = [event waitUntilSignaledValue:target timeoutMS:60000];
        if (!success) NSLog(@"Metal4 submission timeout at signal %llu", target);
        uniformOffset = 0;
        pendingStages = 0;
        if (!success) failed = true;
        bool ok = !failed;
        failed = false;
        return ok;
    }

    bool submitDispatch(Pipeline state, const Buffers &buffers, const Offsets &offsets, size_t bufCount,
                        const void *params, size_t paramBytes, MTLSize countSize, MTLSize group,
                        bool isGroups, bool barrier) {
        if (failed) return false;
        size_t aligned = paramBytes ? ((paramBytes + 255u) & ~size_t(255u)) : 0;
        if (encoder && aligned && uniformOffset + aligned > kUniformRingBytes) {
            if (!flushNow()) return false;
        }
        if (!ensureEncoder()) { failed = true; return false; }
        if (barrier && pendingStages) {
            [encoder barrierAfterEncoderStages:pendingStages
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
        }
        for (size_t idx = 0; idx < bufCount; ++idx) {
            auto buf = buffers[idx];
            [table setAddress:(buf ? buf.gpuAddress + offsets[idx] : 0) atIndex:idx];
        }
        id<MTLBuffer> largeParam = nil;
        if (paramBytes) {
            if (aligned <= kUniformRingBytes) {
                std::memcpy(static_cast<uint8_t *>(uniformBuf.contents) + uniformOffset, params, paramBytes);
                [table setAddress:uniformBuf.gpuAddress + uniformOffset atIndex:bufCount];
                uniformOffset += aligned;
            } else {
                largeParam = [device() newBufferWithBytes:params length:paramBytes
                                                  options:MTLResourceStorageModeShared];
                if (!largeParam) { failed = true; return false; }
                registerAllocation(largeParam);
                [table setAddress:largeParam.gpuAddress atIndex:bufCount];
            }
        }
        [encoder setComputePipelineState:state];
        [encoder setArgumentTable:table];
        if (isGroups) [encoder dispatchThreadgroups:countSize threadsPerThreadgroup:group];
        else [encoder dispatchThreads:countSize threadsPerThreadgroup:group];
        pendingStages = MTLStageDispatch;
        if (largeParam) {
            bool ok = flushNow();
            unregisterAllocation(largeParam);
            return ok;
        }
        if (!batchDepth) return flushNow();
        return true;
    }

    bool submitFillZero(id<MTLBuffer> buf, size_t offset, size_t bytes) {
        if (failed) return false;
        if (!ensureEncoder()) { failed = true; return false; }
        if (pendingStages) {
            [encoder barrierAfterEncoderStages:pendingStages
                           beforeEncoderStages:MTLStageBlit
                             visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [encoder fillBuffer:buf range:NSMakeRange(offset, bytes) value:0];
        pendingStages = MTLStageBlit;
        if (!batchDepth) return flushNow();
        return true;
    }
};

API_AVAILABLE(macos(26.0))
Metal4ThreadState &tls4() {
    static thread_local Metal4ThreadState state;
    return state;
}
}

BatchScope::BatchScope() {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) ++tls4().batchDepth;
    }
}

BatchScope::~BatchScope() {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            auto &st = tls4();
            if (st.batchDepth > 0 && --st.batchDepth == 0) {
                @autoreleasepool { st.flushNow(); }
            }
        }
    }
}

bool hasPendingWork() {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) return tls4().encoder != nil;
    }
    return false;
}

bool flush() {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            @autoreleasepool { return tls4().flushNow(); }
        }
    }
    return true;
}

bool fillZero(void *ptr, size_t bytes) {
    if (!bytes) return true;
    if (!ptr) return false;
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            auto &st = tls4();
            if (st.encoder || bytes >= 65536) {
                @autoreleasepool {
                    size_t offset = 0;
                    auto buf = resolve(ptr, offset);
                    if (!buf || offset + bytes > buf.length) return false;
                    return st.submitFillZero(buf, offset, bytes);
                }
            }
        }
    }
    std::memset(ptr, 0, bytes);
    return true;
}

bool dispatchPipeline(Pipeline state, size_t count, size_t groupSize, bool isGroups,
                      std::initializer_list<const void *> inputs,
                      const void *params, size_t bytes, bool barrier) {
    @autoreleasepool {
        if (!count) return true;
        if (!state || state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < groupSize)
            return false;
        Buffers buffers{};
        Offsets offsets{};
        if (inputs.size() + bool(bytes) > buffers.size() || (bytes && !params)) return false;
        size_t index = 0;
        for (auto ptr : inputs) {
            if (ptr && !(buffers[index] = resolve(ptr, offsets[index]))) return false;
            ++index;
        }
        auto grid = MTLSizeMake(count, 1, 1);
        auto group = MTLSizeMake(groupSize, 1, 1);
        if (@available(macOS 26.0, *)) {
            if (hasMetal4()) {
                return tls4().submitDispatch(state, buffers, offsets, index, params, bytes,
                                             grid, group, isGroups, barrier);
            }
        }
        if (bytes) {
            buffers[index] = [device() newBufferWithBytes:params length:bytes options:MTLResourceStorageModeShared];
            if (!buffers[index]) return false;
            ++index;
        }
        static auto queue = [device() newCommandQueue];
        auto command = [queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!encoder) return false;
        [encoder setComputePipelineState:state];
        for (size_t i = 0; i < index; ++i)
            if (buffers[i]) [encoder setBuffer:buffers[i] offset:offsets[i] atIndex:i];
        if (isGroups) [encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
        else [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        return command.status == MTLCommandBufferStatusCompleted;
    }
}

bool dispatch(const char *name, size_t threads, std::initializer_list<const void *> inputs,
              const void *params, size_t bytes, bool barrier) {
    if (!threads) return true;
    auto state = pipeline(name);
    return dispatchPipeline(state, threads, 256, false, inputs, params, bytes, barrier);
}

bool dispatchGroups(const char *name, size_t groups, size_t groupSize,
                    std::initializer_list<const void *> inputs,
                    const void *params, size_t bytes, bool barrier) {
    if (!groups) return true;
    auto state = pipeline(name);
    return dispatchPipeline(state, groups, groupSize, true, inputs, params, bytes, barrier);
}
}

int32_t tenzza_device_count(int32_t *count) {
    if (!count) return TENZZA_ERR_INVALID_ARG;
    *count = m8::device().hasUnifiedMemory ? 1 : 0;
    return TENZZA_OK;
}

int32_t tenzza_device_info(int32_t index, TenzzaDeviceInfo *info) {
    if (!info || index) return TENZZA_ERR_INVALID_ARG;
    auto gpu = m8::device();
    if (!gpu.hasUnifiedMemory) return TENZZA_ERR_DEVICE;
    *info = {};
    info->backend_kind = TENZZA_BACKEND_METAL;
    info->total_vram_bytes = gpu.recommendedMaxWorkingSetSize;
    info->max_shared_mem_per_block = gpu.maxThreadgroupMemoryLength;
    info->unified_memory = 1;
    info->warp_size = 32;
    snprintf(info->name, sizeof info->name, "%s", gpu.name.UTF8String);
    return TENZZA_OK;
}

int32_t tenzza_device_available(int32_t index, char *error, size_t capacity) {
    void *ptr = nullptr;
    bool ok = !index && m8::device().hasUnifiedMemory && !tenzza_device_alloc(sizeof(uint32_t), &ptr, 0);
    if (ok) {
        auto value = static_cast<uint32_t *>(ptr);
        *value = 0;
        ok = m8::dispatch("probe", 1, {ptr}) && *value == 1;
        tenzza_device_free(ptr, 0);
    }
    if (error && capacity) snprintf(error, capacity, "%s", ok ? "" : "Metal probe failed");
    return ok;
}

int32_t tenzza_warmup_runtime() {
    return tenzza_device_available(0, nullptr, 0) ? 0 : -1;
}

extern "C" uint32_t tenzza_runtime_set_disable_specializations_thread(uint32_t disable) {
    const uint32_t prev = m8::t_disable_specializations;
    m8::t_disable_specializations = (disable != 0u) ? 1u : 0u;
    return prev;
}

extern "C" uint32_t tenzza_runtime_get_disable_specializations_thread(void) {
    return m8::t_disable_specializations;
}
