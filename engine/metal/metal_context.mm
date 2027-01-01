#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_source.hpp"
#include "tenzza_primitives_api.h"
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <cstdlib>
#include <unordered_map>
#include <vector>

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
        auto desc = [MTL4CommandQueueDescriptor new];
        desc.label = @"TenzzaMetal4Queue";
        static dispatch_queue_t fbQueue = dispatch_queue_create(
            "tenzza.metal4.feedback",
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        desc.feedbackQueue = fbQueue;
        NSError *err = nil;
        id<MTL4CommandQueue> created = [device() newMTL4CommandQueueWithDescriptor:desc error:&err];
        if (!created) created = [device() newMTL4CommandQueue];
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
    if (!name || !name[0]) return nil;
    static std::mutex lock;
    static id<MTLLibrary> library = nil;
    static std::unordered_map<std::string, Pipeline> cache;
    std::lock_guard guard(lock);
    if (!library) library = compile();
    if (!library) return nil;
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

Pipeline getPipeline(const char *name) {
    return pipeline(name);
}

static thread_local uint32_t t_disable_specializations = 0u;

bool shaderValidationEnabled() {
    static const bool enabled = [] {
        const char *e = std::getenv("MTL_SHADER_VALIDATION");
        return e && e[0] && std::strcmp(e, "0") != 0;
    }();
    return enabled;
}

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

Pipeline findCompiledKernel(const std::string &cacheKey) {
    std::lock_guard guard(gJitCacheLock);
    auto it = gJitCache.find(cacheKey);
    return it != gJitCache.end() ? it->second : nil;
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
constexpr size_t kUniformRingBytes = 8u << 20;
constexpr uint32_t kMaxPendingDispatches = 256u;
constexpr uint64_t kMaxDeferredFreeBytes = 256ULL << 20;

std::atomic<bool> gProcessExiting{false};
std::atomic<uint64_t> gTotalFlushes{0};
std::atomic<uint64_t> gTotalSpinHits{0};
std::atomic<uint64_t> gTotalBlockWaits{0};
std::atomic<uint64_t> gTotalDeferredFrees{0};
std::atomic<uint64_t> gTotalDeferredDrains{0};
std::atomic<uint64_t> gTotalBarriersEmitted{0};
std::atomic<uint64_t> gTotalBarriersElided{0};

uint64_t spinWaitTicks() {
    static const uint64_t ticks = []() -> uint64_t {
        uint64_t spinUs = 120ull;
        if (const char *env = std::getenv("TENZZA_METAL_SPIN_US")) {
            char *end = nullptr;
            unsigned long long parsed = std::strtoull(env, &end, 10);
            if (end != env) spinUs = static_cast<uint64_t>(parsed);
        }
        if (spinUs == 0ull) return 0ull;
        mach_timebase_info_data_t tb{};
        mach_timebase_info(&tb);
        if (tb.numer == 0u || tb.denom == 0u) return 0ull;
        return (spinUs * 1000ull * uint64_t(tb.denom)) / uint64_t(tb.numer);
    }();
    return ticks;
}

void ensureExitHandlerRegistered() {
    static const bool registered = [] {
        std::atexit([] {
            gProcessExiting.store(true, std::memory_order_release);
            const char *logEnv = std::getenv("TENZZA_METAL_LOG_FLUSHES");
            if (logEnv && logEnv[0] && std::strcmp(logEnv, "0") != 0) {
                std::fprintf(stderr,
                             "[tenzza-metal] total_flushes=%llu spin_hits=%llu block_waits=%llu residency_commits=%llu barriers_emitted=%llu barriers_elided=%llu deferred_frees=%llu deferred_drains=%llu\n",
                             static_cast<unsigned long long>(gTotalFlushes.load(std::memory_order_relaxed)),
                             static_cast<unsigned long long>(gTotalSpinHits.load(std::memory_order_relaxed)),
                             static_cast<unsigned long long>(gTotalBlockWaits.load(std::memory_order_relaxed)),
                             static_cast<unsigned long long>(residencyCommitCount()),
                             static_cast<unsigned long long>(gTotalBarriersEmitted.load(std::memory_order_relaxed)),
                             static_cast<unsigned long long>(gTotalBarriersElided.load(std::memory_order_relaxed)),
                             static_cast<unsigned long long>(gTotalDeferredFrees.load(std::memory_order_relaxed)),
                             static_cast<unsigned long long>(gTotalDeferredDrains.load(std::memory_order_relaxed)));
            }
        });
        return true;
    }();
    (void)registered;
}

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
    uint32_t pendingDispatches = 0;
    bool failed = false;
    bool timedOut = false;
    bool ready = false;
    struct PendingRange { uint64_t start; uint64_t end; };
    std::vector<PendingRange> pendingRanges;
    std::vector<PendingRange> activeReads;
    std::vector<PendingRange> activeWrites;
    bool activeHasIndirectPtrs = false;

    static bool rangesOverlap(const std::vector<PendingRange> &set, uint64_t start, uint64_t end) {
        if (end <= start) return false;
        for (const auto &r : set) {
            if (r.start < end && start < r.end) return true;
        }
        return false;
    }

    static void addSpan(std::vector<PendingRange> &set, uint64_t start, uint64_t end) {
        if (end <= start) return;
        for (auto &r : set) {
            if (r.start <= start && r.end >= end) return;
            if (start <= r.start && end >= r.end) { r.start = start; r.end = end; return; }
        }
        set.push_back(PendingRange{start, end});
    }

    void resetBarrierEpoch() {
        activeReads.clear();
        activeWrites.clear();
        activeHasIndirectPtrs = false;
    }

    void emitBarrier(MTLStages beforeStage) {
        [encoder barrierAfterEncoderStages:pendingStages
                       beforeEncoderStages:beforeStage
                         visibilityOptions:MTL4VisibilityOptionDevice];
        gTotalBarriersEmitted.fetch_add(1, std::memory_order_relaxed);
        pendingStages = 0;
        resetBarrierEpoch();
    }
    struct ValidRowIdSpan { uintptr_t ptr; uint64_t count; uint64_t maxRow; };
    std::vector<ValidRowIdSpan> validRowIds;
    struct FeedbackState {
        std::atomic<uint64_t> doneGen{0};
        std::atomic<uint64_t> errorGen{0};
        std::atomic<int64_t> lastErrorCode{0};
    };
    std::shared_ptr<FeedbackState> feedbackState = std::make_shared<FeedbackState>();
    uint64_t feedbackGen = 0;
    std::vector<std::shared_ptr<void>> pendingRetains;
    std::vector<std::shared_ptr<void>> quarantinedRetains;
    std::vector<DeferredBuffer> deferredFrees;
    uint64_t deferredBytes = 0;
    std::vector<id> quarantined;

    void trackRange(uint64_t start, uint64_t end) {
        if (end <= start) return;
        for (auto &existing : pendingRanges) {
            if (existing.start <= start && existing.end >= end) return;
            if (start <= existing.start && end >= existing.end) {
                existing.start = start;
                existing.end = end;
                return;
            }
        }
        pendingRanges.push_back(PendingRange{start, end});
    }

    void trackBuffer(id<MTLBuffer> buf) {
        if (!buf) return;
        const uint64_t base = buf.gpuAddress;
        trackRange(base, base + buf.length);
    }

    bool rangeInFlight(uint64_t start, uint64_t end) const {
        if (!encoder || end <= start) return false;
        for (const auto &r : pendingRanges) {
            if (r.start < end && start < r.end) return true;
        }
        return false;
    }

    bool bufferInFlight(id<MTLBuffer> buf) const {
        if (!encoder || !buf) return false;
        const uint64_t base = buf.gpuAddress;
        return rangeInFlight(base, base + buf.length);
    }

    void markRowIds(const void *ptr, uint64_t count, uint64_t maxRow) {
        if (!ptr || !count) return;
        uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
        for (auto &e : validRowIds) {
            if (e.ptr == key) {
                e.count = count;
                e.maxRow = maxRow;
                return;
            }
        }
        if (validRowIds.size() >= 64u) validRowIds.erase(validRowIds.begin());
        validRowIds.push_back(ValidRowIdSpan{key, count, maxRow});
    }

    bool checkRowIds(const void *ptr, uint64_t count, uint64_t srcRows) const {
        if (!ptr) return false;
        uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
        for (const auto &e : validRowIds) {
            if (e.ptr == key) return count <= e.count && e.maxRow <= srcRows;
        }
        return false;
    }

    void clearRowIds(const void *ptr) {
        if (!ptr || validRowIds.empty()) return;
        uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
        for (size_t i = 0; i < validRowIds.size(); ++i) {
            if (validRowIds[i].ptr == key) {
                validRowIds[i] = validRowIds.back();
                validRowIds.pop_back();
                return;
            }
        }
    }

    bool init() {
        if (timedOut) return false;
        if (ready) return true;
        ensureExitHandlerRegistered();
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

    void drainDeferred() {
        if (!pendingRetains.empty()) {
            std::vector<std::shared_ptr<void>> keepAlive;
            keepAlive.swap(pendingRetains);
            keepAlive.clear();
        }
        if (deferredFrees.empty()) return;
        std::vector<DeferredBuffer> local;
        local.swap(deferredFrees);
        deferredBytes = 0;
        gTotalDeferredDrains.fetch_add(1, std::memory_order_relaxed);
        @autoreleasepool {
            retireDeferredBuffers(local.data(), local.size());
            local.clear();
        }
    }

    ~Metal4ThreadState() {
        if (gProcessExiting.load(std::memory_order_acquire)) return;
        if (!timedOut) {
            if (encoder) {
                @autoreleasepool { flushNow(); }
            } else {
                drainDeferred();
            }
        }
        if (!timedOut && uniformBuf) unregisterAllocation(uniformBuf);
    }

    bool ensureEncoder() {
        if (timedOut) return false;
        if (encoder) return true;
        if (!init()) return false;
        [allocator reset];
        [command beginCommandBufferWithAllocator:allocator];
        encoder = [command computeCommandEncoder];
        if (!encoder) return false;
        uniformOffset = 0;
        pendingStages = 0;
        pendingDispatches = 0;
        resetBarrierEpoch();
        failed = false;
        return true;
    }

    bool flushNow() {
        if (timedOut) return false;
        if (!encoder) {
            pendingRanges.clear();
            resetBarrierEpoch();
            pendingDispatches = 0;
            drainDeferred();
            bool ok = !failed;
            failed = false;
            return ok;
        }
        [encoder endEncoding];
        encoder = nil;
        [command endCommandBuffer];
        commitResidencyIfNeeded();
        id<MTL4CommandBuffer> batch[] = {command};
        auto queue = sharedQueue4();
        const uint64_t fbGen = ++feedbackGen;
        auto fbState = feedbackState;
        auto opts = [MTL4CommitOptions new];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb && fb.error) {
                const int64_t code = static_cast<int64_t>(fb.error.code);
                fbState->lastErrorCode.store(code ? code : -1, std::memory_order_relaxed);
                fbState->errorGen.store(fbGen, std::memory_order_release);
                auto dev = device();
                auto rset = residencySet();
                std::fprintf(stderr,
                    "[tenzza-metal4] commit error=%s (code=%ld domain=%s) dev_alloc=%.1fMB rset_alloc=%.1fMB rset_cnt=%lu\n",
                    fb.error.localizedDescription.UTF8String,
                    static_cast<long>(fb.error.code),
                    fb.error.domain.UTF8String,
                    double(dev.currentAllocatedSize) / 1048576.0,
                    rset ? double(rset.allocatedSize) / 1048576.0 : 0.0,
                    rset ? static_cast<unsigned long>(rset.allocationCount) : 0ul);
            }
            fbState->doneGen.store(fbGen, std::memory_order_release);
        }];
        [queue commit:batch count:1 options:opts];
        uint64_t target = ++signalValue;
        [queue signalEvent:event value:target];
        gTotalFlushes.fetch_add(1, std::memory_order_relaxed);
        bool success = false;
        const uint64_t spinTicks = spinWaitTicks();
        if (spinTicks > 0ull) {
            const uint64_t startTick = mach_continuous_time();
            for (uint32_t iter = 0u;; ++iter) {
                if (event.signaledValue >= target) {
                    success = true;
                    gTotalSpinHits.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                if ((iter & 3u) == 3u && (mach_continuous_time() - startTick) >= spinTicks) {
                    break;
                }
#if defined(__aarch64__)
                for (int k = 0; k < 32; ++k) asm volatile("isb" ::: "memory");
#endif
            }
        }
        if (!success) {
            gTotalBlockWaits.fetch_add(1, std::memory_order_relaxed);
            success = [event waitUntilSignaledValue:target timeoutMS:60000];
        }
        // Synchronize with Metal 4 commit feedback so GPU execution / OOM / residency errors are NEVER silently ignored.
        bool commitErrored = false;
        if (success) {
            for (uint32_t spin = 0u; spin < 4000u; ++spin) {
                if (fbState->doneGen.load(std::memory_order_acquire) >= fbGen) break;
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#endif
            }
            uint32_t sleepIters = 0u;
            while (fbState->doneGen.load(std::memory_order_acquire) < fbGen && sleepIters < 20000u) {
                usleep(50);
                ++sleepIters;
            }
            if (fbState->errorGen.load(std::memory_order_acquire) == fbGen) {
                commitErrored = true;
            }
        }
        uniformOffset = 0;
        pendingStages = 0;
        pendingDispatches = 0;
        pendingRanges.clear();
        resetBarrierEpoch();
        if (!success) {
            NSLog(@"Metal4 submission timeout at signal %llu", target);
            timedOut = true;
            failed = true;
            ready = false;
            // Quarantine in-flight GPU objects & retired buffers so ARC never frees them under a hung GPU.
            if (allocator) quarantined.push_back(allocator);
            if (command) quarantined.push_back(command);
            if (uniformBuf) quarantined.push_back(uniformBuf);
            for (const auto &d : deferredFrees) {
                if (d.buffer) quarantined.push_back(d.buffer);
            }
            deferredFrees.clear();
            deferredBytes = 0;
            for (auto &r : pendingRetains) {
                if (r) quarantinedRetains.push_back(std::move(r));
            }
            pendingRetains.clear();
            allocator = nil;
            command = nil;
            uniformBuf = nil;
            return false;
        }
        drainDeferred();
        if (commitErrored) {
            failed = false;
            tenzza_pool_trim(0);
            commitResidencyIfNeeded();
            return false;
        }
        bool ok = !failed;
        failed = false;
        return ok;
    }

    bool submitDispatch(Pipeline state, const Buffers &buffers, const Offsets &offsets,
                        const std::array<uint64_t, 31> &gpuStarts,
                        const std::array<uint64_t, 31> &gpuEnds, size_t bufCount,
                        const void *params, size_t paramBytes, MTLSize countSize, MTLSize group,
                        bool isGroups, bool barrier, uint32_t writeMask = ~0u, bool pureDirect = false) {
        if (failed || timedOut) return false;
        size_t aligned = paramBytes ? ((paramBytes + 255u) & ~size_t(255u)) : 0;
        if (encoder && (pendingDispatches >= kMaxPendingDispatches ||
                        (aligned && uniformOffset + aligned > kUniformRingBytes))) {
            if (!flushNow()) return false;
        }
        if (!ensureEncoder()) { failed = true; return false; }
        if (barrier && pendingStages) {
            bool needBarrier = !pureDirect || activeHasIndirectPtrs;
            if (!needBarrier) {
                for (size_t idx = 0; idx < bufCount; ++idx) {
                    if (!buffers[idx]) continue;
                    const uint64_t s = (gpuEnds[idx] > gpuStarts[idx]) ? gpuStarts[idx] : buffers[idx].gpuAddress;
                    const uint64_t e = (gpuEnds[idx] > gpuStarts[idx]) ? gpuEnds[idx] : (s + buffers[idx].length);
                    const bool isWrite = (idx < 31u) && (((writeMask >> idx) & 1u) != 0u);
                    // RAW: read overlaps activeWrites; WAW: write overlaps activeWrites; WAR: write overlaps activeReads
                    if (rangesOverlap(activeWrites, s, e) || (isWrite && rangesOverlap(activeReads, s, e))) {
                        needBarrier = true;
                        break;
                    }
                }
            }
            if (needBarrier) {
                emitBarrier(MTLStageDispatch);
            } else {
                gTotalBarriersElided.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (!pureDirect) activeHasIndirectPtrs = true;
        for (size_t idx = 0; idx < bufCount; ++idx) {
            auto buf = buffers[idx];
            if (buf) {
                const uint64_t s = (gpuEnds[idx] > gpuStarts[idx]) ? gpuStarts[idx] : buf.gpuAddress;
                const uint64_t e = (gpuEnds[idx] > gpuStarts[idx]) ? gpuEnds[idx] : (s + buf.length);
                trackRange(s, e);
                const bool isWrite = !pureDirect || ((idx < 31u) && (((writeMask >> idx) & 1u) != 0u));
                if (isWrite) addSpan(activeWrites, s, e);
                addSpan(activeReads, s, e);
            }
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
        pendingStages |= MTLStageDispatch;
        ++pendingDispatches;
        if (largeParam) {
            bool ok = flushNow();
            if (!timedOut) unregisterAllocation(largeParam);
            else quarantined.push_back(largeParam);
            return ok;
        }
        return true;
    }

    bool submitDispatchIndirect(Pipeline state, const ResolvedAlloc &indAlloc,
                                const Buffers &buffers, const Offsets &offsets,
                                const std::array<uint64_t, 31> &gpuStarts,
                                const std::array<uint64_t, 31> &gpuEnds, size_t bufCount,
                                const void *params, size_t paramBytes, MTLSize group, bool barrier) {
        if (failed || timedOut || !indAlloc.buffer) return false;
        size_t aligned = paramBytes ? ((paramBytes + 255u) & ~size_t(255u)) : 0;
        if (encoder && (pendingDispatches >= kMaxPendingDispatches ||
                        (aligned && uniformOffset + aligned > kUniformRingBytes))) {
            if (!flushNow()) return false;
        }
        if (!ensureEncoder()) { failed = true; return false; }
        if (barrier && pendingStages) {
            emitBarrier(MTLStageDispatch);
        }
        activeHasIndirectPtrs = true;
        const uint64_t indS = (indAlloc.gpuEnd > indAlloc.gpuStart) ? indAlloc.gpuStart : indAlloc.buffer.gpuAddress;
        const uint64_t indE = (indAlloc.gpuEnd > indAlloc.gpuStart) ? indAlloc.gpuEnd : (indS + indAlloc.buffer.length);
        trackRange(indS, indE);
        addSpan(activeReads, indS, indE);
        for (size_t idx = 0; idx < bufCount; ++idx) {
            auto buf = buffers[idx];
            if (buf) {
                const uint64_t s = (gpuEnds[idx] > gpuStarts[idx]) ? gpuStarts[idx] : buf.gpuAddress;
                const uint64_t e = (gpuEnds[idx] > gpuStarts[idx]) ? gpuEnds[idx] : (s + buf.length);
                trackRange(s, e);
                addSpan(activeWrites, s, e);
                addSpan(activeReads, s, e);
            }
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
        [encoder dispatchThreadgroupsWithIndirectBuffer:(indAlloc.buffer.gpuAddress + indAlloc.offset)
                                  threadsPerThreadgroup:group];
        pendingStages |= MTLStageDispatch;
        ++pendingDispatches;
        if (largeParam) {
            bool ok = flushNow();
            if (!timedOut) unregisterAllocation(largeParam);
            else quarantined.push_back(largeParam);
            return ok;
        }
        return true;
    }

    bool submitFillByte(id<MTLBuffer> buf, size_t offset, size_t bytes, uint8_t value,
                        uint64_t gpuStart, uint64_t gpuEnd) {
        if (failed || timedOut) return false;
        if (encoder && pendingDispatches >= kMaxPendingDispatches) {
            if (!flushNow()) return false;
        }
        if (!ensureEncoder()) { failed = true; return false; }
        const uint64_t s = (gpuEnd > gpuStart) ? gpuStart : buf.gpuAddress;
        const uint64_t e = (gpuEnd > gpuStart) ? gpuEnd : (s + buf.length);
        if (pendingStages) {
            if (activeHasIndirectPtrs || rangesOverlap(activeWrites, s, e) || rangesOverlap(activeReads, s, e)) {
                emitBarrier(MTLStageBlit);
            } else {
                gTotalBarriersElided.fetch_add(1, std::memory_order_relaxed);
            }
        }
        trackRange(s, e);
        addSpan(activeWrites, s, e);
        [encoder fillBuffer:buf range:NSMakeRange(offset, bytes) value:value];
        pendingStages |= MTLStageBlit;
        ++pendingDispatches;
        return true;
    }
};

API_AVAILABLE(macos(26.0))
Metal4ThreadState &tls4() {
    static thread_local Metal4ThreadState state;
    return state;
}
}

struct Metal3RangeEntry {
    uint64_t start = 0;
    uint64_t end = 0;
    __weak id<MTLBuffer> buffer = nil;
};

static std::mutex g_metal3MapMutex;
static std::vector<Metal3RangeEntry> g_metal3Ranges;
static size_t g_metal3NextPrune = 1024u;
static thread_local std::vector<id<MTLBuffer>> t_metal3Resources;
static thread_local uint32_t t_metal3BatchDepth = 0u;

static void metal3RememberBuffer(id<MTLBuffer> buffer) {
    if (!buffer) return;
    const uint64_t start = buffer.gpuAddress;
    const uint64_t len = uint64_t(buffer.length);
    if (len == 0u || start > UINT64_MAX - len) return;
    const uint64_t end = start + len;
    std::lock_guard<std::mutex> guard(g_metal3MapMutex);
    for (auto &e : g_metal3Ranges) {
        if (e.start == start && e.end == end) {
            e.buffer = buffer;
            return;
        }
    }
    if (g_metal3Ranges.size() >= g_metal3NextPrune) {
        std::erase_if(g_metal3Ranges, [](const Metal3RangeEntry &e) { return e.buffer == nil; });
        g_metal3NextPrune = std::max<size_t>(1024u, g_metal3Ranges.size() * 2u);
    }
    g_metal3Ranges.push_back(Metal3RangeEntry{start, end, buffer});
}

static void metal3TrackBuffer(id<MTLBuffer> buffer) {
    if (!buffer) return;
    for (id<MTLBuffer> existing : t_metal3Resources) {
        if (existing == buffer) return;
    }
    t_metal3Resources.push_back(buffer);
}

static void metal3TrackRange(uint64_t start, uint64_t end) {
    if (end <= start) return;
    std::vector<id<MTLBuffer>> matched;
    {
        std::lock_guard<std::mutex> guard(g_metal3MapMutex);
        for (const auto &e : g_metal3Ranges) {
            id<MTLBuffer> b = e.buffer;
            if (b && start < e.end && e.start < end) matched.push_back(b);
        }
    }
    for (id<MTLBuffer> b : matched) metal3TrackBuffer(b);
}

struct Metal3ResourceScope {
    bool active = false;
    explicit Metal3ResourceScope(bool enable) : active(enable) {}
    ~Metal3ResourceScope() {
        if (active && t_metal3BatchDepth == 0u) t_metal3Resources.clear();
    }
};

BatchScope::BatchScope() {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            ++tls4().batchDepth;
            return;
        }
    }
    ++t_metal3BatchDepth;
}

BatchScope::~BatchScope() {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            auto &st = tls4();
            if (st.batchDepth > 0) --st.batchDepth;
            return;
        }
    }
    if (t_metal3BatchDepth > 0u && --t_metal3BatchDepth == 0u) {
        t_metal3Resources.clear();
    }
}

bool hasPendingWork() {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) return tls4().encoder != nil;
    }
    return false;
}

void trackPendingBuffer(id<MTLBuffer> buffer) {
    if (!buffer) return;
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            tls4().trackBuffer(buffer);
            return;
        }
    }
    metal3TrackBuffer(buffer);
}

void trackPendingRange(uint64_t gpuStart, uint64_t gpuEnd) {
    if (gpuEnd <= gpuStart) return;
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            tls4().trackRange(gpuStart, gpuEnd);
            return;
        }
    }
    metal3TrackRange(gpuStart, gpuEnd);
}

bool inBatch() {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) return tls4().batchDepth > 0;
    }
    return t_metal3BatchDepth > 0u;
}

bool isBufferPending(id<MTLBuffer> buffer) {
    if (!buffer) return false;
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) return tls4().bufferInFlight(buffer);
    }
    return false;
}

bool isRangePending(uint64_t gpuStart, uint64_t gpuEnd) {
    if (gpuEnd <= gpuStart) return false;
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) return tls4().rangeInFlight(gpuStart, gpuEnd);
    }
    return false;
}

bool isPtrPending(const void *ptr) {
    if (!ptr || !hasPendingWork()) return false;
    @autoreleasepool {
        ResolvedAlloc alloc{};
        if (!resolveAlloc(ptr, alloc)) return false;
        return isRangePending(alloc.gpuStart, alloc.gpuEnd);
    }
}

bool flush() {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            @autoreleasepool { return tls4().flushNow(); }
        }
    }
    if (t_metal3BatchDepth == 0u) t_metal3Resources.clear();
    return true;
}

bool flushIfPending(const void *ptr) {
    if (!ptr || !hasPendingWork()) return true;
    if (!isPtrPending(ptr)) return true;
    return flush();
}

bool flushIfAnyPending(std::initializer_list<const void *> ptrs) {
    if (!hasPendingWork()) return true;
    for (const void *p : ptrs) {
        if (p && isPtrPending(p)) return flush();
    }
    return true;
}

void markValidRowIds(const void *ptr, uint64_t count, uint64_t maxRowExclusive) {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) tls4().markRowIds(ptr, count, maxRowExclusive);
    }
}

bool isRowIdsValidFor(const void *ptr, uint64_t count, uint64_t srcRows) {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) return tls4().checkRowIds(ptr, count, srcRows);
    }
    return false;
}

void clearValidRowIds(const void *ptr) {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) tls4().clearRowIds(ptr);
    }
}

bool fillByte(void *ptr, uint8_t value, size_t bytes) {
    if (!bytes) return true;
    if (!ptr) return false;
    clearValidRowIds(ptr);
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            auto &st = tls4();
            @autoreleasepool {
                ResolvedAlloc alloc{};
                if (resolveAlloc(ptr, alloc, bytes) &&
                    (st.rangeInFlight(alloc.gpuStart, alloc.gpuEnd) || bytes >= 65536)) {
                    if (alloc.offset + bytes > alloc.buffer.length) return false;
                    return st.submitFillByte(alloc.buffer, alloc.offset, bytes, value,
                                             alloc.gpuStart, alloc.gpuEnd);
                }
            }
        }
    }
    std::memset(ptr, value, bytes);
    return true;
}

bool fillZero(void *ptr, size_t bytes) {
    return fillByte(ptr, 0, bytes);
}

void retainForPendingWork(std::shared_ptr<void> ref) {
    if (!ref) return;
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            auto &st = tls4();
            for (const auto &existing : st.pendingRetains) {
                if (existing.get() == ref.get()) return;
            }
            st.pendingRetains.push_back(std::move(ref));
        }
    }
}

void deferFree(id<MTLBuffer> buffer, uint64_t capacity, int32_t slabId, uint64_t subOffset, int32_t pool) {
    if (!buffer) return;
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) {
            auto &st = tls4();
            st.deferredFrees.push_back(DeferredBuffer{buffer, capacity, slabId, subOffset, pool});
            st.deferredBytes += capacity;
            gTotalDeferredFrees.fetch_add(1, std::memory_order_relaxed);
            if (st.deferredBytes > kMaxDeferredFreeBytes) {
                @autoreleasepool { st.flushNow(); }
            }
            return;
        }
    }
    DeferredBuffer item{buffer, capacity, slabId, subOffset};
    retireDeferredBuffers(&item, 1);
}

uint64_t deferredFreeBytes() {
    if (@available(macOS 26.0, *)) {
        if (hasMetal4()) return tls4().deferredBytes;
    }
    return 0;
}

static bool dispatchPipelineImpl(Pipeline state, size_t count, size_t groupSize, bool isGroups,
                                 std::initializer_list<const void *> inputs,
                                 const void *params, size_t bytes, bool barrier,
                                 uint32_t writeMask, bool pureDirect) {
    @autoreleasepool {
        Metal3ResourceScope m3Scope(!hasMetal4());
        if (!count) return true;
        if (!state || state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < groupSize)
            return false;
        Buffers buffers{};
        Offsets offsets{};
        std::array<uint64_t, 31> gpuStarts{};
        std::array<uint64_t, 31> gpuEnds{};
        if (inputs.size() + bool(bytes) > buffers.size() || (bytes && !params)) return false;
        size_t index = 0;
        for (auto ptr : inputs) {
            if (ptr) {
                ResolvedAlloc alloc{};
                if (!resolveAlloc(ptr, alloc)) return false;
                buffers[index] = alloc.buffer;
                offsets[index] = alloc.offset;
                gpuStarts[index] = alloc.gpuStart;
                gpuEnds[index] = alloc.gpuEnd;
                if (!hasMetal4()) metal3RememberBuffer(alloc.buffer);
            }
            ++index;
        }
        auto grid = MTLSizeMake(count, 1, 1);
        auto group = MTLSizeMake(groupSize, 1, 1);
        if (@available(macOS 26.0, *)) {
            if (hasMetal4()) {
                return tls4().submitDispatch(state, buffers, offsets, gpuStarts, gpuEnds, index,
                                             params, bytes, grid, group, isGroups, barrier,
                                             writeMask, pureDirect);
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
        for (id<MTLBuffer> res : t_metal3Resources) {
            if (res) [encoder useResource:res usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }
        if (isGroups) [encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
        else [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        return command.status == MTLCommandBufferStatusCompleted;
    }
}

bool dispatchPipeline(Pipeline state, size_t count, size_t groupSize, bool isGroups,
                      std::initializer_list<const void *> inputs,
                      const void *params, size_t bytes, bool barrier) {
    return dispatchPipelineImpl(state, count, groupSize, isGroups, inputs, params, bytes, barrier, ~0u, false);
}

bool dispatch(const char *name, size_t threads, std::initializer_list<const void *> inputs,
              const void *params, size_t bytes, bool barrier) {
    if (!threads) return true;
    auto state = pipeline(name);
    return dispatchPipelineImpl(state, threads, 256, false, inputs, params, bytes, barrier, ~0u, false);
}

bool dispatchRW(const char *name, size_t threads, std::initializer_list<const void *> inputs,
                uint32_t writeMask, const void *params, size_t bytes) {
    if (!threads) return true;
    auto state = pipeline(name);
    return dispatchPipelineImpl(state, threads, 256, false, inputs, params, bytes, true, writeMask, true);
}

bool dispatchGroups(const char *name, size_t groups, size_t groupSize,
                    std::initializer_list<const void *> inputs,
                    const void *params, size_t bytes, bool barrier) {
    if (!groups) return true;
    auto state = pipeline(name);
    return dispatchPipelineImpl(state, groups, groupSize, true, inputs, params, bytes, barrier, ~0u, false);
}

bool dispatchGroupsRW(const char *name, size_t groups, size_t groupSize,
                      std::initializer_list<const void *> inputs, uint32_t writeMask,
                      const void *params, size_t bytes) {
    if (!groups) return true;
    auto state = pipeline(name);
    return dispatchPipelineImpl(state, groups, groupSize, true, inputs, params, bytes, true, writeMask, true);
}

bool dispatchPipelineIndirect(Pipeline state, const void *indirectArgsPtr, size_t groupSize,
                              std::initializer_list<const void *> inputs,
                              const void *params, size_t bytes, bool barrier) {
    @autoreleasepool {
        Metal3ResourceScope m3Scope(!hasMetal4());
        if (!indirectArgsPtr) return false;
        if (!state || state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < groupSize)
            return false;
        ResolvedAlloc indAlloc{};
        if (!resolveAlloc(indirectArgsPtr, indAlloc, 12u)) return false;
        if (!hasMetal4()) metal3RememberBuffer(indAlloc.buffer);
        Buffers buffers{};
        Offsets offsets{};
        std::array<uint64_t, 31> gpuStarts{};
        std::array<uint64_t, 31> gpuEnds{};
        if (inputs.size() + bool(bytes) > buffers.size() || (bytes && !params)) return false;
        size_t index = 0;
        for (auto ptr : inputs) {
            if (ptr) {
                ResolvedAlloc alloc{};
                if (!resolveAlloc(ptr, alloc)) return false;
                buffers[index] = alloc.buffer;
                offsets[index] = alloc.offset;
                gpuStarts[index] = alloc.gpuStart;
                gpuEnds[index] = alloc.gpuEnd;
                if (!hasMetal4()) metal3RememberBuffer(alloc.buffer);
            }
            ++index;
        }
        auto group = MTLSizeMake(groupSize, 1, 1);
        if (@available(macOS 26.0, *)) {
            if (hasMetal4()) {
                return tls4().submitDispatchIndirect(state, indAlloc, buffers, offsets, gpuStarts, gpuEnds,
                                                     index, params, bytes, group, barrier);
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
        for (id<MTLBuffer> res : t_metal3Resources) {
            if (res) [encoder useResource:res usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }
        [encoder dispatchThreadgroupsWithIndirectBuffer:indAlloc.buffer
                                   indirectBufferOffset:indAlloc.offset
                                  threadsPerThreadgroup:group];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        return command.status == MTLCommandBufferStatusCompleted;
    }
}

bool dispatchIndirect(const char *name, const void *indirectArgsPtr, size_t groupSize,
                      std::initializer_list<const void *> inputs,
                      const void *params, size_t bytes, bool barrier) {
    auto state = pipeline(name);
    return dispatchPipelineIndirect(state, indirectArgsPtr, groupSize, inputs, params, bytes, barrier);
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
        ok = m8::dispatch("probe", 1, {ptr}) && m8::flush() && *value == 1;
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
