#include "jit_cache.hpp"

#include "cuda_hip_emitter.hpp"
#include "jit_disk_cache.hpp"
#include "rtc_loader.hpp"
#include "structural_ir.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <mutex>
#include <thread>
#include <vector>

namespace tenzza::jit {
namespace {

constexpr std::size_t kCapacity = 64;
constexpr std::size_t kMaxPending = 16;

using Key = tenzza::common::runtime_utils::JitCacheKey;

struct Entry {
    int status = TENZZA_EXPR_JIT_MISS_ENQUEUED;
    JitModuleHandle module;
};

struct Job {
    Key key;
    StructuralJitProgram program;
    std::shared_ptr<Entry> entry;
};

using Completed = LruCache<Key, Entry>;
using Clock = std::chrono::steady_clock;
using tenzza::common::runtime_utils::FormatSignatureHex;

class ModuleCache {
public:
    ModuleCache() : worker_(&ModuleCache::Run, this) {}

    ~ModuleCache() {
        StopWorkerForExit(/*bounded_for_process_exit=*/false);
        completed_.Clear();
    }

    // Stops and joins the background NVRTC/hipRTC worker before process-exit
    // `_dl_fini()` destroys `libnvrtc.so` / `libhiprtc.so` static LLVM/NVVM globals.
    // Intentionally skips `completed_.Clear()` / driver module unload to avoid
    // racing with CUDA/HIP driver teardown during `__cxa_finalize`.
    // When `bounded_for_process_exit` is true (atexit on the immortal singleton),
    // bounds the wait to `exit_timeout` (default 1500 ms) and detaches if the
    // worker is trapped inside external RTC/driver teardown during LIFO atexit.
    void StopWorkerForExit(
        bool bounded_for_process_exit = false,
        std::chrono::milliseconds exit_timeout = std::chrono::milliseconds(1500)) {
        stopping_.store(true, std::memory_order_release);
        std::thread to_join;
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
            CancelPending();
            if (worker_.joinable()) {
                to_join = std::move(worker_);
            }
        }
        work_.notify_all();
        published_.notify_all();
        if (!to_join.joinable()) {
            if (!bounded_for_process_exit) {
                std::unique_lock lock(mutex_);
                published_.wait(lock, [&] { return worker_exited_; });
            }
            return;
        }
        if (bounded_for_process_exit) {
            std::unique_lock lock(mutex_);
            const bool exited =
                published_.wait_for(lock, exit_timeout, [&] { return worker_exited_; });
            lock.unlock();
            if (!exited) {
                to_join.detach();
                return;
            }
        }
        to_join.join();
    }

    int Lookup(const StructuralJitProgram &program, int device, const std::string &arch,
               bool block, JitModuleHandle &result) {
        Key key{program.signature.lo, program.signature.hi, device, arch};
        std::unique_lock lock(mutex_);
        if (stop_) return TENZZA_EXPR_JIT_UNAVAILABLE;
        if (auto cached = completed_.Get(key)) {
            result = cached->module;
            if (result) ++stats_.cache_hits;
            return cached->status;
        }

        ++stats_.cache_misses;
        std::shared_ptr<Entry> entry;
        for (const auto &job : pending_) {
            if (job->key == key) {
                entry = job->entry;
                break;
            }
        }
        if (!entry) {
            if (pending_.size() >= kMaxPending) return TENZZA_EXPR_JIT_UNAVAILABLE;
            entry = std::make_shared<Entry>();
            pending_.push_back(std::make_shared<Job>(std::move(key), program, entry));
            ++stats_.async_enqueued;
            work_.notify_one();
        }
        if (!block) return TENZZA_EXPR_JIT_MISS_ENQUEUED;
        published_.wait(lock, [&] { return entry->status != TENZZA_EXPR_JIT_MISS_ENQUEUED; });
        result = entry->module;
        return entry->status;
    }

    TenzzaExprJitStats Stats() {
        std::lock_guard lock(mutex_);
        return stats_;
    }

    void Clear() {
        Completed retired(kCapacity);
        std::lock_guard lock(mutex_);
        CancelPending();
        completed_.Swap(retired);
        stats_.resident_modules = 0;
    }

private:
    void CancelPending() {
        for (const auto &job : pending_) job->entry->status = TENZZA_EXPR_JIT_UNAVAILABLE;
        pending_.clear();
        published_.notify_all();
    }

    static Entry Compile(const Job &job, const std::atomic<bool> &stopping) noexcept {
        try {
            if (stopping.load(std::memory_order_acquire)) {
                return {TENZZA_EXPR_JIT_UNAVAILABLE, {}};
            }
            const std::string hex = FormatSignatureHex(job.key.hi, job.key.lo);
            const std::string disk_hash = "e5expr_" + hex;
            const std::string expected_entry = "tenzza_jit_k_" + hex;
            const std::string arch_tag = RtcTargetArchTag(job.key.device, job.key.arch);

            std::vector<uint8_t> binary;
            if (!arch_tag.empty() &&
                LoadJitBinaryFromDisk(arch_tag, kJitDiskCacheAbiVer, disk_hash, expected_entry,
                                      binary)) {
                if (stopping.load(std::memory_order_acquire)) {
                    return {TENZZA_EXPR_JIT_UNAVAILABLE, {}};
                }
                auto module = LoadFromBinaryBytes(binary, expected_entry, job.key.device);
                if (module) return {TENZZA_EXPR_JIT_HIT_EXECUTED, std::move(module)};
                binary.clear();
            }

            std::string source, entry, error;
            if (!CudaHipEmitter{}.Emit(job.program, source, entry, error)) {
                return {TENZZA_EXPR_JIT_UNAVAILABLE, {}};
            }
            if (stopping.load(std::memory_order_acquire)) {
                return {TENZZA_EXPR_JIT_UNAVAILABLE, {}};
            }
            if (!CompileToBinaryBytes(job.key.device, job.key.arch, source, binary)) {
                return {TENZZA_EXPR_JIT_COMPILE_FAILED, {}};
            }
            if (stopping.load(std::memory_order_acquire)) {
                return {TENZZA_EXPR_JIT_UNAVAILABLE, {}};
            }
            auto module = LoadFromBinaryBytes(binary, entry, job.key.device);
            if (!module) return {TENZZA_EXPR_JIT_COMPILE_FAILED, {}};
            if (!arch_tag.empty() && !stopping.load(std::memory_order_acquire)) {
                (void)StoreJitBinaryToDisk(arch_tag, kJitDiskCacheAbiVer, disk_hash, entry, binary);
            }
            return {TENZZA_EXPR_JIT_HIT_EXECUTED, std::move(module)};
        } catch (...) {
            return {TENZZA_EXPR_JIT_COMPILE_FAILED, {}};
        }
    }

    void Run() {
        try {
            RunBody();
        } catch (...) {
            // Preserve noexcept-safe thread exit on unexpected host exceptions.
        }
        std::lock_guard lock(mutex_);
        worker_exited_ = true;
        published_.notify_all();
    }

    void RunBody() {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock lock(mutex_);
                work_.wait(lock, [&] { return stop_ || !pending_.empty(); });
                if (stop_) return;
                job = pending_.front();
            }

            const auto start = Clock::now();
            auto outcome = Compile(*job, stopping_);
            if (stopping_.load(std::memory_order_acquire)) return;
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                Clock::now() - start);
            std::shared_ptr<Entry> retired;
            {
                std::lock_guard lock(mutex_);
                if (stop_) return;
                if (pending_.empty() || pending_.front() != job) continue;
                pending_.pop_front();
                stats_.total_compile_us += static_cast<std::uint64_t>(elapsed.count());
                try {
                    retired = completed_.Put(job->key, job->entry);
                    *job->entry = std::move(outcome);
                } catch (...) {
                    job->entry->status = TENZZA_EXPR_JIT_COMPILE_FAILED;
                }
                if (retired) {
                    ++stats_.evictions;
                    if (retired->module) --stats_.resident_modules;
                }
                if (job->entry->module) {
                    ++stats_.resident_modules;
                    ++stats_.compile_succeeded;
                } else if (job->entry->status == TENZZA_EXPR_JIT_COMPILE_FAILED) {
                    ++stats_.compile_failed;
                }
            }
            published_.notify_all();
        }
    }

    std::mutex mutex_;
    std::condition_variable work_, published_;
    Completed completed_{kCapacity};
    std::list<std::shared_ptr<Job>> pending_;
    TenzzaExprJitStats stats_{};
    std::atomic<bool> stopping_{false};
    bool stop_ = false;
    bool worker_exited_ = false;
    std::thread worker_;
};

std::atomic<bool> g_cache_started{false};
std::atomic<ModuleCache *> g_cache_ptr{nullptr};

void StopModuleCacheWorkerAtExit() {
    if (auto *inst = g_cache_ptr.load(std::memory_order_acquire)) {
        inst->StopWorkerForExit(/*bounded_for_process_exit=*/true);
    }
}

ModuleCache &Cache() {
    // Immortal process-lifetime singleton: registers a LIFO `std::atexit` handler
    // strictly after `RtcAvailable()` has `dlopen`ed `libnvrtc.so`/`libhiprtc.so`
    // so `worker_` is joined cleanly BEFORE `_dl_fini()` tears down LLVM/NVVM
    // static globals, while skipping `cuModuleUnload` to avoid driver teardown races.
    static ModuleCache *const cache = [] {
        auto *inst = new ModuleCache();
        g_cache_ptr.store(inst, std::memory_order_release);
        g_cache_started.store(true, std::memory_order_release);
        (void)std::atexit(&StopModuleCacheWorkerAtExit);
        return inst;
    }();
    return *cache;
}

} // namespace

int Acquire(const StructuralJitProgram &program, int device, const std::string &arch,
            bool block, JitModuleHandle &result) {
    result.reset();
    try {
        if (!RtcAvailable()) return TENZZA_EXPR_JIT_UNAVAILABLE;
        return Cache().Lookup(program, device, arch, block, result);
    } catch (...) {
        return TENZZA_EXPR_JIT_UNAVAILABLE;
    }
}

void CacheStats(TenzzaExprJitStats &stats) {
    stats = {};
    try {
        if (!RtcAvailable()) return;
        if (g_cache_started.load(std::memory_order_acquire)) {
            stats = Cache().Stats();
        }
        stats.rtc_available = 1;
    } catch (...) {
        stats = {};
    }
}

void ClearCache() {
    try {
        if (g_cache_started.load(std::memory_order_acquire) && RtcAvailable()) {
            Cache().Clear();
        }
    } catch (...) {
        return;
    }
}

} // namespace tenzza::jit
