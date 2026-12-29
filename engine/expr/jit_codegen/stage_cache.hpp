// SPDX-License-Identifier: Apache-2.0
// Unified thread-safe async + sync StageIR compiled-module cache with bounded LRU,
// concurrent in-flight deduplication, user disk + read-only seed cache fallback,
// B5 clear/seed-bypass isolation, and deadlock-free bounded exit teardown.
// Pure host-safe C++20/C++23: zero CUDA/HIP/Metal runtime headers.
#pragma once

#include "common/runtime_utils/jit_cache_key.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tenzza::jit {

using StageModuleHandle = std::shared_ptr<void>;

struct StageCacheKey {
    std::string gpu_arch;
    std::string abi_ver;
    std::string ir_hash;     // e.g. StageCachePrefix(kind) + sig.FormatHex()
    std::string kernel_name; // e.g. "tenzza_stage_k_" + sig.FormatHex()
    int device_id = 0;

    bool operator==(const StageCacheKey &) const = default;
};

enum class StageCacheStatus : int32_t {
    HIT_MEM = 0,
    HIT_DISK = 1,
    HIT_SEED = 2,
    MISS_ENQUEUED = 3,
    MISS_QUEUE_FULL = 4,
    COMPILE_FAILED = 5,
    COMPILED_SYNC = 6,
    STOPPED = 7
};

constexpr bool StageCacheStatusHasModule(StageCacheStatus status) noexcept {
    return status == StageCacheStatus::HIT_MEM || status == StageCacheStatus::HIT_DISK ||
           status == StageCacheStatus::HIT_SEED || status == StageCacheStatus::COMPILED_SYNC;
}

struct StageCompileRequest {
    StageCacheKey key;
    std::string source_code;
    std::shared_ptr<const void> payload;
};

struct StageCompileCallbacks {
    // Compiles a stage request into binary bytes (cubin/ptx/hsaco/metallib).
    std::function<bool(const StageCompileRequest &req,
                       std::vector<uint8_t> &bytes_out,
                       const std::atomic<bool> &stopping)>
        compile_to_binary;

    // Loads compiled binary bytes into an opaque module handle (custom deleter supported).
    std::function<StageModuleHandle(const StageCacheKey &key,
                                    const std::vector<uint8_t> &bytes,
                                    const std::atomic<bool> &stopping)>
        load_binary;

    // Loads cached binary bytes from user disk cache or (when allow_seed) read-only seed cache.
    std::function<bool(const StageCacheKey &key,
                       bool allow_seed,
                       std::vector<uint8_t> &bytes_out,
                       bool &from_seed_out)>
        load_disk_or_seed;

    // Atomically stores compiled binary bytes into the user disk cache (never the seed dir).
    std::function<bool(const StageCacheKey &key, const std::vector<uint8_t> &bytes)> store_disk;

    // Clears user disk cache entries when StageModuleCache::Clear(true) is called.
    std::function<void()> clear_disk;
};

struct StageCacheStats {
    uint64_t hits = 0ULL;
    uint64_t disk_hits = 0ULL;
    uint64_t seed_hits = 0ULL;
    uint64_t misses = 0ULL;
    uint64_t async_enqueued = 0ULL;
    uint64_t async_deduped = 0ULL;
    uint64_t compile_ok = 0ULL;
    uint64_t compile_errors = 0ULL;
    uint64_t evictions = 0ULL;
    uint64_t total_compile_us = 0ULL;
    uint32_t resident_modules = 0u;
    uint32_t pending_jobs = 0u;
};

// Wires default disk + read-only seed callbacks backed by jit_disk_cache.{hpp,cpp}.
void PopulateDefaultDiskCallbacks(StageCompileCallbacks &callbacks);

class StageModuleCache final {
public:
    explicit StageModuleCache(std::size_t capacity = 128u,
                              std::size_t max_pending = 32u,
                              StageCompileCallbacks callbacks = {});

    ~StageModuleCache();

    StageModuleCache(const StageModuleCache &) = delete;
    StageModuleCache &operator=(const StageModuleCache &) = delete;

    // Non-blocking lookup: checks in-memory LRU -> disk/seed cache -> enqueues async compile.
    // Returns HIT_MEM, HIT_DISK, HIT_SEED, MISS_ENQUEUED, MISS_QUEUE_FULL, COMPILE_FAILED,
    // or STOPPED.
    StageCacheStatus LookupOrEnqueueAsync(const StageCompileRequest &req,
                                          StageModuleHandle &module_out,
                                          bool allow_seed = true);

    // Blocking lookup: checks in-memory LRU -> disk/seed cache -> steals queued job or waits
    // on an in-flight compile (never double-compiling) or compiles inline.
    StageCacheStatus LookupOrCompileSync(const StageCompileRequest &req,
                                         StageModuleHandle &module_out,
                                         bool allow_seed = true);

    // Clears in-memory LRU, cancels pending jobs, sets bypass-seed state (B5 contract),
    // and optionally invokes clear_disk (never touches the read-only seed directory).
    void Clear(bool clear_disk = false);

    // Re-enables seed cache lookups after a Clear() if desired by the caller.
    void ResetSeedBypass() noexcept;

    bool IsSeedBypassed() const noexcept;

    // Idempotently stops and joins the background worker. When bounded_for_process_exit is true
    // (atexit on an immortal singleton), bounds the join wait to exit_timeout and detaches if
    // trapped inside external RTC/driver teardown during LIFO atexit.
    void StopWorkerForExit(
        bool bounded_for_process_exit = false,
        std::chrono::milliseconds exit_timeout = std::chrono::milliseconds(1500));

    StageCacheStats Stats() const;

private:
    enum class EntryState : uint8_t {
        Pending = 0u,
        Ready = 1u,
        Failed = 2u,
        Aborted = 3u
    };

    struct Entry {
        EntryState state = EntryState::Pending;
        StageCacheStatus resolved_status = StageCacheStatus::MISS_ENQUEUED;
        uint32_t sync_waiters = 0u;
        StageModuleHandle module;
    };

    struct Job {
        StageCompileRequest req;
        std::shared_ptr<Entry> entry;
        uint64_t generation = 0ULL;
    };

    using CompletedLru = tenzza::common::runtime_utils::LruCache<StageCacheKey, Entry>;

    StageCacheStatus LookupImpl(const StageCompileRequest &req,
                                StageModuleHandle &module_out,
                                bool block,
                                bool allow_seed);

    void EnsureWorkerStartedLocked();
    void RemoveInflightLocked(const std::shared_ptr<Entry> &target);
    StageModuleHandle CompileAndLoad(const StageCompileRequest &req,
                                     std::vector<uint8_t> &binary_out,
                                     uint64_t &compile_us_out) noexcept;
    void PersistBinaryIfCurrent(const StageCacheKey &key,
                                uint64_t gen,
                                const std::vector<uint8_t> &binary) noexcept;
    StageCacheStatus PublishCompiled(const StageCacheKey &key,
                                     const std::shared_ptr<Entry> &entry,
                                     uint64_t gen,
                                     StageModuleHandle mod,
                                     uint64_t compile_us,
                                     bool from_sync,
                                     bool clear_worker_active,
                                     StageModuleHandle &module_out);
    void WorkerLoop();
    void WorkerLoopBody();

    std::size_t capacity_ = 128u;
    std::size_t max_pending_ = 32u;
    StageCompileCallbacks callbacks_;

    mutable std::mutex mu_;
    // Serializes store_disk against Clear(true) clear_disk; lock order strictly disk_io_mu_ -> mu_.
    std::mutex disk_io_mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    CompletedLru completed_;
    std::deque<std::shared_ptr<Job>> pending_;
    std::vector<std::pair<StageCacheKey, std::shared_ptr<Entry>>> inflight_;
    StageCacheStats stats_{};
    uint64_t generation_ = 0ULL;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> seed_bypassed_{false};
    bool stop_ = false;
    bool worker_started_ = false;
    bool worker_active_ = false;
    bool worker_exited_ = false;
    std::thread worker_;
};

} // namespace tenzza::jit
