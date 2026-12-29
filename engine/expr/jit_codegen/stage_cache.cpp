// SPDX-License-Identifier: Apache-2.0
// Unified thread-safe async + sync StageIR compiled-module cache implementation.

#include "stage_cache.hpp"
#include "jit_disk_cache.hpp"

#include <chrono>
#include <utility>

namespace tenzza::jit {
namespace {

using SteadyClock = std::chrono::steady_clock;

} // namespace

void PopulateDefaultDiskCallbacks(StageCompileCallbacks &callbacks) {
    callbacks.load_disk_or_seed = [](const StageCacheKey &key,
                                     bool allow_seed,
                                     std::vector<uint8_t> &bytes_out,
                                     bool &from_seed_out) -> bool {
        from_seed_out = false;
        if (allow_seed) {
            return LoadJitBinaryFromDiskOrSeed(key.gpu_arch, key.abi_ver, key.ir_hash,
                                               key.kernel_name, bytes_out, &from_seed_out);
        }
        return LoadJitBinaryFromDisk(key.gpu_arch, key.abi_ver, key.ir_hash, key.kernel_name,
                                     bytes_out);
    };
    callbacks.store_disk = [](const StageCacheKey &key,
                              const std::vector<uint8_t> &bytes) -> bool {
        return StoreJitBinaryToDisk(key.gpu_arch, key.abi_ver, key.ir_hash, key.kernel_name,
                                    bytes);
    };
    callbacks.clear_disk = []() { ClearDiskCache(); };
}

StageModuleCache::StageModuleCache(std::size_t capacity,
                                   std::size_t max_pending,
                                   StageCompileCallbacks callbacks)
    : capacity_(capacity),
      max_pending_(max_pending),
      callbacks_(std::move(callbacks)),
      completed_(capacity) {}

StageModuleCache::~StageModuleCache() {
    StopWorkerForExit(/*bounded_for_process_exit=*/false);
    completed_.Clear();
}

void StageModuleCache::EnsureWorkerStartedLocked() {
    if (!worker_started_ && !stop_) {
        std::thread t(&StageModuleCache::WorkerLoop, this);
        worker_ = std::move(t);
        worker_started_ = true;
    }
}

void StageModuleCache::RemoveInflightLocked(const std::shared_ptr<Entry> &target) {
    for (auto it = inflight_.begin(); it != inflight_.end(); ++it) {
        if (it->second == target) {
            inflight_.erase(it);
            return;
        }
    }
}

void StageModuleCache::StopWorkerForExit(bool bounded_for_process_exit,
                                         std::chrono::milliseconds exit_timeout) {
    stopping_.store(true, std::memory_order_release);
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        for (const auto &job : pending_) {
            if (job->entry->state == EntryState::Pending) {
                job->entry->state = EntryState::Aborted;
                job->entry->resolved_status = StageCacheStatus::STOPPED;
            }
        }
        pending_.clear();
        for (const auto &it : inflight_) {
            if (it.second->state == EntryState::Pending) {
                it.second->state = EntryState::Aborted;
                it.second->resolved_status = StageCacheStatus::STOPPED;
            }
        }
        inflight_.clear();
        if (worker_.joinable()) {
            to_join = std::move(worker_);
        }
    }
    work_cv_.notify_all();
    done_cv_.notify_all();

    if (!to_join.joinable()) {
        if (!bounded_for_process_exit) {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [&] { return !worker_started_ || worker_exited_; });
        }
        return;
    }
    if (bounded_for_process_exit) {
        std::unique_lock<std::mutex> lk(mu_);
        const bool exited = done_cv_.wait_for(lk, exit_timeout, [&] { return worker_exited_; });
        lk.unlock();
        if (!exited) {
            to_join.detach();
            return;
        }
    }
    to_join.join();
}

void StageModuleCache::Clear(bool clear_disk) {
    // Set bypass-seed state unconditionally so Clear() honors B5 contract: subsequent
    // async lookups after Clear() observe MISS_ENQUEUED rather than read-only seed hits.
    seed_bypassed_.store(true, std::memory_order_release);

    CompletedLru retired(capacity_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++generation_;
        for (const auto &job : pending_) {
            if (job->entry->state == EntryState::Pending) {
                job->entry->state = EntryState::Aborted;
                job->entry->resolved_status = StageCacheStatus::MISS_ENQUEUED;
            }
        }
        pending_.clear();
        for (const auto &it : inflight_) {
            if (it.second->state == EntryState::Pending) {
                it.second->state = EntryState::Aborted;
                it.second->resolved_status = StageCacheStatus::MISS_ENQUEUED;
            }
        }
        inflight_.clear();
        completed_.Swap(retired);
        stats_.resident_modules = 0u;
    }
    done_cv_.notify_all();
    // `retired` modules are released here outside mu_.
    retired.Clear();

    if (clear_disk && callbacks_.clear_disk) {
        std::lock_guard<std::mutex> disk_lk(disk_io_mu_);
        try {
            callbacks_.clear_disk();
        } catch (...) {
            return;
        }
    }
}

void StageModuleCache::ResetSeedBypass() noexcept {
    seed_bypassed_.store(false, std::memory_order_release);
}

bool StageModuleCache::IsSeedBypassed() const noexcept {
    return seed_bypassed_.load(std::memory_order_acquire);
}

StageCacheStats StageModuleCache::Stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    StageCacheStats out = stats_;
    out.pending_jobs = static_cast<uint32_t>(pending_.size() + (worker_active_ ? 1u : 0u));
    return out;
}

StageCacheStatus StageModuleCache::LookupOrEnqueueAsync(const StageCompileRequest &req,
                                                        StageModuleHandle &module_out,
                                                        bool allow_seed) {
    return LookupImpl(req, module_out, /*block=*/false, allow_seed);
}

StageCacheStatus StageModuleCache::LookupOrCompileSync(const StageCompileRequest &req,
                                                       StageModuleHandle &module_out,
                                                       bool allow_seed) {
    return LookupImpl(req, module_out, /*block=*/true, allow_seed);
}

StageModuleHandle StageModuleCache::CompileAndLoad(const StageCompileRequest &req,
                                                   std::vector<uint8_t> &binary_out,
                                                   uint64_t &compile_us_out) noexcept {
    binary_out.clear();
    compile_us_out = 0ULL;
    if (!callbacks_.compile_to_binary || !callbacks_.load_binary ||
        stopping_.load(std::memory_order_acquire)) {
        return {};
    }
    const auto t0 = SteadyClock::now();
    try {
        if (!callbacks_.compile_to_binary(req, binary_out, stopping_) || binary_out.empty()) {
            binary_out.clear();
            compile_us_out = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0)
                    .count());
            return {};
        }
        if (stopping_.load(std::memory_order_acquire)) {
            binary_out.clear();
            return {};
        }
        StageModuleHandle mod = callbacks_.load_binary(req.key, binary_out, stopping_);
        compile_us_out = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0)
                .count());
        if (!mod) {
            binary_out.clear();
            return {};
        }
        return mod;
    } catch (...) {
        binary_out.clear();
        compile_us_out = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0)
                .count());
        return {};
    }
}

void StageModuleCache::PersistBinaryIfCurrent(const StageCacheKey &key,
                                              uint64_t gen,
                                              const std::vector<uint8_t> &binary) noexcept {
    if (!callbacks_.store_disk || binary.empty() || stopping_.load(std::memory_order_acquire)) {
        return;
    }
    // Lock order strictly disk_io_mu_ -> mu_. Serializes against Clear(true) so a stale
    // pre-Clear() compilation can never resurrect a .bin file after Clear(true) completes.
    std::lock_guard<std::mutex> disk_lk(disk_io_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || gen != generation_) return;
    }
    try {
        (void)callbacks_.store_disk(key, binary);
    } catch (...) {
        return;
    }
}

StageCacheStatus StageModuleCache::PublishCompiled(const StageCacheKey &key,
                                                   const std::shared_ptr<Entry> &entry,
                                                   uint64_t gen,
                                                   StageModuleHandle mod,
                                                   uint64_t compile_us,
                                                   bool from_sync,
                                                   bool clear_worker_active,
                                                   StageModuleHandle &module_out) {
    module_out.reset();
    std::shared_ptr<Entry> retired;
    StageModuleHandle discard_mod;
    StageCacheStatus status = StageCacheStatus::COMPILE_FAILED;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (clear_worker_active) {
            worker_active_ = false;
        }
        if (stop_ || gen != generation_) {
            RemoveInflightLocked(entry);
            if (entry->state == EntryState::Pending) {
                entry->state = EntryState::Aborted;
                entry->resolved_status =
                    stop_ ? StageCacheStatus::STOPPED : StageCacheStatus::MISS_ENQUEUED;
            }
            discard_mod = std::move(mod);
            status = stop_ ? StageCacheStatus::STOPPED : StageCacheStatus::MISS_ENQUEUED;
        } else {
            RemoveInflightLocked(entry);
            stats_.total_compile_us += compile_us;
            if (mod) {
                entry->module = mod;
                entry->state = EntryState::Ready;
                entry->resolved_status =
                    from_sync ? StageCacheStatus::COMPILED_SYNC : StageCacheStatus::HIT_MEM;
                ++stats_.compile_ok;
                if (capacity_ > 0u) {
                    try {
                        retired = completed_.Put(key, entry);
                        if (retired) {
                            ++stats_.evictions;
                            if (retired->module && stats_.resident_modules > 0u) {
                                --stats_.resident_modules;
                            }
                        }
                        ++stats_.resident_modules;
                    } catch (...) {
                        // OOM on LRU insert: still return loaded module cleanly.
                    }
                }
                module_out = std::move(mod);
                status = entry->resolved_status;
            } else {
                entry->state = EntryState::Failed;
                entry->resolved_status = StageCacheStatus::COMPILE_FAILED;
                ++stats_.compile_errors;
                if (capacity_ > 0u) {
                    try {
                        retired = completed_.Put(key, entry);
                        if (retired) {
                            ++stats_.evictions;
                            if (retired->module && stats_.resident_modules > 0u) {
                                --stats_.resident_modules;
                            }
                        }
                    } catch (...) {
                        // Ignore OOM on negative-cache insert.
                    }
                }
                status = StageCacheStatus::COMPILE_FAILED;
            }
        }
    }
    done_cv_.notify_all();
    // Release any evicted or discarded handle outside mu_.
    retired.reset();
    discard_mod.reset();
    return status;
}

StageCacheStatus StageModuleCache::LookupImpl(const StageCompileRequest &req,
                                              StageModuleHandle &module_out,
                                              bool block,
                                              bool allow_seed) {
    module_out.reset();
    for (int attempt = 0; attempt < 8; ++attempt) {
        std::shared_ptr<Entry> entry;
        std::shared_ptr<Job> stolen_job;
        uint64_t gen = 0ULL;
        bool run_disk_then_compile = false;
        bool effective_allow_seed = false;

        {
            std::unique_lock<std::mutex> lk(mu_);
            if (stop_) return StageCacheStatus::STOPPED;

            if (auto cached = completed_.Get(req.key)) {
                if (cached->state == EntryState::Ready && cached->module) {
                    ++stats_.hits;
                    module_out = cached->module;
                    return StageCacheStatus::HIT_MEM;
                }
                if (cached->state == EntryState::Failed) {
                    return StageCacheStatus::COMPILE_FAILED;
                }
            }

            std::shared_ptr<Entry> existing;
            for (const auto &it : inflight_) {
                if (it.first == req.key) {
                    existing = it.second;
                    break;
                }
            }

            if (existing) {
                if (!block) {
                    ++stats_.async_deduped;
                    return StageCacheStatus::MISS_ENQUEUED;
                }
                // Steal unstarted queued job so sync callers never stall behind slow queue entries.
                for (auto pit = pending_.begin(); pit != pending_.end(); ++pit) {
                    if ((*pit)->entry == existing) {
                        stolen_job = std::move(*pit);
                        pending_.erase(pit);
                        break;
                    }
                }
                if (!stolen_job) {
                    ++existing->sync_waiters;
                    done_cv_.wait(lk, [&] { return existing->state != EntryState::Pending; });
                    --existing->sync_waiters;
                    if (existing->state == EntryState::Ready && existing->module) {
                        module_out = existing->module;
                        return existing->resolved_status;
                    }
                    if (existing->state == EntryState::Failed) {
                        return StageCacheStatus::COMPILE_FAILED;
                    }
                    if (stop_) return StageCacheStatus::STOPPED;
                    continue;
                }
            } else {
                ++stats_.misses;
                entry = std::make_shared<Entry>();
                gen = generation_;
                effective_allow_seed =
                    allow_seed && !seed_bypassed_.load(std::memory_order_acquire);
                inflight_.emplace_back(req.key, entry);
                run_disk_then_compile = true;
            }
        }

        if (stolen_job) {
            std::vector<uint8_t> binary;
            uint64_t compile_us = 0ULL;
            StageModuleHandle mod = CompileAndLoad(stolen_job->req, binary, compile_us);
            if (mod) PersistBinaryIfCurrent(stolen_job->req.key, stolen_job->generation, binary);
            const StageCacheStatus st = PublishCompiled(
                stolen_job->req.key, stolen_job->entry, stolen_job->generation, std::move(mod),
                compile_us, /*from_sync=*/true, /*clear_worker_active=*/false, module_out);
            if (st == StageCacheStatus::MISS_ENQUEUED &&
                !stopping_.load(std::memory_order_acquire)) {
                continue;
            }
            return st;
        }

        if (!run_disk_then_compile) return StageCacheStatus::STOPPED;

        // Synchronous fast persistent user-disk / read-only seed lookup outside mu_.
        StageModuleHandle disk_mod;
        bool from_seed = false;
        if (callbacks_.load_disk_or_seed && callbacks_.load_binary &&
            !stopping_.load(std::memory_order_acquire)) {
            try {
                std::vector<uint8_t> bytes;
                if (callbacks_.load_disk_or_seed(req.key, effective_allow_seed, bytes, from_seed) &&
                    !bytes.empty() && !stopping_.load(std::memory_order_acquire)) {
                    disk_mod = callbacks_.load_binary(req.key, bytes, stopping_);
                }
            } catch (...) {
                disk_mod.reset();
            }
        }

        if (disk_mod) {
            std::shared_ptr<Entry> retired;
            StageModuleHandle discard_mod;
            bool retry_after_clear = false;
            StageCacheStatus hit_status =
                from_seed ? StageCacheStatus::HIT_SEED : StageCacheStatus::HIT_DISK;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stop_ || gen != generation_) {
                    RemoveInflightLocked(entry);
                    if (entry->state == EntryState::Pending) {
                        entry->state = EntryState::Aborted;
                        entry->resolved_status =
                            stop_ ? StageCacheStatus::STOPPED : StageCacheStatus::MISS_ENQUEUED;
                    }
                    discard_mod = std::move(disk_mod);
                    retry_after_clear = (block && !stop_);
                    hit_status =
                        stop_ ? StageCacheStatus::STOPPED : StageCacheStatus::MISS_ENQUEUED;
                } else {
                    RemoveInflightLocked(entry);
                    entry->module = disk_mod;
                    entry->state = EntryState::Ready;
                    entry->resolved_status = hit_status;
                    if (from_seed) {
                        ++stats_.seed_hits;
                    } else {
                        ++stats_.disk_hits;
                    }
                    if (capacity_ > 0u) {
                        try {
                            retired = completed_.Put(req.key, entry);
                            if (retired) {
                                ++stats_.evictions;
                                if (retired->module && stats_.resident_modules > 0u) {
                                    --stats_.resident_modules;
                                }
                            }
                            ++stats_.resident_modules;
                        } catch (...) {
                            // OOM on LRU insert: still return loaded module cleanly.
                        }
                    }
                    module_out = std::move(disk_mod);
                }
            }
            done_cv_.notify_all();
            retired.reset();
            discard_mod.reset();
            if (retry_after_clear) continue;
            return hit_status;
        }

        // Disk & seed miss: enqueue bounded async compile or compile inline when sync.
        bool compile_inline = false;
        bool retry_after_clear = false;
        bool notify_done = false;
        StageCacheStatus early_status = StageCacheStatus::MISS_ENQUEUED;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) {
                RemoveInflightLocked(entry);
                if (entry->state == EntryState::Pending) {
                    entry->state = EntryState::Aborted;
                    entry->resolved_status = StageCacheStatus::STOPPED;
                }
                early_status = StageCacheStatus::STOPPED;
                notify_done = true;
            } else if (gen != generation_) {
                retry_after_clear = block;
                early_status = StageCacheStatus::MISS_ENQUEUED;
                if (!block) notify_done = true;
            } else if (!block) {
                const std::size_t active_q = pending_.size() + (worker_active_ ? 1u : 0u);
                if (max_pending_ == 0u || active_q >= max_pending_) {
                    RemoveInflightLocked(entry);
                    entry->state = EntryState::Aborted;
                    entry->resolved_status = StageCacheStatus::MISS_QUEUE_FULL;
                    early_status = StageCacheStatus::MISS_QUEUE_FULL;
                    notify_done = true;
                } else {
                    try {
                        auto job = std::make_shared<Job>(Job{req, entry, gen});
                        EnsureWorkerStartedLocked();
                        if (entry->sync_waiters > 0u) {
                            pending_.push_front(std::move(job));
                        } else {
                            pending_.push_back(std::move(job));
                        }
                        ++stats_.async_enqueued;
                        early_status = StageCacheStatus::MISS_ENQUEUED;
                    } catch (...) {
                        RemoveInflightLocked(entry);
                        entry->state = EntryState::Aborted;
                        entry->resolved_status = StageCacheStatus::COMPILE_FAILED;
                        early_status = StageCacheStatus::COMPILE_FAILED;
                        notify_done = true;
                    }
                }
            } else {
                compile_inline = true;
            }
        }

        if (notify_done) {
            done_cv_.notify_all();
            return early_status;
        }
        if (retry_after_clear) continue;
        if (!compile_inline) {
            work_cv_.notify_one();
            return early_status;
        }

        std::vector<uint8_t> binary;
        uint64_t compile_us = 0ULL;
        StageModuleHandle mod = CompileAndLoad(req, binary, compile_us);
        if (mod) PersistBinaryIfCurrent(req.key, gen, binary);
        const StageCacheStatus st = PublishCompiled(
            req.key, entry, gen, std::move(mod), compile_us,
            /*from_sync=*/true, /*clear_worker_active=*/false, module_out);
        if (st == StageCacheStatus::MISS_ENQUEUED &&
            !stopping_.load(std::memory_order_acquire)) {
            continue;
        }
        return st;
    }
    return stopping_.load(std::memory_order_acquire) ? StageCacheStatus::STOPPED
                                                     : StageCacheStatus::COMPILE_FAILED;
}

void StageModuleCache::WorkerLoop() {
    try {
        WorkerLoopBody();
    } catch (...) {
        // Preserve noexcept-safe thread exit on unexpected host exceptions.
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        worker_active_ = false;
        worker_exited_ = true;
        // Notify while holding mu_ so a detached worker exiting during bounded teardown
        // never touches done_cv_ after a waiter observes worker_exited_ and destroys *this.
        done_cv_.notify_all();
    }
}

void StageModuleCache::WorkerLoopBody() {
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            work_cv_.wait(lk, [&] { return stop_ || !pending_.empty(); });
            if (stop_) return;
            job = std::move(pending_.front());
            pending_.pop_front();
            worker_active_ = true;
        }

        std::vector<uint8_t> binary;
        uint64_t compile_us = 0ULL;
        StageModuleHandle mod = CompileAndLoad(job->req, binary, compile_us);
        if (mod) PersistBinaryIfCurrent(job->req.key, job->generation, binary);
        StageModuleHandle ignored_out;
        (void)PublishCompiled(job->req.key, job->entry, job->generation, std::move(mod),
                              compile_us, /*from_sync=*/false, /*clear_worker_active=*/true,
                              ignored_out);
        ignored_out.reset();
    }
}

} // namespace tenzza::jit
