// SPDX-License-Identifier: Apache-2.0
// Unified thread-safe async + sync StageIR compiled-module cache implementation.
// Hardened with configurable compile-timeout + consecutive slow-compile circuit breaker,
// atomic current-generation telemetry snapshots, and deadlock-free process-exit teardown.

#include "stage_cache.hpp"
#include "jit_disk_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tenzza::jit {
namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr uint64_t kDefaultCompileTimeoutMs = 5000ULL;
constexpr uint64_t kMaxCompileTimeoutMs = 3600000ULL;
constexpr uint32_t kDefaultCircuitBreakerThreshold = 3u;
constexpr uint32_t kMaxCircuitBreakerThreshold = 100u;
constexpr uint64_t kDefaultCircuitBreakerCooldownMs = 30000ULL;
constexpr uint64_t kMaxCircuitBreakerCooldownMs = 3600000ULL;

bool ParseEnvUint64(const char *name, uint64_t &out) noexcept {
    const char *raw = std::getenv(name);
    if (!raw || !*raw) return false;
    while (*raw && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (!*raw || *raw == '-' || *raw == '+') return false;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(raw, &end, 10);
    if (end == raw) return false;
    while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0') return false;
    out = static_cast<uint64_t>(parsed);
    return true;
}

uint64_t EffectiveCompileTimeoutUs() noexcept {
    uint64_t ms = kDefaultCompileTimeoutMs;
    if (!ParseEnvUint64("TENZZA_JIT_COMPILE_TIMEOUT_MS", ms)) {
        return kDefaultCompileTimeoutMs * 1000ULL;
    }
    if (ms == 0ULL) return 0ULL;
    if (ms > kMaxCompileTimeoutMs) ms = kMaxCompileTimeoutMs;
    return ms * 1000ULL;
}

uint32_t EffectiveCircuitBreakerThreshold() noexcept {
    uint64_t val = kDefaultCircuitBreakerThreshold;
    if (!ParseEnvUint64("TENZZA_JIT_CIRCUIT_BREAKER_THRESHOLD", val)) {
        return kDefaultCircuitBreakerThreshold;
    }
    if (val == 0ULL) return 0u;
    if (val > kMaxCircuitBreakerThreshold) val = kMaxCircuitBreakerThreshold;
    return static_cast<uint32_t>(val);
}

uint64_t EffectiveCircuitBreakerCooldownMs() noexcept {
    uint64_t ms = kDefaultCircuitBreakerCooldownMs;
    if (!ParseEnvUint64("TENZZA_JIT_CIRCUIT_BREAKER_COOLDOWN_MS", ms)) {
        return kDefaultCircuitBreakerCooldownMs;
    }
    if (ms == 0ULL) return 1ULL;
    if (ms > kMaxCircuitBreakerCooldownMs) ms = kMaxCircuitBreakerCooldownMs;
    return ms;
}

uint64_t ElapsedUs(SteadyClock::time_point t0) noexcept {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        SteadyClock::now() - t0)
                        .count();
    return (us > 0) ? static_cast<uint64_t>(us) : 0ULL;
}

// Per-StageModuleCache internal state stored outside stage_cache.hpp to keep the header
// unchanged. All mutable fields except `snap_mu` / `snap_*` are owned by StageModuleCache::mu_.
// Lock ordering DAG: disk_io_mu_ -> mu_ -> snap_mu (and registry_mu is a pure leaf lock).
struct StageCacheAux {
    uint64_t worker_active_gen = 0ULL;
    std::vector<std::pair<const void *, uint64_t>> sync_in_flight;

    // Consecutive slow-compile / timeout circuit breaker state (owned by StageModuleCache::mu_).
    uint32_t consecutive_slow_compiles = 0u;
    bool circuit_open = false;
    bool half_open_probe_active = false;
    SteadyClock::time_point circuit_open_until{};
    std::vector<const void *> probe_entries;

    // Set inside StopWorkerForExit(bounded_for_process_exit=true) strictly before waiting or
    // detaching so no thread invokes driver cuModuleUnload() during process-exit teardown.
    // Non-immortal ~StageModuleCache() passes bounded_for_process_exit=false so unit tests
    // continue unloading cleanly with zero leaks.
    std::atomic<bool> exiting_for_process_exit{false};
    std::vector<StageModuleHandle> leaked_on_process_exit;

    // Atomic telemetry snapshot for lock-free/leaf-lock reads from stage_runtime.cpp.
    mutable std::mutex snap_mu;
    StageCacheStats snap_stats{};
    uint32_t snap_current_gen_pending = 0u;
    std::function<bool(const StageCacheKey &, StageModuleHandle &)> try_lookup_mem;
    std::function<StageCacheStatus(const StageCacheKey &, bool, StageModuleHandle &)>
        try_lookup_hit_only;
};

struct StageCacheAuxRegistry {
    std::mutex mu;
    std::unordered_map<const StageModuleCache *, std::shared_ptr<StageCacheAux>> by_cache;
};

// Process-immortal registry so detached threads or immortal StageModuleCache singletons never
// touch a destroyed static map during _dl_fini(). Non-immortal instances erase themselves in
// ~StageModuleCache().
StageCacheAuxRegistry &AuxRegistry() {
    static StageCacheAuxRegistry *const reg = new StageCacheAuxRegistry();
    return *reg;
}

std::shared_ptr<StageCacheAux> GetOrCreateAux(const StageModuleCache *cache) {
    auto &reg = AuxRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.by_cache.find(cache);
    if (it != reg.by_cache.end()) return it->second;
    auto aux = std::make_shared<StageCacheAux>();
    reg.by_cache.emplace(cache, aux);
    return aux;
}

std::shared_ptr<StageCacheAux> FindAux(const StageModuleCache *cache) noexcept {
    try {
        auto &reg = AuxRegistry();
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.by_cache.find(cache);
        return (it != reg.by_cache.end()) ? it->second : nullptr;
    } catch (...) {
        return nullptr;
    }
}

void EraseAux(const StageModuleCache *cache) noexcept {
    try {
        auto &reg = AuxRegistry();
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.by_cache.erase(cache);
    } catch (...) {
        return;
    }
}

bool ErasePointer(std::vector<const void *> &vec, const void *ptr) noexcept {
    for (auto it = vec.begin(); it != vec.end(); ++it) {
        if (*it == ptr) {
            vec.erase(it);
            return true;
        }
    }
    return false;
}

void EraseSyncInFlight(std::vector<std::pair<const void *, uint64_t>> &vec,
                       const void *ptr) noexcept {
    for (auto it = vec.begin(); it != vec.end(); ++it) {
        if (it->first == ptr) {
            vec.erase(it);
            return;
        }
    }
}

void UpdateAuxSnapshotLocked(StageCacheAux &aux,
                             const StageCacheStats &stats,
                             std::size_t pending_size,
                             bool worker_active,
                             uint64_t generation,
                             bool stop) noexcept {
    uint32_t current_gen_sync = 0u;
    for (const auto &sp : aux.sync_in_flight) {
        if (sp.second == generation) ++current_gen_sync;
    }
    const uint32_t pending_u32 = static_cast<uint32_t>(pending_size);
    const uint32_t total_sync = static_cast<uint32_t>(aux.sync_in_flight.size());
    const uint32_t total_pending = pending_u32 + (worker_active ? 1u : 0u) + total_sync;
    const uint32_t cur_gen_worker =
        (worker_active && aux.worker_active_gen == generation) ? 1u : 0u;
    const uint32_t cur_gen_pending =
        stop ? 0u : (pending_u32 + cur_gen_worker + current_gen_sync);

    std::lock_guard<std::mutex> slk(aux.snap_mu);
    aux.snap_stats = stats;
    aux.snap_stats.pending_jobs = total_pending;
    aux.snap_current_gen_pending = cur_gen_pending;
}

void ResetCircuitBreakerLocked(StageCacheAux &aux) noexcept {
    aux.consecutive_slow_compiles = 0u;
    aux.circuit_open = false;
    aux.half_open_probe_active = false;
    aux.circuit_open_until = SteadyClock::time_point{};
    aux.probe_entries.clear();
}

} // namespace

// Internal cross-TU telemetry reader used by stage_runtime.cpp::GetStageJitStats() to obtain
// an atomic snapshot of StageCacheStats + current-generation active/pending jobs.
void ReadStageCacheTelemetrySnapshot(const StageModuleCache &cache,
                                     StageCacheStats &stats_out,
                                     uint32_t &current_gen_pending_out) noexcept {
    stats_out = {};
    current_gen_pending_out = 0u;
    if (auto aux = FindAux(&cache)) {
        std::lock_guard<std::mutex> slk(aux->snap_mu);
        stats_out = aux->snap_stats;
        current_gen_pending_out = aux->snap_current_gen_pending;
        return;
    }
    try {
        stats_out = cache.Stats();
        current_gen_pending_out = stats_out.pending_jobs;
    } catch (...) {
        stats_out = {};
        current_gen_pending_out = 0u;
    }
}

// Fast cross-TU RAM-only lookup used by stage_runtime.cpp::AcquireStageModule() to avoid
// redundant disk I/O on hot in-memory hits without modifying stage_cache.hpp.
bool TryStageCacheMemLookup(StageModuleCache &cache,
                            const StageCacheKey &key,
                            StageModuleHandle &module_out) noexcept {
    module_out.reset();
    auto aux = FindAux(&cache);
    if (!aux || !aux->try_lookup_mem) return false;
    try {
        return aux->try_lookup_mem(key, module_out);
    } catch (...) {
        module_out.reset();
        return false;
    }
}

// Single-read RAM -> disk/seed hit-only lookup (never enqueues async compilation).
StageCacheStatus TryStageCacheHitOnlyLookup(StageModuleCache &cache, const StageCacheKey &key,
                                            bool allow_seed, StageModuleHandle &module_out) noexcept {
    module_out.reset();
    auto aux = FindAux(&cache);
    if (!aux || !aux->try_lookup_hit_only) return StageCacheStatus::STOPPED;
    try { return aux->try_lookup_hit_only(key, allow_seed, module_out); }
    catch (...) { module_out.reset(); return StageCacheStatus::STOPPED; }
}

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
      completed_(capacity) {
    auto aux = GetOrCreateAux(this);
    aux->try_lookup_mem = [this, aux_ptr = aux.get()](const StageCacheKey &key,
                                                      StageModuleHandle &mod_out) -> bool {
        mod_out.reset();
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) return false;
        if (auto cached = completed_.Get(key)) {
            if (cached->state == EntryState::Ready && cached->module) {
                ++stats_.hits;
                UpdateAuxSnapshotLocked(*aux_ptr, stats_, pending_.size(), worker_active_,
                                        generation_, stop_);
                mod_out = cached->module;
                return true;
            }
        }
        return false;
    };
    aux->try_lookup_hit_only = [this, aux_ptr = aux.get()](const StageCacheKey &key, bool allow_seed,
                                                           StageModuleHandle &mod_out) -> StageCacheStatus {
        mod_out.reset();
        uint64_t gen = 0ULL; bool eff_seed = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return StageCacheStatus::STOPPED;
            if (auto cached = completed_.Get(key)) {
                if (cached->state == EntryState::Ready && cached->module) {
                    ++stats_.hits; UpdateAuxSnapshotLocked(*aux_ptr, stats_, pending_.size(), worker_active_, generation_, stop_);
                    mod_out = cached->module; return StageCacheStatus::HIT_MEM;
                }
                if (cached->state == EntryState::Failed) return StageCacheStatus::COMPILE_FAILED;
            }
            gen = generation_; eff_seed = allow_seed && !seed_bypassed_.load(std::memory_order_acquire);
        }
        if (!callbacks_.load_disk_or_seed || !callbacks_.load_binary || stopping_.load(std::memory_order_acquire)) return StageCacheStatus::STOPPED;
        StageModuleHandle disk_mod; bool from_seed = false;
        try {
            std::vector<uint8_t> bytes;
            if (callbacks_.load_disk_or_seed(key, eff_seed, bytes, from_seed) && !bytes.empty() && !stopping_.load(std::memory_order_acquire))
                disk_mod = callbacks_.load_binary(key, bytes, stopping_);
        } catch (...) { disk_mod.reset(); }
        if (!disk_mod) return StageCacheStatus::STOPPED;
        const StageCacheStatus hit_st = from_seed ? StageCacheStatus::HIT_SEED : StageCacheStatus::HIT_DISK;
        std::shared_ptr<Entry> retired; StageModuleHandle discard_mod;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const bool is_stopping = stop_ || stopping_.load(std::memory_order_acquire);
            if (is_stopping || gen != generation_) {
                discard_mod = std::move(disk_mod);
                if (is_stopping && aux_ptr->exiting_for_process_exit.load(std::memory_order_acquire) && discard_mod) aux_ptr->leaked_on_process_exit.push_back(std::move(discard_mod));
                return StageCacheStatus::STOPPED;
            }
            if (auto cached = completed_.Get(key); cached && cached->state == EntryState::Ready && cached->module) {
                ++stats_.hits; UpdateAuxSnapshotLocked(*aux_ptr, stats_, pending_.size(), worker_active_, generation_, stop_);
                discard_mod = std::move(disk_mod); mod_out = cached->module; return StageCacheStatus::HIT_MEM;
            }
            auto entry = std::make_shared<Entry>(); entry->module = disk_mod; entry->state = EntryState::Ready; entry->resolved_status = hit_st;
            if (from_seed) ++stats_.seed_hits; else ++stats_.disk_hits;
            if (capacity_ > 0u) {
                try {
                    retired = completed_.Put(key, entry);
                    if (retired) { ++stats_.evictions; if (retired->module && stats_.resident_modules > 0u) --stats_.resident_modules; }
                    ++stats_.resident_modules;
                } catch (...) {}
            }
            mod_out = std::move(disk_mod); UpdateAuxSnapshotLocked(*aux_ptr, stats_, pending_.size(), worker_active_, generation_, stop_);
        }
        retired.reset(); discard_mod.reset(); return hit_st;
    };
    UpdateAuxSnapshotLocked(*aux, stats_, 0u, false, generation_, stop_);
}

StageModuleCache::~StageModuleCache() {
    StopWorkerForExit(/*bounded_for_process_exit=*/false);
    completed_.Clear();
    EraseAux(this);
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
    auto aux = FindAux(this);
    if (bounded_for_process_exit && aux) {
        aux->exiting_for_process_exit.store(true, std::memory_order_release);
    }
    stopping_.store(true, std::memory_order_release);
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        if (bounded_for_process_exit && aux) {
            aux->exiting_for_process_exit.store(true, std::memory_order_release);
        }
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
        if (aux) {
            ResetCircuitBreakerLocked(*aux);
            UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_, generation_,
                                    stop_);
        }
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
    if (stopping_.load(std::memory_order_acquire)) {
        return;
    }
    // Set bypass-seed state unconditionally so Clear() honors B5 contract: subsequent
    // async lookups after Clear() observe MISS_ENQUEUED rather than read-only seed hits.
    seed_bypassed_.store(true, std::memory_order_release);

    auto aux = GetOrCreateAux(this);
    CompletedLru retired(capacity_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) return;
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
        ResetCircuitBreakerLocked(*aux);
        UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_, generation_, stop_);
    }
    done_cv_.notify_all();
    // `retired` modules are released here outside mu_.
    retired.Clear();

    if (clear_disk && callbacks_.clear_disk && !stopping_.load(std::memory_order_acquire)) {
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
    auto aux = FindAux(this);
    std::lock_guard<std::mutex> lk(mu_);
    StageCacheStats out = stats_;
    const uint32_t sync_n = aux ? static_cast<uint32_t>(aux->sync_in_flight.size()) : 0u;
    out.pending_jobs =
        static_cast<uint32_t>(pending_.size()) + (worker_active_ ? 1u : 0u) + sync_n;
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
    const uint64_t timeout_us = EffectiveCompileTimeoutUs();
    const auto t0 = SteadyClock::now();
    try {
        if (!callbacks_.compile_to_binary(req, binary_out, stopping_) || binary_out.empty()) {
            binary_out.clear();
            compile_us_out = ElapsedUs(t0);
            return {};
        }
        const uint64_t compile_only_us = ElapsedUs(t0);
        if (stopping_.load(std::memory_order_acquire) ||
            (timeout_us > 0ULL && compile_only_us > timeout_us)) {
            binary_out.clear();
            compile_us_out = compile_only_us;
            return {};
        }
        StageModuleHandle mod = callbacks_.load_binary(req.key, binary_out, stopping_);
        compile_us_out = ElapsedUs(t0);
        if (!mod) {
            binary_out.clear();
            return {};
        }
        if (stopping_.load(std::memory_order_acquire)) {
            // Hand non-null `mod` to PublishCompiled with empty binary_out (skipping disk store)
            // so process-exit teardown can stash it under mu_ without invoking cuModuleUnload().
            binary_out.clear();
            return mod;
        }
        if (timeout_us > 0ULL && compile_us_out > timeout_us) {
            binary_out.clear();
            if (stopping_.load(std::memory_order_acquire)) {
                return mod;
            }
            return {};
        }
        return mod;
    } catch (...) {
        binary_out.clear();
        compile_us_out = ElapsedUs(t0);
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
    auto aux = GetOrCreateAux(this);
    std::shared_ptr<Entry> retired;
    StageModuleHandle discard_mod;
    StageCacheStatus status = StageCacheStatus::COMPILE_FAILED;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (clear_worker_active) {
            worker_active_ = false;
        }
        if (from_sync) {
            EraseSyncInFlight(aux->sync_in_flight, entry.get());
        }
        const bool was_probe = ErasePointer(aux->probe_entries, entry.get());
        const bool is_stopping = stop_ || stopping_.load(std::memory_order_acquire);

        if (is_stopping || gen != generation_) {
            RemoveInflightLocked(entry);
            if (entry->state == EntryState::Pending) {
                entry->state = EntryState::Aborted;
                entry->resolved_status =
                    is_stopping ? StageCacheStatus::STOPPED : StageCacheStatus::MISS_ENQUEUED;
            }
            if (was_probe) {
                aux->half_open_probe_active = false;
            }
            discard_mod = std::move(mod);
            if (is_stopping && aux->exiting_for_process_exit.load(std::memory_order_acquire) &&
                discard_mod) {
                aux->leaked_on_process_exit.push_back(std::move(discard_mod));
            }
            status = is_stopping ? StageCacheStatus::STOPPED : StageCacheStatus::MISS_ENQUEUED;
        } else {
            RemoveInflightLocked(entry);
            stats_.total_compile_us += compile_us;
            if (mod) {
                ResetCircuitBreakerLocked(*aux);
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
                const uint64_t timeout_us = EffectiveCompileTimeoutUs();
                const bool timed_out = (timeout_us > 0ULL && compile_us > timeout_us);
                if (timed_out) {
                    ++aux->consecutive_slow_compiles;
                }
                const uint32_t threshold = EffectiveCircuitBreakerThreshold();
                if (threshold == 0u) {
                    ResetCircuitBreakerLocked(*aux);
                } else if ((timed_out && aux->consecutive_slow_compiles >= threshold) ||
                           was_probe) {
                    aux->circuit_open = true;
                    aux->circuit_open_until =
                        SteadyClock::now() +
                        std::chrono::milliseconds(EffectiveCircuitBreakerCooldownMs());
                }
                if (was_probe) {
                    aux->half_open_probe_active = false;
                }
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
        UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_, generation_, stop_);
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
    auto aux = GetOrCreateAux(this);
    bool saw_clear_retry = false;

    for (int attempt = 0; attempt < 16; ++attempt) {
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
                    UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_,
                                            generation_, stop_);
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
                    UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_,
                                            generation_, stop_);
                    return StageCacheStatus::MISS_ENQUEUED;
                }
                // Steal unstarted queued job so sync callers never stall behind slow queue entries.
                for (auto pit = pending_.begin(); pit != pending_.end(); ++pit) {
                    if ((*pit)->entry == existing) {
                        try {
                            aux->sync_in_flight.emplace_back((*pit)->entry.get(),
                                                             (*pit)->generation);
                        } catch (...) {
                            // OOM growing sync_in_flight: leave pending_ intact and wait on worker.
                            break;
                        }
                        stolen_job = std::move(*pit);
                        pending_.erase(pit);
                        UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_,
                                                generation_, stop_);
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
                    saw_clear_retry = true;
                    continue;
                }
            } else {
                ++stats_.misses;
                entry = std::make_shared<Entry>();
                gen = generation_;
                effective_allow_seed =
                    allow_seed && !seed_bypassed_.load(std::memory_order_acquire);
                inflight_.emplace_back(req.key, entry);
                UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_, generation_,
                                        stop_);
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
                saw_clear_retry = true;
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
                const bool is_stopping = stop_ || stopping_.load(std::memory_order_acquire);
                if (is_stopping || gen != generation_) {
                    RemoveInflightLocked(entry);
                    if (entry->state == EntryState::Pending) {
                        entry->state = EntryState::Aborted;
                        entry->resolved_status =
                            is_stopping ? StageCacheStatus::STOPPED
                                        : StageCacheStatus::MISS_ENQUEUED;
                    }
                    discard_mod = std::move(disk_mod);
                    if (is_stopping &&
                        aux->exiting_for_process_exit.load(std::memory_order_acquire) &&
                        discard_mod) {
                        aux->leaked_on_process_exit.push_back(std::move(discard_mod));
                    }
                    retry_after_clear = (block && !is_stopping);
                    hit_status =
                        is_stopping ? StageCacheStatus::STOPPED : StageCacheStatus::MISS_ENQUEUED;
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
                UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_, generation_,
                                        stop_);
            }
            done_cv_.notify_all();
            retired.reset();
            discard_mod.reset();
            if (retry_after_clear) {
                saw_clear_retry = true;
                continue;
            }
            return hit_status;
        }

        // Disk & seed miss: apply slow-compile circuit breaker, then enqueue bounded async
        // compile or compile inline when sync.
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
            } else {
                bool allow_compile = true;
                bool register_probe = false;
                if (aux->circuit_open) {
                    if (EffectiveCircuitBreakerThreshold() == 0u) {
                        aux->circuit_open = false;
                        aux->half_open_probe_active = false;
                    } else if (!aux->half_open_probe_active &&
                               SteadyClock::now() >= aux->circuit_open_until) {
                        aux->half_open_probe_active = true;
                        register_probe = true;
                    } else {
                        allow_compile = false;
                    }
                }

                if (!allow_compile) {
                    RemoveInflightLocked(entry);
                    entry->state = EntryState::Aborted;
                    entry->resolved_status =
                        block ? StageCacheStatus::COMPILE_FAILED
                              : StageCacheStatus::MISS_QUEUE_FULL;
                    early_status = entry->resolved_status;
                    notify_done = true;
                } else if (!block) {
                    const std::size_t active_q = pending_.size() + (worker_active_ ? 1u : 0u);
                    if (max_pending_ == 0u || active_q >= max_pending_) {
                        if (register_probe) {
                            aux->half_open_probe_active = false;
                        }
                        RemoveInflightLocked(entry);
                        entry->state = EntryState::Aborted;
                        entry->resolved_status = StageCacheStatus::MISS_QUEUE_FULL;
                        early_status = StageCacheStatus::MISS_QUEUE_FULL;
                        notify_done = true;
                    } else {
                        try {
                            auto job = std::make_shared<Job>(Job{req, entry, gen});
                            EnsureWorkerStartedLocked();
                            if (register_probe) {
                                aux->probe_entries.push_back(entry.get());
                            }
                            if (entry->sync_waiters > 0u) {
                                pending_.push_front(std::move(job));
                            } else {
                                pending_.push_back(std::move(job));
                            }
                            ++stats_.async_enqueued;
                            early_status = StageCacheStatus::MISS_ENQUEUED;
                        } catch (...) {
                            if (register_probe) {
                                ErasePointer(aux->probe_entries, entry.get());
                                aux->half_open_probe_active = false;
                            }
                            RemoveInflightLocked(entry);
                            entry->state = EntryState::Aborted;
                            entry->resolved_status = StageCacheStatus::COMPILE_FAILED;
                            early_status = StageCacheStatus::COMPILE_FAILED;
                            notify_done = true;
                        }
                    }
                } else {
                    try {
                        if (register_probe) {
                            aux->probe_entries.push_back(entry.get());
                        }
                        aux->sync_in_flight.emplace_back(entry.get(), gen);
                        compile_inline = true;
                    } catch (...) {
                        if (register_probe) {
                            ErasePointer(aux->probe_entries, entry.get());
                            aux->half_open_probe_active = false;
                        }
                        RemoveInflightLocked(entry);
                        entry->state = EntryState::Aborted;
                        entry->resolved_status = StageCacheStatus::COMPILE_FAILED;
                        early_status = StageCacheStatus::COMPILE_FAILED;
                        notify_done = true;
                    }
                }
            }
            UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_, generation_,
                                    stop_);
        }

        if (notify_done) {
            done_cv_.notify_all();
            return early_status;
        }
        if (retry_after_clear) {
            saw_clear_retry = true;
            continue;
        }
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
            saw_clear_retry = true;
            continue;
        }
        return st;
    }
    if (stopping_.load(std::memory_order_acquire)) return StageCacheStatus::STOPPED;
    return saw_clear_retry ? StageCacheStatus::MISS_QUEUE_FULL : StageCacheStatus::COMPILE_FAILED;
}

void StageModuleCache::WorkerLoop() {
    auto aux = FindAux(this);
    try {
        WorkerLoopBody();
    } catch (...) {
        // Preserve noexcept-safe thread exit on unexpected host exceptions.
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        worker_active_ = false;
        worker_exited_ = true;
        if (aux) {
            UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_, generation_,
                                    stop_);
        }
        // Notify while holding mu_ so a detached worker exiting during bounded teardown
        // never touches done_cv_ after a waiter observes worker_exited_ and destroys *this.
        done_cv_.notify_all();
    }
}

void StageModuleCache::WorkerLoopBody() {
    auto aux = GetOrCreateAux(this);
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            work_cv_.wait(lk, [&] { return stop_ || !pending_.empty(); });
            if (stop_) return;
            job = std::move(pending_.front());
            pending_.pop_front();
            worker_active_ = true;
            aux->worker_active_gen = job->generation;
            UpdateAuxSnapshotLocked(*aux, stats_, pending_.size(), worker_active_, generation_,
                                    stop_);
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
