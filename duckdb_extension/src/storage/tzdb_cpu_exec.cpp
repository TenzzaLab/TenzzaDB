// SPDX-License-Identifier: Apache-2.0
// Cost-based compressed-domain parallel CPU executor for small/pruned `.tzdb` queries.
// Strict -std=c++11; zero GPU library loads; zero patches to third_party/duckdb.

#include "storage/tzdb_cpu_exec.hpp"

#include "runtime/exec_internal.hpp"
#include "runtime/kernel_registry.hpp"
#include "runtime/legacy_scans/gpu_filtered_topn_grouped_scan_internal.hpp"
#include "runtime/table_cache_invalidation.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "tqex/execution/row_group_pruner.hpp"
#include "tqex_sort_c_api.h"

#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

namespace {

// ============================================================================
// Configuration & Hardware Cost Thresholds
// ============================================================================

static bool CpuFastPathEnabled() {
    const char *env = std::getenv("TQEX_TZDB_CPU_FAST_PATH");
    if (env && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    return true;
}

static bool CpuFastPathForceColdBudgets() {
    const char *env = std::getenv("TQEX_TZDB_CPU_FAST_PATH");
    if (env && std::strcmp(env, "force") == 0) {
        return true;
    }
    const char *force_env = std::getenv("TQEX_CPU_EXEC_FORCE");
    return force_env && force_env[0] == '1' && force_env[1] == '\0';
}

static bool CpuFastPathTraceEnabled() {
    const char *env = std::getenv("TQEX_TZDB_CPU_TRACE");
    return env && env[0] == '1' && env[1] == '\0';
}

static constexpr uint64_t kMiB = 1024ULL * 1024ULL;
// Cold-GPU avoidance budgets (applied when GPU runtime is not yet initialized).
static constexpr uint64_t kSmallUngroupedCompCap = 48ULL * kMiB;
static constexpr uint64_t kRleUngroupedCompCap = 200ULL * kMiB;
static constexpr uint64_t kSmallGroupedCompCap = 16ULL * kMiB;
static constexpr uint64_t kPrunedGroupedCompCap = 64ULL * kMiB;
static constexpr uint64_t kPrunedMaxRows = 4000000ULL;
// Warm-GPU steady-state budgets (applied when GPU runtime is already initialized and
// gpu_init_cost == 0): only ultra-tiny sub-millisecond plans stay on CPU while multi-MB
// scans execute concurrently across warm GPU streams.
static constexpr uint64_t kWarmCompCap = 2ULL * kMiB;
static constexpr uint64_t kWarmInnerCap = 8ULL * kMiB;
static constexpr uint64_t kWarmGroupedMaxRows = 500000ULL;
static constexpr int32_t kCpuPredIsNull = 100;
static constexpr int32_t kCpuPredIsNotNull = 101;

// ============================================================================
// Persistent Bounded Multi-Caller CPU Thread Pool (Lazy Spawn, Zero Busy-Spin)
// ============================================================================

class TzdbCpuPool {
public:
    static TzdbCpuPool &Instance() {
        static TzdbCpuPool pool;
        return pool;
    }

    size_t NumWorkers() const { return max_workers_; }

    void ParallelFor(size_t n, const std::function<void(size_t)> &fn) {
        if (n == 0u) return;
        if (n == 1u || max_workers_ == 0u || IsWorkerThread()) {
            for (size_t i = 0u; i < n; ++i) fn(i);
            return;
        }

        const size_t eff_threads = std::min<size_t>(max_workers_ + 1u, n);
        const size_t grain =
            (n >= eff_threads * 8u)
                ? std::min<size_t>(4u, std::max<size_t>(1u, n / (eff_threads * 8u)))
                : 1u;

        Job job(&fn, n, grain);
        bool run_inline = false;
        size_t wake_count = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) {
                run_inline = true;
            } else {
                const size_t need_workers = std::min<size_t>(max_workers_, n - 1u);
                EnsureWorkersLocked(need_workers);
                if (workers_.empty()) {
                    run_inline = true;
                } else {
                    job.queued = true;
                    active_jobs_.push_back(&job);
                    active_job_count_.store(active_jobs_.size(), std::memory_order_release);
                    wake_count = std::min<size_t>(need_workers, workers_.size());
                }
            }
        }
        if (run_inline) {
            for (size_t i = 0u; i < n; ++i) fn(i);
            return;
        }

        if (wake_count >= max_workers_) {
            cv_work_.notify_all();
        } else {
            for (size_t w = 0u; w < wake_count; ++w) {
                cv_work_.notify_one();
            }
        }

        // Calling thread always helps drain its own job (zero deadlock even if all
        // workers are busy servicing other concurrent callers).
        std::exception_ptr caller_exc;
        for (;;) {
            if (job.cancelled.load(std::memory_order_acquire)) break;
            const size_t start = job.next_item.fetch_add(grain, std::memory_order_relaxed);
            if (start >= n) break;
            const size_t end = std::min<size_t>(n, start + grain);
            try {
                for (size_t i = start; i < end; ++i) fn(i);
            } catch (...) {
                job.cancelled.store(true, std::memory_order_release);
                if (!caller_exc) caller_exc = std::current_exception();
                break;
            }
        }

        // Unlink job and wait until every worker currently executing a chunk of this
        // job has exited before the stack-allocated Job goes out of scope.
        std::exception_ptr worker_exc;
        {
            std::unique_lock<std::mutex> lk(mu_);
            UnlinkJobPtrLocked(&job);
            if (job.active_workers > 0u) {
                job.done_cv.wait(lk, [&]() { return job.active_workers == 0u; });
            }
            worker_exc = job.first_exception;
        }

        if (caller_exc) std::rethrow_exception(caller_exc);
        if (worker_exc) std::rethrow_exception(worker_exc);
    }

private:
    struct Job {
        const std::function<void(size_t)> *fn;
        size_t total_items;
        size_t grain;
        std::atomic<size_t> next_item;
        std::atomic<bool> cancelled;
        size_t active_workers; // guarded by mu_
        bool queued;           // guarded by mu_
        std::exception_ptr first_exception; // guarded by mu_
        std::condition_variable done_cv;

        Job(const std::function<void(size_t)> *f, size_t n, size_t g)
            : fn(f),
              total_items(n),
              grain(g),
              next_item(0u),
              cancelled(false),
              active_workers(0u),
              queued(false) {}
    };

    static size_t ComputeMaxWorkers() {
        size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
        if (hw < 2u) hw = 2u;
        return std::min<size_t>(19u, hw - 1u);
    }

    static bool &WorkerFlagSlot() {
        static thread_local bool in_worker = false;
        return in_worker;
    }

    static bool IsWorkerThread() { return WorkerFlagSlot(); }

    struct WorkerFlagGuard {
        WorkerFlagGuard() { WorkerFlagSlot() = true; }
        ~WorkerFlagGuard() { WorkerFlagSlot() = false; }
    };

    TzdbCpuPool()
        : stop_(false),
          max_workers_(ComputeMaxWorkers()),
          rr_cursor_(0u),
          active_job_count_(0u) {
        workers_.reserve(max_workers_);
    }

    ~TzdbCpuPool() {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            to_join.swap(workers_);
        }
        cv_work_.notify_all();
        for (size_t i = 0u; i < to_join.size(); ++i) {
            if (to_join[i].joinable()) to_join[i].join();
        }
    }

    void EnsureWorkersLocked(size_t need_workers) {
        const size_t target = std::min<size_t>(max_workers_, need_workers);
        while (workers_.size() < target) {
            try {
                workers_.emplace_back([this]() { WorkerLoop(); });
            } catch (...) {
                break;
            }
        }
    }

    void UnlinkJobAtLocked(size_t idx) {
        Job *j = active_jobs_[idx];
        j->queued = false;
        active_jobs_.erase(active_jobs_.begin() + static_cast<std::ptrdiff_t>(idx));
        active_job_count_.store(active_jobs_.size(), std::memory_order_release);
        if (active_jobs_.empty() || rr_cursor_ >= active_jobs_.size()) {
            rr_cursor_ = 0u;
        }
    }

    void UnlinkJobPtrLocked(Job *job) {
        if (!job->queued) return;
        for (size_t i = 0u; i < active_jobs_.size(); ++i) {
            if (active_jobs_[i] == job) {
                UnlinkJobAtLocked(i);
                return;
            }
        }
        job->queued = false;
    }

    void WorkerLoop() {
        WorkerFlagGuard worker_guard;
        for (;;) {
            Job *job = nullptr;
            size_t start = 0u;
            size_t end = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                for (;;) {
                    while (!active_jobs_.empty()) {
                        const size_t nj = active_jobs_.size();
                        if (rr_cursor_ >= nj) rr_cursor_ = 0u;
                        Job *cand = active_jobs_[rr_cursor_];
                        if (!cand->cancelled.load(std::memory_order_acquire)) {
                            const size_t s =
                                cand->next_item.fetch_add(cand->grain, std::memory_order_relaxed);
                            if (s < cand->total_items) {
                                job = cand;
                                start = s;
                                end = std::min<size_t>(cand->total_items, s + cand->grain);
                                rr_cursor_ = (rr_cursor_ + 1u) % nj;
                                ++job->active_workers;
                                break;
                            }
                        }
                        UnlinkJobAtLocked(rr_cursor_);
                    }
                    if (job != nullptr) break;
                    if (stop_) return;
                    cv_work_.wait(lk, [&]() { return stop_ || !active_jobs_.empty(); });
                }
            }

            std::exception_ptr caught;
            for (;;) {
                try {
                    for (size_t i = start; i < end; ++i) {
                        (*job->fn)(i);
                    }
                } catch (...) {
                    job->cancelled.store(true, std::memory_order_release);
                    caught = std::current_exception();
                    break;
                }
                if (job->cancelled.load(std::memory_order_acquire)) break;
                // Lock-free fast path when this is the sole active job in the pool.
                if (active_job_count_.load(std::memory_order_acquire) != 1u) {
                    break;
                }
                const size_t s = job->next_item.fetch_add(job->grain, std::memory_order_relaxed);
                if (s >= job->total_items) break;
                start = s;
                end = std::min<size_t>(job->total_items, s + job->grain);
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                if (caught && !job->first_exception) {
                    job->first_exception = caught;
                }
                --job->active_workers;
                if (job->active_workers == 0u && !job->queued) {
                    // Notify while holding mu_ so caller cannot destroy job before notify returns.
                    job->done_cv.notify_one();
                }
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    bool stop_;
    size_t max_workers_;
    size_t rr_cursor_;
    std::atomic<size_t> active_job_count_;
    std::vector<Job *> active_jobs_;
    std::vector<std::thread> workers_;
};

// ============================================================================
// Column-Indexed Flat Bounded Process-Wide CPU Inner-Chunk Cache (<= 512 MiB)
// ============================================================================

static size_t ComputeCpuChunkCacheBudget() {
    uint64_t host_ram = 16ULL * 1024ULL * 1024ULL * 1024ULL;
#if defined(__linux__) && defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_sz > 0) {
        host_ram = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
    }
#endif
    const uint64_t frac = host_ram / 8ULL;
    const uint64_t cap = 2048ULL * kMiB;
    const uint64_t floor_cap = 128ULL * kMiB;
    return static_cast<size_t>(std::max<uint64_t>(floor_cap, std::min<uint64_t>(cap, frac)));
}

struct ColCacheKey {
    uint64_t table_hash;
    uint32_t col_idx;

    bool operator==(const ColCacheKey &o) const {
        return table_hash == o.table_hash && col_idx == o.col_idx;
    }
};

struct ColCacheKeyHash {
    size_t operator()(const ColCacheKey &k) const {
        uint64_t h = k.table_hash ^ (static_cast<uint64_t>(k.col_idx) * 0x9E3779B97F4A7C15ULL);
        return static_cast<size_t>(tzdb_mix64(h));
    }
};

class TzdbCpuChunkCache {
public:
    static TzdbCpuChunkCache &Instance() {
        static TzdbCpuChunkCache cache;
        return cache;
    }

    void GetBatch(uint64_t th, uint32_t col_idx, uint32_t total_rgs,
                  const std::vector<uint32_t> &rg_ids, const TzdbTableHandle &tz,
                  std::vector<std::shared_ptr<const std::vector<uint8_t>>> &out,
                  std::vector<uint32_t> &miss_rgs, std::vector<size_t> &miss_pos) {
        const size_t n = rg_ids.size();
        // Inspect chunk descriptors outside mu_ so lazy per-column footer loading in
        // TzdbTableHandle never executes while holding the process-wide chunk cache mutex.
        std::vector<uint32_t> query_rgs;
        std::vector<size_t> query_pos;
        query_rgs.reserve(n);
        query_pos.reserve(n);
        for (size_t i = 0u; i < n; ++i) {
            const uint32_t rg = rg_ids[i];
            const TzdbChunkDesc &cd = tz.chunk(col_idx, rg);
            if (cd.validity_mode == TZDB_VAL_ALL_NULL ||
                (cd.inner_codec != TZDB_INNER_FIXED_REF_DELTA && cd.uncompressed_bytes == 0u) ||
                cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                continue;
            }
            query_rgs.push_back(rg);
            query_pos.push_back(i);
        }
        if (query_rgs.empty()) return;

        const ColCacheKey k{th, col_idx};
        std::lock_guard<std::mutex> lk(mu_);
        auto it = cols_.find(k);
        const std::vector<std::shared_ptr<const std::vector<uint8_t>>> *rgs_vec = nullptr;
        if (it != cols_.end()) {
            it->second.last_tick = ++tick_;
            rgs_vec = &it->second.rgs;
        }
        const size_t cached_rgs = rgs_vec ? rgs_vec->size() : 0u;
        for (size_t q = 0u; q < query_rgs.size(); ++q) {
            const uint32_t rg = query_rgs[q];
            const size_t pos = query_pos[q];
            if (rg < total_rgs && rg < cached_rgs && (*rgs_vec)[rg]) {
                out[pos] = (*rgs_vec)[rg];
            } else {
                miss_rgs.push_back(rg);
                miss_pos.push_back(pos);
            }
        }
    }

    void PutBatch(uint64_t th, uint32_t col_idx, uint32_t total_rgs,
                  const std::vector<uint32_t> &rgs,
                  const std::vector<std::shared_ptr<const std::vector<uint8_t>>> &ptrs) {
        if (rgs.empty() || rgs.size() != ptrs.size()) return;
        const ColCacheKey k{th, col_idx};
        std::vector<ColEntry> evicted;
        {
            std::lock_guard<std::mutex> lk(mu_);
            ColEntry &entry = cols_[k];
            if (entry.rgs.size() < total_rgs) {
                entry.rgs.resize(total_rgs);
            }
            entry.last_tick = ++tick_;
            const size_t per_col_cap =
                (budget_ >= 512ULL * kMiB)
                    ? std::max<size_t>(budget_ / 2u, static_cast<size_t>(256ULL * kMiB))
                    : budget_;
            for (size_t i = 0u; i < rgs.size(); ++i) {
                const uint32_t rg = rgs[i];
                const std::shared_ptr<const std::vector<uint8_t>> &p = ptrs[i];
                if (!p || rg >= total_rgs) continue;
                const size_t new_sz = p->size();
                if (new_sz > per_col_cap) continue;
                const size_t old_sz = entry.rgs[rg] ? entry.rgs[rg]->size() : 0u;
                if (entry.bytes - old_sz + new_sz > per_col_cap) continue;
                entry.rgs[rg] = p;
                entry.bytes = entry.bytes - old_sz + new_sz;
                total_bytes_ = total_bytes_ - old_sz + new_sz;
            }
            if (entry.bytes == 0u) {
                cols_.erase(k);
                return;
            }
            while (total_bytes_ > budget_) {
                auto victim = cols_.end();
                for (auto it = cols_.begin(); it != cols_.end(); ++it) {
                    if (it->first == k) continue;
                    if (victim == cols_.end() || it->second.last_tick < victim->second.last_tick) {
                        victim = it;
                    }
                }
                if (victim == cols_.end()) break;
                total_bytes_ -= victim->second.bytes;
                evicted.push_back(std::move(victim->second));
                cols_.erase(victim);
            }
        }
    }

private:
    struct ColEntry {
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> rgs;
        size_t bytes;
        uint64_t last_tick;

        ColEntry() : bytes(0u), last_tick(0ULL) {}
    };

    TzdbCpuChunkCache() : budget_(ComputeCpuChunkCacheBudget()), total_bytes_(0u), tick_(0ULL) {}

    std::mutex mu_;
    size_t budget_;
    size_t total_bytes_;
    uint64_t tick_;
    std::unordered_map<ColCacheKey, ColEntry, ColCacheKeyHash> cols_;
};

// ============================================================================
// Batch Coalesced Inner-Chunk Loader (Zero GPU Library Touch)
// ============================================================================

static bool LoadInnerChunksBatch(const TzdbTableHandle &tz, uint32_t col_idx,
                                 const std::vector<uint32_t> &rg_ids,
                                 std::vector<std::shared_ptr<const std::vector<uint8_t>>> &out,
                                 std::string &err) {
    const size_t n = rg_ids.size();
    out.assign(n, std::shared_ptr<const std::vector<uint8_t>>());
    if (n == 0u) return true;

    const uint64_t th = tz.table_hash();
    const uint32_t total_rgs = tz.rg_count();
    std::vector<uint32_t> miss_rgs;
    std::vector<size_t> miss_pos;
    miss_rgs.reserve(n);
    miss_pos.reserve(n);

    TzdbCpuChunkCache &cache = TzdbCpuChunkCache::Instance();
    cache.GetBatch(th, col_idx, total_rgs, rg_ids, tz, out, miss_rgs, miss_pos);

    if (miss_rgs.empty()) return true;

    std::vector<uint32_t> std_miss_rgs;
    std::vector<size_t> std_miss_pos;
    std::vector<uint32_t> ref_miss_rgs;
    std::vector<size_t> ref_miss_pos;
    std_miss_rgs.reserve(miss_rgs.size());
    std_miss_pos.reserve(miss_rgs.size());
    for (size_t m = 0u; m < miss_rgs.size(); ++m) {
        const uint32_t rg = miss_rgs[m];
        if (tz.chunk(col_idx, rg).inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
            ref_miss_rgs.push_back(rg);
            ref_miss_pos.push_back(miss_pos[m]);
        } else {
            std_miss_rgs.push_back(rg);
            std_miss_pos.push_back(miss_pos[m]);
        }
    }

    std::vector<uint32_t> cached_rgs;
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> cached_ptrs;
    cached_rgs.reserve(miss_rgs.size());
    cached_ptrs.reserve(miss_rgs.size());

    if (!std_miss_rgs.empty()) {
        std::vector<uint8_t> raw_buf;
        std::vector<uint64_t> raw_offs;
        if (!tz.ReadColumnChunks(col_idx, std_miss_rgs.data(),
                                 static_cast<uint32_t>(std_miss_rgs.size()), raw_buf, raw_offs,
                                 err)) {
            return false;
        }

        std::vector<std::shared_ptr<const std::vector<uint8_t>>> std_ptrs(std_miss_rgs.size());
        std::atomic<bool> failed(false);
        std::mutex err_mu;
        std::string first_err;
        TzdbCpuPool::Instance().ParallelFor(std_miss_rgs.size(), [&](size_t m) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = std_miss_rgs[m];
            const TzdbChunkDesc &cd = tz.chunk(col_idx, rg);
            std::shared_ptr<std::vector<uint8_t>> inner(
                new std::vector<uint8_t>(cd.uncompressed_bytes));
            const uint8_t *src = raw_buf.data() + raw_offs[m];
            std::string lerr;
            if (!DecompressTzdbOuterCpu(cd.outer_codec, src, cd.compressed_bytes, inner->data(),
                                        cd.uncompressed_bytes, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            std::shared_ptr<const std::vector<uint8_t>> cptr = inner;
            std_ptrs[m] = cptr;
            out[std_miss_pos[m]] = std::move(cptr);
        });

        if (failed.load(std::memory_order_acquire)) {
            err = first_err;
            return false;
        }
        for (size_t m = 0u; m < std_miss_rgs.size(); ++m) {
            cached_rgs.push_back(std_miss_rgs[m]);
            cached_ptrs.push_back(std::move(std_ptrs[m]));
        }
    }

    if (!ref_miss_rgs.empty()) {
        // Materialize TZDB_INNER_FIXED_REF_DELTA chunks once into TZDB_INNER_RAW_FIXED wire format
        // inside TzdbCpuChunkCache so hot runs avoid repeated disk I/O + ref-column decoding.
        const TzdbColSchema &sc = tz.col_schema(col_idx);
        const uint8_t eb = sc.type_width;
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> ref_ptrs(ref_miss_rgs.size());
        std::atomic<bool> failed(false);
        std::mutex err_mu;
        std::string first_err;
        TzdbCpuPool::Instance().ParallelFor(ref_miss_rgs.size(), [&](size_t m) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = ref_miss_rgs[m];
            const TzdbChunkDesc &cd = tz.chunk(col_idx, rg);
            const uint32_t n = cd.row_count;
            const size_t data_bytes = static_cast<size_t>(n) * static_cast<size_t>(eb);
            const size_t vwords =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? ((static_cast<size_t>(n) + 63u) / 64u) : 0u;
            const size_t vbytes = vwords * sizeof(uint64_t);
            const size_t aligned_data =
                (sizeof(TzdbInnerRawFixedHeader) + data_bytes + 7u) & ~static_cast<size_t>(7u);
            const size_t total_bytes =
                (vbytes > 0u) ? (aligned_data + vbytes)
                              : (sizeof(TzdbInnerRawFixedHeader) + data_bytes);
            std::shared_ptr<std::vector<uint8_t>> buf(new std::vector<uint8_t>(total_bytes, 0u));
            TzdbInnerRawFixedHeader hdr;
            std::memset(&hdr, 0, sizeof(hdr));
            hdr.num_rows = n;
            hdr.elem_bytes = eb;
            std::memcpy(buf->data(), &hdr, sizeof(hdr));
            uint64_t *vp =
                (vbytes > 0u) ? reinterpret_cast<uint64_t *>(buf->data() + aligned_data) : nullptr;
            std::string lerr;
            if (!tz.DecodeFixedRgCpu(col_idx, rg, buf->data() + sizeof(hdr), vp, lerr,
                                     /*prefer_direct=*/true, /*allow_parallel_blocks=*/false)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            std::shared_ptr<const std::vector<uint8_t>> cptr = buf;
            ref_ptrs[m] = cptr;
            out[ref_miss_pos[m]] = std::move(cptr);
        });
        if (failed.load(std::memory_order_acquire)) {
            err = first_err;
            return false;
        }
        for (size_t m = 0u; m < ref_miss_rgs.size(); ++m) {
            cached_rgs.push_back(ref_miss_rgs[m]);
            cached_ptrs.push_back(std::move(ref_ptrs[m]));
        }
    }

    cache.PutBatch(th, col_idx, total_rgs, cached_rgs, cached_ptrs);
    return true;
}

// ============================================================================
// Type, Predicate & Compressed-Domain Decode Helpers
// ============================================================================

static bool IsCpuSupportedFixedType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        return true;
    default:
        return false;
    }
}

static Value MakeTypedFixedValue(const LogicalType &t, int64_t v) {
    switch (t.id()) {
    case LogicalTypeId::BOOLEAN:
        return Value::BOOLEAN(v != 0LL);
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(static_cast<int8_t>(v));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(static_cast<int16_t>(v));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(static_cast<int32_t>(v));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(v);
    case LogicalTypeId::UTINYINT:
        return Value::UTINYINT(static_cast<uint8_t>(v));
    case LogicalTypeId::USMALLINT:
        return Value::USMALLINT(static_cast<uint16_t>(v));
    case LogicalTypeId::UINTEGER:
        return Value::UINTEGER(static_cast<uint32_t>(v));
    case LogicalTypeId::DATE:
        return Value::DATE(date_t(static_cast<int32_t>(v)));
    case LogicalTypeId::TIMESTAMP:
        return Value::TIMESTAMP(timestamp_t(v));
    case LogicalTypeId::TIMESTAMP_TZ:
        return Value::TIMESTAMPTZ(timestamp_tz_t(v));
    default:
        return Value::BIGINT(v);
    }
}

static inline int64_t ReadFixedElemAsI64(const uint8_t *p, uint8_t logical_type) {
    switch (logical_type) {
    case TZDB_TYPE_BOOL:
    case TZDB_TYPE_UINT8:
        return static_cast<int64_t>(*p);
    case TZDB_TYPE_INT8:
        return static_cast<int64_t>(*reinterpret_cast<const int8_t *>(p));
    case TZDB_TYPE_INT16: {
        int16_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case TZDB_TYPE_UINT16: {
        uint16_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_DATE: {
        int32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case TZDB_TYPE_UINT32: {
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS: {
        int64_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }
    default:
        return 0LL;
    }
}

static inline bool BitValid(const uint64_t *vbits, uint32_t row) {
    return ((vbits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

static inline bool EvalFixedPred(int32_t op, int32_t in_count, const int64_t vals[8], bool is_valid,
                                 int64_t v) {
    if (op == kCpuPredIsNull) return !is_valid;
    if (op == kCpuPredIsNotNull) return is_valid;
    if (!is_valid) return false;
    switch (op) {
    case tqex_gpu_store::RP_EQ: return v == vals[0];
    case tqex_gpu_store::RP_NE: return v != vals[0];
    case tqex_gpu_store::RP_LT: return v < vals[0];
    case tqex_gpu_store::RP_LE: return v <= vals[0];
    case tqex_gpu_store::RP_GT: return v > vals[0];
    case tqex_gpu_store::RP_GE: return v >= vals[0];
    case tqex_gpu_store::RP_IN:
        for (int32_t k = 0; k < in_count; ++k) {
            if (v == vals[k]) return true;
        }
        return false;
    default:
        return false;
    }
}

static inline bool IsFixedPredAlwaysTrueForRg(const TzdbChunkDesc &cd,
                                              const GpuFiltTopNPredItem &pi) {
    if (pi.op == kCpuPredIsNotNull) {
        return cd.validity_mode == TZDB_VAL_ALL_VALID;
    }
    if (pi.op == kCpuPredIsNull) {
        return cd.validity_mode == TZDB_VAL_ALL_NULL;
    }
    if (cd.validity_mode != TZDB_VAL_ALL_VALID || cd.zone_map.has_min_max == 0u ||
        cd.zone_map.is_floating || cd.zone_map.is_unsigned) {
        return false;
    }
    const int64_t mn = cd.zone_map.min_i64;
    const int64_t mx = cd.zone_map.max_i64;
    if (mn > mx) return false;
    switch (pi.op) {
    case tqex_gpu_store::RP_EQ:
        return mn == mx && mn == pi.vals[0];
    case tqex_gpu_store::RP_NE:
        return mx < pi.vals[0] || mn > pi.vals[0];
    case tqex_gpu_store::RP_LT:
        return mx < pi.vals[0];
    case tqex_gpu_store::RP_LE:
        return mx <= pi.vals[0];
    case tqex_gpu_store::RP_GT:
        return mn > pi.vals[0];
    case tqex_gpu_store::RP_GE:
        return mn >= pi.vals[0];
    case tqex_gpu_store::RP_IN: {
        if (mn != mx) return false;
        const int32_t cnt = (pi.in_count < 8) ? pi.in_count : 8;
        for (int32_t k = 0; k < cnt; ++k) {
            if (mn == pi.vals[k]) return true;
        }
        return false;
    }
    default:
        return false;
    }
}

static inline bool EvalCasePredOp(int32_t op, bool is_valid, int64_t v, int64_t cmp_val) {
    if (!is_valid) return false;
    switch (op) {
    case tqex_gpu_store::RP_EQ: return v == cmp_val;
    case tqex_gpu_store::RP_NE: return v != cmp_val;
    case tqex_gpu_store::RP_LT: return v < cmp_val;
    case tqex_gpu_store::RP_LE: return v <= cmp_val;
    case tqex_gpu_store::RP_GT: return v > cmp_val;
    case tqex_gpu_store::RP_GE: return v >= cmp_val;
    default: return false;
    }
}

static inline bool ByteSubstrContains(const uint8_t *hay, uint32_t hlen, const uint8_t *needle,
                                      uint32_t nlen) {
    if (nlen == 0u) return true;
    if (nlen > hlen) return false;
    const uint8_t first = needle[0];
    const uint32_t limit = hlen - nlen;
    uint32_t pos = 0u;
    while (pos <= limit) {
        const void *found = std::memchr(hay + pos, first, static_cast<size_t>(limit - pos + 1u));
        if (!found) return false;
        const uint32_t idx = static_cast<uint32_t>(static_cast<const uint8_t *>(found) - hay);
        if (nlen == 1u || std::memcmp(hay + idx + 1u, needle + 1u, nlen - 1u) == 0) {
            return true;
        }
        pos = idx + 1u;
    }
    return false;
}

static inline int CompareBytesLex(const uint8_t *a, uint32_t alen, const uint8_t *b,
                                  uint32_t blen) {
    const uint32_t m = std::min<uint32_t>(alen, blen);
    if (m > 0u) {
        const int cmp = std::memcmp(a, b, m);
        if (cmp != 0) return cmp;
    }
    return (alen < blen) ? -1 : ((alen > blen) ? 1 : 0);
}

static inline int64_t FloorDivI64(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r < 0LL) q -= 1LL;
    return q;
}

static inline int64_t EvalTemporalExpr(int32_t opcode, int64_t ts_us) {
    switch (opcode) {
    case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_SECOND:
        return FloorDivI64(ts_us, 1000000LL) * 1000000LL;
    case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE:
        return FloorDivI64(ts_us, 60000000LL) * 60000000LL;
    case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_HOUR:
        return FloorDivI64(ts_us, 3600000000LL) * 3600000000LL;
    case TQEX_EXPRESSION_OPCODE_DATE_TRUNC_DAY:
        return FloorDivI64(ts_us, 86400000000LL);
    case TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE: {
        const int64_t total_sec = FloorDivI64(ts_us, 1000000LL);
        int64_t rem = total_sec % 3600LL;
        if (rem < 0LL) rem += 3600LL;
        return rem / 60LL;
    }
    default:
        return ts_us;
    }
}

static bool DecodeFixedRgInnerToI64(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                                    const std::shared_ptr<const std::vector<uint8_t>> &inner_ptr,
                                    std::vector<int64_t> &vals, std::vector<uint64_t> &vbits,
                                    bool &all_valid, bool &all_null, std::string &err) {
    const TzdbChunkDesc &cd = tz.chunk(col_idx, rg_idx);
    const TzdbColSchema &sc = tz.col_schema(col_idx);
    const uint32_t n = cd.row_count;
    all_valid = (cd.validity_mode == TZDB_VAL_ALL_VALID);
    all_null = (cd.validity_mode == TZDB_VAL_ALL_NULL);
    vals.resize(n);
    if (all_null || n == 0u) {
        vbits.clear();
        return true;
    }
    const uint32_t vwords = all_valid ? 0u : ((n + 63u) / 64u);
    vbits.resize(vwords);
    uint64_t *vp = vwords ? vbits.data() : nullptr;

    const uint8_t eb = sc.type_width;
    std::vector<uint8_t> raw(static_cast<size_t>(n) * eb);
    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA && (!inner_ptr || inner_ptr->empty())) {
        if (!tz.DecodeFixedRgCpu(col_idx, rg_idx, raw.data(), vp, err)) return false;
    } else {
        if (!inner_ptr) {
            err = "missing inner fixed chunk buffer";
            return false;
        }
        TzdbChunkDesc cd_none = cd;
        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
            cd_none.inner_codec = static_cast<uint8_t>(TZDB_INNER_RAW_FIXED);
        }
        cd_none.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        cd_none.compressed_bytes = static_cast<uint32_t>(inner_ptr->size());
        if (!DecodeTzdbFixedChunkCpu(cd_none, sc, inner_ptr->data(), raw.data(), vp, err)) {
            return false;
        }
    }

    int64_t *dst = vals.data();
    switch (sc.logical_type) {
    case TZDB_TYPE_BOOL:
    case TZDB_TYPE_UINT8: {
        const uint8_t *s = raw.data();
        for (uint32_t i = 0u; i < n; ++i) dst[i] = static_cast<int64_t>(s[i]);
        break;
    }
    case TZDB_TYPE_INT8: {
        const int8_t *s = reinterpret_cast<const int8_t *>(raw.data());
        for (uint32_t i = 0u; i < n; ++i) dst[i] = static_cast<int64_t>(s[i]);
        break;
    }
    case TZDB_TYPE_INT16: {
        const int16_t *s = reinterpret_cast<const int16_t *>(raw.data());
        for (uint32_t i = 0u; i < n; ++i) dst[i] = static_cast<int64_t>(s[i]);
        break;
    }
    case TZDB_TYPE_UINT16: {
        const uint16_t *s = reinterpret_cast<const uint16_t *>(raw.data());
        for (uint32_t i = 0u; i < n; ++i) dst[i] = static_cast<int64_t>(s[i]);
        break;
    }
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_DATE: {
        const int32_t *s = reinterpret_cast<const int32_t *>(raw.data());
        for (uint32_t i = 0u; i < n; ++i) dst[i] = static_cast<int64_t>(s[i]);
        break;
    }
    case TZDB_TYPE_UINT32: {
        const uint32_t *s = reinterpret_cast<const uint32_t *>(raw.data());
        for (uint32_t i = 0u; i < n; ++i) dst[i] = static_cast<int64_t>(s[i]);
        break;
    }
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
        std::memcpy(dst, raw.data(), static_cast<size_t>(n) * sizeof(int64_t));
        break;
    default:
        err = "unsupported fixed logical type in tzdb CPU executor";
        return false;
    }
    return true;
}

// ============================================================================
// Parsed View over TZDB_INNER_VARCHAR_DICT_SUBSTREAM (Zero String Copies!)
// ============================================================================

struct DictSubstreamView {
    bool ok = false;
    uint32_t num_rows = 0u;
    uint32_t dict_entries = 0u;
    uint32_t total_dict_bytes = 0u;
    uint32_t empty_code = TZDB_NO_EMPTY_CODE;
    uint32_t code_bytes = 1u;
    uint8_t bytes_backwards = 0u;
    uint8_t ends_mode = 0u;
    const uint8_t *dict_ptr = nullptr;
    const uint8_t *codes_ptr = nullptr;
    // dict_starts[c], dict_lens[c] give exact slice inside dict_ptr for code c in [0..dict_entries)
    // (or inside fc_decoded_buf when ends_mode == 2).
    std::vector<uint32_t> dict_starts;
    std::vector<uint32_t> dict_lens;
    std::vector<uint8_t> fc_decoded_buf;

    inline uint32_t RowCode(uint32_t r) const {
        if (code_bytes == 1u) return codes_ptr[r];
        if (code_bytes == 2u) {
            return static_cast<uint32_t>(codes_ptr[r]) |
                   (static_cast<uint32_t>(codes_ptr[static_cast<size_t>(num_rows) + r]) << 8u);
        }
        return static_cast<uint32_t>(codes_ptr[r]) |
               (static_cast<uint32_t>(codes_ptr[static_cast<size_t>(num_rows) + r]) << 8u) |
               (static_cast<uint32_t>(codes_ptr[static_cast<size_t>(num_rows) * 2u + r]) << 16u);
    }

    inline const uint8_t *DictData(uint32_t code, uint32_t &len_out) const {
        len_out = dict_lens[code];
        const uint8_t *base = (ends_mode == 2u) ? fc_decoded_buf.data() : dict_ptr;
        return base + dict_starts[code];
    }
};

static bool ParseVarcharDictSubstream(const uint8_t *in, uint32_t in_len, uint32_t expected_rows,
                                      bool need_dict_offsets, DictSubstreamView &out) {
    out = DictSubstreamView();
    if (!in || in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
    TzdbInnerVarcharDictSubstreamHeader sh;
    std::memcpy(&sh, in, sizeof(sh));
    if (sh.num_rows != expected_rows || sh.dict_entries == 0u ||
        (sh.code_bytes != 1u && sh.code_bytes != 2u && sh.code_bytes != 3u)) {
        return false;
    }
    const uint32_t ends_padded = tzdb_align_up_u32(sh.ends_bytes, 8u);
    const uint32_t dict_payload_len = (sh.ends_mode == 2u) ? sh.fc_stream_bytes : sh.total_dict_bytes;
    const uint32_t dict_payload_padded = tzdb_align_up_u32(dict_payload_len, 8u);
    const uint64_t codes_bytes = static_cast<uint64_t>(sh.code_bytes) * expected_rows;
    const uint64_t off_ends = sizeof(sh);
    const uint64_t off_dict = off_ends + ends_padded;
    const uint64_t off_codes = off_dict + dict_payload_padded;
    if (off_codes + codes_bytes > in_len) return false;

    out.num_rows = expected_rows;
    out.dict_entries = sh.dict_entries;
    out.total_dict_bytes = sh.total_dict_bytes;
    out.empty_code = sh.empty_code;
    out.code_bytes = sh.code_bytes;
    out.bytes_backwards = sh.bytes_backwards;
    out.ends_mode = sh.ends_mode;
    out.dict_ptr = in + off_dict;
    out.codes_ptr = in + off_codes;

    if (!need_dict_offsets) {
        out.ok = true;
        return true;
    }

    const uint8_t *ends_ptr = in + off_ends;
    out.dict_starts.assign(sh.dict_entries, 0u);
    out.dict_lens.assign(sh.dict_entries, 0u);

    if (sh.ends_mode == 1u) {
        if (sh.ends_bytes < sh.dict_entries * 2u) return false;
        uint32_t cum = 0u;
        for (uint32_t c = 0u; c < sh.dict_entries; ++c) {
            uint16_t len16 = 0u;
            std::memcpy(&len16, ends_ptr + static_cast<size_t>(c) * 2u, 2u);
            const uint32_t l = static_cast<uint32_t>(len16);
            if (cum + l > sh.total_dict_bytes) return false;
            out.dict_lens[c] = l;
            if (sh.bytes_backwards == 1u) {
                cum += l;
                out.dict_starts[c] = sh.total_dict_bytes - cum;
            } else {
                out.dict_starts[c] = cum;
                cum += l;
            }
        }
    } else if (sh.ends_mode == 0u) {
        if (sh.ends_bytes < sh.dict_entries * 4u) return false;
        uint32_t prev = 0u;
        for (uint32_t c = 0u; c < sh.dict_entries; ++c) {
            const uint32_t end_c = tzdb_read_u32_le(ends_ptr + static_cast<size_t>(c) * 4u);
            if (end_c < prev || end_c > sh.total_dict_bytes) return false;
            const uint32_t l = end_c - prev;
            out.dict_lens[c] = l;
            out.dict_starts[c] = (sh.bytes_backwards == 1u) ? (sh.total_dict_bytes - end_c) : prev;
            prev = end_c;
        }
    } else if (sh.ends_mode == 2u && sh.bytes_backwards == 2u) {
        // 16-entry Front-Coded sorted dictionary
        const uint32_t ng = (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
        if (sh.ends_bytes < ng * 8u) return false;
        out.fc_decoded_buf.resize(sh.total_dict_bytes);
        const uint8_t *fc = in + off_dict;
        uint32_t out_pos = 0u;
        for (uint32_t g = 0u; g < ng; ++g) {
            uint32_t fpos = tzdb_read_u32_le(ends_ptr + static_cast<size_t>(g) * 4u);
            const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
            const uint32_t e_end = std::min<uint32_t>(sh.dict_entries, e_begin + TZDB_FC_RESTART_INTERVAL);
            uint32_t prev_start = 0u;
            uint32_t prev_len = 0u;
            for (uint32_t e = e_begin; e < e_end; ++e) {
                if (fpos + 2u > sh.fc_stream_bytes) return false;
                const uint32_t lcp = fc[fpos++];
                uint32_t slen = fc[fpos++];
                if (slen == 255u) {
                    if (fpos + 4u > sh.fc_stream_bytes) return false;
                    slen = tzdb_read_u32_le(fc + fpos);
                    fpos += 4u;
                }
                if (lcp > prev_len || fpos + slen > sh.fc_stream_bytes ||
                    out_pos + lcp + slen > sh.total_dict_bytes) {
                    return false;
                }
                if (lcp > 0u) {
                    std::memcpy(out.fc_decoded_buf.data() + out_pos,
                                out.fc_decoded_buf.data() + prev_start, lcp);
                }
                if (slen > 0u) {
                    std::memcpy(out.fc_decoded_buf.data() + out_pos + lcp, fc + fpos, slen);
                    fpos += slen;
                }
                out.dict_starts[e] = out_pos;
                out.dict_lens[e] = lcp + slen;
                prev_start = out_pos;
                prev_len = lcp + slen;
                out_pos += prev_len;
            }
        }
    } else {
        return false;
    }

    out.ok = true;
    return true;
}

// Selectively decodes ONLY the 16-entry Front-Coded restart groups that have at least one
// active dictionary code (`code_counts[e] > 0`). Populates `dsv.dict_starts`, `dsv.dict_lens`,
// and `dsv.fc_decoded_buf` for all active codes.
static bool DecodeSelectedFcDictGroups(const uint8_t *in, uint32_t in_len,
                                       const std::vector<uint32_t> &code_counts,
                                       DictSubstreamView &dsv) {
    if (!in || in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
    TzdbInnerVarcharDictSubstreamHeader sh;
    std::memcpy(&sh, in, sizeof(sh));
    if (sh.ends_mode != 2u || sh.bytes_backwards != 2u || sh.dict_entries != dsv.dict_entries ||
        code_counts.size() != sh.dict_entries) {
        return false;
    }
    const uint32_t ng =
        (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
    const uint32_t ends_padded = tzdb_align_up_u32(sh.ends_bytes, 8u);
    const uint64_t off_ends = sizeof(sh);
    const uint64_t off_fc = off_ends + ends_padded;
    if (sh.ends_bytes < ng * 8u || off_fc + sh.fc_stream_bytes > in_len) return false;

    const uint8_t *ends_ptr = in + off_ends;
    const uint8_t *fc = in + off_fc;

    std::vector<uint32_t> active_groups;
    std::vector<uint32_t> group_last_e;
    active_groups.reserve(ng);
    group_last_e.reserve(ng);
    size_t est_bytes = 0u;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
        const uint32_t e_end =
            std::min<uint32_t>(sh.dict_entries, e_begin + TZDB_FC_RESTART_INTERVAL);
        bool grp_active = false;
        uint32_t last_e = e_begin;
        for (uint32_t e = e_begin; e < e_end; ++e) {
            if (e > 0u && code_counts[e] > 0u) {
                grp_active = true;
                last_e = e;
            }
        }
        if (!grp_active) continue;
        active_groups.push_back(g);
        group_last_e.push_back(last_e);
        const uint32_t roo0 = tzdb_read_u32_le(ends_ptr + static_cast<size_t>(ng + g) * 4u);
        const uint32_t roo1 =
            (g + 1u < ng) ? tzdb_read_u32_le(ends_ptr + static_cast<size_t>(ng + g + 1u) * 4u)
                          : sh.total_dict_bytes;
        if (roo1 >= roo0 && roo1 <= sh.total_dict_bytes) {
            est_bytes += static_cast<size_t>(roo1 - roo0);
        }
    }

    dsv.dict_starts.assign(sh.dict_entries, 0u);
    dsv.dict_lens.assign(sh.dict_entries, 0u);
    const size_t init_sz = (est_bytes > 0u) ? est_bytes : 1u;
    dsv.fc_decoded_buf.resize(init_sz);

    uint32_t out_pos = 0u;
    for (size_t gi = 0u; gi < active_groups.size(); ++gi) {
        const uint32_t g = active_groups[gi];
        const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
        const uint32_t last_e = group_last_e[gi];
        uint32_t fpos = tzdb_read_u32_le(ends_ptr + static_cast<size_t>(g) * 4u);
        if (fpos > sh.fc_stream_bytes) return false;
        uint32_t prev_start = 0u;
        uint32_t prev_len = 0u;
        for (uint32_t e = e_begin; e <= last_e; ++e) {
            if (fpos + 2u > sh.fc_stream_bytes) return false;
            const uint32_t lcp = fc[fpos++];
            uint32_t slen = fc[fpos++];
            if (slen == 255u) {
                if (fpos + 4u > sh.fc_stream_bytes) return false;
                slen = tzdb_read_u32_le(fc + fpos);
                fpos += 4u;
            }
            if (lcp > prev_len || static_cast<uint64_t>(fpos) + slen > sh.fc_stream_bytes ||
                static_cast<uint64_t>(out_pos) + lcp + slen > sh.total_dict_bytes) {
                return false;
            }
            const uint32_t full_len = lcp + slen;
            if (full_len > 0u) {
                const size_t need_sz = static_cast<size_t>(out_pos) + full_len;
                if (need_sz > dsv.fc_decoded_buf.size()) {
                    dsv.fc_decoded_buf.resize(
                        std::max<size_t>(dsv.fc_decoded_buf.size() * 2u, need_sz));
                }
                uint8_t *dst_base = dsv.fc_decoded_buf.data();
                if (lcp > 0u) {
                    std::memcpy(dst_base + out_pos, dst_base + prev_start, lcp);
                }
                if (slen > 0u) {
                    std::memcpy(dst_base + out_pos + lcp, fc + fpos, slen);
                    fpos += slen;
                }
            }
            dsv.dict_starts[e] = out_pos;
            dsv.dict_lens[e] = full_len;
            prev_start = out_pos;
            prev_len = full_len;
            out_pos += full_len;
        }
    }
    dsv.fc_decoded_buf.resize(out_pos > 0u ? static_cast<size_t>(out_pos) : 1u);
    return true;
}

// Decodes a single dictionary entry `code` from its 16-entry Front-Coded restart group
// without decompressing the rest of the RG dictionary.
static bool DecodeSingleFcDictEntry(const uint8_t *in, uint32_t in_len, uint32_t code,
                                    std::string &out_str) {
    out_str.clear();
    if (!in || in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
    TzdbInnerVarcharDictSubstreamHeader sh;
    std::memcpy(&sh, in, sizeof(sh));
    if (sh.ends_mode != 2u || sh.bytes_backwards != 2u || code >= sh.dict_entries) {
        return false;
    }
    if (code == 0u) return true;
    const uint32_t ng =
        (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
    const uint32_t ends_padded = tzdb_align_up_u32(sh.ends_bytes, 8u);
    const uint64_t off_ends = sizeof(sh);
    const uint64_t off_fc = off_ends + ends_padded;
    if (sh.ends_bytes < ng * 8u || off_fc + sh.fc_stream_bytes > in_len) return false;

    const uint32_t g = code / TZDB_FC_RESTART_INTERVAL;
    const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
    const uint8_t *ends_ptr = in + off_ends;
    const uint8_t *fc = in + off_fc;
    uint32_t fpos = tzdb_read_u32_le(ends_ptr + static_cast<size_t>(g) * 4u);
    if (fpos > sh.fc_stream_bytes) return false;

    std::string cur;
    for (uint32_t e = e_begin; e <= code; ++e) {
        if (fpos + 2u > sh.fc_stream_bytes) return false;
        const uint32_t lcp = fc[fpos++];
        uint32_t slen = fc[fpos++];
        if (slen == 255u) {
            if (fpos + 4u > sh.fc_stream_bytes) return false;
            slen = tzdb_read_u32_le(fc + fpos);
            fpos += 4u;
        }
        if (lcp > cur.size() || static_cast<uint64_t>(fpos) + slen > sh.fc_stream_bytes) {
            return false;
        }
        cur.resize(lcp);
        if (slen > 0u) {
            cur.append(reinterpret_cast<const char *>(fc + fpos), slen);
            fpos += slen;
        }
    }
    out_str.swap(cur);
    return true;
}

// Generic decoded VARCHAR RG fallback for non-DICT_SUBSTREAM chunks.
struct DecodedVarcharRg {
    bool use_dict_sub = false;
    bool all_null = false;
    DictSubstreamView dsv;
    std::vector<uint32_t> offsets;
    std::vector<uint8_t> bytes;
    std::vector<uint64_t> vbits;

    inline bool RowStr(uint32_t r, const uint8_t *&ptr, uint32_t &len) const {
        if (all_null) return false;
        if (use_dict_sub) {
            const uint32_t c = dsv.RowCode(r);
            if (c == 0u) return false;
            ptr = dsv.DictData(c, len);
            return true;
        }
        if (!vbits.empty() && !BitValid(vbits.data(), r)) return false;
        const uint32_t o0 = offsets[r];
        const uint32_t o1 = offsets[r + 1u];
        ptr = bytes.data() + o0;
        len = o1 - o0;
        return true;
    }
};

static bool OpenVarcharRgInner(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                               const std::shared_ptr<const std::vector<uint8_t>> &inner_ptr,
                               bool need_dict_offsets, DecodedVarcharRg &out, std::string &err) {
    out = DecodedVarcharRg();
    const TzdbChunkDesc &cd = tz.chunk(col_idx, rg_idx);
    if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u) {
        out.all_null = true;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM && inner_ptr &&
        ParseVarcharDictSubstream(inner_ptr->data(), static_cast<uint32_t>(inner_ptr->size()),
                                  cd.row_count, need_dict_offsets, out.dsv)) {
        out.use_dict_sub = true;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
        return tz.DecodeVarcharRgCpu(col_idx, rg_idx, out.offsets, out.bytes, out.vbits, err);
    }
    if (!inner_ptr) {
        err = "missing inner varchar chunk buffer";
        return false;
    }
    TzdbChunkDesc cd_none = cd;
    cd_none.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
    cd_none.compressed_bytes = static_cast<uint32_t>(inner_ptr->size());
    return DecodeTzdbVarcharChunkCpu(cd_none, inner_ptr->data(), out.offsets, out.bytes, out.vbits,
                                     err);
}

// ============================================================================
// Common Plan, Pruning, Work Estimation & Plan-to-Execute Handoff Helpers
// ============================================================================

struct CpuGroupedKeyDesc {
    enum Kind { FIXED = 0, VARCHAR = 1, TEMPORAL = 2, STRING_CASE = 3 };
    Kind kind = FIXED;
    uint32_t col_idx = 0u;
    LogicalType type;
    int32_t temporal_opcode = 0;
};

struct CpuGroupedPlanInfo {
    std::vector<CpuGroupedKeyDesc> keys;
    std::vector<int32_t> agg_kinds; // TQEX_GROUPED_AGGREGATE_KIND_*
    std::vector<int32_t> agg_cids;  // -1 for COUNT_STAR
    std::vector<LogicalType> agg_result_types;
    std::vector<uint32_t> case_pred_cids;
    std::vector<int32_t> case_pred_ops;
    std::vector<int64_t> case_pred_vals;
    std::string case_else_lit;
    uint32_t case_src_cidx = 0u;
    bool has_case = false;
    GpuFiltTopNPredSet pset;
    std::vector<uint32_t> all_cols;
};

static uint64_t ComputePlanFingerprint(const NativePlan &plan) {
    uint64_t h = tzdb_mix64(reinterpret_cast<uintptr_t>(plan.scan.get()) ^
                            (static_cast<uint64_t>(plan.kind) * 0x9E3779B97F4A7C15ULL));
    h ^= tzdb_mix64(static_cast<uint64_t>(plan.types.size()) |
                    (static_cast<uint64_t>(plan.filter_clauses.size()) << 16u) |
                    (static_cast<uint64_t>(plan.string_filters.size()) << 32u) |
                    (static_cast<uint64_t>(plan.aggregates.size()) << 48u));
    h ^= tzdb_mix64(static_cast<uint64_t>(plan.grouped_keys.size()) |
                    (static_cast<uint64_t>(plan.grouped_aggregates.size()) << 16u) |
                    (static_cast<uint64_t>(plan.ordered_sort_keys.size()) << 32u) |
                    (static_cast<uint64_t>(plan.linear_aggregate_specs.size()) << 48u));
    if (plan.scan && plan.scan->table_filters) {
        h ^= tzdb_mix64(reinterpret_cast<uintptr_t>(plan.scan->table_filters.get()));
    }
    return h;
}

// One-shot thread-local handoff from IsSmallTzdbCpuPlanEligible() to TryExecuteSmallTzdbOnCpu()
// so predicate extraction and RowGroup ZoneMap pruning are never performed twice on the same
// query. Validated via plan/context/storage pointers, weak handle identity, table hash, and
// structural fingerprint, and consumed immediately on first execution.
struct CpuPlanPruneHandoff {
    const NativePlan *plan_ptr;
    const ClientContext *ctx_ptr;
    const void *storage_ptr;
    NativePlanKind kind;
    uint64_t table_hash;
    uint64_t plan_fingerprint;
    std::weak_ptr<TzdbTableHandle> tz_weak;
    bool has_prune;
    bool has_pred_set;
    bool has_linear_preds;
    bool has_grouped_info;
    RowGroupPruneResult prune_result;
    GpuFiltTopNPredSet pred_set;
    std::vector<GpuFiltTopNPredItem> linear_preds;
    std::vector<uint32_t> linear_pred_cids;
    CpuGroupedPlanInfo grouped_info;

    CpuPlanPruneHandoff()
        : plan_ptr(nullptr),
          ctx_ptr(nullptr),
          storage_ptr(nullptr),
          kind(NativePlanKind::CONSTANT_ROW),
          table_hash(0ULL),
          plan_fingerprint(0ULL),
          has_prune(false),
          has_pred_set(false),
          has_linear_preds(false),
          has_grouped_info(false) {}

    void Reset() {
        plan_ptr = nullptr;
        ctx_ptr = nullptr;
        storage_ptr = nullptr;
        kind = NativePlanKind::CONSTANT_ROW;
        table_hash = 0ULL;
        plan_fingerprint = 0ULL;
        tz_weak.reset();
        has_prune = false;
        has_pred_set = false;
        has_linear_preds = false;
        has_grouped_info = false;
        prune_result.Clear();
        pred_set = GpuFiltTopNPredSet();
        linear_preds.clear();
        linear_pred_cids.clear();
        grouped_info = CpuGroupedPlanInfo();
    }

    bool Matches(const ClientContext &ctx, const NativePlan &plan, DuckTableEntry &dt,
                 const std::shared_ptr<TzdbTableHandle> &tz) const {
        if (plan_ptr != &plan || ctx_ptr != &ctx || storage_ptr != &dt.GetStorage() ||
            kind != plan.kind || !tz || table_hash != tz->table_hash() ||
            plan_fingerprint != ComputePlanFingerprint(plan)) {
            return false;
        }
        std::shared_ptr<TzdbTableHandle> locked = tz_weak.lock();
        return locked && locked.get() == tz.get();
    }
};

static CpuPlanPruneHandoff &GetPlanHandoffSlot() {
    static thread_local CpuPlanPruneHandoff slot;
    return slot;
}

static bool QuickStructuralPrecheck(const NativePlan &plan) {
    if (!plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan") {
        return false;
    }
    switch (plan.kind) {
    case NativePlanKind::LINEAR_AGGREGATE_SCAN:
        return !plan.linear_aggregate_specs.empty() &&
               plan.linear_aggregate_specs.size() == plan.types.size() &&
               plan.string_filters.empty() && plan.string_transforms.empty() &&
               !plan.string_case && plan.expression_instructions.empty();
    case NativePlanKind::UNGROUPED_AGGREGATE_SCAN:
        if (!plan.scan->projection_ids.empty() || plan.aggregates.empty() ||
            plan.aggregate_output_indices.size() != plan.types.size() ||
            !plan.expression_instructions.empty() || !plan.string_filters.empty() ||
            !plan.string_transforms.empty() || plan.string_case ||
            !plan.varchar_dictionary_requests.empty()) {
            return false;
        }
        for (size_t i = 0u; i < plan.aggregates.size(); ++i) {
            if (plan.aggregates[i].string_distinct || plan.aggregates[i].decimal_product_sum) {
                return false;
            }
        }
        return true;
    case NativePlanKind::GROUPED_AGGREGATE_SCAN:
        if (!plan.scan->projection_ids.empty() || plan.grouped_unordered_limit ||
            plan.grouped_filtered_topn || plan.grouped_having_count_greater_than >= 0 ||
            !plan.grouped_affine_outputs.empty() || !plan.grouped_literal_outputs.empty() ||
            !plan.string_transforms.empty() || plan.grouped_aggregates.empty() ||
            plan.grouped_aggregates.size() > 4u ||
            plan.grouped_output_sources.size() != plan.types.size()) {
            return false;
        }
        for (size_t i = 0u; i < plan.grouped_aggregates.size(); ++i) {
            if (plan.grouped_aggregates[i].string_min) return false;
        }
        return true;
    case NativePlanKind::FILTERED_SCAN:
        return plan.scan->projection_ids.empty() && plan.string_filters.empty() &&
               plan.string_transforms.empty() && !plan.string_case &&
               plan.expression_instructions.empty() && !plan.filtered_output_sources.empty() &&
               plan.filtered_output_sources.size() == plan.types.size();
    case NativePlanKind::ORDERED_FILTERED_SCAN:
        return plan.scan->projection_ids.empty() && plan.ordered_limit > 0 &&
               plan.ordered_offset >= 0 && plan.ordered_limit <= 1024 &&
               plan.ordered_offset <= 1024 - plan.ordered_limit &&
               !plan.ordered_sort_keys.empty() && plan.ordered_sort_keys.size() <= 2u &&
               plan.string_transforms.empty() && !plan.string_case &&
               plan.expression_instructions.empty();
    default:
        return false;
    }
}

static bool ResolveTzdbTable(ClientContext &ctx, const NativePlan &plan, DuckTableEntry *&dt_out,
                             std::shared_ptr<TzdbTableHandle> &tz_out) {
    dt_out = nullptr;
    tz_out.reset();
    if (!plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan") {
        return false;
    }
    auto &tbl = plan.scan->bind_data->Cast<TableScanBindData>().table;
    if (!tbl.IsDuckTable()) return false;
    auto &dt = tbl.Cast<DuckTableEntry>();
    if (!IsTableCleanForGpuResidentCache(ctx, dt)) return false;
    std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt);
    if (!tz || tz->total_rows() == 0ULL || tz->total_rows() > (1ULL << 30) || tz->rg_count() == 0u) {
        return false;
    }
    dt_out = &dt;
    tz_out = std::move(tz);
    return true;
}

static bool ExtractLinearPreds(const NativePlan &plan, DuckTableEntry &dt,
                               std::vector<GpuFiltTopNPredItem> &out_preds,
                               std::vector<uint32_t> &out_col_ids) {
    out_preds.clear();
    out_col_ids.clear();
    if (!plan.scan) return false;
    const NativeScanSpec &scan = *plan.scan;
    auto extract_tf = [&](const TableFilter &tf, idx_t slot, const LogicalType &ct,
                          uint32_t cidx) -> bool {
        // Recursive lambda helper via std::function (strict C++11)
        std::function<bool(const TableFilter &, int)> rec = [&](const TableFilter &f,
                                                                int depth) -> bool {
            if (depth > 8) return false;
            if (f.filter_type == TableFilterType::OPTIONAL_FILTER) {
                const auto &opt = f.Cast<OptionalFilter>();
                return !opt.child_filter || rec(*opt.child_filter, depth + 1);
            }
            if (f.filter_type == TableFilterType::CONJUNCTION_AND) {
                const auto &conj = f.Cast<ConjunctionAndFilter>();
                for (size_t i = 0u; i < conj.child_filters.size(); ++i) {
                    if (conj.child_filters[i] && !rec(*conj.child_filters[i], depth + 1)) {
                        return false;
                    }
                }
                return true;
            }
            if (!IsCpuSupportedFixedType(ct)) return false;
            GpuFiltTopNPredItem item;
            std::memset(&item, 0, sizeof(item));
            item.scan_slot = slot;
            item.in_count = 1;
            if (f.filter_type == TableFilterType::IS_NULL) {
                item.op = kCpuPredIsNull;
                out_preds.push_back(item);
                out_col_ids.push_back(cidx);
                return true;
            }
            if (f.filter_type == TableFilterType::IS_NOT_NULL) {
                item.op = kCpuPredIsNotNull;
                out_preds.push_back(item);
                out_col_ids.push_back(cidx);
                return true;
            }
            if (f.filter_type == TableFilterType::CONSTANT_COMPARISON) {
                const auto &cf = f.Cast<ConstantFilter>();
                if (cf.constant.IsNull()) return false;
                int64_t cv = 0LL;
                switch (cf.constant.type().id()) {
                case LogicalTypeId::BOOLEAN: cv = cf.constant.GetValue<bool>() ? 1LL : 0LL; break;
                case LogicalTypeId::TINYINT: cv = cf.constant.GetValue<int8_t>(); break;
                case LogicalTypeId::SMALLINT: cv = cf.constant.GetValue<int16_t>(); break;
                case LogicalTypeId::INTEGER: cv = cf.constant.GetValue<int32_t>(); break;
                case LogicalTypeId::BIGINT: cv = cf.constant.GetValue<int64_t>(); break;
                case LogicalTypeId::UTINYINT: cv = cf.constant.GetValue<uint8_t>(); break;
                case LogicalTypeId::USMALLINT: cv = cf.constant.GetValue<uint16_t>(); break;
                case LogicalTypeId::UINTEGER: cv = cf.constant.GetValue<uint32_t>(); break;
                case LogicalTypeId::DATE: cv = cf.constant.GetValue<date_t>().days; break;
                case LogicalTypeId::TIMESTAMP: cv = cf.constant.GetValue<timestamp_t>().value; break;
                case LogicalTypeId::TIMESTAMP_TZ:
                    cv = cf.constant.GetValue<timestamp_tz_t>().value;
                    break;
                default: return false;
                }
                switch (cf.comparison_type) {
                case ExpressionType::COMPARE_EQUAL: item.op = tqex_gpu_store::RP_EQ; break;
                case ExpressionType::COMPARE_NOTEQUAL: item.op = tqex_gpu_store::RP_NE; break;
                case ExpressionType::COMPARE_LESSTHAN: item.op = tqex_gpu_store::RP_LT; break;
                case ExpressionType::COMPARE_LESSTHANOREQUALTO: item.op = tqex_gpu_store::RP_LE; break;
                case ExpressionType::COMPARE_GREATERTHAN: item.op = tqex_gpu_store::RP_GT; break;
                case ExpressionType::COMPARE_GREATERTHANOREQUALTO: item.op = tqex_gpu_store::RP_GE; break;
                default: return false;
                }
                item.vals[0] = cv;
                out_preds.push_back(item);
                out_col_ids.push_back(cidx);
                return true;
            }
            return false;
        };
        return rec(tf, 0);
    };

    if (scan.table_filters && !scan.table_filters->filters.empty()) {
        for (auto it = scan.table_filters->filters.begin();
             it != scan.table_filters->filters.end(); ++it) {
            if (!it->second) continue;
            const idx_t tf_slot = it->first;
            if (tf_slot >= scan.column_ids.size() || scan.column_ids[tf_slot].IsVirtualColumn()) {
                return false;
            }
            const StorageIndex fsi = ResolveLateFetchStorageIndex(dt, scan.column_ids[tf_slot]);
            const LogicalType ftype = dt.GetColumn(scan.column_ids[tf_slot].ToLogical()).GetType();
            if (!extract_tf(*it->second, tf_slot, ftype, static_cast<uint32_t>(fsi.GetPrimaryIndex()))) {
                return false;
            }
        }
    }
    if (plan.linear_filter_fusion_selected) {
        const idx_t col_id_slot =
            scan.projection_ids.empty()
                ? plan.linear_input_index
                : (plan.linear_input_index < scan.projection_ids.size()
                       ? static_cast<idx_t>(scan.projection_ids[plan.linear_input_index])
                       : scan.column_ids.size());
        if (col_id_slot >= scan.column_ids.size() || scan.column_ids[col_id_slot].IsVirtualColumn()) {
            return false;
        }
        const StorageIndex si = ResolveLateFetchStorageIndex(dt, scan.column_ids[col_id_slot]);
        GpuFiltTopNPredItem item;
        std::memset(&item, 0, sizeof(item));
        item.scan_slot = plan.linear_input_index;
        item.in_count = 1;
        item.vals[0] = plan.linear_filter_int64_value;
        switch (plan.linear_filter_compare_kind) {
        case TQEX_FILTER_COMPARE_EQ: item.op = tqex_gpu_store::RP_EQ; break;
        case TQEX_FILTER_COMPARE_NE: item.op = tqex_gpu_store::RP_NE; break;
        case TQEX_FILTER_COMPARE_LT: item.op = tqex_gpu_store::RP_LT; break;
        case TQEX_FILTER_COMPARE_LE: item.op = tqex_gpu_store::RP_LE; break;
        case TQEX_FILTER_COMPARE_GT: item.op = tqex_gpu_store::RP_GT; break;
        case TQEX_FILTER_COMPARE_GE: item.op = tqex_gpu_store::RP_GE; break;
        default: return false;
        }
        out_preds.push_back(item);
        out_col_ids.push_back(static_cast<uint32_t>(si.GetPrimaryIndex()));
    }
    return true;
}

static void BuildAllNonEmptyRgs(const TzdbTableHandle &tz, RowGroupPruneResult &pr) {
    pr.Clear();
    const uint32_t num_rgs = tz.rg_count();
    pr.total_rgs = num_rgs;
    pr.total_rows = tz.total_rows();
    pr.surviving.reserve(num_rgs);
    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        const uint32_t rc = tz.row_count(rg);
        if (rc == 0u) {
            pr.pruned_rgs += 1u;
            continue;
        }
        RowGroupInfo info;
        info.rg_idx = rg;
        info.row_start = tz.row_start(rg);
        info.row_count = rc;
        pr.surviving.push_back(info);
        pr.surviving_rows += static_cast<uint64_t>(rc);
    }
}

static bool PruneLinearTzdbRgsDirect(const TzdbTableHandle &tz, DuckTableEntry &dt,
                                     const NativeScanSpec &scan,
                                     const std::vector<GpuFiltTopNPredItem> &lin_preds,
                                     const std::vector<uint32_t> &pred_cids,
                                     RowGroupPruneResult &pr) {
    if (lin_preds.empty()) {
        BuildAllNonEmptyRgs(tz, pr);
        return true;
    }
    std::vector<RgFilterPred> rg_preds;
    rg_preds.reserve(lin_preds.size());
    for (size_t i = 0u; i < lin_preds.size(); ++i) {
        tqex_gpu_store::ResFixedPred rp;
        std::memset(&rp, 0, sizeof(rp));
        rp.col_idx = pred_cids[i];
        rp.op = lin_preds[i].op;
        rp.in_count = lin_preds[i].in_count;
        rp.vals[0] = lin_preds[i].vals[0];
        RgFilterPred rgp;
        const LogicalType pt =
            (lin_preds[i].scan_slot < scan.output_types.size())
                ? scan.output_types[lin_preds[i].scan_slot]
                : dt.GetColumn(scan.column_ids[lin_preds[i].scan_slot].ToLogical()).GetType();
        if (RowGroupPruner::FromResFixedPred(rp, pt, rgp)) {
            rg_preds.push_back(rgp);
        } else if (lin_preds[i].op == kCpuPredIsNull || lin_preds[i].op == kCpuPredIsNotNull) {
            rgp.col_primary_idx = static_cast<idx_t>(pred_cids[i]);
            rgp.col_type = pt;
            rgp.op = (lin_preds[i].op == kCpuPredIsNull) ? RG_PRED_IS_NULL : RG_PRED_IS_NOT_NULL;
            rg_preds.push_back(rgp);
        }
    }
    return RowGroupPruner::PruneRowGroupsTzdb(tz, rg_preds, pr);
}

static bool PruneTzdbRgsDirect(const TzdbTableHandle &tz, DuckTableEntry &dt,
                               const NativeScanSpec &scan, const GpuFiltTopNPredSet &pset,
                               RowGroupPruneResult &pr) {
    if (pset.fixed_preds.empty() && !pset.has_nonempty_str && !pset.has_like) {
        BuildAllNonEmptyRgs(tz, pr);
        return true;
    }
    std::vector<RgFilterPred> rg_preds;
    rg_preds.reserve(pset.fixed_preds.size());
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        const GpuFiltTopNPredItem &pi = pset.fixed_preds[i];
        const StorageIndex si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pi.scan_slot]);
        tqex_gpu_store::ResFixedPred rp;
        std::memset(&rp, 0, sizeof(rp));
        rp.col_idx = static_cast<uint32_t>(si.GetPrimaryIndex());
        rp.op = pi.op;
        rp.in_count = pi.in_count;
        for (int k = 0; k < 8; ++k) rp.vals[k] = pi.vals[k];
        RgFilterPred rgp;
        if (RowGroupPruner::FromResFixedPred(rp, scan.output_types[pi.scan_slot], rgp)) {
            rg_preds.push_back(rgp);
        } else if (pi.op == kCpuPredIsNull || pi.op == kCpuPredIsNotNull) {
            rgp.col_primary_idx = static_cast<idx_t>(rp.col_idx);
            rgp.col_type = scan.output_types[pi.scan_slot];
            rgp.op = (pi.op == kCpuPredIsNull) ? RG_PRED_IS_NULL : RG_PRED_IS_NOT_NULL;
            rg_preds.push_back(rgp);
        }
    }
    if (!RowGroupPruner::PruneRowGroupsTzdb(tz, rg_preds, pr)) {
        return false;
    }
    uint32_t extra_pruned = 0u;
    if (pset.has_nonempty_str && !pr.surviving.empty()) {
        const StorageIndex ne_si =
            ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.nonempty_str_slot]);
        uint32_t p = 0u;
        RowGroupPruner::PruneSurvivingByTzdbStringStats(tz, ne_si.GetPrimaryIndex(), true, 0u,
                                                        false, pr.surviving, pr.surviving_rows, p);
        extra_pruned += p;
    }
    if (pset.has_like && !pr.surviving.empty()) {
        const StorageIndex lk_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.like_slot]);
        const uint32_t min_len =
            (pset.like_negate == 0) ? static_cast<uint32_t>(pset.like_lit.size()) : 0u;
        uint32_t p = 0u;
        RowGroupPruner::PruneSurvivingByTzdbStringStats(tz, lk_si.GetPrimaryIndex(), false, min_len,
                                                        pset.like_negate != 0, pr.surviving,
                                                        pr.surviving_rows, p);
        extra_pruned += p;
    }
    pr.pruned_rgs += extra_pruned;
    return true;
}

static uint64_t SumUniqueColCompressedBytes(const TzdbTableHandle &tz,
                                            const std::vector<uint32_t> &cols) {
    if (cols.empty()) return 0ULL;
    std::vector<uint32_t> uniq = cols;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    uint64_t sum = 0ULL;
    for (size_t i = 0u; i < uniq.size(); ++i) {
        sum += tz.ColumnCompressedBytes(uniq[i]);
    }
    return sum;
}

static void ComputeAllRgsWork(const TzdbTableHandle &tz, const std::vector<uint32_t> &cols,
                              uint64_t stop_inner_cap, uint64_t &total_inner_bytes_out,
                              uint64_t &rle_const_chunks_out, uint64_t &total_chunks_out,
                              bool &exceeded_inner_out) {
    total_inner_bytes_out = 0ULL;
    rle_const_chunks_out = 0ULL;
    total_chunks_out = 0ULL;
    exceeded_inner_out = false;
    const uint32_t nrg = tz.rg_count();
    if (cols.empty() || nrg == 0u) return;

    std::vector<uint32_t> uniq = cols;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    if (uniq.size() > 1u) {
        std::sort(uniq.begin(), uniq.end(), [&](uint32_t a, uint32_t b) {
            return tz.ColumnCompressedBytes(a) > tz.ColumnCompressedBytes(b);
        });
    }
    for (size_t ci = 0u; ci < uniq.size(); ++ci) {
        const uint32_t cidx = uniq[ci];
        for (uint32_t rg = 0u; rg < nrg; ++rg) {
            if (tz.row_count(rg) == 0u) continue;
            const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
            total_inner_bytes_out += cd.uncompressed_bytes;
            ++total_chunks_out;
            if (cd.inner_codec == TZDB_INNER_CONSTANT || cd.inner_codec == TZDB_INNER_RLE ||
                cd.validity_mode == TZDB_VAL_ALL_NULL) {
                ++rle_const_chunks_out;
            }
            if (total_inner_bytes_out > stop_inner_cap) {
                exceeded_inner_out = true;
                return;
            }
        }
    }
}

static void ComputeSurvivingColWork(const TzdbTableHandle &tz, const std::vector<uint32_t> &cols,
                                    const std::vector<RowGroupInfo> &surviving,
                                    uint64_t stop_comp_cap, uint64_t stop_inner_cap,
                                    uint64_t &total_comp_bytes_out,
                                    uint64_t &total_inner_bytes_out,
                                    uint64_t &rle_const_chunks_out, uint64_t &total_chunks_out,
                                    bool &exceeded_cap_out) {
    total_comp_bytes_out = 0ULL;
    total_inner_bytes_out = 0ULL;
    rle_const_chunks_out = 0ULL;
    total_chunks_out = 0ULL;
    exceeded_cap_out = false;
    if (cols.empty() || surviving.empty()) return;

    std::vector<uint32_t> uniq = cols;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    // Inspect largest columns first (via O(1) ColumnCompressedBytes) so oversized plans
    // trip stop_comp_cap before touching smaller columns' lazy chunk descriptors.
    if (uniq.size() > 1u) {
        std::sort(uniq.begin(), uniq.end(), [&](uint32_t a, uint32_t b) {
            return tz.ColumnCompressedBytes(a) > tz.ColumnCompressedBytes(b);
        });
    }
    for (size_t ci = 0u; ci < uniq.size(); ++ci) {
        const uint32_t cidx = uniq[ci];
        for (size_t ri = 0u; ri < surviving.size(); ++ri) {
            const TzdbChunkDesc &cd = tz.chunk(cidx, surviving[ri].rg_idx);
            total_comp_bytes_out += cd.compressed_bytes;
            total_inner_bytes_out += cd.uncompressed_bytes;
            ++total_chunks_out;
            if (cd.inner_codec == TZDB_INNER_CONSTANT || cd.inner_codec == TZDB_INNER_RLE ||
                cd.validity_mode == TZDB_VAL_ALL_NULL) {
                ++rle_const_chunks_out;
            }
            if (total_comp_bytes_out > stop_comp_cap || total_inner_bytes_out > stop_inner_cap) {
                exceeded_cap_out = true;
                return;
            }
        }
    }
}

static bool ExtractTemporalKeyExpr(const NativePlan &plan, idx_t &out_expr_slot,
                                   idx_t &out_ts_scan_slot, int32_t &out_opcode,
                                   LogicalTypeId &out_key_type_id) {
    if (!plan.scan || plan.expression_instructions.size() != 2u ||
        plan.expression_outputs.size() != 1u || plan.expression_input_indices.size() != 1u ||
        plan.expression_output_indices.size() != 1u) {
        return false;
    }
    const auto &c_ins = plan.expression_instructions[0];
    const auto &t_ins = plan.expression_instructions[1];
    const auto &out = plan.expression_outputs[0];
    if (c_ins.opcode != TQEX_EXPRESSION_OPCODE_COLUMN ||
        c_ins.result_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP || c_ins.input_index != 0 ||
        out.instruction_offset != 0 || out.instruction_count != 2) {
        return false;
    }
    const idx_t ts_slot = plan.expression_input_indices[0];
    if (ts_slot >= plan.scan->output_types.size() || ts_slot >= plan.scan->column_ids.size() ||
        plan.scan->column_ids[ts_slot].IsVirtualColumn() ||
        plan.scan->output_types[ts_slot].id() != LogicalTypeId::TIMESTAMP) {
        return false;
    }
    if ((t_ins.opcode == TQEX_EXPRESSION_OPCODE_DATE_TRUNC_SECOND ||
         t_ins.opcode == TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE ||
         t_ins.opcode == TQEX_EXPRESSION_OPCODE_DATE_TRUNC_HOUR) &&
        t_ins.result_type == TQEX_EXPRESSION_SCALAR_TIMESTAMP &&
        out.result_type == TQEX_EXPRESSION_SCALAR_TIMESTAMP) {
        out_expr_slot = plan.expression_output_indices[0];
        out_ts_scan_slot = ts_slot;
        out_opcode = t_ins.opcode;
        out_key_type_id = LogicalTypeId::TIMESTAMP;
        return true;
    }
    if (t_ins.opcode == TQEX_EXPRESSION_OPCODE_DATE_TRUNC_DAY &&
        t_ins.result_type == TQEX_EXPRESSION_SCALAR_DATE &&
        out.result_type == TQEX_EXPRESSION_SCALAR_DATE) {
        out_expr_slot = plan.expression_output_indices[0];
        out_ts_scan_slot = ts_slot;
        out_opcode = t_ins.opcode;
        out_key_type_id = LogicalTypeId::DATE;
        return true;
    }
    if (t_ins.opcode == TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE &&
        t_ins.result_type == TQEX_EXPRESSION_SCALAR_INT64 &&
        out.result_type == TQEX_EXPRESSION_SCALAR_INT64) {
        out_expr_slot = plan.expression_output_indices[0];
        out_ts_scan_slot = ts_slot;
        out_opcode = t_ins.opcode;
        out_key_type_id = LogicalTypeId::BIGINT;
        return true;
    }
    return false;
}

// ============================================================================
// Shape 1: Ungrouped Fixed Aggregate & Linear Aggregate (with RLE/CONST Fast Path)
// ============================================================================

struct UngroupedAggAccum {
    uint64_t count = 0ULL;
    __int128 sum = 0;
    int64_t min_v = std::numeric_limits<int64_t>::max();
    int64_t max_v = std::numeric_limits<int64_t>::min();
};

// Lock-free VRAM residency check (caller MUST ensure `gpu_ready == true` so this never triggers
// lazy `dlopen` of GPU libraries on cold CPU-only paths).
static bool AreAllFixedColsResidentInGpuStore(const TzdbTableHandle &tz,
                                              const std::vector<uint32_t> &cols) {
    if (cols.empty() || !TqexGpuStoreEnabled()) {
        return false;
    }
    const auto *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->has_col) {
        return false;
    }
    const uint64_t th = tz.table_hash();
    const uint64_t nrows = tz.total_rows();
    for (size_t i = 0u; i < cols.size(); ++i) {
        const tqex_gpu_store::ColKey key{th, nrows, cols[i], 0u};
        const int32_t layout = store->has_col(key);
        if (layout != tqex_gpu_store::COL_FIXED && layout != tqex_gpu_store::COL_FIXED_COMP) {
            return false;
        }
    }
    return true;
}

static bool IsShape1UngroupedEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                                      const NativePlan &plan, bool gpu_ready,
                                      uint64_t &out_work_bytes, CpuPlanPruneHandoff &handoff) {
    out_work_bytes = 0ULL;
    const NativeScanSpec &scan = *plan.scan;
    if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
        if (plan.linear_aggregate_specs.empty() ||
            plan.linear_aggregate_specs.size() != plan.types.size() ||
            !plan.string_filters.empty() || !plan.string_transforms.empty() || plan.string_case ||
            !plan.expression_instructions.empty()) {
            return false;
        }
        if (!plan.linear_filter_fusion_selected &&
            (!plan.filter_clauses.empty() || plan.filter_root_index >= 0)) {
            return false;
        }
        for (size_t i = 0u; i < plan.types.size(); ++i) {
            if (plan.types[i].id() != LogicalTypeId::HUGEINT) return false;
        }
        if (plan.linear_input_index >= scan.output_types.size()) return false;
        const idx_t col_slot =
            scan.projection_ids.empty()
                ? plan.linear_input_index
                : (plan.linear_input_index < scan.projection_ids.size()
                       ? static_cast<idx_t>(scan.projection_ids[plan.linear_input_index])
                       : scan.column_ids.size());
        if (col_slot >= scan.column_ids.size() || scan.column_ids[col_slot].IsVirtualColumn()) {
            return false;
        }
        if (!IsCpuSupportedFixedType(scan.output_types[plan.linear_input_index])) return false;

        std::vector<GpuFiltTopNPredItem> lin_preds;
        std::vector<uint32_t> pred_cids;
        if (!ExtractLinearPreds(plan, dt, lin_preds, pred_cids)) return false;

        const StorageIndex si = ResolveLateFetchStorageIndex(dt, scan.column_ids[col_slot]);
        std::vector<uint32_t> cols = pred_cids;
        cols.push_back(static_cast<uint32_t>(si.GetPrimaryIndex()));
        if (gpu_ready && tz.total_rows() >= 1000000ULL &&
            AreAllFixedColsResidentInGpuStore(tz, cols)) {
            return false;
        }
        const uint64_t total_col_comp = SumUniqueColCompressedBytes(tz, cols);

        if (lin_preds.empty()) {
            out_work_bytes = total_col_comp;
            if (gpu_ready) {
                if (total_col_comp > kWarmCompCap) return false;
                uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
                bool exceeded_inner = false;
                ComputeAllRgsWork(tz, cols, kWarmInnerCap, inner_bytes, rle_cnt, tot_chunks,
                                  exceeded_inner);
                if (exceeded_inner) return false;
            } else {
                if (total_col_comp > kRleUngroupedCompCap) return false;
                if (total_col_comp > kSmallUngroupedCompCap) {
                    uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
                    bool exceeded_inner = false;
                    ComputeAllRgsWork(tz, cols, std::numeric_limits<uint64_t>::max(), inner_bytes,
                                      rle_cnt, tot_chunks, exceeded_inner);
                    const bool rle_dom = (tot_chunks > 0ULL && rle_cnt * 2ULL >= tot_chunks);
                    if (!rle_dom) return false;
                }
            }
            handoff.has_linear_preds = true;
            handoff.linear_preds.clear();
            handoff.linear_pred_cids.clear();
            handoff.has_prune = false;
            return true;
        }

        if (!gpu_ready && total_col_comp <= kSmallUngroupedCompCap) {
            out_work_bytes = total_col_comp;
            handoff.has_linear_preds = true;
            handoff.linear_preds = std::move(lin_preds);
            handoff.linear_pred_cids = std::move(pred_cids);
            handoff.has_prune = false;
            return true;
        }

        RowGroupPruneResult pr;
        if (!PruneLinearTzdbRgsDirect(tz, dt, scan, lin_preds, pred_cids, pr)) return false;
        if (pr.surviving.empty()) {
            out_work_bytes = 0ULL;
            handoff.has_linear_preds = true;
            handoff.linear_preds = std::move(lin_preds);
            handoff.linear_pred_cids = std::move(pred_cids);
            handoff.has_prune = true;
            handoff.prune_result = std::move(pr);
            return true;
        }
        if (pr.pruned_rgs == 0u) {
            if (gpu_ready && total_col_comp > kWarmCompCap) return false;
            if (!gpu_ready && total_col_comp > kRleUngroupedCompCap) return false;
        }

        const uint64_t stop_comp = gpu_ready ? kWarmCompCap : kRleUngroupedCompCap;
        const uint64_t stop_inner =
            gpu_ready ? kWarmInnerCap : std::numeric_limits<uint64_t>::max();
        uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
        bool exceeded = false;
        ComputeSurvivingColWork(tz, cols, pr.surviving, stop_comp, stop_inner, comp_bytes,
                                inner_bytes, rle_cnt, tot_chunks, exceeded);
        out_work_bytes = comp_bytes;
        if (exceeded) return false;
        if (!gpu_ready) {
            const bool rle_dom = (tot_chunks > 0ULL && rle_cnt * 2ULL >= tot_chunks);
            const bool ok = (comp_bytes <= kSmallUngroupedCompCap) ||
                            (rle_dom && comp_bytes <= kRleUngroupedCompCap) ||
                            (pr.pruned_rgs > 0u && pr.surviving_rows <= kPrunedMaxRows &&
                             comp_bytes <= kPrunedGroupedCompCap);
            if (!ok) return false;
        }
        handoff.has_linear_preds = true;
        handoff.linear_preds = std::move(lin_preds);
        handoff.linear_pred_cids = std::move(pred_cids);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }

    if (plan.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN) return false;
    if (!scan.projection_ids.empty() || plan.aggregates.empty() ||
        plan.aggregate_output_indices.size() != plan.types.size() ||
        !plan.expression_instructions.empty() ||
        !plan.string_filters.empty() || !plan.string_transforms.empty() || plan.string_case ||
        !plan.varchar_dictionary_requests.empty()) {
        return false;
    }
    if (!plan.ungrouped_affine_outputs.empty()) {
        if (plan.ungrouped_affine_outputs.size() != plan.types.size()) return false;
        for (size_t i = 0u; i < plan.ungrouped_affine_outputs.size(); ++i) {
            const auto &aff = plan.ungrouped_affine_outputs[i];
            if (aff.base_sum_aggregate_index == DConstants::INVALID_INDEX) continue;
            if (plan.types[i] != LogicalType::HUGEINT ||
                aff.base_sum_aggregate_index >= plan.aggregates.size() ||
                aff.count_aggregate_index >= plan.aggregates.size() ||
                plan.aggregates[aff.base_sum_aggregate_index].backend_spec.kind !=
                    TQEX_AGGREGATE_KIND_SUM ||
                plan.aggregates[aff.count_aggregate_index].backend_spec.kind !=
                    TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                return false;
            }
        }
    }

    GpuFiltTopNPredSet pset;
    if (!GpuFiltTopNExtractAllPredicates(plan, false, 8u, pset)) return false;
    if (pset.has_like || pset.has_nonempty_str) return false;

    std::vector<uint32_t> cols;
    bool has_value_agg = false;
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        const StorageIndex si =
            ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot]);
        cols.push_back(static_cast<uint32_t>(si.GetPrimaryIndex()));
    }
    for (size_t i = 0u; i < plan.aggregates.size(); ++i) {
        const NativeAggregateSpec &agg = plan.aggregates[i];
        if (agg.string_distinct || agg.decimal_product_sum) return false;
        const int32_t k = agg.backend_spec.kind;
        if (k == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            if (agg.result_type != LogicalType::BIGINT) return false;
            continue;
        }
        has_value_agg = true;
        if (k != TQEX_AGGREGATE_KIND_COUNT_VALUE && k != TQEX_AGGREGATE_KIND_SUM &&
            k != TQEX_AGGREGATE_KIND_AVG && k != TQEX_AGGREGATE_KIND_MIN &&
            k != TQEX_AGGREGATE_KIND_MAX) {
            return false;
        }
        if (agg.backend_spec.input_index < 0 ||
            static_cast<idx_t>(agg.backend_spec.input_index) >= scan.output_types.size() ||
            static_cast<idx_t>(agg.backend_spec.input_index) >= scan.column_ids.size() ||
            scan.column_ids[agg.backend_spec.input_index].IsVirtualColumn()) {
            return false;
        }
        if (!IsCpuSupportedFixedType(scan.output_types[agg.backend_spec.input_index])) {
            return false;
        }
        if (k == TQEX_AGGREGATE_KIND_SUM && agg.result_type.id() != LogicalTypeId::HUGEINT &&
            agg.result_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        if (k == TQEX_AGGREGATE_KIND_AVG && agg.result_type.id() != LogicalTypeId::DOUBLE) {
            return false;
        }
        const StorageIndex si =
            ResolveLateFetchStorageIndex(dt, scan.column_ids[agg.backend_spec.input_index]);
        cols.push_back(static_cast<uint32_t>(si.GetPrimaryIndex()));
    }

    if (gpu_ready && has_value_agg && tz.total_rows() >= 1000000ULL &&
        AreAllFixedColsResidentInGpuStore(tz, cols)) {
        return false;
    }

    const uint64_t total_col_comp = SumUniqueColCompressedBytes(tz, cols);
    if (pset.fixed_preds.empty()) {
        out_work_bytes = total_col_comp;
        if (gpu_ready) {
            if (total_col_comp > kWarmCompCap) return false;
            uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
            bool exceeded_inner = false;
            ComputeAllRgsWork(tz, cols, kWarmInnerCap, inner_bytes, rle_cnt, tot_chunks,
                              exceeded_inner);
            if (exceeded_inner) return false;
        } else {
            if (total_col_comp > kRleUngroupedCompCap) return false;
            if (total_col_comp > kSmallUngroupedCompCap) {
                uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
                bool exceeded_inner = false;
                ComputeAllRgsWork(tz, cols, std::numeric_limits<uint64_t>::max(), inner_bytes,
                                  rle_cnt, tot_chunks, exceeded_inner);
                const bool rle_dom = (tot_chunks > 0ULL && rle_cnt * 2ULL >= tot_chunks);
                if (!rle_dom) return false;
            }
        }
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = false;
        return true;
    }

    if (!gpu_ready && total_col_comp <= kSmallUngroupedCompCap) {
        out_work_bytes = total_col_comp;
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = false;
        return true;
    }

    RowGroupPruneResult pr;
    if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) return false;
    if (pr.surviving.empty()) {
        out_work_bytes = 0ULL;
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }
    if (pr.pruned_rgs == 0u) {
        if (gpu_ready && total_col_comp > kWarmCompCap) return false;
        if (!gpu_ready && total_col_comp > kRleUngroupedCompCap) return false;
    }

    const uint64_t stop_comp = gpu_ready ? kWarmCompCap : kRleUngroupedCompCap;
    const uint64_t stop_inner =
        gpu_ready ? kWarmInnerCap : std::numeric_limits<uint64_t>::max();
    uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
    bool exceeded = false;
    ComputeSurvivingColWork(tz, cols, pr.surviving, stop_comp, stop_inner, comp_bytes, inner_bytes,
                            rle_cnt, tot_chunks, exceeded);
    out_work_bytes = comp_bytes;
    if (exceeded) return false;
    if (!gpu_ready) {
        const bool rle_dom = (tot_chunks > 0ULL && rle_cnt * 2ULL >= tot_chunks);
        const bool ok = (comp_bytes <= kSmallUngroupedCompCap) ||
                        (rle_dom && comp_bytes <= kRleUngroupedCompCap) ||
                        (pr.pruned_rgs > 0u && pr.surviving_rows <= kPrunedMaxRows &&
                         comp_bytes <= kPrunedGroupedCompCap);
        if (!ok) return false;
    }
    handoff.has_pred_set = true;
    handoff.pred_set = std::move(pset);
    handoff.has_prune = true;
    handoff.prune_result = std::move(pr);
    return true;
}

// Typed 4-way unrolled inner loops for TZDB_INNER_RLE reduction (strict-aliasing-clean memcpy).
template <typename T>
static inline void ReduceRleAllValidNoMinMax(const uint8_t *rvals, const uint8_t *rlens_ptr,
                                             uint32_t num_runs, bool safe_i64_sum,
                                             uint64_t &cnt_out, __int128 &sum_out) {
    uint64_t c0 = 0ULL, c1 = 0ULL, c2 = 0ULL, c3 = 0ULL;
    uint32_t r = 0u;
    if (safe_i64_sum) {
        int64_t s0 = 0LL, s1 = 0LL, s2 = 0LL, s3 = 0LL;
        for (; r + 4u <= num_runs; r += 4u) {
            T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
            uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
            std::memcpy(&v0, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            std::memcpy(&v1, rvals + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
            std::memcpy(&v2, rvals + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
            std::memcpy(&v3, rvals + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
            std::memcpy(&l0, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
            std::memcpy(&l1, rlens_ptr + static_cast<size_t>(r + 1u) * 4u, 4u);
            std::memcpy(&l2, rlens_ptr + static_cast<size_t>(r + 2u) * 4u, 4u);
            std::memcpy(&l3, rlens_ptr + static_cast<size_t>(r + 3u) * 4u, 4u);
            c0 += l0;
            c1 += l1;
            c2 += l2;
            c3 += l3;
            s0 += static_cast<int64_t>(v0) * static_cast<int64_t>(l0);
            s1 += static_cast<int64_t>(v1) * static_cast<int64_t>(l1);
            s2 += static_cast<int64_t>(v2) * static_cast<int64_t>(l2);
            s3 += static_cast<int64_t>(v3) * static_cast<int64_t>(l3);
        }
        uint64_t lcnt = (c0 + c1) + (c2 + c3);
        int64_t lsum64 = (s0 + s1) + (s2 + s3);
        for (; r < num_runs; ++r) {
            T v = 0;
            uint32_t rlen = 0u;
            std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
            lcnt += rlen;
            lsum64 += static_cast<int64_t>(v) * static_cast<int64_t>(rlen);
        }
        cnt_out = lcnt;
        sum_out = static_cast<__int128>(lsum64);
    } else {
        __int128 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (; r + 4u <= num_runs; r += 4u) {
            T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
            uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
            std::memcpy(&v0, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            std::memcpy(&v1, rvals + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
            std::memcpy(&v2, rvals + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
            std::memcpy(&v3, rvals + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
            std::memcpy(&l0, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
            std::memcpy(&l1, rlens_ptr + static_cast<size_t>(r + 1u) * 4u, 4u);
            std::memcpy(&l2, rlens_ptr + static_cast<size_t>(r + 2u) * 4u, 4u);
            std::memcpy(&l3, rlens_ptr + static_cast<size_t>(r + 3u) * 4u, 4u);
            c0 += l0;
            c1 += l1;
            c2 += l2;
            c3 += l3;
            s0 += static_cast<__int128>(static_cast<int64_t>(v0)) * static_cast<__int128>(l0);
            s1 += static_cast<__int128>(static_cast<int64_t>(v1)) * static_cast<__int128>(l1);
            s2 += static_cast<__int128>(static_cast<int64_t>(v2)) * static_cast<__int128>(l2);
            s3 += static_cast<__int128>(static_cast<int64_t>(v3)) * static_cast<__int128>(l3);
        }
        uint64_t lcnt = (c0 + c1) + (c2 + c3);
        __int128 lsum = (s0 + s1) + (s2 + s3);
        for (; r < num_runs; ++r) {
            T v = 0;
            uint32_t rlen = 0u;
            std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
            lcnt += rlen;
            lsum += static_cast<__int128>(static_cast<int64_t>(v)) * static_cast<__int128>(rlen);
        }
        cnt_out = lcnt;
        sum_out = lsum;
    }
}

template <typename T>
static inline void ReduceRleEqNeNoMinMax(const uint8_t *rvals, const uint8_t *rlens_ptr,
                                         uint32_t num_runs, uint32_t row_count, bool is_eq,
                                         bool need_sum, bool safe_i64_sum, int64_t target_i64,
                                         uint64_t &cnt_out, __int128 &sum_out) {
    if (target_i64 < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
        target_i64 > static_cast<int64_t>(std::numeric_limits<T>::max())) {
        if (is_eq) {
            cnt_out = 0ULL;
            sum_out = 0;
        } else if (!need_sum) {
            cnt_out = row_count;
            sum_out = 0;
        } else {
            ReduceRleAllValidNoMinMax<T>(rvals, rlens_ptr, num_runs, safe_i64_sum, cnt_out,
                                         sum_out);
        }
        return;
    }
    const T target = static_cast<T>(target_i64);
    if (!need_sum || is_eq) {
        uint64_t c0 = 0ULL, c1 = 0ULL, c2 = 0ULL, c3 = 0ULL;
        uint32_t r = 0u;
        if (is_eq) {
            for (; r + 4u <= num_runs; r += 4u) {
                T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
                std::memcpy(&v0, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                std::memcpy(&v1, rvals + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
                std::memcpy(&v2, rvals + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
                std::memcpy(&v3, rvals + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
                std::memcpy(&l0, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                std::memcpy(&l1, rlens_ptr + static_cast<size_t>(r + 1u) * 4u, 4u);
                std::memcpy(&l2, rlens_ptr + static_cast<size_t>(r + 2u) * 4u, 4u);
                std::memcpy(&l3, rlens_ptr + static_cast<size_t>(r + 3u) * 4u, 4u);
                c0 += (v0 == target) ? l0 : 0u;
                c1 += (v1 == target) ? l1 : 0u;
                c2 += (v2 == target) ? l2 : 0u;
                c3 += (v3 == target) ? l3 : 0u;
            }
            uint64_t lcnt = (c0 + c1) + (c2 + c3);
            for (; r < num_runs; ++r) {
                T v = 0;
                uint32_t rlen = 0u;
                std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                if (v == target) lcnt += rlen;
            }
            cnt_out = lcnt;
            sum_out = need_sum ? (static_cast<__int128>(target_i64) * static_cast<__int128>(lcnt))
                               : static_cast<__int128>(0);
        } else {
            for (; r + 4u <= num_runs; r += 4u) {
                T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
                std::memcpy(&v0, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                std::memcpy(&v1, rvals + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
                std::memcpy(&v2, rvals + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
                std::memcpy(&v3, rvals + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
                std::memcpy(&l0, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                std::memcpy(&l1, rlens_ptr + static_cast<size_t>(r + 1u) * 4u, 4u);
                std::memcpy(&l2, rlens_ptr + static_cast<size_t>(r + 2u) * 4u, 4u);
                std::memcpy(&l3, rlens_ptr + static_cast<size_t>(r + 3u) * 4u, 4u);
                c0 += (v0 != target) ? l0 : 0u;
                c1 += (v1 != target) ? l1 : 0u;
                c2 += (v2 != target) ? l2 : 0u;
                c3 += (v3 != target) ? l3 : 0u;
            }
            uint64_t lcnt = (c0 + c1) + (c2 + c3);
            for (; r < num_runs; ++r) {
                T v = 0;
                uint32_t rlen = 0u;
                std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                if (v != target) lcnt += rlen;
            }
            cnt_out = lcnt;
            sum_out = 0;
        }
        return;
    }

    uint64_t lcnt = 0ULL;
    if (safe_i64_sum) {
        int64_t lsum64 = 0LL;
        for (uint32_t r = 0u; r < num_runs; ++r) {
            T v = 0;
            std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            if (v != target) {
                uint32_t rlen = 0u;
                std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                lcnt += rlen;
                lsum64 += static_cast<int64_t>(v) * static_cast<int64_t>(rlen);
            }
        }
        cnt_out = lcnt;
        sum_out = static_cast<__int128>(lsum64);
    } else {
        __int128 lsum = 0;
        for (uint32_t r = 0u; r < num_runs; ++r) {
            T v = 0;
            std::memcpy(&v, rvals + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            if (v != target) {
                uint32_t rlen = 0u;
                std::memcpy(&rlen, rlens_ptr + static_cast<size_t>(r) * 4u, 4u);
                lcnt += rlen;
                lsum +=
                    static_cast<__int128>(static_cast<int64_t>(v)) * static_cast<__int128>(rlen);
            }
        }
        cnt_out = lcnt;
        sum_out = lsum;
    }
}

template <typename T>
static inline __int128 ReduceByteSplitZigZagTyped(const uint8_t *planes, uint32_t n,
                                                  uint32_t active_bytes, uint64_t base_val,
                                                  uint64_t scale_factor) {
    uint64_t cur = base_val;
    __int128 lsum = static_cast<int64_t>(static_cast<T>(cur));
    const uint8_t *p0 = planes;
    const uint8_t *p1 = (active_bytes > 1u) ? (planes + static_cast<size_t>(n)) : nullptr;
    const uint8_t *p2 = (active_bytes > 2u) ? (planes + static_cast<size_t>(n) * 2u) : nullptr;
    const uint8_t *p3 = (active_bytes > 3u) ? (planes + static_cast<size_t>(n) * 3u) : nullptr;
    const uint8_t *p4 = (active_bytes > 4u) ? (planes + static_cast<size_t>(n) * 4u) : nullptr;
    const uint8_t *p5 = (active_bytes > 5u) ? (planes + static_cast<size_t>(n) * 5u) : nullptr;
    const uint8_t *p6 = (active_bytes > 6u) ? (planes + static_cast<size_t>(n) * 6u) : nullptr;
    const uint8_t *p7 = (active_bytes > 7u) ? (planes + static_cast<size_t>(n) * 7u) : nullptr;

    if (scale_factor == 1ULL) {
        if (active_bytes == 1u) {
            for (uint32_t r = 1u; r < n; ++r) {
                const uint64_t zz = static_cast<uint64_t>(p0[r]);
                cur += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                lsum += static_cast<int64_t>(static_cast<T>(cur));
            }
        } else if (active_bytes == 2u) {
            for (uint32_t r = 1u; r < n; ++r) {
                const uint64_t zz =
                    static_cast<uint64_t>(p0[r]) | (static_cast<uint64_t>(p1[r]) << 8u);
                cur += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                lsum += static_cast<int64_t>(static_cast<T>(cur));
            }
        } else if (active_bytes == 4u) {
            for (uint32_t r = 1u; r < n; ++r) {
                const uint64_t zz = static_cast<uint64_t>(p0[r]) |
                                    (static_cast<uint64_t>(p1[r]) << 8u) |
                                    (static_cast<uint64_t>(p2[r]) << 16u) |
                                    (static_cast<uint64_t>(p3[r]) << 24u);
                cur += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                lsum += static_cast<int64_t>(static_cast<T>(cur));
            }
        } else if (active_bytes == 8u) {
            for (uint32_t r = 1u; r < n; ++r) {
                const uint64_t zz = static_cast<uint64_t>(p0[r]) |
                                    (static_cast<uint64_t>(p1[r]) << 8u) |
                                    (static_cast<uint64_t>(p2[r]) << 16u) |
                                    (static_cast<uint64_t>(p3[r]) << 24u) |
                                    (static_cast<uint64_t>(p4[r]) << 32u) |
                                    (static_cast<uint64_t>(p5[r]) << 40u) |
                                    (static_cast<uint64_t>(p6[r]) << 48u) |
                                    (static_cast<uint64_t>(p7[r]) << 56u);
                cur += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                lsum += static_cast<int64_t>(static_cast<T>(cur));
            }
        } else {
            for (uint32_t r = 1u; r < n; ++r) {
                uint64_t zz = 0ULL;
                for (uint32_t b = 0u; b < active_bytes; ++b) {
                    zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * n + r])
                          << (b * 8u);
                }
                cur += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                lsum += static_cast<int64_t>(static_cast<T>(cur));
            }
        }
    } else {
        for (uint32_t r = 1u; r < n; ++r) {
            uint64_t zz = 0ULL;
            for (uint32_t b = 0u; b < active_bytes; ++b) {
                zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * n + r]) << (b * 8u);
            }
            const uint64_t sdelta = (zz >> 1u) ^ (0ULL - (zz & 1ULL));
            cur += sdelta * scale_factor;
            lsum += static_cast<int64_t>(static_cast<T>(cur));
        }
    }
    return lsum;
}

template <typename T>
static inline void ReduceRawFixedAllValid(const uint8_t *raw, uint32_t n, bool need_minmax,
                                          __int128 &sum_out, int64_t &min_io, int64_t &max_io);

template <typename T>
static inline void ReduceRawFixedPredTyped(const uint8_t *raw, uint32_t n,
                                           const GpuFiltTopNPredItem &pred, bool need_sum,
                                           bool need_minmax, uint64_t &cnt_out, __int128 &sum_out,
                                           int64_t &min_io, int64_t &max_io) {
    uint64_t lcnt = 0ULL;
    __int128 lsum = 0;
    int64_t lmin = min_io;
    int64_t lmax = max_io;
    if (!need_minmax && (pred.op == tqex_gpu_store::RP_EQ || pred.op == tqex_gpu_store::RP_NE)) {
        const bool is_eq = (pred.op == tqex_gpu_store::RP_EQ);
        const int64_t t64 = pred.vals[0];
        if (t64 < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
            t64 > static_cast<int64_t>(std::numeric_limits<T>::max())) {
            if (is_eq) {
                cnt_out = 0ULL;
                sum_out = 0;
                return;
            }
            cnt_out = n;
            if (need_sum) {
                ReduceRawFixedAllValid<T>(raw, n, false, sum_out, min_io, max_io);
            } else {
                sum_out = 0;
            }
            return;
        }
        const T target = static_cast<T>(t64);
        if (!need_sum || is_eq) {
            uint64_t c0 = 0ULL, c1 = 0ULL, c2 = 0ULL, c3 = 0ULL;
            uint32_t r = 0u;
            if (is_eq) {
                for (; r + 4u <= n; r += 4u) {
                    T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                    std::memcpy(&v0, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                    std::memcpy(&v1, raw + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
                    std::memcpy(&v2, raw + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
                    std::memcpy(&v3, raw + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
                    c0 += (v0 == target) ? 1ULL : 0ULL;
                    c1 += (v1 == target) ? 1ULL : 0ULL;
                    c2 += (v2 == target) ? 1ULL : 0ULL;
                    c3 += (v3 == target) ? 1ULL : 0ULL;
                }
                lcnt = (c0 + c1) + (c2 + c3);
                for (; r < n; ++r) {
                    T v = 0;
                    std::memcpy(&v, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                    if (v == target) ++lcnt;
                }
                cnt_out = lcnt;
                sum_out = need_sum ? (static_cast<__int128>(t64) * static_cast<__int128>(lcnt))
                                   : static_cast<__int128>(0);
            } else {
                for (; r + 4u <= n; r += 4u) {
                    T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                    std::memcpy(&v0, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                    std::memcpy(&v1, raw + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
                    std::memcpy(&v2, raw + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
                    std::memcpy(&v3, raw + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
                    c0 += (v0 != target) ? 1ULL : 0ULL;
                    c1 += (v1 != target) ? 1ULL : 0ULL;
                    c2 += (v2 != target) ? 1ULL : 0ULL;
                    c3 += (v3 != target) ? 1ULL : 0ULL;
                }
                lcnt = (c0 + c1) + (c2 + c3);
                for (; r < n; ++r) {
                    T v = 0;
                    std::memcpy(&v, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                    if (v != target) ++lcnt;
                }
                cnt_out = lcnt;
                sum_out = 0;
            }
            return;
        }
    }
    for (uint32_t r = 0u; r < n; ++r) {
        T tv = 0;
        std::memcpy(&tv, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
        const int64_t v = static_cast<int64_t>(tv);
        if (!EvalFixedPred(pred.op, pred.in_count, pred.vals, true, v)) continue;
        ++lcnt;
        if (need_sum) lsum += v;
        if (need_minmax) {
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
    }
    cnt_out = lcnt;
    sum_out = lsum;
    min_io = lmin;
    max_io = lmax;
}

static inline bool ZoneMapProvesAllPass(const TzdbChunkDesc &cd,
                                        const GpuFiltTopNPredItem &pred) {
    if (cd.validity_mode != TZDB_VAL_ALL_VALID || !cd.zone_map.has_min_max ||
        cd.zone_map.is_unsigned != 0u || cd.zone_map.is_floating != 0u) {
        return false;
    }
    const int64_t mn = cd.zone_map.min_i64;
    const int64_t mx = cd.zone_map.max_i64;
    switch (pred.op) {
    case tqex_gpu_store::RP_EQ:
        return mn == pred.vals[0] && mx == pred.vals[0];
    case tqex_gpu_store::RP_NE:
        return pred.vals[0] < mn || pred.vals[0] > mx;
    case tqex_gpu_store::RP_LT:
        return mx < pred.vals[0];
    case tqex_gpu_store::RP_LE:
        return mx <= pred.vals[0];
    case tqex_gpu_store::RP_GT:
        return mn > pred.vals[0];
    case tqex_gpu_store::RP_GE:
        return mn >= pred.vals[0];
    case kCpuPredIsNotNull:
        return true;
    default:
        return false;
    }
}

static inline bool ZoneMapProvesSafeI64Sum(const TzdbChunkDesc &cd, uint8_t elem_bytes) {
    if (cd.row_count > (1u << 28)) {
        return false;
    }
    if (elem_bytes <= 4u) {
        return true;
    }
    return cd.zone_map.has_min_max != 0u && cd.zone_map.is_unsigned == 0u &&
           cd.zone_map.is_floating == 0u &&
           cd.zone_map.min_i64 >= -2147483648LL && cd.zone_map.max_i64 <= 2147483647LL;
}

static inline bool FixedTypeMaxI64(uint8_t logical_type, int64_t &max_out) {
    switch (logical_type) {
    case TZDB_TYPE_BOOL:
    case TZDB_TYPE_UINT8:
        max_out = 255LL;
        return true;
    case TZDB_TYPE_INT8:
        max_out = 127LL;
        return true;
    case TZDB_TYPE_INT16:
        max_out = 32767LL;
        return true;
    case TZDB_TYPE_UINT16:
        max_out = 65535LL;
        return true;
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_DATE:
        max_out = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
        return true;
    case TZDB_TYPE_UINT32:
        max_out = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
        return true;
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
        max_out = std::numeric_limits<int64_t>::max();
        return true;
    default:
        return false;
    }
}

template <typename T>
static inline void ReduceRawFixedAllValid(const uint8_t *raw, uint32_t n, bool need_minmax,
                                          __int128 &sum_out, int64_t &min_io, int64_t &max_io) {
    if (!need_minmax) {
        if (sizeof(T) <= 4u && n <= (1u << 28)) {
            int64_t s0 = 0LL, s1 = 0LL, s2 = 0LL, s3 = 0LL;
            uint32_t r = 0u;
            for (; r + 4u <= n; r += 4u) {
                T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                std::memcpy(&v0, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                std::memcpy(&v1, raw + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
                std::memcpy(&v2, raw + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
                std::memcpy(&v3, raw + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
                s0 += static_cast<int64_t>(v0);
                s1 += static_cast<int64_t>(v1);
                s2 += static_cast<int64_t>(v2);
                s3 += static_cast<int64_t>(v3);
            }
            int64_t stot = (s0 + s1) + (s2 + s3);
            for (; r < n; ++r) {
                T v = 0;
                std::memcpy(&v, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
                stot += static_cast<int64_t>(v);
            }
            sum_out = static_cast<__int128>(stot);
            return;
        }
        __int128 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        uint32_t r = 0u;
        for (; r + 4u <= n; r += 4u) {
            T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
            std::memcpy(&v0, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            std::memcpy(&v1, raw + static_cast<size_t>(r + 1u) * sizeof(T), sizeof(T));
            std::memcpy(&v2, raw + static_cast<size_t>(r + 2u) * sizeof(T), sizeof(T));
            std::memcpy(&v3, raw + static_cast<size_t>(r + 3u) * sizeof(T), sizeof(T));
            s0 += static_cast<int64_t>(v0);
            s1 += static_cast<int64_t>(v1);
            s2 += static_cast<int64_t>(v2);
            s3 += static_cast<int64_t>(v3);
        }
        __int128 stot = (s0 + s1) + (s2 + s3);
        for (; r < n; ++r) {
            T v = 0;
            std::memcpy(&v, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            stot += static_cast<int64_t>(v);
        }
        sum_out = stot;
        return;
    }
    int64_t lmin = min_io;
    int64_t lmax = max_io;
    __int128 stot = 0;
    for (uint32_t r = 0u; r < n; ++r) {
        T tv = 0;
        std::memcpy(&tv, raw + static_cast<size_t>(r) * sizeof(T), sizeof(T));
        const int64_t v = static_cast<int64_t>(tv);
        stot += v;
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    sum_out = stot;
    min_io = lmin;
    max_io = lmax;
}

// Compressed-domain CONSTANT/RLE/RAW_FIXED/FOR_BP/DICT_BP/BYTE_SPLIT/DICT_BYTE_SPLIT fast
// single-column reduction (zero row expansion, zero per-row buffer allocations!).
static bool TryReduceSingleColCompressed(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                         const uint8_t *inner, uint32_t inner_len,
                                         const GpuFiltTopNPredItem *opt_pred, bool need_minmax,
                                         UngroupedAggAccum &acc, bool need_sum = true) {
    if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u) {
        if (opt_pred && opt_pred->op == kCpuPredIsNull) {
            acc.count += cd.row_count;
        }
        return true;
    }
    if (cd.validity_mode != TZDB_VAL_ALL_VALID) return false;
    if (opt_pred && ZoneMapProvesAllPass(cd, *opt_pred)) {
        opt_pred = nullptr;
    }
    if (!opt_pred && !need_sum && !need_minmax) {
        acc.count += cd.row_count;
        return true;
    }
    const uint8_t eff_codec = (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA && inner != nullptr)
                                  ? static_cast<uint8_t>(TZDB_INNER_RAW_FIXED)
                                  : cd.inner_codec;
    if (eff_codec == TZDB_INNER_CONSTANT) {
        const uint32_t need = (sc.type_width == 16u) ? 16u : 8u;
        if (!inner || inner_len < need) return false;
        const int64_t v = ReadFixedElemAsI64(inner, sc.logical_type);
        if (!opt_pred || EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v)) {
            acc.count += cd.row_count;
            if (need_sum) {
                acc.sum += static_cast<__int128>(v) * static_cast<__int128>(cd.row_count);
            }
            if (v < acc.min_v) acc.min_v = v;
            if (v > acc.max_v) acc.max_v = v;
        }
        return true;
    }
    if (eff_codec == TZDB_INNER_RLE) {
        if (!inner || inner_len < sizeof(TzdbInnerRleHeader)) return false;
        TzdbInnerRleHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t vals_padded = tzdb_align_up_u32(hdr.num_runs * hdr.elem_bytes, 4u);
        const uint64_t need = static_cast<uint64_t>(sizeof(hdr)) + vals_padded +
                              static_cast<uint64_t>(hdr.num_runs) * 4ULL;
        if (hdr.elem_bytes != sc.type_width || need > inner_len) return false;
        const uint8_t *rvals = inner + sizeof(hdr);
        const uint8_t *rlens_ptr = rvals + vals_padded;
        uint64_t lcnt = 0ULL;
        __int128 lsum = 0;
        const bool safe_i64_sum = ZoneMapProvesSafeI64Sum(cd, sc.type_width);
        if (!need_minmax &&
            (!opt_pred || opt_pred->op == tqex_gpu_store::RP_EQ ||
             opt_pred->op == tqex_gpu_store::RP_NE)) {
            bool dispatched = true;
            if (!opt_pred) {
                switch (sc.logical_type) {
                case TZDB_TYPE_BOOL:
                case TZDB_TYPE_UINT8:
                    ReduceRleAllValidNoMinMax<uint8_t>(rvals, rlens_ptr, hdr.num_runs,
                                                       safe_i64_sum, lcnt, lsum);
                    break;
                case TZDB_TYPE_INT8:
                    ReduceRleAllValidNoMinMax<int8_t>(rvals, rlens_ptr, hdr.num_runs, safe_i64_sum,
                                                      lcnt, lsum);
                    break;
                case TZDB_TYPE_INT16:
                    ReduceRleAllValidNoMinMax<int16_t>(rvals, rlens_ptr, hdr.num_runs,
                                                       safe_i64_sum, lcnt, lsum);
                    break;
                case TZDB_TYPE_UINT16:
                    ReduceRleAllValidNoMinMax<uint16_t>(rvals, rlens_ptr, hdr.num_runs,
                                                        safe_i64_sum, lcnt, lsum);
                    break;
                case TZDB_TYPE_INT32:
                case TZDB_TYPE_DATE:
                    ReduceRleAllValidNoMinMax<int32_t>(rvals, rlens_ptr, hdr.num_runs,
                                                       safe_i64_sum, lcnt, lsum);
                    break;
                case TZDB_TYPE_UINT32:
                    ReduceRleAllValidNoMinMax<uint32_t>(rvals, rlens_ptr, hdr.num_runs,
                                                        safe_i64_sum, lcnt, lsum);
                    break;
                case TZDB_TYPE_INT64:
                case TZDB_TYPE_TIMESTAMP:
                case TZDB_TYPE_TIMESTAMP_S:
                case TZDB_TYPE_TIMESTAMP_MS:
                case TZDB_TYPE_TIMESTAMP_NS:
                    ReduceRleAllValidNoMinMax<int64_t>(rvals, rlens_ptr, hdr.num_runs,
                                                       safe_i64_sum, lcnt, lsum);
                    break;
                default:
                    dispatched = false;
                    break;
                }
            } else {
                const bool is_eq = (opt_pred->op == tqex_gpu_store::RP_EQ);
                const int64_t target = opt_pred->vals[0];
                switch (sc.logical_type) {
                case TZDB_TYPE_BOOL:
                case TZDB_TYPE_UINT8:
                    ReduceRleEqNeNoMinMax<uint8_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                   is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                   lsum);
                    break;
                case TZDB_TYPE_INT8:
                    ReduceRleEqNeNoMinMax<int8_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                  is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                  lsum);
                    break;
                case TZDB_TYPE_INT16:
                    ReduceRleEqNeNoMinMax<int16_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                   is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                   lsum);
                    break;
                case TZDB_TYPE_UINT16:
                    ReduceRleEqNeNoMinMax<uint16_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                    is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                    lsum);
                    break;
                case TZDB_TYPE_INT32:
                case TZDB_TYPE_DATE:
                    ReduceRleEqNeNoMinMax<int32_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                   is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                   lsum);
                    break;
                case TZDB_TYPE_UINT32:
                    ReduceRleEqNeNoMinMax<uint32_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                    is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                    lsum);
                    break;
                case TZDB_TYPE_INT64:
                case TZDB_TYPE_TIMESTAMP:
                case TZDB_TYPE_TIMESTAMP_S:
                case TZDB_TYPE_TIMESTAMP_MS:
                case TZDB_TYPE_TIMESTAMP_NS:
                    ReduceRleEqNeNoMinMax<int64_t>(rvals, rlens_ptr, hdr.num_runs, cd.row_count,
                                                   is_eq, need_sum, safe_i64_sum, target, lcnt,
                                                   lsum);
                    break;
                default:
                    dispatched = false;
                    break;
                }
            }
            if (dispatched) {
                acc.count += lcnt;
                acc.sum += lsum;
                return true;
            }
        }
        int64_t lmin = acc.min_v;
        int64_t lmax = acc.max_v;
        for (uint32_t r = 0u; r < hdr.num_runs; ++r) {
            const int64_t v = ReadFixedElemAsI64(rvals + static_cast<size_t>(r) * hdr.elem_bytes,
                                                 sc.logical_type);
            if (opt_pred &&
                !EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v)) {
                continue;
            }
            const uint32_t rlen = tzdb_read_u32_le(rlens_ptr + static_cast<size_t>(r) * 4u);
            if (rlen == 0u) continue;
            lcnt += rlen;
            if (need_sum) lsum += static_cast<__int128>(v) * static_cast<__int128>(rlen);
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
        acc.count += lcnt;
        acc.sum += lsum;
        acc.min_v = lmin;
        acc.max_v = lmax;
        return true;
    }
    if (!opt_pred && !need_minmax && eff_codec == TZDB_INNER_BYTE_SPLIT && inner &&
        inner_len >= sizeof(TzdbInnerByteSplitHeader)) {
        TzdbInnerByteSplitHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint64_t pbytes = static_cast<uint64_t>(hdr.active_bytes) * n;
        if (hdr.num_rows != n || hdr.elem_bytes != sc.type_width || hdr.elem_bytes > 8u ||
            hdr.active_bytes == 0u || hdr.active_bytes > hdr.elem_bytes ||
            sizeof(hdr) + pbytes > inner_len) {
            return false;
        }
        const uint8_t *planes = inner + sizeof(hdr);
        const uint64_t scale_factor =
            ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor
                                                                                : 1ULL;
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) == 0u) {
            // Exact byte-plane summation: sum_r (base + scale * sum_b 2^(8b) * plane[b][r])
            // 4-way unrolled per plane for optimal SIMD auto-vectorization.
            uint8_t base_raw[8];
            std::memcpy(base_raw, &hdr.base_val, 8u);
            const int64_t base_v = ReadFixedElemAsI64(base_raw, sc.logical_type);
            __int128 delta_sum = 0;
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                const uint8_t *pb = planes + static_cast<size_t>(b) * n;
                uint64_t psum = 0ULL;
                if (n <= 16777215u) {
                    uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
                    uint32_t r = 0u;
                    for (; r + 4u <= n; r += 4u) {
                        s0 += pb[r];
                        s1 += pb[r + 1u];
                        s2 += pb[r + 2u];
                        s3 += pb[r + 3u];
                    }
                    uint32_t psum32 = (s0 + s1) + (s2 + s3);
                    for (; r < n; ++r) psum32 += pb[r];
                    psum = static_cast<uint64_t>(psum32);
                } else {
                    for (uint32_t r = 0u; r < n; ++r) psum += pb[r];
                }
                delta_sum += static_cast<__int128>(psum) *
                             static_cast<__int128>(1ULL << (b * 8u));
            }
            acc.count += n;
            acc.sum += static_cast<__int128>(base_v) * static_cast<__int128>(n) +
                       delta_sum * static_cast<__int128>(scale_factor);
            return true;
        } else {
            // Hoisted typed zigzag-delta reduction (zero per-row switch/memcpy).
            __int128 lsum = 0;
            bool ok_zz = true;
            switch (sc.logical_type) {
            case TZDB_TYPE_BOOL:
            case TZDB_TYPE_UINT8:
                lsum = ReduceByteSplitZigZagTyped<uint8_t>(planes, n, hdr.active_bytes,
                                                           hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_INT8:
                lsum = ReduceByteSplitZigZagTyped<int8_t>(planes, n, hdr.active_bytes,
                                                          hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_INT16:
                lsum = ReduceByteSplitZigZagTyped<int16_t>(planes, n, hdr.active_bytes,
                                                           hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_UINT16:
                lsum = ReduceByteSplitZigZagTyped<uint16_t>(planes, n, hdr.active_bytes,
                                                            hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_INT32:
            case TZDB_TYPE_DATE:
                lsum = ReduceByteSplitZigZagTyped<int32_t>(planes, n, hdr.active_bytes,
                                                           hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_UINT32:
                lsum = ReduceByteSplitZigZagTyped<uint32_t>(planes, n, hdr.active_bytes,
                                                            hdr.base_val, scale_factor);
                break;
            case TZDB_TYPE_INT64:
            case TZDB_TYPE_TIMESTAMP:
            case TZDB_TYPE_TIMESTAMP_S:
            case TZDB_TYPE_TIMESTAMP_MS:
            case TZDB_TYPE_TIMESTAMP_NS:
                lsum = ReduceByteSplitZigZagTyped<int64_t>(planes, n, hdr.active_bytes,
                                                           hdr.base_val, scale_factor);
                break;
            default:
                ok_zz = false;
                break;
            }
            if (!ok_zz) return false;
            acc.count += n;
            acc.sum += lsum;
            return true;
        }
    }
    if (eff_codec == TZDB_INNER_DICT_BYTE_SPLIT && inner &&
        inner_len >= sizeof(TzdbInnerDictBsHeader)) {
        TzdbInnerDictBsHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint32_t dpadded = tzdb_align_up_u32(hdr.num_dict * hdr.elem_bytes, 8u);
        const uint64_t cbytes = static_cast<uint64_t>(hdr.code_bytes) * n;
        if (hdr.num_dict == 0u || hdr.num_dict > 65536u || hdr.num_rows != n ||
            hdr.elem_bytes != sc.type_width || (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            sizeof(hdr) + dpadded + cbytes > inner_len) {
            return false;
        }
        const uint8_t *dvals = inner + sizeof(hdr);
        const uint8_t *cp = dvals + dpadded;
        uint64_t lcnt = 0ULL;
        __int128 lsum = 0;
        int64_t lmin = acc.min_v;
        int64_t lmax = acc.max_v;
        if (hdr.code_bytes == 1u) {
            uint32_t h0[256];
            uint32_t h1[256];
            uint32_t h2[256];
            uint32_t h3[256];
            std::memset(h0, 0, sizeof(h0));
            std::memset(h1, 0, sizeof(h1));
            std::memset(h2, 0, sizeof(h2));
            std::memset(h3, 0, sizeof(h3));
            uint32_t r = 0u;
            for (; r + 4u <= n; r += 4u) {
                h0[cp[r]] += 1u;
                h1[cp[r + 1u]] += 1u;
                h2[cp[r + 2u]] += 1u;
                h3[cp[r + 3u]] += 1u;
            }
            for (; r < n; ++r) h0[cp[r]] += 1u;
            for (uint32_t d = 0u; d < hdr.num_dict; ++d) {
                const uint32_t cnt = h0[d] + h1[d] + h2[d] + h3[d];
                if (cnt == 0u) continue;
                const int64_t v =
                    ReadFixedElemAsI64(dvals + static_cast<size_t>(d) * hdr.elem_bytes,
                                       sc.logical_type);
                if (opt_pred &&
                    !EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v)) {
                    continue;
                }
                lcnt += cnt;
                if (need_sum) lsum += static_cast<__int128>(v) * static_cast<__int128>(cnt);
                if (v < lmin) lmin = v;
                if (v > lmax) lmax = v;
            }
        } else {
            std::vector<uint32_t> hist(hdr.num_dict, 0u);
            const uint8_t *cp1 = cp + n;
            uint32_t r = 0u;
            for (; r + 4u <= n; r += 4u) {
                const uint32_t c0 =
                    static_cast<uint32_t>(cp[r]) | (static_cast<uint32_t>(cp1[r]) << 8u);
                const uint32_t c1 = static_cast<uint32_t>(cp[r + 1u]) |
                                    (static_cast<uint32_t>(cp1[r + 1u]) << 8u);
                const uint32_t c2 = static_cast<uint32_t>(cp[r + 2u]) |
                                    (static_cast<uint32_t>(cp1[r + 2u]) << 8u);
                const uint32_t c3 = static_cast<uint32_t>(cp[r + 3u]) |
                                    (static_cast<uint32_t>(cp1[r + 3u]) << 8u);
                if (c0 < hdr.num_dict) hist[c0] += 1u;
                if (c1 < hdr.num_dict) hist[c1] += 1u;
                if (c2 < hdr.num_dict) hist[c2] += 1u;
                if (c3 < hdr.num_dict) hist[c3] += 1u;
            }
            for (; r < n; ++r) {
                const uint32_t code =
                    static_cast<uint32_t>(cp[r]) | (static_cast<uint32_t>(cp1[r]) << 8u);
                if (code < hdr.num_dict) hist[code] += 1u;
            }
            for (uint32_t d = 0u; d < hdr.num_dict; ++d) {
                if (hist[d] == 0u) continue;
                const int64_t v =
                    ReadFixedElemAsI64(dvals + static_cast<size_t>(d) * hdr.elem_bytes,
                                       sc.logical_type);
                if (opt_pred &&
                    !EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v)) {
                    continue;
                }
                lcnt += hist[d];
                if (need_sum) lsum += static_cast<__int128>(v) * static_cast<__int128>(hist[d]);
                if (v < lmin) lmin = v;
                if (v > lmax) lmax = v;
            }
        }
        acc.count += lcnt;
        acc.sum += lsum;
        acc.min_v = lmin;
        acc.max_v = lmax;
        return true;
    }
    if (eff_codec == TZDB_INNER_RAW_FIXED && inner &&
        inner_len >= sizeof(TzdbInnerRawFixedHeader)) {
        TzdbInnerRawFixedHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const size_t data_bytes = static_cast<size_t>(n) * static_cast<size_t>(sc.type_width);
        if (hdr.num_rows != n || hdr.elem_bytes != sc.type_width ||
            sizeof(hdr) + data_bytes > inner_len) {
            return false;
        }
        const uint8_t *raw = inner + sizeof(hdr);
        uint64_t lcnt = n;
        __int128 lsum = 0;
        int64_t lmin = acc.min_v;
        int64_t lmax = acc.max_v;
        if (!opt_pred) {
            switch (sc.logical_type) {
            case TZDB_TYPE_BOOL:
            case TZDB_TYPE_UINT8:
                ReduceRawFixedAllValid<uint8_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT8:
                ReduceRawFixedAllValid<int8_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT16:
                ReduceRawFixedAllValid<int16_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_UINT16:
                ReduceRawFixedAllValid<uint16_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT32:
            case TZDB_TYPE_DATE:
                ReduceRawFixedAllValid<int32_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_UINT32:
                ReduceRawFixedAllValid<uint32_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT64:
            case TZDB_TYPE_TIMESTAMP:
            case TZDB_TYPE_TIMESTAMP_S:
            case TZDB_TYPE_TIMESTAMP_MS:
            case TZDB_TYPE_TIMESTAMP_NS:
                ReduceRawFixedAllValid<int64_t>(raw, n, need_minmax, lsum, lmin, lmax);
                break;
            default:
                return false;
            }
        } else {
            switch (sc.logical_type) {
            case TZDB_TYPE_BOOL:
            case TZDB_TYPE_UINT8:
                ReduceRawFixedPredTyped<uint8_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                 lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT8:
                ReduceRawFixedPredTyped<int8_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT16:
                ReduceRawFixedPredTyped<int16_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                 lsum, lmin, lmax);
                break;
            case TZDB_TYPE_UINT16:
                ReduceRawFixedPredTyped<uint16_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                  lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT32:
            case TZDB_TYPE_DATE:
                ReduceRawFixedPredTyped<int32_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                 lsum, lmin, lmax);
                break;
            case TZDB_TYPE_UINT32:
                ReduceRawFixedPredTyped<uint32_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                  lsum, lmin, lmax);
                break;
            case TZDB_TYPE_INT64:
            case TZDB_TYPE_TIMESTAMP:
            case TZDB_TYPE_TIMESTAMP_S:
            case TZDB_TYPE_TIMESTAMP_MS:
            case TZDB_TYPE_TIMESTAMP_NS:
                ReduceRawFixedPredTyped<int64_t>(raw, n, *opt_pred, need_sum, need_minmax, lcnt,
                                                 lsum, lmin, lmax);
                break;
            default:
                return false;
            }
        }
        acc.count += lcnt;
        acc.sum += lsum;
        acc.min_v = lmin;
        acc.max_v = lmax;
        return true;
    }
    if (eff_codec == TZDB_INNER_FOR_BP && inner &&
        inner_len >= sizeof(TzdbInnerForBpHeader)) {
        TzdbInnerForBpHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint32_t bw = hdr.bit_width;
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, bw);
        int64_t type_max = 0LL;
        if (hdr.num_rows != n || hdr.elem_bytes != sc.type_width || bw > 64u ||
            sizeof(hdr) + pbytes > inner_len || !FixedTypeMaxI64(sc.logical_type, type_max)) {
            return false;
        }
        uint8_t base_raw[8];
        std::memcpy(base_raw, &hdr.base_val, 8u);
        const int64_t base_v = ReadFixedElemAsI64(base_raw, sc.logical_type);
        if (bw == 0u) {
            if (!opt_pred ||
                EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, base_v)) {
                acc.count += n;
                if (need_sum) {
                    acc.sum += static_cast<__int128>(base_v) * static_cast<__int128>(n);
                }
                if (base_v < acc.min_v) acc.min_v = base_v;
                if (base_v > acc.max_v) acc.max_v = base_v;
            }
            return true;
        }
        const uint8_t *packed = inner + sizeof(hdr);
        if (bw == 1u &&
            static_cast<__int128>(base_v) + 1 <= static_cast<__int128>(type_max)) {
            const uint32_t full_words = n >> 6u;
            uint64_t ones = 0ULL;
            for (uint32_t w = 0u; w < full_words; ++w) {
                uint64_t word = 0ULL;
                std::memcpy(&word, packed + static_cast<size_t>(w) * 8u, 8u);
                ones += static_cast<uint64_t>(__builtin_popcountll(word));
            }
            const uint32_t rem = n & 63u;
            if (rem > 0u) {
                const uint32_t byte_off = full_words * 8u;
                const uint32_t avail_bytes = pbytes - byte_off;
                uint64_t tail_word = 0ULL;
                std::memcpy(&tail_word, packed + byte_off, std::min<uint32_t>(8u, avail_bytes));
                tail_word &= (1ULL << rem) - 1ULL;
                ones += static_cast<uint64_t>(__builtin_popcountll(tail_word));
            }
            const uint64_t zeros = static_cast<uint64_t>(n) - ones;
            const int64_t v0 = base_v;
            const int64_t v1 = base_v + 1LL;
            if (zeros > 0ULL &&
                (!opt_pred ||
                 EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v0))) {
                acc.count += zeros;
                if (need_sum) acc.sum += static_cast<__int128>(v0) * static_cast<__int128>(zeros);
                if (v0 < acc.min_v) acc.min_v = v0;
                if (v0 > acc.max_v) acc.max_v = v0;
            }
            if (ones > 0ULL &&
                (!opt_pred ||
                 EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v1))) {
                acc.count += ones;
                if (need_sum) acc.sum += static_cast<__int128>(v1) * static_cast<__int128>(ones);
                if (v1 < acc.min_v) acc.min_v = v1;
                if (v1 > acc.max_v) acc.max_v = v1;
            }
            return true;
        }
        if (opt_pred != nullptr) {
            return false;
        }
        if (bw == 64u) {
            if (sc.type_width != 8u) return false;
            uint64_t base_u = 0ULL;
            std::memcpy(&base_u, &hdr.base_val, 8u);
            __int128 lsum = 0;
            int64_t lmin = acc.min_v;
            int64_t lmax = acc.max_v;
            for (uint32_t r = 0u; r < n; ++r) {
                uint64_t d = 0ULL;
                std::memcpy(&d, packed + static_cast<size_t>(r) * 8u, 8u);
                const int64_t v = static_cast<int64_t>(base_u + d);
                lsum += v;
                if (need_minmax) {
                    if (v < lmin) lmin = v;
                    if (v > lmax) lmax = v;
                }
            }
            acc.count += n;
            acc.sum += lsum;
            if (need_minmax) {
                acc.min_v = lmin;
                acc.max_v = lmax;
            }
            return true;
        }
        const uint64_t max_possible = (1ULL << bw) - 1ULL;
        if (static_cast<__int128>(base_v) + static_cast<__int128>(max_possible) >
            static_cast<__int128>(type_max)) {
            return false;
        }
        __int128 delta_sum = 0;
        uint64_t min_d = std::numeric_limits<uint64_t>::max();
        uint64_t max_d = 0ULL;
        if (!need_minmax && (bw == 8u || bw == 16u || bw == 32u)) {
            if (bw == 8u) {
                uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;
                uint32_t r = 0u;
                for (; r + 4u <= n; r += 4u) {
                    s0 += packed[r];
                    s1 += packed[r + 1u];
                    s2 += packed[r + 2u];
                    s3 += packed[r + 3u];
                }
                uint64_t dsum = (s0 + s1) + (s2 + s3);
                for (; r < n; ++r) dsum += packed[r];
                delta_sum = static_cast<__int128>(dsum);
            } else if (bw == 16u) {
                uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;
                uint32_t r = 0u;
                for (; r + 4u <= n; r += 4u) {
                    uint16_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    std::memcpy(&a0, packed + static_cast<size_t>(r) * 2u, 2u);
                    std::memcpy(&a1, packed + static_cast<size_t>(r + 1u) * 2u, 2u);
                    std::memcpy(&a2, packed + static_cast<size_t>(r + 2u) * 2u, 2u);
                    std::memcpy(&a3, packed + static_cast<size_t>(r + 3u) * 2u, 2u);
                    s0 += a0;
                    s1 += a1;
                    s2 += a2;
                    s3 += a3;
                }
                uint64_t dsum = (s0 + s1) + (s2 + s3);
                for (; r < n; ++r) {
                    uint16_t a = 0u;
                    std::memcpy(&a, packed + static_cast<size_t>(r) * 2u, 2u);
                    dsum += a;
                }
                delta_sum = static_cast<__int128>(dsum);
            } else {
                uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;
                uint32_t r = 0u;
                for (; r + 4u <= n; r += 4u) {
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    std::memcpy(&a0, packed + static_cast<size_t>(r) * 4u, 4u);
                    std::memcpy(&a1, packed + static_cast<size_t>(r + 1u) * 4u, 4u);
                    std::memcpy(&a2, packed + static_cast<size_t>(r + 2u) * 4u, 4u);
                    std::memcpy(&a3, packed + static_cast<size_t>(r + 3u) * 4u, 4u);
                    s0 += a0;
                    s1 += a1;
                    s2 += a2;
                    s3 += a3;
                }
                uint64_t dsum = (s0 + s1) + (s2 + s3);
                for (; r < n; ++r) {
                    uint32_t a = 0u;
                    std::memcpy(&a, packed + static_cast<size_t>(r) * 4u, 4u);
                    dsum += a;
                }
                delta_sum = static_cast<__int128>(dsum);
            }
        } else if (bw <= 32u) {
            const uint32_t nwords = pbytes / 4u;
            const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
            uint64_t bitbuf = 0ULL;
            uint32_t avail = 0u;
            uint32_t widx = 0u;
            if (!need_minmax && n <= (1u << 30)) {
                uint64_t dsum64 = 0ULL;
                for (uint32_t r = 0u; r < n; ++r) {
                    if (avail < bw) {
                        uint32_t w = 0u;
                        if (widx < nwords) {
                            std::memcpy(&w, packed + static_cast<size_t>(widx) * 4u, 4u);
                            ++widx;
                        }
                        bitbuf |= static_cast<uint64_t>(w) << avail;
                        avail += 32u;
                    }
                    dsum64 += (bitbuf & mask);
                    bitbuf >>= bw;
                    avail -= bw;
                }
                delta_sum = static_cast<__int128>(dsum64);
            } else {
                for (uint32_t r = 0u; r < n; ++r) {
                    if (avail < bw) {
                        uint32_t w = 0u;
                        if (widx < nwords) {
                            std::memcpy(&w, packed + static_cast<size_t>(widx) * 4u, 4u);
                            ++widx;
                        }
                        bitbuf |= static_cast<uint64_t>(w) << avail;
                        avail += 32u;
                    }
                    const uint64_t d = bitbuf & mask;
                    bitbuf >>= bw;
                    avail -= bw;
                    delta_sum += static_cast<__int128>(d);
                    if (d < min_d) min_d = d;
                    if (d > max_d) max_d = d;
                }
            }
        } else {
            const uint64_t mask = (1ULL << bw) - 1ULL;
            for (uint32_t r = 0u; r < n; ++r) {
                const uint64_t bp = static_cast<uint64_t>(r) * bw;
                const uint32_t wi = static_cast<uint32_t>(bp >> 6u);
                const uint32_t sh = static_cast<uint32_t>(bp & 63ULL);
                uint64_t w0 = 0ULL;
                std::memcpy(&w0, packed + static_cast<size_t>(wi) * 8u, 8u);
                uint64_t v = w0 >> sh;
                if (sh + bw > 64u) {
                    uint64_t w1 = 0ULL;
                    std::memcpy(&w1, packed + static_cast<size_t>(wi + 1u) * 8u, 8u);
                    v |= (w1 << (64u - sh));
                }
                const uint64_t d = v & mask;
                delta_sum += static_cast<__int128>(d);
                if (need_minmax) {
                    if (d < min_d) min_d = d;
                    if (d > max_d) max_d = d;
                }
            }
        }
        acc.count += n;
        acc.sum += static_cast<__int128>(base_v) * static_cast<__int128>(n) + delta_sum;
        if (need_minmax) {
            const int64_t mn = base_v + static_cast<int64_t>(min_d);
            const int64_t mx = base_v + static_cast<int64_t>(max_d);
            if (mn < acc.min_v) acc.min_v = mn;
            if (mx > acc.max_v) acc.max_v = mx;
        }
        return true;
    }
    if (eff_codec == TZDB_INNER_DICT_BP && inner &&
        inner_len >= sizeof(TzdbInnerDictBpHeader)) {
        TzdbInnerDictBpHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * sc.type_width, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(n, hdr.bit_width);
        if (hdr.num_dict == 0u || hdr.num_rows != n || hdr.elem_bytes != sc.type_width ||
            hdr.bit_width > 32u || sizeof(hdr) + dict_padded + pbytes > inner_len) {
            return false;
        }
        const uint8_t *dvals = inner + sizeof(hdr);
        const uint8_t *packed = dvals + dict_padded;
        uint32_t stack_hist[256];
        std::vector<uint32_t> heap_hist;
        uint32_t *hist = nullptr;
        if (hdr.num_dict <= 256u) {
            std::memset(stack_hist, 0, sizeof(uint32_t) * hdr.num_dict);
            hist = stack_hist;
        } else {
            heap_hist.assign(hdr.num_dict, 0u);
            hist = heap_hist.data();
        }
        const uint32_t bw = hdr.bit_width;
        if (bw == 0u) {
            hist[0] = n;
        } else {
            const uint32_t nwords = pbytes / 4u;
            const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
            uint64_t bitbuf = 0ULL;
            uint32_t avail = 0u;
            uint32_t widx = 0u;
            for (uint32_t r = 0u; r < n; ++r) {
                if (avail < bw) {
                    uint32_t w = 0u;
                    if (widx < nwords) {
                        std::memcpy(&w, packed + static_cast<size_t>(widx) * 4u, 4u);
                        ++widx;
                    }
                    bitbuf |= static_cast<uint64_t>(w) << avail;
                    avail += 32u;
                }
                const uint32_t code = static_cast<uint32_t>(bitbuf & mask);
                bitbuf >>= bw;
                avail -= bw;
                if (code >= hdr.num_dict) return false;
                hist[code] += 1u;
            }
        }
        uint64_t lcnt = 0ULL;
        __int128 lsum = 0;
        int64_t lmin = acc.min_v;
        int64_t lmax = acc.max_v;
        for (uint32_t d = 0u; d < hdr.num_dict; ++d) {
            if (hist[d] == 0u) continue;
            const int64_t v =
                ReadFixedElemAsI64(dvals + static_cast<size_t>(d) * sc.type_width,
                                   sc.logical_type);
            if (opt_pred &&
                !EvalFixedPred(opt_pred->op, opt_pred->in_count, opt_pred->vals, true, v)) {
                continue;
            }
            lcnt += hist[d];
            if (need_sum) lsum += static_cast<__int128>(v) * static_cast<__int128>(hist[d]);
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
        acc.count += lcnt;
        acc.sum += lsum;
        acc.min_v = lmin;
        acc.max_v = lmax;
        return true;
    }
    return false;
}

static bool ExecuteShape1Ungrouped(ExecutionContext &context, DuckTableEntry &dt,
                                   const TzdbTableHandle &tz, const NativePlan &plan,
                                   DataChunk &chunk, exec_detail::TqexExecutionSourceState &state,
                                   CpuPlanPruneHandoff *handoff) {
    (void)context;
    const NativeScanSpec &scan = *plan.scan;
    if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
        const idx_t col_slot = scan.projection_ids.empty()
                                   ? plan.linear_input_index
                                   : static_cast<idx_t>(scan.projection_ids[plan.linear_input_index]);
        const uint32_t val_cidx =
            static_cast<uint32_t>(ResolveLateFetchStorageIndex(dt, scan.column_ids[col_slot]).GetPrimaryIndex());
        std::vector<GpuFiltTopNPredItem> lin_preds;
        std::vector<uint32_t> pred_cids;
        if (handoff && handoff->has_linear_preds) {
            lin_preds = std::move(handoff->linear_preds);
            pred_cids = std::move(handoff->linear_pred_cids);
        } else if (!ExtractLinearPreds(plan, dt, lin_preds, pred_cids)) {
            return false;
        }

        RowGroupPruneResult pr;
        if (handoff && handoff->has_prune) {
            pr = std::move(handoff->prune_result);
        } else if (!PruneLinearTzdbRgsDirect(tz, dt, scan, lin_preds, pred_cids, pr)) {
            return false;
        }
        if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));

        std::vector<uint32_t> rg_ids;
        rg_ids.reserve(pr.surviving.size());
        for (size_t i = 0u; i < pr.surviving.size(); ++i) rg_ids.push_back(pr.surviving[i].rg_idx);

        std::vector<uint32_t> uniq_cols = pred_cids;
        uniq_cols.push_back(val_cidx);
        std::sort(uniq_cols.begin(), uniq_cols.end());
        uniq_cols.erase(std::unique(uniq_cols.begin(), uniq_cols.end()), uniq_cols.end());

        std::unordered_map<uint32_t, std::vector<std::shared_ptr<const std::vector<uint8_t>>>>
            col_inners;
        std::string err;
        for (size_t i = 0u; i < uniq_cols.size(); ++i) {
            if (!LoadInnerChunksBatch(tz, uniq_cols[i], rg_ids, col_inners[uniq_cols[i]], err)) {
                return false;
            }
        }

        const size_t nrg = rg_ids.size();
        std::vector<UngroupedAggAccum> rg_acc(nrg);
        std::atomic<bool> failed(false);
        const bool single_col_same =
            (uniq_cols.size() == 1u && lin_preds.size() <= 1u);

        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            UngroupedAggAccum acc;
            if (single_col_same) {
                const TzdbChunkDesc &cd = tz.chunk(val_cidx, rg);
                const TzdbColSchema &sc = tz.col_schema(val_cidx);
                const auto &inptr = col_inners[val_cidx][ri];
                const GpuFiltTopNPredItem *pptr = lin_preds.empty() ? nullptr : &lin_preds[0];
                if (TryReduceSingleColCompressed(cd, sc, inptr ? inptr->data() : nullptr,
                                                 inptr ? static_cast<uint32_t>(inptr->size()) : 0u,
                                                 pptr, false, acc)) {
                    rg_acc[ri] = acc;
                    return;
                }
            }
            std::vector<int64_t> vdata;
            std::vector<uint64_t> vvbits;
            bool v_all_valid = false, v_all_null = false;
            std::string lerr;
            if (!DecodeFixedRgInnerToI64(tz, val_cidx, rg, col_inners[val_cidx][ri], vdata, vvbits,
                                         v_all_valid, v_all_null, lerr)) {
                failed.store(true, std::memory_order_release);
                return;
            }
            const uint32_t nrows = tz.row_count(rg);
            if (v_all_null || nrows == 0u) return;

            std::vector<uint8_t> mask;
            if (!lin_preds.empty()) {
                mask.assign(nrows, 1u);
                for (size_t p = 0u; p < lin_preds.size(); ++p) {
                    const uint32_t pc = pred_cids[p];
                    std::vector<int64_t> pvals;
                    std::vector<uint64_t> pvbits;
                    bool pall_valid = false, pall_null = false;
                    if (pc == val_cidx) {
                        for (uint32_t r = 0u; r < nrows; ++r) {
                            if (!mask[r]) continue;
                            const bool ok = v_all_valid || BitValid(vvbits.data(), r);
                            if (!EvalFixedPred(lin_preds[p].op, lin_preds[p].in_count,
                                               lin_preds[p].vals, ok, vdata[r])) {
                                mask[r] = 0u;
                            }
                        }
                    } else {
                        if (!DecodeFixedRgInnerToI64(tz, pc, rg, col_inners[pc][ri], pvals, pvbits,
                                                     pall_valid, pall_null, lerr)) {
                            failed.store(true, std::memory_order_release);
                            return;
                        }
                        for (uint32_t r = 0u; r < nrows; ++r) {
                            if (!mask[r]) continue;
                            const bool ok = !pall_null && (pall_valid || BitValid(pvbits.data(), r));
                            if (!EvalFixedPred(lin_preds[p].op, lin_preds[p].in_count,
                                               lin_preds[p].vals, ok, ok ? pvals[r] : 0LL)) {
                                mask[r] = 0u;
                            }
                        }
                    }
                }
            }
            if (mask.empty() && v_all_valid) {
                __int128 s = 0;
                for (uint32_t r = 0u; r < nrows; ++r) s += vdata[r];
                acc.count = nrows;
                acc.sum = s;
            } else {
                for (uint32_t r = 0u; r < nrows; ++r) {
                    if (!mask.empty() && !mask[r]) continue;
                    if (!v_all_valid && !BitValid(vvbits.data(), r)) continue;
                    acc.count += 1ULL;
                    acc.sum += vdata[r];
                }
            }
            rg_acc[ri] = acc;
        });
        if (failed.load(std::memory_order_acquire)) return false;

        __int128 total_sum = 0;
        uint64_t total_cnt = 0ULL;
        for (size_t ri = 0u; ri < nrg; ++ri) {
            total_sum += rg_acc[ri].sum;
            total_cnt += rg_acc[ri].count;
        }
        hugeint_t base_sum;
        base_sum.lower = static_cast<uint64_t>(total_sum);
        base_sum.upper = static_cast<int64_t>(total_sum >> 64);

        vector<Value> out_values;
        out_values.reserve(plan.linear_aggregate_specs.size());
        for (size_t i = 0u; i < plan.linear_aggregate_specs.size(); ++i) {
            if (total_cnt == 0ULL) {
                out_values.push_back(Value(plan.types[i]));
                continue;
            }
            const auto &spec = plan.linear_aggregate_specs[i];
            hugeint_t scaled_sum;
            hugeint_t offset_term;
            if (!Hugeint::TryMultiply(Hugeint::Convert(spec.scale), base_sum, scaled_sum) ||
                !Hugeint::TryMultiply(Hugeint::Convert(spec.offset),
                                      Hugeint::Convert(static_cast<int64_t>(total_cnt)),
                                      offset_term) ||
                !Hugeint::TryAddInPlace(scaled_sum, offset_term)) {
                return false;
            }
            out_values.push_back(Value::HUGEINT(scaled_sum));
        }

        chunk.SetCardinality(1);
        for (idx_t c = 0u; c < out_values.size(); ++c) {
            chunk.SetValue(c, 0, out_values[c]);
        }
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
        if (state.hook_state_ref) {
            state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_linear_agg");
        }
        return true;
    }

    // UNGROUPED_AGGREGATE_SCAN
    GpuFiltTopNPredSet pset;
    if (handoff && handoff->has_pred_set) {
        pset = std::move(handoff->pred_set);
    } else if (!GpuFiltTopNExtractAllPredicates(plan, false, 8u, pset)) {
        return false;
    }
    RowGroupPruneResult pr;
    if (handoff && handoff->has_prune) {
        pr = std::move(handoff->prune_result);
    } else if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) {
        return false;
    }
    if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));

    std::vector<uint32_t> rg_ids;
    rg_ids.reserve(pr.surviving.size());
    for (size_t i = 0u; i < pr.surviving.size(); ++i) rg_ids.push_back(pr.surviving[i].rg_idx);

    std::vector<uint32_t> pred_cids(pset.fixed_preds.size(), 0u);
    std::vector<uint32_t> uniq_cols;
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        pred_cids[i] = static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex());
        uniq_cols.push_back(pred_cids[i]);
    }
    const size_t num_aggs = plan.aggregates.size();
    std::vector<int32_t> agg_cids(num_aggs, -1);
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (plan.aggregates[a].backend_spec.kind != TQEX_AGGREGATE_KIND_COUNT_STAR) {
            const uint32_t cidx = static_cast<uint32_t>(
                ResolveLateFetchStorageIndex(dt, scan.column_ids[plan.aggregates[a].backend_spec.input_index])
                    .GetPrimaryIndex());
            agg_cids[a] = static_cast<int32_t>(cidx);
            uniq_cols.push_back(cidx);
        }
    }
    std::sort(uniq_cols.begin(), uniq_cols.end());
    uniq_cols.erase(std::unique(uniq_cols.begin(), uniq_cols.end()), uniq_cols.end());
    const size_t nuniq = uniq_cols.size();

    auto find_uniq_slot = [&](uint32_t cidx) -> size_t {
        auto it = std::lower_bound(uniq_cols.begin(), uniq_cols.end(), cidx);
        return static_cast<size_t>(it - uniq_cols.begin());
    };
    std::vector<size_t> pred_uniq_slot(pset.fixed_preds.size(), 0u);
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        pred_uniq_slot[i] = find_uniq_slot(pred_cids[i]);
    }
    std::vector<int32_t> agg_uniq_slot(num_aggs, -1);
    std::vector<uint8_t> col_need_minmax(nuniq, 0u);
    std::vector<uint8_t> col_need_sum(nuniq, 0u);
    bool any_minmax_agg = false;
    bool any_sum_agg = false;
    bool any_non_star_agg = false;
    for (size_t a = 0u; a < num_aggs; ++a) {
        const int32_t k = plan.aggregates[a].backend_spec.kind;
        const bool k_mm = (k == TQEX_AGGREGATE_KIND_MIN || k == TQEX_AGGREGATE_KIND_MAX);
        const bool k_sum = (k == TQEX_AGGREGATE_KIND_SUM || k == TQEX_AGGREGATE_KIND_AVG);
        if (k_mm) any_minmax_agg = true;
        if (k_sum) any_sum_agg = true;
        if (agg_cids[a] >= 0) {
            any_non_star_agg = true;
            const size_t u = find_uniq_slot(static_cast<uint32_t>(agg_cids[a]));
            agg_uniq_slot[a] = static_cast<int32_t>(u);
            if (k_mm) col_need_minmax[u] = 1u;
            if (k_sum) col_need_sum[u] = 1u;
        }
    }

    std::vector<std::vector<std::shared_ptr<const std::vector<uint8_t>>>> col_inners(nuniq);
    std::string err;
    for (size_t u = 0u; u < nuniq; ++u) {
        if (!LoadInnerChunksBatch(tz, uniq_cols[u], rg_ids, col_inners[u], err)) {
            return false;
        }
    }

    const size_t nrg = rg_ids.size();
    std::atomic<bool> failed(false);
    const bool no_filters = pset.fixed_preds.empty();

    std::vector<UngroupedAggAccum> total(num_aggs);

    if (no_filters) {
        uint64_t total_star_rows = 0ULL;
        for (size_t ri = 0u; ri < nrg; ++ri) {
            total_star_rows += static_cast<uint64_t>(tz.row_count(rg_ids[ri]));
        }
        std::vector<UngroupedAggAccum> col_total(nuniq);
        if (nuniq > 0u) {
            std::vector<UngroupedAggAccum> rg_col_acc(nrg * nuniq);
            TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
                if (failed.load(std::memory_order_acquire)) return;
                const uint32_t rg = rg_ids[ri];
                const uint32_t nrows = tz.row_count(rg);
                if (nrows == 0u) return;
                UngroupedAggAccum *row_acc = rg_col_acc.data() + ri * nuniq;
                for (size_t u = 0u; u < nuniq; ++u) {
                    const uint32_t cidx = uniq_cols[u];
                    const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                    const TzdbColSchema &sc = tz.col_schema(cidx);
                    const auto &inptr = col_inners[u][ri];
                    const bool need_mm = (col_need_minmax[u] != 0u);
                    const bool need_sum = (col_need_sum[u] != 0u);
                    UngroupedAggAccum &acc = row_acc[u];
                    if (TryReduceSingleColCompressed(
                            cd, sc, inptr ? inptr->data() : nullptr,
                            inptr ? static_cast<uint32_t>(inptr->size()) : 0u, nullptr, need_mm,
                            acc, need_sum)) {
                        continue;
                    }
                    std::vector<int64_t> vals;
                    std::vector<uint64_t> vbits;
                    bool all_valid = false, all_null = false;
                    std::string lerr;
                    if (!DecodeFixedRgInnerToI64(tz, cidx, rg, inptr, vals, vbits, all_valid,
                                                 all_null, lerr)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    if (!all_null) {
                        if (all_valid) {
                            __int128 s = 0;
                            int64_t mn = std::numeric_limits<int64_t>::max();
                            int64_t mx = std::numeric_limits<int64_t>::min();
                            if (!need_mm && !need_sum) {
                                acc.count = nrows;
                            } else if (!need_mm) {
                                for (uint32_t r = 0u; r < nrows; ++r) s += vals[r];
                                acc.count = nrows;
                                acc.sum = s;
                            } else {
                                for (uint32_t r = 0u; r < nrows; ++r) {
                                    const int64_t v = vals[r];
                                    if (need_sum) s += v;
                                    if (v < mn) mn = v;
                                    if (v > mx) mx = v;
                                }
                                acc.count = nrows;
                                acc.sum = s;
                                acc.min_v = mn;
                                acc.max_v = mx;
                            }
                        } else {
                            for (uint32_t r = 0u; r < nrows; ++r) {
                                if (!BitValid(vbits.data(), r)) continue;
                                const int64_t v = vals[r];
                                acc.count += 1ULL;
                                if (need_sum) acc.sum += v;
                                if (need_mm) {
                                    if (v < acc.min_v) acc.min_v = v;
                                    if (v > acc.max_v) acc.max_v = v;
                                }
                            }
                        }
                    }
                }
            });
            if (failed.load(std::memory_order_acquire)) return false;

            for (size_t ri = 0u; ri < nrg; ++ri) {
                const UngroupedAggAccum *row_acc = rg_col_acc.data() + ri * nuniq;
                for (size_t u = 0u; u < nuniq; ++u) {
                    const UngroupedAggAccum &src = row_acc[u];
                    if (src.count == 0ULL) continue;
                    col_total[u].count += src.count;
                    col_total[u].sum += src.sum;
                    if (src.min_v < col_total[u].min_v) col_total[u].min_v = src.min_v;
                    if (src.max_v > col_total[u].max_v) col_total[u].max_v = src.max_v;
                }
            }
        }
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (plan.aggregates[a].backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
                total[a].count = total_star_rows;
            } else {
                total[a] = col_total[static_cast<size_t>(agg_uniq_slot[a])];
            }
        }
    } else {
        // Fast compressed path when single predicate column and all aggregates are COUNT(*) or on
        // the same column (excluding IS NULL when non-COUNT(*) aggregates are present).
        bool single_pred_all_same_or_star = (pset.fixed_preds.size() == 1u);
        if (single_pred_all_same_or_star &&
            pset.fixed_preds[0].op == kCpuPredIsNull && any_non_star_agg) {
            single_pred_all_same_or_star = false;
        }
        if (single_pred_all_same_or_star) {
            for (size_t a = 0u; a < num_aggs; ++a) {
                if (agg_cids[a] >= 0 && static_cast<uint32_t>(agg_cids[a]) != pred_cids[0]) {
                    single_pred_all_same_or_star = false;
                    break;
                }
            }
        }

        std::vector<UngroupedAggAccum> rg_aggs(nrg * num_aggs);
        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;
            UngroupedAggAccum *row_aggs = rg_aggs.data() + ri * num_aggs;

            if (single_pred_all_same_or_star) {
                const uint32_t pc = pred_cids[0];
                const size_t pu = pred_uniq_slot[0];
                const TzdbChunkDesc &cd = tz.chunk(pc, rg);
                const TzdbColSchema &sc = tz.col_schema(pc);
                const auto &inptr = col_inners[pu][ri];
                UngroupedAggAccum acc;
                if (TryReduceSingleColCompressed(cd, sc, inptr ? inptr->data() : nullptr,
                                                 inptr ? static_cast<uint32_t>(inptr->size()) : 0u,
                                                 &pset.fixed_preds[0], any_minmax_agg, acc,
                                                 any_sum_agg)) {
                    for (size_t a = 0u; a < num_aggs; ++a) row_aggs[a] = acc;
                    return;
                }
            }

            // General filtered RG evaluation (flat dense per-column arrays, zero unordered_map)
            std::vector<uint8_t> mask(nrows, 1u);
            uint32_t surv_rows = nrows;
            std::vector<uint8_t> decoded_flag(nuniq, 0u); // bit 0=decoded, bit 1=all_valid, bit 2=all_null
            std::vector<std::vector<int64_t>> decoded_vals(nuniq);
            std::vector<std::vector<uint64_t>> decoded_vbits(nuniq);

            for (size_t p = 0u; p < pset.fixed_preds.size() && surv_rows > 0u; ++p) {
                const uint32_t pc = pred_cids[p];
                const size_t pu = pred_uniq_slot[p];
                if ((decoded_flag[pu] & 1u) == 0u) {
                    bool av = false, an = false;
                    std::string lerr;
                    if (!DecodeFixedRgInnerToI64(tz, pc, rg, col_inners[pu][ri], decoded_vals[pu],
                                                 decoded_vbits[pu], av, an, lerr)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    decoded_flag[pu] = static_cast<uint8_t>(1u | (av ? 2u : 0u) | (an ? 4u : 0u));
                }
                const auto &pvals = decoded_vals[pu];
                const auto &pvbits = decoded_vbits[pu];
                const bool av = (decoded_flag[pu] & 2u) != 0u;
                const bool an = (decoded_flag[pu] & 4u) != 0u;
                uint32_t next_surv = 0u;
                for (uint32_t r = 0u; r < nrows; ++r) {
                    if (!mask[r]) continue;
                    const bool ok = !an && (av || BitValid(pvbits.data(), r));
                    if (!EvalFixedPred(pset.fixed_preds[p].op, pset.fixed_preds[p].in_count,
                                       pset.fixed_preds[p].vals, ok, ok ? pvals[r] : 0LL)) {
                        mask[r] = 0u;
                    } else {
                        ++next_surv;
                    }
                }
                surv_rows = next_surv;
            }
            if (surv_rows == 0u) return;

            for (size_t a = 0u; a < num_aggs; ++a) {
                const int32_t kind = plan.aggregates[a].backend_spec.kind;
                if (kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
                    row_aggs[a].count = surv_rows;
                    continue;
                }
                const uint32_t ac = static_cast<uint32_t>(agg_cids[a]);
                const size_t au = static_cast<size_t>(agg_uniq_slot[a]);
                if ((decoded_flag[au] & 1u) == 0u) {
                    bool av = false, an = false;
                    std::string lerr;
                    if (!DecodeFixedRgInnerToI64(tz, ac, rg, col_inners[au][ri], decoded_vals[au],
                                                 decoded_vbits[au], av, an, lerr)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    decoded_flag[au] = static_cast<uint8_t>(1u | (av ? 2u : 0u) | (an ? 4u : 0u));
                }
                const auto &avals = decoded_vals[au];
                const auto &avbits = decoded_vbits[au];
                const bool av = (decoded_flag[au] & 2u) != 0u;
                const bool an = (decoded_flag[au] & 4u) != 0u;
                if (an) continue;
                UngroupedAggAccum &acc = row_aggs[a];
                for (uint32_t r = 0u; r < nrows; ++r) {
                    if (!mask[r]) continue;
                    if (!av && !BitValid(avbits.data(), r)) continue;
                    const int64_t v = avals[r];
                    acc.count += 1ULL;
                    acc.sum += v;
                    if (v < acc.min_v) acc.min_v = v;
                    if (v > acc.max_v) acc.max_v = v;
                }
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        for (size_t ri = 0u; ri < nrg; ++ri) {
            const UngroupedAggAccum *row_aggs = rg_aggs.data() + ri * num_aggs;
            for (size_t a = 0u; a < num_aggs; ++a) {
                const UngroupedAggAccum &src = row_aggs[a];
                if (src.count == 0ULL) continue;
                total[a].count += src.count;
                total[a].sum += src.sum;
                if (src.min_v < total[a].min_v) total[a].min_v = src.min_v;
                if (src.max_v > total[a].max_v) total[a].max_v = src.max_v;
            }
        }
    }

    chunk.SetCardinality(1);
    for (idx_t c = 0u; c < plan.aggregate_output_indices.size(); ++c) {
        if (!plan.ungrouped_affine_outputs.empty() &&
            plan.ungrouped_affine_outputs[c].base_sum_aggregate_index != DConstants::INVALID_INDEX) {
            const auto &aff = plan.ungrouped_affine_outputs[c];
            const UngroupedAggAccum &base_acc = total[aff.base_sum_aggregate_index];
            const UngroupedAggAccum &cnt_acc = total[aff.count_aggregate_index];
            if (base_acc.count == 0ULL) {
                chunk.SetValue(c, 0, Value(plan.types[c]));
            } else {
                hugeint_t base_sum;
                base_sum.lower = static_cast<uint64_t>(base_acc.sum);
                base_sum.upper = static_cast<int64_t>(base_acc.sum >> 64);
                hugeint_t delta;
                if (!Hugeint::TryMultiply(Hugeint::Convert(aff.constant),
                                          Hugeint::Convert(static_cast<int64_t>(cnt_acc.count)),
                                          delta) ||
                    !Hugeint::TryAddInPlace(base_sum, delta)) {
                    return false;
                }
                chunk.SetValue(c, 0, Value::HUGEINT(base_sum));
            }
            continue;
        }
        const idx_t a = plan.aggregate_output_indices[c];
        const NativeAggregateSpec &spec = plan.aggregates[a];
        const UngroupedAggAccum &acc = total[a];
        const int32_t k = spec.backend_spec.kind;
        if (k == TQEX_AGGREGATE_KIND_COUNT_STAR || k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
            chunk.SetValue(c, 0, Value::BIGINT(static_cast<int64_t>(acc.count)));
        } else if (acc.count == 0ULL) {
            chunk.SetValue(c, 0, Value(spec.result_type));
        } else if (k == TQEX_AGGREGATE_KIND_SUM) {
            if (spec.result_type.id() == LogicalTypeId::BIGINT) {
                chunk.SetValue(c, 0, Value::BIGINT(static_cast<int64_t>(acc.sum)));
            } else {
                hugeint_t h;
                h.lower = static_cast<uint64_t>(acc.sum);
                h.upper = static_cast<int64_t>(acc.sum >> 64);
                chunk.SetValue(c, 0, Value::HUGEINT(h));
            }
        } else if (k == TQEX_AGGREGATE_KIND_AVG) {
            chunk.SetValue(c, 0,
                           Value::DOUBLE(static_cast<double>(acc.sum) /
                                         static_cast<double>(acc.count)));
        } else if (k == TQEX_AGGREGATE_KIND_MIN) {
            chunk.SetValue(c, 0, MakeTypedFixedValue(spec.result_type, acc.min_v));
        } else if (k == TQEX_AGGREGATE_KIND_MAX) {
            chunk.SetValue(c, 0, MakeTypedFixedValue(spec.result_type, acc.max_v));
        } else {
            return false;
        }
    }
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath(
            "fused", plan.ungrouped_affine_outputs.empty() ? "tzdb_cpu_ungrouped_agg"
                                                           : "tzdb_cpu_linear_agg");
    }
    return true;
}

// ============================================================================
// Shape 2: Small / Pruned Grouped Aggregate (1..5 Keys, Fixed/VARCHAR/Temporal/CASE)
// ============================================================================

static bool ExtractShape2GroupedInfo(DuckTableEntry &dt, const NativePlan &plan,
                                     CpuGroupedPlanInfo &info) {
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->projection_ids.empty() || plan.grouped_unordered_limit ||
        plan.grouped_filtered_topn || plan.grouped_having_count_greater_than >= 0 ||
        !plan.grouped_affine_outputs.empty() || !plan.grouped_literal_outputs.empty() ||
        !plan.string_transforms.empty() || plan.grouped_aggregates.empty() ||
        plan.grouped_aggregates.size() > 4u ||
        plan.grouped_output_sources.size() != plan.types.size()) {
        return false;
    }

    const NativeScanSpec &scan = *plan.scan;
    if (!GpuFiltTopNExtractAllPredicates(plan, true, 8u, info.pset)) return false;

    for (size_t i = 0u; i < info.pset.fixed_preds.size(); ++i) {
        info.all_cols.push_back(static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[info.pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex()));
    }
    if (info.pset.has_nonempty_str) {
        info.all_cols.push_back(static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[info.pset.nonempty_str_slot])
                .GetPrimaryIndex()));
    }
    if (info.pset.has_like) {
        info.all_cols.push_back(static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[info.pset.like_slot])
                .GetPrimaryIndex()));
    }

    idx_t temp_expr_slot = DConstants::INVALID_INDEX;
    idx_t temp_ts_slot = DConstants::INVALID_INDEX;
    int32_t temp_opcode = 0;
    LogicalTypeId temp_type_id = LogicalTypeId::INVALID;
    bool has_temp_expr = false;

    if (plan.string_case) {
        const NativeStringCaseSpec &sc = *plan.string_case;
        const bool expr_ok =
            (plan.expression_outputs.empty() && plan.expression_instructions.empty());
        if (!expr_ok || sc.predicates.empty() || sc.predicates.size() > 4u ||
            sc.source_input_index >= scan.output_types.size() ||
            sc.source_input_index >= scan.column_ids.size() ||
            scan.column_ids[sc.source_input_index].IsVirtualColumn() ||
            scan.output_types[sc.source_input_index].id() != LogicalTypeId::VARCHAR ||
            !StringType::GetCollation(scan.output_types[sc.source_input_index]).empty()) {
            return false;
        }
        info.has_case = true;
        info.case_else_lit = sc.else_literal;
        info.case_src_cidx = static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[sc.source_input_index])
                .GetPrimaryIndex());
        info.all_cols.push_back(info.case_src_cidx);
        for (size_t i = 0u; i < sc.predicates.size(); ++i) {
            const idx_t slot = sc.predicates[i].input_index;
            if (slot >= scan.output_types.size() || slot >= scan.column_ids.size() ||
                scan.column_ids[slot].IsVirtualColumn() ||
                !IsCpuSupportedFixedType(scan.output_types[slot])) {
                return false;
            }
            const uint32_t pc = static_cast<uint32_t>(
                ResolveLateFetchStorageIndex(dt, scan.column_ids[slot]).GetPrimaryIndex());
            info.case_pred_cids.push_back(pc);
            info.case_pred_ops.push_back(sc.predicates[i].op);
            info.case_pred_vals.push_back(sc.predicates[i].cmp_val);
            info.all_cols.push_back(pc);
        }
    } else if (!plan.expression_instructions.empty() || !plan.expression_outputs.empty()) {
        has_temp_expr = true;
        if (!ExtractTemporalKeyExpr(plan, temp_expr_slot, temp_ts_slot, temp_opcode, temp_type_id)) {
            return false;
        }
    }

    const idx_t num_keys = plan.grouped_keys.empty() ? 1u : plan.grouped_keys.size();
    if (num_keys == 0u || num_keys > 5u) return false;
    bool used_temp_expr = false;
    bool used_case_key = false;
    for (idx_t g = 0u; g < num_keys; ++g) {
        const idx_t src = plan.grouped_keys.empty() ? plan.grouped_group_key_input_index
                                                    : plan.grouped_keys[g].runtime_source_index;
        const LogicalType &kt = plan.grouped_keys.empty() ? plan.grouped_group_key_type
                                                          : plan.grouped_keys[g].logical_type;
        CpuGroupedKeyDesc kd;
        kd.type = kt;
        if (has_temp_expr && src == temp_expr_slot) {
            if (used_temp_expr || kt.id() != temp_type_id) return false;
            kd.kind = CpuGroupedKeyDesc::TEMPORAL;
            kd.col_idx = static_cast<uint32_t>(
                ResolveLateFetchStorageIndex(dt, scan.column_ids[temp_ts_slot]).GetPrimaryIndex());
            kd.temporal_opcode = temp_opcode;
            used_temp_expr = true;
            info.all_cols.push_back(kd.col_idx);
        } else if (info.has_case && src == plan.string_case->output_index) {
            if (used_case_key || kt.id() != LogicalTypeId::VARCHAR) return false;
            kd.kind = CpuGroupedKeyDesc::STRING_CASE;
            kd.col_idx = info.case_src_cidx;
            used_case_key = true;
        } else {
            if (src >= scan.output_types.size() || src >= scan.column_ids.size() ||
                scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != kt) {
                return false;
            }
            kd.col_idx = static_cast<uint32_t>(
                ResolveLateFetchStorageIndex(dt, scan.column_ids[src]).GetPrimaryIndex());
            if (IsCpuSupportedFixedType(kt)) {
                kd.kind = CpuGroupedKeyDesc::FIXED;
            } else if (kt.id() == LogicalTypeId::VARCHAR && StringType::GetCollation(kt).empty()) {
                kd.kind = CpuGroupedKeyDesc::VARCHAR;
            } else {
                return false;
            }
            info.all_cols.push_back(kd.col_idx);
        }
        info.keys.push_back(kd);
    }
    if (has_temp_expr && !used_temp_expr) return false;
    if (info.has_case && !used_case_key) return false;

    for (size_t a = 0u; a < plan.grouped_aggregates.size(); ++a) {
        const NativeGroupedAggregateSpec &ga = plan.grouped_aggregates[a];
        if (ga.string_min) return false;
        const int32_t k = ga.backend_spec.kind;
        if (k != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
            k != TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE &&
            k != TQEX_GROUPED_AGGREGATE_KIND_SUM && k != TQEX_GROUPED_AGGREGATE_KIND_AVG &&
            k != TQEX_GROUPED_AGGREGATE_KIND_MIN && k != TQEX_GROUPED_AGGREGATE_KIND_MAX) {
            return false;
        }
        int32_t cidx = -1;
        if (k != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
            if (ga.backend_spec.input_index < 0 ||
                static_cast<idx_t>(ga.backend_spec.input_index) >= scan.output_types.size() ||
                static_cast<idx_t>(ga.backend_spec.input_index) >= scan.column_ids.size() ||
                scan.column_ids[ga.backend_spec.input_index].IsVirtualColumn() ||
                !IsCpuSupportedFixedType(scan.output_types[ga.backend_spec.input_index])) {
                return false;
            }
            cidx = static_cast<int32_t>(
                ResolveLateFetchStorageIndex(dt, scan.column_ids[ga.backend_spec.input_index])
                    .GetPrimaryIndex());
            info.all_cols.push_back(static_cast<uint32_t>(cidx));
        }
        info.agg_kinds.push_back(k);
        info.agg_cids.push_back(cidx);
        info.agg_result_types.push_back(ga.result_type);
    }

    const idx_t agg_off = GroupedAggregateSourceOffset(plan);
    for (size_t c = 0u; c < plan.grouped_output_sources.size(); ++c) {
        const idx_t s = plan.grouped_output_sources[c];
        if (s >= num_keys && (s < agg_off || s >= agg_off + plan.grouped_aggregates.size())) {
            return false;
        }
    }
    if (plan.grouped_order_sources.size() != plan.grouped_order_descending.size()) return false;
    for (size_t o = 0u; o < plan.grouped_order_sources.size(); ++o) {
        const idx_t s = plan.grouped_order_sources[o];
        if (s >= num_keys && (s < agg_off || s >= agg_off + plan.grouped_aggregates.size())) {
            return false;
        }
    }

    return true;
}

static bool IsShape2GroupedEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                                    const NativePlan &plan, bool gpu_ready,
                                    CpuPlanPruneHandoff &handoff) {
    CpuGroupedPlanInfo info;
    if (!ExtractShape2GroupedInfo(dt, plan, info)) return false;

    size_t num_str_keys = 0u;
    for (size_t k = 0u; k < info.keys.size(); ++k) {
        if (info.keys[k].kind == CpuGroupedKeyDesc::VARCHAR ||
            info.keys[k].kind == CpuGroupedKeyDesc::STRING_CASE) {
            ++num_str_keys;
        }
    }

    const uint64_t total_col_comp = SumUniqueColCompressedBytes(tz, info.all_cols);
    const bool has_filters =
        !info.pset.fixed_preds.empty() || info.pset.has_like || info.pset.has_nonempty_str;

    if (!has_filters) {
        if (gpu_ready) {
            if (total_col_comp > kWarmCompCap || tz.total_rows() > kWarmGroupedMaxRows) {
                return false;
            }
            uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
            bool exceeded_inner = false;
            ComputeAllRgsWork(tz, info.all_cols, kWarmInnerCap, inner_bytes, rle_cnt, tot_chunks,
                              exceeded_inner);
            if (exceeded_inner) return false;
        } else {
            if (num_str_keys >= 2u && tz.total_rows() > 200000ULL &&
                total_col_comp > (4ULL * kMiB)) {
                return false;
            }
            if (total_col_comp > kSmallGroupedCompCap) return false;
        }
        handoff.has_grouped_info = true;
        handoff.grouped_info = std::move(info);
        handoff.has_prune = false;
        return true;
    }

    if (!gpu_ready && total_col_comp <= kSmallGroupedCompCap &&
        !(num_str_keys >= 2u && tz.total_rows() > 200000ULL && total_col_comp > (4ULL * kMiB))) {
        handoff.has_grouped_info = true;
        handoff.grouped_info = std::move(info);
        handoff.has_prune = false;
        return true;
    }

    RowGroupPruneResult pr;
    if (!PruneTzdbRgsDirect(tz, dt, *plan.scan, info.pset, pr)) return false;
    if (pr.surviving.empty()) {
        handoff.has_grouped_info = true;
        handoff.grouped_info = std::move(info);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }

    if (gpu_ready) {
        if (pr.surviving_rows > kWarmGroupedMaxRows) return false;
        if (pr.pruned_rgs == 0u && total_col_comp > kWarmCompCap) return false;
        uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
        bool exceeded = false;
        ComputeSurvivingColWork(tz, info.all_cols, pr.surviving, kWarmCompCap, kWarmInnerCap,
                                comp_bytes, inner_bytes, rle_cnt, tot_chunks, exceeded);
        if (exceeded) return false;
    } else {
        const bool can_pruned_small =
            (pr.pruned_rgs > 0u && pr.surviving_rows <= kPrunedMaxRows);
        const uint64_t max_cap = can_pruned_small ? kPrunedGroupedCompCap : kSmallGroupedCompCap;
        if (pr.pruned_rgs == 0u && total_col_comp > max_cap) return false;
        uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
        bool exceeded = false;
        ComputeSurvivingColWork(tz, info.all_cols, pr.surviving, max_cap,
                                std::numeric_limits<uint64_t>::max(), comp_bytes, inner_bytes,
                                rle_cnt, tot_chunks, exceeded);
        if (exceeded) return false;
        // High-cardinality multi-VARCHAR grouping is memory-bandwidth / hash-table bound on CPU
        // and runs much faster on GPU; keep multi-string heavy groups on the GPU path.
        if (num_str_keys >= 2u && pr.surviving_rows > 200000ULL && comp_bytes > (4ULL * kMiB)) {
            return false;
        }
    }

    handoff.has_grouped_info = true;
    handoff.grouped_info = std::move(info);
    handoff.has_prune = true;
    handoff.prune_result = std::move(pr);
    return true;
}

// Local RG integer-coded group key (up to 5 keys; VARCHAR keys stored as uint32_t RG dict code
// or 0xFFFFFFFFu for CASE else_literal -> ZERO per-row string hashing/copying!).
struct RgGroupKey {
    int64_t vals[5];
    uint8_t valid_mask;
    uint8_t nkeys;

    RgGroupKey() : valid_mask(0u), nkeys(0u) {
        for (int i = 0; i < 5; ++i) vals[i] = 0LL;
    }

    bool operator==(const RgGroupKey &o) const {
        if (valid_mask != o.valid_mask) return false;
        for (uint8_t i = 0u; i < nkeys; ++i) {
            if (vals[i] != o.vals[i]) return false;
        }
        return true;
    }
};

struct RgGroupKeyHash {
    size_t operator()(const RgGroupKey &k) const {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(k.valid_mask);
        for (uint8_t i = 0u; i < k.nkeys; ++i) {
            h ^= tzdb_mix64(static_cast<uint64_t>(k.vals[i]) + 0x9E3779B97F4A7C15ULL * (i + 1u));
            h *= 0xBF58476D1CE4E5B9ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct GlobalGroupKey {
    int64_t ivals[5];
    std::string svals[5];
    uint8_t valid_mask;
    uint8_t str_mask;
    uint8_t nkeys;

    GlobalGroupKey() : valid_mask(0u), str_mask(0u), nkeys(0u) {
        for (int i = 0; i < 5; ++i) ivals[i] = 0LL;
    }

    bool operator==(const GlobalGroupKey &o) const {
        if (valid_mask != o.valid_mask) return false;
        for (uint8_t i = 0u; i < nkeys; ++i) {
            if (((valid_mask >> i) & 1u) == 0u) continue;
            if (((str_mask >> i) & 1u) != 0u) {
                if (svals[i] != o.svals[i]) return false;
            } else {
                if (ivals[i] != o.ivals[i]) return false;
            }
        }
        return true;
    }
};

struct GlobalGroupKeyHash {
    size_t operator()(const GlobalGroupKey &k) const {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(k.valid_mask);
        for (uint8_t i = 0u; i < k.nkeys; ++i) {
            if (((k.valid_mask >> i) & 1u) == 0u) continue;
            if (((k.str_mask >> i) & 1u) != 0u) {
                h ^= tzdb_hash_bytes64(reinterpret_cast<const uint8_t *>(k.svals[i].data()),
                                       static_cast<uint32_t>(k.svals[i].size()));
            } else {
                h ^= tzdb_mix64(static_cast<uint64_t>(k.ivals[i]));
            }
            h *= 0xBF58476D1CE4E5B9ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct GroupAggPayload {
    UngroupedAggAccum aggs[4];
};

static inline void MergeGroupPayload(GroupAggPayload &dst, const GroupAggPayload &src,
                                     size_t num_aggs) {
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (src.aggs[a].count == 0ULL) continue;
        dst.aggs[a].count += src.aggs[a].count;
        dst.aggs[a].sum += src.aggs[a].sum;
        if (src.aggs[a].min_v < dst.aggs[a].min_v) dst.aggs[a].min_v = src.aggs[a].min_v;
        if (src.aggs[a].max_v > dst.aggs[a].max_v) dst.aggs[a].max_v = src.aggs[a].max_v;
    }
}

static inline size_t NextPow2AtLeast(size_t n, size_t min_cap) {
    size_t cap = min_cap;
    while (cap < n) cap <<= 1u;
    return cap;
}

static inline uint64_t HashIntTuple4(const int64_t kv[4], uint8_t nkeys, uint8_t vmask) {
    if (nkeys == 1u) {
        const uint64_t h =
            tzdb_mix64(static_cast<uint64_t>(kv[0]) ^
                       (static_cast<uint64_t>(vmask) * 0xBF58476D1CE4E5B9ULL));
        return h ? h : 1ULL;
    }
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(vmask);
    for (uint8_t i = 0u; i < nkeys; ++i) {
        h ^= tzdb_mix64(static_cast<uint64_t>(kv[i]) + 0x9E3779B97F4A7C15ULL * (i + 1u));
        h *= 0xBF58476D1CE4E5B9ULL;
    }
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

// Cache-line-friendly flat open-addressing hash map for 1..4 integer/temporal keys + COUNT(*).
struct FlatIntCountSlot {
    int64_t k[4];
    uint64_t cnt;
    uint64_t hash;
    uint8_t vmask;
    uint8_t used;

    FlatIntCountSlot() : cnt(0ULL), hash(0ULL), vmask(0u), used(0u) {
        k[0] = 0LL;
        k[1] = 0LL;
        k[2] = 0LL;
        k[3] = 0LL;
    }
};

struct FlatIntCountMap {
    std::vector<FlatIntCountSlot> slots;
    size_t count = 0u;
    uint8_t nkeys = 1u;

    void Init(uint8_t nk, size_t initial_cap) {
        nkeys = nk;
        count = 0u;
        slots.assign(NextPow2AtLeast(initial_cap, 16u), FlatIntCountSlot());
    }

    void Grow() {
        const size_t old_cap = slots.size();
        const size_t new_cap = (old_cap == 0u) ? 64u : (old_cap << 1u);
        std::vector<FlatIntCountSlot> ns(new_cap, FlatIntCountSlot());
        const size_t mask = new_cap - 1u;
        for (size_t i = 0u; i < old_cap; ++i) {
            if (!slots[i].used) continue;
            size_t pos = static_cast<size_t>(slots[i].hash) & mask;
            while (ns[pos].used) pos = (pos + 1u) & mask;
            ns[pos] = slots[i];
        }
        slots.swap(ns);
    }

    inline void AddWithHash(const int64_t kv[4], uint8_t vmask, uint64_t h, uint64_t delta) {
        if (slots.empty()) Init(nkeys, 64u);
        if ((count + 1u) * 10u >= slots.size() * 7u) Grow();
        const size_t mask = slots.size() - 1u;
        size_t pos = static_cast<size_t>(h) & mask;
        for (;;) {
            FlatIntCountSlot &s = slots[pos];
            if (!s.used) {
                s.k[0] = kv[0];
                s.k[1] = kv[1];
                s.k[2] = kv[2];
                s.k[3] = kv[3];
                s.cnt = delta;
                s.hash = h;
                s.vmask = vmask;
                s.used = 1u;
                ++count;
                return;
            }
            if (s.hash == h && s.vmask == vmask && s.k[0] == kv[0] && s.k[1] == kv[1] &&
                s.k[2] == kv[2] && s.k[3] == kv[3]) {
                s.cnt += delta;
                return;
            }
            pos = (pos + 1u) & mask;
        }
    }

    inline void Add(const int64_t kv[4], uint8_t vmask, uint64_t delta) {
        AddWithHash(kv, vmask, HashIntTuple4(kv, nkeys, vmask), delta);
    }
};

// Zero-copy 24-byte flat slot for single-VARCHAR dictionary COUNT(*) partitioned merge.
struct FlatStr1Slot {
    uint64_t hash;
    uint64_t cnt;
    uint32_t ri;
    uint32_t code; // 0 == empty slot (valid dictionary codes are >= 1)

    FlatStr1Slot() : hash(0ULL), cnt(0ULL), ri(0u), code(0u) {}
    FlatStr1Slot(uint64_t h, uint64_t c, uint32_t r, uint32_t d)
        : hash(h), cnt(c), ri(r), code(d) {}
};

// Zero-copy flat slot for 1-VARCHAR/CASE + 0..3 fixed/temporal keys COUNT(*) partitioned merge.
struct FlatStrMultiSlot {
    uint64_t hash;
    int64_t k[4];
    uint64_t cnt;
    uint32_t ri;
    uint8_t vmask;
    uint8_t used;

    FlatStrMultiSlot() : hash(0ULL), cnt(0ULL), ri(0u), vmask(0u), used(0u) {
        k[0] = 0LL;
        k[1] = 0LL;
        k[2] = 0LL;
        k[3] = 0LL;
    }
};

struct Shape2ResultRow {
    GlobalGroupKey key;
    GroupAggPayload pay;
};

static bool TryFilterSingleColCompressedLocal(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                              const uint8_t *inner, uint32_t inner_len,
                                              const GpuFiltTopNPredItem &pred,
                                              std::vector<uint32_t> &rids_out);

static bool ExecuteShape2Grouped(ExecutionContext &context, DuckTableEntry &dt,
                                 const TzdbTableHandle &tz, const NativePlan &plan,
                                 DataChunk &chunk, exec_detail::TqexExecutionSourceState &state,
                                 SourceResultType &out_res, CpuPlanPruneHandoff *handoff) {
    (void)context;
    // Handle multi-chunk pagination if already materialized.
    if (state.stage_materialized) {
        const size_t total =
            state.stage_output_columns.empty() ? 0u : state.stage_output_columns[0].size();
        if (state.stage_output_offset >= total) {
            chunk.SetCardinality(0);
            out_res = SourceResultType::FINISHED;
            return true;
        }
        const idx_t cnt =
            std::min<idx_t>(STANDARD_VECTOR_SIZE, total - state.stage_output_offset);
        chunk.SetCardinality(cnt);
        for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
            for (idx_t r = 0u; r < cnt; ++r) {
                chunk.SetValue(c, r,
                               state.stage_output_columns[c][state.stage_output_offset + r]);
            }
        }
        state.stage_output_offset += cnt;
        out_res = (state.stage_output_offset >= total) ? SourceResultType::FINISHED
                                                       : SourceResultType::HAVE_MORE_OUTPUT;
        return true;
    }

    CpuGroupedPlanInfo info;
    if (handoff && handoff->has_grouped_info) {
        info = std::move(handoff->grouped_info);
    } else if (!ExtractShape2GroupedInfo(dt, plan, info)) {
        return false;
    }
    RowGroupPruneResult pr;
    if (handoff && handoff->has_prune) {
        pr = std::move(handoff->prune_result);
    } else if (!PruneTzdbRgsDirect(tz, dt, *plan.scan, info.pset, pr)) {
        return false;
    }
    if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));

    if (pr.surviving.empty()) {
        chunk.SetCardinality(0);
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
        if (state.hook_state_ref) {
            state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_grouped_agg");
        }
        out_res = SourceResultType::FINISHED;
        return true;
    }

    std::vector<uint32_t> rg_ids;
    rg_ids.reserve(pr.surviving.size());
    for (size_t i = 0u; i < pr.surviving.size(); ++i) rg_ids.push_back(pr.surviving[i].rg_idx);

    const NativeScanSpec &scan = *plan.scan;
    std::vector<uint32_t> pred_cids(info.pset.fixed_preds.size(), 0u);
    for (size_t i = 0u; i < info.pset.fixed_preds.size(); ++i) {
        pred_cids[i] = static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[info.pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex());
    }
    const uint32_t ne_cidx = info.pset.has_nonempty_str
                                 ? static_cast<uint32_t>(
                                       ResolveLateFetchStorageIndex(
                                           dt, scan.column_ids[info.pset.nonempty_str_slot])
                                           .GetPrimaryIndex())
                                 : tqex_gpu_store::kNoCol;
    const uint32_t like_cidx = info.pset.has_like
                                   ? static_cast<uint32_t>(
                                         ResolveLateFetchStorageIndex(
                                             dt, scan.column_ids[info.pset.like_slot])
                                             .GetPrimaryIndex())
                                   : tqex_gpu_store::kNoCol;

    // Columns referenced by keys, aggs, CASE predicates, or string filters must be loaded for
    // every surviving RG; columns ONLY referenced by fixed predicates skip tautology RGs!
    std::unordered_set<uint32_t> full_load_cols;
    for (size_t k = 0u; k < info.keys.size(); ++k) full_load_cols.insert(info.keys[k].col_idx);
    for (size_t a = 0u; a < info.agg_cids.size(); ++a) {
        if (info.agg_cids[a] >= 0) full_load_cols.insert(static_cast<uint32_t>(info.agg_cids[a]));
    }
    if (info.has_case) {
        full_load_cols.insert(info.case_src_cidx);
        for (size_t cp = 0u; cp < info.case_pred_cids.size(); ++cp) {
            full_load_cols.insert(info.case_pred_cids[cp]);
        }
    }
    if (ne_cidx != tqex_gpu_store::kNoCol) full_load_cols.insert(ne_cidx);
    if (like_cidx != tqex_gpu_store::kNoCol) full_load_cols.insert(like_cidx);

    std::vector<uint32_t> uniq_cols = info.all_cols;
    std::sort(uniq_cols.begin(), uniq_cols.end());
    uniq_cols.erase(std::unique(uniq_cols.begin(), uniq_cols.end()), uniq_cols.end());

    std::unordered_map<uint32_t, std::vector<std::shared_ptr<const std::vector<uint8_t>>>> col_inners;
    std::string err;
    for (size_t i = 0u; i < uniq_cols.size(); ++i) {
        const uint32_t cidx = uniq_cols[i];
        if (full_load_cols.find(cidx) != full_load_cols.end()) {
            if (!LoadInnerChunksBatch(tz, cidx, rg_ids, col_inners[cidx], err)) {
                return false;
            }
        } else {
            auto &vec = col_inners[cidx];
            vec.assign(rg_ids.size(), std::shared_ptr<const std::vector<uint8_t>>());
            std::vector<uint32_t> need_rgs;
            std::vector<size_t> need_pos;
            need_rgs.reserve(rg_ids.size());
            need_pos.reserve(rg_ids.size());
            for (size_t ri = 0u; ri < rg_ids.size(); ++ri) {
                const uint32_t rg = rg_ids[ri];
                const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                bool need = false;
                for (size_t p = 0u; p < info.pset.fixed_preds.size(); ++p) {
                    if (pred_cids[p] != cidx) continue;
                    if (!IsFixedPredAlwaysTrueForRg(cd, info.pset.fixed_preds[p])) {
                        need = true;
                        break;
                    }
                }
                if (need) {
                    need_rgs.push_back(rg);
                    need_pos.push_back(ri);
                }
            }
            if (!need_rgs.empty()) {
                std::vector<std::shared_ptr<const std::vector<uint8_t>>> sub_inners;
                if (!LoadInnerChunksBatch(tz, cidx, need_rgs, sub_inners, err)) {
                    return false;
                }
                for (size_t j = 0u; j < need_pos.size(); ++j) {
                    vec[need_pos[j]] = std::move(sub_inners[j]);
                }
            }
        }
    }

    const size_t nrg = rg_ids.size();
    const size_t nkeys = info.keys.size();
    const size_t naggs = info.agg_kinds.size();
    uint8_t str_mask = 0u;
    size_t num_str_keys = 0u;
    size_t single_str_key_idx = 0u;
    for (size_t k = 0u; k < nkeys; ++k) {
        if (info.keys[k].kind == CpuGroupedKeyDesc::VARCHAR ||
            info.keys[k].kind == CpuGroupedKeyDesc::STRING_CASE) {
            str_mask |= static_cast<uint8_t>(1u << k);
            single_str_key_idx = k;
            ++num_str_keys;
        }
    }

    const bool fast_single_fixed_count_star =
        (nkeys == 1u && info.keys[0].kind == CpuGroupedKeyDesc::FIXED && naggs == 1u &&
         info.agg_kinds[0] == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR && !info.pset.has_like &&
         !info.pset.has_nonempty_str &&
         (info.pset.fixed_preds.empty() ||
          (info.pset.fixed_preds.size() == 1u && pred_cids[0] == info.keys[0].col_idx)));

    const idx_t agg_off = GroupedAggregateSourceOffset(plan);
    const size_t offset = (plan.grouped_offset > 0) ? static_cast<size_t>(plan.grouped_offset) : 0u;
    const bool has_limit = (plan.grouped_limit >= 0);
    const size_t keep_k = has_limit ? (offset + static_cast<size_t>(plan.grouped_limit)) : 0u;
    const bool can_prune = (has_limit && !plan.grouped_order_sources.empty());
    static constexpr int64_t kCaseElseSentinel = -1LL;
    static constexpr size_t kParts = 32u;

    struct DecFixed {
        std::vector<int64_t> vals;
        std::vector<uint64_t> vbits;
        bool all_valid = false;
        bool all_null = false;
    };

    auto eval_rg_filters = [&](size_t ri, uint32_t rg, uint32_t nrows,
                               std::unordered_map<uint32_t, DecFixed> &fixed_cols,
                               std::unordered_map<uint32_t, DecodedVarcharRg> &str_cols,
                               bool defer_ne_col, uint32_t defer_str_cidx,
                               std::vector<uint32_t> &active_rows, bool &use_all_rows,
                               std::atomic<bool> &failed_flag) -> bool {
        auto get_fixed = [&](uint32_t cidx) -> const DecFixed * {
            auto it = fixed_cols.find(cidx);
            if (it != fixed_cols.end()) return &it->second;
            DecFixed df;
            std::string lerr;
            if (!DecodeFixedRgInnerToI64(tz, cidx, rg, col_inners[cidx][ri], df.vals, df.vbits,
                                         df.all_valid, df.all_null, lerr)) {
                failed_flag.store(true, std::memory_order_release);
                return nullptr;
            }
            auto ins = fixed_cols.emplace(cidx, std::move(df));
            return &ins.first->second;
        };
        auto get_str = [&](uint32_t cidx, bool need_offsets) -> const DecodedVarcharRg * {
            auto it = str_cols.find(cidx);
            if (it != str_cols.end()) {
                if (!need_offsets || !it->second.use_dict_sub ||
                    !it->second.dsv.dict_starts.empty()) {
                    return &it->second;
                }
            }
            DecodedVarcharRg dv;
            std::string lerr;
            if (!OpenVarcharRgInner(tz, cidx, rg, col_inners[cidx][ri], need_offsets, dv, lerr)) {
                failed_flag.store(true, std::memory_order_release);
                return nullptr;
            }
            str_cols[cidx] = std::move(dv);
            return &str_cols[cidx];
        };

        const bool eval_ne = info.pset.has_nonempty_str && !(defer_ne_col && ne_cidx == defer_str_cidx);
        const bool eval_like = info.pset.has_like && !(defer_ne_col && like_cidx == defer_str_cidx);

        struct ActivePred {
            size_t idx;
            int priority;
            uint64_t zm_span;
        };
        ActivePred stack_preds[16];
        std::vector<ActivePred> heap_preds;
        ActivePred *act_preds = stack_preds;
        if (info.pset.fixed_preds.size() > 16u) {
            heap_preds.resize(info.pset.fixed_preds.size());
            act_preds = heap_preds.data();
        }
        size_t n_act = 0u;
        for (size_t p = 0u; p < info.pset.fixed_preds.size(); ++p) {
            const TzdbChunkDesc &cd = tz.chunk(pred_cids[p], rg);
            const GpuFiltTopNPredItem &pi = info.pset.fixed_preds[p];
            if (IsFixedPredAlwaysTrueForRg(cd, pi)) continue;
            int prio = 4;
            if (pi.op == tqex_gpu_store::RP_EQ) {
                prio = 0;
            } else if (pi.op == tqex_gpu_store::RP_IN) {
                prio = 1;
            } else if (pi.op == tqex_gpu_store::RP_NE) {
                prio = 2;
            } else if (pi.op == tqex_gpu_store::RP_LT || pi.op == tqex_gpu_store::RP_LE ||
                       pi.op == tqex_gpu_store::RP_GT || pi.op == tqex_gpu_store::RP_GE) {
                prio = 3;
            }
            uint64_t span = 0ULL;
            if (cd.zone_map.has_min_max != 0u && !cd.zone_map.is_floating &&
                !cd.zone_map.is_unsigned && cd.zone_map.max_i64 >= cd.zone_map.min_i64) {
                span = static_cast<uint64_t>(cd.zone_map.max_i64) -
                       static_cast<uint64_t>(cd.zone_map.min_i64);
            }
            act_preds[n_act++] = ActivePred{p, prio, span};
        }

        if (n_act == 0u && !eval_ne && !eval_like) {
            use_all_rows = true;
            return true;
        }
        use_all_rows = false;
        active_rows.clear();

        if (n_act == 0u) {
            active_rows.resize(nrows);
            for (uint32_t r = 0u; r < nrows; ++r) active_rows[r] = r;
        } else {
            if (n_act > 1u) {
                std::sort(act_preds, act_preds + n_act,
                          [](const ActivePred &a, const ActivePred &b) {
                              if (a.priority != b.priority) return a.priority < b.priority;
                              if (a.zm_span != b.zm_span) return a.zm_span > b.zm_span;
                              return a.idx < b.idx;
                          });
            }
            for (size_t ap = 0u; ap < n_act; ++ap) {
                const size_t p = act_preds[ap].idx;
                const uint32_t pc = pred_cids[p];
                const GpuFiltTopNPredItem &pi = info.pset.fixed_preds[p];
                if (ap == 0u) {
                    bool handled_compressed = false;
                    if (pi.op == tqex_gpu_store::RP_EQ &&
                        fixed_cols.find(pc) == fixed_cols.end()) {
                        const TzdbChunkDesc &cd = tz.chunk(pc, rg);
                        const TzdbColSchema &sc = tz.col_schema(pc);
                        const auto &inptr = col_inners[pc][ri];
                        handled_compressed = TryFilterSingleColCompressedLocal(
                            cd, sc, inptr ? inptr->data() : nullptr,
                            inptr ? static_cast<uint32_t>(inptr->size()) : 0u, pi, active_rows);
                    }
                    if (!handled_compressed) {
                        active_rows.clear();
                        const DecFixed *df = get_fixed(pc);
                        if (!df) return false;
                        active_rows.reserve(nrows);
                        if (df->all_null) {
                            if (pi.op == kCpuPredIsNull) {
                                active_rows.resize(nrows);
                                for (uint32_t r = 0u; r < nrows; ++r) active_rows[r] = r;
                            }
                        } else if (df->all_valid) {
                            const int64_t *vp = df->vals.data();
                            for (uint32_t r = 0u; r < nrows; ++r) {
                                if (EvalFixedPred(pi.op, pi.in_count, pi.vals, true, vp[r])) {
                                    active_rows.push_back(r);
                                }
                            }
                        } else {
                            const int64_t *vp = df->vals.data();
                            const uint64_t *vb = df->vbits.data();
                            for (uint32_t r = 0u; r < nrows; ++r) {
                                const bool ok = BitValid(vb, r);
                                if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok,
                                                  ok ? vp[r] : 0LL)) {
                                    active_rows.push_back(r);
                                }
                            }
                        }
                    }
                } else {
                    const DecFixed *df = get_fixed(pc);
                    if (!df) return false;
                    size_t w = 0u;
                    const int64_t *vp = df->vals.data();
                    const uint64_t *vb = df->vbits.empty() ? nullptr : df->vbits.data();
                    for (size_t j = 0u; j < active_rows.size(); ++j) {
                        const uint32_t r = active_rows[j];
                        const bool ok = !df->all_null && (df->all_valid || BitValid(vb, r));
                        if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok, ok ? vp[r] : 0LL)) {
                            active_rows[w++] = r;
                        }
                    }
                    active_rows.resize(w);
                }
                if (active_rows.empty()) return false;
            }
        }

        if (eval_ne) {
            const DecodedVarcharRg *dv = get_str(ne_cidx, false);
            if (!dv || dv->all_null) return false;
            size_t w = 0u;
            if (dv->use_dict_sub) {
                const uint32_t ec = dv->dsv.empty_code;
                for (size_t j = 0u; j < active_rows.size(); ++j) {
                    const uint32_t r = active_rows[j];
                    const uint32_t c = dv->dsv.RowCode(r);
                    if (c != 0u && c != ec) active_rows[w++] = r;
                }
            } else {
                for (size_t j = 0u; j < active_rows.size(); ++j) {
                    const uint32_t r = active_rows[j];
                    const uint8_t *p = nullptr;
                    uint32_t len = 0u;
                    if (dv->RowStr(r, p, len) && len > 0u) active_rows[w++] = r;
                }
            }
            active_rows.resize(w);
            if (active_rows.empty()) return false;
        }
        if (eval_like) {
            const DecodedVarcharRg *dv = get_str(like_cidx, true);
            if (!dv || dv->all_null) return false;
            const uint8_t *lit = info.pset.like_lit.empty() ? nullptr : info.pset.like_lit.data();
            const uint32_t llen = static_cast<uint32_t>(info.pset.like_lit.size());
            const bool neg = (info.pset.like_negate != 0);
            size_t w = 0u;
            if (dv->use_dict_sub) {
                const uint32_t de = dv->dsv.dict_entries;
                std::vector<uint8_t> dmatch(de, 0u);
                for (uint32_t c = 1u; c < de; ++c) {
                    uint32_t sl = 0u;
                    const uint8_t *sp = dv->dsv.DictData(c, sl);
                    dmatch[c] = (ByteSubstrContains(sp, sl, lit, llen) != neg) ? 1u : 0u;
                }
                for (size_t j = 0u; j < active_rows.size(); ++j) {
                    const uint32_t r = active_rows[j];
                    if (dmatch[dv->dsv.RowCode(r)]) active_rows[w++] = r;
                }
            } else {
                for (size_t j = 0u; j < active_rows.size(); ++j) {
                    const uint32_t r = active_rows[j];
                    const uint8_t *sp = nullptr;
                    uint32_t sl = 0u;
                    if (dv->RowStr(r, sp, sl)) {
                        if (ByteSubstrContains(sp, sl, lit, llen) != neg) active_rows[w++] = r;
                    }
                }
            }
            active_rows.resize(w);
            if (active_rows.empty()) return false;
        }
        return true;
    };

    const bool use_fast_2a =
        (str_mask == 0u && nkeys <= 4u && naggs == 1u &&
         info.agg_kinds[0] == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR);

    bool all_single_str_dict_sub = false;
    if (!use_fast_2a && num_str_keys == 1u && nkeys <= 4u && naggs == 1u &&
        info.agg_kinds[0] == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
        all_single_str_dict_sub = true;
        const uint32_t sc_col = info.keys[single_str_key_idx].col_idx;
        for (size_t ri = 0u; ri < nrg; ++ri) {
            const TzdbChunkDesc &cd = tz.chunk(sc_col, rg_ids[ri]);
            if (cd.validity_mode != TZDB_VAL_ALL_NULL && cd.row_count > 0u &&
                cd.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                all_single_str_dict_sub = false;
                break;
            }
        }
    }
    const bool use_fast_2b1 =
        (all_single_str_dict_sub && nkeys == 1u && info.keys[0].kind == CpuGroupedKeyDesc::VARCHAR);
    const bool use_fast_2b2 = (all_single_str_dict_sub && !use_fast_2b1);

    std::vector<Shape2ResultRow> rows;
    std::atomic<bool> failed(false);

    if (use_fast_2a) {
        // ====================================================================
        // Fast Path 2A: Zero-Alloc Flat Open-Addressing Fixed/Temporal COUNT(*)
        // ====================================================================
        std::vector<FlatIntCountMap> rg_flat(nrg);
        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;

            FlatIntCountMap &fm = rg_flat[ri];
            fm.nkeys = static_cast<uint8_t>(nkeys);

            // Compressed-domain RLE/CONSTANT single-key grouped COUNT(*) directly into flat table.
            if (fast_single_fixed_count_star) {
                const uint32_t kc = info.keys[0].col_idx;
                const TzdbChunkDesc &cd = tz.chunk(kc, rg);
                const TzdbColSchema &sc = tz.col_schema(kc);
                const auto &inptr = col_inners[kc][ri];
                const GpuFiltTopNPredItem *pptr =
                    info.pset.fixed_preds.empty() ? nullptr : &info.pset.fixed_preds[0];
                if (pptr && IsFixedPredAlwaysTrueForRg(cd, *pptr)) {
                    pptr = nullptr;
                }
                if (cd.validity_mode == TZDB_VAL_ALL_VALID && inptr &&
                    (cd.inner_codec == TZDB_INNER_CONSTANT || cd.inner_codec == TZDB_INNER_RLE)) {
                    if (cd.inner_codec == TZDB_INNER_CONSTANT) {
                        const int64_t v = ReadFixedElemAsI64(inptr->data(), sc.logical_type);
                        if (!pptr || EvalFixedPred(pptr->op, pptr->in_count, pptr->vals, true, v)) {
                            fm.Init(1u, 16u);
                            int64_t kv[4] = {v, 0LL, 0LL, 0LL};
                            fm.Add(kv, 1u, nrows);
                        }
                        return;
                    }
                    TzdbInnerRleHeader hdr;
                    std::memcpy(&hdr, inptr->data(), sizeof(hdr));
                    const uint32_t vp = tzdb_align_up_u32(hdr.num_runs * hdr.elem_bytes, 4u);
                    const uint8_t *rv = inptr->data() + sizeof(hdr);
                    const uint8_t *rl = rv + vp;
                    fm.Init(1u, std::min<size_t>(256u, std::max<size_t>(16u, hdr.num_runs * 2u)));
                    for (uint32_t r = 0u; r < hdr.num_runs; ++r) {
                        const int64_t v = ReadFixedElemAsI64(
                            rv + static_cast<size_t>(r) * hdr.elem_bytes, sc.logical_type);
                        if (pptr && !EvalFixedPred(pptr->op, pptr->in_count, pptr->vals, true, v)) {
                            continue;
                        }
                        const uint32_t rlen = tzdb_read_u32_le(rl + static_cast<size_t>(r) * 4u);
                        if (rlen == 0u) continue;
                        int64_t kv[4] = {v, 0LL, 0LL, 0LL};
                        fm.Add(kv, 1u, rlen);
                    }
                    return;
                }
            }

            std::unordered_map<uint32_t, DecFixed> fixed_cols;
            std::unordered_map<uint32_t, DecodedVarcharRg> str_cols;
            std::vector<uint32_t> active_rows;
            bool use_all_rows = false;
            if (!eval_rg_filters(ri, rg, nrows, fixed_cols, str_cols, false, tqex_gpu_store::kNoCol,
                                 active_rows, use_all_rows, failed)) {
                return;
            }
            const size_t na = use_all_rows ? static_cast<size_t>(nrows) : active_rows.size();
            if (na == 0u) return;

            const DecFixed *kf[4] = {nullptr, nullptr, nullptr, nullptr};
            bool all_keys_valid = true;
            bool any_temporal = false;
            for (size_t k = 0u; k < nkeys; ++k) {
                const uint32_t kc = info.keys[k].col_idx;
                auto it = fixed_cols.find(kc);
                if (it == fixed_cols.end()) {
                    DecFixed df;
                    std::string lerr;
                    if (!DecodeFixedRgInnerToI64(tz, kc, rg, col_inners[kc][ri], df.vals, df.vbits,
                                                 df.all_valid, df.all_null, lerr)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    it = fixed_cols.emplace(kc, std::move(df)).first;
                }
                kf[k] = &it->second;
                if (!kf[k]->all_valid) all_keys_valid = false;
                if (info.keys[k].kind == CpuGroupedKeyDesc::TEMPORAL) any_temporal = true;
            }

            fm.Init(static_cast<uint8_t>(nkeys),
                    std::min<size_t>(4096u, std::max<size_t>(64u, na / 4u)));
            const uint8_t full_vmask = static_cast<uint8_t>((1u << nkeys) - 1u);

            if (all_keys_valid && !any_temporal) {
                if (nkeys == 1u) {
                    const int64_t *p0 = kf[0]->vals.data();
                    if (use_all_rows) {
                        for (uint32_t r = 0u; r < nrows; ++r) {
                            int64_t kv[4] = {p0[r], 0LL, 0LL, 0LL};
                            fm.Add(kv, 1u, 1ULL);
                        }
                    } else {
                        for (size_t j = 0u; j < na; ++j) {
                            int64_t kv[4] = {p0[active_rows[j]], 0LL, 0LL, 0LL};
                            fm.Add(kv, 1u, 1ULL);
                        }
                    }
                } else if (nkeys == 2u) {
                    const int64_t *p0 = kf[0]->vals.data();
                    const int64_t *p1 = kf[1]->vals.data();
                    if (use_all_rows) {
                        for (uint32_t r = 0u; r < nrows; ++r) {
                            int64_t kv[4] = {p0[r], p1[r], 0LL, 0LL};
                            fm.Add(kv, full_vmask, 1ULL);
                        }
                    } else {
                        for (size_t j = 0u; j < na; ++j) {
                            const uint32_t r = active_rows[j];
                            int64_t kv[4] = {p0[r], p1[r], 0LL, 0LL};
                            fm.Add(kv, full_vmask, 1ULL);
                        }
                    }
                } else {
                    const int64_t *p0 = kf[0]->vals.data();
                    const int64_t *p1 = kf[1]->vals.data();
                    const int64_t *p2 = kf[2]->vals.data();
                    const int64_t *p3 = (nkeys == 4u) ? kf[3]->vals.data() : nullptr;
                    for (size_t j = 0u; j < na; ++j) {
                        const uint32_t r = use_all_rows ? static_cast<uint32_t>(j) : active_rows[j];
                        int64_t kv[4] = {p0[r], p1[r], p2[r], p3 ? p3[r] : 0LL};
                        fm.Add(kv, full_vmask, 1ULL);
                    }
                }
            } else {
                for (size_t j = 0u; j < na; ++j) {
                    const uint32_t r = use_all_rows ? static_cast<uint32_t>(j) : active_rows[j];
                    int64_t kv[4] = {0LL, 0LL, 0LL, 0LL};
                    uint8_t vm = 0u;
                    for (size_t k = 0u; k < nkeys; ++k) {
                        const bool ok =
                            !kf[k]->all_null && (kf[k]->all_valid || BitValid(kf[k]->vbits.data(), r));
                        if (ok) {
                            vm |= static_cast<uint8_t>(1u << k);
                            kv[k] = (info.keys[k].kind == CpuGroupedKeyDesc::TEMPORAL)
                                        ? EvalTemporalExpr(info.keys[k].temporal_opcode,
                                                           kf[k]->vals[r])
                                        : kf[k]->vals[r];
                        }
                    }
                    fm.Add(kv, vm, 1ULL);
                }
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        size_t total_entries = 0u;
        size_t best_idx = 0u;
        for (size_t ri = 0u; ri < nrg; ++ri) {
            total_entries += rg_flat[ri].count;
            if (rg_flat[ri].count > rg_flat[best_idx].count) best_idx = ri;
        }

        auto slot_to_row = [&](const FlatIntCountSlot &s) -> Shape2ResultRow {
            Shape2ResultRow rr;
            rr.key.nkeys = static_cast<uint8_t>(nkeys);
            rr.key.valid_mask = s.vmask;
            rr.key.str_mask = 0u;
            for (size_t k = 0u; k < nkeys; ++k) rr.key.ivals[k] = s.k[k];
            rr.pay.aggs[0].count = s.cnt;
            return rr;
        };

        if (total_entries == 0u) {
            // Empty result
        } else if (total_entries <= 16384u) {
            FlatIntCountMap merged;
            merged.slots.swap(rg_flat[best_idx].slots);
            merged.count = rg_flat[best_idx].count;
            merged.nkeys = static_cast<uint8_t>(nkeys);
            for (size_t ri = 0u; ri < nrg; ++ri) {
                if (ri == best_idx || rg_flat[ri].count == 0u) continue;
                const auto &sl = rg_flat[ri].slots;
                for (size_t i = 0u; i < sl.size(); ++i) {
                    if (sl[i].used) merged.AddWithHash(sl[i].k, sl[i].vmask, sl[i].hash, sl[i].cnt);
                }
                rg_flat[ri].slots.clear();
            }
            rows.reserve(merged.count);
            for (size_t i = 0u; i < merged.slots.size(); ++i) {
                if (merged.slots[i].used) rows.push_back(slot_to_row(merged.slots[i]));
            }
        } else {
            // 32-partition parallel merge with per-partition Top-K pruning!
            std::vector<std::vector<FlatIntCountSlot>> rg_parts(nrg * kParts);
            TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
                const auto &sl = rg_flat[ri].slots;
                for (size_t i = 0u; i < sl.size(); ++i) {
                    if (!sl[i].used) continue;
                    const size_t part = static_cast<size_t>((sl[i].hash >> 58u) & (kParts - 1u));
                    rg_parts[ri * kParts + part].push_back(sl[i]);
                }
                rg_flat[ri].slots.clear();
            });

            auto cmp_flat_slot = [&](const FlatIntCountSlot &a, const FlatIntCountSlot &b) -> bool {
                for (size_t o = 0u; o < plan.grouped_order_sources.size(); ++o) {
                    const idx_t src = plan.grouped_order_sources[o];
                    const bool desc = (plan.grouped_order_descending[o] != 0);
                    const bool nulls_first = (o < plan.grouped_order_nulls_first.size() &&
                                              plan.grouped_order_nulls_first[o] != 0);
                    int cmp = 0;
                    if (src < nkeys) {
                        const bool an = (((a.vmask >> src) & 1u) == 0u);
                        const bool bn = (((b.vmask >> src) & 1u) == 0u);
                        if (an != bn) return nulls_first ? an : !an;
                        if (!an) {
                            cmp = (a.k[src] < b.k[src]) ? -1 : ((a.k[src] > b.k[src]) ? 1 : 0);
                        }
                    } else {
                        cmp = (a.cnt < b.cnt) ? -1 : ((a.cnt > b.cnt) ? 1 : 0);
                    }
                    if (cmp != 0) return desc ? (cmp > 0) : (cmp < 0);
                }
                for (size_t k = 0u; k < nkeys; ++k) {
                    const bool an = (((a.vmask >> k) & 1u) == 0u);
                    const bool bn = (((b.vmask >> k) & 1u) == 0u);
                    if (an != bn) return !an;
                    if (!an && a.k[k] != b.k[k]) return a.k[k] < b.k[k];
                }
                return false;
            };

            std::vector<std::vector<FlatIntCountSlot>> part_out(kParts);
            TzdbCpuPool::Instance().ParallelFor(kParts, [&](size_t part) {
                size_t sum_items = 0u;
                size_t max_single = 0u;
                for (size_t ri = 0u; ri < nrg; ++ri) {
                    const size_t sz = rg_parts[ri * kParts + part].size();
                    sum_items += sz;
                    if (sz > max_single) max_single = sz;
                }
                if (sum_items == 0u) return;
                FlatIntCountMap pm;
                pm.Init(static_cast<uint8_t>(nkeys), std::max<size_t>(64u, max_single * 2u));
                for (size_t ri = 0u; ri < nrg; ++ri) {
                    const auto &vec = rg_parts[ri * kParts + part];
                    for (size_t j = 0u; j < vec.size(); ++j) {
                        pm.AddWithHash(vec[j].k, vec[j].vmask, vec[j].hash, vec[j].cnt);
                    }
                }
                std::vector<FlatIntCountSlot> items;
                items.reserve(pm.count);
                for (size_t i = 0u; i < pm.slots.size(); ++i) {
                    if (pm.slots[i].used) items.push_back(pm.slots[i]);
                }
                if (can_prune) {
                    if (keep_k == 0u) {
                        items.clear();
                    } else if (keep_k < items.size()) {
                        std::partial_sort(items.begin(), items.begin() + keep_k, items.end(),
                                          cmp_flat_slot);
                        items.resize(keep_k);
                    }
                }
                part_out[part].swap(items);
            });

            size_t final_n = 0u;
            for (size_t p = 0u; p < kParts; ++p) final_n += part_out[p].size();
            rows.reserve(final_n);
            for (size_t p = 0u; p < kParts; ++p) {
                for (size_t j = 0u; j < part_out[p].size(); ++j) {
                    rows.push_back(slot_to_row(part_out[p][j]));
                }
            }
        }
    } else if (use_fast_2b1) {
        // ====================================================================
        // Fast Path 2B-1: Single-VARCHAR Dense Per-RG Code Counts + 32-Part
        // Zero-Copy Flat Open-Addressing Merge (Zero std::string Allocations!)
        // ====================================================================
        const uint32_t str_col = info.keys[0].col_idx;
        std::vector<DecodedVarcharRg> rg_dvs(nrg);
        std::vector<std::vector<FlatStr1Slot>> rg_parts(nrg * kParts);
        std::vector<uint64_t> rg_null_cnt(nrg, 0ULL);

        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;

            std::unordered_map<uint32_t, DecFixed> fixed_cols;
            std::unordered_map<uint32_t, DecodedVarcharRg> str_cols;
            std::vector<uint32_t> active_rows;
            bool use_all_rows = false;
            if (!eval_rg_filters(ri, rg, nrows, fixed_cols, str_cols, true, str_col, active_rows,
                                 use_all_rows, failed)) {
                return;
            }
            const size_t na = use_all_rows ? static_cast<size_t>(nrows) : active_rows.size();
            if (na == 0u) return;

            std::string lerr;
            const auto &str_inptr = col_inners[str_col][ri];
            if (!OpenVarcharRgInner(tz, str_col, rg, str_inptr, false, rg_dvs[ri], lerr)) {
                failed.store(true, std::memory_order_release);
                return;
            }
            const bool defer_ne = (info.pset.has_nonempty_str && ne_cidx == str_col);
            const bool defer_like = (info.pset.has_like && like_cidx == str_col);
            if (rg_dvs[ri].all_null) {
                if (!defer_ne && !defer_like) rg_null_cnt[ri] = static_cast<uint64_t>(na);
                return;
            }
            if (!rg_dvs[ri].use_dict_sub) {
                failed.store(true, std::memory_order_release);
                return;
            }

            DictSubstreamView &dsv = rg_dvs[ri].dsv;
            const uint32_t de = dsv.dict_entries;
            std::vector<uint32_t> code_counts(de, 0u);
            uint64_t null_cnt = 0ULL;

            if (dsv.code_bytes == 1u) {
                const uint8_t *p0 = dsv.codes_ptr;
                if (use_all_rows) {
                    for (uint32_t r = 0u; r < nrows; ++r) {
                        const uint32_t c = p0[r];
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                } else {
                    for (size_t j = 0u; j < na; ++j) {
                        const uint32_t c = p0[active_rows[j]];
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                }
            } else if (dsv.code_bytes == 2u) {
                const uint8_t *p0 = dsv.codes_ptr;
                const uint8_t *p1 = p0 + dsv.num_rows;
                if (use_all_rows) {
                    for (uint32_t r = 0u; r < nrows; ++r) {
                        const uint32_t c =
                            static_cast<uint32_t>(p0[r]) | (static_cast<uint32_t>(p1[r]) << 8u);
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                } else {
                    for (size_t j = 0u; j < na; ++j) {
                        const uint32_t r = active_rows[j];
                        const uint32_t c =
                            static_cast<uint32_t>(p0[r]) | (static_cast<uint32_t>(p1[r]) << 8u);
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                }
            } else {
                const uint8_t *p0 = dsv.codes_ptr;
                const uint8_t *p1 = p0 + dsv.num_rows;
                const uint8_t *p2 = p1 + dsv.num_rows;
                if (use_all_rows) {
                    for (uint32_t r = 0u; r < nrows; ++r) {
                        const uint32_t c = static_cast<uint32_t>(p0[r]) |
                                           (static_cast<uint32_t>(p1[r]) << 8u) |
                                           (static_cast<uint32_t>(p2[r]) << 16u);
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                } else {
                    for (size_t j = 0u; j < na; ++j) {
                        const uint32_t r = active_rows[j];
                        const uint32_t c = static_cast<uint32_t>(p0[r]) |
                                           (static_cast<uint32_t>(p1[r]) << 8u) |
                                           (static_cast<uint32_t>(p2[r]) << 16u);
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                }
            }

            if (defer_ne) {
                null_cnt = 0ULL;
                if (dsv.empty_code > 0u && dsv.empty_code < de) {
                    code_counts[dsv.empty_code] = 0u;
                }
            }

            bool any_nonzero = false;
            for (uint32_t c = 1u; c < de; ++c) {
                if (code_counts[c] > 0u) {
                    any_nonzero = true;
                    break;
                }
            }
            if (!any_nonzero) {
                if (defer_like) null_cnt = 0ULL;
                rg_null_cnt[ri] = null_cnt;
                return;
            }

            if (!str_inptr) {
                failed.store(true, std::memory_order_release);
                return;
            }
            if (dsv.ends_mode == 2u) {
                if (!DecodeSelectedFcDictGroups(str_inptr->data(),
                                                static_cast<uint32_t>(str_inptr->size()),
                                                code_counts, dsv)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            } else {
                if (!ParseVarcharDictSubstream(str_inptr->data(),
                                               static_cast<uint32_t>(str_inptr->size()), nrows,
                                               true, dsv)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }

            if (defer_like) {
                null_cnt = 0ULL;
                const uint8_t *lit =
                    info.pset.like_lit.empty() ? nullptr : info.pset.like_lit.data();
                const uint32_t llen = static_cast<uint32_t>(info.pset.like_lit.size());
                const bool neg = (info.pset.like_negate != 0);
                for (uint32_t c = 1u; c < de; ++c) {
                    if (code_counts[c] == 0u) continue;
                    uint32_t sl = 0u;
                    const uint8_t *sp = dsv.DictData(c, sl);
                    if (ByteSubstrContains(sp, sl, lit, llen) == neg) {
                        code_counts[c] = 0u;
                    }
                }
            }
            rg_null_cnt[ri] = null_cnt;

            const size_t base_p = ri * kParts;
            for (uint32_t c = 1u; c < de; ++c) {
                const uint32_t cnt = code_counts[c];
                if (cnt == 0u) continue;
                uint32_t sl = 0u;
                const uint8_t *sp = dsv.DictData(c, sl);
                const uint64_t h = tzdb_hash_bytes64(sp, sl);
                const size_t part = static_cast<size_t>((h >> 58u) & (kParts - 1u));
                rg_parts[base_p + part].push_back(
                    FlatStr1Slot(h, static_cast<uint64_t>(cnt), static_cast<uint32_t>(ri), c));
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        auto cmp_str1 = [&](const FlatStr1Slot &a, const FlatStr1Slot &b) -> bool {
            for (size_t o = 0u; o < plan.grouped_order_sources.size(); ++o) {
                const idx_t src = plan.grouped_order_sources[o];
                const bool desc = (plan.grouped_order_descending[o] != 0);
                int cmp = 0;
                if (src == 0u) {
                    uint32_t la = 0u, lb = 0u;
                    const uint8_t *pa = rg_dvs[a.ri].dsv.DictData(a.code, la);
                    const uint8_t *pb = rg_dvs[b.ri].dsv.DictData(b.code, lb);
                    cmp = CompareBytesLex(pa, la, pb, lb);
                } else {
                    cmp = (a.cnt < b.cnt) ? -1 : ((a.cnt > b.cnt) ? 1 : 0);
                }
                if (cmp != 0) return desc ? (cmp > 0) : (cmp < 0);
            }
            uint32_t la = 0u, lb = 0u;
            const uint8_t *pa = rg_dvs[a.ri].dsv.DictData(a.code, la);
            const uint8_t *pb = rg_dvs[b.ri].dsv.DictData(b.code, lb);
            return CompareBytesLex(pa, la, pb, lb) < 0;
        };

        std::vector<std::vector<Shape2ResultRow>> part_rows(kParts);
        TzdbCpuPool::Instance().ParallelFor(kParts, [&](size_t part) {
            size_t sum_items = 0u;
            size_t max_single = 0u;
            for (size_t ri = 0u; ri < nrg; ++ri) {
                const size_t sz = rg_parts[ri * kParts + part].size();
                sum_items += sz;
                if (sz > max_single) max_single = sz;
            }
            if (sum_items == 0u) return;

            size_t cap = NextPow2AtLeast(std::max<size_t>(64u, max_single * 2u), 64u);
            std::vector<FlatStr1Slot> ht(cap);
            size_t used = 0u;

            auto grow_ht = [&]() {
                const size_t ncap = cap << 1u;
                std::vector<FlatStr1Slot> nht(ncap);
                const size_t nmask = ncap - 1u;
                for (size_t i = 0u; i < cap; ++i) {
                    if (ht[i].code == 0u) continue;
                    size_t pos = static_cast<size_t>(ht[i].hash) & nmask;
                    while (nht[pos].code != 0u) pos = (pos + 1u) & nmask;
                    nht[pos] = ht[i];
                }
                ht.swap(nht);
                cap = ncap;
            };

            for (size_t ri = 0u; ri < nrg; ++ri) {
                const auto &vec = rg_parts[ri * kParts + part];
                if (vec.empty()) continue;
                const DictSubstreamView &dsv_it = rg_dvs[ri].dsv;
                for (size_t j = 0u; j < vec.size(); ++j) {
                    const FlatStr1Slot &it = vec[j];
                    if ((used + 1u) * 10u >= cap * 7u) grow_ht();
                    const size_t mask = cap - 1u;
                    size_t pos = static_cast<size_t>(it.hash) & mask;
                    const uint32_t ilen = dsv_it.dict_lens[it.code];
                    const uint8_t *iptr = nullptr;
                    for (;;) {
                        FlatStr1Slot &s = ht[pos];
                        if (s.code == 0u) {
                            s = it;
                            ++used;
                            break;
                        }
                        if (s.hash == it.hash) {
                            const DictSubstreamView &dsv_s = rg_dvs[s.ri].dsv;
                            if (dsv_s.dict_lens[s.code] == ilen) {
                                if (!iptr) {
                                    uint32_t dummy = 0u;
                                    iptr = dsv_it.DictData(it.code, dummy);
                                }
                                uint32_t dummy_s = 0u;
                                const uint8_t *sptr = dsv_s.DictData(s.code, dummy_s);
                                if (ilen == 0u || std::memcmp(sptr, iptr, ilen) == 0) {
                                    s.cnt += it.cnt;
                                    break;
                                }
                            }
                        }
                        pos = (pos + 1u) & mask;
                    }
                }
            }

            std::vector<FlatStr1Slot> winners;
            winners.reserve(used);
            for (size_t i = 0u; i < cap; ++i) {
                if (ht[i].code != 0u) winners.push_back(ht[i]);
            }
            if (can_prune) {
                if (keep_k == 0u) {
                    winners.clear();
                } else if (keep_k < winners.size()) {
                    std::partial_sort(winners.begin(), winners.begin() + keep_k, winners.end(),
                                      cmp_str1);
                    winners.resize(keep_k);
                }
            }
            auto &out = part_rows[part];
            out.reserve(winners.size());
            for (size_t j = 0u; j < winners.size(); ++j) {
                uint32_t sl = 0u;
                const uint8_t *sp = rg_dvs[winners[j].ri].dsv.DictData(winners[j].code, sl);
                Shape2ResultRow rr;
                rr.key.nkeys = 1u;
                rr.key.valid_mask = 1u;
                rr.key.str_mask = 1u;
                rr.key.svals[0].assign(reinterpret_cast<const char *>(sp), sl);
                rr.pay.aggs[0].count = winners[j].cnt;
                out.push_back(std::move(rr));
            }
        });

        size_t total_rows = 0u;
        for (size_t p = 0u; p < kParts; ++p) total_rows += part_rows[p].size();
        uint64_t total_null_cnt = 0ULL;
        for (size_t ri = 0u; ri < nrg; ++ri) total_null_cnt += rg_null_cnt[ri];
        rows.reserve(total_rows + (total_null_cnt > 0ULL ? 1u : 0u));
        for (size_t p = 0u; p < kParts; ++p) {
            for (size_t j = 0u; j < part_rows[p].size(); ++j) {
                rows.push_back(std::move(part_rows[p][j]));
            }
        }
        if (total_null_cnt > 0ULL) {
            Shape2ResultRow nr;
            nr.key.nkeys = 1u;
            nr.key.valid_mask = 0u;
            nr.key.str_mask = 1u;
            nr.pay.aggs[0].count = total_null_cnt;
            rows.push_back(std::move(nr));
        }
    } else if (use_fast_2b2) {
        // ====================================================================
        // Fast Path 2B-2: 1 VARCHAR/STRING_CASE + 0..3 Fixed/Temporal COUNT(*)
        // Per-RG FlatIntCountMap -> 32-Part Zero-Copy Flat Merge!
        // ====================================================================
        const size_t sk = single_str_key_idx;
        const uint32_t str_col = info.keys[sk].col_idx;
        const bool is_case_key = (info.keys[sk].kind == CpuGroupedKeyDesc::STRING_CASE);
        std::vector<DecodedVarcharRg> rg_dvs(nrg);
        std::vector<std::vector<FlatStrMultiSlot>> rg_parts(nrg * kParts);

        auto get_str_slice = [&](uint32_t ri, int64_t code_val, uint32_t &len_out) -> const uint8_t * {
            if (code_val == kCaseElseSentinel) {
                len_out = static_cast<uint32_t>(info.case_else_lit.size());
                return reinterpret_cast<const uint8_t *>(info.case_else_lit.data());
            }
            return rg_dvs[ri].dsv.DictData(static_cast<uint32_t>(code_val), len_out);
        };

        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;

            std::unordered_map<uint32_t, DecFixed> fixed_cols;
            std::unordered_map<uint32_t, DecodedVarcharRg> str_cols;
            std::vector<uint32_t> active_rows;
            bool use_all_rows = false;
            if (!eval_rg_filters(ri, rg, nrows, fixed_cols, str_cols, false, tqex_gpu_store::kNoCol,
                                 active_rows, use_all_rows, failed)) {
                return;
            }
            const size_t na = use_all_rows ? static_cast<size_t>(nrows) : active_rows.size();
            if (na == 0u) return;

            auto get_fixed = [&](uint32_t cidx) -> const DecFixed * {
                auto it = fixed_cols.find(cidx);
                if (it != fixed_cols.end()) return &it->second;
                DecFixed df;
                std::string lerr;
                if (!DecodeFixedRgInnerToI64(tz, cidx, rg, col_inners[cidx][ri], df.vals, df.vbits,
                                             df.all_valid, df.all_null, lerr)) {
                    failed.store(true, std::memory_order_release);
                    return nullptr;
                }
                auto ins = fixed_cols.emplace(cidx, std::move(df));
                return &ins.first->second;
            };

            auto sit = str_cols.find(str_col);
            if (sit != str_cols.end() &&
                (sit->second.all_null ||
                 (sit->second.use_dict_sub && !sit->second.dsv.dict_starts.empty()))) {
                rg_dvs[ri] = std::move(sit->second);
            } else {
                std::string lerr;
                if (!OpenVarcharRgInner(tz, str_col, rg, col_inners[str_col][ri], true, rg_dvs[ri],
                                        lerr)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
            if (!rg_dvs[ri].all_null && !rg_dvs[ri].use_dict_sub) {
                failed.store(true, std::memory_order_release);
                return;
            }

            const DecFixed *kf[4] = {nullptr, nullptr, nullptr, nullptr};
            for (size_t k = 0u; k < nkeys; ++k) {
                if (k == sk) continue;
                kf[k] = get_fixed(info.keys[k].col_idx);
                if (!kf[k]) return;
            }
            const DecFixed *case_preds[4] = {nullptr, nullptr, nullptr, nullptr};
            if (is_case_key) {
                for (size_t cp = 0u; cp < info.case_pred_cids.size(); ++cp) {
                    case_preds[cp] = get_fixed(info.case_pred_cids[cp]);
                    if (!case_preds[cp]) return;
                }
            }

            auto eval_case_cond = [&](uint32_t r) -> bool {
                for (size_t cp = 0u; cp < info.case_pred_cids.size(); ++cp) {
                    const DecFixed *cf = case_preds[cp];
                    const bool ok =
                        !cf->all_null && (cf->all_valid || BitValid(cf->vbits.data(), r));
                    if (!EvalCasePredOp(info.case_pred_ops[cp], ok, ok ? cf->vals[r] : 0LL,
                                        info.case_pred_vals[cp])) {
                        return false;
                    }
                }
                return true;
            };

            FlatIntCountMap local_fm;
            local_fm.Init(static_cast<uint8_t>(nkeys),
                          std::min<size_t>(4096u, std::max<size_t>(64u, na / 4u)));
            const DecodedVarcharRg &dv = rg_dvs[ri];
            for (size_t j = 0u; j < na; ++j) {
                const uint32_t r = use_all_rows ? static_cast<uint32_t>(j) : active_rows[j];
                int64_t kv[4] = {0LL, 0LL, 0LL, 0LL};
                uint8_t vm = 0u;
                for (size_t k = 0u; k < nkeys; ++k) {
                    if (k == sk) {
                        if (is_case_key) {
                            if (eval_case_cond(r)) {
                                if (!dv.all_null) {
                                    const uint32_t code = dv.dsv.RowCode(r);
                                    if (code != 0u) {
                                        vm |= static_cast<uint8_t>(1u << k);
                                        kv[k] = static_cast<int64_t>(code);
                                    }
                                }
                            } else {
                                vm |= static_cast<uint8_t>(1u << k);
                                kv[k] = kCaseElseSentinel;
                            }
                        } else if (!dv.all_null) {
                            const uint32_t code = dv.dsv.RowCode(r);
                            if (code != 0u) {
                                vm |= static_cast<uint8_t>(1u << k);
                                kv[k] = static_cast<int64_t>(code);
                            }
                        }
                    } else {
                        const DecFixed *df = kf[k];
                        const bool ok =
                            !df->all_null && (df->all_valid || BitValid(df->vbits.data(), r));
                        if (ok) {
                            vm |= static_cast<uint8_t>(1u << k);
                            kv[k] = (info.keys[k].kind == CpuGroupedKeyDesc::TEMPORAL)
                                        ? EvalTemporalExpr(info.keys[k].temporal_opcode, df->vals[r])
                                        : df->vals[r];
                        }
                    }
                }
                local_fm.Add(kv, vm, 1ULL);
            }

            const size_t base_p = ri * kParts;
            for (size_t i = 0u; i < local_fm.slots.size(); ++i) {
                const FlatIntCountSlot &ls = local_fm.slots[i];
                if (!ls.used) continue;
                uint64_t gh = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(ls.vmask);
                for (size_t k = 0u; k < nkeys; ++k) {
                    if (((ls.vmask >> k) & 1u) == 0u) continue;
                    if (k == sk) {
                        uint32_t sl = 0u;
                        const uint8_t *sp = get_str_slice(static_cast<uint32_t>(ri), ls.k[k], sl);
                        gh ^= tzdb_hash_bytes64(sp, sl);
                    } else {
                        gh ^= tzdb_mix64(static_cast<uint64_t>(ls.k[k]));
                    }
                    gh *= 0xBF58476D1CE4E5B9ULL;
                }
                gh ^= gh >> 33u;
                if (gh == 0ULL) gh = 1ULL;
                FlatStrMultiSlot item;
                item.hash = gh;
                item.k[0] = ls.k[0];
                item.k[1] = ls.k[1];
                item.k[2] = ls.k[2];
                item.k[3] = ls.k[3];
                item.cnt = ls.cnt;
                item.ri = static_cast<uint32_t>(ri);
                item.vmask = ls.vmask;
                item.used = 1u;
                const size_t part = static_cast<size_t>((gh >> 58u) & (kParts - 1u));
                rg_parts[base_p + part].push_back(item);
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        auto cmp_str_multi = [&](const FlatStrMultiSlot &a, const FlatStrMultiSlot &b) -> bool {
            for (size_t o = 0u; o < plan.grouped_order_sources.size(); ++o) {
                const idx_t src = plan.grouped_order_sources[o];
                const bool desc = (plan.grouped_order_descending[o] != 0);
                const bool nulls_first = (o < plan.grouped_order_nulls_first.size() &&
                                          plan.grouped_order_nulls_first[o] != 0);
                int cmp = 0;
                if (src < nkeys) {
                    const bool an = (((a.vmask >> src) & 1u) == 0u);
                    const bool bn = (((b.vmask >> src) & 1u) == 0u);
                    if (an != bn) return nulls_first ? an : !an;
                    if (!an) {
                        if (src == sk) {
                            uint32_t la = 0u, lb = 0u;
                            const uint8_t *pa = get_str_slice(a.ri, a.k[sk], la);
                            const uint8_t *pb = get_str_slice(b.ri, b.k[sk], lb);
                            cmp = CompareBytesLex(pa, la, pb, lb);
                        } else {
                            cmp = (a.k[src] < b.k[src]) ? -1 : ((a.k[src] > b.k[src]) ? 1 : 0);
                        }
                    }
                } else {
                    cmp = (a.cnt < b.cnt) ? -1 : ((a.cnt > b.cnt) ? 1 : 0);
                }
                if (cmp != 0) return desc ? (cmp > 0) : (cmp < 0);
            }
            for (size_t k = 0u; k < nkeys; ++k) {
                const bool an = (((a.vmask >> k) & 1u) == 0u);
                const bool bn = (((b.vmask >> k) & 1u) == 0u);
                if (an != bn) return !an;
                if (!an) {
                    if (k == sk) {
                        uint32_t la = 0u, lb = 0u;
                        const uint8_t *pa = get_str_slice(a.ri, a.k[sk], la);
                        const uint8_t *pb = get_str_slice(b.ri, b.k[sk], lb);
                        const int c = CompareBytesLex(pa, la, pb, lb);
                        if (c != 0) return c < 0;
                    } else if (a.k[k] != b.k[k]) {
                        return a.k[k] < b.k[k];
                    }
                }
            }
            return false;
        };

        std::vector<std::vector<Shape2ResultRow>> part_rows(kParts);
        TzdbCpuPool::Instance().ParallelFor(kParts, [&](size_t part) {
            size_t sum_items = 0u;
            size_t max_single = 0u;
            for (size_t ri = 0u; ri < nrg; ++ri) {
                const size_t sz = rg_parts[ri * kParts + part].size();
                sum_items += sz;
                if (sz > max_single) max_single = sz;
            }
            if (sum_items == 0u) return;

            size_t cap = NextPow2AtLeast(std::max<size_t>(64u, max_single * 2u), 64u);
            std::vector<FlatStrMultiSlot> ht(cap);
            size_t used = 0u;

            auto grow_ht = [&]() {
                const size_t ncap = cap << 1u;
                std::vector<FlatStrMultiSlot> nht(ncap);
                const size_t nmask = ncap - 1u;
                for (size_t i = 0u; i < cap; ++i) {
                    if (!ht[i].used) continue;
                    size_t pos = static_cast<size_t>(ht[i].hash) & nmask;
                    while (nht[pos].used) pos = (pos + 1u) & nmask;
                    nht[pos] = ht[i];
                }
                ht.swap(nht);
                cap = ncap;
            };

            for (size_t ri = 0u; ri < nrg; ++ri) {
                const auto &vec = rg_parts[ri * kParts + part];
                for (size_t j = 0u; j < vec.size(); ++j) {
                    const FlatStrMultiSlot &it = vec[j];
                    if ((used + 1u) * 10u >= cap * 7u) grow_ht();
                    const size_t mask = cap - 1u;
                    size_t pos = static_cast<size_t>(it.hash) & mask;
                    const bool it_has_str = (((it.vmask >> sk) & 1u) != 0u);
                    const uint8_t *iptr = nullptr;
                    uint32_t ilen = 0u;
                    for (;;) {
                        FlatStrMultiSlot &s = ht[pos];
                        if (!s.used) {
                            s = it;
                            ++used;
                            break;
                        }
                        if (s.hash == it.hash && s.vmask == it.vmask) {
                            bool eq = true;
                            for (size_t k = 0u; k < nkeys; ++k) {
                                if (k == sk) continue;
                                if (s.k[k] != it.k[k]) {
                                    eq = false;
                                    break;
                                }
                            }
                            if (eq && it_has_str) {
                                if (!iptr) iptr = get_str_slice(it.ri, it.k[sk], ilen);
                                uint32_t slen = 0u;
                                const uint8_t *sptr = get_str_slice(s.ri, s.k[sk], slen);
                                eq = (slen == ilen) &&
                                     (ilen == 0u || std::memcmp(sptr, iptr, ilen) == 0);
                            }
                            if (eq) {
                                s.cnt += it.cnt;
                                break;
                            }
                        }
                        pos = (pos + 1u) & mask;
                    }
                }
            }

            std::vector<FlatStrMultiSlot> winners;
            winners.reserve(used);
            for (size_t i = 0u; i < cap; ++i) {
                if (ht[i].used) winners.push_back(ht[i]);
            }
            if (can_prune) {
                if (keep_k == 0u) {
                    winners.clear();
                } else if (keep_k < winners.size()) {
                    std::partial_sort(winners.begin(), winners.begin() + keep_k, winners.end(),
                                      cmp_str_multi);
                    winners.resize(keep_k);
                }
            }
            auto &out = part_rows[part];
            out.reserve(winners.size());
            for (size_t j = 0u; j < winners.size(); ++j) {
                const FlatStrMultiSlot &w = winners[j];
                Shape2ResultRow rr;
                rr.key.nkeys = static_cast<uint8_t>(nkeys);
                rr.key.valid_mask = w.vmask;
                rr.key.str_mask = str_mask;
                for (size_t k = 0u; k < nkeys; ++k) {
                    if (((w.vmask >> k) & 1u) == 0u) continue;
                    if (k == sk) {
                        uint32_t sl = 0u;
                        const uint8_t *sp = get_str_slice(w.ri, w.k[sk], sl);
                        rr.key.svals[k].assign(reinterpret_cast<const char *>(sp), sl);
                    } else {
                        rr.key.ivals[k] = w.k[k];
                    }
                }
                rr.pay.aggs[0].count = w.cnt;
                out.push_back(std::move(rr));
            }
        });

        size_t total_rows = 0u;
        for (size_t p = 0u; p < kParts; ++p) total_rows += part_rows[p].size();
        rows.reserve(total_rows);
        for (size_t p = 0u; p < kParts; ++p) {
            for (size_t j = 0u; j < part_rows[p].size(); ++j) {
                rows.push_back(std::move(part_rows[p][j]));
            }
        }
    } else {
        // ====================================================================
        // General Grouped Path (multi-agg, SUM/AVG/MIN/MAX, non-dict VARCHAR)
        // ====================================================================
        typedef std::unordered_map<GlobalGroupKey, GroupAggPayload, GlobalGroupKeyHash> GlobalMap;
        std::vector<GlobalMap> rg_maps(nrg);

        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;

            std::unordered_map<uint32_t, DecFixed> fixed_cols;
            std::unordered_map<uint32_t, DecodedVarcharRg> str_cols;
            std::vector<uint32_t> active_rows;
            bool use_all_rows = false;
            if (!eval_rg_filters(ri, rg, nrows, fixed_cols, str_cols, false, tqex_gpu_store::kNoCol,
                                 active_rows, use_all_rows, failed)) {
                return;
            }
            const size_t na = use_all_rows ? static_cast<size_t>(nrows) : active_rows.size();
            if (na == 0u) return;

            auto get_fixed = [&](uint32_t cidx) -> const DecFixed * {
                auto it = fixed_cols.find(cidx);
                if (it != fixed_cols.end()) return &it->second;
                DecFixed df;
                std::string lerr;
                if (!DecodeFixedRgInnerToI64(tz, cidx, rg, col_inners[cidx][ri], df.vals, df.vbits,
                                             df.all_valid, df.all_null, lerr)) {
                    failed.store(true, std::memory_order_release);
                    return nullptr;
                }
                auto ins = fixed_cols.emplace(cidx, std::move(df));
                return &ins.first->second;
            };
            auto get_str = [&](uint32_t cidx, bool need_offsets) -> const DecodedVarcharRg * {
                auto it = str_cols.find(cidx);
                if (it != str_cols.end()) {
                    if (!need_offsets || !it->second.use_dict_sub ||
                        !it->second.dsv.dict_starts.empty()) {
                        return &it->second;
                    }
                }
                DecodedVarcharRg dv;
                std::string lerr;
                if (!OpenVarcharRgInner(tz, cidx, rg, col_inners[cidx][ri], need_offsets, dv,
                                        lerr)) {
                    failed.store(true, std::memory_order_release);
                    return nullptr;
                }
                str_cols[cidx] = std::move(dv);
                return &str_cols[cidx];
            };

            const DecFixed *key_fixed[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            const DecodedVarcharRg *key_str[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            bool all_str_keys_dict = true;
            for (size_t k = 0u; k < nkeys; ++k) {
                if (info.keys[k].kind == CpuGroupedKeyDesc::FIXED ||
                    info.keys[k].kind == CpuGroupedKeyDesc::TEMPORAL) {
                    key_fixed[k] = get_fixed(info.keys[k].col_idx);
                    if (!key_fixed[k]) return;
                } else {
                    key_str[k] = get_str(info.keys[k].col_idx, true);
                    if (!key_str[k]) return;
                    if (!key_str[k]->use_dict_sub && !key_str[k]->all_null) {
                        all_str_keys_dict = false;
                    }
                }
            }
            const DecFixed *case_preds[4] = {nullptr, nullptr, nullptr, nullptr};
            if (info.has_case) {
                for (size_t cp = 0u; cp < info.case_pred_cids.size(); ++cp) {
                    case_preds[cp] = get_fixed(info.case_pred_cids[cp]);
                    if (!case_preds[cp]) return;
                }
            }
            const DecFixed *agg_fixed[4] = {nullptr, nullptr, nullptr, nullptr};
            for (size_t a = 0u; a < naggs; ++a) {
                if (info.agg_cids[a] >= 0) {
                    agg_fixed[a] = get_fixed(static_cast<uint32_t>(info.agg_cids[a]));
                    if (!agg_fixed[a]) return;
                }
            }

            auto update_aggs = [&](GroupAggPayload &pay, uint32_t r) {
                for (size_t a = 0u; a < naggs; ++a) {
                    if (info.agg_kinds[a] == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
                        pay.aggs[a].count += 1ULL;
                        continue;
                    }
                    const DecFixed *af = agg_fixed[a];
                    if (af->all_null) continue;
                    if (!af->all_valid && !BitValid(af->vbits.data(), r)) continue;
                    const int64_t v = af->vals[r];
                    pay.aggs[a].count += 1ULL;
                    pay.aggs[a].sum += v;
                    if (v < pay.aggs[a].min_v) pay.aggs[a].min_v = v;
                    if (v > pay.aggs[a].max_v) pay.aggs[a].max_v = v;
                }
            };

            auto eval_case_cond = [&](uint32_t r) -> bool {
                for (size_t cp = 0u; cp < info.case_pred_cids.size(); ++cp) {
                    const DecFixed *cf = case_preds[cp];
                    const bool ok =
                        !cf->all_null && (cf->all_valid || BitValid(cf->vbits.data(), r));
                    if (!EvalCasePredOp(info.case_pred_ops[cp], ok, ok ? cf->vals[r] : 0LL,
                                        info.case_pred_vals[cp])) {
                        return false;
                    }
                }
                return true;
            };

            if (all_str_keys_dict) {
                std::unordered_map<RgGroupKey, GroupAggPayload, RgGroupKeyHash> local_ht;
                local_ht.reserve(std::min<size_t>(na, 65536u));
                for (size_t j = 0u; j < na; ++j) {
                    const uint32_t r = use_all_rows ? static_cast<uint32_t>(j) : active_rows[j];
                    RgGroupKey lk;
                    lk.nkeys = static_cast<uint8_t>(nkeys);
                    lk.valid_mask = 0u;
                    for (size_t k = 0u; k < nkeys; ++k) {
                        const CpuGroupedKeyDesc &kd = info.keys[k];
                        if (kd.kind == CpuGroupedKeyDesc::FIXED ||
                            kd.kind == CpuGroupedKeyDesc::TEMPORAL) {
                            const DecFixed *kf = key_fixed[k];
                            const bool ok =
                                !kf->all_null && (kf->all_valid || BitValid(kf->vbits.data(), r));
                            if (ok) {
                                lk.valid_mask |= static_cast<uint8_t>(1u << k);
                                lk.vals[k] = (kd.kind == CpuGroupedKeyDesc::TEMPORAL)
                                                 ? EvalTemporalExpr(kd.temporal_opcode, kf->vals[r])
                                                 : kf->vals[r];
                            }
                        } else if (kd.kind == CpuGroupedKeyDesc::VARCHAR) {
                            const DecodedVarcharRg *ks = key_str[k];
                            if (!ks->all_null) {
                                const uint32_t code = ks->dsv.RowCode(r);
                                if (code != 0u) {
                                    lk.valid_mask |= static_cast<uint8_t>(1u << k);
                                    lk.vals[k] = static_cast<int64_t>(code);
                                }
                            }
                        } else {
                            if (eval_case_cond(r)) {
                                const DecodedVarcharRg *ks = key_str[k];
                                if (!ks->all_null) {
                                    const uint32_t code = ks->dsv.RowCode(r);
                                    if (code != 0u) {
                                        lk.valid_mask |= static_cast<uint8_t>(1u << k);
                                        lk.vals[k] = static_cast<int64_t>(code);
                                    }
                                }
                            } else {
                                lk.valid_mask |= static_cast<uint8_t>(1u << k);
                                lk.vals[k] = kCaseElseSentinel;
                            }
                        }
                    }
                    update_aggs(local_ht[lk], r);
                }
                GlobalMap &gm = rg_maps[ri];
                gm.reserve(local_ht.size());
                for (auto it = local_ht.begin(); it != local_ht.end(); ++it) {
                    GlobalGroupKey gk;
                    gk.nkeys = static_cast<uint8_t>(nkeys);
                    gk.valid_mask = it->first.valid_mask;
                    gk.str_mask = str_mask;
                    for (size_t k = 0u; k < nkeys; ++k) {
                        if (((gk.valid_mask >> k) & 1u) == 0u) continue;
                        if (((str_mask >> k) & 1u) != 0u) {
                            if (it->first.vals[k] == kCaseElseSentinel) {
                                gk.svals[k] = info.case_else_lit;
                            } else {
                                uint32_t sl = 0u;
                                const uint8_t *sp = key_str[k]->dsv.DictData(
                                    static_cast<uint32_t>(it->first.vals[k]), sl);
                                gk.svals[k].assign(reinterpret_cast<const char *>(sp), sl);
                            }
                        } else {
                            gk.ivals[k] = it->first.vals[k];
                        }
                    }
                    MergeGroupPayload(gm[gk], it->second, naggs);
                }
            } else {
                GlobalMap &gm = rg_maps[ri];
                gm.reserve(std::min<size_t>(na, 65536u));
                for (size_t j = 0u; j < na; ++j) {
                    const uint32_t r = use_all_rows ? static_cast<uint32_t>(j) : active_rows[j];
                    GlobalGroupKey gk;
                    gk.nkeys = static_cast<uint8_t>(nkeys);
                    gk.valid_mask = 0u;
                    gk.str_mask = str_mask;
                    for (size_t k = 0u; k < nkeys; ++k) {
                        const CpuGroupedKeyDesc &kd = info.keys[k];
                        if (kd.kind == CpuGroupedKeyDesc::FIXED ||
                            kd.kind == CpuGroupedKeyDesc::TEMPORAL) {
                            const DecFixed *kf = key_fixed[k];
                            const bool ok =
                                !kf->all_null && (kf->all_valid || BitValid(kf->vbits.data(), r));
                            if (ok) {
                                gk.valid_mask |= static_cast<uint8_t>(1u << k);
                                gk.ivals[k] = (kd.kind == CpuGroupedKeyDesc::TEMPORAL)
                                                  ? EvalTemporalExpr(kd.temporal_opcode, kf->vals[r])
                                                  : kf->vals[r];
                            }
                        } else if (kd.kind == CpuGroupedKeyDesc::VARCHAR) {
                            const uint8_t *sp = nullptr;
                            uint32_t sl = 0u;
                            if (key_str[k]->RowStr(r, sp, sl)) {
                                gk.valid_mask |= static_cast<uint8_t>(1u << k);
                                gk.svals[k].assign(reinterpret_cast<const char *>(sp), sl);
                            }
                        } else {
                            if (eval_case_cond(r)) {
                                const uint8_t *sp = nullptr;
                                uint32_t sl = 0u;
                                if (key_str[k]->RowStr(r, sp, sl)) {
                                    gk.valid_mask |= static_cast<uint8_t>(1u << k);
                                    gk.svals[k].assign(reinterpret_cast<const char *>(sp), sl);
                                }
                            } else {
                                gk.valid_mask |= static_cast<uint8_t>(1u << k);
                                gk.svals[k] = info.case_else_lit;
                            }
                        }
                    }
                    update_aggs(gm[gk], r);
                }
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        GlobalMap merged;
        size_t best_idx = 0u;
        for (size_t ri = 0u; ri < nrg; ++ri) {
            if (rg_maps[ri].size() > rg_maps[best_idx].size()) best_idx = ri;
        }
        if (nrg > 0u) merged.swap(rg_maps[best_idx]);
        for (size_t ri = 0u; ri < nrg; ++ri) {
            if (ri == best_idx || rg_maps[ri].empty()) continue;
            for (auto it = rg_maps[ri].begin(); it != rg_maps[ri].end(); ++it) {
                MergeGroupPayload(merged[it->first], it->second, naggs);
            }
            rg_maps[ri].clear();
        }
        rows.reserve(merged.size());
        for (auto it = merged.begin(); it != merged.end(); ++it) {
            Shape2ResultRow rr;
            rr.key = it->first;
            rr.pay = it->second;
            rows.push_back(std::move(rr));
        }
    }

    auto cmp_rows = [&](const Shape2ResultRow &a, const Shape2ResultRow &b) -> bool {
        for (size_t o = 0u; o < plan.grouped_order_sources.size(); ++o) {
            const idx_t src = plan.grouped_order_sources[o];
            const bool desc = (plan.grouped_order_descending[o] != 0);
            const bool nulls_first =
                (o < plan.grouped_order_nulls_first.size() && plan.grouped_order_nulls_first[o] != 0);
            int cmp = 0;
            if (src < nkeys) {
                const bool a_null = (((a.key.valid_mask >> src) & 1u) == 0u);
                const bool b_null = (((b.key.valid_mask >> src) & 1u) == 0u);
                if (a_null != b_null) {
                    return nulls_first ? a_null : !a_null;
                }
                if (!a_null) {
                    if (((str_mask >> src) & 1u) != 0u) {
                        cmp = CompareBytesLex(
                            reinterpret_cast<const uint8_t *>(a.key.svals[src].data()),
                            static_cast<uint32_t>(a.key.svals[src].size()),
                            reinterpret_cast<const uint8_t *>(b.key.svals[src].data()),
                            static_cast<uint32_t>(b.key.svals[src].size()));
                    } else {
                        cmp = (a.key.ivals[src] < b.key.ivals[src])
                                  ? -1
                                  : ((a.key.ivals[src] > b.key.ivals[src]) ? 1 : 0);
                    }
                }
            } else {
                const idx_t ai = src - agg_off;
                const int32_t k = info.agg_kinds[ai];
                const UngroupedAggAccum &aa = a.pay.aggs[ai];
                const UngroupedAggAccum &ba = b.pay.aggs[ai];
                const bool is_cnt = (k == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
                                     k == TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE);
                const bool a_null = !is_cnt && (aa.count == 0ULL);
                const bool b_null = !is_cnt && (ba.count == 0ULL);
                if (a_null != b_null) {
                    return nulls_first ? a_null : !a_null;
                }
                if (!a_null) {
                    if (is_cnt) {
                        cmp = (aa.count < ba.count) ? -1 : ((aa.count > ba.count) ? 1 : 0);
                    } else if (k == TQEX_GROUPED_AGGREGATE_KIND_SUM) {
                        cmp = (aa.sum < ba.sum) ? -1 : ((aa.sum > ba.sum) ? 1 : 0);
                    } else if (k == TQEX_GROUPED_AGGREGATE_KIND_AVG) {
                        const double da = static_cast<double>(aa.sum) / static_cast<double>(aa.count);
                        const double db = static_cast<double>(ba.sum) / static_cast<double>(ba.count);
                        cmp = (da < db) ? -1 : ((da > db) ? 1 : 0);
                    } else if (k == TQEX_GROUPED_AGGREGATE_KIND_MIN) {
                        cmp = (aa.min_v < ba.min_v) ? -1 : ((aa.min_v > ba.min_v) ? 1 : 0);
                    } else if (k == TQEX_GROUPED_AGGREGATE_KIND_MAX) {
                        cmp = (aa.max_v < ba.max_v) ? -1 : ((aa.max_v > ba.max_v) ? 1 : 0);
                    }
                }
            }
            if (cmp != 0) return desc ? (cmp > 0) : (cmp < 0);
        }
        // Deterministic tie-breaker across all keys
        for (size_t k = 0u; k < nkeys; ++k) {
            const bool an = (((a.key.valid_mask >> k) & 1u) == 0u);
            const bool bn = (((b.key.valid_mask >> k) & 1u) == 0u);
            if (an != bn) return !an;
            if (!an) {
                if (((str_mask >> k) & 1u) != 0u) {
                    const int c = CompareBytesLex(
                        reinterpret_cast<const uint8_t *>(a.key.svals[k].data()),
                        static_cast<uint32_t>(a.key.svals[k].size()),
                        reinterpret_cast<const uint8_t *>(b.key.svals[k].data()),
                        static_cast<uint32_t>(b.key.svals[k].size()));
                    if (c != 0) return c < 0;
                } else if (a.key.ivals[k] != b.key.ivals[k]) {
                    return a.key.ivals[k] < b.key.ivals[k];
                }
            }
        }
        return false;
    };

    const size_t limit = has_limit ? static_cast<size_t>(plan.grouped_limit) : rows.size();
    const size_t window_end = std::min<size_t>(rows.size(), offset + limit);
    if (!plan.grouped_order_sources.empty() && !rows.empty()) {
        if (window_end > 0u && window_end < rows.size()) {
            std::partial_sort(rows.begin(), rows.begin() + window_end, rows.end(), cmp_rows);
        } else if (window_end == rows.size()) {
            std::sort(rows.begin(), rows.end(), cmp_rows);
        }
    }

    const size_t emit_begin = std::min<size_t>(offset, rows.size());
    const size_t emit_count = (window_end > emit_begin) ? (window_end - emit_begin) : 0u;

    auto make_cell = [&](const Shape2ResultRow &rr, idx_t out_col) -> Value {
        const idx_t src = plan.grouped_output_sources[out_col];
        if (src < nkeys) {
            if (((rr.key.valid_mask >> src) & 1u) == 0u) {
                return Value(plan.types[out_col]);
            }
            if (((str_mask >> src) & 1u) != 0u) {
                return Value(rr.key.svals[src]);
            }
            return MakeTypedFixedValue(plan.types[out_col], rr.key.ivals[src]);
        }
        const idx_t ai = src - agg_off;
        const int32_t k = info.agg_kinds[ai];
        const UngroupedAggAccum &acc = rr.pay.aggs[ai];
        if (k == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
            k == TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE) {
            return Value::BIGINT(static_cast<int64_t>(acc.count));
        }
        if (acc.count == 0ULL) return Value(info.agg_result_types[ai]);
        if (k == TQEX_GROUPED_AGGREGATE_KIND_SUM) {
            if (info.agg_result_types[ai].id() == LogicalTypeId::BIGINT) {
                return Value::BIGINT(static_cast<int64_t>(acc.sum));
            }
            hugeint_t h;
            h.lower = static_cast<uint64_t>(acc.sum);
            h.upper = static_cast<int64_t>(acc.sum >> 64);
            return Value::HUGEINT(h);
        }
        if (k == TQEX_GROUPED_AGGREGATE_KIND_AVG) {
            return Value::DOUBLE(static_cast<double>(acc.sum) / static_cast<double>(acc.count));
        }
        if (k == TQEX_GROUPED_AGGREGATE_KIND_MIN) {
            return MakeTypedFixedValue(info.agg_result_types[ai], acc.min_v);
        }
        return MakeTypedFixedValue(info.agg_result_types[ai], acc.max_v);
    };

    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_grouped_agg");
    }

    if (emit_count <= static_cast<size_t>(STANDARD_VECTOR_SIZE)) {
        chunk.SetCardinality(emit_count);
        for (size_t r = 0u; r < emit_count; ++r) {
            const Shape2ResultRow &rr = rows[emit_begin + r];
            for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
                chunk.SetValue(c, r, make_cell(rr, c));
            }
        }
        out_res = SourceResultType::FINISHED;
        return true;
    }

    state.stage_output_columns.assign(chunk.ColumnCount(), vector<Value>());
    for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
        state.stage_output_columns[c].reserve(emit_count);
        for (size_t r = 0u; r < emit_count; ++r) {
            state.stage_output_columns[c].push_back(make_cell(rows[emit_begin + r], c));
        }
    }
    state.stage_materialized = true;
    state.stage_output_offset = 0u;
    const idx_t cnt = std::min<idx_t>(STANDARD_VECTOR_SIZE, emit_count);
    chunk.SetCardinality(cnt);
    for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
        for (idx_t r = 0u; r < cnt; ++r) {
            chunk.SetValue(c, r, state.stage_output_columns[c][r]);
        }
    }
    state.stage_output_offset = cnt;
    out_res = (state.stage_output_offset >= emit_count) ? SourceResultType::FINISHED
                                                        : SourceResultType::HAVE_MORE_OUTPUT;
    return true;
}

// ============================================================================
// Shape 3: Selective / Point-Equality FILTERED_SCAN (with RLE/CONST/DICT Fast Path)
// ============================================================================

static bool IsShape3FilteredEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                                     const NativePlan &plan, bool gpu_ready,
                                     CpuPlanPruneHandoff &handoff) {
    if (plan.kind != NativePlanKind::FILTERED_SCAN || !plan.scan ||
        !plan.scan->projection_ids.empty() || !plan.string_filters.empty() ||
        !plan.string_transforms.empty() || plan.string_case ||
        !plan.expression_instructions.empty() || plan.filtered_output_sources.empty() ||
        plan.filtered_output_sources.size() != plan.types.size()) {
        return false;
    }
    const NativeScanSpec &scan = *plan.scan;
    for (size_t c = 0u; c < plan.filtered_output_sources.size(); ++c) {
        const idx_t src = plan.filtered_output_sources[c];
        if (src >= scan.column_ids.size() || src >= scan.output_types.size() ||
            scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != plan.types[c]) {
            return false;
        }
    }
    GpuFiltTopNPredSet pset;
    if (!GpuFiltTopNExtractAllPredicates(plan, false, 8u, pset)) return false;
    if (pset.fixed_preds.empty()) return false;

    // Require at least one equality/IN predicate (point lookup / selective filter)
    bool has_eq_or_in = false;
    std::vector<uint32_t> cols;
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        if (pset.fixed_preds[i].op == tqex_gpu_store::RP_EQ ||
            pset.fixed_preds[i].op == tqex_gpu_store::RP_IN) {
            has_eq_or_in = true;
        }
        cols.push_back(static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex()));
    }
    if (!has_eq_or_in) return false;

    const uint64_t total_col_comp = SumUniqueColCompressedBytes(tz, cols);
    if (!gpu_ready && total_col_comp <= kSmallUngroupedCompCap) {
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = false;
        return true;
    }

    RowGroupPruneResult pr;
    if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) return false;
    if (pr.surviving.empty()) {
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }
    if (pr.pruned_rgs == 0u) {
        if (gpu_ready && total_col_comp > kWarmCompCap) return false;
        if (!gpu_ready && total_col_comp > kRleUngroupedCompCap) return false;
    }

    const uint64_t stop_comp = gpu_ready ? kWarmCompCap : kRleUngroupedCompCap;
    const uint64_t stop_inner =
        gpu_ready ? kWarmInnerCap : std::numeric_limits<uint64_t>::max();
    uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
    bool exceeded = false;
    ComputeSurvivingColWork(tz, cols, pr.surviving, stop_comp, stop_inner, comp_bytes, inner_bytes,
                            rle_cnt, tot_chunks, exceeded);
    if (exceeded) return false;
    if (!gpu_ready) {
        const bool rle_dom = (tot_chunks > 0ULL && rle_cnt * 2ULL >= tot_chunks);
        const bool ok = (comp_bytes <= kSmallUngroupedCompCap) ||
                        (rle_dom && comp_bytes <= kRleUngroupedCompCap) ||
                        (pr.pruned_rgs > 0u && pr.surviving_rows <= kPrunedMaxRows &&
                         comp_bytes <= kPrunedGroupedCompCap);
        if (!ok) return false;
    }
    handoff.has_pred_set = true;
    handoff.pred_set = std::move(pset);
    handoff.has_prune = true;
    handoff.prune_result = std::move(pr);
    return true;
}

// Value-first blocked SIMD scan for TZDB_INNER_RLE equality predicates: scans ONLY `rv`
// across 256-run blocks and lazily sums `rl` only when a matching run is actually found.
template <typename T, typename RowIdT>
static inline void FilterRleEqValueFirst(const uint8_t *rv, const uint8_t *rl, uint32_t num_runs,
                                         int64_t target_i64, RowIdT base_row,
                                         std::vector<RowIdT> &rids_out) {
    if (target_i64 < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
        target_i64 > static_cast<int64_t>(std::numeric_limits<T>::max())) {
        return;
    }
    const T target = static_cast<T>(target_i64);
    uint32_t rl_pos = 0u;
    uint32_t row_off = 0u;
    static constexpr uint32_t kBlk = 256u;
    for (uint32_t blk = 0u; blk < num_runs; blk += kBlk) {
        const uint32_t end = (blk + kBlk < num_runs) ? (blk + kBlk) : num_runs;
        uint32_t any_hit = 0u;
        for (uint32_t r = blk; r < end; ++r) {
            T v = 0;
            std::memcpy(&v, rv + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            any_hit |= static_cast<uint32_t>(v == target);
        }
        if (any_hit == 0u) continue;
        for (uint32_t r = blk; r < end; ++r) {
            T v = 0;
            std::memcpy(&v, rv + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            if (v != target) continue;
            while (rl_pos < r) {
                uint32_t skip_len = 0u;
                std::memcpy(&skip_len, rl + static_cast<size_t>(rl_pos) * 4u, 4u);
                row_off += skip_len;
                ++rl_pos;
            }
            uint32_t rlen = 0u;
            std::memcpy(&rlen, rl + static_cast<size_t>(r) * 4u, 4u);
            rl_pos = r + 1u;
            if (rlen > 0u) {
                const size_t old_sz = rids_out.size();
                const size_t new_sz = old_sz + rlen;
                if (new_sz > rids_out.capacity()) {
                    rids_out.reserve(std::max<size_t>(
                        rids_out.capacity() * 2u, std::max<size_t>(1024u, new_sz)));
                }
                rids_out.resize(new_sz);
                RowIdT *dst = rids_out.data() + old_sz;
                const RowIdT start_id = base_row + static_cast<RowIdT>(row_off);
                for (uint32_t k = 0u; k < rlen; ++k) {
                    dst[k] = start_id + static_cast<RowIdT>(k);
                }
                row_off += rlen;
            }
        }
    }
}

template <typename RowIdT>
static bool TryFilterSingleColCompressedImpl(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                             const uint8_t *inner, uint32_t inner_len,
                                             const GpuFiltTopNPredItem &pred, RowIdT base_row,
                                             std::vector<RowIdT> &rids_out) {
    if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u) {
        if (pred.op == kCpuPredIsNull) {
            rids_out.reserve(rids_out.size() + cd.row_count);
            for (uint32_t r = 0u; r < cd.row_count; ++r) {
                rids_out.push_back(base_row + static_cast<RowIdT>(r));
            }
        }
        return true;
    }
    if (cd.validity_mode != TZDB_VAL_ALL_VALID) return false;
    if (cd.inner_codec == TZDB_INNER_CONSTANT) {
        const uint32_t need = (sc.type_width == 16u) ? 16u : 8u;
        if (!inner || inner_len < need) return false;
        const int64_t v = ReadFixedElemAsI64(inner, sc.logical_type);
        if (EvalFixedPred(pred.op, pred.in_count, pred.vals, true, v)) {
            rids_out.reserve(rids_out.size() + cd.row_count);
            for (uint32_t r = 0u; r < cd.row_count; ++r) {
                rids_out.push_back(base_row + static_cast<RowIdT>(r));
            }
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_RLE) {
        if (!inner || inner_len < sizeof(TzdbInnerRleHeader)) return false;
        TzdbInnerRleHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t vp = tzdb_align_up_u32(hdr.num_runs * hdr.elem_bytes, 4u);
        const uint64_t need = static_cast<uint64_t>(sizeof(hdr)) + vp +
                              static_cast<uint64_t>(hdr.num_runs) * 4ULL;
        if (hdr.elem_bytes != sc.type_width || need > inner_len) return false;
        const uint8_t *rv = inner + sizeof(hdr);
        const uint8_t *rl = rv + vp;
        if (pred.op == tqex_gpu_store::RP_EQ) {
            const int64_t target = pred.vals[0];
            bool dispatched = true;
            switch (sc.logical_type) {
            case TZDB_TYPE_BOOL:
            case TZDB_TYPE_UINT8:
                FilterRleEqValueFirst<uint8_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                       rids_out);
                break;
            case TZDB_TYPE_INT8:
                FilterRleEqValueFirst<int8_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                      rids_out);
                break;
            case TZDB_TYPE_INT16:
                FilterRleEqValueFirst<int16_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                       rids_out);
                break;
            case TZDB_TYPE_UINT16:
                FilterRleEqValueFirst<uint16_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                        rids_out);
                break;
            case TZDB_TYPE_INT32:
            case TZDB_TYPE_DATE:
                FilterRleEqValueFirst<int32_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                       rids_out);
                break;
            case TZDB_TYPE_UINT32:
                FilterRleEqValueFirst<uint32_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                        rids_out);
                break;
            case TZDB_TYPE_INT64:
            case TZDB_TYPE_TIMESTAMP:
            case TZDB_TYPE_TIMESTAMP_S:
            case TZDB_TYPE_TIMESTAMP_MS:
            case TZDB_TYPE_TIMESTAMP_NS:
                FilterRleEqValueFirst<int64_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                       rids_out);
                break;
            default:
                dispatched = false;
                break;
            }
            if (dispatched) return true;
        }
        uint32_t row_off = 0u;
        for (uint32_t r = 0u; r < hdr.num_runs; ++r) {
            const uint32_t rlen = tzdb_read_u32_le(rl + static_cast<size_t>(r) * 4u);
            const int64_t v = ReadFixedElemAsI64(rv + static_cast<size_t>(r) * hdr.elem_bytes,
                                                 sc.logical_type);
            if (EvalFixedPred(pred.op, pred.in_count, pred.vals, true, v)) {
                for (uint32_t k = 0u; k < rlen; ++k) {
                    rids_out.push_back(base_row + static_cast<RowIdT>(row_off + k));
                }
            }
            row_off += rlen;
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_RAW_FIXED && pred.op == tqex_gpu_store::RP_EQ && inner &&
        inner_len >= sizeof(TzdbInnerRawFixedHeader)) {
        TzdbInnerRawFixedHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint64_t need =
            static_cast<uint64_t>(sizeof(hdr)) + static_cast<uint64_t>(n) * hdr.elem_bytes;
        if (hdr.num_rows == n && hdr.elem_bytes == sc.type_width && need <= inner_len) {
            const uint8_t *raw = inner + sizeof(hdr);
            const int64_t target = pred.vals[0];
            auto scan_raw = [&](uint32_t eb) -> bool {
                if (eb == 8u && (sc.logical_type == TZDB_TYPE_INT64 ||
                                 sc.logical_type == TZDB_TYPE_TIMESTAMP ||
                                 sc.logical_type == TZDB_TYPE_TIMESTAMP_S ||
                                 sc.logical_type == TZDB_TYPE_TIMESTAMP_MS ||
                                 sc.logical_type == TZDB_TYPE_TIMESTAMP_NS)) {
                    for (uint32_t r = 0u; r < n; ++r) {
                        int64_t v = 0LL;
                        std::memcpy(&v, raw + static_cast<size_t>(r) * 8u, 8u);
                        if (v == target) rids_out.push_back(base_row + static_cast<RowIdT>(r));
                    }
                    return true;
                }
                if (eb == 4u && (sc.logical_type == TZDB_TYPE_INT32 ||
                                 sc.logical_type == TZDB_TYPE_DATE)) {
                    if (target < std::numeric_limits<int32_t>::min() ||
                        target > std::numeric_limits<int32_t>::max()) {
                        return true;
                    }
                    const int32_t tv = static_cast<int32_t>(target);
                    for (uint32_t r = 0u; r < n; ++r) {
                        int32_t v = 0;
                        std::memcpy(&v, raw + static_cast<size_t>(r) * 4u, 4u);
                        if (v == tv) rids_out.push_back(base_row + static_cast<RowIdT>(r));
                    }
                    return true;
                }
                if (eb == 2u && sc.logical_type == TZDB_TYPE_INT16) {
                    if (target < std::numeric_limits<int16_t>::min() ||
                        target > std::numeric_limits<int16_t>::max()) {
                        return true;
                    }
                    const int16_t tv = static_cast<int16_t>(target);
                    for (uint32_t r = 0u; r < n; ++r) {
                        int16_t v = 0;
                        std::memcpy(&v, raw + static_cast<size_t>(r) * 2u, 2u);
                        if (v == tv) rids_out.push_back(base_row + static_cast<RowIdT>(r));
                    }
                    return true;
                }
                if (eb == 1u && (sc.logical_type == TZDB_TYPE_UINT8 ||
                                 sc.logical_type == TZDB_TYPE_BOOL)) {
                    if (target < 0LL || target > 255LL) return true;
                    const uint8_t tv = static_cast<uint8_t>(target);
                    for (uint32_t r = 0u; r < n; ++r) {
                        if (raw[r] == tv) rids_out.push_back(base_row + static_cast<RowIdT>(r));
                    }
                    return true;
                }
                return false;
            };
            if (scan_raw(hdr.elem_bytes)) return true;
        }
    }
    if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT && pred.op == tqex_gpu_store::RP_EQ && inner &&
        inner_len >= sizeof(TzdbInnerByteSplitHeader)) {
        TzdbInnerByteSplitHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint64_t pbytes = static_cast<uint64_t>(hdr.active_bytes) * n;
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) == 0u && hdr.num_rows == n &&
            hdr.elem_bytes == sc.type_width && hdr.elem_bytes <= 8u && hdr.active_bytes > 0u &&
            hdr.active_bytes <= hdr.elem_bytes && sizeof(hdr) + pbytes <= inner_len) {
            const uint64_t scale_factor =
                ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL)
                    ? hdr.scale_factor
                    : 1ULL;
            uint8_t base_raw[8];
            std::memcpy(base_raw, &hdr.base_val, 8u);
            const int64_t base_v = ReadFixedElemAsI64(base_raw, sc.logical_type);
            if (pred.vals[0] < base_v) {
                return true; // Guaranteed 0 matches since unsigned delta >= 0.
            }
            const uint64_t diff_u =
                static_cast<uint64_t>(pred.vals[0]) - static_cast<uint64_t>(base_v);
            if (scale_factor > 1ULL && (diff_u % scale_factor) != 0ULL) {
                return true;
            }
            const uint64_t want_delta = (scale_factor > 1ULL) ? (diff_u / scale_factor) : diff_u;
            if (hdr.active_bytes < 8u && (want_delta >> (hdr.active_bytes * 8u)) != 0ULL) {
                return true;
            }
            uint8_t tb[8];
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                tb[b] = static_cast<uint8_t>((want_delta >> (b * 8u)) & 0xFFu);
            }
            const uint8_t *planes = inner + sizeof(hdr);
            const uint8_t *p0 = planes;
            const uint8_t t0 = tb[0];
            for (uint32_t r = 0u; r < n; ++r) {
                if (p0[r] != t0) continue;
                bool match = true;
                for (uint32_t b = 1u; b < hdr.active_bytes; ++b) {
                    if (planes[static_cast<size_t>(b) * n + r] != tb[b]) {
                        match = false;
                        break;
                    }
                }
                if (match) rids_out.push_back(base_row + static_cast<RowIdT>(r));
            }
            return true;
        }
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT && inner &&
        inner_len >= sizeof(TzdbInnerDictBsHeader)) {
        TzdbInnerDictBsHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t dbytes = tzdb_align_up_u32(hdr.num_dict * hdr.elem_bytes, 8u);
        if (hdr.elem_bytes != sc.type_width ||
            sizeof(hdr) + dbytes + static_cast<uint64_t>(hdr.code_bytes) * hdr.num_rows > inner_len) {
            return false;
        }
        const uint8_t *dvals = inner + sizeof(hdr);
        uint32_t match_cnt = 0u;
        uint32_t match_code = 0u;
        for (uint32_t d = 0u; d < hdr.num_dict; ++d) {
            const int64_t v = ReadFixedElemAsI64(dvals + static_cast<size_t>(d) * hdr.elem_bytes,
                                                 sc.logical_type);
            if (EvalFixedPred(pred.op, pred.in_count, pred.vals, true, v)) {
                match_code = d;
                ++match_cnt;
                if (match_cnt > 1u) break;
            }
        }
        if (match_cnt == 0u) return true; // Entire RG skipped in O(num_dict)!
        if (match_cnt == 1u && hdr.num_rows == cd.row_count) {
            const uint32_t n = cd.row_count;
            const uint8_t *cp = dvals + dbytes;
            if (hdr.code_bytes == 1u && match_code < 256u) {
                const uint8_t mc = static_cast<uint8_t>(match_code);
                for (uint32_t r = 0u; r < n; ++r) {
                    if (cp[r] == mc) rids_out.push_back(base_row + static_cast<RowIdT>(r));
                }
                return true;
            }
            if (hdr.code_bytes == 2u && match_code < 65536u) {
                const uint8_t lo = static_cast<uint8_t>(match_code & 0xFFu);
                const uint8_t hi = static_cast<uint8_t>((match_code >> 8u) & 0xFFu);
                const uint8_t *cp1 = cp + n;
                for (uint32_t r = 0u; r < n; ++r) {
                    if (cp[r] == lo && cp1[r] == hi) {
                        rids_out.push_back(base_row + static_cast<RowIdT>(r));
                    }
                }
                return true;
            }
        }
    }
    return false;
}

static bool TryFilterSingleColCompressed(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                         const uint8_t *inner, uint32_t inner_len,
                                         const GpuFiltTopNPredItem &pred,
                                         std::vector<uint64_t> &rids_out) {
    return TryFilterSingleColCompressedImpl<uint64_t>(cd, sc, inner, inner_len, pred, cd.row_start,
                                                      rids_out);
}

static bool TryFilterSingleColCompressedLocal(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                              const uint8_t *inner, uint32_t inner_len,
                                              const GpuFiltTopNPredItem &pred,
                                              std::vector<uint32_t> &rids_out) {
    return TryFilterSingleColCompressedImpl<uint32_t>(cd, sc, inner, inner_len, pred, 0u, rids_out);
}

static bool ExecuteShape3Filtered(ExecutionContext &context, DuckTableEntry &dt,
                                  const TzdbTableHandle &tz, const NativePlan &plan,
                                  DataChunk &chunk, exec_detail::TqexExecutionSourceState &state,
                                  SourceResultType &out_res, CpuPlanPruneHandoff *handoff) {
    if (state.stage_materialized) {
        const size_t total =
            state.stage_output_columns.empty() ? 0u : state.stage_output_columns[0].size();
        if (state.stage_output_offset >= total) {
            chunk.SetCardinality(0);
            out_res = SourceResultType::FINISHED;
            return true;
        }
        const idx_t cnt =
            std::min<idx_t>(STANDARD_VECTOR_SIZE, total - state.stage_output_offset);
        chunk.SetCardinality(cnt);
        for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
            for (idx_t r = 0u; r < cnt; ++r) {
                chunk.SetValue(c, r,
                               state.stage_output_columns[c][state.stage_output_offset + r]);
            }
        }
        state.stage_output_offset += cnt;
        out_res = (state.stage_output_offset >= total) ? SourceResultType::FINISHED
                                                       : SourceResultType::HAVE_MORE_OUTPUT;
        return true;
    }

    const NativeScanSpec &scan = *plan.scan;
    GpuFiltTopNPredSet pset;
    if (handoff && handoff->has_pred_set) {
        pset = std::move(handoff->pred_set);
    } else if (!GpuFiltTopNExtractAllPredicates(plan, false, 8u, pset)) {
        return false;
    }
    if (pset.fixed_preds.empty()) {
        return false;
    }
    RowGroupPruneResult pr;
    if (handoff && handoff->has_prune) {
        pr = std::move(handoff->prune_result);
    } else if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) {
        return false;
    }
    if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));

    if (pr.surviving.empty()) {
        chunk.SetCardinality(0);
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
        if (state.hook_state_ref) {
            state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_point_select");
        }
        out_res = SourceResultType::FINISHED;
        return true;
    }

    std::vector<uint32_t> rg_ids;
    rg_ids.reserve(pr.surviving.size());
    for (size_t i = 0u; i < pr.surviving.size(); ++i) rg_ids.push_back(pr.surviving[i].rg_idx);

    std::vector<uint32_t> pred_cids(pset.fixed_preds.size(), 0u);
    std::vector<uint32_t> uniq_cols;
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        pred_cids[i] = static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex());
        uniq_cols.push_back(pred_cids[i]);
    }
    std::sort(uniq_cols.begin(), uniq_cols.end());
    uniq_cols.erase(std::unique(uniq_cols.begin(), uniq_cols.end()), uniq_cols.end());

    std::unordered_map<uint32_t, std::vector<std::shared_ptr<const std::vector<uint8_t>>>> col_inners;
    std::string err;
    for (size_t i = 0u; i < uniq_cols.size(); ++i) {
        if (!LoadInnerChunksBatch(tz, uniq_cols[i], rg_ids, col_inners[uniq_cols[i]], err)) {
            return false;
        }
    }

    const size_t nrg = rg_ids.size();
    std::vector<std::vector<uint64_t>> rg_rids(nrg);
    std::atomic<bool> failed(false);

    TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
        if (failed.load(std::memory_order_acquire)) return;
        const uint32_t rg = rg_ids[ri];
        const uint32_t nrows = tz.row_count(rg);
        if (nrows == 0u) return;

        if (pset.fixed_preds.size() == 1u) {
            const uint32_t pc = pred_cids[0];
            const TzdbChunkDesc &cd = tz.chunk(pc, rg);
            const TzdbColSchema &sc = tz.col_schema(pc);
            const auto &inptr = col_inners[pc][ri];
            if (TryFilterSingleColCompressed(cd, sc, inptr ? inptr->data() : nullptr,
                                             inptr ? static_cast<uint32_t>(inptr->size()) : 0u,
                                             pset.fixed_preds[0], rg_rids[ri])) {
                return;
            }
        }

        std::vector<uint32_t> active;
        for (size_t p = 0u; p < pset.fixed_preds.size(); ++p) {
            const uint32_t pc = pred_cids[p];
            std::vector<int64_t> pv;
            std::vector<uint64_t> pvb;
            bool av = false, an = false;
            std::string lerr;
            if (!DecodeFixedRgInnerToI64(tz, pc, rg, col_inners[pc][ri], pv, pvb, av, an, lerr)) {
                failed.store(true, std::memory_order_release);
                return;
            }
            const GpuFiltTopNPredItem &pi = pset.fixed_preds[p];
            if (p == 0u) {
                for (uint32_t r = 0u; r < nrows; ++r) {
                    const bool ok = !an && (av || BitValid(pvb.data(), r));
                    if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok, ok ? pv[r] : 0LL)) {
                        active.push_back(r);
                    }
                }
            } else {
                size_t w = 0u;
                for (size_t j = 0u; j < active.size(); ++j) {
                    const uint32_t r = active[j];
                    const bool ok = !an && (av || BitValid(pvb.data(), r));
                    if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok, ok ? pv[r] : 0LL)) {
                        active[w++] = r;
                    }
                }
                active.resize(w);
            }
            if (active.empty()) return;
        }
        const uint64_t base = tz.row_start(rg);
        rg_rids[ri].reserve(active.size());
        for (size_t j = 0u; j < active.size(); ++j) rg_rids[ri].push_back(base + active[j]);
    });
    if (failed.load(std::memory_order_acquire)) return false;

    std::vector<uint64_t> all_rids;
    for (size_t ri = 0u; ri < nrg; ++ri) {
        all_rids.insert(all_rids.end(), rg_rids[ri].begin(), rg_rids[ri].end());
    }

    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_point_select");
    }

    if (all_rids.empty()) {
        chunk.SetCardinality(0);
        out_res = SourceResultType::FINISHED;
        return true;
    }

    // Fast direct emission when all outputs equal a single RP_EQ predicate column
    bool all_eq_const = (pset.fixed_preds.size() == 1u &&
                         pset.fixed_preds[0].op == tqex_gpu_store::RP_EQ);
    if (all_eq_const) {
        for (size_t c = 0u; c < plan.filtered_output_sources.size(); ++c) {
            if (plan.filtered_output_sources[c] != pset.fixed_preds[0].scan_slot) {
                all_eq_const = false;
                break;
            }
        }
    }
    if (all_eq_const && all_rids.size() <= static_cast<size_t>(STANDARD_VECTOR_SIZE)) {
        chunk.SetCardinality(all_rids.size());
        for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
            const Value v = MakeTypedFixedValue(plan.types[c], pset.fixed_preds[0].vals[0]);
            for (idx_t r = 0u; r < all_rids.size(); ++r) chunk.SetValue(c, r, v);
        }
        out_res = SourceResultType::FINISHED;
        return true;
    }

    std::vector<uint32_t> out_cids;
    out_cids.reserve(plan.filtered_output_sources.size());
    for (size_t c = 0u; c < plan.filtered_output_sources.size(); ++c) {
        out_cids.push_back(static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[plan.filtered_output_sources[c]])
                .GetPrimaryIndex()));
    }

    if (all_rids.size() <= static_cast<size_t>(STANDARD_VECTOR_SIZE)) {
        if (!TqexFetchTzdbRowsFast(context.client, tz, all_rids, out_cids, plan.types, chunk, err)) {
            return false;
        }
        out_res = SourceResultType::FINISHED;
        return true;
    }

    // Paginate > STANDARD_VECTOR_SIZE rows cleanly
    state.stage_output_columns.assign(chunk.ColumnCount(), vector<Value>());
    for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
        state.stage_output_columns[c].reserve(all_rids.size());
    }
    for (size_t pos = 0u; pos < all_rids.size(); pos += STANDARD_VECTOR_SIZE) {
        const size_t n = std::min<size_t>(STANDARD_VECTOR_SIZE, all_rids.size() - pos);
        std::vector<uint64_t> slice(all_rids.begin() + pos, all_rids.begin() + pos + n);
        DataChunk tmp;
        tmp.Initialize(context.client, plan.types);
        if (!TqexFetchTzdbRowsFast(context.client, tz, slice, out_cids, plan.types, tmp, err)) {
            return false;
        }
        for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
            for (idx_t r = 0u; r < tmp.size(); ++r) {
                state.stage_output_columns[c].push_back(tmp.GetValue(c, r));
            }
        }
    }
    state.stage_materialized = true;
    state.stage_output_offset = 0u;
    const idx_t cnt = std::min<idx_t>(STANDARD_VECTOR_SIZE, all_rids.size());
    chunk.SetCardinality(cnt);
    for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
        for (idx_t r = 0u; r < cnt; ++r) {
            chunk.SetValue(c, r, state.stage_output_columns[c][r]);
        }
    }
    state.stage_output_offset = cnt;
    out_res = (state.stage_output_offset >= all_rids.size()) ? SourceResultType::FINISHED
                                                             : SourceResultType::HAVE_MORE_OUTPUT;
    return true;
}

// ============================================================================
// Shape 4 & 5: ZoneMap Fixed-Key Top-K & Sorted-Dictionary VARCHAR Top-K
// ============================================================================

static bool ValidateOrderedOutputCols(DuckTableEntry &dt, const NativePlan &plan,
                                      std::vector<uint32_t> &out_cids) {
    out_cids.clear();
    if (plan.ordered_late_materialized) {
        if (!plan.ordered_fetch_scan || !plan.ordered_fetch_scan->bind_data ||
            plan.ordered_fetch_output_sources.size() != plan.types.size()) {
            return false;
        }
        auto &ftbl = plan.ordered_fetch_scan->bind_data->Cast<TableScanBindData>().table;
        if (!ftbl.IsDuckTable() || &ftbl.Cast<DuckTableEntry>().GetStorage() != &dt.GetStorage()) {
            return false;
        }
        out_cids.reserve(plan.ordered_fetch_output_sources.size());
        for (size_t c = 0u; c < plan.ordered_fetch_output_sources.size(); ++c) {
            const idx_t src = plan.ordered_fetch_output_sources[c];
            if (src >= plan.ordered_fetch_scan->column_ids.size() ||
                src >= plan.ordered_fetch_scan->output_types.size() ||
                plan.ordered_fetch_scan->column_ids[src].IsVirtualColumn() ||
                plan.ordered_fetch_scan->output_types[src] != plan.types[c]) {
                return false;
            }
            out_cids.push_back(static_cast<uint32_t>(
                ResolveLateFetchStorageIndex(dt, plan.ordered_fetch_scan->column_ids[src])
                    .GetPrimaryIndex()));
        }
        return true;
    }
    const NativeScanSpec &scan = *plan.scan;
    if (plan.ordered_output_sources.size() != plan.types.size()) return false;
    out_cids.reserve(plan.ordered_output_sources.size());
    for (size_t c = 0u; c < plan.ordered_output_sources.size(); ++c) {
        const idx_t src = plan.ordered_output_sources[c];
        if (src >= scan.column_ids.size() || src >= scan.output_types.size() ||
            scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != plan.types[c]) {
            return false;
        }
        out_cids.push_back(static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[src]).GetPrimaryIndex()));
    }
    return true;
}

static bool IsShape4FixedTopKEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                                      const NativePlan &plan, bool gpu_ready,
                                      CpuPlanPruneHandoff &handoff) {
    if (plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN || !plan.scan ||
        !plan.scan->projection_ids.empty() || plan.ordered_limit <= 0 ||
        plan.ordered_offset < 0 || plan.ordered_limit > 1024 ||
        plan.ordered_offset > 1024 - plan.ordered_limit ||
        plan.ordered_sort_keys.empty() || plan.ordered_sort_keys.size() > 2u ||
        !plan.string_transforms.empty() || plan.string_case ||
        !plan.expression_instructions.empty()) {
        return false;
    }
    const NativeScanSpec &scan = *plan.scan;
    for (size_t k = 0u; k < plan.ordered_sort_keys.size(); ++k) {
        const NativeOrderedSortKeySpec &ks = plan.ordered_sort_keys[k];
        if ((ks.order_type != 0 && ks.order_type != 1) ||
            (ks.null_order != 0 && ks.null_order != 1) ||
            ks.source_index >= scan.output_types.size() ||
            ks.source_index >= scan.column_ids.size() ||
            scan.column_ids[ks.source_index].IsVirtualColumn() ||
            scan.output_types[ks.source_index] != ks.type) {
            return false;
        }
        const bool is_str = (ks.type.id() == LogicalTypeId::VARCHAR &&
                             StringType::GetCollation(ks.type).empty());
        if (k == 0u) {
            if (!IsCpuSupportedFixedType(ks.type)) return false;
        } else {
            if (!is_str && !IsCpuSupportedFixedType(ks.type)) return false;
        }
    }
    std::vector<uint32_t> out_cids;
    if (!ValidateOrderedOutputCols(dt, plan, out_cids)) return false;

    GpuFiltTopNPredSet pset;
    if (!GpuFiltTopNExtractAllPredicates(plan, true, 4u, pset)) return false;

    const uint32_t k0_cidx = static_cast<uint32_t>(
        ResolveLateFetchStorageIndex(dt, scan.column_ids[plan.ordered_sort_keys[0].source_index])
            .GetPrimaryIndex());
    const bool desc0 = (plan.ordered_sort_keys[0].order_type != 0);
    const bool nf0 = (plan.ordered_sort_keys[0].null_order != 0);
    const bool has_filters =
        !pset.fixed_preds.empty() || pset.has_like || pset.has_nonempty_str;

    if (gpu_ready) {
        std::vector<uint32_t> key_cols;
        key_cols.push_back(k0_cidx);
        if (plan.ordered_sort_keys.size() == 2u) {
            key_cols.push_back(static_cast<uint32_t>(
                ResolveLateFetchStorageIndex(
                    dt, scan.column_ids[plan.ordered_sort_keys[1].source_index])
                    .GetPrimaryIndex()));
        }
        if (!has_filters) {
            const uint64_t total_key_comp = SumUniqueColCompressedBytes(tz, key_cols);
            if (total_key_comp <= kWarmCompCap) {
                uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
                bool exceeded_inner = false;
                ComputeAllRgsWork(tz, key_cols, kWarmInnerCap, inner_bytes, rle_cnt, tot_chunks,
                                  exceeded_inner);
                if (!exceeded_inner) {
                    handoff.has_pred_set = true;
                    handoff.pred_set = std::move(pset);
                    handoff.has_prune = false;
                    return true;
                }
            }
            // Provable single-batch early-termination check for unfiltered clustered Top-K:
            // only stay on CPU when the first <= 16 RGs strictly prune all remaining RGs and
            // fit within the warm sub-millisecond byte caps.
            struct WarmRgBound {
                uint32_t rg_idx;
                uint32_t row_count;
                uint64_t null_cnt;
                int64_t mn;
                int64_t mx;
                bool has_mm;
            };
            const uint32_t nrg = tz.rg_count();
            std::vector<WarmRgBound> bounds;
            bounds.reserve(nrg);
            for (uint32_t rg = 0u; rg < nrg; ++rg) {
                const uint32_t rc = tz.row_count(rg);
                if (rc == 0u) continue;
                const TzdbChunkDesc &cd = tz.chunk(k0_cidx, rg);
                bounds.push_back(WarmRgBound{
                    rg, rc, cd.zone_map.null_count, cd.zone_map.min_i64, cd.zone_map.max_i64,
                    cd.zone_map.has_min_max != 0u && !cd.zone_map.is_floating &&
                        !cd.zone_map.is_unsigned});
            }
            if (bounds.empty()) {
                handoff.has_pred_set = true;
                handoff.pred_set = std::move(pset);
                handoff.has_prune = false;
                return true;
            }
            std::sort(bounds.begin(), bounds.end(),
                      [&](const WarmRgBound &a, const WarmRgBound &b) {
                          if (nf0 && (a.null_cnt > 0ULL) != (b.null_cnt > 0ULL)) {
                              return a.null_cnt > 0ULL;
                          }
                          if (a.has_mm != b.has_mm) return !a.has_mm;
                          if (desc0 ? (a.mx != b.mx) : (a.mn != b.mn)) {
                              return desc0 ? (a.mx > b.mx) : (a.mn < b.mn);
                          }
                          return a.rg_idx < b.rg_idx;
                      });
            const size_t K = static_cast<size_t>(plan.ordered_limit + plan.ordered_offset);
            const size_t w1 = std::min<size_t>(16u, bounds.size());
            bool provably_terminates = (w1 == bounds.size());
            if (!provably_terminates) {
                const WarmRgBound &nxt = bounds[w1];
                uint64_t w1_nulls = 0ULL;
                uint64_t non_null_rows = 0ULL;
                bool prefix_has_mm = true;
                int64_t guar_cutoff = desc0 ? std::numeric_limits<int64_t>::max()
                                            : std::numeric_limits<int64_t>::min();
                for (size_t i = 0u; i < w1; ++i) {
                    w1_nulls += bounds[i].null_cnt;
                    if (nf0 && w1_nulls >= K && nxt.null_cnt == 0ULL) {
                        provably_terminates = true;
                        break;
                    }
                    if (!bounds[i].has_mm) {
                        prefix_has_mm = false;
                    } else if (prefix_has_mm) {
                        const uint64_t nn =
                            (bounds[i].row_count > bounds[i].null_cnt)
                                ? (static_cast<uint64_t>(bounds[i].row_count) - bounds[i].null_cnt)
                                : 0ULL;
                        if (nn > 0ULL) {
                            if (desc0) {
                                if (bounds[i].mn < guar_cutoff) guar_cutoff = bounds[i].mn;
                            } else {
                                if (bounds[i].mx > guar_cutoff) guar_cutoff = bounds[i].mx;
                            }
                            non_null_rows += nn;
                            if (non_null_rows >= K && nxt.has_mm &&
                                (!nf0 || nxt.null_cnt == 0ULL) &&
                                (desc0 ? (nxt.mx < guar_cutoff) : (nxt.mn > guar_cutoff))) {
                                provably_terminates = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (!provably_terminates) return false;
            std::vector<RowGroupInfo> w1_rgs;
            w1_rgs.reserve(w1);
            for (size_t i = 0u; i < w1; ++i) {
                RowGroupInfo ri;
                ri.rg_idx = bounds[i].rg_idx;
                ri.row_count = bounds[i].row_count;
                w1_rgs.push_back(ri);
            }
            uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
            bool exceeded = false;
            ComputeSurvivingColWork(tz, key_cols, w1_rgs, kWarmCompCap, kWarmInnerCap, comp_bytes,
                                    inner_bytes, rle_cnt, tot_chunks, exceeded);
            if (exceeded) return false;
            handoff.has_pred_set = true;
            handoff.pred_set = std::move(pset);
            handoff.has_prune = false;
            return true;
        }

        // Warm filtered Top-K: stay on CPU only if all surviving filter + sort columns fit
        // within the warm sub-millisecond budget.
        std::vector<uint32_t> scan_cols = key_cols;
        for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
            scan_cols.push_back(static_cast<uint32_t>(
                ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                    .GetPrimaryIndex()));
        }
        if (pset.has_nonempty_str) {
            scan_cols.push_back(static_cast<uint32_t>(
                ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.nonempty_str_slot])
                    .GetPrimaryIndex()));
        }
        if (pset.has_like) {
            scan_cols.push_back(static_cast<uint32_t>(
                ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.like_slot])
                    .GetPrimaryIndex()));
        }

        RowGroupPruneResult pr;
        if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) return false;
        if (pr.surviving.empty()) {
            handoff.has_pred_set = true;
            handoff.pred_set = std::move(pset);
            handoff.has_prune = true;
            handoff.prune_result = std::move(pr);
            return true;
        }
        if (pr.pruned_rgs == 0u && SumUniqueColCompressedBytes(tz, scan_cols) > kWarmCompCap) {
            return false;
        }
        uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
        bool exceeded = false;
        ComputeSurvivingColWork(tz, scan_cols, pr.surviving, kWarmCompCap, kWarmInnerCap,
                                comp_bytes, inner_bytes, rle_cnt, tot_chunks, exceeded);
        if (exceeded) return false;
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }

    // Cold-GPU avoidance mode (!gpu_ready): preserve full ZoneMap-guided Top-K coverage.
    RowGroupPruneResult pr;
    if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) return false;
    if (pr.surviving.empty() || pr.surviving_rows <= kPrunedMaxRows) {
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }
    // Unpruned full-table VARCHAR LIKE combined with wide multi-column late materialization
    // is memory-bandwidth bound on CPU and runs much faster on GPU.
    if (pr.surviving_rows > kPrunedMaxRows && pset.has_like && out_cids.size() > 16u) {
        return false;
    }

    // General ZoneMap clustering / early-termination selectivity check on primary sort key:
    struct RgBound {
        int64_t mn;
        int64_t mx;
        bool has_mm;
    };
    std::vector<RgBound> bounds;
    bounds.reserve(pr.surviving.size());
    for (size_t i = 0u; i < pr.surviving.size(); ++i) {
        const TzdbChunkDesc &cd = tz.chunk(k0_cidx, pr.surviving[i].rg_idx);
        bounds.push_back(RgBound{cd.zone_map.min_i64, cd.zone_map.max_i64,
                                 cd.zone_map.has_min_max != 0u && !cd.zone_map.is_floating &&
                                     !cd.zone_map.is_unsigned});
    }
    std::sort(bounds.begin(), bounds.end(), [&](const RgBound &a, const RgBound &b) {
        if (a.has_mm != b.has_mm) return !a.has_mm;
        return desc0 ? (a.mx > b.mx) : (a.mn < b.mn);
    });
    size_t valid_mm = 0u;
    int64_t global_min = std::numeric_limits<int64_t>::max();
    int64_t global_max = std::numeric_limits<int64_t>::min();
    for (size_t i = 0u; i < bounds.size(); ++i) {
        if (!bounds[i].has_mm) continue;
        ++valid_mm;
        if (bounds[i].mn < global_min) global_min = bounds[i].mn;
        if (bounds[i].mx > global_max) global_max = bounds[i].mx;
    }
    if (valid_mm * 10u < bounds.size() * 9u || global_max <= global_min) return false;
    const __int128 span = static_cast<__int128>(global_max) - static_cast<__int128>(global_min);
    const size_t mid = bounds.size() / 2u;
    if (!bounds[mid].has_mm) return false;
    // Span-relative median clustering test: admits clustered/semi-sorted key distributions where
    // early ZoneMap batches prune the vast majority of RGs, while rejecting uniform random keys.
    bool clustered = false;
    if (desc0) {
        const __int128 shift =
            static_cast<__int128>(global_max) - static_cast<__int128>(bounds[mid].mx);
        clustered = (shift * 10 >= span);
    } else {
        const __int128 shift =
            static_cast<__int128>(bounds[mid].mn) - static_cast<__int128>(global_min);
        clustered = (shift * 10 >= span);
    }
    if (!clustered) return false;
    handoff.has_pred_set = true;
    handoff.pred_set = std::move(pset);
    handoff.has_prune = true;
    handoff.prune_result = std::move(pr);
    return true;
}

static bool ExecuteShape4FixedTopK(ExecutionContext &context, DuckTableEntry &dt,
                                   const TzdbTableHandle &tz, const NativePlan &plan,
                                   DataChunk &chunk, exec_detail::TqexExecutionSourceState &state,
                                   CpuPlanPruneHandoff *handoff) {
    const NativeScanSpec &scan = *plan.scan;
    std::vector<uint32_t> out_cids;
    if (!ValidateOrderedOutputCols(dt, plan, out_cids)) return false;

    GpuFiltTopNPredSet pset;
    if (handoff && handoff->has_pred_set) {
        pset = std::move(handoff->pred_set);
    } else if (!GpuFiltTopNExtractAllPredicates(plan, true, 4u, pset)) {
        return false;
    }

    RowGroupPruneResult pr;
    if (handoff && handoff->has_prune) {
        pr = std::move(handoff->prune_result);
    } else if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) {
        return false;
    }
    if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));

    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_zonemap_topk");
    }

    if (pr.surviving.empty()) {
        chunk.SetCardinality(0);
        return true;
    }

    const size_t K = static_cast<size_t>(plan.ordered_limit + plan.ordered_offset);
    const uint32_t k0_cidx = static_cast<uint32_t>(
        ResolveLateFetchStorageIndex(dt, scan.column_ids[plan.ordered_sort_keys[0].source_index])
            .GetPrimaryIndex());
    const bool desc0 = (plan.ordered_sort_keys[0].order_type != 0);
    const bool nf0 = (plan.ordered_sort_keys[0].null_order != 0);

    const bool has_k1 = (plan.ordered_sort_keys.size() == 2u);
    uint32_t k1_cidx = tqex_gpu_store::kNoCol;
    bool k1_is_str = false;
    bool desc1 = false;
    bool nf1 = false;
    if (has_k1) {
        k1_cidx = static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[plan.ordered_sort_keys[1].source_index])
                .GetPrimaryIndex());
        k1_is_str = (plan.ordered_sort_keys[1].type.id() == LogicalTypeId::VARCHAR);
        desc1 = (plan.ordered_sort_keys[1].order_type != 0);
        nf1 = (plan.ordered_sort_keys[1].null_order != 0);
    }

    std::vector<uint32_t> pred_cids(pset.fixed_preds.size(), 0u);
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        pred_cids[i] = static_cast<uint32_t>(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex());
    }
    const uint32_t ne_cidx = pset.has_nonempty_str
                                 ? static_cast<uint32_t>(
                                       ResolveLateFetchStorageIndex(
                                           dt, scan.column_ids[pset.nonempty_str_slot])
                                           .GetPrimaryIndex())
                                 : tqex_gpu_store::kNoCol;
    const uint32_t like_cidx = pset.has_like
                                   ? static_cast<uint32_t>(
                                         ResolveLateFetchStorageIndex(
                                             dt, scan.column_ids[pset.like_slot])
                                             .GetPrimaryIndex())
                                   : tqex_gpu_store::kNoCol;

    struct RgPlan {
        uint32_t rg_idx;
        int64_t mn;
        int64_t mx;
        uint64_t null_cnt;
        bool has_mm;
    };
    std::vector<RgPlan> rgs;
    rgs.reserve(pr.surviving.size());
    for (size_t i = 0u; i < pr.surviving.size(); ++i) {
        const uint32_t rg = pr.surviving[i].rg_idx;
        const TzdbChunkDesc &cd = tz.chunk(k0_cidx, rg);
        rgs.push_back(RgPlan{rg, cd.zone_map.min_i64, cd.zone_map.max_i64, cd.zone_map.null_count,
                             cd.zone_map.has_min_max != 0u && !cd.zone_map.is_floating &&
                                 !cd.zone_map.is_unsigned});
    }
    std::sort(rgs.begin(), rgs.end(), [&](const RgPlan &a, const RgPlan &b) {
        if (nf0 && (a.null_cnt > 0ULL) != (b.null_cnt > 0ULL)) {
            return a.null_cnt > 0ULL;
        }
        if (a.has_mm != b.has_mm) return !a.has_mm;
        if (desc0 ? (a.mx != b.mx) : (a.mn != b.mn)) {
            return desc0 ? (a.mx > b.mx) : (a.mn < b.mn);
        }
        return a.rg_idx < b.rg_idx;
    });

    struct TopKRow {
        bool k0_null = false;
        int64_t k0_val = 0LL;
        bool k1_null = false;
        int64_t k1_ival = 0LL;
        std::string k1_sval;
        uint64_t rid = 0ULL;
    };

    auto better = [&](const TopKRow &a, const TopKRow &b) -> bool {
        if (a.k0_null != b.k0_null) return nf0 ? a.k0_null : !a.k0_null;
        if (!a.k0_null && a.k0_val != b.k0_val) {
            return desc0 ? (a.k0_val > b.k0_val) : (a.k0_val < b.k0_val);
        }
        if (has_k1) {
            if (a.k1_null != b.k1_null) return nf1 ? a.k1_null : !a.k1_null;
            if (!a.k1_null) {
                if (k1_is_str) {
                    const int c = CompareBytesLex(
                        reinterpret_cast<const uint8_t *>(a.k1_sval.data()),
                        static_cast<uint32_t>(a.k1_sval.size()),
                        reinterpret_cast<const uint8_t *>(b.k1_sval.data()),
                        static_cast<uint32_t>(b.k1_sval.size()));
                    if (c != 0) return desc1 ? (c > 0) : (c < 0);
                } else if (a.k1_ival != b.k1_ival) {
                    return desc1 ? (a.k1_ival > b.k1_ival) : (a.k1_ival < b.k1_ival);
                }
            }
        }
        return a.rid < b.rid;
    };

    // Columns loaded only for RGs surviving the k0 cutoff pass (excluding k0_cidx itself).
    std::unordered_set<uint32_t> always_other_cols;
    if (has_k1 && k1_cidx != k0_cidx) always_other_cols.insert(k1_cidx);
    if (ne_cidx != tqex_gpu_store::kNoCol && ne_cidx != k0_cidx) always_other_cols.insert(ne_cidx);
    if (like_cidx != tqex_gpu_store::kNoCol && like_cidx != k0_cidx) {
        always_other_cols.insert(like_cidx);
    }
    std::vector<uint32_t> other_cols;
    for (auto it = always_other_cols.begin(); it != always_other_cols.end(); ++it) {
        other_cols.push_back(*it);
    }
    for (size_t i = 0u; i < pred_cids.size(); ++i) {
        if (pred_cids[i] != k0_cidx) other_cols.push_back(pred_cids[i]);
    }
    std::sort(other_cols.begin(), other_cols.end());
    other_cols.erase(std::unique(other_cols.begin(), other_cols.end()), other_cols.end());

    struct RgK0State {
        std::vector<int64_t> vals;
        std::vector<uint64_t> vb;
        std::vector<uint32_t> cand;
        bool av;
        bool an;

        RgK0State() : av(false), an(false) {}
    };

    struct DecFixedLocal {
        std::vector<int64_t> vals;
        std::vector<uint64_t> vbits;
        bool all_valid;
        bool all_null;

        DecFixedLocal() : all_valid(false), all_null(false) {}
    };

    std::vector<TopKRow> global_top;
    global_top.reserve(K * 2u);

    size_t pos = 0u;
    size_t wave_sz = 16u;
    while (pos < rgs.size()) {
        // Sound ZoneMap early-termination check!
        bool has_cutoff = false;
        int64_t cutoff_k0 = 0LL;
        bool cutoff_is_null = false;
        if (global_top.size() >= K) {
            const TopKRow &worst = global_top[K - 1u];
            cutoff_is_null = worst.k0_null;
            cutoff_k0 = worst.k0_val;
            has_cutoff = !cutoff_is_null || nf0;
            if (has_cutoff && !cutoff_is_null) {
                const RgPlan &nxt = rgs[pos];
                const bool nxt_no_better_null = (!nf0 || nxt.null_cnt == 0ULL);
                if (nxt.has_mm && nxt_no_better_null &&
                    (desc0 ? (nxt.mx < cutoff_k0) : (nxt.mn > cutoff_k0))) {
                    AddStorageRgPruned(static_cast<int64_t>(rgs.size() - pos));
                    break;
                }
            } else if (cutoff_is_null && nf0) {
                if (rgs[pos].null_cnt == 0ULL) {
                    AddStorageRgPruned(static_cast<int64_t>(rgs.size() - pos));
                    break;
                }
            }
        }

        const size_t wend = std::min<size_t>(rgs.size(), pos + wave_sz);
        std::vector<uint32_t> batch_rgs;
        batch_rgs.reserve(wend - pos);
        for (size_t i = pos; i < wend; ++i) {
            // Also skip any individual RG inside the batch provably pruned by cutoff!
            if (has_cutoff && !cutoff_is_null && rgs[i].has_mm &&
                (!nf0 || rgs[i].null_cnt == 0ULL) &&
                (desc0 ? (rgs[i].mx < cutoff_k0) : (rgs[i].mn > cutoff_k0))) {
                AddStorageRgPruned(1LL);
                continue;
            }
            batch_rgs.push_back(rgs[i].rg_idx);
        }
        pos = wend;
        wave_sz = std::min<size_t>(64u, wave_sz * 2u);
        if (batch_rgs.empty()) continue;

        // Pass A (hot primary key): load ONLY k0_cidx and filter rows passing cutoff_k0.
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> k0_inners;
        std::string err;
        if (!LoadInnerChunksBatch(tz, k0_cidx, batch_rgs, k0_inners, err)) {
            return false;
        }

        std::vector<RgK0State> k0_states(batch_rgs.size());
        std::atomic<bool> failed(false);

        TzdbCpuPool::Instance().ParallelFor(batch_rgs.size(), [&](size_t bi) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = batch_rgs[bi];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;

            RgK0State &st = k0_states[bi];
            std::string lerr;
            if (!DecodeFixedRgInnerToI64(tz, k0_cidx, rg, k0_inners[bi], st.vals, st.vb, st.av,
                                         st.an, lerr)) {
                failed.store(true, std::memory_order_release);
                return;
            }

            if (has_cutoff && !cutoff_is_null) {
                for (uint32_t r = 0u; r < nrows; ++r) {
                    const bool ok = !st.an && (st.av || BitValid(st.vb.data(), r));
                    if (!ok) {
                        if (nf0) st.cand.push_back(r);
                    } else {
                        const int64_t v = st.vals[r];
                        if (desc0 ? (v >= cutoff_k0) : (v <= cutoff_k0)) {
                            st.cand.push_back(r);
                        }
                    }
                }
            } else if (cutoff_is_null && nf0) {
                if (!st.av) {
                    for (uint32_t r = 0u; r < nrows; ++r) {
                        if (st.an || !BitValid(st.vb.data(), r)) st.cand.push_back(r);
                    }
                }
            } else {
                st.cand.resize(nrows);
                for (uint32_t r = 0u; r < nrows; ++r) st.cand[r] = r;
            }

            // Apply any non-tautology fixed predicates on k0_cidx immediately.
            for (size_t p = 0u; p < pset.fixed_preds.size() && !st.cand.empty(); ++p) {
                if (pred_cids[p] != k0_cidx) continue;
                const GpuFiltTopNPredItem &pi = pset.fixed_preds[p];
                if (IsFixedPredAlwaysTrueForRg(tz.chunk(k0_cidx, rg), pi)) continue;
                const int64_t *vp = st.vals.data();
                const uint64_t *vb = st.vb.empty() ? nullptr : st.vb.data();
                size_t w = 0u;
                for (size_t j = 0u; j < st.cand.size(); ++j) {
                    const uint32_t r = st.cand[j];
                    const bool ok = !st.an && (st.av || BitValid(vb, r));
                    if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok, ok ? vp[r] : 0LL)) {
                        st.cand[w++] = r;
                    }
                }
                st.cand.resize(w);
            }
            if (st.cand.empty()) {
                st.vals.clear();
                st.vb.clear();
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        std::vector<size_t> active_bis;
        std::vector<uint32_t> active_rgs;
        active_bis.reserve(batch_rgs.size());
        active_rgs.reserve(batch_rgs.size());
        for (size_t bi = 0u; bi < batch_rgs.size(); ++bi) {
            if (!k0_states[bi].cand.empty()) {
                active_bis.push_back(bi);
                active_rgs.push_back(batch_rgs[bi]);
            }
        }
        if (active_bis.empty()) continue;

        // Pass B (cold secondary/filter columns): load ONLY for active_rgs, and skip
        // tautology-only chunks for predicate-only columns!
        std::unordered_map<uint32_t, std::vector<std::shared_ptr<const std::vector<uint8_t>>>>
            col_inners;
        for (size_t i = 0u; i < other_cols.size(); ++i) {
            const uint32_t cidx = other_cols[i];
            if (always_other_cols.find(cidx) != always_other_cols.end()) {
                if (!LoadInnerChunksBatch(tz, cidx, active_rgs, col_inners[cidx], err)) {
                    return false;
                }
            } else {
                auto &vec = col_inners[cidx];
                vec.assign(active_rgs.size(), std::shared_ptr<const std::vector<uint8_t>>());
                std::vector<uint32_t> need_rgs;
                std::vector<size_t> need_ai;
                need_rgs.reserve(active_rgs.size());
                need_ai.reserve(active_rgs.size());
                for (size_t ai = 0u; ai < active_rgs.size(); ++ai) {
                    const uint32_t rg = active_rgs[ai];
                    const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                    bool need = false;
                    for (size_t p = 0u; p < pset.fixed_preds.size(); ++p) {
                        if (pred_cids[p] != cidx) continue;
                        if (!IsFixedPredAlwaysTrueForRg(cd, pset.fixed_preds[p])) {
                            need = true;
                            break;
                        }
                    }
                    if (need) {
                        need_rgs.push_back(rg);
                        need_ai.push_back(ai);
                    }
                }
                if (!need_rgs.empty()) {
                    std::vector<std::shared_ptr<const std::vector<uint8_t>>> sub_inners;
                    if (!LoadInnerChunksBatch(tz, cidx, need_rgs, sub_inners, err)) {
                        return false;
                    }
                    for (size_t j = 0u; j < need_ai.size(); ++j) {
                        vec[need_ai[j]] = std::move(sub_inners[j]);
                    }
                }
            }
        }

        std::vector<std::vector<TopKRow>> rg_tops(active_bis.size());

        TzdbCpuPool::Instance().ParallelFor(active_bis.size(), [&](size_t ai) {
            if (failed.load(std::memory_order_acquire)) return;
            const size_t bi = active_bis[ai];
            const uint32_t rg = active_rgs[ai];
            RgK0State &st = k0_states[bi];
            std::vector<uint32_t> &cand = st.cand;
            std::string lerr;

            // 2. Apply remaining non-tautology fixed predicates
            std::unordered_map<uint32_t, DecFixedLocal> fixed_cache;
            auto get_fixed = [&](uint32_t cidx) -> const DecFixedLocal * {
                auto it = fixed_cache.find(cidx);
                if (it != fixed_cache.end()) return &it->second;
                DecFixedLocal df;
                if (!DecodeFixedRgInnerToI64(tz, cidx, rg, col_inners[cidx][ai], df.vals, df.vbits,
                                             df.all_valid, df.all_null, lerr)) {
                    failed.store(true, std::memory_order_release);
                    return nullptr;
                }
                auto ins = fixed_cache.emplace(cidx, std::move(df));
                return &ins.first->second;
            };

            for (size_t p = 0u; p < pset.fixed_preds.size() && !cand.empty(); ++p) {
                const uint32_t pc = pred_cids[p];
                if (pc == k0_cidx) continue;
                const GpuFiltTopNPredItem &pi = pset.fixed_preds[p];
                if (IsFixedPredAlwaysTrueForRg(tz.chunk(pc, rg), pi)) continue;
                const DecFixedLocal *df = get_fixed(pc);
                if (!df) return;
                const int64_t *vp = df->vals.data();
                const uint64_t *vb = df->vbits.empty() ? nullptr : df->vbits.data();
                size_t w = 0u;
                for (size_t j = 0u; j < cand.size(); ++j) {
                    const uint32_t r = cand[j];
                    const bool ok = !df->all_null && (df->all_valid || BitValid(vb, r));
                    if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok, ok ? vp[r] : 0LL)) {
                        cand[w++] = r;
                    }
                }
                cand.resize(w);
            }
            if (cand.empty()) return;

            // 3. Apply string predicates (dict-level LIKE / empty_code O(1) lookup!)
            std::unordered_map<uint32_t, DecodedVarcharRg> str_cache;
            auto get_str = [&](uint32_t cidx, bool need_offs) -> const DecodedVarcharRg * {
                auto it = str_cache.find(cidx);
                if (it != str_cache.end() &&
                    (!need_offs || !it->second.use_dict_sub || !it->second.dsv.dict_starts.empty())) {
                    return &it->second;
                }
                DecodedVarcharRg dv;
                if (!OpenVarcharRgInner(tz, cidx, rg, col_inners[cidx][ai], need_offs, dv, lerr)) {
                    failed.store(true, std::memory_order_release);
                    return nullptr;
                }
                str_cache[cidx] = std::move(dv);
                return &str_cache[cidx];
            };

            if (ne_cidx != tqex_gpu_store::kNoCol) {
                // Never decode front-coded dictionary strings just to test code != empty_code.
                const DecodedVarcharRg *dv = get_str(ne_cidx, false);
                if (!dv || dv->all_null) return;
                size_t w = 0u;
                if (dv->use_dict_sub) {
                    const uint32_t ec = dv->dsv.empty_code;
                    for (size_t j = 0u; j < cand.size(); ++j) {
                        const uint32_t r = cand[j];
                        const uint32_t c = dv->dsv.RowCode(r);
                        if (c != 0u && c != ec) cand[w++] = r;
                    }
                } else {
                    for (size_t j = 0u; j < cand.size(); ++j) {
                        const uint32_t r = cand[j];
                        const uint8_t *sp = nullptr;
                        uint32_t sl = 0u;
                        if (dv->RowStr(r, sp, sl) && sl > 0u) cand[w++] = r;
                    }
                }
                cand.resize(w);
                if (cand.empty()) return;
            }

            if (like_cidx != tqex_gpu_store::kNoCol) {
                const DecodedVarcharRg *dv = get_str(like_cidx, true);
                if (!dv || dv->all_null) return;
                const uint8_t *lit = pset.like_lit.empty() ? nullptr : pset.like_lit.data();
                const uint32_t llen = static_cast<uint32_t>(pset.like_lit.size());
                const bool neg = (pset.like_negate != 0);
                size_t w = 0u;
                if (dv->use_dict_sub) {
                    const uint32_t de = dv->dsv.dict_entries;
                    if (cand.size() * 4u < de) {
                        std::unordered_map<uint32_t, uint8_t> tested;
                        tested.reserve(cand.size());
                        for (size_t j = 0u; j < cand.size(); ++j) {
                            const uint32_t r = cand[j];
                            const uint32_t c = dv->dsv.RowCode(r);
                            if (c == 0u) continue;
                            auto it = tested.find(c);
                            uint8_t ok_m = 0u;
                            if (it != tested.end()) {
                                ok_m = it->second;
                            } else {
                                uint32_t sl = 0u;
                                const uint8_t *sp = dv->dsv.DictData(c, sl);
                                const bool m = ByteSubstrContains(sp, sl, lit, llen);
                                ok_m = (m != neg) ? 1u : 0u;
                                tested.emplace(c, ok_m);
                            }
                            if (ok_m) cand[w++] = r;
                        }
                    } else {
                        std::vector<uint8_t> dmatch(de, 0u);
                        for (uint32_t c = 1u; c < de; ++c) {
                            uint32_t sl = 0u;
                            const uint8_t *sp = dv->dsv.DictData(c, sl);
                            const bool m = ByteSubstrContains(sp, sl, lit, llen);
                            dmatch[c] = (m != neg) ? 1u : 0u;
                        }
                        for (size_t j = 0u; j < cand.size(); ++j) {
                            const uint32_t r = cand[j];
                            if (dmatch[dv->dsv.RowCode(r)]) cand[w++] = r;
                        }
                    }
                } else {
                    for (size_t j = 0u; j < cand.size(); ++j) {
                        const uint32_t r = cand[j];
                        const uint8_t *sp = nullptr;
                        uint32_t sl = 0u;
                        if (dv->RowStr(r, sp, sl)) {
                            const bool m = ByteSubstrContains(sp, sl, lit, llen);
                            if (m != neg) cand[w++] = r;
                        }
                    }
                }
                cand.resize(w);
                if (cand.empty()) return;
            }

            // 4. Maintain per-RG Top-K (open k1_is_str with need_offs=false and decode ONLY
            // individual 16-entry FC groups for rows reaching the Top-K heap!)
            const int64_t *k1_vals_ptr = nullptr;
            const uint64_t *k1_vb_ptr = nullptr;
            bool k1_av = false, k1_an = false;
            const DecodedVarcharRg *k1_dv = nullptr;
            if (has_k1) {
                if (k1_is_str) {
                    k1_dv = get_str(k1_cidx, false);
                    if (!k1_dv) return;
                } else if (k1_cidx == k0_cidx) {
                    k1_vals_ptr = st.vals.data();
                    k1_vb_ptr = st.vb.empty() ? nullptr : st.vb.data();
                    k1_av = st.av;
                    k1_an = st.an;
                } else {
                    const DecFixedLocal *df = get_fixed(k1_cidx);
                    if (!df) return;
                    k1_vals_ptr = df->vals.data();
                    k1_vb_ptr = df->vbits.empty() ? nullptr : df->vbits.data();
                    k1_av = df->all_valid;
                    k1_an = df->all_null;
                }
            }

            // Use a max-heap (worst element at front) of size <= K!
            std::vector<TopKRow> heap;
            heap.reserve(K + 1u);
            std::unordered_map<uint32_t, std::string> k1_fc_cache;
            const uint64_t rbase = tz.row_start(rg);
            for (size_t j = 0u; j < cand.size(); ++j) {
                const uint32_t r = cand[j];
                const bool r0_null = st.an || (!st.av && !BitValid(st.vb.data(), r));
                const int64_t r0_val = r0_null ? 0LL : st.vals[r];
                if (heap.size() == K) {
                    const TopKRow &w = heap.front();
                    if (r0_null != w.k0_null) {
                        if (!(nf0 ? r0_null : !r0_null)) continue;
                    } else if (!r0_null && r0_val != w.k0_val) {
                        if (!(desc0 ? (r0_val > w.k0_val) : (r0_val < w.k0_val))) continue;
                    }
                }
                TopKRow row;
                row.k0_null = r0_null;
                row.k0_val = r0_val;
                row.rid = rbase + r;
                if (has_k1) {
                    if (k1_is_str) {
                        if (k1_dv->all_null) {
                            row.k1_null = true;
                        } else if (k1_dv->use_dict_sub) {
                            const uint32_t code = k1_dv->dsv.RowCode(r);
                            if (code == 0u) {
                                row.k1_null = true;
                            } else if (!k1_dv->dsv.dict_starts.empty()) {
                                uint32_t sl = 0u;
                                const uint8_t *sp = k1_dv->dsv.DictData(code, sl);
                                row.k1_null = false;
                                if (sl > 0u) {
                                    row.k1_sval.assign(reinterpret_cast<const char *>(sp), sl);
                                }
                            } else if (k1_dv->dsv.ends_mode == 2u) {
                                auto cit = k1_fc_cache.find(code);
                                if (cit != k1_fc_cache.end()) {
                                    row.k1_null = false;
                                    row.k1_sval = cit->second;
                                } else if (k1_fc_cache.size() >= 256u &&
                                           k1_fc_cache.size() * 8u >= k1_dv->dsv.dict_entries) {
                                    // Many distinct codes tie on k0: materialize full dict once.
                                    k1_fc_cache.clear();
                                    k1_dv = get_str(k1_cidx, true);
                                    if (!k1_dv || !k1_dv->use_dict_sub ||
                                        k1_dv->dsv.dict_starts.empty()) {
                                        failed.store(true, std::memory_order_release);
                                        return;
                                    }
                                    uint32_t sl = 0u;
                                    const uint8_t *sp = k1_dv->dsv.DictData(code, sl);
                                    row.k1_null = false;
                                    if (sl > 0u) {
                                        row.k1_sval.assign(reinterpret_cast<const char *>(sp), sl);
                                    }
                                } else {
                                    const auto &k1_inptr = col_inners[k1_cidx][ai];
                                    std::string decoded_s;
                                    if (!k1_inptr ||
                                        !DecodeSingleFcDictEntry(
                                            k1_inptr->data(),
                                            static_cast<uint32_t>(k1_inptr->size()), code,
                                            decoded_s)) {
                                        failed.store(true, std::memory_order_release);
                                        return;
                                    }
                                    row.k1_null = false;
                                    row.k1_sval = decoded_s;
                                    k1_fc_cache.emplace(code, std::move(decoded_s));
                                }
                            } else {
                                // ends_mode == 0 or 1: lazily populate dict offsets once.
                                k1_dv = get_str(k1_cidx, true);
                                if (!k1_dv || !k1_dv->use_dict_sub ||
                                    k1_dv->dsv.dict_starts.empty()) {
                                    failed.store(true, std::memory_order_release);
                                    return;
                                }
                                uint32_t sl = 0u;
                                const uint8_t *sp = k1_dv->dsv.DictData(code, sl);
                                row.k1_null = false;
                                if (sl > 0u) {
                                    row.k1_sval.assign(reinterpret_cast<const char *>(sp), sl);
                                }
                            }
                        } else {
                            const uint8_t *sp = nullptr;
                            uint32_t sl = 0u;
                            if (k1_dv->RowStr(r, sp, sl)) {
                                row.k1_null = false;
                                row.k1_sval.assign(reinterpret_cast<const char *>(sp), sl);
                            } else {
                                row.k1_null = true;
                            }
                        }
                    } else {
                        row.k1_null = k1_an || (!k1_av && !BitValid(k1_vb_ptr, r));
                        row.k1_ival = row.k1_null ? 0LL : k1_vals_ptr[r];
                    }
                }
                if (heap.size() < K) {
                    heap.push_back(std::move(row));
                    std::push_heap(heap.begin(), heap.end(), better);
                } else if (better(row, heap.front())) {
                    std::pop_heap(heap.begin(), heap.end(), better);
                    heap.back() = std::move(row);
                    std::push_heap(heap.begin(), heap.end(), better);
                }
            }
            rg_tops[ai] = std::move(heap);
        });
        if (failed.load(std::memory_order_acquire)) return false;

        for (size_t ai = 0u; ai < rg_tops.size(); ++ai) {
            for (size_t j = 0u; j < rg_tops[ai].size(); ++j) {
                global_top.push_back(std::move(rg_tops[ai][j]));
            }
        }
        if (global_top.size() > K) {
            std::partial_sort(global_top.begin(), global_top.begin() + K, global_top.end(), better);
            global_top.resize(K);
        } else {
            std::sort(global_top.begin(), global_top.end(), better);
        }
    }

    const size_t off = static_cast<size_t>(plan.ordered_offset);
    if (global_top.size() <= off) {
        chunk.SetCardinality(0);
        return true;
    }
    const size_t emit_n = std::min<size_t>(static_cast<size_t>(plan.ordered_limit),
                                           global_top.size() - off);
    std::vector<uint64_t> win_rids;
    win_rids.reserve(emit_n);
    for (size_t i = 0u; i < emit_n; ++i) {
        win_rids.push_back(global_top[off + i].rid);
    }

    std::string err;
    return TqexFetchTzdbRowsFast(context.client, tz, win_rids, out_cids, plan.types, chunk, err);
}

} // namespace

// ============================================================================
// Public Entry Points
// ============================================================================

bool IsSmallTzdbCpuPlanEligible(ClientContext &context, const NativePlan &plan,
                                TqexExecutionMode mode) {
    CpuPlanPruneHandoff &slot = GetPlanHandoffSlot();
    slot.Reset();

    if (!CpuFastPathEnabled()) return false;
    // Only route in AUTO mode (explicit TQEX_GPU / TQEX_HYBRID / forced-variant / CPU-LibTorch
    // tests keep their exact existing execution paths).
    if (mode != TqexExecutionMode::AUTO) return false;
    if (!KernelSelector::ActiveForcedVariantEnv().empty()) return false;
    if (NormalizeTqexDevice(GetTqexDevice(context)) == "cpu") return false;
    if (GetTqexFusionPolicy(context) == TqexFusionPolicy::REQUIRED ||
        plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED) {
        return false;
    }
    if (!QuickStructuralPrecheck(plan)) return false;

    DuckTableEntry *dt = nullptr;
    std::shared_ptr<TzdbTableHandle> tz;
    if (!ResolveTzdbTable(context, plan, dt, tz)) return false;

    // Lock-free atomic readiness check (zero dlopen / zero GPU driver touch): when GPU is
    // already warm, gpu_init_cost == 0 and only sub-millisecond plans stay on CPU.
    const bool gpu_ready =
        !CpuFastPathForceColdBudgets() && NativeAggregateBackend::IsFastScanReadyNow();

    auto commit_handoff = [&]() {
        slot.plan_ptr = &plan;
        slot.ctx_ptr = &context;
        slot.storage_ptr = &dt->GetStorage();
        slot.kind = plan.kind;
        slot.table_hash = tz->table_hash();
        slot.plan_fingerprint = ComputePlanFingerprint(plan);
        slot.tz_weak = tz;
    };

    if (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN ||
        plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
        uint64_t work_bytes = 0ULL;
        if (IsShape1UngroupedEligible(*dt, *tz, plan, gpu_ready, work_bytes, slot)) {
            commit_handoff();
            if (CpuFastPathTraceEnabled()) {
                std::fprintf(stderr,
                             "TQEX_TZDB_CPU_TRACE eligible=1 shape=1_ungrouped gpu_ready=%d work_bytes=%llu\n",
                             gpu_ready ? 1 : 0, static_cast<unsigned long long>(work_bytes));
            }
            return true;
        }
        slot.Reset();
        return false;
    }
    if (plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
        if (IsShape2GroupedEligible(*dt, *tz, plan, gpu_ready, slot)) {
            commit_handoff();
            if (CpuFastPathTraceEnabled()) {
                std::fprintf(stderr,
                             "TQEX_TZDB_CPU_TRACE eligible=1 shape=2_grouped gpu_ready=%d surv_rgs=%zu surv_rows=%llu\n",
                             gpu_ready ? 1 : 0,
                             slot.has_prune ? slot.prune_result.surviving.size()
                                            : static_cast<size_t>(tz->rg_count()),
                             static_cast<unsigned long long>(
                                 slot.has_prune ? slot.prune_result.surviving_rows
                                                : tz->total_rows()));
            }
            return true;
        }
        slot.Reset();
        return false;
    }
    if (plan.kind == NativePlanKind::FILTERED_SCAN) {
        if (IsShape3FilteredEligible(*dt, *tz, plan, gpu_ready, slot)) {
            commit_handoff();
            if (CpuFastPathTraceEnabled()) {
                std::fprintf(stderr,
                             "TQEX_TZDB_CPU_TRACE eligible=1 shape=3_filtered gpu_ready=%d\n",
                             gpu_ready ? 1 : 0);
            }
            return true;
        }
        slot.Reset();
        return false;
    }
    if (plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN && !plan.ordered_sort_keys.empty()) {
        if (plan.ordered_sort_keys[0].type.id() != LogicalTypeId::VARCHAR) {
            if (IsShape4FixedTopKEligible(*dt, *tz, plan, gpu_ready, slot)) {
                commit_handoff();
                if (CpuFastPathTraceEnabled()) {
                    std::fprintf(stderr,
                                 "TQEX_TZDB_CPU_TRACE eligible=1 shape=4_fixed_topk gpu_ready=%d\n",
                                 gpu_ready ? 1 : 0);
                }
                return true;
            }
        }
        slot.Reset();
        return false;
    }
    slot.Reset();
    return false;
}

bool TryExecuteSmallTzdbOnCpu(ExecutionContext &context, const NativePlan &plan,
                              DataChunk &chunk, exec_detail::TqexExecutionSourceState &state,
                              SourceResultType &out_result) {
    out_result = SourceResultType::FINISHED;
    if (!plan.cpu_small_tzdb_eligible) return false;

    DuckTableEntry *dt = nullptr;
    std::shared_ptr<TzdbTableHandle> tz;
    if (!ResolveTzdbTable(context.client, plan, dt, tz)) return false;

    CpuPlanPruneHandoff local_handoff;
    CpuPlanPruneHandoff *handoff_ptr = nullptr;
    {
        CpuPlanPruneHandoff &slot = GetPlanHandoffSlot();
        if (slot.Matches(context.client, plan, *dt, tz)) {
            local_handoff = std::move(slot);
            slot.Reset();
            handoff_ptr = &local_handoff;
        }
    }

    if (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN ||
        plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
        if (state.emitted) {
            chunk.SetCardinality(0);
            out_result = SourceResultType::FINISHED;
            return true;
        }
        state.emitted = true;
        out_result = SourceResultType::FINISHED;
        return ExecuteShape1Ungrouped(context, *dt, *tz, plan, chunk, state, handoff_ptr);
    }
    if (plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
        return ExecuteShape2Grouped(context, *dt, *tz, plan, chunk, state, out_result, handoff_ptr);
    }
    if (plan.kind == NativePlanKind::FILTERED_SCAN) {
        return ExecuteShape3Filtered(context, *dt, *tz, plan, chunk, state, out_result, handoff_ptr);
    }
    if (plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN) {
        if (state.emitted) {
            chunk.SetCardinality(0);
            out_result = SourceResultType::FINISHED;
            return true;
        }
        state.emitted = true;
        out_result = SourceResultType::FINISHED;
        if (!plan.ordered_sort_keys.empty() &&
            plan.ordered_sort_keys[0].type.id() == LogicalTypeId::VARCHAR) {
            return false;
        }
        return ExecuteShape4FixedTopK(context, *dt, *tz, plan, chunk, state, handoff_ptr);
    }
    return false;
}

#else // !TQEX_PACKED_VARCHAR_130

bool IsSmallTzdbCpuPlanEligible(ClientContext &, const NativePlan &, TqexExecutionMode) {
    return false;
}

bool TryExecuteSmallTzdbOnCpu(ExecutionContext &, const NativePlan &, DataChunk &,
                              exec_detail::TqexExecutionSourceState &, SourceResultType &) {
    return false;
}

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
