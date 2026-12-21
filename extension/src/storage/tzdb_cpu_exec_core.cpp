// SPDX-License-Identifier: Apache-2.0
// Core runtime infrastructure, chunk cache, inner-chunk decode, pruning, and entry points
// for the `.tzdb` compressed-domain CPU executor.
// Strict -std=c++11; zero GPU library loads; zero NativePlan dependencies.
#include "storage/tzdb_cpu_exec_internal.hpp"

namespace duckdb {
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

namespace tzdb_cpu_detail {

// ============================================================================
// Configuration & Hardware Cost Thresholds
// ============================================================================

bool CpuFastPathEnabled() {
    const char *env = std::getenv("TENZZA_TZDB_CPU_FAST_PATH");
    if (env && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    return true;
}

bool CpuFastPathForceColdBudgets() {
    const char *env = std::getenv("TENZZA_TZDB_CPU_FAST_PATH");
    if (env && std::strcmp(env, "force") == 0) {
        return true;
    }
    const char *force_env = std::getenv("TENZZA_CPU_EXEC_FORCE");
    return force_env && force_env[0] == '1' && force_env[1] == '\0';
}

bool CpuFastPathTraceEnabled() {
    const char *env = std::getenv("TENZZA_TZDB_CPU_TRACE");
    return env && env[0] == '1' && env[1] == '\0';
}


// ============================================================================
// Persistent Bounded Multi-Caller CPU Thread Pool Implementation
// ============================================================================

struct TzdbCpuPool::Job {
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

struct TzdbCpuPool::WorkerFlagGuard {
    WorkerFlagGuard() { WorkerFlagSlot() = true; }
    ~WorkerFlagGuard() { WorkerFlagSlot() = false; }
};

TzdbCpuPool &TzdbCpuPool::Instance() {
    static TzdbCpuPool pool;
    return pool;
}

void TzdbCpuPool::ParallelFor(size_t n, const std::function<void(size_t)> &fn) {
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

size_t TzdbCpuPool::ComputeMaxWorkers() {
    size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
    if (hw < 2u) hw = 2u;
    return std::min<size_t>(19u, hw - 1u);
}

bool &TzdbCpuPool::WorkerFlagSlot() {
    static thread_local bool in_worker = false;
    return in_worker;
}

bool TzdbCpuPool::IsWorkerThread() { return WorkerFlagSlot(); }

TzdbCpuPool::TzdbCpuPool()
    : stop_(false),
      max_workers_(ComputeMaxWorkers()),
      rr_cursor_(0u),
      active_job_count_(0u) {
    workers_.reserve(max_workers_);
}

TzdbCpuPool::~TzdbCpuPool() {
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

void TzdbCpuPool::EnsureWorkersLocked(size_t need_workers) {
    const size_t target = std::min<size_t>(max_workers_, need_workers);
    while (workers_.size() < target) {
        try {
            workers_.emplace_back([this]() { WorkerLoop(); });
        } catch (...) {
            break;
        }
    }
}

void TzdbCpuPool::UnlinkJobAtLocked(size_t idx) {
    Job *j = active_jobs_[idx];
    j->queued = false;
    active_jobs_.erase(active_jobs_.begin() + static_cast<std::ptrdiff_t>(idx));
    active_job_count_.store(active_jobs_.size(), std::memory_order_release);
    if (active_jobs_.empty() || rr_cursor_ >= active_jobs_.size()) {
        rr_cursor_ = 0u;
    }
}

void TzdbCpuPool::UnlinkJobPtrLocked(Job *job) {
    if (!job->queued) return;
    for (size_t i = 0u; i < active_jobs_.size(); ++i) {
        if (active_jobs_[i] == job) {
            UnlinkJobAtLocked(i);
            return;
        }
    }
    job->queued = false;
}

void TzdbCpuPool::WorkerLoop() {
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

namespace {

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


} // namespace

// ============================================================================
// Batch Coalesced Inner-Chunk Loader (Zero GPU Library Touch)
// ============================================================================

bool LoadInnerChunksBatch(const TzdbTableHandle &tz, uint32_t col_idx,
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

bool IsCpuSupportedFixedType(const LogicalType &t) {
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

Value MakeTypedFixedValue(const LogicalType &t, int64_t v) {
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


bool DecodeFixedRgInnerToI64(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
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
        cd_none.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        cd_none.compressed_bytes = static_cast<uint32_t>(inner_ptr->size());
        cd_none.uncompressed_bytes = static_cast<uint32_t>(inner_ptr->size());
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


bool ParseVarcharDictSubstream(const uint8_t *in, uint32_t in_len, uint32_t expected_rows,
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
bool DecodeSelectedFcDictGroups(const uint8_t *in, uint32_t in_len,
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
bool DecodeSingleFcDictEntry(const uint8_t *in, uint32_t in_len, uint32_t code,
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


bool OpenVarcharRgInner(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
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
    cd_none.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    cd_none.compressed_bytes = static_cast<uint32_t>(inner_ptr->size());
    return DecodeTzdbVarcharChunkCpu(cd_none, inner_ptr->data(), out.offsets, out.bytes, out.vbits,
                                     err);
}


uint64_t ComputePlanFingerprint(const TzdbCpuPlan &plan) {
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


CpuPlanPruneHandoff &GetPlanHandoffSlot() {
    static thread_local CpuPlanPruneHandoff slot;
    return slot;
}

bool QuickStructuralPrecheck(const TzdbCpuPlan &plan) {
    if (!plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan") {
        return false;
    }
    switch (plan.kind) {
    case TzdbCpuPlanKind::LINEAR_AGGREGATE_SCAN:
        return !plan.linear_aggregate_specs.empty() &&
               plan.linear_aggregate_specs.size() == plan.types.size() &&
               plan.string_filters.empty() && !plan.string_case && !plan.temporal_key_expr.active;
    case TzdbCpuPlanKind::UNGROUPED_AGGREGATE_SCAN:
        return plan.scan->projection_ids.empty() && !plan.aggregates.empty() &&
               plan.aggregate_output_indices.size() == plan.types.size() &&
               !plan.temporal_key_expr.active && plan.string_filters.empty() && !plan.string_case;
    case TzdbCpuPlanKind::GROUPED_AGGREGATE_SCAN:
        return plan.scan->projection_ids.empty() && !plan.grouped_unordered_limit &&
               !plan.grouped_filtered_topn && plan.grouped_having_count_greater_than < 0 &&
               !plan.grouped_aggregates.empty() && plan.grouped_aggregates.size() <= 4u &&
               plan.grouped_output_sources.size() == plan.types.size();
    case TzdbCpuPlanKind::FILTERED_SCAN:
        return plan.scan->projection_ids.empty() && plan.string_filters.empty() &&
               !plan.string_case && !plan.temporal_key_expr.active &&
               !plan.filtered_output_sources.empty() &&
               plan.filtered_output_sources.size() == plan.types.size();
    case TzdbCpuPlanKind::ORDERED_FILTERED_SCAN:
        return plan.scan->projection_ids.empty() && plan.ordered_limit > 0 &&
               plan.ordered_offset >= 0 && plan.ordered_limit <= 1024 &&
               plan.ordered_offset <= 1024 - plan.ordered_limit &&
               !plan.ordered_sort_keys.empty() && plan.ordered_sort_keys.size() <= 2u &&
               !plan.string_case && !plan.temporal_key_expr.active;
    default:
        return false;
    }
}

bool ResolveTzdbTable(ClientContext &ctx, const TzdbCpuPlan &plan, DuckTableEntry *&dt_out,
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

bool ExtractLinearPreds(const TzdbCpuPlan &plan, DuckTableEntry &dt,
                               std::vector<TzdbCpuPredItem> &out_preds,
                               std::vector<uint32_t> &out_col_ids) {
    out_preds.clear();
    out_col_ids.clear();
    if (!plan.scan) return false;
    const TzdbCpuScanSpec &scan = *plan.scan;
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
            TzdbCpuPredItem item;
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
                case ExpressionType::COMPARE_EQUAL: item.op = TENZZA_PRED_EQ; break;
                case ExpressionType::COMPARE_NOTEQUAL: item.op = TENZZA_PRED_NE; break;
                case ExpressionType::COMPARE_LESSTHAN: item.op = TENZZA_PRED_LT; break;
                case ExpressionType::COMPARE_LESSTHANOREQUALTO: item.op = TENZZA_PRED_LE; break;
                case ExpressionType::COMPARE_GREATERTHAN: item.op = TENZZA_PRED_GT; break;
                case ExpressionType::COMPARE_GREATERTHANOREQUALTO: item.op = TENZZA_PRED_GE; break;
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
            const StorageIndex fsi = TzdbCpuResolveStorageIndex(dt, scan.column_ids[tf_slot]);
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
        const StorageIndex si = TzdbCpuResolveStorageIndex(dt, scan.column_ids[col_id_slot]);
        TzdbCpuPredItem item;
        item.scan_slot = plan.linear_input_index;
        item.in_count = 1;
        item.vals[0] = plan.linear_filter_int64_value;
        if (plan.linear_filter_op < TENZZA_PRED_EQ ||
            plan.linear_filter_op > TENZZA_PRED_GE) {
            return false;
        }
        item.op = plan.linear_filter_op;
        out_preds.push_back(item);
        out_col_ids.push_back(static_cast<uint32_t>(si.GetPrimaryIndex()));
    }
    return true;
}

void BuildAllNonEmptyRgs(const TzdbTableHandle &tz, RowGroupPruneResult &pr) {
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

bool PruneLinearTzdbRgsDirect(const TzdbTableHandle &tz, DuckTableEntry &dt,
                                     const TzdbCpuScanSpec &scan,
                                     const std::vector<TzdbCpuPredItem> &lin_preds,
                                     const std::vector<uint32_t> &pred_cids,
                                     RowGroupPruneResult &pr) {
    if (lin_preds.empty()) {
        BuildAllNonEmptyRgs(tz, pr);
        return true;
    }
    std::vector<RgFilterPred> rg_preds;
    rg_preds.reserve(lin_preds.size());
    for (size_t i = 0u; i < lin_preds.size(); ++i) {
        TenzzaFixedPred rp;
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

bool PruneTzdbRgsDirect(const TzdbTableHandle &tz, DuckTableEntry &dt,
                               const TzdbCpuScanSpec &scan, const TzdbCpuPredSet &pset,
                               RowGroupPruneResult &pr) {
    if (pset.fixed_preds.empty() && !pset.has_nonempty_str && !pset.has_like) {
        BuildAllNonEmptyRgs(tz, pr);
        return true;
    }
    std::vector<RgFilterPred> rg_preds;
    rg_preds.reserve(pset.fixed_preds.size());
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        const TzdbCpuPredItem &pi = pset.fixed_preds[i];
        const StorageIndex si = TzdbCpuResolveStorageIndex(dt, scan.column_ids[pi.scan_slot]);
        TenzzaFixedPred rp;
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
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.nonempty_str_slot]);
        uint32_t p = 0u;
        RowGroupPruner::PruneSurvivingByTzdbStringStats(tz, ne_si.GetPrimaryIndex(), true, 0u,
                                                        false, pr.surviving, pr.surviving_rows, p);
        extra_pruned += p;
    }
    if (pset.has_like && !pr.surviving.empty()) {
        const StorageIndex lk_si = TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.like_slot]);
        const uint32_t min_len =
            (pset.like_negate == 0) ? static_cast<uint32_t>(pset.like_lit.size()) : 0u;
        uint32_t p = 0u;
        RowGroupPruner::PruneSurvivingByTzdbStringStats(tz, lk_si.GetPrimaryIndex(), false, min_len,
                                                        pset.like_negate != 0, pr.surviving,
                                                        pr.surviving_rows, p);
        extra_pruned += p;
        const uint32_t lk_cidx = static_cast<uint32_t>(lk_si.GetPrimaryIndex());
        if (pset.like_negate == 0 && pset.like_lit.size() >= 3u && !pr.surviving.empty() &&
            tz.HasSkipIndexForCol(lk_cidx)) {
            std::vector<RowGroupInfo> tri_kept;
            tri_kept.reserve(pr.surviving.size());
            uint64_t tri_rows = 0ULL;
            uint32_t tri_pruned = 0u;
            const uint8_t *needle = reinterpret_cast<const uint8_t *>(pset.like_lit.data());
            const size_t nlen = pset.like_lit.size();
            for (size_t i = 0u; i < pr.surviving.size(); ++i) {
                const RowGroupInfo &info = pr.surviving[i];
                if (tz.MayContainTrigram(lk_cidx, info.rg_idx, needle, nlen,
                                         /*case_insensitive=*/false)) {
                    tri_kept.push_back(info);
                    tri_rows += static_cast<uint64_t>(info.row_count);
                } else {
                    ++tri_pruned;
                }
            }
            if (tri_pruned > 0u) {
                pr.surviving.swap(tri_kept);
                pr.surviving_rows = tri_rows;
                extra_pruned += tri_pruned;
            }
        }
    }
    pr.pruned_rgs += extra_pruned;
    return true;
}

uint64_t SumUniqueColCompressedBytes(const TzdbTableHandle &tz,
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

void ComputeAllRgsWork(const TzdbTableHandle &tz, const std::vector<uint32_t> &cols,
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

void ComputeSurvivingColWork(const TzdbTableHandle &tz, const std::vector<uint32_t> &cols,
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

bool ExtractTemporalKeyExpr(const TzdbCpuPlan &plan, idx_t &out_expr_slot,
                                   idx_t &out_ts_scan_slot, int32_t &out_opcode,
                                   LogicalTypeId &out_key_type_id) {
    if (!plan.scan || !plan.temporal_key_expr.active) {
        return false;
    }
    const idx_t ts_slot = plan.temporal_key_expr.ts_scan_slot;
    if (ts_slot >= plan.scan->output_types.size() || ts_slot >= plan.scan->column_ids.size() ||
        plan.scan->column_ids[ts_slot].IsVirtualColumn() ||
        plan.scan->output_types[ts_slot].id() != LogicalTypeId::TIMESTAMP) {
        return false;
    }
    const TzdbCpuTemporalOp op = plan.temporal_key_expr.op;
    if (op == TzdbCpuTemporalOp::NONE) {
        return false;
    }
    out_expr_slot = plan.temporal_key_expr.output_slot;
    out_ts_scan_slot = ts_slot;
    out_opcode = static_cast<int32_t>(op);
    out_key_type_id = plan.temporal_key_expr.result_type_id;
    return true;
}


// Lock-free VRAM residency check (caller MUST ensure `gpu_ready == true` so this never triggers
// lazy `dlopen` of GPU libraries on cold CPU-only paths).
bool AreAllFixedColsResidentInGpuStore(const TzdbTableHandle &tz,
                                              const std::vector<uint32_t> &cols) {
    if (cols.empty() || !TenzzaGpuStoreEnabled()) {
        return false;
    }
    const auto *store = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (!store || !store->has_col) {
        return false;
    }
    const uint64_t th = tz.table_hash();
    const uint64_t nrows = tz.total_rows();
    for (size_t i = 0u; i < cols.size(); ++i) {
        const TenzzaColKey key{th, nrows, cols[i], 0u};
        const int32_t layout = store->has_col(key);
        if (layout != TENZZA_COL_FIXED && layout != TENZZA_COL_FIXED_COMP) {
            return false;
        }
    }
    return true;
}


// ============================================================================
// Shape 2: Small / Pruned Grouped Aggregate (1..5 Keys, Fixed/VARCHAR/Temporal/CASE)
// ============================================================================

bool ExtractShape2GroupedInfo(DuckTableEntry &dt, const TzdbCpuPlan &plan,
                                     CpuGroupedPlanInfo &info) {
    if (plan.kind != TzdbCpuPlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->projection_ids.empty() || plan.grouped_unordered_limit ||
        plan.grouped_filtered_topn || plan.grouped_having_count_greater_than >= 0 ||
        plan.grouped_aggregates.empty() || plan.grouped_aggregates.size() > 4u ||
        plan.grouped_output_sources.size() != plan.types.size()) {
        return false;
    }

    const TzdbCpuScanSpec &scan = *plan.scan;
    if (!TzdbCpuExtractAllPredicates(plan, true, 8u, info.pset)) return false;

    for (size_t i = 0u; i < info.pset.fixed_preds.size(); ++i) {
        info.all_cols.push_back(static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[info.pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex()));
    }
    if (info.pset.has_nonempty_str) {
        info.all_cols.push_back(static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[info.pset.nonempty_str_slot])
                .GetPrimaryIndex()));
    }
    if (info.pset.has_like) {
        info.all_cols.push_back(static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[info.pset.like_slot])
                .GetPrimaryIndex()));
    }

    idx_t temp_expr_slot = DConstants::INVALID_INDEX;
    idx_t temp_ts_slot = DConstants::INVALID_INDEX;
    int32_t temp_opcode = 0;
    LogicalTypeId temp_type_id = LogicalTypeId::INVALID;
    bool has_temp_expr = false;

    if (plan.string_case) {
        const TzdbCpuStringCaseSpec &sc = *plan.string_case;
        const bool expr_ok = !plan.temporal_key_expr.active;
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
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[sc.source_input_index])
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
                TzdbCpuResolveStorageIndex(dt, scan.column_ids[slot]).GetPrimaryIndex());
            info.case_pred_cids.push_back(pc);
            info.case_pred_ops.push_back(sc.predicates[i].op);
            info.case_pred_vals.push_back(sc.predicates[i].cmp_val);
            info.all_cols.push_back(pc);
        }
    } else if (plan.temporal_key_expr.active) {
        has_temp_expr = true;
        if (!ExtractTemporalKeyExpr(plan, temp_expr_slot, temp_ts_slot, temp_opcode, temp_type_id)) {
            return false;
        }
    }

    const idx_t num_keys = plan.grouped_keys.size();
    if (num_keys == 0u || num_keys > 5u) return false;
    bool used_temp_expr = false;
    bool used_case_key = false;
    for (idx_t g = 0u; g < num_keys; ++g) {
        const idx_t src = plan.grouped_keys[g].runtime_source_index;
        const LogicalType &kt = plan.grouped_keys[g].logical_type;
        CpuGroupedKeyDesc kd;
        kd.type = kt;
        if (has_temp_expr && src == temp_expr_slot) {
            if (used_temp_expr || kt.id() != temp_type_id) return false;
            kd.kind = CpuGroupedKeyDesc::TEMPORAL;
            kd.col_idx = static_cast<uint32_t>(
                TzdbCpuResolveStorageIndex(dt, scan.column_ids[temp_ts_slot]).GetPrimaryIndex());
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
                TzdbCpuResolveStorageIndex(dt, scan.column_ids[src]).GetPrimaryIndex());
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
        const TzdbCpuAggregateSpec &ga = plan.grouped_aggregates[a];
        const int32_t k = static_cast<int32_t>(ga.kind);
        if (k != static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR) &&
            k != static_cast<int32_t>(TzdbCpuAggKind::COUNT_VALUE) &&
            k != static_cast<int32_t>(TzdbCpuAggKind::SUM) && k != static_cast<int32_t>(TzdbCpuAggKind::AVG) &&
            k != static_cast<int32_t>(TzdbCpuAggKind::MIN) && k != static_cast<int32_t>(TzdbCpuAggKind::MAX)) {
            return false;
        }
        int32_t cidx = -1;
        if (k != static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR)) {
            if (ga.input_index < 0 ||
                static_cast<idx_t>(ga.input_index) >= scan.output_types.size() ||
                static_cast<idx_t>(ga.input_index) >= scan.column_ids.size() ||
                scan.column_ids[ga.input_index].IsVirtualColumn() ||
                !IsCpuSupportedFixedType(scan.output_types[ga.input_index])) {
                return false;
            }
            cidx = static_cast<int32_t>(
                TzdbCpuResolveStorageIndex(dt, scan.column_ids[ga.input_index])
                    .GetPrimaryIndex());
            info.all_cols.push_back(static_cast<uint32_t>(cidx));
        }
        info.agg_kinds.push_back(k);
        info.agg_cids.push_back(cidx);
        info.agg_result_types.push_back(ga.result_type);
    }

    const idx_t agg_off = plan.GroupedAggregateSourceOffset();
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

bool IsShape2GroupedEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                                    const TzdbCpuPlan &plan, bool gpu_ready,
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


} // namespace tzdb_cpu_detail

using namespace tzdb_cpu_detail;

// ============================================================================
// Public Entry Points
// ============================================================================

bool IsSmallTzdbCpuPlanEligible(ClientContext &context, const TzdbCpuPlan &plan,
                                TenzzaExecutionMode mode) {
    CpuPlanPruneHandoff &slot = GetPlanHandoffSlot();
    slot.Reset();

    if (!CpuFastPathEnabled()) return false;
    // Only route in AUTO mode (explicit GPU / forced-variant / explicit CPU device
    // tests keep their exact execution paths).
    if (mode != TenzzaExecutionMode::AUTO) return false;
    if (!KernelSelector::ActiveForcedVariantEnv().empty()) return false;
    if (NormalizeTenzzaDevice(GetTenzzaDevice(context)) == "cpu") return false;
    if (GetTenzzaFusionPolicy(context) == TenzzaFusionPolicy::ON) {
        return false;
    }
    if (!QuickStructuralPrecheck(plan)) return false;

    DuckTableEntry *dt = nullptr;
    std::shared_ptr<TzdbTableHandle> tz;
    if (!ResolveTzdbTable(context, plan, dt, tz)) return false;

    // Lock-free atomic readiness check (zero dlopen / zero GPU driver touch): when GPU is
    // already warm, gpu_init_cost == 0 and only sub-millisecond plans stay on CPU.
    const bool gpu_ready =
        !CpuFastPathForceColdBudgets() && NativeEngineBackend::IsFastScanReadyNow();

    auto commit_handoff = [&]() {
        slot.plan_ptr = &plan;
        slot.ctx_ptr = &context;
        slot.storage_ptr = &dt->GetStorage();
        slot.kind = plan.kind;
        slot.table_hash = tz->table_hash();
        slot.plan_fingerprint = ComputePlanFingerprint(plan);
        slot.tz_weak = tz;
    };

    if (plan.kind == TzdbCpuPlanKind::UNGROUPED_AGGREGATE_SCAN ||
        plan.kind == TzdbCpuPlanKind::LINEAR_AGGREGATE_SCAN) {
        uint64_t work_bytes = 0ULL;
        if (IsShape1UngroupedEligible(*dt, *tz, plan, gpu_ready, work_bytes, slot)) {
            commit_handoff();
            if (CpuFastPathTraceEnabled()) {
                std::fprintf(stderr,
                             "TENZZA_TZDB_CPU_TRACE eligible=1 shape=1_ungrouped gpu_ready=%d work_bytes=%llu\n",
                             gpu_ready ? 1 : 0, static_cast<unsigned long long>(work_bytes));
            }
            return true;
        }
        slot.Reset();
        return false;
    }
    if (plan.kind == TzdbCpuPlanKind::GROUPED_AGGREGATE_SCAN) {
        if (IsShape2GroupedEligible(*dt, *tz, plan, gpu_ready, slot)) {
            commit_handoff();
            if (CpuFastPathTraceEnabled()) {
                std::fprintf(stderr,
                             "TENZZA_TZDB_CPU_TRACE eligible=1 shape=2_grouped gpu_ready=%d surv_rgs=%zu surv_rows=%llu\n",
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
    if (plan.kind == TzdbCpuPlanKind::FILTERED_SCAN) {
        if (IsShape3FilteredEligible(*dt, *tz, plan, gpu_ready, slot)) {
            commit_handoff();
            if (CpuFastPathTraceEnabled()) {
                std::fprintf(stderr,
                             "TENZZA_TZDB_CPU_TRACE eligible=1 shape=3_filtered gpu_ready=%d\n",
                             gpu_ready ? 1 : 0);
            }
            return true;
        }
        slot.Reset();
        return false;
    }
    if (plan.kind == TzdbCpuPlanKind::ORDERED_FILTERED_SCAN && !plan.ordered_sort_keys.empty()) {
        if (plan.ordered_sort_keys[0].type.id() != LogicalTypeId::VARCHAR) {
            if (IsShape4FixedTopKEligible(*dt, *tz, plan, gpu_ready, slot)) {
                commit_handoff();
                if (CpuFastPathTraceEnabled()) {
                    std::fprintf(stderr,
                                 "TENZZA_TZDB_CPU_TRACE eligible=1 shape=4_fixed_topk gpu_ready=%d\n",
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

bool TryExecuteSmallTzdbOnCpu(ExecutionContext &context, const TzdbCpuPlan &plan,
                              DataChunk &chunk, TzdbCpuSourceState &state,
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

    if (plan.kind == TzdbCpuPlanKind::UNGROUPED_AGGREGATE_SCAN ||
        plan.kind == TzdbCpuPlanKind::LINEAR_AGGREGATE_SCAN) {
        if (state.emitted) {
            chunk.SetCardinality(0);
            out_result = SourceResultType::FINISHED;
            return true;
        }
        state.emitted = true;
        out_result = SourceResultType::FINISHED;
        return ExecuteShape1Ungrouped(context, *dt, *tz, plan, chunk, state, handoff_ptr);
    }
    if (plan.kind == TzdbCpuPlanKind::GROUPED_AGGREGATE_SCAN) {
        return ExecuteShape2Grouped(context, *dt, *tz, plan, chunk, state, out_result, handoff_ptr);
    }
    if (plan.kind == TzdbCpuPlanKind::FILTERED_SCAN) {
        return ExecuteShape3Filtered(context, *dt, *tz, plan, chunk, state, out_result, handoff_ptr);
    }
    if (plan.kind == TzdbCpuPlanKind::ORDERED_FILTERED_SCAN) {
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

#else // !TENZZA_PACKED_VARCHAR_130

bool IsSmallTzdbCpuPlanEligible(ClientContext &, const TzdbCpuPlan &, TenzzaExecutionMode) {
    return false;
}

bool TryExecuteSmallTzdbOnCpu(ExecutionContext &, const TzdbCpuPlan &, DataChunk &,
                              TzdbCpuSourceState &, SourceResultType &) {
    return false;
}

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
