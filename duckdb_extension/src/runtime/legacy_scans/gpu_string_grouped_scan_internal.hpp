// SPDX-License-Identifier: Apache-2.0
// Internal shared helpers across resident GPU string & composite group-by scan TUs (strict -std=c++11).
#pragma once

#include "runtime/legacy_scans/legacy_scan_decl.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

bool GpuStrGroupIsFixedIntType(const LogicalType &t);
bool GpuStrGroupIsFullFixedResident(const tqex_gpu_store::GpuColumnStoreAPI *store,
                                    uint64_t th, uint64_t total_rows, uint32_t cidx);
bool GpuStrGroupIsFullStrResident(const tqex_gpu_store::GpuColumnStoreAPI *store,
                                  uint64_t th, uint64_t total_rows, uint32_t cidx);
int64_t GpuStrGroupReadFixedUnified(const UnifiedVectorFormat &f, idx_t j,
                                    const LogicalType &t);
void GpuStrGroupPruneByStringStats(RowGroupCollection &coll, idx_t str_cidx,
                                   bool require_nonempty, uint32_t positive_like_min_len,
                                   bool is_not_like,
                                   std::vector<tqex::RowGroupInfo> &surviving_inout,
                                   uint64_t &surviving_rows_inout,
                                   uint32_t &extra_pruned_out);
inline void GpuStrGroupPruneByStringStats(const tqex::RowGroupCollectionView &rg_view,
                                          idx_t str_cidx, bool require_nonempty,
                                          uint32_t positive_like_min_len, bool is_not_like,
                                          std::vector<tqex::RowGroupInfo> &surviving_inout,
                                          uint64_t &surviving_rows_inout,
                                          uint32_t &extra_pruned_out) {
    if (rg_view.IsTzdb()) {
        tqex::RowGroupPruner::PruneSurvivingByTzdbStringStats(
            *rg_view.Tzdb(), str_cidx, require_nonempty, positive_like_min_len, is_not_like,
            surviving_inout, surviving_rows_inout, extra_pruned_out);
        return;
    }
    if (!rg_view.Collection()) {
        extra_pruned_out = 0u;
        return;
    }
    GpuStrGroupPruneByStringStats(*rg_view.Collection(), str_cidx, require_nonempty,
                                  positive_like_min_len, is_not_like, surviving_inout,
                                  surviving_rows_inout, extra_pruned_out);
}

struct GpuStrGroupContainsRow {
    bool key_null;
    string key;
    bool min0_null;
    string min0;
    bool min1_null;
    string min1;
    uint64_t count;
    uint64_t distinct_cnt;
};

struct GpuStrGroupFlatStrPool {
    std::vector<char> bytes;
    std::vector<uint32_t> offs;
    std::vector<uint32_t> lens;
    std::vector<uint8_t> nulls;

    void Reserve(size_t n_rows, size_t est_bytes) {
        offs.reserve(n_rows);
        lens.reserve(n_rows);
        nulls.reserve(n_rows);
        bytes.reserve(est_bytes);
    }
    void Clear() {
        bytes.clear();
        offs.clear();
        lens.clear();
        nulls.clear();
    }
    void Push(const char *p, uint32_t len, bool is_null) {
        offs.push_back(static_cast<uint32_t>(bytes.size()));
        if (is_null) {
            lens.push_back(0u);
            nulls.push_back(1u);
        } else {
            lens.push_back(len);
            nulls.push_back(0u);
            if (len > 0u && p) {
                bytes.insert(bytes.end(), p, p + len);
            }
        }
    }
    size_t Size() const { return nulls.size(); }
};

struct GpuStrGroupArenaSpan {
    uint32_t worker_id;
    uint32_t off;
    uint32_t len;
    uint8_t is_null;
    uint8_t passed;
    GpuStrGroupArenaSpan() : worker_id(0u), off(0u), len(0u), is_null(1u), passed(0u) {}
};

struct GpuStrGroupRgSpan {
    uint32_t rg_idx;
    uint64_t row_start;
    uint32_t row_count;
};

struct GpuStrGroupLateRgWork {
    uint32_t rg_idx;
    uint32_t rid_begin;
    uint32_t rid_end;
};

// Scoped reusable worker pool (zero static/global threads, zero-alloc Run dispatch, cleanly
// joined in destructor) created right before the GPU filter so thread startup overlaps 100% with
// GPU execution and is shared across Phase 2 (l2) and Phase 3 (winning payload fetch).
struct GpuStrGroupScopedPool {
    size_t nw;
    vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    void (*job_fn)(void *, size_t);
    void *job_ctx;
    uint64_t gen;
    size_t remaining;
    bool exit_after_job;
    bool stop;

    explicit GpuStrGroupScopedPool(size_t n_threads)
        : nw(n_threads < 1u ? 1u : n_threads), job_fn(nullptr), job_ctx(nullptr), gen(0ULL),
          remaining(0u), exit_after_job(false), stop(false) {
        if (nw > 1u) {
            workers.reserve(nw - 1u);
            try {
                for (size_t t = 1u; t < nw; ++t) {
                    workers.emplace_back([this, t]() { WorkerLoop(t); });
                }
            } catch (...) {
                nw = workers.size() + 1u;
            }
        }
    }

    ~GpuStrGroupScopedPool() {
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_start.notify_all();
            for (size_t i = 0u; i < workers.size(); ++i) {
                if (workers[i].joinable()) workers[i].join();
            }
        }
    }

    void WorkerLoop(size_t tid) {
        uint64_t seen = 0ULL;
        for (;;) {
            void (*fn)(void *, size_t) = nullptr;
            void *ctx_ptr = nullptr;
            bool should_exit = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&]() { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
                fn = job_fn;
                ctx_ptr = job_ctx;
                should_exit = exit_after_job;
            }
            if (fn) fn(ctx_ptr, tid);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--remaining == 0u) {
                    cv_done.notify_one();
                }
            }
            if (should_exit) return;
        }
    }

    template <typename Fn>
    void Run(Fn &&fn, bool last_job = false) {
        if (workers.empty()) {
            fn(0u);
            return;
        }
        typedef typename std::remove_reference<Fn>::type FnT;
        FnT *fp = &fn;
        auto thunk = [](void *p, size_t tid) { (*static_cast<FnT *>(p))(tid); };
        {
            std::lock_guard<std::mutex> lk(mu);
            job_fn = thunk;
            job_ctx = static_cast<void *>(fp);
            exit_after_job = last_job;
            remaining = workers.size();
            ++gen;
        }
        cv_start.notify_all();
        fn(0u);
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return remaining == 0u; });
            job_fn = nullptr;
            job_ctx = nullptr;
            if (last_job) stop = true;
        }
    }
};

struct GpuStrGroupWinRowRef {
    uint32_t row_id;
    uint32_t win_grp;
    bool operator<(const GpuStrGroupWinRowRef &o) const {
        return row_id < o.row_id;
    }
};

int GpuStrGroupContainsEmitCb(void *u,
                              const uint8_t *key_bytes, uint32_t key_len, int32_t key_is_null,
                              const uint8_t *min0_bytes, uint32_t min0_len, int32_t min0_is_null,
                              const uint8_t *min1_bytes, uint32_t min1_len, int32_t min1_is_null,
                              uint64_t count, uint64_t distinct_cnt);
bool GpuStrGroupContainsBytes(const char *hay, size_t hlen,
                              const char *ned, size_t nlen);
bool GpuStrGroupBytesLess(const char *a, size_t alen,
                          const char *b, size_t blen);
int GpuStrGroupLateEmitKeyCb(void *u, uint32_t, const uint8_t *bytes, uint32_t len,
                             int32_t is_null);
bool GpuStrGroupBuildRgBucketsFromSpans(const std::vector<GpuStrGroupRgSpan> &spans,
                                        const uint32_t *sorted_rids, uint32_t n_rids,
                                        std::vector<GpuStrGroupLateRgWork> &out_work);
bool GpuStrGroupParallelFetchVarcharArena(
    ClientContext &ctx, DuckTableEntry &dt, RowGroupCollection &coll, DuckTransaction &tx,
    GpuStrGroupScopedPool &pool, const std::vector<GpuStrGroupLateRgWork> &rg_work,
    StorageIndex col_si, const uint32_t *sorted_rids, uint32_t n_rids, bool eval_like,
    const char *like_pat, size_t like_plen, bool like_neg, bool store_bytes,
    std::vector<std::vector<char>> &worker_bytes, std::vector<GpuStrGroupArenaSpan> &out_spans);
bool GpuStrGroupParallelFetchWinningPayloads(
    ClientContext &ctx, DuckTableEntry &dt, RowGroupCollection &coll, DuckTransaction &tx,
    GpuStrGroupScopedPool &pool, const std::vector<GpuStrGroupLateRgWork> &win_rg_work,
    const uint32_t *win_rids, const GpuStrGroupWinRowRef *win_refs, uint32_t n_win, size_t w_cnt,
    bool need_m0, StorageIndex m0_si, bool need_m1, StorageIndex m1_si, bool need_dist,
    StorageIndex dist_si, const LogicalType &dist_type,
    std::vector<GpuStrGroupContainsRow> &emitted, std::vector<int64_t> &dist_vals,
    std::vector<uint8_t> &dist_valids);

bool TryGpuContainsGrouped(ExecutionContext &ctx, const NativePlan &p,
                           TqexExecutionSourceStateShared &state, DataChunk &out,
                           DuckTableEntry &dt, uint64_t total_rows,
                           const tqex_gpu_store::GpuColumnStoreAPI *store);

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
