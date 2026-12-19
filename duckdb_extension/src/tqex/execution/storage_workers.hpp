// SPDX-License-Identifier: Apache-2.0
// CPU fan-out for cold column uploads, persistent readers and sparse loads.
#pragma once

#include "duckdb/common/file_system.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/storage/storage_info.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace duckdb {
namespace tqex {
namespace storage_workers {

// Mirrors tqex_fast_pool::kPinnedRingSlots. The device header also includes
// HIP declarations, so the host extension cannot include it.
constexpr size_t kUploadSlots = 4u;
constexpr size_t kVarcharWaveSlots = kUploadSlots / 2u;

// A nested column reader inherits the share of the thread running its column.
// No worker waits for another worker to return a slot while holding an upload lock.
inline size_t &CurrentShare() {
    static thread_local size_t share = 0u;
    return share;
}

inline size_t SessionLimit(ClientContext &ctx) {
    if (CurrentShare()) return CurrentShare();
    const int32_t requested = TaskScheduler::GetScheduler(ctx).NumberOfThreads();
    if (requested <= 1) return 1u;
    // DuckDB discovers the system/cgroup limit. Cache only that host limit.
    // Re-read the requesting scheduler and thread affinity on each cold load.
    static const size_t host_limit = [&]() -> size_t {
        try {
            return std::max<size_t>(1u, DBConfig::GetSystemMaxThreads(FileSystem::GetFileSystem(ctx)));
        } catch (...) {
            return std::max<size_t>(1u, std::thread::hardware_concurrency());
        }
    }();
    size_t limit = std::min<size_t>(host_limit, static_cast<size_t>(requested));
#if defined(__linux__)
    cpu_set_t mask;
    if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int count = CPU_COUNT(&mask);
        if (count > 0) limit = std::min<size_t>(limit, static_cast<size_t>(count));
    }
#endif
    return limit;
}

inline size_t ForRows(ClientContext &ctx, uint64_t rows) {
    return std::min<uint64_t>(SessionLimit(ctx), rows ? 1u + (rows - 1u) / DEFAULT_ROW_GROUP_SIZE : 1u);
}

inline size_t ForSegments(ClientContext &ctx, size_t groups, size_t requested) {
    if (groups < 4u || requested <= 1u) return 1u;
    return std::min<size_t>({SessionLimit(ctx), requested, groups / 2u + groups % 2u});
}

struct Team {
    size_t budget;
    size_t count;

    Team(size_t available, size_t jobs, size_t slots = kUploadSlots)
        : budget(std::max<size_t>(1u, available)), count(std::min({budget, jobs, slots})) {}

    // Inclusive of the column worker itself. Distribute any remainder once.
    size_t Share(size_t id) const {
        return budget / count + (id < budget % count ? 1u : 0u);
    }
};

inline Team ForSparse(ClientContext &ctx, size_t jobs) {
    // Each leaf uploads one row group, so bound both levels by the ring capacity.
    return Team(std::min(SessionLimit(ctx), kUploadSlots), jobs);
}

template <class Worker>
inline bool Run(const Team &team, std::atomic<bool> &failed, const Worker &worker) {
    auto run_one = [&](size_t i) {
        const size_t saved = CurrentShare();
        CurrentShare() = team.Share(i);
        try {
            worker(i);
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
        CurrentShare() = saved;
    };
    if (!team.count) return !failed.load(std::memory_order_acquire);
    std::vector<std::thread> threads;
    try {
        threads.reserve(team.count - 1u);
        for (size_t i = 1u; i < team.count; ++i) threads.emplace_back(run_one, i);
        run_one(0u);
    } catch (...) {
        failed.store(true, std::memory_order_release);
    }
    for (auto &thread : threads) thread.join();
    return !failed.load(std::memory_order_acquire);
}

template <class Worker>
inline bool Run(size_t count, std::atomic<bool> &failed, const Worker &worker) {
    return Run(Team(count, count, count), failed, worker);
}

} // namespace storage_workers
} // namespace tqex
} // namespace duckdb
