// SPDX-License-Identifier: Apache-2.0
// Internal shared parallel fixed-scan worker harness (strict -std=c++11).
#pragma once

#include "runtime/exec_shared_types.hpp"

#include "duckdb/parallel/task_scheduler.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <thread>
#include <vector>

namespace duckdb {
namespace tqex {

unsigned FixedScanWorkers(ExecutionContext &ctx, const NativeScanRuntimeState &runtime);
void TraceFixedScanReduce(const char *path, uint64_t count);

// The candidate owns a separate scan cursor. An exhausted bound leaves the
// general executor's snapshot and scan position available for a retry.
template <class Consume>
bool RunFixedScanWorkers(ExecutionContext &ctx, const NativeScanSpec &scan,
                         const NativeScanRuntimeState &runtime, unsigned workers, Consume consume,
                         TableFilterSet *filters = nullptr) {
    std::atomic<bool> stop{false};
    std::array<std::exception_ptr, tqex_fixed_scan_reduce::MaxWorkers> errors{};
    auto run = [&](unsigned worker) {
        try {
            auto *global = runtime.global_state.get();
            unique_ptr<LocalTableFunctionState> local;
            if (worker) {
                TableFunctionInitInput init(scan.bind_data.get(), scan.column_ids,
                                            scan.projection_ids, filters ? filters : scan.table_filters.get());
                local = scan.function.init_local(ctx, init, global);
            }
            TableFunctionInput input(scan.bind_data.get(), worker ? local.get() : runtime.local_state.get(),
                                     global);
            DataChunk chunk;
            chunk.Initialize(ctx.client, scan.output_types);
            auto next = [&]() {
                if (stop.load(std::memory_order_relaxed))
                    return false;
                chunk.Reset();
                scan.function.function(ctx.client, input, chunk);
                return chunk.size() != 0;
            };
            if (!consume(worker, chunk, next))
                stop.store(true, std::memory_order_relaxed);
        } catch (...) {
            errors[worker] = std::current_exception();
            stop.store(true, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(workers - 1);
    std::exception_ptr start_error;
    try {
        for (unsigned worker = 1; worker < workers; ++worker)
            threads.emplace_back(run, worker);
        run(0);
    } catch (...) {
        stop.store(true, std::memory_order_relaxed);
        start_error = std::current_exception();
    }
    for (auto &thread : threads)
        thread.join();
    if (start_error)
        std::rethrow_exception(start_error);
    for (const auto &error : errors)
        if (error)
            std::rethrow_exception(error);
    return !stop.load();
}

} // namespace tqex
} // namespace duckdb
