#include "expr/jit_codegen/cuda_hip_emitter.hpp"
#include "expr/jit_codegen/fused_agg_jit.hpp"
#include "expr/jit_codegen/jit_cache.hpp"
#include "runtime/workspace_policy.hpp"

#include "tenzza_expr_api.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

static_assert(TENZZA_EXPR_FLAG_USES_INT128 == (1u << 0));
static_assert(TENZZA_EXPR_FLAG_PRODUCES_VARCHAR == (1u << 1));
static_assert(TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS == (1u << 2));
static_assert((TENZZA_EXPR_FLAG_USES_INT128 & TENZZA_EXPR_FLAG_PRODUCES_VARCHAR) == 0u);
static_assert((TENZZA_EXPR_FLAG_USES_INT128 & TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS) == 0u);
static_assert((TENZZA_EXPR_FLAG_PRODUCES_VARCHAR & TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS) == 0u);
static_assert(sizeof(TenzzaExprProgramDesc) <= TENZZA_EXPR_MAX_PROGRAM_BYTES);
static_assert(offsetof(TenzzaExprProgramDesc, instructions) == 336u);

namespace {
using namespace tenzza::jit;

TenzzaExprProgramDesc Example() {
    TenzzaExprProgramDesc desc{};
    desc.num_inputs = 1;
    desc.num_instructions = 3;
    desc.max_live_regs = 3;
    desc.output_reg = 2;
    desc.output_dtype = TENZZA_DTYPE_I64;
    desc.instructions[0] = {TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 0, 0};
    desc.instructions[1] = {TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 987654321, 0};
    desc.instructions[2] = {TENZZA_EOP_ADD, 2, 0, 1, 0, TENZZA_DTYPE_I64, 2, 0, 0, 0};
    return desc;
}

void CheckShape() {
    auto desc = Example();
    TenzzaColumnView column{};
    column.dtype = desc.output_dtype;
    StructuralJitProgram shape{};
    LiteralBindings slots{};
    auto lower = [&] { return Lower(desc, &column, 1, desc.output_dtype, shape, slots); };
    assert(lower());
    const Signature original = shape.signature;
    assert(slots.count == 1 && slots.words[0] == 987654321);
    assert(shape.instructions[1].const_slot_idx == 0 && !shape.instructions[1].imm_i64);
    CudaHipEmitter backend;
    const JitSourceEmitter &emitter = backend;
    std::string source, entry, error;
    assert(emitter.Emit(shape, source, entry, error));
    assert(entry.starts_with("tenzza_jit_k_") && source.find(entry) != std::string::npos);
    for (auto token : {"extern \"C\"", "__global__", "d_const_slots", "d_abort_flag", "atomic"})
        assert(source.find(token) != std::string::npos);
    for (auto token : {"987654321", "#include", "store_table_hash", "store_col_idx", "SELECT ", "WHERE "})
        assert(source.find(token) == std::string::npos);
    desc.instructions[1].imm_i64 = -91;
    desc.instructions[1].imm_u64 = 42;
    column.store_table_hash = 101;
    column.store_col_idx = 4;
    column.row_count = 900;
    assert(lower() && shape.signature == original && slots.words[0] == uint64_t(-91));
    std::string next_source, next_entry;
    assert(emitter.Emit(shape, next_source, next_entry, error));
    assert(source == next_source && entry == next_entry);
    column.has_nulls = 1;
    assert(lower() && shape.signature != original);
    column.has_nulls = 0;
    desc.instructions[2].opcode = TENZZA_EOP_MULTIPLY;
    assert(lower() && shape.signature != original);
    column.storage_kind = TENZZA_STORAGE_FIXED_COMP_REF;
    assert(!lower());
    column.storage_kind = TENZZA_STORAGE_FLAT;
    desc.instructions[1].result_type = TENZZA_DTYPE_VARCHAR;
    assert(!lower());
    desc.num_instructions = kSlots + 1;
    assert(!lower());
}

void CheckBindings() {
    auto desc = Example();
    desc.num_inputs = 0;
    desc.num_instructions = 2;
    desc.output_reg = 1;
    desc.output_dtype = TENZZA_DTYPE_I128;
    desc.instructions[0] = desc.instructions[1];
    desc.instructions[0].dst_reg = 0;
    desc.instructions[1].result_type = TENZZA_DTYPE_I128;
    StructuralJitProgram shape{};
    LiteralBindings slots{};
    auto lower = [&] { return Lower(desc, nullptr, 0, desc.output_dtype, shape, slots); };
    assert(lower());
    const auto original = shape.signature;
    desc.instructions[1].imm_u64 = UINT64_MAX;
    desc.instructions[1].imm_i64 = 18;
    assert(lower() && shape.signature == original && slots.count == 2 && slots.wide);
    assert(slots.words[1] == 18 && slots.words[kSlots + 1] == UINT64_MAX);
    assert(!shape.instructions[1].imm_u64 && !shape.instructions[1].imm_i64);
    desc.output_dtype = desc.instructions[1].result_type = TENZZA_DTYPE_I64;
    desc.instructions[1].opcode = TENZZA_EOP_ROUND;
    assert(lower());
    const auto rounded = shape.signature;
    desc.instructions[1].imm_i64 = -2;
    assert(lower() && shape.signature == rounded && slots.words[1] == uint64_t(-2));
}

void CheckLifetime() {
    LruCache<int, int> cache(2);
    cache.Put(1, std::make_shared<int>(11));
    cache.Put(2, std::make_shared<int>(22));
    auto active = cache.Get(1);
    std::weak_ptr<int> observed = active;
    auto retired = cache.Put(3, std::make_shared<int>(33));
    assert(*retired == 22 && cache.Size() == 2 && !cache.Get(2));
    cache.Put(4, std::make_shared<int>(44));
    assert(!cache.Get(1) && !observed.expired());
    cache.Clear();
    assert(!cache.Size() && *active == 11);
    active.reset();
    assert(observed.expired());
}

void CheckAsyncCacheDedupDiskHitAndLifecycle() {
    using Cache = detail::AsyncFusedModuleCache<int, int, int>;

    // 1. Cold async miss is non-blocking, deduplicates concurrent requests, and warms LRU.
    {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool started = false;
        bool release = false;
        std::atomic<int> compile_calls{0};
        std::atomic<int> disk_calls{0};

        Cache cache(
            8u, 4u,
            [&](const int &, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                disk_calls.fetch_add(1, std::memory_order_relaxed);
                return {};
            },
            [&](const int &key, const int &payload,
                const std::atomic<bool> &) -> std::shared_ptr<int> {
                compile_calls.fetch_add(1, std::memory_order_relaxed);
                {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    started = true;
                    gate_cv.notify_all();
                    gate_cv.wait(lk, [&] { return release; });
                }
                return std::make_shared<int>(key * 100 + payload);
            });

        const auto t0 = std::chrono::steady_clock::now();
        assert(!cache.Acquire(1, 7, /*block=*/false));
        const auto cold_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
        assert(cold_ms < 50);

        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return started; });
        }

        // Duplicate async callers while key 1 is in flight must dedup with 0 extra compiles.
        for (int i = 0; i < 8; ++i) {
            assert(!cache.Acquire(1, 7, /*block=*/false));
        }
        auto mid = cache.Stats();
        assert(mid.async_enqueued == 1ULL);
        assert(mid.async_deduped == 8ULL);
        assert(compile_calls.load() == 1);

        // Concurrent sync waiter joins the same in-flight job without triggering a 2nd compile.
        std::shared_ptr<int> sync_res;
        std::thread waiter([&] { sync_res = cache.Acquire(1, 7, /*block=*/true); });
        while (cache.Stats().sync_waiters == 0u) {
            std::this_thread::yield();
        }

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release = true;
        }
        gate_cv.notify_all();
        waiter.join();

        assert(sync_res && *sync_res == 107);
        assert(cache.Stats().cache_hits == 0ULL);
        auto warm = cache.Acquire(1, 7, /*block=*/false);
        assert(warm && *warm == 107);
        assert(compile_calls.load() == 1);
        assert(disk_calls.load() == 1);
        auto st = cache.Stats();
        assert(st.cache_hits == 1ULL);
        assert(st.sync_waiters == 0u);
        assert(st.compile_succeeded == 1ULL);
        assert(st.resident_modules == 1u);
    }

    // 2. Warm persistent disk-cache hit is synchronous even when block=false (0 worker compiles).
    {
        std::atomic<int> disk_calls{0};
        std::atomic<int> compile_calls{0};
        Cache cache(
            8u, 4u,
            [&](const int &key, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                disk_calls.fetch_add(1, std::memory_order_relaxed);
                return (key == 42) ? std::make_shared<int>(4200) : std::shared_ptr<int>{};
            },
            [&](const int &, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                compile_calls.fetch_add(1, std::memory_order_relaxed);
                return std::make_shared<int>(9999);
            });

        auto m1 = cache.Acquire(42, 0, /*block=*/false);
        assert(m1 && *m1 == 4200);
        auto m2 = cache.Acquire(42, 0, /*block=*/false);
        assert(m2 && *m2 == 4200);
        auto st = cache.Stats();
        assert(disk_calls.load() == 1);
        assert(compile_calls.load() == 0);
        assert(st.disk_hits == 1ULL);
        assert(st.cache_hits == 1ULL);
        assert(st.async_enqueued == 0ULL);
        assert(st.resident_modules == 1u);
    }

    // 3. Bounded pending queue drops excess async misses while sync callers bypass & steal jobs.
    {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool k1_started = false;
        bool release_k1 = false;
        std::atomic<int> k2_compiles{0};

        Cache cache(
            8u, /*max_pending=*/2u,
            [](const int &, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                return {};
            },
            [&](const int &key, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                if (key == 1) {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    k1_started = true;
                    gate_cv.notify_all();
                    gate_cv.wait(lk, [&] { return release_k1; });
                } else if (key == 2) {
                    k2_compiles.fetch_add(1, std::memory_order_relaxed);
                }
                return std::make_shared<int>(key * 10);
            });

        assert(!cache.Acquire(1, 0, /*block=*/false));
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return k1_started; });
        }
        // Active worker (1) + queued key 2 (1) == max_pending (2) -> key 3 dropped immediately.
        assert(!cache.Acquire(2, 0, /*block=*/false));
        assert(!cache.Acquire(3, 0, /*block=*/false));
        assert(cache.Stats().async_dropped_full == 1ULL);

        // Forced sync key 4 compiles inline without being blocked or dropped by full async queue.
        auto m4 = cache.Acquire(4, 0, /*block=*/true);
        assert(m4 && *m4 == 40);

        // Forced sync key 2 steals queued job from pending_ and compiles once without waiting on key 1.
        auto m2 = cache.Acquire(2, 0, /*block=*/true);
        assert(m2 && *m2 == 20);
        assert(k2_compiles.load() == 1);

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_k1 = true;
        }
        gate_cv.notify_all();
        auto m1 = cache.Acquire(1, 0, /*block=*/true);
        assert(m1 && *m1 == 10);
        assert(k2_compiles.load() == 1);
    }

    // 4. Compile failures are cached negatively (no infinite recompile storm).
    {
        std::atomic<int> fail_calls{0};
        Cache cache(
            8u, 4u,
            [](const int &, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                return {};
            },
            [&](const int &, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                fail_calls.fetch_add(1, std::memory_order_relaxed);
                return {};
            });

        assert(!cache.Acquire(9, 0, /*block=*/true));
        assert(!cache.Acquire(9, 0, /*block=*/false));
        assert(!cache.Acquire(9, 0, /*block=*/true));
        assert(fail_calls.load() == 1);
        auto st = cache.Stats();
        assert(st.compile_failed == 1ULL);
        assert(st.cache_hits == 2ULL);
        assert(st.resident_modules == 0u);
    }

    // 5. Generation-safe Clear() + safe destruction while async work is in flight (zero leaks/hangs).
    {
        std::weak_ptr<int> leaked_probe;
        std::atomic<bool> saw_stopping{false};
        {
            std::mutex gate_mu;
            std::condition_variable gate_cv;
            bool k1_started = false;
            bool release_k1 = false;
            bool k5_started = false;

            Cache cache(
                8u, 4u,
                [](const int &, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                    return {};
                },
                [&](const int &key, const int &,
                    const std::atomic<bool> &stopping) -> std::shared_ptr<int> {
                    if (key == 1) {
                        std::unique_lock<std::mutex> lk(gate_mu);
                        k1_started = true;
                        gate_cv.notify_all();
                        gate_cv.wait(lk, [&] { return release_k1 || stopping.load(); });
                    } else if (key == 5) {
                        {
                            std::lock_guard<std::mutex> lk(gate_mu);
                            k5_started = true;
                        }
                        gate_cv.notify_all();
                        while (!stopping.load(std::memory_order_acquire)) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                        saw_stopping.store(true, std::memory_order_release);
                        return {};
                    }
                    auto mod = std::make_shared<int>(key);
                    if (key == 77) leaked_probe = mod;
                    return mod;
                });

            auto keep = cache.Acquire(77, 0, /*block=*/true);
            assert(keep && *keep == 77);
            keep.reset();
            assert(!leaked_probe.expired());

            // Clear() while key 1 is compiling must NOT allow pre-clear job 1 to repopulate LRU.
            assert(!cache.Acquire(1, 0, /*block=*/false));
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&] { return k1_started; });
            }
            assert(!cache.Acquire(2, 0, /*block=*/false));
            cache.Clear();
            assert(leaked_probe.expired());
            assert(cache.Stats().resident_modules == 0u);

            {
                std::lock_guard<std::mutex> lk(gate_mu);
                release_k1 = true;
            }
            gate_cv.notify_all();

            // Enqueue key 5 which spins until stopping_==true, plus key 6 queued behind it;
            // exiting scope destroys `cache` and must cleanly set stopping_, cancel key 6, & join.
            assert(!cache.Acquire(5, 0, /*block=*/false));
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&] { return k5_started; });
            }
            assert(cache.Stats().resident_modules == 0u);
            assert(!cache.Acquire(6, 0, /*block=*/false));
        }
        assert(saw_stopping.load(std::memory_order_acquire));
        assert(leaked_probe.expired());
    }

    // 6. Bounded process-exit StopWorkerForExit(true) must never deadlock when a background
    //    compile is trapped inside an external library during LIFO atexit teardown, while
    //    StopWorkerForExit(false) still performs a full deterministic join.
    {
        std::mutex stuck_mu;
        std::condition_variable stuck_cv;
        bool stuck_started = false;
        bool release_stuck = false;
        bool stuck_returned = false;

        Cache cache(
            8u, 4u,
            [](const int &, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                return {};
            },
            [&](const int &key, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                if (key == 101) {
                    std::unique_lock<std::mutex> lk(stuck_mu);
                    stuck_started = true;
                    stuck_cv.notify_all();
                    // Intentionally ignore `stopping` to simulate a worker stuck in external NVRTC.
                    stuck_cv.wait(lk, [&] { return release_stuck; });
                    stuck_returned = true;
                    stuck_cv.notify_all();
                    return {};
                }
                return std::make_shared<int>(key);
            });

        assert(!cache.Acquire(101, 0, /*block=*/false));
        {
            std::unique_lock<std::mutex> lk(stuck_mu);
            stuck_cv.wait(lk, [&] { return stuck_started; });
        }

        const auto t0 = std::chrono::steady_clock::now();
        cache.StopWorkerForExit(/*bounded_for_process_exit=*/true, std::chrono::milliseconds(150));
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0)
                .count();
        assert(elapsed_ms >= 100 && elapsed_ms < 2500);
        // Second bounded call must be a safe no-op (idempotent).
        cache.StopWorkerForExit(/*bounded_for_process_exit=*/true, std::chrono::milliseconds(150));

        // Release the simulated blocked worker, then use unbounded StopWorkerForExit(false) so
        // stack destruction strictly happens-after `worker_exited_ == true` (zero UAF/TSan race).
        {
            std::lock_guard<std::mutex> lk(stuck_mu);
            release_stuck = true;
        }
        stuck_cv.notify_all();
        {
            std::unique_lock<std::mutex> lk(stuck_mu);
            stuck_cv.wait(lk, [&] { return stuck_returned; });
        }
        cache.StopWorkerForExit(/*bounded_for_process_exit=*/false);
        assert(cache.Stats().pending_jobs == 0u);
    }

    // 7. Explicit unbounded StopWorkerForExit(false) deterministically joins an active worker.
    {
        std::mutex join_mu;
        std::condition_variable join_cv;
        bool worker_started = false;
        std::atomic<bool> worker_finished{false};

        Cache cache(
            8u, 4u,
            [](const int &, const int &, const std::atomic<bool> &) -> std::shared_ptr<int> {
                return {};
            },
            [&](const int &key, const int &,
                const std::atomic<bool> &stopping) -> std::shared_ptr<int> {
                if (key == 202) {
                    {
                        std::lock_guard<std::mutex> lk(join_mu);
                        worker_started = true;
                    }
                    join_cv.notify_all();
                    while (!stopping.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    worker_finished.store(true, std::memory_order_release);
                    return {};
                }
                return std::make_shared<int>(key);
            });

        assert(!cache.Acquire(202, 0, /*block=*/false));
        {
            std::unique_lock<std::mutex> lk(join_mu);
            join_cv.wait(lk, [&] { return worker_started; });
        }
        cache.StopWorkerForExit(/*bounded_for_process_exit=*/false);
        assert(worker_finished.load(std::memory_order_acquire));
        assert(cache.Stats().pending_jobs == 0u);
    }
}

void CheckDynamicPoolLimits() {
    using tenzza::runtime::workspace::ComputeDynamicPoolLimits;
    using tenzza::runtime::workspace::MiB;
    constexpr uint64_t GiB = 1024ULL * MiB;

    // 1. Backwards-compatible 6-arg call on 24 GiB dedicated GPU.
    {
        const auto lim = ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, 5ULL * GiB, 0ULL, 0ULL, 0ULL);
        assert(lim.max_cache_bytes == 4ULL * GiB);
        assert(lim.max_cache_bytes >= lim.warm_floor_bytes);
        assert(lim.max_block_bytes <= lim.max_cache_bytes);
    }

    // 2. 24 GiB WDDM/WSL2 host with 5.5 GiB external VRAM: keep cache ~3.0-3.5 GiB and total
    //    store (5 GiB) + cache + external (5.5 GiB) comfortably below 16 GiB WDDM wall.
    {
        const uint64_t ext = (55ULL * GiB) / 10ULL;
        const uint64_t store = 5ULL * GiB;
        const auto lim = ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, store, 0ULL, 0ULL, 0ULL, ext);
        assert(lim.max_cache_bytes >= 3ULL * GiB);
        assert(lim.max_cache_bytes <= (36ULL * GiB) / 10ULL);
        assert(store + lim.max_cache_bytes + ext < 15ULL * GiB);
        assert(lim.soft_vram_ceiling < 14ULL * GiB);
        assert(lim.phys_vram_ceiling <= (145ULL * GiB) / 10ULL);
        assert(lim.max_cache_bytes >= lim.warm_floor_bytes);
        assert(lim.max_block_bytes <= lim.max_cache_bytes);
    }

    // 3. 24 GiB dedicated Linux host with 0.5 GiB external VRAM stays at 4.0 GiB.
    {
        const auto lim =
            ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, 5ULL * GiB, 0ULL, 0ULL, 0ULL, 512ULL * MiB);
        assert(lim.max_cache_bytes == 4ULL * GiB);
    }

    // 4. 80 GiB GPU stays capped <= 4.0 GiB unless TENZZA_POOL_MAX_MB overrides it.
    {
        const auto lim =
            ComputeDynamicPoolLimits(80ULL * GiB, 0ULL, 10ULL * GiB, 0ULL, 0ULL, 0ULL, 512ULL * MiB);
        assert(lim.max_cache_bytes == 4ULL * GiB);
        const auto ovr =
            ComputeDynamicPoolLimits(80ULL * GiB, 0ULL, 10ULL * GiB, 0ULL, 8ULL * GiB, 0ULL, 512ULL * MiB);
        assert(ovr.max_cache_bytes == 8ULL * GiB);
    }

    // 5. Small GPUs, explicit budgets, and extreme external pressure never underflow.
    for (uint64_t cap : {1ULL * GiB, 2ULL * GiB, 4ULL * GiB}) {
        const auto lim = ComputeDynamicPoolLimits(cap, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL);
        assert(lim.max_cache_bytes >= lim.warm_floor_bytes);
        assert(lim.max_block_bytes <= lim.max_cache_bytes);
        const auto exp = ComputeDynamicPoolLimits(24ULL * GiB, cap, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL);
        assert(exp.soft_vram_ceiling <= cap);
        assert(exp.max_cache_bytes <= std::max<uint64_t>(exp.warm_floor_bytes, cap / 2ULL));
    }
    {
        const auto extreme =
            ComputeDynamicPoolLimits(24ULL * GiB, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 24ULL * GiB);
        assert(extreme.soft_vram_ceiling == 0ULL);
        assert(extreme.warm_floor_bytes == 0ULL);
        assert(extreme.max_cache_bytes == 0ULL);
        assert(extreme.max_block_bytes == 0ULL);
    }
}
}

int main() {
    CheckShape();
    CheckBindings();
    CheckLifetime();
    CheckAsyncCacheDedupDiskHitAndLifecycle();
    CheckDynamicPoolLimits();
    std::cout << "PASS: structural signatures, literal bindings, kernel source, LRU, async cache & pool limits\n";
}
