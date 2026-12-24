// SPDX-License-Identifier: Apache-2.0
// Private device-and-host helpers shared exclusively among the native GPU
// multi-variant grouped aggregation translation units (A0..A8).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "expr/expr_vm_device_eval.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "ops/agg/grouped_agg_variance.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"
#include "runtime/device_table.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>

namespace tenzza::agg {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint32_t kEmptyRowId = 0xFFFFFFFFu;
constexpr uint64_t kEmptyEntryU64 = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t kEmptyInlineKey = kEmptyEntryU64;
constexpr uint32_t kInvalidGroupId = 0xFFFFFFFFu;
constexpr uint32_t kA1MaxDomain = 64u;
constexpr uint32_t kA2SmemCap = 256u;
constexpr uint32_t kA2TileRows = 2048u;
constexpr uint32_t kAggCombMaxSlots = 256u;
constexpr uint32_t kAggCombPoolWords = 2048u; // 16 KiB per-block SMEM combiner pool
constexpr uint32_t kAggCombMaxBlocks = 1024u;
constexpr uint32_t kAggCombMaxGroups = 4096u;
constexpr uint32_t kAggCombResetMissThresh = 160u;
constexpr uint32_t kInsertMaxBlocks = 2048u;
constexpr uint32_t kFusedCountCombSlots = 64u;
constexpr uint32_t kFusedMultiCombSlots = 64u;
constexpr uint32_t kFusedMultiAggMaxAggrs = 8u;
constexpr uint64_t kFusedMultiAggMaxCap = 1ULL << 24u;          // 16M slots max for per-slot SoA
constexpr uint64_t kFusedMultiAggMaxSoaBytes = 640ULL << 20u;   // 640 MiB cap for per-slot SoA

static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "64-bit ULL required");

// ---------------------------------------------------------------------------
// Host & Device Numeric / Alignment / Bitmask Helpers
// ---------------------------------------------------------------------------

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool CheckedMul(size_t a, size_t b, size_t &out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return false;
    out = a * b;
    return true;
}

inline bool CheckedAdd(size_t a, size_t b, size_t &out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return false;
    out = a + b;
    return true;
}

inline uint64_t NextPow2(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    v |= v >> 32u;
    return v + 1ULL;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items, uint32_t threads = kBlockThreads) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + static_cast<uint64_t>(threads) - 1ULL) / threads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

__host__ __device__ inline uint64_t NumBitmaskWords(uint64_t rows) {
    return (rows + 63ULL) >> 6u;
}

__host__ __device__ inline uint64_t WordTailMask(uint64_t w, uint64_t num_words, uint64_t n) {
    if (w + 1ULL < num_words) return ~0ULL;
    const uint64_t rem = n & 63ULL;
    return (rem == 0ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__host__ __device__ inline bool IsSignedIntDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64;
}

__host__ __device__ inline bool IsUnsignedIntDType(int32_t dt) {
    return dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64;
}

__host__ __device__ inline bool IsIntegerDType(int32_t dt) {
    return IsSignedIntDType(dt) || IsUnsignedIntDType(dt);
}

__host__ __device__ inline bool IsFloatDType(int32_t dt) {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

__host__ __device__ inline bool IsVarOrStdOp(int32_t op) {
    return op == TENZZA_AGG_OP_VAR_SAMP || op == TENZZA_AGG_OP_VAR_POP ||
           op == TENZZA_AGG_OP_STDDEV_SAMP || op == TENZZA_AGG_OP_STDDEV_POP;
}

__host__ __device__ inline bool IsMinMaxOp(int32_t op) {
    return op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX;
}

__host__ __device__ inline bool IsRowIdMinMaxDType(int32_t dt) {
    return dt == TENZZA_DTYPE_VARCHAR || dt == TENZZA_DTYPE_I128;
}

__host__ __device__ inline bool IsFixed64EncodableDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 ||
           dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_BOOL;
}

__host__ __device__ inline bool Is32BitOrNarrowerDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
           dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_F32;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_AGG_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_AGG_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_AGG_ERR_INVALID_ARG;
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// RAII Stream Fence, Bounded Scratch Tracker, & Device/Host Guards
// ---------------------------------------------------------------------------

struct GaggFenceEventPool {
    static constexpr size_t kMaxCachedEvents = 64u;
    std::mutex mu;
    std::vector<hipEvent_t> free_events;
};

inline GaggFenceEventPool &FenceEventPool() {
    static auto *pool = new GaggFenceEventPool();
    return *pool;
}

inline hipEvent_t AcquireFenceEvent(int dev_id) {
    if (dev_id == 0) {
        auto &pool = FenceEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (!pool.free_events.empty()) {
            hipEvent_t ev = pool.free_events.back();
            pool.free_events.pop_back();
            return ev;
        }
    }
    hipEvent_t ev = nullptr;
    if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return nullptr;
    return ev;
}

inline void ReleaseFenceEvent(hipEvent_t ev, int dev_id) {
    if (ev == nullptr) return;
    if (dev_id == 0 && hipEventQuery(ev) == hipSuccess) {
        auto &pool = FenceEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (pool.free_events.size() < GaggFenceEventPool::kMaxCachedEvents) {
            pool.free_events.push_back(ev);
            return;
        }
    } else {
        (void)hipGetLastError();
    }
    (void)hipEventDestroy(ev);
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    hipEvent_t ev_extra = nullptr;
    int dev_id = -1;
    bool Wait(hipStream_t stream, hipStream_t extra_src = nullptr) {
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess) dev_id = cur;
        ev = AcquireFenceEvent(dev_id);
        if (ev == nullptr) return false;
        if (HipFail(hipEventRecord(ev, nullptr)) ||
            HipFail(hipStreamWaitEvent(stream, ev, 0u))) {
            return false;
        }
        if (extra_src != nullptr && extra_src != stream) {
            ev_extra = AcquireFenceEvent(dev_id);
            if (ev_extra == nullptr) return false;
            if (HipFail(hipEventRecord(ev_extra, extra_src)) ||
                HipFail(hipStreamWaitEvent(stream, ev_extra, 0u))) {
                return false;
            }
        }
        return true;
    }
    ~DefaultStreamFence() {
        if (ev_extra != nullptr) {
            ReleaseFenceEvent(ev_extra, dev_id);
            ev_extra = nullptr;
        }
        if (ev != nullptr) {
            ReleaseFenceEvent(ev, dev_id);
            ev = nullptr;
        }
    }
};

// RAII safety guard: ensures async device work on `stream` completes before earlier-constructed
// DeviceBufs in the same scope are freed on any early return path.
struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    bool active = false;
    void Arm(hipStream_t s) {
        stream = s;
        active = true;
    }
    void Disarm() { active = false; }
    ~StreamSyncGuard() {
        if (active && stream != nullptr) (void)hipStreamSynchronize(stream);
    }
};

struct ScratchBudgetTracker {
    uint64_t budget_bytes = 0ULL; // 0 = unbounded
    uint64_t current_bytes = 0ULL;
    uint64_t peak_bytes = 0ULL;

    bool CanReserve(uint64_t bytes) const {
        if (budget_bytes == 0ULL) return true;
        if (bytes > budget_bytes || current_bytes > budget_bytes - bytes) return false;
        return true;
    }

    bool Reserve(uint64_t bytes) {
        if (!CanReserve(bytes)) return false;
        current_bytes += bytes;
        if (current_bytes > peak_bytes) peak_bytes = current_bytes;
        return true;
    }

    void Release(uint64_t bytes) {
        current_bytes = (bytes >= current_bytes) ? 0ULL : (current_bytes - bytes);
    }

    void RecordUsed(uint64_t bytes) {
        if (bytes > peak_bytes) peak_bytes = bytes;
    }
};

// Cached per-device total VRAM lookup (eliminates per-query hipMemGetInfo driver thunks when
// tracker.budget_bytes == 0; calls hipMemGetInfo at most once per device ID).
inline uint64_t CachedDeviceTotalVramBytes(int32_t device_id = -1) {
    static std::atomic<uint64_t> s_total_bytes[64]{};
    int32_t dev = device_id;
    if (dev < 0) {
        int cur = 0;
        if (HipFail(hipGetDevice(&cur))) cur = 0;
        dev = cur;
    }
    if (dev >= 0 && dev < 64) {
        const uint64_t cached = s_total_bytes[dev].load(std::memory_order_relaxed);
        if (cached > 0ULL) return cached;
    }
    size_t free_b = 0u;
    size_t total_b = 0u;
    if (HipFail(hipMemGetInfo(&free_b, &total_b)) || total_b == 0u) {
        return 0ULL;
    }
    const uint64_t tb = static_cast<uint64_t>(total_b);
    if (dev >= 0 && dev < 64) {
        s_total_bytes[dev].store(tb, std::memory_order_relaxed);
    }
    return tb;
}

// Cached per-device L2 cache size lookup (calls hipDeviceGetAttribute at most once per device ID).
inline uint64_t CachedDeviceL2CacheBytes(int32_t device_id = -1) {
    static std::atomic<uint64_t> s_l2_bytes[64]{};
    int32_t dev = device_id;
    if (dev < 0) {
        int cur = 0;
        if (HipFail(hipGetDevice(&cur))) cur = 0;
        dev = cur;
    }
    if (dev >= 0 && dev < 64) {
        const uint64_t cached = s_l2_bytes[dev].load(std::memory_order_relaxed);
        if (cached > 0ULL) return cached;
    }
    int l2_val = 0;
    if (HipFail(hipDeviceGetAttribute(&l2_val, hipDeviceAttributeL2CacheSize, dev)) ||
        l2_val <= 0) {
        return 0ULL;
    }
    const uint64_t l2b = static_cast<uint64_t>(l2_val);
    if (dev >= 0 && dev < 64) {
        s_l2_bytes[dev].store(l2b, std::memory_order_relaxed);
    }
    return l2b;
}

struct DeviceBuf {
    void *ptr = nullptr;
    size_t bytes = 0u;
    int32_t device_id = 0;
    ScratchBudgetTracker *tracker = nullptr;
    hipStream_t bound_stream = nullptr;
    bool stream_bound = false;

    DeviceBuf() = default;
    explicit DeviceBuf(hipStream_t s) noexcept : bound_stream(s), stream_bound(true) {}
    DeviceBuf(const DeviceBuf &) = delete;
    DeviceBuf &operator=(const DeviceBuf &) = delete;
    DeviceBuf(DeviceBuf &&o) noexcept
        : ptr(o.ptr),
          bytes(o.bytes),
          device_id(o.device_id),
          tracker(o.tracker),
          bound_stream(o.bound_stream),
          stream_bound(o.stream_bound) {
        o.ptr = nullptr;
        o.bytes = 0u;
        o.device_id = 0;
        o.tracker = nullptr;
        o.bound_stream = nullptr;
        o.stream_bound = false;
    }
    DeviceBuf &operator=(DeviceBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            bytes = o.bytes;
            device_id = o.device_id;
            tracker = o.tracker;
            bound_stream = o.bound_stream;
            stream_bound = o.stream_bound;
            o.ptr = nullptr;
            o.bytes = 0u;
            o.device_id = 0;
            o.tracker = nullptr;
            o.bound_stream = nullptr;
            o.stream_bound = false;
        }
        return *this;
    }
    ~DeviceBuf() { Reset(); }

    // Rebinds stream association, syncing the old stream first if a live buffer
    // is currently bound to a different stream.
    void BindStream(hipStream_t s) noexcept {
        if (ptr != nullptr && stream_bound && bound_stream != s) {
            tenzza::runtime::SyncStreamOnDevice(device_id, bound_stream);
        }
        bound_stream = s;
        stream_bound = true;
    }

    bool Alloc(size_t nbytes, ScratchBudgetTracker *trk = nullptr) {
        Reset();
        const size_t req = (nbytes == 0u) ? kScratchAlign : AlignUp(nbytes);
        if (trk && !trk->Reserve(static_cast<uint64_t>(req))) return false;
        int cur_dev = 0;
        if (HipFail(hipGetDevice(&cur_dev)) || cur_dev < 0) cur_dev = 0;
        const int32_t dev_id = static_cast<int32_t>(cur_dev);
        void *p = nullptr;
        if (tenzza_device_alloc(static_cast<uint64_t>(req), &p, dev_id) != TENZZA_PRIM_OK ||
            p == nullptr) {
            if (trk) trk->Release(static_cast<uint64_t>(req));
            return false;
        }
        ptr = p;
        bytes = req;
        device_id = dev_id;
        tracker = trk;
        return true;
    }

    bool Alloc(size_t nbytes, ScratchBudgetTracker *trk, hipStream_t s) {
        Reset();
        bound_stream = s;
        stream_bound = true;
        return Alloc(nbytes, trk);
    }

    void Reset() noexcept {
        if (ptr != nullptr) {
            void *p = ptr;
            const int32_t dev = device_id;
            ptr = nullptr;
            if (stream_bound) {
                (void)tenzza::runtime::DeviceFreeOnStream(p, dev, bound_stream);
            } else {
                (void)tenzza_device_free(p, dev);
            }
        }
        if (tracker != nullptr && bytes > 0u) {
            tracker->Release(static_cast<uint64_t>(bytes));
        }
        bytes = 0u;
        device_id = 0;
        tracker = nullptr;
    }

    template <typename T>
    T *As() const {
        return static_cast<T *>(ptr);
    }
};

struct PinnedHostBuf {
    void *ptr = nullptr;
    size_t bytes = 0u;

    PinnedHostBuf() = default;
    PinnedHostBuf(const PinnedHostBuf &) = delete;
    PinnedHostBuf &operator=(const PinnedHostBuf &) = delete;
    ~PinnedHostBuf() { Reset(); }

    bool Alloc(size_t nbytes) {
        Reset();
        const size_t req = (nbytes == 0u) ? 64u : AlignUp(nbytes, 64u);
        void *p = nullptr;
        if (HipFail(hipHostMalloc(&p, req))) return false;
        ptr = p;
        bytes = req;
        return true;
    }

    void Reset() {
        if (ptr != nullptr) {
            (void)hipHostFree(ptr);
            ptr = nullptr;
        }
        bytes = 0u;
    }

    template <typename T>
    T *As() const {
        return static_cast<T *>(ptr);
    }
};

// Immortal pool of reusable 64 KiB pinned host staging slabs + events for async small H2D/D2H
// transfers on device 0 without per-query hipHostMalloc/hipHostFree or blocking hipMemcpy.
struct GaggPinnedStageSlot {
    uint8_t *buf = nullptr;
    hipEvent_t ev = nullptr;
    bool in_use = false;
    bool has_event = false;
};

struct GaggPinnedStagePool {
    static constexpr size_t kNumSlots = 8u;
    static constexpr size_t kSlotBytes = 65536u;
    std::mutex mu;
    GaggPinnedStageSlot slots[kNumSlots]{};
    size_t rr_cursor = 0u;
};

inline GaggPinnedStagePool &PinnedStagePool() {
    static auto *pool = new GaggPinnedStagePool();
    return *pool;
}

inline int AcquireGaggPinnedStageSlot(uint8_t **buf_out, hipEvent_t *ev_out) {
    auto &pool = PinnedStagePool();
    int picked = -1;
    hipEvent_t wait_ev = nullptr;
    bool need_alloc = false;
    {
        std::lock_guard<std::mutex> lk(pool.mu);
        for (size_t k = 0u; k < GaggPinnedStagePool::kNumSlots; ++k) {
            const size_t idx = (pool.rr_cursor + k) % GaggPinnedStagePool::kNumSlots;
            auto &s = pool.slots[idx];
            if (s.in_use || s.buf == nullptr) continue;
            if (!s.has_event) {
                s.in_use = true;
                pool.rr_cursor = (idx + 1u) % GaggPinnedStagePool::kNumSlots;
                *buf_out = s.buf;
                *ev_out = s.ev;
                return static_cast<int>(idx);
            }
            const hipError_t eq = hipEventQuery(s.ev);
            if (eq == hipSuccess) {
                s.has_event = false;
                s.in_use = true;
                pool.rr_cursor = (idx + 1u) % GaggPinnedStagePool::kNumSlots;
                *buf_out = s.buf;
                *ev_out = s.ev;
                return static_cast<int>(idx);
            }
            if (eq == hipErrorNotReady) {
                ClearHipNotReadyLastError();
            }
        }
        for (size_t k = 0u; k < GaggPinnedStagePool::kNumSlots; ++k) {
            const size_t idx = (pool.rr_cursor + k) % GaggPinnedStagePool::kNumSlots;
            auto &s = pool.slots[idx];
            if (!s.in_use && s.buf == nullptr) {
                s.in_use = true;
                pool.rr_cursor = (idx + 1u) % GaggPinnedStagePool::kNumSlots;
                picked = static_cast<int>(idx);
                need_alloc = true;
                break;
            }
        }
        if (picked < 0) {
            for (size_t k = 0u; k < GaggPinnedStagePool::kNumSlots; ++k) {
                const size_t idx = (pool.rr_cursor + k) % GaggPinnedStagePool::kNumSlots;
                auto &s = pool.slots[idx];
                if (!s.in_use && s.buf != nullptr) {
                    s.in_use = true;
                    wait_ev = s.has_event ? s.ev : nullptr;
                    s.has_event = false;
                    pool.rr_cursor = (idx + 1u) % GaggPinnedStagePool::kNumSlots;
                    picked = static_cast<int>(idx);
                    *buf_out = s.buf;
                    *ev_out = s.ev;
                    break;
                }
            }
        }
    }
    if (picked < 0) return -1;
    if (need_alloc) {
        uint8_t *p = nullptr;
        hipEvent_t e = nullptr;
        if (hipHostMalloc(&p, GaggPinnedStagePool::kSlotBytes) != hipSuccess || p == nullptr ||
            hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess || e == nullptr) {
            (void)hipGetLastError();
            if (e != nullptr) (void)hipEventDestroy(e);
            if (p != nullptr) (void)hipHostFree(p);
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.slots[picked].in_use = false;
            return -1;
        }
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.slots[picked].buf = p;
            pool.slots[picked].ev = e;
            pool.slots[picked].has_event = false;
        }
        *buf_out = p;
        *ev_out = e;
        return picked;
    }
    if (wait_ev != nullptr) {
        (void)hipEventSynchronize(wait_ev);
        (void)hipGetLastError();
    }
    return picked;
}

inline void ReleaseGaggPinnedStageSlot(int idx, bool has_pending_event) {
    if (idx < 0) return;
    auto &pool = PinnedStagePool();
    std::lock_guard<std::mutex> lk(pool.mu);
    pool.slots[idx].has_event = has_pending_event;
    pool.slots[idx].in_use = false;
}

inline bool StageH2DAsync(void *d_dst, const void *h_src, size_t nbytes, hipStream_t stream) {
    return tenzza::runtime::StageH2DAsync(d_dst, h_src, nbytes, -1, stream) == TENZZA_PRIM_OK;
}

inline bool StageD2HSync(void *h_dst, const void *d_src, size_t nbytes, hipStream_t stream) {
    if (nbytes == 0u) return true;
    int cur_dev = -1;
    if (nbytes <= GaggPinnedStagePool::kSlotBytes &&
        hipGetDevice(&cur_dev) == hipSuccess && cur_dev == 0) {
        uint8_t *pin = nullptr;
        hipEvent_t ev = nullptr;
        const int slot = AcquireGaggPinnedStageSlot(&pin, &ev);
        if (slot >= 0) {
            const bool fail =
                HipFail(hipMemcpyAsync(pin, d_src, nbytes, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream));
            if (!fail) std::memcpy(h_dst, pin, nbytes);
            ReleaseGaggPinnedStageSlot(slot, false);
            return !fail;
        }
    }
    return !HipFail(hipMemcpyAsync(h_dst, d_src, nbytes, hipMemcpyDeviceToHost, stream)) &&
           !HipFail(hipStreamSynchronize(stream));
}

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;

    BumpAlloc() = default;
    BumpAlloc(uint8_t *b, size_t c) : base(b), cap(c), off(0u) {}

    void Reset() { off = 0u; }

    void *AllocBytes(size_t nbytes) {
        const size_t aligned = AlignUp(nbytes == 0u ? kScratchAlign : nbytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }

    template <typename T>
    T *Alloc(size_t count) {
        size_t nbytes = 0u;
        return CheckedMul(count, sizeof(T), nbytes) ? static_cast<T *>(AllocBytes(nbytes)) : nullptr;
    }
};

inline bool SyncStream(hipStream_t stream) {
    return !HipFail(hipStreamSynchronize(stream));
}

inline bool SyncAndReset(hipStream_t stream, DeviceBuf &buf) {
    if (!buf.ptr) return true;
    if (!SyncStream(stream)) return false;
    buf.Reset();
    return true;
}

} // namespace tenzza::agg
