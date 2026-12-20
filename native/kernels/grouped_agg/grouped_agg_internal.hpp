// SPDX-License-Identifier: Apache-2.0
// Private device-and-host helpers shared exclusively among the zero-LibTorch
// multi-variant grouped aggregation translation units (A0..A8).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "expr_engine/expr_vm_device_eval.hpp"
#include "include/tqex_grouped_agg_v2_c_api.h"
#include "include/tqex_tcr_primitives_c_api.h"
#include "kernels/grouped_agg/grouped_agg_variance.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"
#include "src/tqex_gpu_column_store_internal.hpp"
#include "tcr/tcr_table.hpp"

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

namespace tqex_gagg {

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
    return dt == TQEX_TCR_I8 || dt == TQEX_TCR_I16 || dt == TQEX_TCR_I32 || dt == TQEX_TCR_I64;
}

__host__ __device__ inline bool IsUnsignedIntDType(int32_t dt) {
    return dt == TQEX_TCR_U8 || dt == TQEX_TCR_U16 || dt == TQEX_TCR_U32 || dt == TQEX_TCR_U64;
}

__host__ __device__ inline bool IsIntegerDType(int32_t dt) {
    return IsSignedIntDType(dt) || IsUnsignedIntDType(dt);
}

__host__ __device__ inline bool IsFloatDType(int32_t dt) {
    return dt == TQEX_TCR_F32 || dt == TQEX_TCR_F64;
}

__host__ __device__ inline bool IsVarOrStdOp(int32_t op) {
    return op == TQEX_GAGG_OP_VAR_SAMP || op == TQEX_GAGG_OP_VAR_POP ||
           op == TQEX_GAGG_OP_STDDEV_SAMP || op == TQEX_GAGG_OP_STDDEV_POP;
}

__host__ __device__ inline bool IsMinMaxOp(int32_t op) {
    return op == TQEX_GAGG_OP_MIN || op == TQEX_GAGG_OP_MAX;
}

__host__ __device__ inline bool IsRowIdMinMaxDType(int32_t dt) {
    return dt == TQEX_TCR_VARCHAR || dt == TQEX_TCR_I128;
}

__host__ __device__ inline bool IsFixed64EncodableDType(int32_t dt) {
    return dt == TQEX_TCR_I8 || dt == TQEX_TCR_I16 || dt == TQEX_TCR_I32 || dt == TQEX_TCR_I64 ||
           dt == TQEX_TCR_U8 || dt == TQEX_TCR_U16 || dt == TQEX_TCR_U32 || dt == TQEX_TCR_U64 ||
           dt == TQEX_TCR_F32 || dt == TQEX_TCR_F64 || dt == TQEX_TCR_BOOL;
}

__host__ __device__ inline bool Is32BitOrNarrowerDType(int32_t dt) {
    return dt == TQEX_TCR_I8 || dt == TQEX_TCR_I16 || dt == TQEX_TCR_I32 ||
           dt == TQEX_TCR_U8 || dt == TQEX_TCR_U16 || dt == TQEX_TCR_U32 ||
           dt == TQEX_TCR_BOOL || dt == TQEX_TCR_F32;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TQEX_GAGG_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TQEX_GAGG_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TQEX_GAGG_ERR_INVALID_ARG;
    return TQEX_GAGG_OK;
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

    DeviceBuf() = default;
    DeviceBuf(const DeviceBuf &) = delete;
    DeviceBuf &operator=(const DeviceBuf &) = delete;
    DeviceBuf(DeviceBuf &&o) noexcept
        : ptr(o.ptr), bytes(o.bytes), device_id(o.device_id), tracker(o.tracker) {
        o.ptr = nullptr;
        o.bytes = 0u;
        o.device_id = 0;
        o.tracker = nullptr;
    }
    DeviceBuf &operator=(DeviceBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            bytes = o.bytes;
            device_id = o.device_id;
            tracker = o.tracker;
            o.ptr = nullptr;
            o.bytes = 0u;
            o.device_id = 0;
            o.tracker = nullptr;
        }
        return *this;
    }
    ~DeviceBuf() { Reset(); }

    bool Alloc(size_t nbytes, ScratchBudgetTracker *trk = nullptr) {
        Reset();
        const size_t req = (nbytes == 0u) ? kScratchAlign : AlignUp(nbytes);
        if (trk && !trk->Reserve(static_cast<uint64_t>(req))) return false;
        int cur_dev = 0;
        if (HipFail(hipGetDevice(&cur_dev)) || cur_dev < 0) cur_dev = 0;
        const int32_t dev_id = static_cast<int32_t>(cur_dev);
        void *p = nullptr;
        if (tqex_tcr_device_alloc_v1(static_cast<uint64_t>(req), &p, dev_id) != TQEX_TCR_OK ||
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

    void Reset() {
        if (ptr != nullptr) {
            (void)tqex_tcr_device_free_v1(ptr, device_id);
            ptr = nullptr;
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
            if (!s.has_event || hipEventQuery(s.ev) == hipSuccess) {
                s.has_event = false;
                s.in_use = true;
                pool.rr_cursor = (idx + 1u) % GaggPinnedStagePool::kNumSlots;
                *buf_out = s.buf;
                *ev_out = s.ev;
                return static_cast<int>(idx);
            }
            (void)hipGetLastError();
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
    if (nbytes == 0u) return true;
    int cur_dev = -1;
    if (nbytes <= GaggPinnedStagePool::kSlotBytes &&
        hipGetDevice(&cur_dev) == hipSuccess && cur_dev == 0) {
        uint8_t *pin = nullptr;
        hipEvent_t ev = nullptr;
        const int slot = AcquireGaggPinnedStageSlot(&pin, &ev);
        if (slot >= 0) {
            std::memcpy(pin, h_src, nbytes);
            if (HipFail(hipMemcpyAsync(d_dst, pin, nbytes, hipMemcpyHostToDevice, stream))) {
                ReleaseGaggPinnedStageSlot(slot, false);
                return false;
            }
            const bool recorded = !HipFail(hipEventRecord(ev, stream));
            if (!recorded) {
                (void)hipStreamSynchronize(stream);
            }
            ReleaseGaggPinnedStageSlot(slot, recorded);
            return true;
        }
    }
    return !HipFail(hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, stream)) &&
           !HipFail(hipStreamSynchronize(stream));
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

// ---------------------------------------------------------------------------
// Device-Copyable Column, Key, Aggregate, & Partial State Descriptors
// ---------------------------------------------------------------------------

struct GaggFlexVarcharRef {
    tqex_gpu_store_internal::FlexStrColDev flex{};
    // Strictly per-query ephemeral LocalDict entry hashes/lengths (owned by GaggResolvedContext,
    // freed automatically when the query completes; zero cross-query store state).
    const uint64_t *d_ephemeral_dict_h64 = nullptr;
    const uint32_t *d_ephemeral_dict_len = nullptr;
    const uint32_t *d_ephemeral_seg_dict_base = nullptr;
    uint32_t ephemeral_num_segs = 0u;
    uint32_t _pad = 0u;
};

struct GaggDeviceCol {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    const GaggFlexVarcharRef *d_flex;
    uint64_t row_count;
    uint64_t byte_count;
    int16_t dtype;
    uint8_t val_transform;   // TqexGroupAggValTransform (0=identity, 1=char_len, 2=octet_len)
    uint8_t _pad_col;
    uint8_t has_nulls;
    uint8_t valid_is_u8;     // 1 = valid_u8 (1B/row from GpuFixedCol), 0 = valid_bits bitmask
    uint8_t fixed_width;     // 0 = flat native dtype width; 1/2/4/8 = GpuFixedCol storage width
    uint8_t is_flex_varchar; // 1 = resident FlexStrColDev wrapper at *d_flex
};
static_assert(sizeof(GaggDeviceCol) == 72u, "GaggDeviceCol size must stay compact");

inline GaggDeviceCol MakeDeviceCol(const TqexTcrColumnView &v) {
    GaggDeviceCol c{};
    c.data = v.data;
    c.offsets = v.offsets;
    c.lengths = v.lengths;
    c.valid_bits = v.valid_bits;
    c.valid_u8 = nullptr;
    c.d_flex = nullptr;
    c.row_count = v.row_count;
    c.byte_count = v.byte_count;
    c.dtype = static_cast<int16_t>(v.dtype);
    c.val_transform = TQEX_GAGG_VAL_IDENTITY;
    c._pad_col = 0u;
    c.has_nulls = (v.has_nulls != 0u && v.valid_bits != nullptr) ? 1u : 0u;
    c.valid_is_u8 = 0u;
    c.fixed_width = 0u;
    c.is_flex_varchar = 0u;
    return c;
}

struct GaggKeySet {
    uint32_t num_keys;
    uint32_t _pad;
    GaggDeviceCol cols[TQEX_GROUPED_AGG_MAX_KEYS];
};

struct GaggAggDesc {
    int32_t agg_op;
    int32_t distinct_tier_hint;
    GaggDeviceCol val_col;
    const uint64_t *filter_bits;
    const tqex_gpu_store_internal::GpuVarcharNativeCompCol *host_vnative; // host-only metadata
    uint8_t has_filter;
    uint8_t is_int_avg;
    uint8_t val_transform;
    uint8_t val_xform_leaf_ok; // 1 = flat VARCHAR or all-LocalDict with d_ephemeral_dict_len
    uint8_t _pad[4];
};
static_assert(sizeof(GaggAggDesc) == 104u, "GaggAggDesc size must stay compact");

__host__ __device__ inline bool IsRowIdMinMaxCol(const GaggDeviceCol &col) {
    return (col.dtype == TQEX_TCR_VARCHAR && col.val_transform == TQEX_GAGG_VAL_IDENTITY) ||
           col.dtype == TQEX_TCR_I128;
}

__host__ __device__ inline bool IsVarcharMinMaxAgg(const GaggAggDesc &ad) {
    return IsMinMaxOp(ad.agg_op) && ad.val_col.dtype == TQEX_TCR_VARCHAR &&
           ad.val_transform == TQEX_GAGG_VAL_IDENTITY;
}

struct GaggAggSet {
    uint32_t num_aggs;
    uint32_t _pad;
    const uint64_t *global_filter;
    GaggAggDesc aggs[TQEX_GROUPED_AGG_MAX_AGGS];
};

struct GaggPartialAggState {
    uint64_t u0; // count / sum_i128.lo / ord_key / best_row_id
    uint64_t u1; // sum_i128.hi / valid_cnt
    uint64_t u2; // sum_i128.ext
    uint64_t u3; // sum_i128.cnt / valid_cnt
    double d0;   // sum_f64 / welford.mean
    double d1;   // welford.m2
};

struct AggSoaPtrs {
    uint64_t *u64_a;  // count / lo / ord_key
    uint64_t *u64_b;  // hi / cnt (for MIN/MAX fixed, SUM_F64, AVG, VAR)
    uint64_t *u64_c;  // ext (SUM_I128 / int AVG)
    uint64_t *u64_d;  // cnt (SUM_I128)
    double *f64_a;    // sum (SUM_F64, AVG, VAR)
    double *f64_b;    // m2 (VAR)
    double *f64_c;    // corr (VAR)
    uint32_t *row_id; // best_row (MIN/MAX VARCHAR/I128)
    WelfordState *wf; // optional Welford merge accumulator
};

struct AggSoaSet {
    AggSoaPtrs ptrs[TQEX_GROUPED_AGG_MAX_AGGS];
};

struct FlushedSmemKey {
    uint32_t owner_row;
    uint32_t _pad;
    uint64_t hash64;
};

struct SpillHandoff {
    const FlushedSmemKey *d_flushed_keys;
    const GaggPartialAggState *d_flushed_aggs; // [num_flushed * num_aggs]
    uint64_t num_flushed;
    const uint32_t *d_overflow_rows;
    uint64_t num_overflow_rows;
    const uint8_t *d_tile_done; // [num_tiles], 1 = aggregated in SMEM+overflow, 0 = unclaimed
    uint64_t num_tiles;
    uint32_t tile_rows;
};

struct GaggInlineAggExprSet {
    uint32_t inline_key_mask = 0u; // bit k = 1 iff key[k] evaluates inline E3 program
    uint32_t inline_agg_mask = 0u; // bit a = 1 iff agg[a] evaluates inline E3 program
    tqex_expr_inline::ExprInlineProgramRef filter_prog{};
    tqex_expr_inline::ExprInlineProgramRef key_progs[TQEX_GROUPED_AGG_MAX_KEYS]{};
    tqex_expr_inline::ExprInlineProgramRef agg_progs[TQEX_GROUPED_AGG_MAX_AGGS]{};
};

struct GaggResolvedContext {
    uint64_t row_count = 0ULL;
    const uint32_t *d_active_rows = nullptr;
    uint64_t active_row_count = 0ULL;
    bool global_filter_all_false = false;
    bool has_precomputed_filter_popcnt = false;
    uint64_t precomputed_filter_popcnt = 0ULL;
    GaggKeySet keys{};
    GaggAggSet aggs{};
    GaggInlineAggExprSet inline_exprs{};
    const GaggInlineAggExprSet *d_inline_exprs = nullptr;
    uint32_t *d_external_overflow_flag = nullptr;
    hipStream_t caller_stream = nullptr;
    bool has_inline_filter = false;
    bool has_inline_key_expr = false;
    bool has_inline_agg_expr = false;
    mutable bool pending_default_stream_work = false;
    TqexTcrColumnView key_views[TQEX_GROUPED_AGG_MAX_KEYS]{};
    TqexTcrColumnView agg_views[TQEX_GROUPED_AGG_MAX_AGGS]{};
    const tqex_gpu_store_internal::GpuVarcharNativeCompCol
        *key_host_vnative[TQEX_GROUPED_AGG_MAX_KEYS]{};
    const uint64_t *key_ephemeral_dict_h64[TQEX_GROUPED_AGG_MAX_KEYS]{};
    uint64_t *key_ephemeral_dict_h64_mut[TQEX_GROUPED_AGG_MAX_KEYS]{};
    const uint32_t *key_ephemeral_ld_seg_ids[TQEX_GROUPED_AGG_MAX_KEYS]{};
    const uint32_t *key_ephemeral_ld_prefix[TQEX_GROUPED_AGG_MAX_KEYS]{};
    uint32_t key_ephemeral_num_ld_segs[TQEX_GROUPED_AGG_MAX_KEYS]{};
    uint32_t key_ephemeral_total_entries[TQEX_GROUPED_AGG_MAX_KEYS]{};
    bool key_ephemeral_hashes_deferred[TQEX_GROUPED_AGG_MAX_KEYS]{};
    bool key_is_known_const[TQEX_GROUPED_AGG_MAX_KEYS]{};
    bool has_any_var = false;
    bool has_any_distinct = false;
    std::vector<DeviceBuf> owned_expr_bufs;
    std::vector<std::shared_ptr<void>> pinned_store_refs;

    ~GaggResolvedContext() {
        if (pending_default_stream_work) {
            (void)hipStreamSynchronize(nullptr);
            pending_default_stream_work = false;
        }
    }
};

inline bool IsPureFusedCountStar(const GaggAggSet &aggs) {
    return aggs.num_aggs == 1u &&
           aggs.aggs[0].agg_op == TQEX_GAGG_OP_COUNT_STAR &&
           aggs.aggs[0].has_filter == 0u;
}

inline bool HasAnyNonDistinctAgg(const GaggAggSet &aggs) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) return true;
    }
    return false;
}

inline bool HasAnyValTransform(const GaggAggSet &aggs) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (aggs.aggs[a].val_transform != TQEX_GAGG_VAL_IDENTITY) return true;
    }
    return false;
}

inline bool CanUseFusedInlineMultiAgg(const GaggAggSet &aggs, bool &has_varchar_mm_out) {
    has_varchar_mm_out = false;
    if (aggs.num_aggs == 0u || aggs.num_aggs > kFusedMultiAggMaxAggrs) return false;
    if (IsPureFusedCountStar(aggs)) return false;
    bool any_non_distinct = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        any_non_distinct = true;
        if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY && ad.val_xform_leaf_ok == 0u) {
            return false;
        }
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
            break;
        case TQEX_GAGG_OP_COUNT:
            if (ad.val_col.is_flex_varchar != 0u && ad.val_transform == TQEX_GAGG_VAL_IDENTITY) {
                return false;
            }
            break;
        case TQEX_GAGG_OP_SUM_I128:
        case TQEX_GAGG_OP_SUM_F64:
        case TQEX_GAGG_OP_AVG:
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP:
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX:
            if (IsVarcharMinMaxAgg(ad)) {
                has_varchar_mm_out = true;
            } else if (IsRowIdMinMaxCol(ad.val_col)) {
                return false;
            }
            break;
        default:
            return false;
        }
    }
    return any_non_distinct;
}

// ---------------------------------------------------------------------------
// Portable Math, Bitmask, Hash, & DuckDB 1.3.0 Value Accessors
// ---------------------------------------------------------------------------

__host__ __device__ inline bool RowIsValid(const uint64_t *valid_bits, uint64_t row) {
    if (!valid_bits) return true;
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

__host__ __device__ inline int64_t ReadNarrowedSignedI64(const void *data, uint8_t width,
                                                         uint64_t row) {
    if (width == 1u) return static_cast<int64_t>(static_cast<const int8_t *>(data)[row]);
    if (width == 2u) return static_cast<int64_t>(static_cast<const int16_t *>(data)[row]);
    if (width == 4u) return static_cast<int64_t>(static_cast<const int32_t *>(data)[row]);
    return static_cast<const int64_t *>(data)[row];
}

template <typename T>
__host__ __device__ inline T ReadFixedTyped(const GaggDeviceCol &col, uint64_t row) {
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> ||
                  std::is_same_v<T, TqexTcrI128>) {
        return static_cast<const T *>(col.data)[row];
    } else {
        if (col.fixed_width != 0u) {
            return static_cast<T>(ReadNarrowedSignedI64(col.data, col.fixed_width, row));
        }
        return static_cast<const T *>(col.data)[row];
    }
}

__host__ __device__ inline bool RemapFlexStrRow(
    const tqex_gpu_store_internal::FlexStrColDev &fc, uint64_t &row) {
    if (fc.d_row_ids == nullptr) return true;
    const int32_t mapped = fc.d_row_ids[row];
    if (mapped < 0) return false;
    row = static_cast<uint64_t>(mapped);
    return true;
}

__host__ __device__ inline uint32_t NormFlexDictCode(
    const tqex_gpu_store_internal::FlexStrColDev &fc, uint64_t row) {
    if (!RemapFlexStrRow(fc, row)) return 0xFFFFFFFFu;
    const uint32_t c = fc.d_dict_codes[row];
    return (c == 0xFFFFFFFFu || c <= fc.dict_num_unique) ? c : 0u;
}

__device__ inline bool TryReadVNativeLocalDictFromSeg(
    const tqex_gpu_store_internal::VNativeColView &vn, uint32_t seg_idx, uint32_t row_in_seg,
    uint32_t &code_out, bool &is_null_out) {
    const auto &seg = vn.d_segs[seg_idx];
    if (seg.encoding != tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT) {
        return false;
    }
    const uint64_t *vwords =
        (seg.valid_kind == tqex_gpu_store::TQEX_VALID_BITMASK && vn.d_valid_bits)
            ? (vn.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;
    if (!tqex_tl::ValidityBitIsValid(seg.valid_kind, vwords, row_in_seg)) {
        code_out = 0u;
        is_null_out = true;
        return true;
    }
    const uint32_t code = tqex_tl::UnpackBitpackedU32(
        vn.d_packed ? (vn.d_packed + seg.packed_off) : nullptr, row_in_seg, seg.bit_width);
    if (code == 0u || code >= seg.num_entries) {
        code_out = 0u;
        is_null_out = true;
        return true;
    }
    code_out = code;
    is_null_out = false;
    return true;
}

__device__ inline tqex_tl::VarcharNativeRowSpan ReadVNativeLocalDictSpanByCode(
    const tqex_gpu_store_internal::VNativeColView &vn, uint32_t seg_idx, uint32_t code) {
    const auto &seg = vn.d_segs[seg_idx];
    return tqex_tl::VarcharNativeReadLocalDictEntry(
        code, seg.num_entries, seg.empty_code, seg.bytes_len,
        vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr,
        vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
static __device__ __noinline__ bool ColRowValidFlexDev(const GaggDeviceCol &col, uint64_t row) {
    const auto &fc = col.d_flex->flex;
    if (!RemapFlexStrRow(fc, row)) return false;
    if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
        return fc.d_dict_codes[row] != 0xFFFFFFFFu;
    }
    if (fc.kind == 1) {
        uint32_t r_in_seg = 0u;
        const uint32_t seg_idx = tqex_gpu_store_internal::FindVNativeSegDev(fc.vn, row, r_in_seg);
        if (seg_idx == 0xFFFFFFFFu) return false;
        uint32_t code = 0u;
        bool is_null = false;
        if (TryReadVNativeLocalDictFromSeg(fc.vn, seg_idx, r_in_seg, code, is_null)) {
            return !is_null;
        }
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp =
            tqex_gpu_store_internal::ReadVNativeSegRowDev(fc.vn, seg_idx, r_in_seg, sym, slen);
        return sp.is_null == 0u;
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row, sym, slen);
    return sp.is_null == 0u;
}
#endif

__host__ __device__ inline bool ColRowValidFixed(const GaggDeviceCol &col, uint64_t row) {
    if (col.has_nulls == 0u) return true;
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    }
    return RowIsValid(col.valid_bits, row);
}

__host__ __device__ inline bool ColRowValid(const GaggDeviceCol &col, uint64_t row) {
    if (col.is_flex_varchar != 0u) {
        if (col.has_nulls == 0u) return true;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return ColRowValidFlexDev(col, row);
#else
        return false;
#endif
    }
    if (col.has_nulls == 0u) return true;
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    }
    return RowIsValid(col.valid_bits, row);
}

__host__ __device__ inline bool RowPassesFilter(const uint64_t *global_filter,
                                                const uint64_t *agg_filter, uint64_t row) {
    if (global_filter != nullptr && !RowIsValid(global_filter, row)) return false;
    if (agg_filter != nullptr && !RowIsValid(agg_filter, row)) return false;
    return true;
}

__host__ __device__ inline double SignedI128ToDouble(tqex_semantics::SignedI128 v) {
    constexpr double kTwo64 = 18446744073709551616.0;
    if (v.hi < 0) {
        if (v.hi == INT64_MIN && v.lo == 0ULL) return -9223372036854775808.0 * kTwo64;
        tqex_semantics::SignedI128 neg{};
        (void)tqex_semantics::CheckedNegI128(v, neg);
        return -(static_cast<double>(static_cast<uint64_t>(neg.hi)) * kTwo64 +
                 static_cast<double>(neg.lo));
    }
    return static_cast<double>(static_cast<uint64_t>(v.hi)) * kTwo64 + static_cast<double>(v.lo);
}

__host__ __device__ inline uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__host__ __device__ inline uint64_t CombineHash64(uint64_t seed, uint64_t v) {
    return SplitMix64(seed ^ (v + 0x9E3779B97F4A7C15ULL + (seed << 6u) + (seed >> 2u)));
}

__host__ __device__ inline void GetVarcharSpan(const GaggDeviceCol &col, uint64_t row,
                                               const uint8_t *&ptr_out, uint32_t &len_out) {
    const uint32_t off = col.offsets ? col.offsets[row] : 0u;
    const uint32_t len =
        col.lengths ? col.lengths[row] : (col.offsets ? (col.offsets[row + 1u] - off) : 0u);
    ptr_out = col.data ? (static_cast<const uint8_t *>(col.data) + off) : nullptr;
    len_out = len;
}

__host__ __device__ inline uint64_t LoadPrefix64(const uint8_t *p, uint32_t count) {
    uint64_t out = 0ULL;
    const uint32_t n = (count < 8u) ? count : 8u;
    for (uint32_t i = 0u; i < n; ++i) {
        out |= static_cast<uint64_t>(p[i]) << ((7u - i) * 8u);
    }
    return out;
}

// 8-byte big-endian zero-right-padded lexicographical prefix of a byte slice.
// Theorem (holds for all byte strings including embedded NULs):
//   pref(a) < pref(b) => a < b strictly;  pref(a) > pref(b) => a > b strictly.
// Only when pref(a) == pref(b) is a full lexicographical comparison required.
__host__ __device__ inline uint64_t LoadVarcharBe64Prefix(const uint8_t *ptr, uint32_t len) {
    if (len == 0u || ptr == nullptr) return 0ULL;
    if (len >= 8u) {
        return (static_cast<uint64_t>(ptr[0]) << 56u) | (static_cast<uint64_t>(ptr[1]) << 48u) |
               (static_cast<uint64_t>(ptr[2]) << 40u) | (static_cast<uint64_t>(ptr[3]) << 32u) |
               (static_cast<uint64_t>(ptr[4]) << 24u) | (static_cast<uint64_t>(ptr[5]) << 16u) |
               (static_cast<uint64_t>(ptr[6]) << 8u) | static_cast<uint64_t>(ptr[7]);
    }
    uint64_t out = 0ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        out |= static_cast<uint64_t>(ptr[i]) << ((7u - i) * 8u);
    }
    return out;
}

// 16-byte big-endian zero-right-padded lexicographical prefix (p0 = bytes 0..7, p1 = bytes 8..15).
// Exact for all byte strings including embedded NULs:
//   p0(a) < p0(b) => a < b;  p0(a) == p0(b) && p1(a) < p1(b) => a < b.
__host__ __device__ inline void LoadVarcharBe128Prefix(const uint8_t *ptr, uint32_t len,
                                                       uint64_t &p0_out, uint64_t &p1_out) {
    if (len == 0u || ptr == nullptr) {
        p0_out = 0ULL;
        p1_out = 0ULL;
        return;
    }
    p0_out = LoadVarcharBe64Prefix(ptr, len);
    p1_out = (len > 8u) ? LoadVarcharBe64Prefix(ptr + 8u, len - 8u) : 0ULL;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ inline uint64_t LoadFsstBe64Prefix(const uint8_t *cbytes, uint32_t clen,
                                              const uint64_t *sym, const uint8_t *slen) {
    uint64_t out = 0ULL;
    uint32_t filled = 0u;
    for (uint32_t i = 0u; i < clen && filled < 8u;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                out |= static_cast<uint64_t>(cbytes[i + 1u]) << ((7u - filled) * 8u);
                ++filled;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L && filled < 8u; ++k) {
                out |= (w & 0xFFULL) << ((7u - filled) * 8u);
                w >>= 8u;
                ++filled;
            }
            i += 1u;
        }
    }
    return out;
}

__device__ inline void LoadFsstBe128Prefix(const uint8_t *cbytes, uint32_t clen,
                                           const uint64_t *sym, const uint8_t *slen,
                                           uint64_t &p0_out, uint64_t &p1_out) {
    uint64_t p0 = 0ULL;
    uint64_t p1 = 0ULL;
    uint32_t filled = 0u;
    for (uint32_t i = 0u; i < clen && filled < 16u;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint64_t b = static_cast<uint64_t>(cbytes[i + 1u]);
                if (filled < 8u) p0 |= b << ((7u - filled) * 8u);
                else p1 |= b << ((15u - filled) * 8u);
                ++filled;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L && filled < 16u; ++k) {
                const uint64_t b = w & 0xFFULL;
                if (filled < 8u) p0 |= b << ((7u - filled) * 8u);
                else p1 |= b << ((15u - filled) * 8u);
                w >>= 8u;
                ++filled;
            }
            i += 1u;
        }
    }
    p0_out = p0;
    p1_out = p1;
}

__device__ inline uint64_t VNativeSpanBe64PrefixDev(const tqex_tl::VarcharNativeRowSpan &sp,
                                                    const uint64_t *sym, const uint8_t *slen) {
    if (sp.is_null != 0u || sp.len == 0u) return 0ULL;
    if (sp.is_fsst == 0u) return LoadVarcharBe64Prefix(sp.ptr, sp.len);
    return LoadFsstBe64Prefix(sp.ptr, sp.len, sym, slen);
}

__device__ inline void VNativeSpanBe128PrefixDev(const tqex_tl::VarcharNativeRowSpan &sp,
                                                 const uint64_t *sym, const uint8_t *slen,
                                                 uint64_t &p0_out, uint64_t &p1_out) {
    if (sp.is_null != 0u || sp.len == 0u) {
        p0_out = 0ULL;
        p1_out = 0ULL;
        return;
    }
    if (sp.is_fsst == 0u) {
        LoadVarcharBe128Prefix(sp.ptr, sp.len, p0_out, p1_out);
        return;
    }
    LoadFsstBe128Prefix(sp.ptr, sp.len, sym, slen, p0_out, p1_out);
}

static __device__ __noinline__ bool ReadVarcharBe64PrefixFlexDev(const GaggDeviceCol &col,
                                                                 uint64_t row,
                                                                 uint64_t &pref_out) {
    const auto &fc = col.d_flex->flex;
    if (fc.kind == 2 && fc.d_dict_codes != nullptr && fc.d_row_ids == nullptr) {
        const uint32_t code = fc.d_dict_codes[row];
        if (code == 0xFFFFFFFFu) {
            pref_out = 0ULL;
            return false;
        }
        if (code == 0u || code > fc.dict_num_unique) {
            pref_out = 0ULL;
            return true;
        }
        const uint32_t len = fc.d_dict_len[code];
        const uint8_t *ptr = (len > 0u) ? (fc.d_dict_bytes + fc.d_dict_off[code]) : nullptr;
        pref_out = LoadVarcharBe64Prefix(ptr, len);
        return true;
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row, sym, slen);
    if (sp.is_null != 0u) {
        pref_out = 0ULL;
        return false;
    }
    pref_out = VNativeSpanBe64PrefixDev(sp, sym, slen);
    return true;
}

static __device__ __noinline__ bool ReadVarcharBe128PrefixFlexDev(const GaggDeviceCol &col,
                                                                  uint64_t row, uint64_t &p0_out,
                                                                  uint64_t &p1_out) {
    const auto &fc = col.d_flex->flex;
    if (fc.kind == 2 && fc.d_dict_codes != nullptr && fc.d_row_ids == nullptr) {
        const uint32_t code = fc.d_dict_codes[row];
        if (code == 0xFFFFFFFFu) {
            p0_out = 0ULL;
            p1_out = 0ULL;
            return false;
        }
        if (code == 0u || code > fc.dict_num_unique) {
            p0_out = 0ULL;
            p1_out = 0ULL;
            return true;
        }
        const uint32_t len = fc.d_dict_len[code];
        const uint8_t *ptr = (len > 0u) ? (fc.d_dict_bytes + fc.d_dict_off[code]) : nullptr;
        LoadVarcharBe128Prefix(ptr, len, p0_out, p1_out);
        return true;
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row, sym, slen);
    if (sp.is_null != 0u) {
        p0_out = 0ULL;
        p1_out = 0ULL;
        return false;
    }
    VNativeSpanBe128PrefixDev(sp, sym, slen, p0_out, p1_out);
    return true;
}

__device__ inline bool ReadVarcharBe64PrefixAndValid(const GaggDeviceCol &col, uint64_t row,
                                                     uint64_t &pref_out) {
    if (col.is_flex_varchar != 0u) {
        return ReadVarcharBe64PrefixFlexDev(col, row, pref_out);
    }
    if (!ColRowValid(col, row)) {
        pref_out = 0ULL;
        return false;
    }
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    pref_out = LoadVarcharBe64Prefix(p, len);
    return true;
}

__device__ inline bool ReadVarcharBe128PrefixAndValid(const GaggDeviceCol &col, uint64_t row,
                                                      uint64_t &p0_out, uint64_t &p1_out) {
    if (col.is_flex_varchar != 0u) {
        return ReadVarcharBe128PrefixFlexDev(col, row, p0_out, p1_out);
    }
    if (!ColRowValid(col, row)) {
        p0_out = 0ULL;
        p1_out = 0ULL;
        return false;
    }
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    LoadVarcharBe128Prefix(p, len, p0_out, p1_out);
    return true;
}

// Per-thread segment cursor for fast contiguous MIN/MAX(VARCHAR) prefix extraction over VNative.
struct VNativePrefCursor {
    uint32_t seg_idx = 0xFFFFFFFFu;
    uint64_t row_start = 0ULL;
    uint64_t row_end = 0ULL;
    int32_t encoding = -1;
    uint8_t bit_width = 0u;
    uint8_t has_symtable = 0u;
    uint8_t valid_kind = 0u;
    uint32_t num_entries = 0u;
    uint32_t empty_code = 0xFFFFFFFFu;
    uint32_t bytes_len = 0u;
    const uint8_t *packed = nullptr;
    const uint32_t *idx_buf = nullptr;
    const uint8_t *seg_bytes = nullptr;
    const uint32_t *fsst_coffs = nullptr;
    const uint32_t *fsst_clens = nullptr;
    const uint64_t *fsst_syms = nullptr;
    const uint8_t *fsst_slens = nullptr;
    const uint64_t *vwords = nullptr;
};

__device__ inline bool ReadVarcharBe128PrefixWithCursor(const GaggDeviceCol &col, uint64_t row,
                                                        VNativePrefCursor &cur, uint64_t &p0_out,
                                                        uint64_t &p1_out) {
    if (col.is_flex_varchar == 1u && col.d_flex != nullptr && col.d_flex->flex.kind == 1) {
        const auto &vn = col.d_flex->flex.vn;
        if (cur.seg_idx == 0xFFFFFFFFu || row < cur.row_start || row >= cur.row_end) {
            uint32_t r_in_seg_tmp = 0u;
            const uint32_t sidx = tqex_gpu_store_internal::FindVNativeSegDev(vn, row, r_in_seg_tmp);
            if (sidx == 0xFFFFFFFFu) {
                p0_out = 0ULL;
                p1_out = 0ULL;
                return false;
            }
            const auto &seg = vn.d_segs[sidx];
            cur.seg_idx = sidx;
            cur.row_start = seg.row_start;
            cur.row_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
            cur.encoding = seg.encoding;
            cur.bit_width = seg.bit_width;
            cur.has_symtable = seg.has_symtable;
            cur.valid_kind = seg.valid_kind;
            cur.num_entries = seg.num_entries;
            cur.empty_code = seg.empty_code;
            cur.bytes_len = seg.bytes_len;
            cur.packed = vn.d_packed ? (vn.d_packed + seg.packed_off) : nullptr;
            cur.idx_buf = vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr;
            cur.seg_bytes = vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr;
            if (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_FSST && seg.has_symtable) {
                const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                cur.fsst_syms = vn.d_fsst_syms + fbase;
                cur.fsst_slens = vn.d_fsst_slens + fbase;
                cur.fsst_coffs = vn.d_fsst_coffs ? (vn.d_fsst_coffs + seg.fsst_row_off) : nullptr;
                cur.fsst_clens = vn.d_fsst_clens ? (vn.d_fsst_clens + seg.fsst_row_off) : nullptr;
            } else {
                cur.fsst_syms = nullptr;
                cur.fsst_slens = nullptr;
                cur.fsst_coffs = nullptr;
                cur.fsst_clens = nullptr;
            }
            cur.vwords = (seg.valid_kind == tqex_gpu_store::TQEX_VALID_BITMASK &&
                          vn.d_valid_bits != nullptr)
                             ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                             : nullptr;
        }
        const uint32_t row_in_seg = static_cast<uint32_t>(row - cur.row_start);
        const auto sp = tqex_tl::VarcharNativeReadBackwards(
            cur.encoding, cur.bit_width, cur.has_symtable, cur.valid_kind, cur.num_entries,
            cur.empty_code, cur.bytes_len, cur.packed, cur.idx_buf, cur.seg_bytes, cur.fsst_coffs,
            cur.fsst_clens, cur.vwords, row_in_seg);
        if (sp.is_null != 0u) {
            p0_out = 0ULL;
            p1_out = 0ULL;
            return false;
        }
        VNativeSpanBe128PrefixDev(sp, cur.fsst_syms, cur.fsst_slens, p0_out, p1_out);
        return true;
    }
    return ReadVarcharBe128PrefixAndValid(col, row, p0_out, p1_out);
}

__device__ inline bool ReadVarcharBe64PrefixWithCursor(const GaggDeviceCol &col, uint64_t row,
                                                       VNativePrefCursor &cur,
                                                       uint64_t &pref_out) {
    uint64_t p1_unused = 0ULL;
    return ReadVarcharBe128PrefixWithCursor(col, row, cur, pref_out, p1_unused);
}
#endif

// Fast 4-byte/8-byte aligned-word bulk byte-slice hash, strictly in-bounds and bit-exact
// with tqex_tl::HashBytes64 and tqex_tl::FsstHashBytes64 on little-endian CUDA/ROCm targets.
__host__ __device__ inline uint64_t FastHashBytes64Exact(const uint8_t *bytes, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint64_t tail = 0ULL;
    if (len >= 8u && bytes != nullptr) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(bytes);
        const uint32_t align4 = static_cast<uint32_t>(addr & 3u);
        if (align4 == 0u) {
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(bytes);
            const uint32_t n64 = len >> 3u;
            for (uint32_t i = 0u; i < n64; ++i) {
                const uint64_t lo = static_cast<uint64_t>(p32[i * 2u]);
                const uint64_t hi = static_cast<uint64_t>(p32[i * 2u + 1u]);
                h ^= (lo | (hi << 32u));
                h *= 0x9E3779B185EBCA87ULL;
                h ^= h >> 31u;
            }
            uint32_t pos = n64 << 3u;
            uint32_t sh = 0u;
            if (pos + 4u <= len) {
                tail = static_cast<uint64_t>(p32[n64 * 2u]);
                pos += 4u;
                sh = 32u;
            }
            for (; pos < len; ++pos, sh += 8u) {
                tail |= static_cast<uint64_t>(bytes[pos]) << sh;
            }
        } else {
            const uint32_t lead = 4u - align4; // 1, 2, or 3 bytes before 4-byte boundary
            uint64_t carry = 0ULL;
            for (uint32_t i = 0u; i < lead; ++i) {
                carry |= static_cast<uint64_t>(bytes[i]) << (i << 3u);
            }
            uint32_t carry_bits = lead << 3u; // 8, 16, or 24
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(bytes + lead);
            uint32_t rem = len - lead;
            while (rem >= 8u) {
                const uint64_t a = static_cast<uint64_t>(p32[0]);
                const uint64_t b = static_cast<uint64_t>(p32[1]);
                p32 += 2;
                rem -= 8u;
                const uint64_t w = carry | (a << carry_bits) | (b << (carry_bits + 32u));
                h ^= w;
                h *= 0x9E3779B185EBCA87ULL;
                h ^= h >> 31u;
                carry = b >> (32u - carry_bits);
            }
            if (rem >= 4u) {
                const uint64_t a = static_cast<uint64_t>(p32[0]);
                p32 += 1;
                rem -= 4u;
                carry |= (a << carry_bits);
                carry_bits += 32u;
            }
            const uint8_t *ptail = reinterpret_cast<const uint8_t *>(p32);
            for (uint32_t i = 0u; i < rem; ++i) {
                carry |= static_cast<uint64_t>(ptail[i]) << carry_bits;
                carry_bits += 8u;
                if (carry_bits == 64u) {
                    h ^= carry;
                    h *= 0x9E3779B185EBCA87ULL;
                    h ^= h >> 31u;
                    carry = 0ULL;
                    carry_bits = 0u;
                }
            }
            tail = carry;
        }
    } else if (bytes != nullptr) {
        for (uint32_t pos = 0u; pos < len; ++pos) {
            tail |= static_cast<uint64_t>(bytes[pos]) << (pos << 3u);
        }
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ inline uint64_t FastVNativeRowHash64Dev(const tqex_tl::VarcharNativeRowSpan &sp,
                                                   const uint64_t *sym,
                                                   const uint8_t *slen) {
    if (sp.is_null) return 0x9E3779B97F4A7C15ULL;
    if (sp.len == 0u) return 0xBF58476D1CE4E5B9ULL;
    if (!sp.is_fsst) return FastHashBytes64Exact(sp.ptr, sp.len);
    return tqex_tl::FsstHashBytes64(sp.ptr, 0u, sp.len, sym, slen);
}
#endif

static __host__ __device__ __noinline__ uint64_t HashVarcharRow(const GaggDeviceCol &col, uint64_t row) {
    if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const auto &fref = *col.d_flex;
        const auto &fc = fref.flex;
        if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
            return SplitMix64(static_cast<uint64_t>(NormFlexDictCode(fc, row)));
        }
        if (fc.kind == 1 && fc.d_row_ids == nullptr) {
            uint32_t r_in_seg = 0u;
            const uint32_t seg_idx = tqex_gpu_store_internal::FindVNativeSegDev(fc.vn, row, r_in_seg);
            if (seg_idx == 0xFFFFFFFFu) return 0x9E3779B97F4A7C15ULL;
            if (fref.d_ephemeral_dict_h64 != nullptr && seg_idx < fref.ephemeral_num_segs) {
                const uint32_t seg_base = fref.d_ephemeral_seg_dict_base[seg_idx];
                if (seg_base != 0xFFFFFFFFu) {
                    uint32_t code = 0u;
                    bool is_null = false;
                    if (TryReadVNativeLocalDictFromSeg(fc.vn, seg_idx, r_in_seg, code, is_null)) {
                        return is_null ? 0x9E3779B97F4A7C15ULL
                                       : fref.d_ephemeral_dict_h64[seg_base + code];
                    }
                }
            }
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const auto sp =
                tqex_gpu_store_internal::ReadVNativeSegRowDev(fc.vn, seg_idx, r_in_seg, sym, slen);
            return FastVNativeRowHash64Dev(sp, sym, slen);
        }
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row, sym, slen);
        return FastVNativeRowHash64Dev(sp, sym, slen);
#else
        return 0ULL;
#endif
    }
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (len == 0u) return 0xBF58476D1CE4E5B9ULL;
    return FastHashBytes64Exact(p, len);
}

// Fast Prefix64 short-circuit + exact byte lexicographical comparison (handles embedded NULs).
static __host__ __device__ __noinline__ int CompareVarcharRows(const GaggDeviceCol &col, uint64_t row_a,
                                                  uint64_t row_b) {
    if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const auto &fc = col.d_flex->flex;
        if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
            if (NormFlexDictCode(fc, row_a) == NormFlexDictCode(fc, row_b)) return 0;
        }
        if (fc.kind == 1 && fc.d_row_ids == nullptr) {
            uint32_t ra = 0u;
            uint32_t rb = 0u;
            const uint32_t seg_a = tqex_gpu_store_internal::FindVNativeSegDev(fc.vn, row_a, ra);
            const uint32_t seg_b = tqex_gpu_store_internal::FindVNativeSegDev(fc.vn, row_b, rb);
            if (seg_a == seg_b && seg_a != 0xFFFFFFFFu) {
                uint32_t ca = 0u;
                uint32_t cb = 0u;
                bool na = false;
                bool nb = false;
                if (TryReadVNativeLocalDictFromSeg(fc.vn, seg_a, ra, ca, na) &&
                    TryReadVNativeLocalDictFromSeg(fc.vn, seg_b, rb, cb, nb)) {
                    if (na != nb) return na ? -1 : 1;
                    if (na || ca == cb) return 0;
                    const auto sp_a = ReadVNativeLocalDictSpanByCode(fc.vn, seg_a, ca);
                    const auto sp_b = ReadVNativeLocalDictSpanByCode(fc.vn, seg_b, cb);
                    return tqex_tl::FsstCompareRow(sp_a, nullptr, nullptr, sp_b, nullptr, nullptr);
                }
            }
            const uint64_t *sym_a = nullptr;
            const uint8_t *slen_a = nullptr;
            const uint64_t *sym_b = nullptr;
            const uint8_t *slen_b = nullptr;
            tqex_tl::VarcharNativeRowSpan sp_a{};
            tqex_tl::VarcharNativeRowSpan sp_b{};
            if (seg_a == 0xFFFFFFFFu) sp_a.is_null = 1u;
            else sp_a = tqex_gpu_store_internal::ReadVNativeSegRowDev(fc.vn, seg_a, ra, sym_a, slen_a);
            if (seg_b == 0xFFFFFFFFu) sp_b.is_null = 1u;
            else sp_b = tqex_gpu_store_internal::ReadVNativeSegRowDev(fc.vn, seg_b, rb, sym_b, slen_b);
            return tqex_tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
        }
        const uint64_t *sym_a = nullptr;
        const uint8_t *slen_a = nullptr;
        const uint64_t *sym_b = nullptr;
        const uint8_t *slen_b = nullptr;
        const auto sp_a = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row_a, sym_a, slen_a);
        const auto sp_b = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row_b, sym_b, slen_b);
        return tqex_tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
#else
        return 0;
#endif
    }
    const uint8_t *pa = nullptr;
    const uint8_t *pb = nullptr;
    uint32_t la = 0u;
    uint32_t lb = 0u;
    GetVarcharSpan(col, row_a, pa, la);
    GetVarcharSpan(col, row_b, pb, lb);
    const uint32_t min_len = (la < lb) ? la : lb;
    const uint32_t min_p = (min_len < 8u) ? min_len : 8u;
    if (min_p > 0u) {
        const uint64_t p64a = LoadPrefix64(pa, min_p);
        const uint64_t p64b = LoadPrefix64(pb, min_p);
        if (p64a != p64b) return (p64a < p64b) ? -1 : 1;
    }
    for (uint32_t i = min_p; i < min_len; ++i) {
        if (pa[i] != pb[i]) return (pa[i] < pb[i]) ? -1 : 1;
    }
    if (la != lb) return (la < lb) ? -1 : 1;
    return 0;
}

static __host__ __device__ __noinline__ bool VarcharRowsEqual(const GaggDeviceCol &col, uint64_t row_a,
                                                 uint64_t row_b) {
    if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const auto &fref = *col.d_flex;
        const auto &fc = fref.flex;
        if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
            return NormFlexDictCode(fc, row_a) == NormFlexDictCode(fc, row_b);
        }
        if (fc.kind == 1 && fc.d_row_ids == nullptr) {
            uint32_t ra = 0u;
            uint32_t rb = 0u;
            const uint32_t seg_a = tqex_gpu_store_internal::FindVNativeSegDev(fc.vn, row_a, ra);
            const uint32_t seg_b = tqex_gpu_store_internal::FindVNativeSegDev(fc.vn, row_b, rb);
            if (seg_a != 0xFFFFFFFFu && seg_b != 0xFFFFFFFFu) {
                uint32_t ca = 0u;
                uint32_t cb = 0u;
                bool na = false;
                bool nb = false;
                const bool loc_a = TryReadVNativeLocalDictFromSeg(fc.vn, seg_a, ra, ca, na);
                const bool loc_b = TryReadVNativeLocalDictFromSeg(fc.vn, seg_b, rb, cb, nb);
                if (loc_a && loc_b) {
                    if (na != nb) return false;
                    if (na) return true;
                    if (seg_a == seg_b && ca == cb) return true;
                    if (fref.d_ephemeral_dict_h64 != nullptr &&
                        seg_a < fref.ephemeral_num_segs && seg_b < fref.ephemeral_num_segs) {
                        const uint32_t ba = fref.d_ephemeral_seg_dict_base[seg_a];
                        const uint32_t bb = fref.d_ephemeral_seg_dict_base[seg_b];
                        if (ba != 0xFFFFFFFFu && bb != 0xFFFFFFFFu &&
                            fref.d_ephemeral_dict_h64[ba + ca] !=
                                fref.d_ephemeral_dict_h64[bb + cb]) {
                            return false;
                        }
                    }
                    const auto sp_a = ReadVNativeLocalDictSpanByCode(fc.vn, seg_a, ca);
                    const auto sp_b = ReadVNativeLocalDictSpanByCode(fc.vn, seg_b, cb);
                    return tqex_gpu_store_internal::VNativeSpansEqualDev(
                        sp_a, nullptr, nullptr, sp_b, nullptr, nullptr);
                }
            }
            const uint64_t *sym_a = nullptr;
            const uint8_t *slen_a = nullptr;
            const uint64_t *sym_b = nullptr;
            const uint8_t *slen_b = nullptr;
            tqex_tl::VarcharNativeRowSpan sp_a{};
            tqex_tl::VarcharNativeRowSpan sp_b{};
            if (seg_a == 0xFFFFFFFFu) sp_a.is_null = 1u;
            else sp_a = tqex_gpu_store_internal::ReadVNativeSegRowDev(fc.vn, seg_a, ra, sym_a, slen_a);
            if (seg_b == 0xFFFFFFFFu) sp_b.is_null = 1u;
            else sp_b = tqex_gpu_store_internal::ReadVNativeSegRowDev(fc.vn, seg_b, rb, sym_b, slen_b);
            return tqex_gpu_store_internal::VNativeSpansEqualDev(sp_a, sym_a, slen_a, sp_b, sym_b,
                                                                 slen_b);
        }
        const uint64_t *sym_a = nullptr;
        const uint8_t *slen_a = nullptr;
        const uint64_t *sym_b = nullptr;
        const uint8_t *slen_b = nullptr;
        const auto sp_a = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row_a, sym_a, slen_a);
        const auto sp_b = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row_b, sym_b, slen_b);
        return tqex_gpu_store_internal::VNativeSpansEqualDev(sp_a, sym_a, slen_a, sp_b, sym_b,
                                                             slen_b);
#else
        return false;
#endif
    }
    const uint8_t *pa = nullptr;
    const uint8_t *pb = nullptr;
    uint32_t la = 0u;
    uint32_t lb = 0u;
    GetVarcharSpan(col, row_a, pa, la);
    GetVarcharSpan(col, row_b, pb, lb);
    if (la != lb) return false;
    const uint32_t pbytes = (la < 8u) ? la : 8u;
    if (pbytes > 0u && LoadPrefix64(pa, pbytes) != LoadPrefix64(pb, pbytes)) return false;
    for (uint32_t i = pbytes; i < la; ++i) {
        if (pa[i] != pb[i]) return false;
    }
    return true;
}

// Order-preserving 7-byte prefix key for VARCHAR (0 = NULL, 1 = "", strictly monotone for <= 7B).
static __host__ __device__ __noinline__ uint64_t EncodeVarcharBase257Key(const GaggDeviceCol &col, uint64_t row,
                                                            uint32_t *len_out = nullptr) {
    if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(col.d_flex->flex, row, sym, slen);
        if (sp.is_null != 0u) {
            if (len_out) *len_out = 0u;
            return 0ULL;
        }
        const uint32_t dec_len = tqex_gpu_store_internal::VNativeRowDecodedLenDev(sp, slen);
        if (len_out) *len_out = dec_len;
        return tqex_gpu_store_internal::VNativePackLex7x9Dev(sp, sym, slen, 0u) + 1ULL;
#else
        if (len_out) *len_out = 0u;
        return 0ULL;
#endif
    }
    if (!ColRowValid(col, row)) {
        if (len_out) *len_out = 0u;
        return 0ULL;
    }
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (len_out) *len_out = len;
    uint64_t acc = 0ULL;
    for (uint32_t i = 0u; i < 7u; ++i) {
        const uint64_t digit = (i < len) ? (static_cast<uint64_t>(p[i]) + 1ULL) : 0ULL;
        acc = acc * 257ULL + digit;
    }
    return acc + 1ULL;
}

// Exact DuckDB UTF-8 codepoint length (non-continuation bytes: (b & 0xC0) != 0x80) with
// 8-byte aligned SWAR ASCII fast-path and 3-instruction __popcll UTF-8 path.
__host__ __device__ inline uint32_t CountUtf8CodepointsSwar(const uint8_t *bytes, uint32_t len) {
    if (len == 0u || bytes == nullptr) return 0u;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    uint32_t cnt = 0u;
    uint32_t pos = 0u;
    while (pos < len && (reinterpret_cast<uintptr_t>(bytes + pos) & 7u) != 0u) {
        cnt += ((bytes[pos++] & 0xC0u) != 0x80u) ? 1u : 0u;
    }
    while (pos + 8u <= len) {
        const uint64_t w = *reinterpret_cast<const uint64_t *>(bytes + pos);
        if ((w & 0x8080808080808080ULL) == 0ULL) {
            cnt += 8u;
        } else {
            cnt += static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(
                ((~w) | (w << 1u)) & 0x8080808080808080ULL)));
        }
        pos += 8u;
    }
    while (pos < len) {
        cnt += ((bytes[pos++] & 0xC0u) != 0x80u) ? 1u : 0u;
    }
    return cnt;
#else
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        cnt += ((bytes[i] & 0xC0u) != 0x80u) ? 1u : 0u;
    }
    return cnt;
#endif
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ inline uint32_t ReadOnlyLoadU32(const uint32_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ inline uint64_t ReadOnlyLoadU64(const uint64_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ReadOnlyLoadU4(const uint4 *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t StreamLoadU32(const uint32_t *ptr) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t StreamLoadU64(const uint64_t *ptr) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 StreamLoadU4(const uint4 *ptr) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t LoadL2OnlyU64(const uint64_t *ptr) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void StreamStoreU64(uint64_t *ptr, uint64_t val) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    __stcs(ptr, val);
#else
    *ptr = val;
#endif
}

// Pure-scalar out-of-line binary search returning segment index in a register (zero stack frame).
static __device__ __noinline__ uint32_t FindVNativeSegBinaryDev(
    const tqex_gpu_store_internal::VarcharNativeSegDesc *d_segs, uint32_t num_segs, uint64_t row) {
    if (d_segs == nullptr || num_segs == 0u) return 0xFFFFFFFFu;
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_segs[mid].row_start <= row) lo = mid;
        else hi = mid;
    }
    const auto &seg = d_segs[lo];
    return (row >= seg.row_start && row < seg.row_start + static_cast<uint64_t>(seg.row_count))
               ? lo
               : 0xFFFFFFFFu;
}

__device__ inline uint32_t VNativeSpanCharLenDev(const tqex_tl::VarcharNativeRowSpan &sp,
                                                 const uint64_t *sym, const uint8_t *slen) {
    if (sp.is_null != 0u || sp.len == 0u || sp.ptr == nullptr) return 0u;
    if (sp.is_fsst == 0u) return CountUtf8CodepointsSwar(sp.ptr, sp.len);
    if (sym == nullptr || slen == nullptr) return 0u;
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < sp.len;) {
        const uint8_t c = sp.ptr[i];
        if (c == 255u) {
            if (i + 1u < sp.len) {
                cnt += ((sp.ptr[i + 1u] & 0xC0u) != 0x80u) ? 1u : 0u;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (L > 0u) {
                const uint64_t w = sym[c];
                const uint64_t mask =
                    (L >= 8u) ? 0x8080808080808080ULL
                              : (((1ULL << (L << 3u)) - 1ULL) & 0x8080808080808080ULL);
                cnt += static_cast<uint32_t>(
                    __popcll(static_cast<unsigned long long>(((~w) | (w << 1u)) & mask)));
            }
            i += 1u;
        }
    }
    return cnt;
}

// Scalar-arg out-of-line slow fallback for non-LocalDict segments (FSST/RAW/CONST) and
// COL_VARCHAR_DICT. Returns -1LL iff row is NULL, else >= 0LL transformed length.
static __device__ __noinline__ int64_t LoadVarcharTransformedLenFlexSlowScalarDev(
    const GaggFlexVarcharRef *d_flex, uint64_t row, uint8_t val_transform) {
    if (d_flex == nullptr) return -1LL;
    const auto &fc = d_flex->flex;
    if (fc.kind == 2 && fc.d_dict_codes != nullptr && fc.d_row_ids == nullptr) {
        const uint32_t code = fc.d_dict_codes[row];
        if (code == 0xFFFFFFFFu) return -1LL;
        if (code == 0u || code > fc.dict_num_unique) return 0LL;
        const uint32_t blen = fc.d_dict_len[code];
        if (val_transform == TQEX_GAGG_VAL_VARCHAR_OCTET_LEN || blen == 0u) {
            return static_cast<int64_t>(blen);
        }
        const uint8_t *ptr = fc.d_dict_bytes + fc.d_dict_off[code];
        return static_cast<int64_t>(CountUtf8CodepointsSwar(ptr, blen));
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row, sym, slen);
    if (sp.is_null != 0u) return -1LL;
    if (val_transform == TQEX_GAGG_VAL_VARCHAR_OCTET_LEN) {
        return static_cast<int64_t>(tqex_gpu_store_internal::VNativeRowDecodedLenDev(sp, slen));
    }
    return static_cast<int64_t>(VNativeSpanCharLenDev(sp, sym, slen));
}

// 100% LEAF inline transformed-length loader (ZERO __noinline__ calls -> 0 stack frame, 0 spills).
// Valid strictly when ad.val_xform_leaf_ok == 1 (flat VARCHAR or all-LocalDict VNative with
// d_ephemeral_dict_len != nullptr). Returns -1LL iff row is NULL, else >= 0LL transformed length.
__device__ inline int64_t LoadVarcharTransformedLenLeafDev(const GaggDeviceCol &col,
                                                           uint64_t row, uint32_t &seg_hint) {
    if (col.is_flex_varchar != 0u) {
        const GaggFlexVarcharRef *fref_ptr = col.d_flex;
        if (fref_ptr == nullptr) return -1LL;
        const auto &fref = *fref_ptr;
        const auto &vn = fref.flex.vn;
        if (vn.d_segs == nullptr || vn.num_segs == 0u || fref.d_ephemeral_dict_len == nullptr ||
            fref.d_ephemeral_seg_dict_base == nullptr) {
            return -1LL;
        }
        uint32_t sidx = seg_hint;
        bool seg_ok = false;
        if (sidx < vn.num_segs) {
            const auto &seg = vn.d_segs[sidx];
            if (row >= seg.row_start &&
                row < seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                seg_ok = true;
            } else if (sidx + 1u < vn.num_segs) {
                const auto &nxt = vn.d_segs[sidx + 1u];
                if (row >= nxt.row_start &&
                    row < nxt.row_start + static_cast<uint64_t>(nxt.row_count)) {
                    sidx = sidx + 1u;
                    seg_ok = true;
                }
            }
        }
        if (!seg_ok) {
            uint32_t lo = 0u;
            uint32_t hi = vn.num_segs;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (vn.d_segs[mid].row_start <= row) lo = mid;
                else hi = mid;
            }
            const auto &seg = vn.d_segs[lo];
            if (row < seg.row_start ||
                row >= seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                return -1LL;
            }
            sidx = lo;
        }
        seg_hint = sidx;
        if (sidx >= fref.ephemeral_num_segs) return -1LL;
        const uint32_t seg_base = ReadOnlyLoadU32(&fref.d_ephemeral_seg_dict_base[sidx]);
        if (seg_base == 0xFFFFFFFFu) return -1LL;
        const auto &seg = vn.d_segs[sidx];
        const uint32_t row_in_seg = static_cast<uint32_t>(row - seg.row_start);
        uint32_t code = 0u;
        bool is_null = false;
        if (!TryReadVNativeLocalDictFromSeg(vn, sidx, row_in_seg, code, is_null) || is_null) {
            return -1LL;
        }
        return static_cast<int64_t>(ReadOnlyLoadU32(&fref.d_ephemeral_dict_len[seg_base + code]));
    }
    if (!ColRowValidFixed(col, row)) return -1LL;
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (col.val_transform == TQEX_GAGG_VAL_VARCHAR_OCTET_LEN) {
        return static_cast<int64_t>(len);
    }
    return static_cast<int64_t>(CountUtf8CodepointsSwar(p, len));
}

// Fast O(1) LocalDict ephemeral-length lookup (with 1-register segment hint) + exact fallback.
// Returns -1LL iff row is NULL, else >= 0LL transformed length.
__device__ inline int64_t LoadVarcharTransformedLenDevWithHint(const GaggDeviceCol &col,
                                                               uint64_t row, uint32_t &seg_hint) {
    if (col.is_flex_varchar != 0u) {
        const GaggFlexVarcharRef *fref_ptr = col.d_flex;
        if (fref_ptr == nullptr) return -1LL;
        const auto &fref = *fref_ptr;
        if (fref.flex.kind == 1 && fref.flex.d_row_ids == nullptr) {
            const auto &vn = fref.flex.vn;
            uint32_t sidx = seg_hint;
            bool seg_ok = false;
            if (sidx < vn.num_segs) {
                const auto &seg = vn.d_segs[sidx];
                if (row >= seg.row_start &&
                    row < seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                    seg_ok = true;
                } else if (sidx + 1u < vn.num_segs) {
                    const auto &nxt = vn.d_segs[sidx + 1u];
                    if (row >= nxt.row_start &&
                        row < nxt.row_start + static_cast<uint64_t>(nxt.row_count)) {
                        sidx = sidx + 1u;
                        seg_ok = true;
                    }
                }
            }
            if (!seg_ok) {
                sidx = FindVNativeSegBinaryDev(vn.d_segs, vn.num_segs, row);
            }
            if (sidx == 0xFFFFFFFFu) return -1LL;
            seg_hint = sidx;
            if (fref.d_ephemeral_dict_len != nullptr && fref.d_ephemeral_seg_dict_base != nullptr &&
                sidx < fref.ephemeral_num_segs) {
                const uint32_t seg_base = ReadOnlyLoadU32(&fref.d_ephemeral_seg_dict_base[sidx]);
                if (seg_base != 0xFFFFFFFFu) {
                    const auto &seg = vn.d_segs[sidx];
                    const uint32_t row_in_seg = static_cast<uint32_t>(row - seg.row_start);
                    uint32_t code = 0u;
                    bool is_null = false;
                    if (TryReadVNativeLocalDictFromSeg(vn, sidx, row_in_seg, code, is_null)) {
                        return is_null ? -1LL
                                       : static_cast<int64_t>(ReadOnlyLoadU32(
                                             &fref.d_ephemeral_dict_len[seg_base + code]));
                    }
                }
            }
        }
        return LoadVarcharTransformedLenFlexSlowScalarDev(fref_ptr, row, col.val_transform);
    }
    if (!ColRowValidFixed(col, row)) return -1LL;
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (col.val_transform == TQEX_GAGG_VAL_VARCHAR_OCTET_LEN) {
        return static_cast<int64_t>(len);
    }
    return static_cast<int64_t>(CountUtf8CodepointsSwar(p, len));
}
#endif

__host__ __device__ inline int64_t LoadVarcharTransformedLenI64(const GaggDeviceCol &col,
                                                                uint64_t row) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    uint32_t dummy_seg = 0xFFFFFFFFu;
    const int64_t v = LoadVarcharTransformedLenDevWithHint(col, row, dummy_seg);
    return (v < 0LL) ? 0LL : v;
#else
    if (col.is_flex_varchar != 0u) return 0LL;
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (col.val_transform == TQEX_GAGG_VAL_VARCHAR_OCTET_LEN) {
        return static_cast<int64_t>(len);
    }
    return static_cast<int64_t>(CountUtf8CodepointsSwar(p, len));
#endif
}

__host__ __device__ inline tqex_semantics::SignedI128 LoadNumericAsI128Fixed(
    const GaggDeviceCol &col, uint64_t row) {
    if (col.fixed_width != 0u) {
        const int64_t v = ReadNarrowedSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TQEX_TCR_I8:
        case TQEX_TCR_I16:
        case TQEX_TCR_I32:
        case TQEX_TCR_I64:
            return tqex_semantics::MakeI128FromI64(v);
        case TQEX_TCR_U8:
            return tqex_semantics::SignedI128{static_cast<uint64_t>(static_cast<uint8_t>(v)), 0LL};
        case TQEX_TCR_U16:
            return tqex_semantics::SignedI128{static_cast<uint64_t>(static_cast<uint16_t>(v)), 0LL};
        case TQEX_TCR_U32:
            return tqex_semantics::SignedI128{static_cast<uint64_t>(static_cast<uint32_t>(v)), 0LL};
        case TQEX_TCR_U64:
            return tqex_semantics::SignedI128{static_cast<uint64_t>(v), 0LL};
        case TQEX_TCR_BOOL:
            return tqex_semantics::SignedI128{static_cast<uint64_t>(v != 0LL), 0LL};
        default:
            return tqex_semantics::SignedI128{0ULL, 0LL};
        }
    }
    switch (col.dtype) {
    case TQEX_TCR_I8:
        return tqex_semantics::MakeI128FromI64(static_cast<const int8_t *>(col.data)[row]);
    case TQEX_TCR_I16:
        return tqex_semantics::MakeI128FromI64(static_cast<const int16_t *>(col.data)[row]);
    case TQEX_TCR_I32:
        return tqex_semantics::MakeI128FromI64(static_cast<const int32_t *>(col.data)[row]);
    case TQEX_TCR_I64:
        return tqex_semantics::MakeI128FromI64(static_cast<const int64_t *>(col.data)[row]);
    case TQEX_TCR_U8:
        return tqex_semantics::SignedI128{static_cast<const uint8_t *>(col.data)[row], 0LL};
    case TQEX_TCR_U16:
        return tqex_semantics::SignedI128{static_cast<const uint16_t *>(col.data)[row], 0LL};
    case TQEX_TCR_U32:
        return tqex_semantics::SignedI128{static_cast<const uint32_t *>(col.data)[row], 0LL};
    case TQEX_TCR_U64:
        return tqex_semantics::SignedI128{static_cast<const uint64_t *>(col.data)[row], 0LL};
    case TQEX_TCR_BOOL:
        return tqex_semantics::SignedI128{
            static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row] != 0u), 0LL};
    case TQEX_TCR_I128: {
        const TqexTcrI128 v = static_cast<const TqexTcrI128 *>(col.data)[row];
        return tqex_semantics::SignedI128{v.lo, v.hi};
    }
    default:
        return tqex_semantics::SignedI128{0ULL, 0LL};
    }
}

__host__ __device__ inline tqex_semantics::SignedI128 LoadNumericAsI128(const GaggDeviceCol &col,
                                                                        uint64_t row) {
    if (col.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        return tqex_semantics::MakeI128FromI64(LoadVarcharTransformedLenI64(col, row));
    }
    return LoadNumericAsI128Fixed(col, row);
}

__host__ __device__ inline double LoadNumericAsDoubleFixed(const GaggDeviceCol &col, uint64_t row) {
    if (col.fixed_width != 0u) {
        if (col.dtype == TQEX_TCR_F32) return static_cast<double>(static_cast<const float *>(col.data)[row]);
        if (col.dtype == TQEX_TCR_F64) return static_cast<const double *>(col.data)[row];
        const int64_t v = ReadNarrowedSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TQEX_TCR_I8:
        case TQEX_TCR_I16:
        case TQEX_TCR_I32:
        case TQEX_TCR_I64:  return static_cast<double>(v);
        case TQEX_TCR_U8:   return static_cast<double>(static_cast<uint8_t>(v));
        case TQEX_TCR_U16:  return static_cast<double>(static_cast<uint16_t>(v));
        case TQEX_TCR_U32:  return static_cast<double>(static_cast<uint32_t>(v));
        case TQEX_TCR_U64:  return static_cast<double>(static_cast<uint64_t>(v));
        case TQEX_TCR_BOOL: return (v != 0LL) ? 1.0 : 0.0;
        default:            return 0.0;
        }
    }
    switch (col.dtype) {
    case TQEX_TCR_I8:   return static_cast<double>(static_cast<const int8_t *>(col.data)[row]);
    case TQEX_TCR_I16:  return static_cast<double>(static_cast<const int16_t *>(col.data)[row]);
    case TQEX_TCR_I32:  return static_cast<double>(static_cast<const int32_t *>(col.data)[row]);
    case TQEX_TCR_I64:  return static_cast<double>(static_cast<const int64_t *>(col.data)[row]);
    case TQEX_TCR_U8:   return static_cast<double>(static_cast<const uint8_t *>(col.data)[row]);
    case TQEX_TCR_U16:  return static_cast<double>(static_cast<const uint16_t *>(col.data)[row]);
    case TQEX_TCR_U32:  return static_cast<double>(static_cast<const uint32_t *>(col.data)[row]);
    case TQEX_TCR_U64:  return static_cast<double>(static_cast<const uint64_t *>(col.data)[row]);
    case TQEX_TCR_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1.0 : 0.0;
    case TQEX_TCR_F32:  return static_cast<double>(static_cast<const float *>(col.data)[row]);
    case TQEX_TCR_F64:  return static_cast<const double *>(col.data)[row];
    case TQEX_TCR_I128: return SignedI128ToDouble(LoadNumericAsI128Fixed(col, row));
    default:            return 0.0;
    }
}

__host__ __device__ inline double LoadNumericAsDouble(const GaggDeviceCol &col, uint64_t row) {
    if (col.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        return static_cast<double>(LoadVarcharTransformedLenI64(col, row));
    }
    return LoadNumericAsDoubleFixed(col, row);
}

__host__ __device__ inline int64_t LoadIntKeyAsI64(const GaggDeviceCol &col, uint64_t row) {
    if (col.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        return LoadVarcharTransformedLenI64(col, row);
    }
    if (col.fixed_width != 0u) {
        const int64_t v = ReadNarrowedSignedI64(col.data, col.fixed_width, row);
        return (col.dtype == TQEX_TCR_BOOL) ? ((v != 0LL) ? 1LL : 0LL) : v;
    }
    switch (col.dtype) {
    case TQEX_TCR_I8:   return static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
    case TQEX_TCR_I16:  return static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
    case TQEX_TCR_I32:  return static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
    case TQEX_TCR_I64:  return static_cast<const int64_t *>(col.data)[row];
    case TQEX_TCR_U8:   return static_cast<int64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TQEX_TCR_U16:  return static_cast<int64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TQEX_TCR_U32:  return static_cast<int64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TQEX_TCR_U64:  return static_cast<int64_t>(static_cast<const uint64_t *>(col.data)[row]);
    case TQEX_TCR_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1LL : 0LL;
    default:            return 0LL;
    }
}

// Unsigned total-order key for <= 64-bit fixed types (DuckDB: -Inf < finite < +Inf < NaN, -0 == +0).
__host__ __device__ inline uint64_t EncodeTotalOrderKey64Fixed(const GaggDeviceCol &col,
                                                               uint64_t row) {
    if (col.fixed_width != 0u) {
        if (col.dtype == TQEX_TCR_F32) {
            return static_cast<uint64_t>(
                tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
        }
        if (col.dtype == TQEX_TCR_F64) {
            return tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
        }
        const int64_t v = ReadNarrowedSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TQEX_TCR_I8: return tqex_expr_inline::SignedOrderBits<uint8_t>(v);
        case TQEX_TCR_I16: return tqex_expr_inline::SignedOrderBits<uint16_t>(v);
        case TQEX_TCR_I32: return tqex_expr_inline::SignedOrderBits<uint32_t>(v);
        case TQEX_TCR_I64: return tqex_expr_inline::SignedOrderBits<uint64_t>(v);
        case TQEX_TCR_U8:   return static_cast<uint64_t>(static_cast<uint8_t>(v));
        case TQEX_TCR_U16:  return static_cast<uint64_t>(static_cast<uint16_t>(v));
        case TQEX_TCR_U32:  return static_cast<uint64_t>(static_cast<uint32_t>(v));
        case TQEX_TCR_U64:  return static_cast<uint64_t>(v);
        case TQEX_TCR_BOOL: return (v != 0LL) ? 1ULL : 0ULL;
        default:            return 0ULL;
        }
    }
    switch (col.dtype) {
    case TQEX_TCR_I8:
        return tqex_expr_inline::SignedOrderBits<uint8_t>(static_cast<const int8_t *>(col.data)[row]);
    case TQEX_TCR_I16:
        return tqex_expr_inline::SignedOrderBits<uint16_t>(static_cast<const int16_t *>(col.data)[row]);
    case TQEX_TCR_I32:
        return tqex_expr_inline::SignedOrderBits<uint32_t>(static_cast<const int32_t *>(col.data)[row]);
    case TQEX_TCR_I64:
        return tqex_expr_inline::SignedOrderBits<uint64_t>(static_cast<const int64_t *>(col.data)[row]);
    case TQEX_TCR_U8:   return static_cast<const uint8_t *>(col.data)[row];
    case TQEX_TCR_U16:  return static_cast<const uint16_t *>(col.data)[row];
    case TQEX_TCR_U32:  return static_cast<const uint32_t *>(col.data)[row];
    case TQEX_TCR_U64:  return static_cast<const uint64_t *>(col.data)[row];
    case TQEX_TCR_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
    case TQEX_TCR_F32:
        return static_cast<uint64_t>(
            tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
    case TQEX_TCR_F64:
        return tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
    default:
        return 0ULL;
    }
}

__host__ __device__ inline uint64_t EncodeTotalOrderKey64(const GaggDeviceCol &col, uint64_t row) {
    if (col.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        return static_cast<uint64_t>(LoadVarcharTransformedLenI64(col, row)) ^
               0x8000000000000000ULL;
    }
    return EncodeTotalOrderKey64Fixed(col, row);
}

__host__ __device__ inline void DecodeTotalOrderKey64(void *dst, int32_t dtype, uint64_t idx,
                                                      uint64_t key) {
    switch (dtype) {
    case TQEX_TCR_I8:
        static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(tqex_expr_inline::SignedOrderBits<uint8_t>(key));
        break;
    case TQEX_TCR_I16:
        static_cast<int16_t *>(dst)[idx] = static_cast<int16_t>(tqex_expr_inline::SignedOrderBits<uint16_t>(key));
        break;
    case TQEX_TCR_I32:
        static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(tqex_expr_inline::SignedOrderBits<uint32_t>(key));
        break;
    case TQEX_TCR_I64:
        static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(tqex_expr_inline::SignedOrderBits<uint64_t>(key));
        break;
    case TQEX_TCR_U8:   static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(key); break;
    case TQEX_TCR_U16:  static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(key); break;
    case TQEX_TCR_U32:  static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(key); break;
    case TQEX_TCR_U64:  static_cast<uint64_t *>(dst)[idx] = key; break;
    case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst)[idx] = (key != 0ULL) ? 1u : 0u; break;
    case TQEX_TCR_F32:
        static_cast<float *>(dst)[idx] =
            tqex_tcr_prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(key));
        break;
    case TQEX_TCR_F64:
        static_cast<double *>(dst)[idx] = tqex_tcr_prim::CanonicalOrderKeyToDouble(key);
        break;
    default:
        break;
    }
}

__host__ __device__ inline uint64_t HashSingleValue(const GaggDeviceCol &col, uint64_t row) {
    if (col.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        return SplitMix64(EncodeTotalOrderKey64(col, row));
    }
    switch (col.dtype) {
    case TQEX_TCR_I8:
    case TQEX_TCR_I16:
    case TQEX_TCR_I32:
    case TQEX_TCR_I64:
    case TQEX_TCR_U8:
    case TQEX_TCR_U16:
    case TQEX_TCR_U32:
    case TQEX_TCR_U64:
    case TQEX_TCR_BOOL:
    case TQEX_TCR_F32:
    case TQEX_TCR_F64:
        return SplitMix64(EncodeTotalOrderKey64(col, row));
    case TQEX_TCR_I128: {
        const TqexTcrI128 v = static_cast<const TqexTcrI128 *>(col.data)[row];
        return CombineHash64(SplitMix64(v.lo), SplitMix64(static_cast<uint64_t>(v.hi)));
    }
    case TQEX_TCR_VARCHAR:
        return HashVarcharRow(col, row);
    default:
        return 0ULL;
    }
}

__host__ __device__ inline bool SingleValuesEqual(const GaggDeviceCol &col, uint64_t row_a,
                                                  uint64_t row_b) {
    if (col.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        return EncodeTotalOrderKey64(col, row_a) == EncodeTotalOrderKey64(col, row_b);
    }
    if (col.dtype == TQEX_TCR_VARCHAR) return VarcharRowsEqual(col, row_a, row_b);
    if (col.dtype == TQEX_TCR_I128) {
        const TqexTcrI128 a = static_cast<const TqexTcrI128 *>(col.data)[row_a];
        const TqexTcrI128 b = static_cast<const TqexTcrI128 *>(col.data)[row_b];
        return a.lo == b.lo && a.hi == b.hi;
    }
    return EncodeTotalOrderKey64(col, row_a) == EncodeTotalOrderKey64(col, row_b);
}

__host__ __device__ inline int CompareSingleValuesNonNull(const GaggDeviceCol &col, uint64_t row_a,
                                                          uint64_t row_b) {
    if (col.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        const uint64_t ka = EncodeTotalOrderKey64(col, row_a);
        const uint64_t kb = EncodeTotalOrderKey64(col, row_b);
        return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
    }
    if (col.dtype == TQEX_TCR_VARCHAR) return CompareVarcharRows(col, row_a, row_b);
    if (col.dtype == TQEX_TCR_I128) {
        return tqex_semantics::CmpI128(LoadNumericAsI128(col, row_a),
                                       LoadNumericAsI128(col, row_b));
    }
    const uint64_t ka = EncodeTotalOrderKey64(col, row_a);
    const uint64_t kb = EncodeTotalOrderKey64(col, row_b);
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}

// Inline fixed-width / dictionary-code 64-bit & 128-bit key packing helpers.
// 100% injective across all bit patterns (including signed/unsigned extremes, narrowed storage
// widths, -0.0, NaN, nullable columns via explicit validity bits, COL_VARCHAR_DICT uint32_t global
// dictionary codes, and 3-4 narrow fixed columns packed into 64 or 128 bits).
__host__ __device__ inline bool CanPackDistinctValAsU32(const GaggDeviceCol &col) {
    if (col.is_flex_varchar != 0u || col.data == nullptr) return false;
    if (Is32BitOrNarrowerDType(col.dtype)) return true;
    if ((col.dtype == TQEX_TCR_I64 || col.dtype == TQEX_TCR_U64) &&
        (col.fixed_width == 1u || col.fixed_width == 2u || col.fixed_width == 4u)) {
        return true;
    }
    return false;
}

__host__ __device__ inline bool CanPackKeyAsU32(const GaggDeviceCol &col) {
    return col.has_nulls == 0u && CanPackDistinctValAsU32(col);
}

__host__ __device__ inline uint32_t InlineKeyColValBits(const GaggDeviceCol &col) {
    if (col.is_flex_varchar == 2u) {
        return (col.d_flex != nullptr && col.byte_count < 0xFFFFFFFFULL) ? 32u : 0u;
    }
    if (col.is_flex_varchar != 0u || col.data == nullptr || !IsFixed64EncodableDType(col.dtype)) {
        return 0u;
    }
    if (col.dtype == TQEX_TCR_BOOL) return 1u;
    if (col.dtype == TQEX_TCR_I8 || col.dtype == TQEX_TCR_U8) return 8u;
    if (col.dtype == TQEX_TCR_I16 || col.dtype == TQEX_TCR_U16) return 16u;
    if (col.dtype == TQEX_TCR_I32 || col.dtype == TQEX_TCR_U32 || col.dtype == TQEX_TCR_F32) {
        return 32u;
    }
    if (col.dtype == TQEX_TCR_I64 || col.dtype == TQEX_TCR_U64) {
        if (col.fixed_width == 1u) return 8u;
        if (col.fixed_width == 2u) return 16u;
        if (col.fixed_width == 4u) return 32u;
        return 64u;
    }
    if (col.dtype == TQEX_TCR_F64) return 64u;
    return 0u;
}

struct InlineKeyPackPlan {
    uint8_t mode = 0u;      // 0 = unsupported, 1 = inline64, 2 = inline128
    uint8_t num_keys = 0u;
    uint8_t fast_kind = 0u; // 1 = 1x non-null fixed64, 2 = 2x non-null fixed<=32b, 3 = 2x non-null fixed64 (128b), 0 = general
    uint8_t has_vdict = 0u;
    uint8_t word_idx[TQEX_GROUPED_AGG_MAX_KEYS]{};
    uint8_t val_shift[TQEX_GROUPED_AGG_MAX_KEYS]{};
    uint8_t val_bits[TQEX_GROUPED_AGG_MAX_KEYS]{};
    uint8_t valid_word[TQEX_GROUPED_AGG_MAX_KEYS]{};
    uint8_t valid_bit[TQEX_GROUPED_AGG_MAX_KEYS]{};
};

struct InlineKeyMaterializeView {
    InlineKeyPackPlan plan{};
    const uint64_t *d_k0 = nullptr;
    const uint64_t *d_k1 = nullptr;
};

__host__ __device__ inline InlineKeyPackPlan BuildInlineKeyPackPlan(const GaggKeySet &keys) {
    InlineKeyPackPlan p{};
    if (keys.num_keys == 0u || keys.num_keys > TQEX_GROUPED_AGG_MAX_KEYS) return p;
    p.num_keys = static_cast<uint8_t>(keys.num_keys);
    for (uint32_t k = 0u; k < TQEX_GROUPED_AGG_MAX_KEYS; ++k) p.valid_word[k] = 0xFFu;

    // Fast path 1: single non-null fixed-width <= 64-bit column.
    if (keys.num_keys == 1u) {
        const GaggDeviceCol &c0 = keys.cols[0];
        if (c0.has_nulls == 0u && c0.is_flex_varchar == 0u && c0.data != nullptr &&
            IsFixed64EncodableDType(c0.dtype)) {
            p.mode = 1u;
            p.fast_kind = 1u;
            p.word_idx[0] = 0u;
            p.val_shift[0] = 0u;
            p.val_bits[0] = 64u;
            return p;
        }
    }
    // Fast path 2: two non-null fixed-width <= 32-bit columns.
    if (keys.num_keys == 2u && CanPackKeyAsU32(keys.cols[0]) && CanPackKeyAsU32(keys.cols[1])) {
        p.mode = 1u;
        p.fast_kind = 2u;
        p.word_idx[0] = 0u;
        p.val_shift[0] = 32u;
        p.val_bits[0] = 32u;
        p.word_idx[1] = 0u;
        p.val_shift[1] = 0u;
        p.val_bits[1] = 32u;
        return p;
    }

    uint32_t vbits[TQEX_GROUPED_AGG_MAX_KEYS]{};
    uint8_t needs_vb[TQEX_GROUPED_AGG_MAX_KEYS]{};
    uint32_t total_bits = 0u;
    uint8_t any_vdict = 0u;
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &c = keys.cols[k];
        const uint32_t vb = InlineKeyColValBits(c);
        if (vb == 0u) return p;
        if (c.is_flex_varchar == 2u) any_vdict = 1u;
        const uint8_t nv = (c.is_flex_varchar == 0u && c.has_nulls != 0u) ? 1u : 0u;
        vbits[k] = vb;
        needs_vb[k] = nv;
        total_bits += vb + static_cast<uint32_t>(nv);
    }
    p.has_vdict = any_vdict;

    // General 64-bit inline packing (supports nullable keys, COL_VARCHAR_DICT, 3-4+ narrow keys).
    if (total_bits <= 64u) {
        uint32_t bit = 0u;
        for (uint32_t k = 0u; k < keys.num_keys; ++k) {
            p.word_idx[k] = 0u;
            p.val_shift[k] = static_cast<uint8_t>(bit);
            p.val_bits[k] = static_cast<uint8_t>(vbits[k]);
            bit += vbits[k];
            if (needs_vb[k] != 0u) {
                p.valid_word[k] = 0u;
                p.valid_bit[k] = static_cast<uint8_t>(bit);
                ++bit;
            }
        }
        p.mode = 1u;
        p.fast_kind = 0u;
        return p;
    }

    // Fast path 3: two non-null fixed-width 64-bit columns -> 128-bit inline key.
    if (keys.num_keys == 2u && any_vdict == 0u && needs_vb[0] == 0u && needs_vb[1] == 0u) {
        p.mode = 2u;
        p.fast_kind = 3u;
        p.word_idx[0] = 0u;
        p.val_shift[0] = 0u;
        p.val_bits[0] = 64u;
        p.word_idx[1] = 1u;
        p.val_shift[1] = 0u;
        p.val_bits[1] = 64u;
        return p;
    }

    // General 128-bit inline packing: First-Fit Decreasing over power-of-two value widths into
    // two 64-bit words, then pack any 1-bit validity flags into remaining bits.
    if (total_bits <= 128u) {
        uint32_t used[2] = {0u, 0u};
        const uint32_t sizes[5] = {64u, 32u, 16u, 8u, 1u};
        for (uint32_t si = 0u; si < 5u; ++si) {
            const uint32_t sz = sizes[si];
            for (uint32_t k = 0u; k < keys.num_keys; ++k) {
                if (vbits[k] != sz) continue;
                uint8_t w = (used[0] + sz <= 64u) ? 0u : ((used[1] + sz <= 64u) ? 1u : 0xFFu);
                if (w == 0xFFu) return p;
                p.word_idx[k] = w;
                p.val_shift[k] = static_cast<uint8_t>(used[w]);
                p.val_bits[k] = static_cast<uint8_t>(sz);
                used[w] += sz;
            }
        }
        for (uint32_t k = 0u; k < keys.num_keys; ++k) {
            if (needs_vb[k] == 0u) continue;
            uint8_t w = (used[0] < 64u) ? 0u : ((used[1] < 64u) ? 1u : 0xFFu);
            if (w == 0xFFu) return p;
            p.valid_word[k] = w;
            p.valid_bit[k] = static_cast<uint8_t>(used[w]);
            ++used[w];
        }
        p.mode = 2u;
        p.fast_kind = 0u;
        return p;
    }
    return p;
}

__host__ __device__ inline uint64_t EncodeInlineKeyFieldRaw(const GaggDeviceCol &col, uint64_t row,
                                                            uint32_t val_bits, bool &valid_out) {
    if (col.is_flex_varchar == 2u) {
        valid_out = true;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const uint32_t code = NormFlexDictCode(col.d_flex->flex, row);
        return static_cast<uint64_t>(code);
#else
        (void)row;
        (void)val_bits;
        return 0ULL;
#endif
    }
    valid_out = ColRowValidFixed(col, row);
    if (!valid_out) return 0ULL;
    const uint64_t ord = EncodeTotalOrderKey64Fixed(col, row);
    if (val_bits >= 64u) return ord;
    return ord & ((1ULL << val_bits) - 1ULL);
}

// Strict non-null 1-key / 2-key fixed inline checks (used by specialized CMS/Bloom kernels
// that read s_kcol0 / s_kcol1 directly without null bitmasks or dict-code indirection).
__host__ __device__ inline bool CanUseSimpleFixedInline64Key(const GaggKeySet &keys,
                                                             bool &is_pair32_out) {
    is_pair32_out = false;
    if (keys.num_keys == 1u) {
        const GaggDeviceCol &c0 = keys.cols[0];
        return c0.has_nulls == 0u && c0.is_flex_varchar == 0u && c0.data != nullptr &&
               IsFixed64EncodableDType(c0.dtype);
    }
    if (keys.num_keys == 2u && CanPackKeyAsU32(keys.cols[0]) && CanPackKeyAsU32(keys.cols[1])) {
        is_pair32_out = true;
        return true;
    }
    return false;
}

__host__ __device__ inline bool CanUseSimpleFixed2Key128(const GaggKeySet &keys) {
    if (keys.num_keys != 2u) return false;
    for (uint32_t k = 0u; k < 2u; ++k) {
        const GaggDeviceCol &c = keys.cols[k];
        if (c.has_nulls != 0u || c.is_flex_varchar != 0u || c.data == nullptr ||
            !IsFixed64EncodableDType(c.dtype)) {
            return false;
        }
    }
    return true;
}

__host__ __device__ inline bool CanUseInlineFixed64Key(const GaggKeySet &keys,
                                                       bool &is_pair32_out) {
    const InlineKeyPackPlan plan = BuildInlineKeyPackPlan(keys);
    is_pair32_out = (plan.mode == 1u && plan.fast_kind != 1u);
    return plan.mode == 1u;
}

__host__ __device__ inline uint64_t LoadInlineFixed64KeyWithPlan(const GaggKeySet &keys,
                                                                 const InlineKeyPackPlan &plan,
                                                                 uint64_t row) {
    if (plan.fast_kind == 1u) return EncodeTotalOrderKey64Fixed(keys.cols[0], row);
    if (plan.fast_kind == 2u) {
        const uint64_t hi = static_cast<uint64_t>(
            static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(keys.cols[0], row)));
        const uint64_t lo = static_cast<uint64_t>(
            static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(keys.cols[1], row)));
        return (hi << 32u) | lo;
    }
    uint64_t packed = 0ULL;
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        bool valid = true;
        const uint64_t raw = EncodeInlineKeyFieldRaw(keys.cols[k], row, plan.val_bits[k], valid);
        packed |= (raw << plan.val_shift[k]);
        if (plan.valid_word[k] != 0xFFu && valid) {
            packed |= (1ULL << plan.valid_bit[k]);
        }
    }
    return packed;
}

__host__ __device__ inline uint64_t LoadInlineFixed64Key(const GaggKeySet &keys, uint64_t row,
                                                         bool is_pair32) {
    if (!is_pair32) {
        return EncodeTotalOrderKey64Fixed(keys.cols[0], row);
    }
    if (keys.num_keys == 2u && keys.cols[0].has_nulls == 0u && keys.cols[1].has_nulls == 0u &&
        keys.cols[0].is_flex_varchar == 0u && keys.cols[1].is_flex_varchar == 0u) {
        const uint64_t hi = static_cast<uint64_t>(
            static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(keys.cols[0], row)));
        const uint64_t lo = static_cast<uint64_t>(
            static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(keys.cols[1], row)));
        return (hi << 32u) | lo;
    }
    uint64_t packed = 0ULL;
    uint32_t bit = 0u;
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &c = keys.cols[k];
        const uint32_t vb = InlineKeyColValBits(c);
        bool valid = true;
        const uint64_t raw = EncodeInlineKeyFieldRaw(c, row, vb, valid);
        packed |= (raw << bit);
        bit += vb;
        if (c.is_flex_varchar == 0u && c.has_nulls != 0u) {
            if (valid) packed |= (1ULL << bit);
            ++bit;
        }
    }
    return packed;
}

__host__ __device__ inline bool CanUseInlineFixed2Key128(const GaggKeySet &keys) {
    return BuildInlineKeyPackPlan(keys).mode == 2u;
}

__host__ __device__ inline void LoadInlineFixed128KeyWithPlan(const GaggKeySet &keys,
                                                              const InlineKeyPackPlan &plan,
                                                              uint64_t row, uint64_t &k0_out,
                                                              uint64_t &k1_out) {
    if (plan.fast_kind == 3u) {
        k0_out = EncodeTotalOrderKey64Fixed(keys.cols[0], row);
        k1_out = EncodeTotalOrderKey64Fixed(keys.cols[1], row);
        return;
    }
    uint64_t w[2] = {0ULL, 0ULL};
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        bool valid = true;
        const uint64_t raw = EncodeInlineKeyFieldRaw(keys.cols[k], row, plan.val_bits[k], valid);
        w[plan.word_idx[k]] |= (raw << plan.val_shift[k]);
        if (plan.valid_word[k] != 0xFFu && valid) {
            w[plan.valid_word[k]] |= (1ULL << plan.valid_bit[k]);
        }
    }
    k0_out = w[0];
    k1_out = w[1];
}

__host__ __device__ inline void LoadInlineFixed128Key(const GaggKeySet &keys, uint64_t row,
                                                      uint64_t &k0_out, uint64_t &k1_out) {
    if (keys.num_keys == 2u && keys.cols[0].has_nulls == 0u && keys.cols[1].has_nulls == 0u &&
        keys.cols[0].is_flex_varchar == 0u && keys.cols[1].is_flex_varchar == 0u) {
        k0_out = EncodeTotalOrderKey64Fixed(keys.cols[0], row);
        k1_out = EncodeTotalOrderKey64Fixed(keys.cols[1], row);
        return;
    }
    const InlineKeyPackPlan plan = BuildInlineKeyPackPlan(keys);
    LoadInlineFixed128KeyWithPlan(keys, plan, row, k0_out, k1_out);
}

__host__ __device__ inline uint64_t HashInlineFixed2Key128(const GaggKeySet &keys, uint64_t row) {
    uint64_t k0 = 0ULL;
    uint64_t k1 = 0ULL;
    LoadInlineFixed128Key(keys, row, k0, k1);
    uint64_t h = 0x243F6A8885A308D3ULL;
    h = CombineHash64(h, SplitMix64(k0));
    h = CombineHash64(h, SplitMix64(k1));
    return (h == 0ULL) ? 1ULL : h;
}

__host__ __device__ inline uint8_t DecodeInlineKeyColValue(const GaggDeviceCol &col,
                                                           const InlineKeyPackPlan &plan,
                                                           uint32_t key_idx, uint64_t k0,
                                                           uint64_t k1, void *dst_data,
                                                           uint64_t dst_idx) {
    bool valid = true;
    if (plan.valid_word[key_idx] != 0xFFu) {
        const uint64_t vw = (plan.valid_word[key_idx] == 0u) ? k0 : k1;
        valid = ((vw >> plan.valid_bit[key_idx]) & 1ULL) != 0ULL;
    }
    if (!valid) {
        switch (col.dtype) {
        case TQEX_TCR_I8:   static_cast<int8_t *>(dst_data)[dst_idx] = 0; break;
        case TQEX_TCR_I16:  static_cast<int16_t *>(dst_data)[dst_idx] = 0; break;
        case TQEX_TCR_I32:  static_cast<int32_t *>(dst_data)[dst_idx] = 0; break;
        case TQEX_TCR_I64:  static_cast<int64_t *>(dst_data)[dst_idx] = 0; break;
        case TQEX_TCR_U8:
        case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst_data)[dst_idx] = 0u; break;
        case TQEX_TCR_U16:  static_cast<uint16_t *>(dst_data)[dst_idx] = 0u; break;
        case TQEX_TCR_U32:  static_cast<uint32_t *>(dst_data)[dst_idx] = 0u; break;
        case TQEX_TCR_U64:  static_cast<uint64_t *>(dst_data)[dst_idx] = 0ULL; break;
        case TQEX_TCR_F32:  static_cast<float *>(dst_data)[dst_idx] = 0.0f; break;
        case TQEX_TCR_F64:  static_cast<double *>(dst_data)[dst_idx] = 0.0; break;
        default: break;
        }
        return 0u;
    }
    const uint64_t w = (plan.word_idx[key_idx] == 0u) ? k0 : k1;
    const uint32_t vb = plan.val_bits[key_idx];
    const uint64_t raw = (vb >= 64u) ? w : ((w >> plan.val_shift[key_idx]) & ((1ULL << vb) - 1ULL));
    if ((col.dtype == TQEX_TCR_I64 || col.dtype == TQEX_TCR_U64) && vb < 64u) {
        int64_t sv = 0LL;
        if (vb == 8u) sv = static_cast<int64_t>(static_cast<int8_t>(raw));
        else if (vb == 16u) sv = static_cast<int64_t>(static_cast<int16_t>(raw));
        else sv = static_cast<int64_t>(static_cast<int32_t>(raw));
        if (col.dtype == TQEX_TCR_I64) static_cast<int64_t *>(dst_data)[dst_idx] = sv;
        else static_cast<uint64_t *>(dst_data)[dst_idx] = static_cast<uint64_t>(sv);
        return 1u;
    }
    DecodeTotalOrderKey64(dst_data, col.dtype, dst_idx, raw);
    return 1u;
}

static __host__ __device__ __noinline__ uint64_t HashKeyTuple(const GaggKeySet &keys, uint64_t row) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &col = keys.cols[k];
        if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const auto &fref = *col.d_flex;
            const auto &fc = fref.flex;
            if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
                const uint32_t code = NormFlexDictCode(fc, row);
                if (code == 0xFFFFFFFFu) {
                    h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    h = CombineHash64(h, SplitMix64(static_cast<uint64_t>(code)));
                }
            } else if (fc.kind == 1 && fc.d_row_ids == nullptr) {
                uint32_t r_in_seg = 0u;
                const uint32_t seg_idx =
                    tqex_gpu_store_internal::FindVNativeSegDev(fc.vn, row, r_in_seg);
                if (seg_idx == 0xFFFFFFFFu) {
                    h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    bool hashed_fast = false;
                    if (fref.d_ephemeral_dict_h64 != nullptr &&
                        seg_idx < fref.ephemeral_num_segs) {
                        const uint32_t seg_base = fref.d_ephemeral_seg_dict_base[seg_idx];
                        if (seg_base != 0xFFFFFFFFu) {
                            uint32_t code = 0u;
                            bool is_null = false;
                            if (TryReadVNativeLocalDictFromSeg(fc.vn, seg_idx, r_in_seg, code,
                                                               is_null)) {
                                if (is_null) {
                                    h = CombineHash64(
                                        h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                                } else {
                                    h = CombineHash64(h, fref.d_ephemeral_dict_h64[seg_base + code]);
                                }
                                hashed_fast = true;
                            }
                        }
                    }
                    if (!hashed_fast) {
                        const uint64_t *sym = nullptr;
                        const uint8_t *slen = nullptr;
                        const auto sp = tqex_gpu_store_internal::ReadVNativeSegRowDev(
                            fc.vn, seg_idx, r_in_seg, sym, slen);
                        if (sp.is_null != 0u) {
                            h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                        } else {
                            h = CombineHash64(h, FastVNativeRowHash64Dev(sp, sym, slen));
                        }
                    }
                }
            } else {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row, sym, slen);
                if (sp.is_null != 0u) {
                    h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    h = CombineHash64(h, FastVNativeRowHash64Dev(sp, sym, slen));
                }
            }
#endif
            continue;
        }
        if (!ColRowValid(col, row)) {
            h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
        } else {
            h = CombineHash64(h, HashSingleValue(col, row));
        }
    }
    return (h == 0ULL) ? 1ULL : h;
}

static __host__ __device__ __noinline__ bool KeyTuplesEqual(const GaggKeySet &keys, uint64_t row_a,
                                               uint64_t row_b) {
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        if (keys.cols[k].dtype == TQEX_TCR_VARCHAR) continue;
        const bool va = ColRowValid(keys.cols[k], row_a);
        const bool vb = ColRowValid(keys.cols[k], row_b);
        if (va != vb) return false;
        if (!va) continue;
        if (!SingleValuesEqual(keys.cols[k], row_a, row_b)) return false;
    }
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &col = keys.cols[k];
        if (col.dtype != TQEX_TCR_VARCHAR) continue;
        if (col.is_flex_varchar != 0u) {
            if (!VarcharRowsEqual(col, row_a, row_b)) return false;
            continue;
        }
        const bool va = ColRowValid(col, row_a);
        const bool vb = ColRowValid(col, row_b);
        if (va != vb) return false;
        if (!va) continue;
        if (!VarcharRowsEqual(col, row_a, row_b)) return false;
    }
    return true;
}

// Canonical total order on multi-key tuples (NULLS FIRST, -Inf < finite < +Inf < NaN, -0 == +0).
static __host__ __device__ __noinline__ int CompareKeyTuples(const GaggKeySet &keys, uint64_t row_a,
                                                uint64_t row_b) {
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &col = keys.cols[k];
        if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const auto &fc = col.d_flex->flex;
            if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
                const uint32_t ca = NormFlexDictCode(fc, row_a);
                const uint32_t cb = NormFlexDictCode(fc, row_b);
                if (ca == cb) continue;
                if (ca == 0xFFFFFFFFu) return -1;
                if (cb == 0xFFFFFFFFu) return 1;
            }
            if (fc.kind == 1 && fc.d_row_ids == nullptr) {
                uint32_t ra = 0u;
                uint32_t rb = 0u;
                const uint32_t seg_a = tqex_gpu_store_internal::FindVNativeSegDev(fc.vn, row_a, ra);
                const uint32_t seg_b = tqex_gpu_store_internal::FindVNativeSegDev(fc.vn, row_b, rb);
                if (seg_a == seg_b && seg_a != 0xFFFFFFFFu) {
                    uint32_t ca = 0u;
                    uint32_t cb = 0u;
                    bool na = false;
                    bool nb = false;
                    if (TryReadVNativeLocalDictFromSeg(fc.vn, seg_a, ra, ca, na) &&
                        TryReadVNativeLocalDictFromSeg(fc.vn, seg_b, rb, cb, nb)) {
                        if (na != nb) return na ? -1 : 1;
                        if (na || ca == cb) continue;
                        const auto sp_a = ReadVNativeLocalDictSpanByCode(fc.vn, seg_a, ca);
                        const auto sp_b = ReadVNativeLocalDictSpanByCode(fc.vn, seg_b, cb);
                        const int cmp =
                            tqex_tl::FsstCompareRow(sp_a, nullptr, nullptr, sp_b, nullptr, nullptr);
                        if (cmp != 0) return cmp;
                        continue;
                    }
                }
                const uint64_t *sym_a = nullptr;
                const uint8_t *slen_a = nullptr;
                const uint64_t *sym_b = nullptr;
                const uint8_t *slen_b = nullptr;
                tqex_tl::VarcharNativeRowSpan sp_a{};
                tqex_tl::VarcharNativeRowSpan sp_b{};
                if (seg_a == 0xFFFFFFFFu) sp_a.is_null = 1u;
                else sp_a = tqex_gpu_store_internal::ReadVNativeSegRowDev(fc.vn, seg_a, ra, sym_a, slen_a);
                if (seg_b == 0xFFFFFFFFu) sp_b.is_null = 1u;
                else sp_b = tqex_gpu_store_internal::ReadVNativeSegRowDev(fc.vn, seg_b, rb, sym_b, slen_b);
                if (sp_a.is_null != sp_b.is_null) return (sp_a.is_null != 0u) ? -1 : 1;
                if (sp_a.is_null != 0u) continue;
                const int cmp = tqex_tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
                if (cmp != 0) return cmp;
                continue;
            }
            const uint64_t *sym_a = nullptr;
            const uint8_t *slen_a = nullptr;
            const uint64_t *sym_b = nullptr;
            const uint8_t *slen_b = nullptr;
            const auto sp_a = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row_a, sym_a, slen_a);
            const auto sp_b = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, row_b, sym_b, slen_b);
            if (sp_a.is_null != sp_b.is_null) return (sp_a.is_null != 0u) ? -1 : 1;
            if (sp_a.is_null != 0u) continue;
            const int cmp = tqex_tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
            if (cmp != 0) return cmp;
#endif
            continue;
        }
        const bool va = ColRowValid(col, row_a);
        const bool vb = ColRowValid(col, row_b);
        if (!va && !vb) continue;
        if (!va) return -1;
        if (!vb) return 1;
        const int cmp = CompareSingleValuesNonNull(col, row_a, row_b);
        if (cmp != 0) return cmp;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Portable Lock-Free Device Atomics (Zero Spin-Locks, CUDA + ROCm Safe)
// ---------------------------------------------------------------------------

#if defined(__CUDACC__) || defined(__HIPCC__)

// Per-thread segment cursor eliminating repeated FindVNativeSegDev binary searches across
// contiguous block row chunks for all-fixed/VDict tuples and multi-key tuples with up to 2
// resident VNative VARCHAR columns (both LocalDict ephemeral-hashed and FSST/RAW segments).
// Uses explicit scalar slots (s0, s1) and bit-packed flags with zero dynamic array indexing
// so the compiler promotes every field to scalar registers (zero local-memory stack frame).
struct VNativeSegSlot {
    uint32_t seg_idx = 0xFFFFFFFFu;
    uint32_t seg_base = 0xFFFFFFFFu;
    uint64_t row_start = 0ULL;
    uint64_t row_end = 0ULL;
    uint32_t num_entries = 0u;
    // bits 0..7 = key_idx, 8..15 = bit_width, 16..23 = valid_kind, bit 24 = is_local_dict
    uint32_t flags = 0xFFu;
    const uint8_t *packed = nullptr;
    const uint64_t *vwords = nullptr;

    __device__ inline uint32_t KeyIdx() const { return flags & 0xFFu; }
    __device__ inline uint8_t BitWidth() const { return static_cast<uint8_t>((flags >> 8u) & 0xFFu); }
    __device__ inline uint8_t ValidKind() const { return static_cast<uint8_t>((flags >> 16u) & 0xFFu); }
    __device__ inline uint8_t IsLocalDict() const { return static_cast<uint8_t>((flags >> 24u) & 1u); }
    __device__ inline void SetKeyIdx(uint32_t k) {
        flags = (flags & ~0xFFu) | (k & 0xFFu);
    }
    __device__ inline void SetSegFlags(uint8_t bw, uint8_t vk, uint8_t is_ld) {
        flags = (flags & 0xFFu) | (static_cast<uint32_t>(bw) << 8u) |
                (static_cast<uint32_t>(vk) << 16u) | (static_cast<uint32_t>(is_ld & 1u) << 24u);
    }
};

struct VNativeSegCursor {
    // 0 = uninit, 1 = all fixed64/VDict inline, 2 = 1 VNative + fixed64/VDict,
    // 0xFF = generic fallback (HashKeyTuple)
    uint8_t mode = 0u;
    VNativeSegSlot s0{};
};

static __device__ __noinline__ uint64_t HashVNativeSegRowSlowDev(
    const tqex_gpu_store_internal::VNativeColView &vn, uint32_t seg_idx, uint32_t row_in_seg,
    uint32_t key_k) {
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp =
        tqex_gpu_store_internal::ReadVNativeSegRowDev(vn, seg_idx, row_in_seg, sym, slen);
    if (sp.is_null != 0u) {
        return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
    }
    return FastVNativeRowHash64Dev(sp, sym, slen);
}

__device__ inline bool ReloadVNativeSegSlotDev(const GaggFlexVarcharRef &fref,
                                               uint64_t row, VNativeSegSlot &slot) {
    const auto &fc = fref.flex;
    uint32_t sidx = 0xFFFFFFFFu;
    if (slot.seg_idx != 0xFFFFFFFFu && row >= slot.row_end && slot.seg_idx + 1u < fc.vn.num_segs) {
        const auto &nxt = fc.vn.d_segs[slot.seg_idx + 1u];
        if (row >= nxt.row_start && row < nxt.row_start + static_cast<uint64_t>(nxt.row_count)) {
            sidx = slot.seg_idx + 1u;
        }
    }
    if (sidx == 0xFFFFFFFFu) {
        sidx = FindVNativeSegBinaryDev(fc.vn.d_segs, fc.vn.num_segs, row);
    }
    if (sidx == 0xFFFFFFFFu) return false;
    const auto &seg = fc.vn.d_segs[sidx];
    slot.seg_idx = sidx;
    slot.row_start = seg.row_start;
    slot.row_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
    slot.seg_base = (fref.d_ephemeral_dict_h64 != nullptr &&
                     fref.d_ephemeral_seg_dict_base != nullptr && sidx < fref.ephemeral_num_segs)
                        ? fref.d_ephemeral_seg_dict_base[sidx]
                        : 0xFFFFFFFFu;
    slot.SetSegFlags(seg.bit_width, seg.valid_kind,
                     (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT) ? 1u : 0u);
    slot.num_entries = seg.num_entries;
    slot.packed = fc.vn.d_packed ? (fc.vn.d_packed + seg.packed_off) : nullptr;
    slot.vwords =
        (seg.valid_kind == tqex_gpu_store::TQEX_VALID_BITMASK && fc.vn.d_valid_bits != nullptr)
            ? (fc.vn.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;
    return true;
}

__device__ inline uint64_t HashVNativeKeyWithSlot(const GaggFlexVarcharRef &fref, uint32_t key_k,
                                                  uint64_t row, VNativeSegSlot &slot) {
    if (!RemapFlexStrRow(fref.flex, row)) {
        return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
    }
    if (slot.seg_idx == 0xFFFFFFFFu || row < slot.row_start || row >= slot.row_end) {
        if (!ReloadVNativeSegSlotDev(fref, row, slot)) {
            return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
        }
    }
    const uint32_t row_in_seg = static_cast<uint32_t>(row - slot.row_start);
    if (slot.IsLocalDict() != 0u && slot.seg_base != 0xFFFFFFFFu) {
        if (!tqex_tl::ValidityBitIsValid(slot.ValidKind(), slot.vwords, row_in_seg)) {
            return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
        }
        const uint32_t code = tqex_tl::UnpackBitpackedU32(slot.packed, row_in_seg, slot.BitWidth());
        if (code == 0u || code >= slot.num_entries) {
            return 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(key_k);
        }
        return ReadOnlyLoadU64(&fref.d_ephemeral_dict_h64[slot.seg_base + code]);
    }
    return HashVNativeSegRowSlowDev(fref.flex.vn, slot.seg_idx, row_in_seg, key_k);
}

__device__ inline uint64_t FastHashKeyWithCursor(const GaggKeySet &keys, uint64_t row,
                                                 VNativeSegCursor &cur) {
    if (cur.mode == 0u) {
        uint8_t vn_cnt = 0u;
        bool eligible = (keys.num_keys >= 1u && keys.num_keys <= TQEX_GROUPED_AGG_MAX_KEYS);
        for (uint32_t k = 0u; k < keys.num_keys && eligible; ++k) {
            const GaggDeviceCol &col = keys.cols[k];
            if (col.is_flex_varchar != 0u) {
                if (col.d_flex == nullptr) {
                    eligible = false;
                    break;
                }
                const auto &fref = *col.d_flex;
                if (fref.flex.d_row_ids != nullptr) {
                    eligible = false;
                    break;
                }
                if (fref.flex.kind == 2 && fref.flex.d_dict_codes != nullptr) {
                    continue;
                }
                if (fref.flex.kind == 1 && vn_cnt == 0u) {
                    cur.s0.SetKeyIdx(k);
                    ++vn_cnt;
                } else {
                    eligible = false;
                    break;
                }
            } else if (!IsFixed64EncodableDType(col.dtype)) {
                eligible = false;
                break;
            }
        }
        if (!eligible) {
            cur.mode = 0xFFu;
        } else {
            cur.mode = static_cast<uint8_t>(1u + vn_cnt); // 1=fixed/vdict, 2=1 VNative + fixed/vdict
        }
    }

    if (cur.mode != 0xFFu) {
        uint64_t h = 0x243F6A8885A308D3ULL;
        for (uint32_t k = 0u; k < keys.num_keys; ++k) {
            const GaggDeviceCol &col = keys.cols[k];
            if (col.is_flex_varchar != 0u) {
                const auto &fref = *col.d_flex;
                if (fref.flex.kind == 2) {
                    const uint32_t code = NormFlexDictCode(fref.flex, row);
                    const uint64_t term =
                        (code == 0xFFFFFFFFu)
                            ? (0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k))
                            : SplitMix64(static_cast<uint64_t>(code));
                    h = CombineHash64(h, term);
                } else {
                    h = CombineHash64(h, HashVNativeKeyWithSlot(fref, k, row, cur.s0));
                }
            } else {
                const bool valid =
                    (col.has_nulls == 0u)
                        ? true
                        : ((col.valid_is_u8 != 0u)
                               ? ((col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u))
                               : RowIsValid(col.valid_bits, row));
                if (!valid) {
                    h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    h = CombineHash64(h, SplitMix64(EncodeTotalOrderKey64Fixed(col, row)));
                }
            }
        }
        return (h == 0ULL) ? 1ULL : h;
    }
    return HashKeyTuple(keys, row);
}

__device__ inline bool VNativeSegSlotRowsEqualDev(const GaggDeviceCol &col, uint64_t row_a,
                                                  uint64_t row_b, const VNativeSegSlot &sl) {
    if (sl.IsLocalDict() != 0u && sl.seg_idx != 0xFFFFFFFFu &&
        row_a >= sl.row_start && row_a < sl.row_end &&
        row_b >= sl.row_start && row_b < sl.row_end) {
        const uint32_t ra = static_cast<uint32_t>(row_a - sl.row_start);
        const uint32_t rb = static_cast<uint32_t>(row_b - sl.row_start);
        bool na = !tqex_tl::ValidityBitIsValid(sl.ValidKind(), sl.vwords, ra);
        bool nb = !tqex_tl::ValidityBitIsValid(sl.ValidKind(), sl.vwords, rb);
        uint32_t ca = 0u;
        uint32_t cb = 0u;
        if (!na) {
            ca = tqex_tl::UnpackBitpackedU32(sl.packed, ra, sl.BitWidth());
            if (ca == 0u || ca >= sl.num_entries) na = true;
        }
        if (!nb) {
            cb = tqex_tl::UnpackBitpackedU32(sl.packed, rb, sl.BitWidth());
            if (cb == 0u || cb >= sl.num_entries) nb = true;
        }
        if (na != nb) return false;
        return na || (ca == cb);
    }
    return VarcharRowsEqual(col, row_a, row_b);
}

// Fast inline exact tuple equality for consecutive rows sharing the same hash, avoiding
// __noinline__ KeyTuplesEqual + FindVNativeSegDev binary searches on cached segments.
__device__ inline bool FastKeyTuplesEqualWithCursor(const GaggKeySet &keys, uint64_t row_a,
                                                    uint64_t row_b, const VNativeSegCursor &cur) {
    if (cur.mode == 0xFFu || cur.mode == 0u) {
        return KeyTuplesEqual(keys, row_a, row_b);
    }
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const GaggDeviceCol &col = keys.cols[k];
        if (col.is_flex_varchar == 0u) {
            const bool va = ColRowValidFixed(col, row_a);
            const bool vb = ColRowValidFixed(col, row_b);
            if (va != vb) return false;
            if (va &&
                EncodeTotalOrderKey64Fixed(col, row_a) != EncodeTotalOrderKey64Fixed(col, row_b)) {
                return false;
            }
        } else {
            const auto &fref = *col.d_flex;
            if (fref.flex.kind == 2 && fref.flex.d_dict_codes != nullptr) {
                if (NormFlexDictCode(fref.flex, row_a) != NormFlexDictCode(fref.flex, row_b)) {
                    return false;
                }
            } else {
                if (!VNativeSegSlotRowsEqualDev(col, row_a, row_b, cur.s0)) return false;
            }
        }
    }
    return true;
}

__device__ inline bool GetVarcharRowLenAndValid(const GaggDeviceCol &col, uint64_t row,
                                                uint32_t &len_out) {
    if (col.is_flex_varchar != 0u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp =
            tqex_gpu_store_internal::ReadFlexStrRowDev(col.d_flex->flex, row, sym, slen);
        if (sp.is_null != 0u) {
            len_out = 0u;
            return false;
        }
        len_out = tqex_gpu_store_internal::VNativeRowDecodedLenDev(sp, slen);
        return true;
    }
    if (!ColRowValid(col, row)) {
        len_out = 0u;
        return false;
    }
    const uint8_t *p = nullptr;
    GetVarcharSpan(col, row, p, len_out);
    return true;
}

__device__ inline void CopyVarcharRowBytes(const GaggDeviceCol &col, uint64_t row, uint8_t *dst,
                                           uint32_t dst_off, uint32_t expected_len) {
    if (col.is_flex_varchar != 0u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp =
            tqex_gpu_store_internal::ReadFlexStrRowDev(col.d_flex->flex, row, sym, slen);
        (void)tqex_gpu_store_internal::VNativeRowCopyBytesDev(sp, sym, slen, dst, dst_off);
        return;
    }
    const uint8_t *sp = nullptr;
    uint32_t slen = 0u;
    GetVarcharSpan(col, row, sp, slen);
    uint8_t *dp = dst + dst_off;
    for (uint32_t k = 0u; k < expected_len; ++k) dp[k] = sp[k];
}

__device__ inline uint32_t AtomicLoadU32(const uint32_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline uint64_t AtomicLoadU64(const uint64_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline uint64_t AtomicLoadAcquireU64(const uint64_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline void AtomicStoreReleaseU64(uint64_t *ptr, uint64_t val) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDACC__)
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> ref(*ptr);
    ref.store(val, cuda::memory_order_release);
#else
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#endif
}

// Portable wave32/wave64-safe block-level prefix compaction allocator (kBlockThreads = 256).
// MUST be called uniformly by all threads in the block. Issues at most 1 global atomicAdd per block.
// s_chunk must have at least 17 entries.
__device__ inline uint32_t BlockCompactAlloc256(uint32_t flag, uint32_t *d_cursor,
                                                uint32_t *s_scan, uint32_t *s_chunk,
                                                uint32_t &s_base, uint32_t &block_total_out) {
    const uint32_t tid = threadIdx.x;
    s_scan[tid] = flag;
    __syncthreads();
    if (tid < 16u) {
        const uint32_t off = tid * 16u;
        uint32_t sum = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t v = s_scan[off + j];
            s_scan[off + j] = sum;
            sum += v;
        }
        s_chunk[tid] = sum;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t total = 0u;
#pragma unroll
        for (uint32_t c = 0u; c < 16u; ++c) {
            const uint32_t v = s_chunk[c];
            s_chunk[c] = total;
            total += v;
        }
        s_chunk[16] = total;
        s_base = (total != 0u) ? atomicAdd(d_cursor, total) : 0u;
    }
    __syncthreads();
    block_total_out = s_chunk[16];
    const uint32_t out = s_base + s_chunk[tid >> 4u] + s_scan[tid];
    __syncthreads();
    return out;
}

__device__ inline uint32_t BlockCompactAlloc256(uint32_t flag, uint32_t *d_cursor,
                                                uint32_t *s_scan, uint32_t *s_chunk,
                                                uint32_t &s_base) {
    uint32_t unused_total = 0u;
    return BlockCompactAlloc256(flag, d_cursor, s_scan, s_chunk, s_base, unused_total);
}

__device__ inline uint64_t AtomicAddU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicAdd(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(val)));
}

__device__ inline uint64_t AtomicOrU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicOr(reinterpret_cast<unsigned long long *>(addr),
                                          static_cast<unsigned long long>(val)));
}

// Portable wave32/wave64-safe validity bitmask OR over a contiguous block allocation [s_base, s_base + block_total).
// dst_valid must be pre-zeroed; issues at most 5 global AtomicOrU64 per 256 output rows.
__device__ inline void BlockOrValidBits(uint8_t vf, bool active, uint32_t g, uint32_t s_base,
                                        uint32_t block_total, uint64_t capacity_groups,
                                        uint64_t *dst_valid, uint32_t *d_any_null,
                                        uint64_t *s_vmask) {
    if (block_total == 0u) return;
    const uint32_t tid = threadIdx.x;
    if (active && static_cast<uint64_t>(g) < capacity_groups && vf == 0u && d_any_null != nullptr) {
        atomicOr(d_any_null, 1u);
    }
    if (dst_valid == nullptr || static_cast<uint64_t>(s_base) >= capacity_groups) return;
    const uint64_t first_word = static_cast<uint64_t>(s_base) >> 6u;
    const uint64_t max_g = static_cast<uint64_t>(s_base) + static_cast<uint64_t>(block_total) - 1ULL;
    const uint64_t capped_g = (max_g >= capacity_groups) ? (capacity_groups - 1ULL) : max_g;
    const uint32_t num_w = static_cast<uint32_t>((capped_g >> 6u) - first_word + 1ULL);
    if (tid < 5u) s_vmask[tid] = 0ULL;
    __syncthreads();
    if (active && static_cast<uint64_t>(g) < capacity_groups && vf != 0u) {
        const uint32_t widx = static_cast<uint32_t>((static_cast<uint64_t>(g) >> 6u) - first_word);
        AtomicOrU64(&s_vmask[widx], 1ULL << (g & 63u));
    }
    __syncthreads();
    if (tid < num_w && s_vmask[tid] != 0ULL) {
        AtomicOrU64(&dst_valid[first_word + tid], s_vmask[tid]);
    }
    __syncthreads();
}

__device__ inline uint64_t AtomicCasU64(uint64_t *addr, uint64_t expected, uint64_t desired) {
    return static_cast<uint64_t>(atomicCAS(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(expected),
                                           static_cast<unsigned long long>(desired)));
}

// Rare two-pass groups reuse the correction slot as a finite anchor.
// Distinct values at this magnitude produce a nonrepresentable M2. A
// zero cannot be the sole value of an extreme group, so zero remains the
// empty sentinel. No scratch allocation or host synchronization is needed.
__device__ inline bool ObserveVarianceAnchor(const AggSoaPtrs &p, uint32_t g,
                                             double mean, double x) {
    if (!NeedsVarianceAnchor(mean)) return false;
    const uint64_t bits = tqex_semantics::DoubleToBits(x);
    const uint64_t prior = AtomicCasU64(reinterpret_cast<uint64_t *>(p.f64_c + g), 0ULL, bits);
    if (!IsFiniteF64(x) || x == 0.0 || (prior != 0ULL && bits != prior))
        AtomicOrU64(reinterpret_cast<uint64_t *>(p.f64_b + g), 0x7FF8000000000000ULL);
    return true;
}

__device__ inline void AtomicAddF64(double *addr, double val) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600) || defined(__HIP_DEVICE_COMPILE__)
    atomicAdd(addr, val);
#else
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = *uaddr;
    unsigned long long assumed = 0ULL;
    do {
        assumed = old;
        const double next = __longlong_as_double(static_cast<long long>(assumed)) + val;
        old = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(__double_as_longlong(next)));
    } while (old != assumed);
#endif
}

__device__ inline void AtomicMinU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    if (val >= static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr))) {
        return;
    }
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350) || defined(__HIP_DEVICE_COMPILE__)
    atomicMin(uaddr, static_cast<unsigned long long>(val));
#else
    unsigned long long old = *uaddr;
    while (val < static_cast<uint64_t>(old)) {
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) break;
        old = prev;
    }
#endif
}

__device__ inline void AtomicMaxU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    if (val <= static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr))) {
        return;
    }
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350) || defined(__HIP_DEVICE_COMPILE__)
    atomicMax(uaddr, static_cast<unsigned long long>(val));
#else
    unsigned long long old = *uaddr;
    while (val > static_cast<uint64_t>(old)) {
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) break;
        old = prev;
    }
#endif
}

// 192-bit lock-free carry-safe signed addition (exact 128-bit overflow verified at finalization).
__device__ inline void AtomicAddI128Checked(uint64_t *lo_ptr, uint64_t *hi_ptr, uint64_t *ext_ptr,
                                            tqex_semantics::SignedI128 v) {
    const uint64_t old_lo = AtomicAddU64(lo_ptr, v.lo);
    const uint64_t c0 = ((old_lo + v.lo) < old_lo) ? 1ULL : 0ULL;
    const uint64_t v_hi_u = static_cast<uint64_t>(v.hi);
    const uint64_t v_ext = (v.hi < 0) ? ~0ULL : 0ULL;
    uint64_t c1 = 0ULL;
    if (v_hi_u != 0ULL) {
        const uint64_t old_hi = AtomicAddU64(hi_ptr, v_hi_u);
        if ((old_hi + v_hi_u) < old_hi) c1 += 1ULL;
    }
    if (c0 != 0ULL) {
        const uint64_t old_hi2 = AtomicAddU64(hi_ptr, 1ULL);
        if (old_hi2 == 0xFFFFFFFFFFFFFFFFULL) c1 += 1ULL;
    }
    const uint64_t ext_delta = v_ext + c1;
    if (ext_delta != 0ULL) {
        AtomicAddU64(ext_ptr, ext_delta);
    }
}

// Lock-free CAS loop for VARCHAR (Prefix64 + exact byte) and I128 MIN/MAX via row IDs.
__device__ inline void AtomicMinMaxRowId(uint32_t *best_row_ptr, uint32_t cand_row,
                                         const GaggDeviceCol &col, bool is_min) {
    uint32_t cur = AtomicLoadU32(best_row_ptr);
    for (;;) {
        if (cur != kEmptyRowId) {
            if (cur == cand_row) break;
            const int cmp = CompareSingleValuesNonNull(col, cand_row, cur);
            if (is_min ? (cmp >= 0) : (cmp <= 0)) break;
        }
        const uint32_t prev = atomicCAS(best_row_ptr, cur, cand_row);
        if (prev == cur) break;
        cur = prev;
    }
}

// Wait-free single-CAS publisher for 16-byte (p0, p1) MIN/MAX(VARCHAR) snapshot bound.
// Zero spin-locks; wave32/wave64 safe; paired with acquire loads on the reader hot path.
__device__ inline void TryPublishVarcharSnap(uint64_t *snap_p0_ptr, uint64_t *snap_p1_ptr,
                                             uint64_t *snap_seq_ptr, uint64_t p0, uint64_t p1,
                                             bool is_min) {
    if (snap_seq_ptr == nullptr || snap_p0_ptr == nullptr || snap_p1_ptr == nullptr) return;
    const uint64_t s = AtomicLoadU64(snap_seq_ptr);
    if ((s & 1ULL) == 0ULL && AtomicCasU64(snap_seq_ptr, s, s + 1ULL) == s) {
        __threadfence();
        const uint64_t old_sp0 = *snap_p0_ptr;
        const uint64_t old_sp1 = *snap_p1_ptr;
        const bool better =
            (s == 0ULL) ||
            (is_min ? (p0 < old_sp0 || (p0 == old_sp0 && p1 < old_sp1))
                    : (p0 > old_sp0 || (p0 == old_sp0 && p1 > old_sp1)));
        if (better) {
            *snap_p0_ptr = p0;
            *snap_p1_ptr = p1;
        }
        __threadfence();
        (void)AtomicCasU64(snap_seq_ptr, s + 1ULL, s + 2ULL);
    }
}

// Wait-free 16-byte (p0, p1) fast-reject against global snapshot bound.
// Returns true iff `cand` is provably strictly worse than an already-committed group winner.
__device__ inline bool VarcharFastRejectBySnap128(const uint64_t *snap_p0_ptr,
                                                  const uint64_t *snap_p1_ptr,
                                                  const uint64_t *snap_seq_ptr, uint64_t cand_p0,
                                                  uint64_t cand_p1, bool is_min,
                                                  bool &snap_valid_out, uint64_t &sp0_out,
                                                  uint64_t &sp1_out) {
    snap_valid_out = false;
    sp0_out = 0ULL;
    sp1_out = 0ULL;
    if (snap_seq_ptr == nullptr || snap_p0_ptr == nullptr || snap_p1_ptr == nullptr) return false;
    const uint64_t seq1 = AtomicLoadU64(snap_seq_ptr);
    if (seq1 == 0ULL || (seq1 & 1ULL) != 0ULL) return false;
    const uint64_t sp0 = AtomicLoadU64(snap_p0_ptr);
    const uint64_t sp1 = AtomicLoadU64(snap_p1_ptr);
    const uint64_t seq2 = AtomicLoadU64(snap_seq_ptr);
    if (seq1 != seq2) return false;
    snap_valid_out = true;
    sp0_out = sp0;
    sp1_out = sp1;
    if (cand_p0 != sp0) {
        return is_min ? (cand_p0 > sp0) : (cand_p0 < sp0);
    }
    return is_min ? (cand_p1 > sp1) : (cand_p1 < sp1);
}

// Lock-free 16-byte big-endian prefix (p0, p1) fast-reject + exact CAS loop for MIN/MAX(VARCHAR).
// `best_pref_ptr` is initialized to UINT64_MAX (MIN) or 0ULL (MAX) and ONLY tightened AFTER a
// winning CAS on `best_row_ptr`; the optional wait-free (snap_p0, snap_p1, snap_seq) cache rejects
// shared-8-byte-prefix strings (e.g. URLs/paths) in L2 with zero random string reads or atomics.
__device__ inline void AtomicMinMaxVarcharRowId(uint32_t *best_row_ptr, uint64_t *best_pref_ptr,
                                                uint64_t *snap_p1_ptr, uint64_t *snap_p0_ptr,
                                                uint64_t *snap_seq_ptr, uint32_t cand_row,
                                                uint64_t cand_p0, uint64_t cand_p1,
                                                const GaggDeviceCol &col, bool is_min) {
    if (best_pref_ptr != nullptr) {
        const uint64_t cur_p0 = *reinterpret_cast<const volatile uint64_t *>(best_pref_ptr);
        if (is_min ? (cand_p0 > cur_p0) : (cand_p0 < cur_p0)) return;
    }
    bool snap_valid = false;
    uint64_t sp0 = 0ULL;
    uint64_t sp1 = 0ULL;
    if (VarcharFastRejectBySnap128(snap_p0_ptr, snap_p1_ptr, snap_seq_ptr, cand_p0, cand_p1, is_min,
                                   snap_valid, sp0, sp1)) {
        return;
    }
    uint32_t cur = AtomicLoadU32(best_row_ptr);
    for (;;) {
        if (cur != kEmptyRowId) {
            if (cur == cand_row) break;
            if (best_pref_ptr != nullptr) {
                const uint64_t cur_p0 =
                    *reinterpret_cast<const volatile uint64_t *>(best_pref_ptr);
                if (is_min ? (cand_p0 > cur_p0) : (cand_p0 < cur_p0)) return;
            }
            uint64_t cur_row_p0 = 0ULL;
            uint64_t cur_row_p1 = 0ULL;
            (void)ReadVarcharBe128PrefixAndValid(col, cur, cur_row_p0, cur_row_p1);
            if (cand_p0 != cur_row_p0) {
                if (is_min ? (cand_p0 > cur_row_p0) : (cand_p0 < cur_row_p0)) {
                    if (!snap_valid || cur_row_p0 != sp0 ||
                        (is_min ? (cur_row_p1 < sp1) : (cur_row_p1 > sp1))) {
                        TryPublishVarcharSnap(snap_p0_ptr, snap_p1_ptr, snap_seq_ptr, cur_row_p0,
                                              cur_row_p1, is_min);
                    }
                    return;
                }
            } else if (cand_p1 != cur_row_p1) {
                if (is_min ? (cand_p1 > cur_row_p1) : (cand_p1 < cur_row_p1)) {
                    if (!snap_valid || cur_row_p0 != sp0 ||
                        (is_min ? (cur_row_p1 < sp1) : (cur_row_p1 > sp1))) {
                        TryPublishVarcharSnap(snap_p0_ptr, snap_p1_ptr, snap_seq_ptr, cur_row_p0,
                                              cur_row_p1, is_min);
                    }
                    return;
                }
            } else {
                const int cmp = CompareVarcharRows(col, cand_row, cur);
                if (is_min ? (cmp >= 0) : (cmp <= 0)) break;
            }
        }
        const uint32_t prev = atomicCAS(best_row_ptr, cur, cand_row);
        if (prev == cur) {
            if (best_pref_ptr != nullptr) {
                if (is_min) AtomicMinU64(best_pref_ptr, cand_p0);
                else AtomicMaxU64(best_pref_ptr, cand_p0);
            }
            TryPublishVarcharSnap(snap_p0_ptr, snap_p1_ptr, snap_seq_ptr, cand_p0, cand_p1, is_min);
            break;
        }
        cur = prev;
    }
}

// Lock-free SMEM CAS loop for I128 MIN/MAX stored in a 64-bit SMEM combiner slot
// (lower 32 bits hold winning row ID, initialized to kEmptyRowId; zero spin-locks, wave32/64 safe).
__device__ inline void AtomicMinMaxRowIdSmem(uint64_t *slot_ptr, uint32_t cand_row,
                                             const GaggDeviceCol &col, bool is_min) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(slot_ptr);
    uint64_t cur64 =
        static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr));
    const uint64_t desired64 = static_cast<uint64_t>(cand_row);
    for (;;) {
        const uint32_t cur = static_cast<uint32_t>(cur64);
        if (cur != kEmptyRowId) {
            if (cur == cand_row) break;
            const int cmp = CompareSingleValuesNonNull(col, cand_row, cur);
            if (is_min ? (cmp >= 0) : (cmp <= 0)) break;
        }
        const uint64_t prev64 = static_cast<uint64_t>(
            atomicCAS(uaddr, static_cast<unsigned long long>(cur64),
                      static_cast<unsigned long long>(desired64)));
        if (prev64 == cur64) break;
        cur64 = prev64;
    }
}

// Lock-free SMEM CAS loop for VARCHAR MIN/MAX with 16-byte BE prefix fast-reject against both
// global SoA 16-byte snapshot bound and block-local SMEM prefix bound.
__device__ inline void AtomicMinMaxVarcharRowIdSmem(uint64_t *slot_row_ptr,
                                                    uint64_t *slot_pref_ptr,
                                                    const uint64_t *global_p0_ptr,
                                                    const uint64_t *global_p1_ptr,
                                                    const uint64_t *global_sp0_ptr,
                                                    const uint64_t *global_seq_ptr,
                                                    uint32_t cand_row, uint64_t cand_p0,
                                                    uint64_t cand_p1, const GaggDeviceCol &col,
                                                    bool is_min) {
    if (global_p0_ptr != nullptr) {
        const uint64_t g_pref = *reinterpret_cast<const volatile uint64_t *>(global_p0_ptr);
        if (is_min ? (cand_p0 > g_pref) : (cand_p0 < g_pref)) return;
    }
    bool snap_valid = false;
    uint64_t sp0 = 0ULL;
    uint64_t sp1 = 0ULL;
    if (VarcharFastRejectBySnap128(global_sp0_ptr, global_p1_ptr, global_seq_ptr, cand_p0, cand_p1,
                                   is_min, snap_valid, sp0, sp1)) {
        return;
    }
    const uint64_t s_pref0 = *reinterpret_cast<const volatile uint64_t *>(slot_pref_ptr);
    if (is_min ? (cand_p0 > s_pref0) : (cand_p0 < s_pref0)) return;
    auto *uaddr = reinterpret_cast<unsigned long long *>(slot_row_ptr);
    uint64_t cur64 =
        static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr));
    const uint64_t desired64 = static_cast<uint64_t>(cand_row);
    for (;;) {
        const uint32_t cur = static_cast<uint32_t>(cur64);
        if (cur != kEmptyRowId) {
            if (cur == cand_row) break;
            const uint64_t s_pref = *reinterpret_cast<const volatile uint64_t *>(slot_pref_ptr);
            if (is_min ? (cand_p0 > s_pref) : (cand_p0 < s_pref)) return;
            uint64_t cur_row_p0 = 0ULL;
            uint64_t cur_row_p1 = 0ULL;
            (void)ReadVarcharBe128PrefixAndValid(col, cur, cur_row_p0, cur_row_p1);
            if (cand_p0 != cur_row_p0) {
                if (is_min ? (cand_p0 > cur_row_p0) : (cand_p0 < cur_row_p0)) return;
            } else if (cand_p1 != cur_row_p1) {
                if (is_min ? (cand_p1 > cur_row_p1) : (cand_p1 < cur_row_p1)) return;
            } else {
                const int cmp = CompareVarcharRows(col, cand_row, cur);
                if (is_min ? (cmp >= 0) : (cmp <= 0)) break;
            }
        }
        const uint64_t prev64 = static_cast<uint64_t>(
            atomicCAS(uaddr, static_cast<unsigned long long>(cur64),
                      static_cast<unsigned long long>(desired64)));
        if (prev64 == cur64) {
            if (is_min) AtomicMinU64(slot_pref_ptr, cand_p0);
            else AtomicMaxU64(slot_pref_ptr, cand_p0);
            break;
        }
        cur64 = prev64;
    }
}

// Updates one aggregate `ad` into SoA slot `gid` for one row (lock-free).
__device__ inline void AtomicAccumulateSingleAggToSoa(const GaggAggDesc &ad, const AggSoaPtrs &p,
                                                      uint32_t gid, uint32_t row) {
    if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) return;
    if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) return;
    if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
        AtomicAddU64(&p.u64_a[gid], 1ULL);
        return;
    }
    if (IsVarcharMinMaxAgg(ad)) {
        uint64_t p0 = 0ULL;
        uint64_t p1 = 0ULL;
        if (ReadVarcharBe128PrefixAndValid(ad.val_col, row, p0, p1)) {
            AtomicMinMaxVarcharRowId(&p.row_id[gid], p.u64_a ? &p.u64_a[gid] : nullptr,
                                     p.u64_b ? &p.u64_b[gid] : nullptr,
                                     p.u64_c ? &p.u64_c[gid] : nullptr,
                                     p.u64_d ? &p.u64_d[gid] : nullptr, row, p0, p1, ad.val_col,
                                     ad.agg_op == TQEX_GAGG_OP_MIN);
        }
        return;
    }
    bool has_vlen = false;
    int64_t vlen = 0LL;
    if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        uint32_t seg_hint = 0xFFFFFFFFu;
        vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, seg_hint);
        if (vlen < 0LL) return;
        has_vlen = true;
    } else if (!ColRowValid(ad.val_col, row)) {
        return;
    }
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT:
        AtomicAddU64(&p.u64_a[gid], 1ULL);
        break;
    case TQEX_GAGG_OP_SUM_I128: {
        const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                : LoadNumericAsI128(ad.val_col, row);
        AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[gid]) == 0ULL) {
            AtomicAddU64(&p.u64_d[gid], 1ULL);
        }
        break;
    }
    case TQEX_GAGG_OP_SUM_F64:
        AtomicAddF64(&p.f64_a[gid],
                     has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, row));
        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[gid]) == 0ULL) {
            AtomicAddU64(&p.u64_b[gid], 1ULL);
        }
        break;
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                    : LoadNumericAsI128(ad.val_col, row);
            AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
            AtomicAddU64(&p.u64_d[gid], 1ULL);
        } else {
            AtomicAddF64(&p.f64_a[gid], has_vlen ? static_cast<double>(vlen)
                                                 : LoadNumericAsDouble(ad.val_col, row));
            AtomicAddU64(&p.u64_b[gid], 1ULL);
        }
        break;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
        if (IsRowIdMinMaxCol(ad.val_col)) {
            AtomicMinMaxRowId(&p.row_id[gid], row, ad.val_col, is_min);
        } else {
            const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                         : EncodeTotalOrderKey64(ad.val_col, row);
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&p.u64_a[gid]);
            if (is_min) {
                if (ok < cur) AtomicMinU64(&p.u64_a[gid], ok);
            } else {
                if (ok > cur) AtomicMaxU64(&p.u64_a[gid], ok);
            }
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[gid]) == 0ULL) {
                AtomicAddU64(&p.u64_b[gid], 1ULL);
            }
        }
        break;
    }
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP:
        AtomicAddF64(&p.f64_a[gid],
                     has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, row));
        AtomicAddU64(&p.u64_b[gid], 1ULL);
        break;
    default:
        break;
    }
}

// Updates a dense SoA group slot `gid` for one row across all non-DISTINCT aggregates.
[[maybe_unused]] static __device__ __noinline__ void AtomicAccumulateRowToSoa(
    const GaggAggSet &aggs, const AggSoaSet &soa, uint32_t gid, uint32_t row,
    bool skip_varchar_mm = false) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (skip_varchar_mm && IsVarcharMinMaxAgg(ad)) {
            continue;
        }
        AtomicAccumulateSingleAggToSoa(ad, soa.ptrs[a], gid, row);
    }
}

// ---------------------------------------------------------------------------
// Portable Write-Once Block-Level SMEM Pre-Aggregation Combiner
// (Zero spin-locks, wave32/wave64 safe, arbitrary G, coalesced block chunks)
// ---------------------------------------------------------------------------

union SmemWord64 {
    uint64_t u;
    double d;
};

__device__ inline void ComputeBlockRowChunk(uint64_t num_rows, uint64_t &row_begin_out,
                                            uint64_t &row_end_out) {
    const uint64_t blocks_u64 = static_cast<uint64_t>(gridDim.x);
    const uint64_t tiles_total = (num_rows + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t tiles_per_block = (tiles_total + blocks_u64 - 1ULL) / blocks_u64;
    const uint64_t tile_begin = static_cast<uint64_t>(blockIdx.x) * tiles_per_block;
    const uint64_t tile_end = tile_begin + tiles_per_block;
    row_begin_out = (tile_begin < tiles_total) ? (tile_begin * kBlockThreads) : num_rows;
    row_end_out = (tile_end < tiles_total) ? (tile_end * kBlockThreads) : num_rows;
}

__device__ __host__ inline uint32_t AggCombWordsPerSlot(const GaggAggDesc &ad,
                                                        bool bypass_varchar_mm = false) {
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT_STAR:
    case TQEX_GAGG_OP_COUNT:
        return 1u;
    case TQEX_GAGG_OP_SUM_I128:
        return 4u;
    case TQEX_GAGG_OP_SUM_F64:
        return 2u;
    case TQEX_GAGG_OP_AVG:
        return (ad.is_int_avg != 0u) ? 4u : 2u;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX:
        if (IsVarcharMinMaxAgg(ad)) {
            return bypass_varchar_mm ? 0u : 2u;
        }
        return IsRowIdMinMaxCol(ad.val_col) ? 1u : 2u;
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP:
        return 2u;
    case TQEX_GAGG_OP_COUNT_DISTINCT:
    default:
        return 0u;
    }
}

__device__ inline uint32_t SmemCombSetup(const GaggAggSet &aggs, uint32_t *s_gid,
                                         SmemWord64 *s_pool, uint16_t *s_agg_off,
                                         bool bypass_varchar_mm = false) {
    const uint32_t tid = threadIdx.x;
    uint32_t words_per_slot = 0u;
    bool has_nonzero_init = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (tid == 0u) s_agg_off[a] = static_cast<uint16_t>(words_per_slot);
        const uint32_t w = AggCombWordsPerSlot(aggs.aggs[a], bypass_varchar_mm);
        words_per_slot += w;
        if (w > 0u &&
            ((aggs.aggs[a].agg_op == TQEX_GAGG_OP_MIN &&
              !IsRowIdMinMaxCol(aggs.aggs[a].val_col)) ||
             (IsMinMaxOp(aggs.aggs[a].agg_op) &&
              IsRowIdMinMaxCol(aggs.aggs[a].val_col)))) {
            has_nonzero_init = true;
        }
    }
    if (words_per_slot == 0u) {
        __syncthreads();
        return 0u;
    }
    uint32_t comb_slots = kAggCombMaxSlots;
    while (comb_slots > 16u && (comb_slots * words_per_slot) > kAggCombPoolWords) {
        comb_slots >>= 1u;
    }
    const uint32_t total_words = comb_slots * words_per_slot;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) {
        s_pool[i].u = 0ULL;
    }
    for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) {
        s_gid[sl] = kInvalidGroupId;
    }
    __syncthreads();
    if (has_nonzero_init) {
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (bypass_varchar_mm && IsVarcharMinMaxAgg(ad)) {
                continue;
            }
            if (ad.agg_op == TQEX_GAGG_OP_MIN && !IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
                for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) {
                    s_pool[base + sl].u = 0xFFFFFFFFFFFFFFFFULL;
                }
            } else if (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
                for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) {
                    s_pool[base + sl].u = static_cast<uint64_t>(kEmptyRowId);
                }
                if (IsVarcharMinMaxAgg(ad) && ad.agg_op == TQEX_GAGG_OP_MIN) {
                    for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) {
                        s_pool[base + comb_slots + sl].u = 0xFFFFFFFFFFFFFFFFULL;
                    }
                }
            }
        }
        __syncthreads();
    }
    return comb_slots;
}

__device__ inline void SmemCombResetNoSync(const GaggAggSet &aggs, uint32_t *s_gid,
                                           SmemWord64 *s_pool, const uint16_t *s_agg_off,
                                           uint32_t comb_slots, bool bypass_varchar_mm = false) {
    if (comb_slots == 0u) return;
    const uint32_t tid = threadIdx.x;
    uint32_t words_per_slot = 0u;
    bool has_nonzero_init = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const uint32_t w = AggCombWordsPerSlot(aggs.aggs[a], bypass_varchar_mm);
        words_per_slot += w;
        if (w > 0u &&
            ((aggs.aggs[a].agg_op == TQEX_GAGG_OP_MIN &&
              !IsRowIdMinMaxCol(aggs.aggs[a].val_col)) ||
             (IsMinMaxOp(aggs.aggs[a].agg_op) &&
              IsRowIdMinMaxCol(aggs.aggs[a].val_col)))) {
            has_nonzero_init = true;
        }
    }
    const uint32_t total_words = comb_slots * words_per_slot;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) {
        s_pool[i].u = 0ULL;
    }
    for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) {
        s_gid[sl] = kInvalidGroupId;
    }
    if (has_nonzero_init) {
        __syncthreads();
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (bypass_varchar_mm && IsVarcharMinMaxAgg(ad)) {
                continue;
            }
            if (ad.agg_op == TQEX_GAGG_OP_MIN && !IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
                for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) {
                    s_pool[base + sl].u = 0xFFFFFFFFFFFFFFFFULL;
                }
            } else if (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
                for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) {
                    s_pool[base + sl].u = static_cast<uint64_t>(kEmptyRowId);
                }
                if (IsVarcharMinMaxAgg(ad) && ad.agg_op == TQEX_GAGG_OP_MIN) {
                    for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) {
                        s_pool[base + comb_slots + sl].u = 0xFFFFFFFFFFFFFFFFULL;
                    }
                }
            }
        }
    }
}

__device__ inline bool SmemCombAccumulateRow(const GaggAggSet &aggs, const AggSoaSet &soa,
                                             uint32_t *s_gid, SmemWord64 *s_pool,
                                             const uint16_t *s_agg_off, uint32_t comb_slots,
                                             uint32_t gid, uint32_t row,
                                             bool bypass_varchar_mm = false) {
    if (comb_slots == 0u) {
        AtomicAccumulateRowToSoa(aggs, soa, gid, row, bypass_varchar_mm);
        return false;
    }
    const uint32_t comb_mask = comb_slots - 1u;
    const uint32_t base_slot = (gid ^ (gid >> 8u)) & comb_mask;
    uint32_t cslot = comb_slots;
    for (uint32_t probe = 0u; probe < 4u; ++probe) {
        const uint32_t cand = (base_slot + probe) & comb_mask;
        uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cand]);
        if (owner == gid) {
            cslot = cand;
            break;
        }
        if (owner == kInvalidGroupId) {
            const uint32_t prev = atomicCAS(&s_gid[cand], kInvalidGroupId, gid);
            if (prev == kInvalidGroupId || prev == gid) {
                cslot = cand;
                break;
            }
        }
    }
    if (cslot >= comb_slots) {
        AtomicAccumulateRowToSoa(aggs, soa, gid, row, bypass_varchar_mm);
        return false;
    }
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        if (bypass_varchar_mm && IsVarcharMinMaxAgg(ad)) {
            continue;
        }
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
            const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
            AtomicAddU64(&s_pool[base + cslot].u, 1ULL);
            continue;
        }
        if (IsVarcharMinMaxAgg(ad)) {
            uint64_t p0 = 0ULL;
            uint64_t p1 = 0ULL;
            if (ReadVarcharBe128PrefixAndValid(ad.val_col, row, p0, p1)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
                const uint64_t *g_p0 = soa.ptrs[a].u64_a ? &soa.ptrs[a].u64_a[gid] : nullptr;
                const uint64_t *g_p1 = soa.ptrs[a].u64_b ? &soa.ptrs[a].u64_b[gid] : nullptr;
                const uint64_t *g_sp0 = soa.ptrs[a].u64_c ? &soa.ptrs[a].u64_c[gid] : nullptr;
                const uint64_t *g_seq = soa.ptrs[a].u64_d ? &soa.ptrs[a].u64_d[gid] : nullptr;
                AtomicMinMaxVarcharRowIdSmem(&s_pool[base + cslot].u,
                                             &s_pool[base + comb_slots + cslot].u, g_p0, g_p1,
                                             g_sp0, g_seq, row, p0, p1, ad.val_col,
                                             ad.agg_op == TQEX_GAGG_OP_MIN);
            }
            continue;
        }
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            uint32_t seg_hint = 0xFFFFFFFFu;
            vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, seg_hint);
            if (vlen < 0LL) continue;
            has_vlen = true;
        } else if (!ColRowValid(ad.val_col, row)) {
            continue;
        }
        const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT:
            AtomicAddU64(&s_pool[base + cslot].u, 1ULL);
            break;
        case TQEX_GAGG_OP_SUM_I128: {
            const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                    : LoadNumericAsI128(ad.val_col, row);
            AtomicAddI128Checked(&s_pool[base + cslot].u,
                                 &s_pool[base + comb_slots + cslot].u,
                                 &s_pool[base + 2u * comb_slots + cslot].u, v);
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + 3u * comb_slots + cslot].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + 3u * comb_slots + cslot].u, 1ULL);
            }
            break;
        }
        case TQEX_GAGG_OP_SUM_F64:
            AtomicAddF64(&s_pool[base + cslot].d, has_vlen ? static_cast<double>(vlen)
                                                           : LoadNumericAsDouble(ad.val_col, row));
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + comb_slots + cslot].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + comb_slots + cslot].u, 1ULL);
            }
            break;
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP:
            AtomicAddF64(&s_pool[base + cslot].d, has_vlen ? static_cast<double>(vlen)
                                                           : LoadNumericAsDouble(ad.val_col, row));
            AtomicAddU64(&s_pool[base + comb_slots + cslot].u, 1ULL);
            break;
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                        : LoadNumericAsI128(ad.val_col, row);
                AtomicAddI128Checked(&s_pool[base + cslot].u,
                                     &s_pool[base + comb_slots + cslot].u,
                                     &s_pool[base + 2u * comb_slots + cslot].u, v);
                AtomicAddU64(&s_pool[base + 3u * comb_slots + cslot].u, 1ULL);
            } else {
                AtomicAddF64(&s_pool[base + cslot].d,
                             has_vlen ? static_cast<double>(vlen)
                                      : LoadNumericAsDouble(ad.val_col, row));
                AtomicAddU64(&s_pool[base + comb_slots + cslot].u, 1ULL);
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
            if (IsRowIdMinMaxCol(ad.val_col)) {
                AtomicMinMaxRowIdSmem(&s_pool[base + cslot].u, row, ad.val_col, is_min);
            } else {
                const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                             : EncodeTotalOrderKey64(ad.val_col, row);
                const uint64_t cur =
                    *reinterpret_cast<const volatile uint64_t *>(&s_pool[base + cslot].u);
                if (is_min) {
                    if (ok < cur) AtomicMinU64(&s_pool[base + cslot].u, ok);
                } else {
                    if (ok > cur) AtomicMaxU64(&s_pool[base + cslot].u, ok);
                }
                if (*reinterpret_cast<const volatile uint64_t *>(
                        &s_pool[base + comb_slots + cslot].u) == 0ULL) {
                    AtomicAddU64(&s_pool[base + comb_slots + cslot].u, 1ULL);
                }
            }
            break;
        }
        default:
            break;
        }
    }
    return true;
}

[[maybe_unused]] static __device__ __noinline__ void SmemCombFlushToSoaNoSync(
    const GaggAggSet &aggs, const AggSoaSet &soa, const uint32_t *s_gid, const SmemWord64 *s_pool,
    const uint16_t *s_agg_off, uint32_t comb_slots, bool bypass_varchar_mm = false) {
    if (comb_slots == 0u) return;
    for (uint32_t cslot = threadIdx.x; cslot < comb_slots; cslot += kBlockThreads) {
        const uint32_t gid = s_gid[cslot];
        if (gid == kInvalidGroupId) continue;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            if (bypass_varchar_mm && IsVarcharMinMaxAgg(ad)) {
                continue;
            }
            const AggSoaPtrs &p = soa.ptrs[a];
            const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * comb_slots;
            switch (ad.agg_op) {
            case TQEX_GAGG_OP_COUNT_STAR:
            case TQEX_GAGG_OP_COUNT: {
                const uint64_t cnt = s_pool[base + cslot].u;
                if (cnt != 0ULL) AtomicAddU64(&p.u64_a[gid], cnt);
                break;
            }
            case TQEX_GAGG_OP_SUM_I128: {
                const uint64_t cnt = s_pool[base + 3u * comb_slots + cslot].u;
                if (cnt != 0ULL) {
                    const uint64_t lo = s_pool[base + cslot].u;
                    const uint64_t hi_u = s_pool[base + comb_slots + cslot].u;
                    const uint64_t ext = s_pool[base + 2u * comb_slots + cslot].u;
                    const tqex_semantics::SignedI128 v{lo, static_cast<int64_t>(hi_u)};
                    AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                    const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                    if (ext != sign_ext) {
                        AtomicAddU64(&p.u64_c[gid], ext - sign_ext);
                    }
                    AtomicAddU64(&p.u64_d[gid], cnt);
                }
                break;
            }
            case TQEX_GAGG_OP_SUM_F64:
            case TQEX_GAGG_OP_VAR_SAMP:
            case TQEX_GAGG_OP_VAR_POP:
            case TQEX_GAGG_OP_STDDEV_SAMP:
            case TQEX_GAGG_OP_STDDEV_POP: {
                const uint64_t cnt = s_pool[base + comb_slots + cslot].u;
                if (cnt != 0ULL) {
                    AtomicAddF64(&p.f64_a[gid], s_pool[base + cslot].d);
                    AtomicAddU64(&p.u64_b[gid], cnt);
                }
                break;
            }
            case TQEX_GAGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const uint64_t cnt = s_pool[base + 3u * comb_slots + cslot].u;
                    if (cnt != 0ULL) {
                        const uint64_t lo = s_pool[base + cslot].u;
                        const uint64_t hi_u = s_pool[base + comb_slots + cslot].u;
                        const uint64_t ext = s_pool[base + 2u * comb_slots + cslot].u;
                        const tqex_semantics::SignedI128 v{lo, static_cast<int64_t>(hi_u)};
                        AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                        const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                        if (ext != sign_ext) {
                            AtomicAddU64(&p.u64_c[gid], ext - sign_ext);
                        }
                        AtomicAddU64(&p.u64_d[gid], cnt);
                    }
                } else {
                    const uint64_t cnt = s_pool[base + comb_slots + cslot].u;
                    if (cnt != 0ULL) {
                        AtomicAddF64(&p.f64_a[gid], s_pool[base + cslot].d);
                        AtomicAddU64(&p.u64_b[gid], cnt);
                    }
                }
                break;
            case TQEX_GAGG_OP_MIN:
            case TQEX_GAGG_OP_MAX:
                if (IsVarcharMinMaxAgg(ad)) {
                    const uint32_t best = static_cast<uint32_t>(s_pool[base + cslot].u);
                    if (best != kEmptyRowId) {
                        uint64_t best_p0 = 0ULL;
                        uint64_t best_p1 = 0ULL;
                        (void)ReadVarcharBe128PrefixAndValid(ad.val_col, best, best_p0, best_p1);
                        AtomicMinMaxVarcharRowId(&p.row_id[gid],
                                                 p.u64_a ? &p.u64_a[gid] : nullptr,
                                                 p.u64_b ? &p.u64_b[gid] : nullptr,
                                                 p.u64_c ? &p.u64_c[gid] : nullptr,
                                                 p.u64_d ? &p.u64_d[gid] : nullptr, best, best_p0,
                                                 best_p1, ad.val_col,
                                                 ad.agg_op == TQEX_GAGG_OP_MIN);
                    }
                } else if (IsRowIdMinMaxCol(ad.val_col)) {
                    const uint32_t best = static_cast<uint32_t>(s_pool[base + cslot].u);
                    if (best != kEmptyRowId) {
                        AtomicMinMaxRowId(&p.row_id[gid], best, ad.val_col,
                                          ad.agg_op == TQEX_GAGG_OP_MIN);
                    }
                } else {
                    const uint64_t cnt = s_pool[base + comb_slots + cslot].u;
                    if (cnt != 0ULL) {
                        const uint64_t ok = s_pool[base + cslot].u;
                        if (ad.agg_op == TQEX_GAGG_OP_MIN) AtomicMinU64(&p.u64_a[gid], ok);
                        else AtomicMaxU64(&p.u64_a[gid], ok);
                        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[gid]) == 0ULL) {
                            AtomicAddU64(&p.u64_b[gid], 1ULL);
                        }
                    }
                }
                break;
            default:
                break;
            }
        }
    }
}

__device__ inline void SmemCombFlushToSoa(const GaggAggSet &aggs, const AggSoaSet &soa,
                                          const uint32_t *s_gid, const SmemWord64 *s_pool,
                                          const uint16_t *s_agg_off, uint32_t comb_slots,
                                          bool bypass_varchar_mm = false) {
    if (comb_slots == 0u) return;
    __syncthreads();
    SmemCombFlushToSoaNoSync(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, bypass_varchar_mm);
}

// Lock-free 64-slot block SMEM counter combiner for fused COUNT(*) insert kernels.
__device__ inline void FusedCountCombInit(uint32_t *s_slot, uint64_t *s_cnt) {
    if (threadIdx.x < kFusedCountCombSlots) {
        s_slot[threadIdx.x] = kEmptyRowId;
        s_cnt[threadIdx.x] = 0ULL;
    }
    __syncthreads();
}

__device__ inline void FusedCountCombAdd(uint32_t *s_slot, uint64_t *s_cnt, uint64_t *d_slot_cnt,
                                         uint32_t slot, uint64_t delta) {
    const uint32_t cs = (slot ^ (slot >> 6u)) & (kFusedCountCombSlots - 1u);
    uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
    if (cur == kEmptyRowId) {
        const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
        cur = (prev == kEmptyRowId) ? slot : prev;
    }
    if (cur == slot) {
        AtomicAddU64(&s_cnt[cs], delta);
    } else {
        AtomicAddU64(&d_slot_cnt[slot], delta);
    }
}

__device__ inline void FusedCountCombFlush(const uint32_t *s_slot, const uint64_t *s_cnt,
                                           uint64_t *d_slot_cnt, const uint32_t *d_need_grow) {
    __syncthreads();
    if (threadIdx.x < kFusedCountCombSlots &&
        *reinterpret_cast<const volatile uint32_t *>(d_need_grow) == 0u) {
        const uint32_t sl = s_slot[threadIdx.x];
        const uint64_t c = s_cnt[threadIdx.x];
        if (sl != kEmptyRowId && c != 0ULL) {
            AtomicAddU64(&d_slot_cnt[sl], c);
        }
    }
}

// ---------------------------------------------------------------------------
// 1-Entry Register Coalescer & 64-Slot Direct-Mapped SMEM Combiner for
// High-Group Direct Accumulation & Single-Pass Fused Insert + Multi-Agg
// ---------------------------------------------------------------------------

struct RegCoalPlan {
    uint16_t cstar_mask = 0u;   // unfiltered COUNT(*) aggregate bitmask
    uint16_t direct_mask = 0u;  // remaining non-distinct, non-varchar-mm aggregate bitmask
    uint8_t coal_idx[2] = {0xFFu, 0xFFu};
    uint8_t num_coal = 0u;
    uint8_t has_varchar_mm = 0u;
    int8_t first_vn_mm_agg = -1;
};

struct RegCoalSlot {
    SmemWord64 a{0ULL}; // sum_i128.lo / sum_f64
    int64_t hi = 0LL;   // sum_i128.hi
    uint64_t cnt = 0ULL;
};

__device__ inline RegCoalPlan MakeRegCoalPlan(const GaggAggSet &aggs, uint8_t max_coal = 2u,
                                              uint32_t skip_mask = 0u) {
    RegCoalPlan p{};
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if ((skip_mask & (1u << a)) != 0u) continue;
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        if (IsVarcharMinMaxAgg(ad)) {
            p.has_varchar_mm = 1u;
            if (p.first_vn_mm_agg < 0 && ad.val_col.is_flex_varchar == 1u) {
                p.first_vn_mm_agg = static_cast<int8_t>(a);
            }
            continue;
        }
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR && ad.has_filter == 0u) {
            p.cstar_mask |= static_cast<uint16_t>(1u << a);
            continue;
        }
        const bool can_coal =
            (ad.has_filter == 0u) && (p.num_coal < max_coal) &&
            ((ad.agg_op == TQEX_GAGG_OP_COUNT &&
              (ad.val_col.is_flex_varchar == 0u || ad.val_transform != TQEX_GAGG_VAL_IDENTITY)) ||
             (ad.agg_op == TQEX_GAGG_OP_SUM_I128 && ad.val_col.dtype != TQEX_TCR_I128) ||
             (ad.agg_op == TQEX_GAGG_OP_SUM_F64) ||
             (ad.agg_op == TQEX_GAGG_OP_AVG && ad.val_col.dtype != TQEX_TCR_I128) ||
             IsVarOrStdOp(ad.agg_op));
        if (can_coal) {
            p.coal_idx[p.num_coal++] = static_cast<uint8_t>(a);
        } else {
            p.direct_mask |= static_cast<uint16_t>(1u << a);
        }
    }
    return p;
}

// kValXformMode: 0 = no val_transform (100% fixed leaf), 1 = leaf all-LocalDict/flat val_transform
// (0 __noinline__ calls), 2 = general val_transform with FSST/RAW/VDict fallback.
template <int kValXformMode = 0>
__device__ inline void RegCoalAccumSlot(const GaggAggDesc &ad, RegCoalSlot &st, uint32_t row,
                                        uint32_t *seg_hint = nullptr) {
    if constexpr (kValXformMode != 0) {
        if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            uint32_t local_seg = (seg_hint != nullptr) ? *seg_hint : 0xFFFFFFFFu;
            const int64_t vlen = (kValXformMode == 1)
                                     ? LoadVarcharTransformedLenLeafDev(ad.val_col, row, local_seg)
                                     : LoadVarcharTransformedLenDevWithHint(ad.val_col, row, local_seg);
            if (seg_hint != nullptr) *seg_hint = local_seg;
            if (vlen < 0LL) return;
            if (ad.agg_op == TQEX_GAGG_OP_COUNT) {
                ++st.cnt;
            } else if (ad.agg_op == TQEX_GAGG_OP_SUM_I128 ||
                       (ad.agg_op == TQEX_GAGG_OP_AVG && ad.is_int_avg != 0u)) {
                const uint64_t vlo = static_cast<uint64_t>(vlen);
                const uint64_t nlo = st.a.u + vlo;
                const uint64_t carry = (nlo < st.a.u) ? 1ULL : 0ULL;
                st.a.u = nlo;
                st.hi = static_cast<int64_t>(static_cast<uint64_t>(st.hi) + carry);
                ++st.cnt;
            } else {
                const double x = static_cast<double>(vlen);
                st.a.d = (st.cnt == 0ULL) ? x : (st.a.d + x);
                ++st.cnt;
            }
            return;
        }
    }
    if (!ColRowValidFixed(ad.val_col, row)) return;
    if (ad.agg_op == TQEX_GAGG_OP_COUNT) {
        ++st.cnt;
    } else if (ad.agg_op == TQEX_GAGG_OP_SUM_I128 ||
               (ad.agg_op == TQEX_GAGG_OP_AVG && ad.is_int_avg != 0u)) {
        const auto v = LoadNumericAsI128Fixed(ad.val_col, row);
        const uint64_t nlo = st.a.u + v.lo;
        const uint64_t carry = (nlo < st.a.u) ? 1ULL : 0ULL;
        st.a.u = nlo;
        st.hi = static_cast<int64_t>(static_cast<uint64_t>(st.hi) +
                                     static_cast<uint64_t>(v.hi) + carry);
        ++st.cnt;
    } else {
        const double x = LoadNumericAsDoubleFixed(ad.val_col, row);
        st.a.d = (st.cnt == 0ULL) ? x : (st.a.d + x);
        ++st.cnt;
    }
}

__device__ inline void RegCoalFlushSlotToSoa(const GaggAggDesc &ad, const AggSoaPtrs &p,
                                             uint32_t dst_idx, RegCoalSlot &st) {
    if (st.cnt == 0ULL) return;
    if (ad.agg_op == TQEX_GAGG_OP_COUNT) {
        AtomicAddU64(&p.u64_a[dst_idx], st.cnt);
    } else if (ad.agg_op == TQEX_GAGG_OP_SUM_I128 ||
               (ad.agg_op == TQEX_GAGG_OP_AVG && ad.is_int_avg != 0u)) {
        AtomicAddI128Checked(&p.u64_a[dst_idx], &p.u64_b[dst_idx], &p.u64_c[dst_idx],
                             tqex_semantics::SignedI128{st.a.u, st.hi});
        if (ad.agg_op == TQEX_GAGG_OP_SUM_I128) {
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[dst_idx]) == 0ULL) {
                AtomicAddU64(&p.u64_d[dst_idx], 1ULL);
            }
        } else {
            AtomicAddU64(&p.u64_d[dst_idx], st.cnt);
        }
    } else {
        AtomicAddF64(&p.f64_a[dst_idx], st.a.d);
        if (ad.agg_op == TQEX_GAGG_OP_SUM_F64) {
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[dst_idx]) == 0ULL) {
                AtomicAddU64(&p.u64_b[dst_idx], 1ULL);
            }
        } else {
            AtomicAddU64(&p.u64_b[dst_idx], st.cnt);
        }
    }
    st.a.u = 0ULL;
    st.hi = 0LL;
    st.cnt = 0ULL;
}

__device__ inline void RegCoalFlushToSoa(const GaggAggSet &aggs, const AggSoaSet &soa,
                                         const RegCoalPlan &rp, uint32_t dst_idx,
                                         uint64_t &cstar_run, RegCoalSlot &s0, RegCoalSlot &s1) {
    if (cstar_run != 0ULL) {
        uint32_t m = rp.cstar_mask;
        while (m != 0u) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
            AtomicAddU64(&soa.ptrs[a].u64_a[dst_idx], cstar_run);
            m &= (m - 1u);
        }
        cstar_run = 0ULL;
    }
    if (rp.num_coal >= 1u) {
        const uint32_t a0 = rp.coal_idx[0];
        RegCoalFlushSlotToSoa(aggs.aggs[a0], soa.ptrs[a0], dst_idx, s0);
    }
    if (rp.num_coal >= 2u) {
        const uint32_t a1 = rp.coal_idx[1];
        RegCoalFlushSlotToSoa(aggs.aggs[a1], soa.ptrs[a1], dst_idx, s1);
    }
}

__device__ inline void AccumulateVarcharMmWithCursor(const GaggAggSet &aggs, const AggSoaSet &soa,
                                                     int32_t first_vn_mm_agg, uint32_t dst_idx,
                                                     uint32_t r, VNativePrefCursor &vn_pref_cur) {
    bool first_vn_loaded = false;
    bool first_vn_ok = false;
    uint64_t first_vn_p0 = 0ULL;
    uint64_t first_vn_p1 = 0ULL;
    const GaggFlexVarcharRef *first_vn_flex =
        (first_vn_mm_agg >= 0) ? aggs.aggs[first_vn_mm_agg].val_col.d_flex : nullptr;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (!IsVarcharMinMaxAgg(ad)) continue;
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
        uint64_t p0 = 0ULL;
        uint64_t p1 = 0ULL;
        bool ok = false;
        if (first_vn_mm_agg >= 0 && ad.val_col.is_flex_varchar == 1u &&
            ad.val_col.d_flex == first_vn_flex) {
            if (!first_vn_loaded) {
                first_vn_ok = ReadVarcharBe128PrefixWithCursor(ad.val_col, r, vn_pref_cur,
                                                               first_vn_p0, first_vn_p1);
                first_vn_loaded = true;
            }
            ok = first_vn_ok;
            p0 = first_vn_p0;
            p1 = first_vn_p1;
        } else {
            ok = ReadVarcharBe128PrefixAndValid(ad.val_col, r, p0, p1);
        }
        if (ok) {
            const AggSoaPtrs &ap = soa.ptrs[a];
            AtomicMinMaxVarcharRowId(&ap.row_id[dst_idx], ap.u64_a ? &ap.u64_a[dst_idx] : nullptr,
                                     ap.u64_b ? &ap.u64_b[dst_idx] : nullptr,
                                     ap.u64_c ? &ap.u64_c[dst_idx] : nullptr,
                                     ap.u64_d ? &ap.u64_d[dst_idx] : nullptr, r, p0, p1, ad.val_col,
                                     ad.agg_op == TQEX_GAGG_OP_MIN);
        }
    }
}

// Write-once direct-mapped SMEM combiner for fused Insert + Multi-Agg (kCombSlots = 64 or 256,
// 1 non-atomic SMEM check per miss, zero barriers in the row loop, wave32/wave64 safe).
template <uint32_t kCombSlots = kFusedMultiCombSlots, uint32_t kPoolWords = kAggCombPoolWords>
__device__ inline uint32_t FusedMultiCombSetup(const GaggAggSet &aggs, uint32_t *s_slot,
                                               SmemWord64 *s_pool, uint16_t *s_agg_off) {
    const uint32_t tid = threadIdx.x;
    uint32_t words_per_slot = 0u;
    bool has_min_fixed = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (tid == 0u) s_agg_off[a] = static_cast<uint16_t>(words_per_slot);
        const uint32_t w = AggCombWordsPerSlot(aggs.aggs[a], /*bypass_varchar_mm=*/true);
        words_per_slot += w;
        if (w > 0u && aggs.aggs[a].agg_op == TQEX_GAGG_OP_MIN &&
            !IsRowIdMinMaxCol(aggs.aggs[a].val_col)) {
            has_min_fixed = true;
        }
    }
    if (words_per_slot == 0u || (words_per_slot * kCombSlots) > kPoolWords) {
        __syncthreads();
        return 0u;
    }
    const uint32_t total_words = kCombSlots * words_per_slot;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) s_pool[i].u = 0ULL;
    if (tid < kCombSlots) s_slot[tid] = kEmptyRowId;
    __syncthreads();
    if (has_min_fixed) {
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (ad.agg_op == TQEX_GAGG_OP_MIN && !IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                if (tid < kCombSlots) {
                    s_pool[base + tid].u = 0xFFFFFFFFFFFFFFFFULL;
                }
            }
        }
        __syncthreads();
    }
    return words_per_slot;
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline uint32_t FusedMultiCombLookup(uint32_t *s_slot, uint32_t slot) {
    constexpr uint32_t kShift =
        (kCombSlots >= 256u) ? 8u : ((kCombSlots >= 128u) ? 7u : 6u);
    const uint32_t cs = (slot ^ (slot >> kShift)) & (kCombSlots - 1u);
    uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
    if (cur == kEmptyRowId) {
        const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
        cur = (prev == kEmptyRowId) ? slot : prev;
    }
    return (cur == slot) ? cs : kCombSlots;
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void RegCoalFlushSlotToSmem(const GaggAggDesc &ad, SmemWord64 *s_pool,
                                              uint16_t agg_off, uint32_t cs, RegCoalSlot &st) {
    if (st.cnt == 0ULL) return;
    const uint32_t base = static_cast<uint32_t>(agg_off) * kCombSlots;
    if (ad.agg_op == TQEX_GAGG_OP_COUNT) {
        AtomicAddU64(&s_pool[base + cs].u, st.cnt);
    } else if (ad.agg_op == TQEX_GAGG_OP_SUM_I128 ||
               (ad.agg_op == TQEX_GAGG_OP_AVG && ad.is_int_avg != 0u)) {
        AtomicAddI128Checked(&s_pool[base + cs].u,
                             &s_pool[base + kCombSlots + cs].u,
                             &s_pool[base + 2u * kCombSlots + cs].u,
                             tqex_semantics::SignedI128{st.a.u, st.hi});
        if (ad.agg_op == TQEX_GAGG_OP_SUM_I128) {
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + 3u * kCombSlots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + 3u * kCombSlots + cs].u, 1ULL);
            }
        } else {
            AtomicAddU64(&s_pool[base + 3u * kCombSlots + cs].u, st.cnt);
        }
    } else {
        AtomicAddF64(&s_pool[base + cs].d, st.a.d);
        if (ad.agg_op == TQEX_GAGG_OP_SUM_F64) {
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + kCombSlots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
            }
        } else {
            AtomicAddU64(&s_pool[base + kCombSlots + cs].u, st.cnt);
        }
    }
    st.a.u = 0ULL;
    st.hi = 0LL;
    st.cnt = 0ULL;
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void FusedMultiCombFlushRegSingle(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, const RegCoalPlan &rp, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, bool comb_on, uint32_t slot, uint64_t &cstar_run,
    RegCoalSlot &s0) {
    if (cstar_run == 0ULL && s0.cnt == 0ULL) return;
    const uint32_t cs = comb_on ? FusedMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    if (cs < kCombSlots) {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                AtomicAddU64(&s_pool[base + cs].u, cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u) {
            const uint32_t a0 = rp.coal_idx[0];
            RegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a0], s_pool, s_agg_off[a0], cs, s0);
        }
    } else {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                AtomicAddU64(&slot_soa.ptrs[a].u64_a[slot], cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u) {
            const uint32_t a0 = rp.coal_idx[0];
            RegCoalFlushSlotToSoa(aggs.aggs[a0], slot_soa.ptrs[a0], slot, s0);
        }
    }
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void FusedMultiCombFlushReg(const GaggAggSet &aggs, const AggSoaSet &slot_soa,
                                              const RegCoalPlan &rp, uint32_t *s_slot,
                                              SmemWord64 *s_pool, const uint16_t *s_agg_off,
                                              bool comb_on, uint32_t slot, uint64_t &cstar_run,
                                              RegCoalSlot &s0, RegCoalSlot &s1) {
    if (cstar_run == 0ULL && s0.cnt == 0ULL && s1.cnt == 0ULL) return;
    const uint32_t cs = comb_on ? FusedMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    if (cs < kCombSlots) {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                AtomicAddU64(&s_pool[base + cs].u, cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u) {
            const uint32_t a0 = rp.coal_idx[0];
            RegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a0], s_pool, s_agg_off[a0], cs, s0);
        }
        if (rp.num_coal >= 2u) {
            const uint32_t a1 = rp.coal_idx[1];
            RegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a1], s_pool, s_agg_off[a1], cs, s1);
        }
    } else {
        RegCoalFlushToSoa(aggs, slot_soa, rp, slot, cstar_run, s0, s1);
    }
}

// Inline fixed-agg direct accumulator (zero __noinline__ calls taking &aggs/&slot_soa, keeping
// GaggAggSet/AggSoaSet 100% in constant cache with STACK=0 bytes/thread!).
template <int kValXformMode = 0, uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void FusedMultiCombAccumDirectMask(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, uint16_t direct_mask, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, bool comb_on, uint32_t slot, uint32_t row,
    uint32_t *seg_hint = nullptr) {
    const uint32_t cs = comb_on ? FusedMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    uint32_t m = direct_mask;
    while (m != 0u) {
        const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        m &= (m - 1u);
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const bool hit = (cs < kCombSlots);
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
            if (hit) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                AtomicAddU64(&s_pool[base + cs].u, 1ULL);
            } else {
                AtomicAddU64(&p.u64_a[slot], 1ULL);
            }
            continue;
        }
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if constexpr (kValXformMode != 0) {
            if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
                uint32_t local_seg = (seg_hint != nullptr) ? *seg_hint : 0xFFFFFFFFu;
                vlen = (kValXformMode == 1)
                           ? LoadVarcharTransformedLenLeafDev(ad.val_col, row, local_seg)
                           : LoadVarcharTransformedLenDevWithHint(ad.val_col, row, local_seg);
                if (seg_hint != nullptr) *seg_hint = local_seg;
                if (vlen < 0LL) continue;
                has_vlen = true;
            }
        }
        if (!has_vlen && !ColRowValidFixed(ad.val_col, row)) {
            continue;
        }
        const uint32_t base =
            hit ? (static_cast<uint32_t>(s_agg_off[a]) * kCombSlots) : 0u;
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT:
            AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
            break;
        case TQEX_GAGG_OP_SUM_I128: {
            const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                    : LoadNumericAsI128Fixed(ad.val_col, row);
            if (hit) {
                AtomicAddI128Checked(&s_pool[base + cs].u,
                                     &s_pool[base + kCombSlots + cs].u,
                                     &s_pool[base + 2u * kCombSlots + cs].u, v);
                if (*reinterpret_cast<const volatile uint64_t *>(
                        &s_pool[base + 3u * kCombSlots + cs].u) == 0ULL) {
                    AtomicAddU64(&s_pool[base + 3u * kCombSlots + cs].u, 1ULL);
                }
            } else {
                AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[slot]) == 0ULL) {
                    AtomicAddU64(&p.u64_d[slot], 1ULL);
                }
            }
            break;
        }
        case TQEX_GAGG_OP_SUM_F64: {
            const double x =
                has_vlen ? static_cast<double>(vlen) : LoadNumericAsDoubleFixed(ad.val_col, row);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                if (*reinterpret_cast<const volatile uint64_t *>(
                        &s_pool[base + kCombSlots + cs].u) == 0ULL) {
                    AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
                }
            } else {
                AtomicAddF64(&p.f64_a[slot], x);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) {
                    AtomicAddU64(&p.u64_b[slot], 1ULL);
                }
            }
            break;
        }
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP: {
            const double x =
                has_vlen ? static_cast<double>(vlen) : LoadNumericAsDoubleFixed(ad.val_col, row);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
            } else {
                AtomicAddF64(&p.f64_a[slot], x);
                AtomicAddU64(&p.u64_b[slot], 1ULL);
            }
            break;
        }
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                        : LoadNumericAsI128Fixed(ad.val_col, row);
                if (hit) {
                    AtomicAddI128Checked(&s_pool[base + cs].u,
                                         &s_pool[base + kCombSlots + cs].u,
                                         &s_pool[base + 2u * kCombSlots + cs].u, v);
                    AtomicAddU64(&s_pool[base + 3u * kCombSlots + cs].u, 1ULL);
                } else {
                    AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                    AtomicAddU64(&p.u64_d[slot], 1ULL);
                }
            } else {
                const double x =
                    has_vlen ? static_cast<double>(vlen) : LoadNumericAsDoubleFixed(ad.val_col, row);
                if (hit) {
                    AtomicAddF64(&s_pool[base + cs].d, x);
                    AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
                } else {
                    AtomicAddF64(&p.f64_a[slot], x);
                    AtomicAddU64(&p.u64_b[slot], 1ULL);
                }
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                         : EncodeTotalOrderKey64Fixed(ad.val_col, row);
            uint64_t *val_ptr = hit ? &s_pool[base + cs].u : &p.u64_a[slot];
            uint64_t *cnt_ptr =
                hit ? &s_pool[base + kCombSlots + cs].u : &p.u64_b[slot];
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(val_ptr);
            if (ad.agg_op == TQEX_GAGG_OP_MIN) {
                if (ok < cur) AtomicMinU64(val_ptr, ok);
            } else {
                if (ok > cur) AtomicMaxU64(val_ptr, ok);
            }
            if (*reinterpret_cast<const volatile uint64_t *>(cnt_ptr) == 0ULL) {
                AtomicAddU64(cnt_ptr, 1ULL);
            }
            break;
        }
        default:
            break;
        }
    }
}

__device__ inline void FusedMultiCombAccumInlineScalar(
    const GaggAggDesc &ad, const AggSoaPtrs &p, uint8_t dtype, uint64_t raw, uint32_t cs,
    SmemWord64 *s_pool, uint16_t agg_off, uint32_t slot) {
    const bool hit = (cs < kFusedMultiCombSlots);
    const uint32_t base = hit ? (static_cast<uint32_t>(agg_off) * kFusedMultiCombSlots) : 0u;
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT:
        AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
        break;
    case TQEX_GAGG_OP_SUM_I128: {
        const auto v = tqex_expr_inline::InlineScalarToI128(dtype, raw);
        if (hit) {
            AtomicAddI128Checked(&s_pool[base + cs].u,
                                 &s_pool[base + kFusedMultiCombSlots + cs].u,
                                 &s_pool[base + 2u * kFusedMultiCombSlots + cs].u, v);
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + 3u * kFusedMultiCombSlots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + 3u * kFusedMultiCombSlots + cs].u, 1ULL);
            }
        } else {
            AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[slot]) == 0ULL) {
                AtomicAddU64(&p.u64_d[slot], 1ULL);
            }
        }
        break;
    }
    case TQEX_GAGG_OP_SUM_F64: {
        const double x = tqex_expr_inline::InlineScalarToDouble(dtype, raw);
        if (hit) {
            AtomicAddF64(&s_pool[base + cs].d, x);
            if (*reinterpret_cast<const volatile uint64_t *>(
                    &s_pool[base + kFusedMultiCombSlots + cs].u) == 0ULL) {
                AtomicAddU64(&s_pool[base + kFusedMultiCombSlots + cs].u, 1ULL);
            }
        } else {
            AtomicAddF64(&p.f64_a[slot], x);
            if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) {
                AtomicAddU64(&p.u64_b[slot], 1ULL);
            }
        }
        break;
    }
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = tqex_expr_inline::InlineScalarToI128(dtype, raw);
            if (hit) {
                AtomicAddI128Checked(&s_pool[base + cs].u,
                                     &s_pool[base + kFusedMultiCombSlots + cs].u,
                                     &s_pool[base + 2u * kFusedMultiCombSlots + cs].u, v);
                AtomicAddU64(&s_pool[base + 3u * kFusedMultiCombSlots + cs].u, 1ULL);
            } else {
                AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                AtomicAddU64(&p.u64_d[slot], 1ULL);
            }
        } else {
            const double x = tqex_expr_inline::InlineScalarToDouble(dtype, raw);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                AtomicAddU64(&s_pool[base + kFusedMultiCombSlots + cs].u, 1ULL);
            } else {
                AtomicAddF64(&p.f64_a[slot], x);
                AtomicAddU64(&p.u64_b[slot], 1ULL);
            }
        }
        break;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX: {
        const uint64_t ok = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(dtype, raw);
        uint64_t *val_ptr = hit ? &s_pool[base + cs].u : &p.u64_a[slot];
        uint64_t *cnt_ptr =
            hit ? &s_pool[base + kFusedMultiCombSlots + cs].u : &p.u64_b[slot];
        const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(val_ptr);
        if (ad.agg_op == TQEX_GAGG_OP_MIN) {
            if (ok < cur) AtomicMinU64(val_ptr, ok);
        } else {
            if (ok > cur) AtomicMaxU64(val_ptr, ok);
        }
        if (*reinterpret_cast<const volatile uint64_t *>(cnt_ptr) == 0ULL) {
            AtomicAddU64(cnt_ptr, 1ULL);
        }
        break;
    }
    default:
        break;
    }
}

__device__ inline void AccumulateInlineScalarToPartial(const GaggAggDesc &ad, uint8_t dtype,
                                                       uint64_t raw, GaggPartialAggState &acc,
                                                       uint32_t *d_overflow) {
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT:
        acc.u0 += 1ULL;
        break;
    case TQEX_GAGG_OP_SUM_I128: {
        const auto v = tqex_expr_inline::InlineScalarToI128(dtype, raw);
        tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
        tqex_semantics::SignedI128 next{};
        if (!tqex_semantics::CheckedAddI128(cur, v, next)) atomicOr(d_overflow, 1u);
        acc.u0 = next.lo;
        acc.u1 = static_cast<uint64_t>(next.hi);
        acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
        acc.u3 += 1ULL;
        break;
    }
    case TQEX_GAGG_OP_SUM_F64: {
        const double x = tqex_expr_inline::InlineScalarToDouble(dtype, raw);
        acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        acc.u3 += 1ULL;
        break;
    }
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = tqex_expr_inline::InlineScalarToI128(dtype, raw);
            tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
            tqex_semantics::SignedI128 next{};
            (void)tqex_semantics::CheckedAddI128(cur, v, next);
            acc.u0 = next.lo;
            acc.u1 = static_cast<uint64_t>(next.hi);
            acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
        } else {
            const double x = tqex_expr_inline::InlineScalarToDouble(dtype, raw);
            acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
        }
        acc.u3 += 1ULL;
        break;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
        const uint64_t ok = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(dtype, raw);
        if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
        acc.u3 += 1ULL;
        break;
    }
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP: {
        WelfordState wf{acc.u3, acc.d0, acc.d1};
        WelfordAdd(wf, tqex_expr_inline::InlineScalarToDouble(dtype, raw));
        acc.u3 = wf.count;
        acc.d0 = wf.mean;
        acc.d1 = wf.m2;
        break;
    }
    default:
        break;
    }
}

template <uint32_t kCombSlots = kFusedMultiCombSlots>
__device__ inline void FusedMultiCombFlushToSoa(const GaggAggSet &aggs, const AggSoaSet &slot_soa,
                                                const uint32_t *s_slot, const SmemWord64 *s_pool,
                                                const uint16_t *s_agg_off, bool comb_on,
                                                const uint32_t *d_need_grow) {
    if (!comb_on) return;
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
    const uint32_t cs = threadIdx.x;
    if (cs >= kCombSlots) return;
    const uint32_t sl = s_slot[cs];
    if (sl == kEmptyRowId) return;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        if (IsVarcharMinMaxAgg(ad)) continue;
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT: {
            const uint64_t cnt = s_pool[base + cs].u;
            if (cnt != 0ULL) AtomicAddU64(&p.u64_a[sl], cnt);
            break;
        }
        case TQEX_GAGG_OP_SUM_I128: {
            const uint64_t cnt = s_pool[base + 3u * kCombSlots + cs].u;
            if (cnt != 0ULL) {
                const uint64_t lo = s_pool[base + cs].u;
                const uint64_t hi_u = s_pool[base + kCombSlots + cs].u;
                const uint64_t ext = s_pool[base + 2u * kCombSlots + cs].u;
                AtomicAddI128Checked(&p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                                     tqex_semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                if (ext != sign_ext) AtomicAddU64(&p.u64_c[sl], ext - sign_ext);
                AtomicAddU64(&p.u64_d[sl], cnt);
            }
            break;
        }
        case TQEX_GAGG_OP_SUM_F64:
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP: {
            const uint64_t cnt = s_pool[base + kCombSlots + cs].u;
            if (cnt != 0ULL) {
                AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                AtomicAddU64(&p.u64_b[sl], cnt);
            }
            break;
        }
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const uint64_t cnt = s_pool[base + 3u * kCombSlots + cs].u;
                if (cnt != 0ULL) {
                    const uint64_t lo = s_pool[base + cs].u;
                    const uint64_t hi_u = s_pool[base + kCombSlots + cs].u;
                    const uint64_t ext = s_pool[base + 2u * kCombSlots + cs].u;
                    AtomicAddI128Checked(
                        &p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                        tqex_semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                    const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                    if (ext != sign_ext) AtomicAddU64(&p.u64_c[sl], ext - sign_ext);
                    AtomicAddU64(&p.u64_d[sl], cnt);
                }
            } else {
                const uint64_t cnt = s_pool[base + kCombSlots + cs].u;
                if (cnt != 0ULL) {
                    AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                    AtomicAddU64(&p.u64_b[sl], cnt);
                }
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            const uint64_t cnt = s_pool[base + kCombSlots + cs].u;
            if (cnt != 0ULL) {
                const uint64_t ok = s_pool[base + cs].u;
                if (ad.agg_op == TQEX_GAGG_OP_MIN) AtomicMinU64(&p.u64_a[sl], ok);
                else AtomicMaxU64(&p.u64_a[sl], ok);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[sl]) == 0ULL) {
                    AtomicAddU64(&p.u64_b[sl], 1ULL);
                }
            }
            break;
        }
        default:
            break;
        }
    }
}

// Ultra-lean compile-time 512/256/128-slot write-once direct-mapped SMEM combiner (2048 pool words
// = 16 KiB pool + <= 2 KiB slot table -> 4-5 blocks/SM on sm_89, 3 blocks/CU on ROCm).
// Uses overflow-proof 64-bit block accumulation for narrow integer (<= 32-bit, including narrowed
// fixed_width <= 4 on I64 columns) SUM/AVG and shares unfiltered COUNT(*) slot counts for non-null
// SUM/AVG, quadrupling effective combiner capacity (64/128 -> 512 slots) and cutting global atomics.
constexpr uint32_t kLocalMultiCombPoolWords = 2048u;
constexpr uint64_t kLocalMultiNarrowMaxRows = 1ULL << 30u; // <= 1.07B rows: max |sum| < 2^62 < INT64_MAX

enum : uint8_t {
    kLocalCombFull = 0u,
    kLocalCombNarrow2W = 1u,
    kLocalCombNarrowShareCstar = 2u,
    kLocalCombF64ShareCstar = 3u,
};

__host__ __device__ inline int8_t LocalFindFirstUnfilteredCstar(const GaggAggSet &aggs) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR && ad.has_filter == 0u) {
            return static_cast<int8_t>(a);
        }
    }
    return -1;
}

__host__ __device__ inline bool LocalIsNarrowI64SumSafe(const GaggAggDesc &ad,
                                                        bool narrow_rows_ok) {
    if (!narrow_rows_ok) return false;
    if (ad.agg_op != TQEX_GAGG_OP_SUM_I128 &&
        !(ad.agg_op == TQEX_GAGG_OP_AVG && ad.is_int_avg != 0u)) {
        return false;
    }
    if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) return true;
    const uint8_t dt = ad.val_col.dtype;
    if (dt == TQEX_TCR_I8 || dt == TQEX_TCR_U8 || dt == TQEX_TCR_I16 || dt == TQEX_TCR_U16 ||
        dt == TQEX_TCR_I32 || dt == TQEX_TCR_U32) {
        return true;
    }
    return (dt == TQEX_TCR_I64 && ad.val_col.fixed_width > 0u && ad.val_col.fixed_width <= 4u);
}

__host__ __device__ inline uint8_t LocalCombModeForAgg(const GaggAggDesc &ad, bool narrow_rows_ok,
                                                       int8_t first_cstar) {
    const bool always_non_null = (ad.has_filter == 0u) && (ad.val_col.has_nulls == 0u) &&
                                 (ad.val_transform == TQEX_GAGG_VAL_IDENTITY);
    if (LocalIsNarrowI64SumSafe(ad, narrow_rows_ok)) {
        return (always_non_null && first_cstar >= 0) ? kLocalCombNarrowShareCstar
                                                     : kLocalCombNarrow2W;
    }
    if (always_non_null && first_cstar >= 0 &&
        (ad.agg_op == TQEX_GAGG_OP_SUM_F64 ||
         (ad.agg_op == TQEX_GAGG_OP_AVG && ad.is_int_avg == 0u) ||
         IsVarOrStdOp(ad.agg_op))) {
        return kLocalCombF64ShareCstar;
    }
    return kLocalCombFull;
}

__host__ __device__ inline uint32_t LocalCombWordsForAgg(const GaggAggDesc &ad, bool narrow_rows_ok,
                                                         int8_t first_cstar) {
    const uint8_t mode = LocalCombModeForAgg(ad, narrow_rows_ok, first_cstar);
    if (mode == kLocalCombNarrow2W) return 2u;
    if (mode == kLocalCombNarrowShareCstar || mode == kLocalCombF64ShareCstar) return 1u;
    return AggCombWordsPerSlot(ad, /*bypass_varchar_mm=*/true);
}

__host__ __device__ inline uint32_t LocalCombTotalWords(const GaggAggSet &aggs,
                                                        bool narrow_rows_ok) {
    const int8_t first_cstar = LocalFindFirstUnfilteredCstar(aggs);
    uint32_t total = 0u;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        total += LocalCombWordsForAgg(aggs.aggs[a], narrow_rows_ok, first_cstar);
    }
    return total;
}

template <uint32_t kCombSlots, uint32_t kPoolWords>
__device__ inline uint32_t LocalMultiCombSetup(const GaggAggSet &aggs, bool narrow_rows_ok,
                                               int8_t first_cstar, uint32_t *s_slot,
                                               SmemWord64 *s_pool, uint16_t *s_agg_off,
                                               uint8_t *s_agg_mode) {
    const uint32_t tid = threadIdx.x;
    uint32_t words_per_slot = 0u;
    bool has_min_fixed = false;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const uint8_t mode = LocalCombModeForAgg(aggs.aggs[a], narrow_rows_ok, first_cstar);
        const uint32_t w = LocalCombWordsForAgg(aggs.aggs[a], narrow_rows_ok, first_cstar);
        if (tid == 0u) {
            s_agg_off[a] = static_cast<uint16_t>(words_per_slot);
            s_agg_mode[a] = mode;
        }
        words_per_slot += w;
        if (w > 0u && aggs.aggs[a].agg_op == TQEX_GAGG_OP_MIN &&
            !IsRowIdMinMaxCol(aggs.aggs[a].val_col)) {
            has_min_fixed = true;
        }
    }
    if (words_per_slot == 0u || (words_per_slot * kCombSlots) > kPoolWords) {
        __syncthreads();
        return 0u;
    }
    const uint32_t total_words = kCombSlots * words_per_slot;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) s_pool[i].u = 0ULL;
    for (uint32_t cs = tid; cs < kCombSlots; cs += kBlockThreads) s_slot[cs] = kEmptyRowId;
    __syncthreads();
    if (has_min_fixed) {
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (ad.agg_op == TQEX_GAGG_OP_MIN && !IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                for (uint32_t cs = tid; cs < kCombSlots; cs += kBlockThreads) {
                    s_pool[base + cs].u = 0xFFFFFFFFFFFFFFFFULL;
                }
            }
        }
        __syncthreads();
    }
    return words_per_slot;
}

template <uint32_t kCombSlots>
__device__ inline uint32_t LocalMultiCombLookup(uint32_t *s_slot, uint32_t slot) {
    constexpr uint32_t kShift =
        (kCombSlots >= 512u) ? 9u : ((kCombSlots >= 256u) ? 8u : ((kCombSlots >= 128u) ? 7u : 6u));
    const uint32_t cs = (slot ^ (slot >> kShift)) & (kCombSlots - 1u);
    uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
    if (cur == kEmptyRowId) {
        const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
        cur = (prev == kEmptyRowId) ? slot : prev;
    }
    return (cur == slot) ? cs : kCombSlots;
}

template <uint32_t kCombSlots>
__device__ inline void LocalRegCoalFlushSlotToSmem(const GaggAggDesc &ad, SmemWord64 *s_pool,
                                                   uint16_t agg_off, uint8_t mode, uint32_t cs,
                                                   RegCoalSlot &st) {
    if (st.cnt == 0ULL) return;
    if (mode == kLocalCombFull) {
        RegCoalFlushSlotToSmem<kCombSlots>(ad, s_pool, agg_off, cs, st);
        return;
    }
    const uint32_t base = static_cast<uint32_t>(agg_off) * kCombSlots;
    if (mode == kLocalCombNarrowShareCstar) {
        if (st.a.u != 0ULL) AtomicAddU64(&s_pool[base + cs].u, st.a.u);
    } else if (mode == kLocalCombNarrow2W) {
        if (st.a.u != 0ULL) AtomicAddU64(&s_pool[base + cs].u, st.a.u);
        if (ad.agg_op == TQEX_GAGG_OP_SUM_I128) {
            if (*reinterpret_cast<const volatile uint64_t *>(&s_pool[base + kCombSlots + cs].u) ==
                0ULL) {
                AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
            }
        } else {
            AtomicAddU64(&s_pool[base + kCombSlots + cs].u, st.cnt);
        }
    } else {
        AtomicAddF64(&s_pool[base + cs].d, st.a.d);
    }
    st.a.u = 0ULL;
    st.hi = 0LL;
    st.cnt = 0ULL;
}

template <uint32_t kCombSlots>
__device__ inline void LocalMultiCombFlushRegSingle(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, const RegCoalPlan &rp, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, const uint8_t *s_agg_mode, bool comb_on,
    uint32_t slot, uint64_t &cstar_run, RegCoalSlot &s0) {
    if (cstar_run == 0ULL && s0.cnt == 0ULL) return;
    const uint32_t cs = comb_on ? LocalMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    if (cs < kCombSlots) {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                AtomicAddU64(&s_pool[base + cs].u, cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u) {
            const uint32_t a0 = rp.coal_idx[0];
            LocalRegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a0], s_pool, s_agg_off[a0],
                                                    s_agg_mode[a0], cs, s0);
        }
    } else {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                AtomicAddU64(&slot_soa.ptrs[a].u64_a[slot], cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u) {
            const uint32_t a0 = rp.coal_idx[0];
            RegCoalFlushSlotToSoa(aggs.aggs[a0], slot_soa.ptrs[a0], slot, s0);
        }
    }
}

template <uint32_t kCombSlots>
__device__ inline void LocalMultiCombFlushReg(const GaggAggSet &aggs, const AggSoaSet &slot_soa,
                                              const RegCoalPlan &rp, uint32_t *s_slot,
                                              SmemWord64 *s_pool, const uint16_t *s_agg_off,
                                              const uint8_t *s_agg_mode, bool comb_on,
                                              uint32_t slot, uint64_t &cstar_run, RegCoalSlot &s0,
                                              RegCoalSlot &s1) {
    if (cstar_run == 0ULL && s0.cnt == 0ULL && s1.cnt == 0ULL) return;
    const uint32_t cs = comb_on ? LocalMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    if (cs < kCombSlots) {
        if (cstar_run != 0ULL) {
            uint32_t m = rp.cstar_mask;
            while (m != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                AtomicAddU64(&s_pool[base + cs].u, cstar_run);
                m &= (m - 1u);
            }
            cstar_run = 0ULL;
        }
        if (rp.num_coal >= 1u) {
            const uint32_t a0 = rp.coal_idx[0];
            LocalRegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a0], s_pool, s_agg_off[a0],
                                                    s_agg_mode[a0], cs, s0);
        }
        if (rp.num_coal >= 2u) {
            const uint32_t a1 = rp.coal_idx[1];
            LocalRegCoalFlushSlotToSmem<kCombSlots>(aggs.aggs[a1], s_pool, s_agg_off[a1],
                                                    s_agg_mode[a1], cs, s1);
        }
    } else {
        RegCoalFlushToSoa(aggs, slot_soa, rp, slot, cstar_run, s0, s1);
    }
}

template <int kValXformMode, uint32_t kCombSlots>
__device__ inline void LocalMultiCombAccumDirectMask(
    const GaggAggSet &aggs, const AggSoaSet &slot_soa, uint16_t direct_mask, uint32_t *s_slot,
    SmemWord64 *s_pool, const uint16_t *s_agg_off, const uint8_t *s_agg_mode, bool comb_on,
    uint32_t slot, uint32_t row, uint32_t *seg_hint = nullptr) {
    const uint32_t cs = comb_on ? LocalMultiCombLookup<kCombSlots>(s_slot, slot) : kCombSlots;
    uint32_t m = direct_mask;
    while (m != 0u) {
        const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        m &= (m - 1u);
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        const AggSoaPtrs &p = slot_soa.ptrs[a];
        const bool hit = (cs < kCombSlots);
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
            if (hit) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
                AtomicAddU64(&s_pool[base + cs].u, 1ULL);
            } else {
                AtomicAddU64(&p.u64_a[slot], 1ULL);
            }
            continue;
        }
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if constexpr (kValXformMode != 0) {
            if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
                uint32_t local_seg = (seg_hint != nullptr) ? *seg_hint : 0xFFFFFFFFu;
                vlen = (kValXformMode == 1)
                           ? LoadVarcharTransformedLenLeafDev(ad.val_col, row, local_seg)
                           : LoadVarcharTransformedLenDevWithHint(ad.val_col, row, local_seg);
                if (seg_hint != nullptr) *seg_hint = local_seg;
                if (vlen < 0LL) continue;
                has_vlen = true;
            }
        }
        if (!has_vlen && !ColRowValidFixed(ad.val_col, row)) {
            continue;
        }
        const uint32_t base = hit ? (static_cast<uint32_t>(s_agg_off[a]) * kCombSlots) : 0u;
        const uint8_t mode = hit ? s_agg_mode[a] : kLocalCombFull;
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT:
            AtomicAddU64(hit ? &s_pool[base + cs].u : &p.u64_a[slot], 1ULL);
            break;
        case TQEX_GAGG_OP_SUM_I128: {
            const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                    : LoadNumericAsI128Fixed(ad.val_col, row);
            if (hit) {
                if (mode == kLocalCombNarrowShareCstar) {
                    if (v.lo != 0ULL) AtomicAddU64(&s_pool[base + cs].u, v.lo);
                } else if (mode == kLocalCombNarrow2W) {
                    if (v.lo != 0ULL) AtomicAddU64(&s_pool[base + cs].u, v.lo);
                    if (*reinterpret_cast<const volatile uint64_t *>(
                            &s_pool[base + kCombSlots + cs].u) == 0ULL) {
                        AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
                    }
                } else {
                    AtomicAddI128Checked(&s_pool[base + cs].u, &s_pool[base + kCombSlots + cs].u,
                                         &s_pool[base + 2u * kCombSlots + cs].u, v);
                    if (*reinterpret_cast<const volatile uint64_t *>(
                            &s_pool[base + 3u * kCombSlots + cs].u) == 0ULL) {
                        AtomicAddU64(&s_pool[base + 3u * kCombSlots + cs].u, 1ULL);
                    }
                }
            } else {
                AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[slot]) == 0ULL) {
                    AtomicAddU64(&p.u64_d[slot], 1ULL);
                }
            }
            break;
        }
        case TQEX_GAGG_OP_SUM_F64: {
            const double x =
                has_vlen ? static_cast<double>(vlen) : LoadNumericAsDoubleFixed(ad.val_col, row);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                if (mode != kLocalCombF64ShareCstar) {
                    if (*reinterpret_cast<const volatile uint64_t *>(
                            &s_pool[base + kCombSlots + cs].u) == 0ULL) {
                        AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
                    }
                }
            } else {
                AtomicAddF64(&p.f64_a[slot], x);
                if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[slot]) == 0ULL) {
                    AtomicAddU64(&p.u64_b[slot], 1ULL);
                }
            }
            break;
        }
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP: {
            const double x =
                has_vlen ? static_cast<double>(vlen) : LoadNumericAsDoubleFixed(ad.val_col, row);
            if (hit) {
                AtomicAddF64(&s_pool[base + cs].d, x);
                if (mode != kLocalCombF64ShareCstar) {
                    AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
                }
            } else {
                AtomicAddF64(&p.f64_a[slot], x);
                AtomicAddU64(&p.u64_b[slot], 1ULL);
            }
            break;
        }
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const auto v = has_vlen ? tqex_semantics::MakeI128FromI64(vlen)
                                        : LoadNumericAsI128Fixed(ad.val_col, row);
                if (hit) {
                    if (mode == kLocalCombNarrowShareCstar) {
                        if (v.lo != 0ULL) AtomicAddU64(&s_pool[base + cs].u, v.lo);
                    } else if (mode == kLocalCombNarrow2W) {
                        if (v.lo != 0ULL) AtomicAddU64(&s_pool[base + cs].u, v.lo);
                        AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
                    } else {
                        AtomicAddI128Checked(&s_pool[base + cs].u,
                                             &s_pool[base + kCombSlots + cs].u,
                                             &s_pool[base + 2u * kCombSlots + cs].u, v);
                        AtomicAddU64(&s_pool[base + 3u * kCombSlots + cs].u, 1ULL);
                    }
                } else {
                    AtomicAddI128Checked(&p.u64_a[slot], &p.u64_b[slot], &p.u64_c[slot], v);
                    AtomicAddU64(&p.u64_d[slot], 1ULL);
                }
            } else {
                const double x = has_vlen ? static_cast<double>(vlen)
                                          : LoadNumericAsDoubleFixed(ad.val_col, row);
                if (hit) {
                    AtomicAddF64(&s_pool[base + cs].d, x);
                    if (mode != kLocalCombF64ShareCstar) {
                        AtomicAddU64(&s_pool[base + kCombSlots + cs].u, 1ULL);
                    }
                } else {
                    AtomicAddF64(&p.f64_a[slot], x);
                    AtomicAddU64(&p.u64_b[slot], 1ULL);
                }
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                         : EncodeTotalOrderKey64Fixed(ad.val_col, row);
            uint64_t *val_ptr = hit ? &s_pool[base + cs].u : &p.u64_a[slot];
            uint64_t *cnt_ptr = hit ? &s_pool[base + kCombSlots + cs].u : &p.u64_b[slot];
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(val_ptr);
            if (ad.agg_op == TQEX_GAGG_OP_MIN) {
                if (ok < cur) AtomicMinU64(val_ptr, ok);
            } else {
                if (ok > cur) AtomicMaxU64(val_ptr, ok);
            }
            if (*reinterpret_cast<const volatile uint64_t *>(cnt_ptr) == 0ULL) {
                AtomicAddU64(cnt_ptr, 1ULL);
            }
            break;
        }
        default:
            break;
        }
    }
}

template <uint32_t kCombSlots>
__device__ inline void LocalMultiCombFlushToSoa(const GaggAggSet &aggs, const AggSoaSet &slot_soa,
                                                int8_t first_cstar, const uint32_t *s_slot,
                                                const SmemWord64 *s_pool, const uint16_t *s_agg_off,
                                                const uint8_t *s_agg_mode, bool comb_on,
                                                const uint32_t *d_need_grow) {
    if (!comb_on) return;
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
    const uint32_t cstar_base =
        (first_cstar >= 0) ? (static_cast<uint32_t>(s_agg_off[first_cstar]) * kCombSlots) : 0u;
    for (uint32_t cs = threadIdx.x; cs < kCombSlots; cs += kBlockThreads) {
        const uint32_t sl = s_slot[cs];
        if (sl == kEmptyRowId) continue;
        const uint64_t cstar_cnt = (first_cstar >= 0) ? s_pool[cstar_base + cs].u : 0ULL;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            if (IsVarcharMinMaxAgg(ad)) continue;
            const AggSoaPtrs &p = slot_soa.ptrs[a];
            const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * kCombSlots;
            const uint8_t mode = s_agg_mode[a];
            if (mode == kLocalCombNarrowShareCstar || mode == kLocalCombNarrow2W) {
                const uint64_t cnt = (mode == kLocalCombNarrowShareCstar)
                                         ? cstar_cnt
                                         : s_pool[base + kCombSlots + cs].u;
                if (cnt != 0ULL) {
                    const int64_t s64 = static_cast<int64_t>(s_pool[base + cs].u);
                    AtomicAddI128Checked(&p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                                         tqex_semantics::MakeI128FromI64(s64));
                    if (ad.agg_op == TQEX_GAGG_OP_SUM_I128) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[sl]) == 0ULL) {
                            AtomicAddU64(&p.u64_d[sl], 1ULL);
                        }
                    } else {
                        AtomicAddU64(&p.u64_d[sl], cnt);
                    }
                }
                continue;
            }
            if (mode == kLocalCombF64ShareCstar) {
                if (cstar_cnt != 0ULL) {
                    AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                    if (ad.agg_op == TQEX_GAGG_OP_SUM_F64) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[sl]) == 0ULL) {
                            AtomicAddU64(&p.u64_b[sl], 1ULL);
                        }
                    } else {
                        AtomicAddU64(&p.u64_b[sl], cstar_cnt);
                    }
                }
                continue;
            }
            switch (ad.agg_op) {
            case TQEX_GAGG_OP_COUNT_STAR:
            case TQEX_GAGG_OP_COUNT: {
                const uint64_t cnt = s_pool[base + cs].u;
                if (cnt != 0ULL) AtomicAddU64(&p.u64_a[sl], cnt);
                break;
            }
            case TQEX_GAGG_OP_SUM_I128: {
                const uint64_t cnt = s_pool[base + 3u * kCombSlots + cs].u;
                if (cnt != 0ULL) {
                    const uint64_t lo = s_pool[base + cs].u;
                    const uint64_t hi_u = s_pool[base + kCombSlots + cs].u;
                    const uint64_t ext = s_pool[base + 2u * kCombSlots + cs].u;
                    AtomicAddI128Checked(
                        &p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                        tqex_semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                    const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                    if (ext != sign_ext) AtomicAddU64(&p.u64_c[sl], ext - sign_ext);
                    AtomicAddU64(&p.u64_d[sl], cnt);
                }
                break;
            }
            case TQEX_GAGG_OP_SUM_F64:
            case TQEX_GAGG_OP_VAR_SAMP:
            case TQEX_GAGG_OP_VAR_POP:
            case TQEX_GAGG_OP_STDDEV_SAMP:
            case TQEX_GAGG_OP_STDDEV_POP: {
                const uint64_t cnt = s_pool[base + kCombSlots + cs].u;
                if (cnt != 0ULL) {
                    AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                    AtomicAddU64(&p.u64_b[sl], cnt);
                }
                break;
            }
            case TQEX_GAGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const uint64_t cnt = s_pool[base + 3u * kCombSlots + cs].u;
                    if (cnt != 0ULL) {
                        const uint64_t lo = s_pool[base + cs].u;
                        const uint64_t hi_u = s_pool[base + kCombSlots + cs].u;
                        const uint64_t ext = s_pool[base + 2u * kCombSlots + cs].u;
                        AtomicAddI128Checked(
                            &p.u64_a[sl], &p.u64_b[sl], &p.u64_c[sl],
                            tqex_semantics::SignedI128{lo, static_cast<int64_t>(hi_u)});
                        const uint64_t sign_ext = (static_cast<int64_t>(hi_u) < 0) ? ~0ULL : 0ULL;
                        if (ext != sign_ext) AtomicAddU64(&p.u64_c[sl], ext - sign_ext);
                        AtomicAddU64(&p.u64_d[sl], cnt);
                    }
                } else {
                    const uint64_t cnt = s_pool[base + kCombSlots + cs].u;
                    if (cnt != 0ULL) {
                        AtomicAddF64(&p.f64_a[sl], s_pool[base + cs].d);
                        AtomicAddU64(&p.u64_b[sl], cnt);
                    }
                }
                break;
            case TQEX_GAGG_OP_MIN:
            case TQEX_GAGG_OP_MAX: {
                const uint64_t cnt = s_pool[base + kCombSlots + cs].u;
                if (cnt != 0ULL) {
                    const uint64_t ok = s_pool[base + cs].u;
                    if (ad.agg_op == TQEX_GAGG_OP_MIN) AtomicMinU64(&p.u64_a[sl], ok);
                    else AtomicMaxU64(&p.u64_a[sl], ok);
                    if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[sl]) == 0ULL) {
                        AtomicAddU64(&p.u64_b[sl], 1ULL);
                    }
                }
                break;
            }
            default:
                break;
            }
        }
    }
}

__device__ inline void CopySoaSlotToGroup(const GaggAggSet &aggs, const AggSoaSet &src_slot_soa,
                                          uint32_t sl, const AggSoaSet &dst_soa, uint32_t g) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        const AggSoaPtrs &sp = src_slot_soa.ptrs[a];
        const AggSoaPtrs &dp = dst_soa.ptrs[a];
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT:
            dp.u64_a[g] = sp.u64_a[sl];
            break;
        case TQEX_GAGG_OP_SUM_I128:
            dp.u64_a[g] = sp.u64_a[sl];
            dp.u64_b[g] = sp.u64_b[sl];
            dp.u64_c[g] = sp.u64_c[sl];
            dp.u64_d[g] = sp.u64_d[sl];
            break;
        case TQEX_GAGG_OP_SUM_F64:
            dp.f64_a[g] = sp.f64_a[sl];
            dp.u64_b[g] = sp.u64_b[sl];
            break;
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP:
            dp.u64_b[g] = sp.u64_b[sl];
            dp.f64_a[g] = sp.f64_a[sl];
            dp.f64_b[g] = sp.f64_b[sl];
            dp.f64_c[g] = sp.f64_c[sl];
            break;
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                dp.u64_a[g] = sp.u64_a[sl];
                dp.u64_b[g] = sp.u64_b[sl];
                dp.u64_c[g] = sp.u64_c[sl];
                dp.u64_d[g] = sp.u64_d[sl];
            } else {
                dp.f64_a[g] = sp.f64_a[sl];
                dp.u64_b[g] = sp.u64_b[sl];
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX:
            if (IsVarcharMinMaxAgg(ad)) {
                dp.row_id[g] = sp.row_id[sl];
                if (dp.u64_a && sp.u64_a) dp.u64_a[g] = sp.u64_a[sl];
                if (dp.u64_b && sp.u64_b) dp.u64_b[g] = sp.u64_b[sl];
                if (dp.u64_c && sp.u64_c) dp.u64_c[g] = sp.u64_c[sl];
                if (dp.u64_d && sp.u64_d) dp.u64_d[g] = sp.u64_d[sl];
            } else if (IsRowIdMinMaxCol(ad.val_col)) {
                dp.row_id[g] = sp.row_id[sl];
            } else {
                dp.u64_a[g] = sp.u64_a[sl];
                dp.u64_b[g] = sp.u64_b[sl];
            }
            break;
        default:
            break;
        }
    }
}

__device__ inline uint32_t SmemVar2Setup(const GaggAggSet &aggs, uint32_t *s_gid,
                                         SmemWord64 *s_pool, uint16_t *s_var_off) {
    const uint32_t tid = threadIdx.x;
    uint32_t words_per_slot = 0u;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (tid == 0u) s_var_off[a] = static_cast<uint16_t>(words_per_slot);
        if (IsVarOrStdOp(aggs.aggs[a].agg_op)) words_per_slot += 2u;
    }
    if (words_per_slot == 0u) {
        __syncthreads();
        return 0u;
    }
    uint32_t comb_slots = kAggCombMaxSlots;
    while (comb_slots > 16u && (comb_slots * words_per_slot) > kAggCombPoolWords) {
        comb_slots >>= 1u;
    }
    const uint32_t total_words = comb_slots * words_per_slot;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) s_pool[i].u = 0ULL;
    for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) s_gid[sl] = kInvalidGroupId;
    __syncthreads();
    return comb_slots;
}

__device__ inline void SmemVar2AccumulateRow(const GaggAggSet &aggs, const AggSoaSet &soa,
                                             uint32_t *s_gid, SmemWord64 *s_pool,
                                             const uint16_t *s_var_off, uint32_t comb_slots,
                                             uint32_t gid, uint32_t row) {
    if (comb_slots == 0u) return;
    const uint32_t cslot = gid & (comb_slots - 1u);
    uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cslot]);
    if (owner == kInvalidGroupId) {
        const uint32_t prev = atomicCAS(&s_gid[cslot], kInvalidGroupId, gid);
        owner = (prev == kInvalidGroupId) ? gid : prev;
    }
    const bool hit_smem = (owner == gid);
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (!IsVarOrStdOp(ad.agg_op)) continue;
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        double xv = 0.0;
        if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            uint32_t seg_hint = 0xFFFFFFFFu;
            const int64_t vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, seg_hint);
            if (vlen < 0LL) continue;
            xv = static_cast<double>(vlen);
        } else {
            if (!ColRowValid(ad.val_col, row)) continue;
            xv = LoadNumericAsDouble(ad.val_col, row);
        }
        const AggSoaPtrs &p = soa.ptrs[a];
        const uint64_t cnt = p.u64_b[gid];
        if (cnt < 2ULL) continue;
        const double mean = p.f64_a[gid] / static_cast<double>(cnt);
        if (ObserveVarianceAnchor(p, gid, mean, xv)) continue;
        const double d = xv - mean;
        if (hit_smem) {
            const uint32_t base = static_cast<uint32_t>(s_var_off[a]) * comb_slots;
            AtomicAddF64(&s_pool[base + cslot].d, d * d);
            AtomicAddF64(&s_pool[base + comb_slots + cslot].d, d);
        } else {
            AtomicAddF64(&p.f64_b[gid], d * d);
            AtomicAddF64(&p.f64_c[gid], d);
        }
    }
}

__device__ inline void SmemVar2FlushToSoa(const GaggAggSet &aggs, const AggSoaSet &soa,
                                          const uint32_t *s_gid, const SmemWord64 *s_pool,
                                          const uint16_t *s_var_off, uint32_t comb_slots) {
    if (comb_slots == 0u) return;
    __syncthreads();
    for (uint32_t cslot = threadIdx.x; cslot < comb_slots; cslot += kBlockThreads) {
        const uint32_t gid = s_gid[cslot];
        if (gid == kInvalidGroupId) continue;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            if (!IsVarOrStdOp(aggs.aggs[a].agg_op)) continue;
            const uint32_t base = static_cast<uint32_t>(s_var_off[a]) * comb_slots;
            const SmemWord64 sb = s_pool[base + cslot];
            const SmemWord64 sc = s_pool[base + comb_slots + cslot];
            if (sb.u != 0ULL) AtomicAddF64(&soa.ptrs[a].f64_b[gid], sb.d);
            if (sc.u != 0ULL) AtomicAddF64(&soa.ptrs[a].f64_c[gid], sc.d);
        }
    }
}

// Merges a flushed SMEM partial aggregate state into SoA group `gid` (zero rescan).
__device__ inline void AtomicMergePartialToSoa(const GaggAggSet &aggs, const AggSoaSet &soa,
                                               uint32_t gid, const GaggPartialAggState *partials) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        const GaggPartialAggState &st = partials[a];
        const AggSoaPtrs &p = soa.ptrs[a];

        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT:
            if (st.u0 != 0ULL) AtomicAddU64(&p.u64_a[gid], st.u0);
            break;
        case TQEX_GAGG_OP_SUM_I128:
            if (st.u3 != 0ULL) {
                const tqex_semantics::SignedI128 v{st.u0, static_cast<int64_t>(st.u1)};
                AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                const uint64_t sign_ext = (static_cast<int64_t>(st.u1) < 0) ? ~0ULL : 0ULL;
                if (st.u2 != sign_ext) {
                    AtomicAddU64(&p.u64_c[gid], st.u2 - sign_ext);
                }
                AtomicAddU64(&p.u64_d[gid], st.u3);
            }
            break;
        case TQEX_GAGG_OP_SUM_F64:
            if (st.u3 != 0ULL) {
                AtomicAddF64(&p.f64_a[gid], st.d0);
                AtomicAddU64(&p.u64_b[gid], st.u3);
            }
            break;
        case TQEX_GAGG_OP_AVG:
            if (st.u3 != 0ULL) {
                if (ad.is_int_avg != 0u) {
                    const tqex_semantics::SignedI128 v{st.u0, static_cast<int64_t>(st.u1)};
                    AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                    const uint64_t sign_ext = (static_cast<int64_t>(st.u1) < 0) ? ~0ULL : 0ULL;
                    if (st.u2 != sign_ext) {
                        AtomicAddU64(&p.u64_c[gid], st.u2 - sign_ext);
                    }
                    AtomicAddU64(&p.u64_d[gid], st.u3);
                } else {
                    AtomicAddF64(&p.f64_a[gid], st.d0);
                    AtomicAddU64(&p.u64_b[gid], st.u3);
                }
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
            if (IsVarcharMinMaxAgg(ad)) {
                const uint32_t brow = static_cast<uint32_t>(st.u0);
                if (brow != kEmptyRowId) {
                    uint64_t p0 = 0ULL;
                    uint64_t p1 = 0ULL;
                    if (ReadVarcharBe128PrefixAndValid(ad.val_col, brow, p0, p1)) {
                        AtomicMinMaxVarcharRowId(&p.row_id[gid],
                                                 p.u64_a ? &p.u64_a[gid] : nullptr,
                                                 p.u64_b ? &p.u64_b[gid] : nullptr,
                                                 p.u64_c ? &p.u64_c[gid] : nullptr,
                                                 p.u64_d ? &p.u64_d[gid] : nullptr, brow, p0, p1,
                                                 ad.val_col, is_min);
                    }
                }
            } else if (IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t brow = static_cast<uint32_t>(st.u0);
                if (brow != kEmptyRowId) AtomicMinMaxRowId(&p.row_id[gid], brow, ad.val_col, is_min);
            } else if (st.u3 != 0ULL) {
                if (is_min) AtomicMinU64(&p.u64_a[gid], st.u0);
                else AtomicMaxU64(&p.u64_a[gid], st.u0);
                AtomicAddU64(&p.u64_b[gid], st.u3);
            }
            break;
        }
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP:
            // Variance partials hold WelfordState (u3=count, d0=mean, d1=m2) merged separately.
            break;
        default:
            break;
        }
    }
}

// Wave32/wave64-safe LSB-first validity bitmask packer (256 rows -> 4 uint64_t words).
__device__ inline void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag, uint64_t block_row,
                                          uint64_t total_rows, uint64_t *dst_valid,
                                          uint32_t *d_any_null) {
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + tid;
        const uint64_t num_words = NumBitmaskWords(total_rows);
        if (word_idx < num_words) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            const uint64_t remain = total_rows - (word_idx << 6u);
            const uint32_t lim = (remain < 64ULL) ? static_cast<uint32_t>(remain) : 64u;
            for (uint32_t b = 0u; b < lim; ++b) {
                if (s_valid[base + b] != 0u) word |= (1ULL << b);
            }
            if (dst_valid != nullptr) dst_valid[word_idx] = word;
            if (d_any_null != nullptr && word != WordTailMask(word_idx, num_words, total_rows)) {
                atomicOr(d_any_null, 1u);
            }
        }
    }
    __syncthreads();
}

// Shared partial-state helpers (used by A0 tree reduce, A2 SMEM, and A6 ReduceByKey).
__host__ __device__ inline GaggPartialAggState IdentityPartial(const GaggAggDesc &ad) {
    GaggPartialAggState st{};
    if (ad.agg_op == TQEX_GAGG_OP_MIN) {
        st.u0 = IsRowIdMinMaxCol(ad.val_col) ? static_cast<uint64_t>(kEmptyRowId)
                                             : 0xFFFFFFFFFFFFFFFFULL;
    } else if (ad.agg_op == TQEX_GAGG_OP_MAX) {
        st.u0 = IsRowIdMinMaxCol(ad.val_col) ? static_cast<uint64_t>(kEmptyRowId) : 0ULL;
    }
    return st;
}

__host__ __device__ inline void CombinePartialInPlace(const GaggAggDesc &ad,
                                                      GaggPartialAggState &dst,
                                                      const GaggPartialAggState &src,
                                                      uint32_t *d_overflow) {
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT_STAR:
    case TQEX_GAGG_OP_COUNT:
        dst.u0 += src.u0;
        break;
    case TQEX_GAGG_OP_SUM_I128:
        if (src.u3 != 0ULL) {
            if (dst.u3 == 0ULL) { dst = src; return; }
            const int64_t ahi = static_cast<int64_t>(dst.u1);
            const int64_t bhi = static_cast<int64_t>(src.u1);
            const bool ovf_in = (dst.u2 != ((ahi < 0) ? ~0ULL : 0ULL)) ||
                                (src.u2 != ((bhi < 0) ? ~0ULL : 0ULL));
            tqex_semantics::SignedI128 a{dst.u0, ahi};
            tqex_semantics::SignedI128 b{src.u0, bhi};
            tqex_semantics::SignedI128 sum{};
            const bool ok = tqex_semantics::CheckedAddI128(a, b, sum);
            const uint64_t exp_ext = (sum.hi < 0) ? ~0ULL : 0ULL;
            dst.u0 = sum.lo;
            dst.u1 = static_cast<uint64_t>(sum.hi);
            dst.u2 = (ovf_in || !ok) ? (exp_ext ^ 1ULL) : exp_ext;
            dst.u3 += src.u3;
            (void)d_overflow;
        }
        break;
    case TQEX_GAGG_OP_SUM_F64:
        if (src.u3 != 0ULL) {
            dst.d0 = (dst.u3 == 0ULL) ? src.d0 : (dst.d0 + src.d0);
            dst.u3 += src.u3;
        }
        break;
    case TQEX_GAGG_OP_AVG:
        if (src.u3 != 0ULL) {
            if (dst.u3 == 0ULL) { dst = src; return; }
            if (ad.is_int_avg != 0u) {
                tqex_semantics::SignedI128 a{dst.u0, static_cast<int64_t>(dst.u1)};
                tqex_semantics::SignedI128 b{src.u0, static_cast<int64_t>(src.u1)};
                tqex_semantics::SignedI128 sum{};
                (void)tqex_semantics::CheckedAddI128(a, b, sum);
                dst.u0 = sum.lo;
                dst.u1 = static_cast<uint64_t>(sum.hi);
                dst.u2 = (sum.hi < 0) ? ~0ULL : 0ULL;
            } else {
                dst.d0 += src.d0;
            }
            dst.u3 += src.u3;
        }
        break;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
        if (IsRowIdMinMaxCol(ad.val_col)) {
            const uint32_t srow = static_cast<uint32_t>(src.u0);
            const uint32_t drow = static_cast<uint32_t>(dst.u0);
            if (srow != kEmptyRowId) {
                if (drow == kEmptyRowId) dst.u0 = static_cast<uint64_t>(srow);
                else {
                    const int cmp = CompareSingleValuesNonNull(ad.val_col, srow, drow);
                    if (is_min ? (cmp < 0) : (cmp > 0)) dst.u0 = static_cast<uint64_t>(srow);
                }
            }
        } else if (src.u3 != 0ULL) {
            if (dst.u3 == 0ULL || (is_min ? (src.u0 < dst.u0) : (src.u0 > dst.u0))) dst.u0 = src.u0;
            dst.u3 += src.u3;
        }
        break;
    }
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP:
        if (src.u3 != 0ULL) {
            const WelfordState wm =
                WelfordMerge(WelfordState{dst.u3, dst.d0, dst.d1}, WelfordState{src.u3, src.d0, src.d1});
            dst.u3 = wm.count;
            dst.d0 = wm.mean;
            dst.d1 = wm.m2;
        }
        break;
    default:
        break;
    }
}

__device__ inline void UnpackPartialToSoaSlot(const GaggAggDesc &ad, const GaggPartialAggState &f,
                                              uint64_t g, const AggSoaPtrs &dst) {
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT_STAR:
    case TQEX_GAGG_OP_COUNT: dst.u64_a[g] = f.u0; break;
    case TQEX_GAGG_OP_SUM_I128:
        dst.u64_a[g] = f.u0; dst.u64_b[g] = f.u1; dst.u64_c[g] = f.u2; dst.u64_d[g] = f.u3;
        break;
    case TQEX_GAGG_OP_SUM_F64: dst.f64_a[g] = f.d0; dst.u64_b[g] = f.u3; break;
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            dst.u64_a[g] = f.u0; dst.u64_b[g] = f.u1; dst.u64_c[g] = f.u2; dst.u64_d[g] = f.u3;
        } else {
            dst.f64_a[g] = f.d0; dst.u64_b[g] = f.u3;
        }
        break;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX:
        if (IsRowIdMinMaxCol(ad.val_col)) dst.row_id[g] = static_cast<uint32_t>(f.u0);
        else { dst.u64_a[g] = f.u0; dst.u64_b[g] = f.u3; }
        break;
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP:
        dst.wf[g] = WelfordState{f.u3, f.d0, f.d1};
        break;
    default: break;
    }
}

__device__ inline void WriteU64AsIntDst(void *dst, int32_t dtype, uint64_t idx, uint64_t v) {
    switch (dtype) {
    case TQEX_TCR_I64: static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(v); break;
    case TQEX_TCR_U64: static_cast<uint64_t *>(dst)[idx] = v; break;
    case TQEX_TCR_I32: static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(v); break;
    case TQEX_TCR_U32: static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(v); break;
    case TQEX_TCR_F64: static_cast<double *>(dst)[idx] = static_cast<double>(v); break;
    default: break;
    }
}

__device__ inline void WriteF64Dst(void *dst, int32_t dtype, uint64_t idx, double v) {
    if (dtype == TQEX_TCR_F32) static_cast<float *>(dst)[idx] = tqex_semantics::CanonicalizeF32(static_cast<float>(v));
    else if (dtype == TQEX_TCR_F64) static_cast<double *>(dst)[idx] = tqex_semantics::CanonicalizeF64(v);
}

// Finalizes one non-VARCHAR aggregate value from SoA group `g` into output index `dst_i`.
__device__ inline uint8_t FinalizeSingleAggToDst(const GaggAggDesc &ad, const AggSoaPtrs &p,
                                                 uint32_t g, uint64_t dst_i, uint8_t use_welford_soa,
                                                 void *dst_data, int32_t dst_dtype,
                                                 uint32_t *d_overflow) {
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT_STAR:
    case TQEX_GAGG_OP_COUNT:
    case TQEX_GAGG_OP_COUNT_DISTINCT:
        WriteU64AsIntDst(dst_data, dst_dtype, dst_i, p.u64_a[g]);
        return 1u;
    case TQEX_GAGG_OP_SUM_I128: {
        if (p.u64_d[g] > 0ULL) {
            const uint64_t lo = p.u64_a[g];
            const int64_t hi = static_cast<int64_t>(p.u64_b[g]);
            if (p.u64_c[g] != ((hi < 0) ? ~0ULL : 0ULL)) atomicOr(d_overflow, 1u);
            if (dst_dtype == TQEX_TCR_I128) static_cast<TqexTcrI128 *>(dst_data)[dst_i] = TqexTcrI128{lo, hi};
            else if (dst_dtype == TQEX_TCR_I64) {
                if (hi != ((static_cast<int64_t>(lo) < 0) ? -1LL : 0LL)) atomicOr(d_overflow, 1u);
                static_cast<int64_t *>(dst_data)[dst_i] = static_cast<int64_t>(lo);
            } else if (dst_dtype == TQEX_TCR_F64) {
                static_cast<double *>(dst_data)[dst_i] = SignedI128ToDouble(tqex_semantics::SignedI128{lo, hi});
            }
            return 1u;
        }
        if (dst_dtype == TQEX_TCR_I128) static_cast<TqexTcrI128 *>(dst_data)[dst_i] = TqexTcrI128{0ULL, 0LL};
        else if (dst_dtype == TQEX_TCR_I64) static_cast<int64_t *>(dst_data)[dst_i] = 0LL;
        else if (dst_dtype == TQEX_TCR_F64) static_cast<double *>(dst_data)[dst_i] = 0.0;
        return 0u;
    }
    case TQEX_GAGG_OP_SUM_F64:
        if (p.u64_b[g] > 0ULL) { WriteF64Dst(dst_data, dst_dtype, dst_i, p.f64_a[g]); return 1u; }
        WriteF64Dst(dst_data, dst_dtype, dst_i, 0.0);
        return 0u;
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            if (p.u64_d[g] > 0ULL) {
                const tqex_semantics::SignedI128 sv{p.u64_a[g], static_cast<int64_t>(p.u64_b[g])};
                WriteF64Dst(dst_data, dst_dtype, dst_i, SignedI128ToDouble(sv) / static_cast<double>(p.u64_d[g]));
                return 1u;
            }
        } else if (p.u64_b[g] > 0ULL) {
            WriteF64Dst(dst_data, dst_dtype, dst_i, p.f64_a[g] / static_cast<double>(p.u64_b[g]));
            return 1u;
        }
        WriteF64Dst(dst_data, dst_dtype, dst_i, 0.0);
        return 0u;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX:
        if (ad.val_col.dtype == TQEX_TCR_I128) {
            const uint32_t brow = p.row_id[g];
            if (brow != kEmptyRowId) {
                const auto sv = LoadNumericAsI128(ad.val_col, brow);
                static_cast<TqexTcrI128 *>(dst_data)[dst_i] = TqexTcrI128{sv.lo, sv.hi};
                return 1u;
            }
            static_cast<TqexTcrI128 *>(dst_data)[dst_i] = TqexTcrI128{0ULL, 0LL};
            return 0u;
        }
        if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            if (p.u64_b[g] > 0ULL) {
                WriteU64AsIntDst(dst_data, dst_dtype, dst_i,
                                 p.u64_a[g] ^ 0x8000000000000000ULL);
                return 1u;
            }
            WriteU64AsIntDst(dst_data, dst_dtype, dst_i, 0ULL);
            return 0u;
        }
        if (p.u64_b[g] > 0ULL) { DecodeTotalOrderKey64(dst_data, dst_dtype, dst_i, p.u64_a[g]); return 1u; }
        DecodeTotalOrderKey64(dst_data, dst_dtype, dst_i, 0ULL);
        return 0u;
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP: {
        const WelfordState state = use_welford_soa != 0u && p.wf != nullptr
            ? p.wf[g] : FinishTwoPassVariance(p.u64_b[g], p.f64_a[g], p.f64_b[g], p.f64_c[g]);
        double out_v = 0.0;
        if (FinalizeVarianceOp(ad.agg_op, state.count, state.m2, out_v)) {
            // DuckDB validates non-NULL variance and standard deviation
            // after applying the population and sample cardinality rules.
            if (!IsFiniteF64(out_v)) atomicOr(d_overflow, 1u);
            WriteF64Dst(dst_data, dst_dtype, dst_i, out_v);
            return 1u;
        }
        WriteF64Dst(dst_data, dst_dtype, dst_i, 0.0);
        return 0u;
    }
    default:
        return 0u;
    }
}

#endif // __CUDACC__ || __HIPCC__

// ---------------------------------------------------------------------------
// Host SoA Buffer Sizing & Initialization Helpers
// ---------------------------------------------------------------------------

inline size_t EstimateAggSoaBytes(const GaggAggSet &aggs, uint64_t num_groups,
                                  bool alloc_welford = false, bool skip_distinct = false) {
    if (num_groups == 0ULL) return kScratchAlign;
    size_t total = 0u;
    const size_t g = static_cast<size_t>(num_groups);
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (skip_distinct && ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT:
        case TQEX_GAGG_OP_COUNT_DISTINCT:
            total += AlignUp(g * sizeof(uint64_t));
            break;
        case TQEX_GAGG_OP_SUM_I128:
            total += 4u * AlignUp(g * sizeof(uint64_t));
            break;
        case TQEX_GAGG_OP_SUM_F64:
            total += AlignUp(g * sizeof(double)) + AlignUp(g * sizeof(uint64_t));
            break;
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) total += 4u * AlignUp(g * sizeof(uint64_t));
            else total += AlignUp(g * sizeof(double)) + AlignUp(g * sizeof(uint64_t));
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX:
            if (IsVarcharMinMaxAgg(ad)) {
                total += AlignUp(g * sizeof(uint32_t)) + 4u * AlignUp(g * sizeof(uint64_t));
            } else if (IsRowIdMinMaxCol(ad.val_col)) {
                total += AlignUp(g * sizeof(uint32_t));
            } else {
                total += 2u * AlignUp(g * sizeof(uint64_t));
            }
            break;
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP:
            if (alloc_welford) {
                total += AlignUp(g * sizeof(WelfordState));
            } else {
                total += AlignUp(g * sizeof(uint64_t)) + 3u * AlignUp(g * sizeof(double));
            }
            break;
        default:
            break;
        }
    }
    return total + kScratchAlign;
}

inline bool AllocAndInitAggSoa(const GaggAggSet &aggs, uint64_t num_groups, BumpAlloc &ba,
                               hipStream_t stream, AggSoaSet &soa_out, bool alloc_welford = false,
                               bool skip_distinct = false) {
    soa_out = AggSoaSet{};
    const size_t g = static_cast<size_t>(num_groups);
    if (g == 0u) return true;

    // Pass 1: bump-allocate all 0x00-initialized SoA slices contiguously -> single hipMemsetAsync.
    const size_t z_start = ba.off;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (skip_distinct && ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        AggSoaPtrs &p = soa_out.ptrs[a];
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT:
        case TQEX_GAGG_OP_COUNT_DISTINCT:
            p.u64_a = ba.Alloc<uint64_t>(g);
            if (!p.u64_a) return false;
            break;
        case TQEX_GAGG_OP_SUM_I128:
            p.u64_a = ba.Alloc<uint64_t>(g);
            p.u64_b = ba.Alloc<uint64_t>(g);
            p.u64_c = ba.Alloc<uint64_t>(g);
            p.u64_d = ba.Alloc<uint64_t>(g);
            if (!p.u64_a || !p.u64_b || !p.u64_c || !p.u64_d) return false;
            break;
        case TQEX_GAGG_OP_SUM_F64:
            p.f64_a = ba.Alloc<double>(g);
            p.u64_b = ba.Alloc<uint64_t>(g);
            if (!p.f64_a || !p.u64_b) return false;
            break;
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                p.u64_a = ba.Alloc<uint64_t>(g);
                p.u64_b = ba.Alloc<uint64_t>(g);
                p.u64_c = ba.Alloc<uint64_t>(g);
                p.u64_d = ba.Alloc<uint64_t>(g);
                if (!p.u64_a || !p.u64_b || !p.u64_c || !p.u64_d) return false;
            } else {
                p.f64_a = ba.Alloc<double>(g);
                p.u64_b = ba.Alloc<uint64_t>(g);
                if (!p.f64_a || !p.u64_b) return false;
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX:
            if (IsVarcharMinMaxAgg(ad)) {
                if (ad.agg_op == TQEX_GAGG_OP_MAX) {
                    p.u64_a = ba.Alloc<uint64_t>(g);
                    p.u64_b = ba.Alloc<uint64_t>(g);
                    p.u64_c = ba.Alloc<uint64_t>(g);
                    if (!p.u64_a || !p.u64_b || !p.u64_c) return false;
                }
                p.u64_d = ba.Alloc<uint64_t>(g);
                if (!p.u64_d) return false;
            } else if (!IsRowIdMinMaxCol(ad.val_col)) {
                if (ad.agg_op == TQEX_GAGG_OP_MAX) {
                    p.u64_a = ba.Alloc<uint64_t>(g);
                    if (!p.u64_a) return false;
                }
                p.u64_b = ba.Alloc<uint64_t>(g);
                if (!p.u64_b) return false;
            }
            break;
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP:
            if (alloc_welford) {
                p.wf = ba.Alloc<WelfordState>(g);
                if (!p.wf) return false;
            } else {
                p.u64_b = ba.Alloc<uint64_t>(g);
                p.f64_a = ba.Alloc<double>(g);
                p.f64_b = ba.Alloc<double>(g);
                p.f64_c = ba.Alloc<double>(g);
                if (!p.u64_b || !p.f64_a || !p.f64_b || !p.f64_c) return false;
            }
            break;
        default:
            return false;
        }
    }
    const size_t z_end = ba.off;
    if (z_end > z_start && HipFail(hipMemsetAsync(ba.base + z_start, 0x00, z_end - z_start, stream))) {
        return false;
    }

    // Pass 2: bump-allocate all 0xFF-initialized SoA slices contiguously -> single hipMemsetAsync.
    const size_t ff_start = ba.off;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (skip_distinct && ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        AggSoaPtrs &p = soa_out.ptrs[a];
        if (ad.agg_op == TQEX_GAGG_OP_MIN || ad.agg_op == TQEX_GAGG_OP_MAX) {
            if (IsVarcharMinMaxAgg(ad)) {
                p.row_id = ba.Alloc<uint32_t>(g);
                if (!p.row_id) return false;
                if (ad.agg_op == TQEX_GAGG_OP_MIN) {
                    p.u64_a = ba.Alloc<uint64_t>(g);
                    p.u64_b = ba.Alloc<uint64_t>(g);
                    p.u64_c = ba.Alloc<uint64_t>(g);
                    if (!p.u64_a || !p.u64_b || !p.u64_c) return false;
                }
            } else if (IsRowIdMinMaxCol(ad.val_col)) {
                p.row_id = ba.Alloc<uint32_t>(g);
                if (!p.row_id) return false;
            } else if (ad.agg_op == TQEX_GAGG_OP_MIN) {
                p.u64_a = ba.Alloc<uint64_t>(g);
                if (!p.u64_a) return false;
            }
        }
    }
    const size_t ff_end = ba.off;
    if (ff_end > ff_start &&
        HipFail(hipMemsetAsync(ba.base + ff_start, 0xFF, ff_end - ff_start, stream))) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Cross-TU Entry Points (grouped_agg_fast_smem / hash_partition / sort_bloom_special)
// ---------------------------------------------------------------------------

// Provided by grouped_agg_fast_smem.hip:
int32_t MaterializeFinalOutputs(hipStream_t stream, uint8_t *h_meta,
                                const GaggResolvedContext &ctx, uint64_t out_groups,
                                const uint32_t *d_rep_rows, const AggSoaSet &soa,
                                const uint32_t *d_selected_gids_or_null, bool use_welford_soa,
                                TqexGroupAggResultDesc *result, ScratchBudgetTracker &tracker,
                                const uint32_t *d_extra_overflow_or_null = nullptr,
                                const InlineKeyMaterializeView *inline_keys_or_null = nullptr);

int32_t GatherSingleColumnByRowIds(hipStream_t stream, uint8_t *h_meta, const GaggDeviceCol &src,
                                   const uint32_t *d_row_ids, uint64_t out_count,
                                   TqexTcrColumnView *dst_out, ScratchBudgetTracker &tracker);

int32_t FinalizeEmptyResult(hipStream_t stream, const GaggResolvedContext &ctx,
                            int32_t executed_variant, TqexGroupAggResultDesc *result);

struct EphemLocalDictCmsParams {
    const uint32_t *d_local_weights = nullptr;
    uint32_t *d_cms = nullptr;
    uint64_t *d_hh_slots = nullptr;
    uint64_t *d_hh_hash = nullptr;
    uint32_t *d_hh_lb = nullptr;
    uint32_t *d_hh_occupied = nullptr;
    uint64_t *d_special = nullptr;
    uint32_t cms_mask = 0u;
    uint32_t hh_thresh = 0u;
    uint32_t hh_mask = 0u;
};

bool MaterializeDeferredLocalDictHashes(hipStream_t stream, const GaggResolvedContext &ctx,
                                        uint32_t key_idx);

bool MaterializeDeferredLocalDictHashesAndCms(hipStream_t stream, const GaggResolvedContext &ctx,
                                              uint32_t key_idx,
                                              const EphemLocalDictCmsParams &cms);

// Provided by grouped_agg_hash_partition.hip:
int32_t RunA4GlobalHash(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                        TqexGroupAggResultDesc *result, int32_t device_id,
                        ScratchBudgetTracker &tracker);

int32_t RunA4GlobalHashFused(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                             TqexGroupAggResultDesc *result, int32_t device_id,
                             ScratchBudgetTracker &tracker);

int32_t RunA4FromSpill(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                       TqexGroupAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker, const SpillHandoff &handoff,
                       hipStream_t existing_stream, uint8_t *existing_h_meta);

int32_t RunA5RadixPartitioned(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                              TqexGroupAggResultDesc *result, int32_t device_id,
                              ScratchBudgetTracker &tracker);

int32_t LaunchInline64VarPass2(hipStream_t stream, const GaggKeySet &keys, const GaggAggSet &aggs,
                               const uint64_t *global_filter_or_null,
                               const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                               const uint64_t *d_inline_keys, uint64_t ht_cap,
                               const AggSoaSet &slot_soa);

int32_t LaunchInline128VarPass2(hipStream_t stream, const GaggKeySet &keys, const GaggAggSet &aggs,
                                const uint64_t *global_filter_or_null,
                                const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                const uint64_t *d_entries, const uint64_t *d_k0,
                                const uint64_t *d_k1, uint64_t ht_cap,
                                const AggSoaSet &slot_soa);

// Estimate total HT + SoA working-set bytes for a single-table hash aggregation of `ht_cap` slots.
inline uint64_t EstimateSingleTableGroupByBytes(const GaggResolvedContext &ctx, uint64_t ht_cap) {
    const InlineKeyPackPlan kp = BuildInlineKeyPackPlan(ctx.keys);
    const uint64_t ht_slot_bytes =
        (kp.mode == 1u) ? (sizeof(uint64_t) + sizeof(uint32_t))
                        : ((kp.mode == 2u) ? (3u * sizeof(uint64_t)) : sizeof(uint64_t));
    const uint64_t soa_bytes =
        static_cast<uint64_t>(EstimateAggSoaBytes(ctx.aggs, ht_cap, /*alloc_welford=*/false,
                                                  /*skip_distinct=*/true));
    return ht_cap * ht_slot_bytes + soa_bytes;
}

// Provided by grouped_agg_sort_bloom_special.hip:
int32_t RunA6SortRadix257(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                          TqexGroupAggResultDesc *result, int32_t device_id,
                          ScratchBudgetTracker &tracker);

int32_t RunA7BloomTopK(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                       TqexGroupAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker);

int32_t RunA8UnorderedLimit(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                            TqexGroupAggResultDesc *result, int32_t device_id,
                            ScratchBudgetTracker &tracker);

int32_t ComputeCountDistinctForGroups(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
                                      const uint64_t *d_global_filter,
                                      const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_gids, uint64_t num_rows,
                                      uint64_t num_groups, uint64_t *d_distinct_counts_out,
                                      ScratchBudgetTracker &tracker);

} // namespace tqex_gagg
