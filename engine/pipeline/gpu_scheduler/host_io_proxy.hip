// SPDX-License-Identifier: Apache-2.0
// Pluggable Zero-Bounce 3-Lane Coalescing Host I/O & Async DMA Proxy for TenzzaDB
// GPU-Based Scheduler.
//   Lane 1 (worker_): SQ drain, span coalescing, dynamic dlopen GDS cuFile fast path,
//                     batched Linux raw io_uring (IORING_OP_READ) directly into
//                     4 KiB-aligned pinned host I/O slabs, and spill/unspill batching.
//   Lane 2 (codec_pool): Persistent parallel outer-block decompression (ZSTD/LZ4/
//                     SNAPPY/RANS) directly into pinned staging & parallel LZ4 spill codecs.
//   Lane 3 (dma_worker_): Dual non-blocking async DMA streams (s_dma_[0..1]), zero-bounce
//                     direct H2D DMA from pinned I/O slabs, out-of-order event polling & CQE emit.
//   Spill Writer (spill_worker_): Dedicated non-blocking D2H stream, early post-D2H CQE release,
//                     parallel LZ4 compression, Tier-1 host arena + Tier-2 io_uring writes.
// Portable across NVIDIA CUDA and AMD ROCm HIP (zero raw cuda* APIs, zero stream-0 sync).

#include "pipeline/gpu_scheduler/host_io_proxy.hpp"
#include "pipeline/gpu_scheduler/io_uring_batch.hpp"
#include "pipeline/gpu_scheduler/subpage_decode.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/lakehouse_io.hpp"
#include "tenzza_storage_api.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <unistd.h>

namespace tenzza::pipeline::gpu_sched {

namespace {

constexpr uint64_t kAlign4K = kIoAlign4K;
constexpr uint64_t kDefaultStagingSlotBytes = 2ULL << 20;
constexpr uint64_t kMaxStagingSlotBytes = 64ULL << 20;
constexpr uint32_t kMaxStagingSlots = 32u;
constexpr uint32_t kMinStagingSlots = 4u;
constexpr uint32_t kPinnedIoReadSlabs = 2u;
constexpr uint32_t kPinnedSpillXferSlabs = 32u;
constexpr uint32_t kMaxSpillBatchItems = 16u;
constexpr uint32_t kMaxCoalesceRunItems = 16u;
constexpr uint64_t kMaxExtSubBatchRawBytes = 16ULL << 20;
constexpr uint64_t kStagingSoftFlushBytes = 4ULL << 20;
constexpr uint64_t kTier2ReadaheadBudgetBytes = 12ULL << 20;
constexpr uint32_t kTier2ReadaheadMaxSlabs = 12u;
constexpr uint32_t kInvalidSpanId = kProxyInvalidSpanId;

inline uint64_t AlignDown4K(uint64_t v) noexcept { return IoAlignDown4K(v); }
inline uint64_t AlignUp4K(uint64_t v) noexcept { return IoAlignUp4K(v); }

struct ProxyExtRegistry {
    std::mutex mu;
    std::unordered_map<const HostIoProxy *, ProxyExtendedMeta> staged_meta;
    std::unordered_map<const HostIoProxy *, std::unique_ptr<ProxyExtSessionState>> active_state;
};

ProxyExtRegistry &GetProxyExtRegistry() {
    static auto *reg = new ProxyExtRegistry();
    return *reg;
}

ProxyExtSessionState *GetActiveExtState(const HostIoProxy *proxy) {
    auto &reg = GetProxyExtRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.active_state.find(proxy);
    return (it == reg.active_state.end()) ? nullptr : it->second.get();
}

} // namespace

void SetProxyExtendedMeta(const HostIoProxy *proxy, ProxyExtendedMeta meta) {
    if (proxy == nullptr) return;
    auto &reg = GetProxyExtRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.staged_meta[proxy] = std::move(meta);
}

void ClearProxyExtendedMeta(const HostIoProxy *proxy) {
    if (proxy == nullptr) return;
    auto &reg = GetProxyExtRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.staged_meta.erase(proxy);
    auto it = reg.active_state.find(proxy);
    if (it != reg.active_state.end()) {
        if (it->second) {
            it->second->ClearCaches();
            it->second->active = false;
        }
        reg.active_state.erase(it);
    }
}

struct HostIoProxy::UringState {
    IoUringBatchEngine eng;
    bool Ready() const noexcept { return eng.Ready(); }
    bool Init(uint32_t entries) noexcept { return eng.Init(entries); }
    void Close() noexcept { eng.Close(); }
    int ReadSync(int fd, void *buf, uint32_t len, uint64_t offset, ssize_t &got_out) noexcept {
        return eng.ReadSync(fd, buf, len, offset, got_out);
    }
};

struct HostIoProxy::PipelineState {
    HostCodecThreadPool codec_pool;

    // Lane 1 dedicated non-blocking streams (zero contention with Lane 3 s_dma_[0..1]).
    hipStream_t s_spill_d2h = nullptr;
    hipStream_t s_lane1_aux = nullptr;

    // Zero-bounce pinned I/O read slab ring (shared between Lane 1 read & Lane 3 H2D DMA).
    std::mutex io_slab_mu;
    std::condition_variable io_slab_cv;
    std::array<PinnedHostIoSlab, kPinnedIoReadSlabs> io_slabs;
    std::vector<uint32_t> free_io_slabs;

    // Pre-allocated pinned spill/unspill transfer ring (0 per-slab hipHostMalloc in hot loops).
    std::mutex xfer_mu;
    std::condition_variable xfer_cv;
    std::array<PinnedHostIoSlab, kPinnedSpillXferSlabs> xfer_slabs;
    std::vector<uint32_t> free_xfer_slabs;

    // Lane 1 -> Lane 3 queue & barrier synchronization.
    std::mutex lane3_mu;
    std::condition_variable lane3_cv;
    std::condition_variable lane3_barrier_cv;
    std::deque<Lane3Job> lane3_queue;
    uint64_t next_barrier_id = 1ULL;
    uint64_t completed_barrier_id = 0ULL;

    // Lane 3 pending async completions (owned by dma_worker_, except gds_free_events under lane3_mu).
    std::vector<uint32_t> dma_pending_io_slabs;
    std::vector<PendingUnspillBatch> dma_pending_unspills;
    std::vector<PendingGdsBatch> dma_pending_gds;
    std::vector<hipEvent_t> gds_free_events;

    // Async spill write queue (Lane 1 -> spill_worker_).
    std::mutex spill_q_mu;
    std::condition_variable spill_q_cv;
    std::condition_variable spill_done_cv;
    std::deque<SpillWriteJob> spill_queue;
    uint64_t inflight_spill_jobs = 0ULL;

    std::thread dma_worker;
    std::thread spill_worker;
    std::atomic<bool> stop_spill{false};
    std::atomic<bool> stop_lane3{false};

    PipelineState() {
        free_io_slabs.reserve(kPinnedIoReadSlabs);
        for (uint32_t i = 0u; i < kPinnedIoReadSlabs; ++i) free_io_slabs.push_back(i);
        free_xfer_slabs.reserve(kPinnedSpillXferSlabs);
        for (uint32_t i = 0u; i < kPinnedSpillXferSlabs; ++i) free_xfer_slabs.push_back(i);
    }

    // Locks each condition variable's mutex after caller mutated stop/abort flags
    // so waking threads cannot suffer a lost-wakeup race.
    void NotifyAllWaitersLocked() {
        { std::lock_guard<std::mutex> lk(io_slab_mu); }
        io_slab_cv.notify_all();
        { std::lock_guard<std::mutex> lk(xfer_mu); }
        xfer_cv.notify_all();
        { std::lock_guard<std::mutex> lk(lane3_mu); }
        lane3_cv.notify_all();
        { std::lock_guard<std::mutex> lk(spill_q_mu); }
        spill_q_cv.notify_all();
    }

    uint32_t AcquireIoSlab(const std::atomic<bool> &stop_sess,
                           const std::atomic<bool> &stop_wrk) {
        std::unique_lock<std::mutex> lk(io_slab_mu);
        io_slab_cv.wait(lk, [&]() {
            return !free_io_slabs.empty() || stop_sess.load(std::memory_order_acquire) ||
                   stop_wrk.load(std::memory_order_acquire);
        });
        if (free_io_slabs.empty() || stop_sess.load(std::memory_order_acquire) ||
            stop_wrk.load(std::memory_order_acquire)) {
            return kInvalidSpanId;
        }
        const uint32_t idx = free_io_slabs.back();
        free_io_slabs.pop_back();
        io_slabs[idx].pending_cqes.clear();
        io_slabs[idx].pending_bytes.clear();
        return idx;
    }

    void ReleaseIoSlab(uint32_t idx) {
        if (idx >= kPinnedIoReadSlabs) return;
        {
            std::lock_guard<std::mutex> lk(io_slab_mu);
            io_slabs[idx].pending_cqes.clear();
            io_slabs[idx].pending_bytes.clear();
            free_io_slabs.push_back(idx);
        }
        io_slab_cv.notify_one();
    }

    bool AcquireXferSlabs(size_t count, std::vector<uint32_t> &out,
                          const std::atomic<bool> &stop_sess,
                          const std::atomic<bool> &stop_wrk) {
        out.clear();
        if (count == 0u || count > kPinnedSpillXferSlabs) return false;
        out.reserve(count);
        std::unique_lock<std::mutex> lk(xfer_mu);
        xfer_cv.wait(lk, [&]() {
            return free_xfer_slabs.size() >= count ||
                   stop_sess.load(std::memory_order_acquire) ||
                   stop_wrk.load(std::memory_order_acquire);
        });
        if (free_xfer_slabs.size() < count || stop_sess.load(std::memory_order_acquire) ||
            stop_wrk.load(std::memory_order_acquire)) {
            return false;
        }
        for (size_t i = 0u; i < count; ++i) {
            out.push_back(free_xfer_slabs.back());
            free_xfer_slabs.pop_back();
        }
        return true;
    }

    void ReleaseXferSlabs(const std::vector<uint32_t> &slots) {
        if (slots.empty()) return;
        {
            std::lock_guard<std::mutex> lk(xfer_mu);
            for (uint32_t s : slots) {
                if (s < kPinnedSpillXferSlabs) free_xfer_slabs.push_back(s);
            }
        }
        xfer_cv.notify_all();
    }

    // Pre-allocates ALL pinned I/O slabs, spill/unspill xfer slabs, and GDS events
    // strictly BEFORE a wave kernel launches (CUDA/HIP hipHostFree synchronizes the
    // entire device context and MUST NEVER run while a persistent wave kernel is active!).
    bool EnsurePreallocatedSlabs(uint64_t min_io_bytes, uint64_t spill_slab_bytes,
                                 int32_t device_id) noexcept {
        const uint64_t io_base = (spill_slab_bytes > 0ULL)
                                     ? std::max<uint64_t>(4ULL << 20, min_io_bytes + (2ULL << 20))
                                     : std::max<uint64_t>(kMaxExtSubBatchRawBytes + (6ULL << 20),
                                                          min_io_bytes + (4ULL << 20));
        const size_t io_need = static_cast<size_t>(AlignUp4K(
            std::min<uint64_t>(kMaxStagingSlotBytes, io_base)));
        for (auto &s : io_slabs) if (!s.Ensure(io_need, device_id)) return false;
        if (spill_slab_bytes > 0ULL) {
            const size_t xfer_need = static_cast<size_t>(AlignUp4K(
                std::max<uint64_t>(64ULL << 10, std::min<uint64_t>(spill_slab_bytes, 4ULL << 20))));
            for (auto &s : xfer_slabs) if (!s.Ensure(xfer_need, device_id)) return false;
        }
        tenzza::runtime::ScopedFenceDeviceGuard dg(device_id);
        if (!dg.ok) return false;
        while (gds_free_events.size() < 16u) {
            hipEvent_t ev = nullptr;
            if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess || !ev) {
                (void)hipGetLastError(); return false;
            }
            gds_free_events.push_back(ev);
        }
        return true;
    }

    void ReleaseAllPinned(int32_t device_id) noexcept {
        tenzza::runtime::ScopedFenceDeviceGuard dg(device_id);
        if (s_spill_d2h != nullptr) {
            tenzza::runtime::SyncStreamOnDevice(device_id, s_spill_d2h);
            (void)hipStreamDestroy(s_spill_d2h);
            s_spill_d2h = nullptr;
        }
        if (s_lane1_aux != nullptr) {
            tenzza::runtime::SyncStreamOnDevice(device_id, s_lane1_aux);
            (void)hipStreamDestroy(s_lane1_aux);
            s_lane1_aux = nullptr;
        }
        for (auto &s : io_slabs) s.Release(device_id);
        for (auto &s : xfer_slabs) s.Release(device_id);
        for (hipEvent_t ev : gds_free_events) {
            if (ev != nullptr) (void)hipEventDestroy(ev);
        }
        gds_free_events.clear();
        for (auto &gb : dma_pending_gds) {
            if (gb.dma_ev != nullptr) (void)hipEventDestroy(gb.dma_ev);
        }
        dma_pending_gds.clear();
    }
};

bool HostIoProxy::ProbeIoUring() noexcept {
#ifdef TENZZA_GPUSCHED_HAS_IO_URING
    struct io_uring_params p{};
    const int fd = static_cast<int>(::syscall(SYS_io_uring_setup, 16u, &p));
    if (fd >= 0) { ::close(fd); return true; }
    return false;
#else
    return false;
#endif
}

bool HostIoProxy::ProbeGds(int32_t device_id) noexcept {
    return tenzza::storage::lakehouse::ProbeGdsCuFile(device_id);
}

HostIoProxy::HostIoProxy() = default;
HostIoProxy::~HostIoProxy() { Shutdown(); }

int32_t HostIoProxy::Init(int32_t device_id, const TenzzaGpuSchedulerConfig &cfg) {
    if (initialized_) return TENZZA_PRIM_OK;
    device_id_ = device_id;
    cfg_ = cfg;

    const uint32_t req_cap = (cfg_.sq_ring_capacity == 0u) ? kDefaultSqRingCapacity : cfg_.sq_ring_capacity;
    uint32_t cap = NextPow2U32(std::max<uint32_t>(req_cap, kDefaultSqRingCapacity));
    if (cap > kMaxSqRingCapacity) cap = kMaxSqRingCapacity;
    ring_cap_ = cap;
    ring_mask_ = cap - 1u;

    if (cfg_.max_in_flight_ios < kDefaultMaxInFlightIos) cfg_.max_in_flight_ios = kDefaultMaxInFlightIos;
    if (cfg_.max_in_flight_ios > 512u) cfg_.max_in_flight_ios = 512u;
    if (cfg_.host_spill_cap_bytes == 0ULL) cfg_.host_spill_cap_bytes = 256ULL << 20;
    if (cfg_.spill_temp_dir != nullptr && cfg_.spill_temp_dir[0] != '\0') {
        spill_dir_ = cfg_.spill_temp_dir;
    } else {
        const char *env_dir = std::getenv("TENZZA_SPILL_DIR");
        spill_dir_ = (env_dir != nullptr && env_dir[0] != '\0') ? env_dir : "/tmp";
    }

    tenzza::runtime::ScopedFenceDeviceGuard dev_guard(device_id_);
    if (!dev_guard.ok) return TENZZA_PRIM_ERR_INVALID_ARG;

    if (hipHostMalloc(&h_hdr_, sizeof(MappedRingHeader), hipHostMallocMapped) != hipSuccess || !h_hdr_ ||
        hipHostMalloc(&h_sq_, static_cast<size_t>(ring_cap_) * sizeof(GpuIoSqEntry),
                      hipHostMallocMapped) != hipSuccess || !h_sq_ ||
        hipHostMalloc(&h_cq_, static_cast<size_t>(ring_cap_) * sizeof(GpuIoCqEntry),
                      hipHostMallocMapped) != hipSuccess || !h_cq_) {
        (void)hipGetLastError();
        Shutdown();
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    std::memset(h_hdr_, 0, sizeof(MappedRingHeader));
    std::memset(h_sq_, 0, static_cast<size_t>(ring_cap_) * sizeof(GpuIoSqEntry));
    std::memset(h_cq_, 0, static_cast<size_t>(ring_cap_) * sizeof(GpuIoCqEntry));
    h_hdr_->ring_capacity = ring_cap_;
    h_hdr_->ring_mask = ring_mask_;

    if (hipHostGetDevicePointer(&d_hdr_, h_hdr_, 0u) != hipSuccess ||
        hipHostGetDevicePointer(&d_sq_, h_sq_, 0u) != hipSuccess ||
        hipHostGetDevicePointer(&d_cq_, h_cq_, 0u) != hipSuccess) {
        (void)hipGetLastError();
        Shutdown();
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    for (int i = 0; i < 2; ++i) {
        if (hipStreamCreateWithFlags(&s_dma_[i], hipStreamNonBlocking) != hipSuccess || !s_dma_[i]) {
            (void)hipGetLastError();
            Shutdown();
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    }

    pipe_ = new PipelineState();
    if (hipStreamCreateWithFlags(&pipe_->s_spill_d2h, hipStreamNonBlocking) != hipSuccess ||
        !pipe_->s_spill_d2h ||
        hipStreamCreateWithFlags(&pipe_->s_lane1_aux, hipStreamNonBlocking) != hipSuccess ||
        !pipe_->s_lane1_aux) {
        (void)hipGetLastError();
        Shutdown();
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    uring_ = new UringState();
    const uint32_t uring_depth = NextPow2U32(std::max<uint32_t>(256u, cfg_.max_in_flight_ios));
    const bool uring_ok = uring_->Init(uring_depth);
    gds_available_ = (cfg_.prefer_o_direct != 0u) && ProbeGds(device_id_);
    transport_kind_ = gds_available_ ? TENZZA_GPUSCHED_TRANSPORT_GDS
                                     : (uring_ok ? TENZZA_GPUSCHED_TRANSPORT_IO_URING
                                                 : TENZZA_GPUSCHED_TRANSPORT_PREAD);

    stop_worker_.store(false, std::memory_order_release);
    session_active_ = false;
    session_stop_req_.store(false, std::memory_order_release);
    session_quiesced_ = true;
    initialized_ = true;

    pipe_->dma_worker = std::thread(&HostIoProxy::DmaWorkerLoop, this);
    pipe_->spill_worker = std::thread(&HostIoProxy::SpillWorkerLoop, this);
    worker_ = std::thread(&HostIoProxy::WorkerLoop, this);
    return TENZZA_PRIM_OK;
}

void HostIoProxy::Shutdown() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        session_stop_req_.store(true, std::memory_order_release);
        stop_worker_.store(true, std::memory_order_release);
        if (h_hdr_ != nullptr) {
            __atomic_store_n(&h_hdr_->host_shutdown, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&h_hdr_->host_abort_flag, 1u, __ATOMIC_RELEASE);
        }
    }
    cv_.notify_all();
    if (pipe_ != nullptr) pipe_->NotifyAllWaitersLocked();

    // Sequential per-lane teardown: worker_ drains spill_worker & dma_worker barriers
    // while downstream lanes remain alive, eliminating active-session Shutdown() deadlocks.
    if (worker_.joinable()) worker_.join();
    if (pipe_ != nullptr) {
        {
            std::lock_guard<std::mutex> lk(pipe_->spill_q_mu);
            pipe_->stop_spill.store(true, std::memory_order_release);
        }
        pipe_->spill_q_cv.notify_all();
        if (pipe_->spill_worker.joinable()) pipe_->spill_worker.join();
        {
            std::lock_guard<std::mutex> lk(pipe_->lane3_mu);
            pipe_->stop_lane3.store(true, std::memory_order_release);
        }
        pipe_->lane3_cv.notify_all();
        if (pipe_->dma_worker.joinable()) pipe_->dma_worker.join();
        pipe_->codec_pool.Shutdown();
    }

    ClearProxyExtendedMeta(this);
    ClearSessionCaches();
    ReleaseAllSpillRecords();

    tenzza::runtime::ScopedFenceDeviceGuard dev_guard(device_id_);
    for (int i = 0; i < 2; ++i) {
        if (s_dma_[i] != nullptr) tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_[i]);
    }
    ReleaseStagingPool();
    if (pipe_ != nullptr) {
        pipe_->ReleaseAllPinned(device_id_);
        delete pipe_;
        pipe_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (s_dma_[i] != nullptr) {
            (void)hipStreamDestroy(s_dma_[i]);
            s_dma_[i] = nullptr;
        }
    }
    if (uring_ != nullptr) { uring_->Close(); delete uring_; uring_ = nullptr; }
    if (h_cq_ != nullptr) { (void)hipHostFree(h_cq_); h_cq_ = nullptr; d_cq_ = nullptr; }
    if (h_sq_ != nullptr) { (void)hipHostFree(h_sq_); h_sq_ = nullptr; d_sq_ = nullptr; }
    if (h_hdr_ != nullptr) { (void)hipHostFree(h_hdr_); h_hdr_ = nullptr; d_hdr_ = nullptr; }
    initialized_ = false;
}

int32_t HostIoProxy::EnsureStagingPool(uint64_t min_slot_bytes) {
    const uint64_t need_bytes = AlignUp4K(
        std::max<uint64_t>(kDefaultStagingSlotBytes, min_slot_bytes + 65536ULL));
    if (need_bytes > kMaxStagingSlotBytes) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    if (staging_base_ != nullptr && staging_slot_bytes_ >= need_bytes) return TENZZA_PRIM_OK;

    ReleaseStagingPool();
    tenzza::runtime::ScopedFenceDeviceGuard dev_guard(device_id_);
    if (!dev_guard.ok) return TENZZA_PRIM_ERR_INVALID_ARG;

    uint32_t count = std::max<uint32_t>(kMinStagingSlots,
                                        std::min<uint32_t>(cfg_.max_in_flight_ios, kMaxStagingSlots));
    while (count > kMinStagingSlots && static_cast<uint64_t>(count) * need_bytes > (64ULL << 20)) {
        count /= 2u;
    }
    while (count >= 2u) {
        const size_t total = static_cast<size_t>(count) * static_cast<size_t>(need_bytes) + kAlign4K;
        if (hipHostMalloc(&staging_base_, total, hipHostMallocDefault) == hipSuccess && staging_base_) {
            break;
        }
        (void)hipGetLastError();
        staging_base_ = nullptr;
        count /= 2u;
    }
    if (staging_base_ == nullptr) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    const uintptr_t aligned_addr =
        (reinterpret_cast<uintptr_t>(staging_base_) + (kAlign4K - 1u)) &
        ~(static_cast<uintptr_t>(kAlign4K - 1u));
    uint8_t *aligned_base = reinterpret_cast<uint8_t *>(aligned_addr);

    staging_slot_bytes_ = need_bytes;
    staging_slot_count_ = count;
    staging_slots_.resize(count);
    free_staging_.clear();
    dma_pending_.clear();

    for (uint32_t i = 0u; i < count; ++i) {
        staging_slots_[i].base = aligned_base + static_cast<uint64_t>(i) * need_bytes;
        staging_slots_[i].dma_ev = nullptr;
        if (hipEventCreateWithFlags(&staging_slots_[i].dma_ev, hipEventDisableTiming) != hipSuccess ||
            staging_slots_[i].dma_ev == nullptr) {
            (void)hipGetLastError();
            ReleaseStagingPool();
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        free_staging_.push_back(i);
    }
    return TENZZA_PRIM_OK;
}

void HostIoProxy::ReleaseStagingPool() {
    for (auto &slot : staging_slots_) {
        if (slot.dma_ev != nullptr) { (void)hipEventDestroy(slot.dma_ev); slot.dma_ev = nullptr; }
    }
    staging_slots_.clear();
    free_staging_.clear();
    dma_pending_.clear();
    if (staging_base_ != nullptr) { (void)hipHostFree(staging_base_); staging_base_ = nullptr; }
    staging_slot_bytes_ = 0ULL;
    staging_slot_count_ = 0u;
}

void HostIoProxy::ClearSessionCaches() {
    for (const auto &kv : buffered_fds_) {
        if (kv.second >= 0) ::close(kv.second);
    }
    buffered_fds_.clear();
    for_bp_hdr_cache_.clear();
    seen_spill_ids_.clear();
    next_spill_id_ = 1ULL;
}

void HostIoProxy::ReleaseAllSpillRecords() {
    seen_spill_ids_.clear();
    if (ProxyExtSessionState *ext = GetActiveExtState(this)) ext->CloseSpillFile();
}

int32_t HostIoProxy::BeginQuerySession(const ProxySessionMeta &meta) {
    if (!initialized_) return TENZZA_PRIM_ERR_INVALID_ARG;
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return session_quiesced_; });
    }
    const int32_t st_rc = EnsureStagingPool(meta.min_staging_slot_bytes);
    if (st_rc != TENZZA_PRIM_OK) return st_rc;
    if (pipe_ == nullptr ||
        !pipe_->EnsurePreallocatedSlabs(meta.min_staging_slot_bytes, meta.spill_slab_bytes,
                                        device_id_)) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return session_quiesced_; });

        ClearSessionCaches();
        ReleaseAllSpillRecords();
        {
            auto &reg = GetProxyExtRegistry();
            std::lock_guard<std::mutex> rlk(reg.mu);
            auto &st_ptr = reg.active_state[this];
            if (!st_ptr) st_ptr = std::make_unique<ProxyExtSessionState>();
            st_ptr->ClearCaches();
            auto it = reg.staged_meta.find(this);
            if (it != reg.staged_meta.end()) {
                st_ptr->meta = std::move(it->second);
                st_ptr->active = true;
                reg.staged_meta.erase(it);
            } else {
                st_ptr->meta = ProxyExtendedMeta{};
                st_ptr->active = false;
            }
        }

        session_meta_ = meta;
        sq_head_local_ = 0u;
        cq_tail_local_ = 0u;
        session_coalesced_ios_.store(0ULL, std::memory_order_relaxed);
        session_spill_bytes_.store(0ULL, std::memory_order_relaxed);
        session_unspill_bytes_.store(0ULL, std::memory_order_relaxed);
        session_io_errors_.store(0u, std::memory_order_relaxed);
        session_last_errno_.store(0, std::memory_order_relaxed);
        session_aborted_.store(false, std::memory_order_relaxed);

        std::memset(h_sq_, 0, static_cast<size_t>(ring_cap_) * sizeof(GpuIoSqEntry));
        std::memset(h_cq_, 0, static_cast<size_t>(ring_cap_) * sizeof(GpuIoCqEntry));
        h_hdr_->sq_tail = 0u;
        h_hdr_->sq_head = 0u;
        h_hdr_->cq_tail = 0u;
        h_hdr_->host_abort_flag = 0u;
        h_hdr_->last_host_errno = 0;
        h_hdr_->ring_capacity = ring_cap_;
        h_hdr_->ring_mask = ring_mask_;
        h_hdr_->host_coalesced_ios = 0ULL;
        h_hdr_->host_spill_bytes = 0ULL;
        h_hdr_->host_unspill_bytes = 0ULL;
        h_hdr_->host_io_errors = 0u;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);

        session_stop_req_.store(false, std::memory_order_release);
        session_active_ = true;
        session_quiesced_ = false;
    }
    cv_.notify_all();
    return TENZZA_PRIM_OK;
}

ProxySessionSummary HostIoProxy::EndQuerySession() {
    ProxySessionSummary summary{};
    if (!initialized_) return summary;
    {
        std::lock_guard<std::mutex> lk(mu_);
        session_stop_req_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    if (pipe_ != nullptr) pipe_->NotifyAllWaitersLocked();
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return session_quiesced_; });
        summary.coalesced_ios = session_coalesced_ios_.load(std::memory_order_acquire);
        summary.spill_bytes = session_spill_bytes_.load(std::memory_order_acquire);
        summary.unspill_bytes = session_unspill_bytes_.load(std::memory_order_acquire);
        summary.io_error_count = session_io_errors_.load(std::memory_order_acquire);
        summary.last_host_errno = session_last_errno_.load(std::memory_order_acquire);
        summary.aborted = session_aborted_.load(std::memory_order_acquire);
    }
    ClearProxyExtendedMeta(this);
    ClearSessionCaches();
    ReleaseAllSpillRecords();
    return summary;
}

void HostIoProxy::SignalAbort(int32_t err_code) noexcept {
    if (h_hdr_ == nullptr) return;
    int32_t expected = 0;
    (void)__atomic_compare_exchange_n(&h_hdr_->last_host_errno, &expected, err_code, false,
                                      __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    __atomic_store_n(&h_hdr_->host_abort_flag, 1u, __ATOMIC_RELEASE);
}

int HostIoProxy::GetBufferedFd(int fd) {
    if (fd < 0) return -1;
    auto it = buffered_fds_.find(fd);
    if (it != buffered_fds_.end()) return it->second;
    const int fl = ::fcntl(fd, F_GETFL);
    if (fl < 0) return -1;
#ifdef O_DIRECT
    if ((fl & O_DIRECT) == 0) return -1;
#else
    return -1;
#endif
    char proc_path[64];
    std::snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", fd);
    const int bfd = ::open(proc_path, O_RDONLY);
    if (bfd >= 0) buffered_fds_[fd] = bfd;
    return bfd;
}

bool HostIoProxy::ExecuteReadSpan(int fd, uint64_t file_off, uint64_t byte_len,
                                  uint8_t *dst_aligned, uint64_t dst_cap,
                                  uint64_t &prefix_out, int &err_out) {
    prefix_out = 0ULL;
    err_out = 0;
    if (fd < 0) { err_out = EBADF; return false; }
    if (byte_len == 0ULL) return true;
    if (!IsValidIoRange(file_off, byte_len)) { err_out = EINVAL; return false; }
    const uint64_t aligned_off = AlignDown4K(file_off);
    const uint64_t prefix = file_off - aligned_off;
    const uint64_t aligned_len = AlignUp4K(prefix + byte_len);
    if (aligned_len > dst_cap) { err_out = ENOBUFS; return false; }

    auto read_once = [&](int target_fd, uint64_t off, uint64_t len, uint8_t *buf, ssize_t &got) -> int {
        if (uring_ != nullptr && uring_->Ready() && len <= 0x7FFFF000ULL) {
            return uring_->ReadSync(target_fd, buf, static_cast<uint32_t>(len), off, got);
        }
        ssize_t n = 0;
        do {
            n = ::pread(target_fd, buf, static_cast<size_t>(len), static_cast<off_t>(off));
        } while (n < 0 && errno == EINTR);
        if (n < 0) return errno;
        got = n;
        return 0;
    };

    int active_fd = fd;
    uint64_t cur_off = aligned_off, cur_len = aligned_len, target_min = prefix + byte_len, filled = 0ULL;
    bool switched_buffered = false;
    while (filled < target_min) {
        ssize_t got = 0;
        const int rc = read_once(active_fd, cur_off + filled, cur_len - filled, dst_aligned + filled, got);
        if (rc == 0) {
            if (got <= 0) { err_out = EIO; return false; }
            filled += static_cast<uint64_t>(got);
            continue;
        }
        if (rc == EINVAL && !switched_buffered) {
            const int bfd = GetBufferedFd(fd);
            if (bfd >= 0) {
                active_fd = bfd;
                cur_off = file_off;
                cur_len = byte_len;
                target_min = byte_len;
                filled = 0ULL;
                switched_buffered = true;
                continue;
            }
        }
        err_out = rc;
        return false;
    }
    prefix_out = switched_buffered ? 0ULL : prefix;
    return true;
}

bool HostIoProxy::ReadForBpHeaderCached(int fd, uint64_t chunk_off, uint8_t out_hdr[24], int &err_out) {
    const ForBpHdrKey key{fd, chunk_off};
    auto it = for_bp_hdr_cache_.find(key);
    if (it != for_bp_hdr_cache_.end()) { std::memcpy(out_hdr, it->second.data(), 24u); return true; }
    alignas(4096) uint8_t tmp_page[8192];
    uint64_t prefix = 0ULL;
    if (!ExecuteReadSpan(fd, chunk_off, 24ULL, tmp_page, sizeof(tmp_page), prefix, err_out)) return false;
    std::array<uint8_t, 24> cached{};
    std::memcpy(cached.data(), tmp_page + prefix, 24u);
    for_bp_hdr_cache_[key] = cached;
    std::memcpy(out_hdr, cached.data(), 24u);
    return true;
}

void HostIoProxy::EmitCqe(uint32_t opcode, uint32_t item_id, uint32_t slot_idx, uint32_t col_idx,
                          uint32_t status, int32_t err_code, uint64_t bytes_done) {
    std::lock_guard<std::mutex> lk(cq_mu_);
    const uint32_t cpos = cq_tail_local_ & ring_mask_;
    const auto wait_start = std::chrono::steady_clock::now();
    while (__atomic_load_n(&h_cq_[cpos].status, __ATOMIC_ACQUIRE) != CQ_STATUS_PENDING) {
        if (session_stop_req_.load(std::memory_order_acquire) ||
            stop_worker_.load(std::memory_order_acquire)) {
            return;
        }
        if (session_meta_.cancel_token_handle != 0ULL &&
            tenzza::runtime::IsCancelTokenTriggered(session_meta_.cancel_token_handle)) {
            HandleAbort(TENZZA_PRIM_ERR_CANCELLED);
            return;
        }
        if (std::chrono::steady_clock::now() - wait_start > std::chrono::seconds(5)) {
            HandleAbort(ETIMEDOUT);
            return;
        }
        std::this_thread::yield();
    }
    h_cq_[cpos].opcode = opcode;
    h_cq_[cpos].item_id = item_id;
    h_cq_[cpos].slot_idx = slot_idx;
    h_cq_[cpos].col_idx = col_idx;
    h_cq_[cpos].err_code = err_code;
    h_cq_[cpos].bytes_done = bytes_done;
    __atomic_store_n(&h_cq_[cpos].status, status, __ATOMIC_RELEASE);
    ++cq_tail_local_;
    __atomic_store_n(&h_hdr_->cq_tail, cq_tail_local_, __ATOMIC_RELEASE);
}

void HostIoProxy::HandleAbort(int32_t err_code) {
    bool expected_abort = false;
    if (session_aborted_.compare_exchange_strong(expected_abort, true, std::memory_order_acq_rel)) {
        session_last_errno_.store(err_code, std::memory_order_release);
    }
    if (err_code != TENZZA_PRIM_ERR_CANCELLED) {
        const uint32_t errs = session_io_errors_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        __atomic_store_n(&h_hdr_->host_io_errors, errs, __ATOMIC_RELEASE);
    }
    SignalAbort(err_code);
}

void HostIoProxy::WaitForSpillWrites() {
    if (pipe_ == nullptr) return;
    std::unique_lock<std::mutex> lk(pipe_->spill_q_mu);
    pipe_->spill_done_cv.wait(lk, [this]() {
        return pipe_->inflight_spill_jobs == 0ULL && pipe_->spill_queue.empty();
    });
}

void HostIoProxy::WaitForLane3Barrier() {
    if (pipe_ == nullptr) return;
    uint64_t bid = 0ULL;
    {
        std::lock_guard<std::mutex> lk(pipe_->lane3_mu);
        bid = pipe_->next_barrier_id++;
        Lane3Job bj{};
        bj.kind = Lane3JobKind::kBarrier;
        bj.barrier_id = bid;
        pipe_->lane3_queue.push_back(std::move(bj));
    }
    pipe_->lane3_cv.notify_one();
    std::unique_lock<std::mutex> lk(pipe_->lane3_mu);
    pipe_->lane3_barrier_cv.wait(lk, [this, bid]() { return pipe_->completed_barrier_id >= bid; });
}

// ============================================================================
// Lane 3: Dual Async DMA Streams (s_dma_[0..1]), Parallel Assembly & CQE Emit
// ============================================================================

void HostIoProxy::PollCompletedDmasLane3() {
    auto emit_vec = [&](const std::vector<GpuIoSqEntry> &sqes, const std::vector<uint64_t> &bytes,
                        bool ok, int32_t err) {
        for (size_t i = 0u; i < sqes.size(); ++i) {
            const auto &e = sqes[i];
            EmitCqe(e.opcode, e.item_id, e.slot_idx, e.col_idx, ok ? CQ_STATUS_OK : CQ_STATUS_ERROR,
                    ok ? 0 : err, ok ? bytes[i] : 0ULL);
        }
    };

    // Out-of-order polling across both s_dma_[0..1] prevents head-of-line blocking!
    for (size_t idx = 0u; idx < dma_pending_.size();) {
        const uint32_t sidx = dma_pending_[idx];
        const hipError_t q = hipEventQuery(staging_slots_[sidx].dma_ev);
        if (q == hipErrorNotReady) { ClearHipNotReadyLastError(); ++idx; continue; }
        const bool ok = (q == hipSuccess);
        if (!ok) { (void)hipGetLastError(); HandleAbort(EIO); }
        auto &slot = staging_slots_[sidx];
        emit_vec(slot.pending_cqes, slot.pending_bytes, ok, EIO);
        slot.pending_cqes.clear();
        slot.pending_bytes.clear();
        free_staging_.push_back(sidx);
        dma_pending_.erase(dma_pending_.begin() + static_cast<ptrdiff_t>(idx));
    }

    for (size_t idx = 0u; idx < pipe_->dma_pending_io_slabs.size();) {
        const uint32_t io_idx = pipe_->dma_pending_io_slabs[idx];
        auto &slab = pipe_->io_slabs[io_idx];
        const hipError_t q = hipEventQuery(slab.dma_ev);
        if (q == hipErrorNotReady) { ClearHipNotReadyLastError(); ++idx; continue; }
        const bool ok = (q == hipSuccess);
        if (!ok) { (void)hipGetLastError(); HandleAbort(EIO); }
        emit_vec(slab.pending_cqes, slab.pending_bytes, ok, EIO);
        pipe_->ReleaseIoSlab(io_idx);
        pipe_->dma_pending_io_slabs.erase(pipe_->dma_pending_io_slabs.begin() + static_cast<ptrdiff_t>(idx));
    }

    for (size_t idx = 0u; idx < pipe_->dma_pending_unspills.size();) {
        auto &ub = pipe_->dma_pending_unspills[idx];
        const hipError_t q = hipEventQuery(ub.dma_ev);
        if (q == hipErrorNotReady) { ClearHipNotReadyLastError(); ++idx; continue; }
        const bool ok = (q == hipSuccess);
        if (ok) {
            uint64_t b = 0ULL;
            for (uint64_t v : ub.raw_bytes) b += v;
            const uint64_t tot = session_unspill_bytes_.fetch_add(b, std::memory_order_acq_rel) + b;
            __atomic_store_n(&h_hdr_->host_unspill_bytes, tot, __ATOMIC_RELEASE);
        } else {
            (void)hipGetLastError();
            HandleAbort(EIO);
        }
        emit_vec(ub.sqes, ub.raw_bytes, ok, EIO);
        pipe_->ReleaseXferSlabs(ub.xfer_slots);
        pipe_->dma_pending_unspills.erase(pipe_->dma_pending_unspills.begin() + static_cast<ptrdiff_t>(idx));
    }

    for (size_t idx = 0u; idx < pipe_->dma_pending_gds.size();) {
        auto &gb = pipe_->dma_pending_gds[idx];
        const hipError_t q = hipEventQuery(gb.dma_ev);
        if (q == hipErrorNotReady) { ClearHipNotReadyLastError(); ++idx; continue; }
        const bool ok = (q == hipSuccess);
        if (!ok) { (void)hipGetLastError(); HandleAbort(EIO); }
        emit_vec(gb.sqes, gb.bytes, ok, EIO);
        {
            std::lock_guard<std::mutex> glk(pipe_->lane3_mu);
            pipe_->gds_free_events.push_back(gb.dma_ev);
        }
        pipe_->dma_pending_gds.erase(pipe_->dma_pending_gds.begin() + static_cast<ptrdiff_t>(idx));
    }
}

void HostIoProxy::DrainAllDmasLane3() {
    for (int i = 0; i < 2; ++i) {
        if (s_dma_[i] != nullptr) tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_[i]);
    }
    if (pipe_->s_lane1_aux != nullptr) tenzza::runtime::SyncStreamOnDevice(device_id_, pipe_->s_lane1_aux);
    for (uint32_t sidx : dma_pending_) {
        staging_slots_[sidx].pending_cqes.clear();
        staging_slots_[sidx].pending_bytes.clear();
        free_staging_.push_back(sidx);
    }
    dma_pending_.clear();
    for (uint32_t io_idx : pipe_->dma_pending_io_slabs) pipe_->ReleaseIoSlab(io_idx);
    pipe_->dma_pending_io_slabs.clear();
    for (auto &ub : pipe_->dma_pending_unspills) pipe_->ReleaseXferSlabs(ub.xfer_slots);
    pipe_->dma_pending_unspills.clear();
    {
        std::lock_guard<std::mutex> glk(pipe_->lane3_mu);
        for (auto &gb : pipe_->dma_pending_gds) pipe_->gds_free_events.push_back(gb.dma_ev);
    }
    pipe_->dma_pending_gds.clear();
}

void HostIoProxy::DmaWorkerLoop() {
    (void)hipSetDevice(device_id_);

    auto acquire_staging = [&]() -> uint32_t {
        while (free_staging_.empty()) {
            PollCompletedDmasLane3();
            if (session_stop_req_.load(std::memory_order_acquire) ||
                pipe_->stop_lane3.load(std::memory_order_acquire)) {
                return kInvalidSpanId;
            }
            if (free_staging_.empty()) std::this_thread::yield();
        }
        const uint32_t sidx = free_staging_.back();
        free_staging_.pop_back();
        staging_slots_[sidx].pending_cqes.clear();
        staging_slots_[sidx].pending_bytes.clear();
        return sidx;
    };

    auto has_pending_dmas = [&]() -> bool {
        return !dma_pending_.empty() || !pipe_->dma_pending_io_slabs.empty() ||
               !pipe_->dma_pending_unspills.empty() || !pipe_->dma_pending_gds.empty();
    };

    auto emit_err_sqes = [&](const std::vector<GpuIoSqEntry> &sqes, int32_t err) {
        const int32_t code = (err != 0) ? err : EIO;
        for (const auto &e : sqes) {
            EmitCqe(e.opcode, e.item_id, e.slot_idx, e.col_idx, CQ_STATUS_ERROR, code, 0ULL);
        }
    };

    for (;;) {
        PollCompletedDmasLane3();

        Lane3Job job{};
        bool got_job = false;
        {
            std::unique_lock<std::mutex> lk(pipe_->lane3_mu);
            if (pipe_->lane3_queue.empty()) {
                if (pipe_->stop_lane3.load(std::memory_order_acquire)) break;
                if (has_pending_dmas()) {
                    pipe_->lane3_cv.wait_for(lk, std::chrono::microseconds(25), [&]() {
                        return !pipe_->lane3_queue.empty() ||
                               pipe_->stop_lane3.load(std::memory_order_acquire);
                    });
                } else {
                    pipe_->lane3_cv.wait(lk, [&]() {
                        return !pipe_->lane3_queue.empty() ||
                               pipe_->stop_lane3.load(std::memory_order_acquire);
                    });
                }
            }
            if (!pipe_->lane3_queue.empty()) {
                job = std::move(pipe_->lane3_queue.front());
                pipe_->lane3_queue.pop_front();
                got_job = true;
            }
        }
        if (!got_job) continue;

        if (job.kind == Lane3JobKind::kBarrier) {
            DrainAllDmasLane3();
            {
                std::lock_guard<std::mutex> lk(pipe_->lane3_mu);
                pipe_->completed_barrier_id = job.barrier_id;
            }
            pipe_->lane3_barrier_cv.notify_all();
            continue;
        }

        const bool aborted = session_aborted_.load(std::memory_order_acquire) ||
                             session_stop_req_.load(std::memory_order_acquire);
        const int32_t abort_err = session_last_errno_.load(std::memory_order_acquire);

        if (job.kind == Lane3JobKind::kGdsDone) {
            if (aborted) {
                emit_err_sqes(job.gds_sqes, abort_err);
                std::lock_guard<std::mutex> glk(pipe_->lane3_mu);
                pipe_->gds_free_events.push_back(job.gds_ev);
                continue;
            }
            pipe_->dma_pending_gds.push_back(
                PendingGdsBatch{job.gds_ev, std::move(job.gds_sqes), std::move(job.gds_bytes)});
            PollCompletedDmasLane3();
            continue;
        }

        if (job.kind == Lane3JobKind::kUnspill) {
            if (aborted) {
                emit_err_sqes(job.unspill_sqes, abort_err);
                pipe_->ReleaseXferSlabs(job.unspill_xfer_slots);
                continue;
            }
            hipStream_t st = s_dma_[dma_stream_rr_++ & 1u];
            bool ok = true;
            for (size_t i = 0u; i < job.unspill_sqes.size(); ++i) {
                if (hipMemcpyAsync(reinterpret_cast<void *>(job.unspill_sqes[i].dst_gpu_ptr),
                                   pipe_->xfer_slabs[job.unspill_xfer_slots[i]].aligned,
                                   static_cast<size_t>(job.unspill_raw_bytes[i]),
                                   hipMemcpyHostToDevice, st) != hipSuccess) {
                    (void)hipGetLastError();
                    ok = false;
                    break;
                }
            }
            hipEvent_t ev = pipe_->xfer_slabs[job.unspill_xfer_slots.back()].dma_ev;
            if (ok && hipEventRecord(ev, st) != hipSuccess) { (void)hipGetLastError(); ok = false; }
            if (!ok) {
                tenzza::runtime::SyncStreamOnDevice(device_id_, st);
                HandleAbort(EIO);
                emit_err_sqes(job.unspill_sqes, EIO);
                pipe_->ReleaseXferSlabs(job.unspill_xfer_slots);
            } else {
                pipe_->dma_pending_unspills.push_back(PendingUnspillBatch{
                    ev, std::move(job.unspill_sqes), std::move(job.unspill_xfer_slots),
                    std::move(job.unspill_raw_bytes)});
            }
            PollCompletedDmasLane3();
            continue;
        }

        if (job.kind == Lane3JobKind::kLegacyRead) {
            const uint32_t io_idx = job.io_slab_idx;
            auto &io_slab = pipe_->io_slabs[io_idx];
            if (aborted) {
                emit_err_sqes(job.legacy_sqes, abort_err);
                pipe_->ReleaseIoSlab(io_idx);
                continue;
            }
            const uint32_t sidx = acquire_staging();
            if (sidx == kInvalidSpanId) { pipe_->ReleaseIoSlab(io_idx); continue; }
            auto &slot = staging_slots_[sidx];
            hipStream_t st = s_dma_[dma_stream_rr_++ & 1u];
            uint64_t aux_cursor = 0ULL;
            bool ok = true;
            int fail_err = 0;

            for (size_t i = 0u; ok && i < job.legacy_sqes.size(); ++i) {
                const auto &sqe = job.legacy_sqes[i];
                const uint8_t *src_data =
                    io_slab.aligned + job.legacy_data_prefix + (sqe.file_offset - job.legacy_run_start);
                const uint64_t dst_addr = sqe.dst_gpu_ptr;
                uint64_t hdr_prefix_bytes = 0ULL;
                uint64_t total_xfer = sqe.byte_length;

                if (job.legacy_has_hdr[i] != 0u) {
                    if (aux_cursor + 24ULL > staging_slot_bytes_) { ok = false; fail_err = ENOBUFS; break; }
                    uint8_t *hdst = slot.base + aux_cursor;
                    std::memcpy(hdst, job.legacy_hdrs[i].data(), 24u);
                    aux_cursor = AlignUpBytes(aux_cursor + 24ULL, 16ULL);
                    if (hipMemcpyAsync(reinterpret_cast<void *>(dst_addr), hdst, 24u,
                                       hipMemcpyHostToDevice, st) != hipSuccess) {
                        (void)hipGetLastError(); ok = false; fail_err = EIO; break;
                    }
                    hdr_prefix_bytes = 24ULL;
                    total_xfer += 24ULL;
                }
                if (sqe.byte_length > 0ULL &&
                    hipMemcpyAsync(reinterpret_cast<void *>(dst_addr + hdr_prefix_bytes), src_data,
                                   static_cast<size_t>(sqe.byte_length), hipMemcpyHostToDevice, st) != hipSuccess) {
                    (void)hipGetLastError(); ok = false; fail_err = EIO; break;
                }
                if (!job.legacy_val_bufs[i].empty()) {
                    const size_t vlen = job.legacy_val_bufs[i].size();
                    if (aux_cursor + vlen > staging_slot_bytes_) { ok = false; fail_err = ENOBUFS; break; }
                    uint8_t *vdst = slot.base + aux_cursor;
                    std::memcpy(vdst, job.legacy_val_bufs[i].data(), vlen);
                    aux_cursor = AlignUpBytes(aux_cursor + vlen, 16ULL);
                    const uint64_t dst_val_off = AlignUpBytes(hdr_prefix_bytes + sqe.byte_length, 8ULL);
                    if (hipMemcpyAsync(reinterpret_cast<void *>(dst_addr + dst_val_off), vdst, vlen,
                                       hipMemcpyHostToDevice, st) != hipSuccess) {
                        (void)hipGetLastError(); ok = false; fail_err = EIO; break;
                    }
                    total_xfer += vlen;
                }
                io_slab.pending_cqes.push_back(sqe);
                io_slab.pending_bytes.push_back(total_xfer);
            }
            if (ok && (hipEventRecord(slot.dma_ev, st) != hipSuccess ||
                       hipEventRecord(io_slab.dma_ev, st) != hipSuccess)) {
                (void)hipGetLastError(); ok = false; fail_err = EIO;
            }
            if (!ok) {
                tenzza::runtime::SyncStreamOnDevice(device_id_, st);
                HandleAbort(fail_err != 0 ? fail_err : EIO);
                emit_err_sqes(job.legacy_sqes, fail_err);
                free_staging_.push_back(sidx);
                pipe_->ReleaseIoSlab(io_idx);
            } else {
                dma_pending_.push_back(sidx);
                pipe_->dma_pending_io_slabs.push_back(io_idx);
            }
            PollCompletedDmasLane3();
            continue;
        }

        // kExtRead: Zero-Bounce Direct DMA + Lane-2 Parallel Assembly on s_dma_[0..1]
        const uint32_t io_idx = job.io_slab_idx;
        PinnedHostIoSlab *io_slab = (io_idx != kInvalidSpanId) ? &pipe_->io_slabs[io_idx] : nullptr;
        if (aborted) {
            for (const auto &pl : job.ext_plans) {
                EmitCqe(pl.sqe.opcode, pl.sqe.item_id, pl.sqe.slot_idx, pl.sqe.col_idx,
                        CQ_STATUS_ERROR, abort_err != 0 ? abort_err : EIO, 0ULL);
            }
            if (io_idx != kInvalidSpanId) pipe_->ReleaseIoSlab(io_idx);
            continue;
        }

        const uint8_t *io_base = (io_slab != nullptr)
                                     ? io_slab->aligned
                                     : (job.bounce_fallback ? job.bounce_fallback->ptr : nullptr);
        auto span_ptr = [&](uint32_t sid) -> const uint8_t * {
            const auto &loc = job.p2_res[sid];
            return io_base + job.p2_merged[loc.merged_idx].buf_off + loc.offset_in_merged;
        };

        const size_t n_items = job.ext_plans.size();
        std::vector<size_t> zb_indices, staged_indices;
        zb_indices.reserve(n_items);
        staged_indices.reserve(n_items);
        for (size_t i = 0u; i < n_items; ++i) {
            const auto &pl = job.ext_plans[i];
            const auto &cm = pl.cm;
            if (cm.validity_mode == TZDB_VAL_ALL_NULL) {
                zb_indices.push_back(i);
            } else if (pl.eff_layout == TZDB_SP_LAYOUT_WHOLE_RG &&
                       cm.outer_codec == TENZZA_CODEC_NONE && io_slab != nullptr) {
                const uint8_t *raw_src = (pl.span0 != kInvalidSpanId) ? span_ptr(pl.span0) : nullptr;
                const uint32_t eff_len = (cm.uncompressed_bytes > 0u) ? cm.uncompressed_bytes
                                                                      : cm.compressed_bytes;
                if (raw_src != nullptr && cm.compressed_bytes >= eff_len &&
                    !InnerCodecNeedsHostMutation(cm.inner_codec, raw_src, eff_len)) {
                    zb_indices.push_back(i);
                } else {
                    staged_indices.push_back(i);
                }
            } else {
                staged_indices.push_back(i);
            }
        }

        bool run_ok = true;
        int fail_err = 0;
        bool io_slab_owned_by_dma = false;
        size_t staged_done_cnt = 0u;
        std::vector<uint8_t> zb_emitted(zb_indices.size(), 0u);

        // Step A: Parallel Lane-2 assembly into disjoint pinned staging slices -> async H2D.
        const auto &zapi = GetDynZstdApi();
        const bool zstd_cpu_ok = (zapi.decompress != nullptr && zapi.is_error != nullptr);
        while (run_ok && staged_done_cnt < staged_indices.size()) {
            const uint32_t sidx = acquire_staging();
            if (sidx == kInvalidSpanId) { run_ok = false; fail_err = ECANCELED; break; }
            auto &slot = staging_slots_[sidx];
            hipStream_t st = s_dma_[dma_stream_rr_++ & 1u];

            std::vector<uint64_t> item_offs, item_caps;
            size_t chunk_end = staged_done_cnt;
            uint64_t cursor = 0ULL;
            bool all_cpu_parallel = true;
            while (chunk_end < staged_indices.size()) {
                const auto &pl = job.ext_plans[staged_indices[chunk_end]];
                const uint64_t need = AlignUpBytes(pl.slot_cap, 16ULL);
                if (chunk_end > staged_done_cnt &&
                    (cursor + need > staging_slot_bytes_ || cursor >= kStagingSoftFlushBytes)) {
                    break;
                }
                if (need > staging_slot_bytes_) { run_ok = false; fail_err = ENOBUFS; break; }
                if (pl.cm.outer_codec == TENZZA_CODEC_ZSTD && !zstd_cpu_ok) all_cpu_parallel = false;
                item_offs.push_back(cursor);
                item_caps.push_back(pl.slot_cap);
                cursor += need;
                ++chunk_end;
            }
            const size_t chunk_cnt = chunk_end - staged_done_cnt;
            if (!run_ok || chunk_cnt == 0u) { free_staging_.push_back(sidx); break; }

            std::vector<uint64_t> assembled_sizes(chunk_cnt, 0ULL);
            if (all_cpu_parallel && chunk_cnt >= 2u) {
                std::atomic<int> par_err{0};
                pipe_->codec_pool.ParallelFor(chunk_cnt, [&](size_t j) {
                    if (par_err.load(std::memory_order_relaxed) != 0) return;
                    const auto &pl = job.ext_plans[staged_indices[staged_done_cnt + j]];
                    int lerr = 0; uint64_t ab = 0ULL;
                    if (!AssembleExtSqeItem(pl, span_ptr, slot.base + item_offs[j], item_caps[j],
                                            st, nullptr, ab, lerr)) {
                        int exp = 0;
                        (void)par_err.compare_exchange_strong(exp, lerr != 0 ? lerr : EIO,
                                                              std::memory_order_acq_rel);
                    } else {
                        assembled_sizes[j] = ab;
                    }
                });
                const int pe = par_err.load(std::memory_order_acquire);
                if (pe != 0) { run_ok = false; fail_err = pe; }
            } else {
                HostCodecThreadPool *inner_p = all_cpu_parallel ? &pipe_->codec_pool : nullptr;
                for (size_t j = 0u; j < chunk_cnt; ++j) {
                    const auto &pl = job.ext_plans[staged_indices[staged_done_cnt + j]];
                    int lerr = 0; uint64_t ab = 0ULL;
                    if (!AssembleExtSqeItem(pl, span_ptr, slot.base + item_offs[j], item_caps[j],
                                            st, inner_p, ab, lerr)) {
                        run_ok = false; fail_err = (lerr != 0) ? lerr : EIO; break;
                    }
                    assembled_sizes[j] = ab;
                }
            }

            if (run_ok) {
                for (size_t j = 0u; j < chunk_cnt; ++j) {
                    const auto &pl = job.ext_plans[staged_indices[staged_done_cnt + j]];
                    if (assembled_sizes[j] > 0ULL &&
                        hipMemcpyAsync(reinterpret_cast<void *>(pl.sqe.dst_gpu_ptr),
                                       slot.base + item_offs[j], static_cast<size_t>(assembled_sizes[j]),
                                       hipMemcpyHostToDevice, st) != hipSuccess) {
                        (void)hipGetLastError(); run_ok = false; fail_err = EIO; break;
                    }
                    slot.pending_cqes.push_back(pl.sqe);
                    slot.pending_bytes.push_back(assembled_sizes[j]);
                }
            }
            if (run_ok && hipEventRecord(slot.dma_ev, st) != hipSuccess) {
                (void)hipGetLastError(); run_ok = false; fail_err = EIO;
            }
            if (!run_ok) {
                tenzza::runtime::SyncStreamOnDevice(device_id_, st);
                slot.pending_cqes.clear();
                slot.pending_bytes.clear();
                free_staging_.push_back(sidx);
                break;
            }
            dma_pending_.push_back(sidx);
            staged_done_cnt = chunk_end;
            PollCompletedDmasLane3();
        }

        // Step B: Zero-bounce direct H2D DMA straight from pinned `io_slab` (ZERO host memcpy!).
        if (run_ok && !zb_indices.empty()) {
            hipStream_t zb_st = s_dma_[dma_stream_rr_++ & 1u];
            bool any_dma_from_slab = false;
            std::vector<size_t> zb_queued_j;
            zb_queued_j.reserve(zb_indices.size());
            for (size_t j = 0u; j < zb_indices.size(); ++j) {
                const auto &pl = job.ext_plans[zb_indices[j]];
                const auto &cm = pl.cm;
                if (cm.validity_mode == TZDB_VAL_ALL_NULL) {
                    EmitCqe(pl.sqe.opcode, pl.sqe.item_id, pl.sqe.slot_idx, pl.sqe.col_idx,
                            CQ_STATUS_OK, 0, 0ULL);
                    zb_emitted[j] = 1u;
                    continue;
                }
                const uint8_t *raw_src = span_ptr(pl.span0);
                const uint32_t eff_len = (cm.uncompressed_bytes > 0u) ? cm.uncompressed_bytes
                                                                      : cm.compressed_bytes;
                if (eff_len > pl.slot_cap) { run_ok = false; fail_err = ENOBUFS; break; }
                if (!ValidateWholeRgReadOnly(raw_src, eff_len, cm.inner_codec, cm.validity_mode,
                                             cm.row_count, cm.elem_bytes)) {
                    run_ok = false; fail_err = EIO; break;
                }
                if (eff_len > 0u &&
                    hipMemcpyAsync(reinterpret_cast<void *>(pl.sqe.dst_gpu_ptr), raw_src,
                                   eff_len, hipMemcpyHostToDevice, zb_st) != hipSuccess) {
                    (void)hipGetLastError(); run_ok = false; fail_err = EIO; break;
                }
                io_slab->pending_cqes.push_back(pl.sqe);
                io_slab->pending_bytes.push_back(eff_len);
                zb_queued_j.push_back(j);
                any_dma_from_slab = true;
            }
            if (run_ok && any_dma_from_slab) {
                if (hipEventRecord(io_slab->dma_ev, zb_st) != hipSuccess) {
                    (void)hipGetLastError(); run_ok = false; fail_err = EIO;
                } else {
                    pipe_->dma_pending_io_slabs.push_back(io_idx);
                    io_slab_owned_by_dma = true;
                    for (size_t qj : zb_queued_j) zb_emitted[qj] = 1u;
                }
            }
            if (!run_ok && any_dma_from_slab) {
                tenzza::runtime::SyncStreamOnDevice(device_id_, zb_st);
                io_slab->pending_cqes.clear();
                io_slab->pending_bytes.clear();
            }
        }

        if (!io_slab_owned_by_dma && io_idx != kInvalidSpanId) pipe_->ReleaseIoSlab(io_idx);
        if (!run_ok) {
            if (fail_err == 0) fail_err = EIO;
            HandleAbort(fail_err);
            for (size_t j = staged_done_cnt; j < staged_indices.size(); ++j) {
                const auto &e = job.ext_plans[staged_indices[j]].sqe;
                EmitCqe(e.opcode, e.item_id, e.slot_idx, e.col_idx, CQ_STATUS_ERROR, fail_err, 0ULL);
            }
            for (size_t j = 0u; j < zb_indices.size(); ++j) {
                if (zb_emitted[j] != 0u) continue;
                const auto &e = job.ext_plans[zb_indices[j]].sqe;
                EmitCqe(e.opcode, e.item_id, e.slot_idx, e.col_idx, CQ_STATUS_ERROR, fail_err, 0ULL);
            }
        }
        PollCompletedDmasLane3();
    }
    DrainAllDmasLane3();
}

// ============================================================================
// Async Spill Writer: Early Post-D2H CQE + Parallel LZ4 + Tier-1 / Tier-2 io_uring
// ============================================================================

void HostIoProxy::SpillWorkerLoop() {
    (void)hipSetDevice(device_id_);

    for (;;) {
        SpillWriteJob job{};
        {
            std::unique_lock<std::mutex> lk(pipe_->spill_q_mu);
            pipe_->spill_q_cv.wait(lk, [this]() {
                return !pipe_->spill_queue.empty() ||
                       pipe_->stop_spill.load(std::memory_order_acquire);
            });
            if (pipe_->spill_queue.empty()) {
                if (pipe_->stop_spill.load(std::memory_order_acquire)) break;
                continue;
            }
            job = std::move(pipe_->spill_queue.front());
            pipe_->spill_queue.pop_front();
        }

        bool xfer_released = false;
        auto release_xfer_once = [&]() {
            if (!xfer_released) { pipe_->ReleaseXferSlabs(job.xfer_slots); xfer_released = true; }
        };
        auto finish_job = [&]() {
            release_xfer_once();
            std::lock_guard<std::mutex> lk(pipe_->spill_q_mu);
            if (pipe_->inflight_spill_jobs > 0ULL) --pipe_->inflight_spill_jobs;
            if (pipe_->inflight_spill_jobs == 0ULL && pipe_->spill_queue.empty()) pipe_->spill_done_cv.notify_all();
        };

        const size_t n = job.sqes.size();
        bool d2h_ok = true;
        if (job.d2h_ev != nullptr && hipEventSynchronize(job.d2h_ev) != hipSuccess) {
            (void)hipGetLastError();
            d2h_ok = false;
        }
        if (!d2h_ok || session_aborted_.load(std::memory_order_acquire) ||
            session_stop_req_.load(std::memory_order_acquire)) {
            const int32_t err = !d2h_ok ? EIO : session_last_errno_.load(std::memory_order_acquire);
            if (!d2h_ok) HandleAbort(EIO);
            for (const auto &sqe : job.sqes) {
                EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR,
                        err != 0 ? err : EIO, 0ULL);
            }
            finish_job();
            continue;
        }

        // D2H into pinned transfer ring is COMPLETE: emit OP_SPILL_SLAB CQEs immediately
        // so GPU VRAM slab slots recycle while CPU LZ4 & NVMe writes run asynchronously!
        uint64_t logical_bytes = 0ULL;
        for (size_t i = 0u; i < n; ++i) logical_bytes += job.sqes[i].byte_length;
        const uint64_t tot_spill =
            session_spill_bytes_.fetch_add(logical_bytes, std::memory_order_acq_rel) + logical_bytes;
        __atomic_store_n(&h_hdr_->host_spill_bytes, tot_spill, __ATOMIC_RELEASE);
        for (size_t i = 0u; i < n; ++i) {
            const auto &sqe = job.sqes[i];
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx,
                    CQ_STATUS_OK, 0, job.spill_ids[i]);
        }

        // Parallel Lane-2 LZ4 compression (skip if savings < 10%).
        std::vector<std::vector<uint8_t>> comp_bufs(n);
        std::vector<uint32_t> stored_lens(n, 0u);
        std::vector<uint8_t> codecs(n, static_cast<uint8_t>(TENZZA_CODEC_NONE));
        pipe_->codec_pool.ParallelFor(n, [&](size_t i) {
            const uint32_t raw_len = static_cast<uint32_t>(job.sqes[i].byte_length);
            const uint8_t *src = pipe_->xfer_slabs[job.xfer_slots[i]].aligned;
            const uint32_t max_comp = (raw_len >= 1024u) ? ((raw_len * 9u) / 10u) : 0u;
            if (max_comp >= 64u) {
                comp_bufs[i].resize(max_comp);
                uint32_t clen = 0u;
                if (FastLz4CompressBlock(src, raw_len, comp_bufs[i].data(), max_comp, clen)) {
                    comp_bufs[i].resize(clen);
                    stored_lens[i] = clen;
                    codecs[i] = static_cast<uint8_t>(TENZZA_CODEC_LZ4_RAW);
                    return;
                }
                comp_bufs[i].clear();
            }
            stored_lens[i] = raw_len;
            codecs[i] = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        });

        ProxyExtSessionState *ext = job.ext;
        std::vector<size_t> t2_indices;
        t2_indices.reserve(n);
        {
            std::lock_guard<std::mutex> slk(ext->spill_mu);
            for (size_t i = 0u; i < n; ++i) {
                const uint8_t *payload = (codecs[i] == TENZZA_CODEC_LZ4_RAW)
                                             ? comp_bufs[i].data()
                                             : pipe_->xfer_slabs[job.xfer_slots[i]].aligned;
                uint64_t loc = 0ULL;
                if (ext->tier1_store.TryAppend(payload, stored_lens[i],
                                               cfg_.host_spill_cap_bytes, loc)) {
                    ext->spill_entries[job.spill_ids[i]] = SpillSlabEntry{
                        job.sqes[i].byte_length, stored_lens[i], 0u, codecs[i], 0u, {0u, 0u}, loc};
                } else {
                    t2_indices.push_back(i);
                }
            }
        }

        if (!t2_indices.empty()) {
            int write_err = 0;
            if (ext->spill_tmp_fd < 0) {
                std::string tmpl = spill_dir_ + "/tenzza_gpusched_spill_XXXXXX";
                std::vector<char> path_buf(tmpl.begin(), tmpl.end());
                path_buf.push_back('\0');
                int tfd = ::mkstemp(path_buf.data());
                if (tfd < 0) {
                    write_err = errno;
                } else {
                    bool use_direct = false;
#ifdef O_DIRECT
                    if (cfg_.prefer_o_direct != 0u) {
                        const int dfd = ::open(path_buf.data(), O_RDWR | O_DIRECT);
                        if (dfd >= 0) { ::close(tfd); tfd = dfd; use_direct = true; }
                    }
#endif
                    (void)::unlink(path_buf.data());
                    ext->spill_tmp_fd = tfd;
                    ext->spill_tmp_direct = use_direct;
                    ext->spill_tmp_next_off = 0ULL;
                    if (!ext->spill_write_uring.Ready()) (void)ext->spill_write_uring.Init(64u);
                }
            }

            if (write_err == 0) {
                uint64_t total_aligned = 0ULL;
                std::vector<uint64_t> rel_offs(t2_indices.size(), 0ULL);
                std::vector<uint32_t> aligned_lens(t2_indices.size(), 0u);
                const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
                for (size_t k = 0u; k < t2_indices.size(); ++k) {
                    const size_t i = t2_indices[k];
                    const uint64_t alen = AlignUp4K(stored_lens[i]);
                    if (alen < stored_lens[i] || alen > max_off || total_aligned > max_off - alen) {
                        write_err = EFBIG; break;
                    }
                    rel_offs[k] = total_aligned;
                    aligned_lens[k] = static_cast<uint32_t>(alen);
                    total_aligned += alen;
                }
                if (write_err == 0 && ext->spill_tmp_next_off > max_off - total_aligned) write_err = EFBIG;
                if (write_err == 0 && !ext->spill_write_bounce.Ensure(static_cast<size_t>(total_aligned))) {
                    write_err = ENOMEM;
                }
                if (write_err == 0) {
                    for (size_t k = 0u; k < t2_indices.size(); ++k) {
                        const size_t i = t2_indices[k];
                        const uint8_t *payload = (codecs[i] == TENZZA_CODEC_LZ4_RAW)
                                                     ? comp_bufs[i].data()
                                                     : pipe_->xfer_slabs[job.xfer_slots[i]].aligned;
                        uint8_t *dst = ext->spill_write_bounce.ptr + rel_offs[k];
                        std::memcpy(dst, payload, stored_lens[i]);
                        if (aligned_lens[k] > stored_lens[i]) {
                            std::memset(dst + stored_lens[i], 0, aligned_lens[k] - stored_lens[i]);
                        }
                    }
                    // Release pinned xfer slabs BEFORE Tier-2 NVMe I/O so Lane 1 D2H overlaps 100%!
                    release_xfer_once();

                    const uint64_t base_off = ext->spill_tmp_next_off;
                    write_err = ExecuteTier2SpillWriteChunks(*ext, base_off, total_aligned, [this]() {
                        return session_aborted_.load(std::memory_order_acquire) ||
                               session_stop_req_.load(std::memory_order_acquire) ||
                               pipe_->stop_spill.load(std::memory_order_acquire);
                    });
                    if (write_err == 0) {
                        ext->spill_tmp_next_off = base_off + total_aligned;
                        std::lock_guard<std::mutex> slk(ext->spill_mu);
                        for (size_t k = 0u; k < t2_indices.size(); ++k) {
                            const size_t i = t2_indices[k];
                            ext->spill_entries[job.spill_ids[i]] = SpillSlabEntry{
                                job.sqes[i].byte_length, stored_lens[i], aligned_lens[k],
                                codecs[i], 1u, {0u, 0u}, base_off + rel_offs[k]};
                        }
                    }
                }
            }
            if (write_err != 0) HandleAbort(write_err);
        }
        finish_job();
    }
}

// ============================================================================
// Lane 1: SQ Drain, GDS/io_uring Coalesced Reads & Async Spill/Unspill Dispatch
// ============================================================================

void HostIoProxy::ProcessReadBatch(std::vector<GpuIoSqEntry> &batch) {
    if (batch.empty()) return;
    ProxyExtSessionState *ext = GetActiveExtState(this);
    const bool ext_ready = (ext != nullptr && ext->active);

    auto read_into_scratch = [&](AlignedIoScratch &sc, int fd, uint64_t foff, uint64_t len,
                                 uint64_t &prefix_out, int &err_out) -> bool {
        if (fd < 0) { err_out = EBADF; return false; }
        if (len == 0ULL) { prefix_out = 0ULL; err_out = 0; return true; }
        if (!IsValidIoRange(foff, len)) { err_out = EINVAL; return false; }
        const uint64_t need = AlignUp4K((foff - AlignDown4K(foff)) + len);
        if (!sc.Ensure(static_cast<size_t>(need))) { err_out = ENOMEM; return false; }
        return ExecuteReadSpan(fd, foff, len, sc.ptr, sc.cap, prefix_out, err_out);
    };

    auto lookup_ext_sqe = [&](const GpuIoSqEntry &sqe, const ProxyChunkAssemblyMeta *&cm_out,
                              uint64_t &slot_cap_out, uint32_t &sp_local_out,
                              uint32_t &sp_rows_out, uint32_t &sp_row_start_out) -> bool {
        cm_out = nullptr; slot_cap_out = 0ULL; sp_local_out = sp_rows_out = sp_row_start_out = 0u;
        if (!ext_ready) return false;
        if (sqe.opcode == OP_READ_RG) {
            if (sqe.col_idx >= ext->meta.num_filter_cols || sqe.item_id >= ext->meta.num_rgs) return false;
            cm_out = &ext->meta.filter_chunks[static_cast<size_t>(sqe.col_idx) * ext->meta.num_rgs + sqe.item_id];
            slot_cap_out = ext->meta.filter_col_slot_caps[sqe.col_idx];
            sp_rows_out = cm_out->row_count;
            return true;
        }
        if (sqe.opcode == OP_READ_SUBPAGE) {
            if (sqe.col_idx >= ext->meta.num_payload_cols || sqe.item_id >= ext->meta.sp_to_rg.size()) return false;
            const uint32_t rg = ext->meta.sp_to_rg[sqe.item_id];
            if (rg >= ext->meta.num_rgs) return false;
            cm_out = &ext->meta.payload_chunks[static_cast<size_t>(sqe.col_idx) * ext->meta.num_rgs + rg];
            slot_cap_out = ext->meta.payload_col_slot_caps[sqe.col_idx];
            sp_local_out = ext->meta.sp_to_local[sqe.item_id];
            sp_rows_out = ext->meta.sp_to_rows[sqe.item_id];
            sp_row_start_out = ext->meta.sp_to_row_start[sqe.item_id];
            return true;
        }
        return false;
    };

    if (cfg_.enable_coalescing != 0u && batch.size() > 1u) {
        bool has_legacy_coal = false;
        for (const auto &e : batch) {
            if (e.opcode == OP_READ_SUBPAGE && (e.flags & kSqFlagCoalescable) != 0u &&
                (!ext_ready || (e.flags & kSqFlagAssembleExtended) == 0u)) {
                has_legacy_coal = true; break;
            }
        }
        if (has_legacy_coal) {
            std::stable_sort(batch.begin(), batch.end(),
                             [](const GpuIoSqEntry &a, const GpuIoSqEntry &b) {
                                 const bool ac = (a.opcode == OP_READ_SUBPAGE) && ((a.flags & kSqFlagCoalescable) != 0u);
                                 const bool bc = (b.opcode == OP_READ_SUBPAGE) && ((b.flags & kSqFlagCoalescable) != 0u);
                                 if (ac != bc) return ac > bc;
                                 if (!ac) return false;
                                 return (a.fd != b.fd) ? (a.fd < b.fd) : (a.file_offset < b.file_offset);
                             });
        }
    }

    auto get_bfd = [this](int fd) -> int { return GetBufferedFd(fd); };
    auto should_abort = [this]() -> bool {
        if (session_aborted_.load(std::memory_order_acquire) ||
            __atomic_load_n(&h_hdr_->host_abort_flag, __ATOMIC_ACQUIRE) != 0u ||
            session_stop_req_.load(std::memory_order_acquire) ||
            stop_worker_.load(std::memory_order_acquire)) {
            return true;
        }
        if (session_meta_.cancel_token_handle != 0ULL &&
            tenzza::runtime::IsCancelTokenTriggered(session_meta_.cancel_token_handle)) {
            HandleAbort(TENZZA_PRIM_ERR_CANCELLED);
            return true;
        }
        return false;
    };
    IoUringBatchEngine *uring_eng = (uring_ != nullptr) ? &uring_->eng : nullptr;

    size_t pos = 0u;
    while (pos < batch.size()) {
        if (session_aborted_.load(std::memory_order_acquire) ||
            __atomic_load_n(&h_hdr_->host_abort_flag, __ATOMIC_ACQUIRE) != 0u) {
            const int32_t err = session_last_errno_.load(std::memory_order_acquire);
            for (size_t k = pos; k < batch.size(); ++k) {
                EmitCqe(batch[k].opcode, batch[k].item_id, batch[k].slot_idx, batch[k].col_idx,
                        CQ_STATUS_ERROR, err != 0 ? err : EIO, 0ULL);
            }
            return;
        }

        const GpuIoSqEntry &first = batch[pos];
        if (ext_ready && ((first.flags & kSqFlagAssembleExtended) != 0u)) {
            std::vector<ExtSqePlanItem> plans;
            plans.reserve(batch.size() - pos);
            uint64_t est_raw_bytes = 0ULL;
            size_t run_end_idx = pos;
            bool run_ok = true;
            int fail_err = 0;

            while (run_end_idx < batch.size()) {
                const GpuIoSqEntry &cand = batch[run_end_idx];
                if ((cand.flags & kSqFlagAssembleExtended) == 0u) break;
                ExtSqePlanItem pl{};
                pl.sqe = cand;
                const ProxyChunkAssemblyMeta *cm_ptr = nullptr;
                if (!lookup_ext_sqe(cand, cm_ptr, pl.slot_cap, pl.sp_local, pl.sp_rows, pl.sp_row_start)) {
                    if (plans.empty()) { run_ok = false; fail_err = EINVAL; ++run_end_idx; }
                    break;
                }
                pl.cm = *cm_ptr;
                pl.eff_layout = (cand.opcode == OP_READ_RG)
                                    ? static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG)
                                    : pl.cm.eff_layout_kind;
                const uint64_t item_est = EstimateExtSqePhysicalBytes(pl, *ext);
                const uint64_t slab_cap = pipe_->io_slabs[0].cap;
                const uint64_t batch_raw_cap = std::min<uint64_t>(
                    kMaxExtSubBatchRawBytes,
                    (slab_cap > (1ULL << 20)) ? (slab_cap - (1ULL << 20)) : ((slab_cap * 3ULL) / 4ULL));
                if (!plans.empty() && est_raw_bytes + item_est > batch_raw_cap) break;
                est_raw_bytes += item_est;
                plans.push_back(std::move(pl));
                ++run_end_idx;
            }

            // Optional dynamic GDS cuFile direct-to-GPU fast path (zero host staging).
            if (run_ok && gds_available_ && cfg_.prefer_o_direct != 0u) {
                std::vector<TenzzaLakehouseIoReadReq> gds_reqs;
                std::vector<size_t> gds_idx;
                for (size_t i = 0u; i < plans.size(); ++i) {
                    const auto &pl = plans[i];
                    if (pl.eff_layout == TZDB_SP_LAYOUT_WHOLE_RG &&
                        pl.cm.validity_mode != TZDB_VAL_ALL_NULL &&
                        pl.cm.outer_codec == TENZZA_CODEC_NONE &&
                        IsGdsEligibleWholeRgCodec(pl.cm.inner_codec)) {
                        const uint32_t eff_len = (pl.cm.uncompressed_bytes > 0u)
                                                     ? pl.cm.uncompressed_bytes : pl.cm.compressed_bytes;
                        if (eff_len > 0u && eff_len <= pl.slot_cap && pl.cm.compressed_bytes >= eff_len) {
                            gds_reqs.push_back(TenzzaLakehouseIoReadReq{
                                pl.cm.fd, 0u, pl.cm.file_offset, eff_len,
                                reinterpret_cast<void *>(pl.sqe.dst_gpu_ptr)});
                            gds_idx.push_back(i);
                        }
                    }
                }
                if (!gds_reqs.empty()) {
                    hipEvent_t ev = nullptr;
                    {
                        std::lock_guard<std::mutex> glk(pipe_->lane3_mu);
                        if (!pipe_->gds_free_events.empty()) {
                            ev = pipe_->gds_free_events.back();
                            pipe_->gds_free_events.pop_back();
                        }
                    }
                    if (ev != nullptr &&
                        tenzza::storage::lakehouse::TryGdsReadBatchDirect(
                            gds_reqs.data(), static_cast<uint32_t>(gds_reqs.size()),
                            reinterpret_cast<TenzzaStream>(pipe_->s_lane1_aux), device_id_) &&
                        hipEventRecord(ev, pipe_->s_lane1_aux) == hipSuccess) {
                        Lane3Job gj{}; gj.kind = Lane3JobKind::kGdsDone; gj.gds_ev = ev;
                        for (size_t k = 0u; k < gds_idx.size(); ++k) {
                            gj.gds_sqes.push_back(plans[gds_idx[k]].sqe);
                            gj.gds_bytes.push_back(gds_reqs[k].byte_length);
                        }
                        { std::lock_guard<std::mutex> lk(pipe_->lane3_mu); pipe_->lane3_queue.push_back(std::move(gj)); }
                        pipe_->lane3_cv.notify_one();
                        std::vector<uint8_t> done_mask(plans.size(), 0u);
                        for (size_t gi : gds_idx) done_mask[gi] = 1u;
                        std::vector<ExtSqePlanItem> rem;
                        rem.reserve(plans.size() - gds_idx.size());
                        for (size_t i = 0u; i < plans.size(); ++i) if (!done_mask[i]) rem.push_back(std::move(plans[i]));
                        plans.swap(rem);
                        if (plans.empty()) { pos = run_end_idx; continue; }
                    } else if (ev != nullptr) {
                        (void)hipGetLastError();
                        // Sync s_lane1_aux before falling back to Lane 3 s_dma_[0..1]
                        // so any partial prior GDS D2D wave cannot race on dst_gpu_ptr.
                        tenzza::runtime::SyncStreamOnDevice(device_id_, pipe_->s_lane1_aux);
                        std::lock_guard<std::mutex> glk(pipe_->lane3_mu);
                        pipe_->gds_free_events.push_back(ev);
                    }
                }
            }

            // Pass 1: Batch-read uncached TZMB outer frame headers.
            if (run_ok) {
                struct PendingOuterHdr { ChunkCacheKey key; ProxyChunkAssemblyMeta cm; uint64_t init_len; uint32_t span_id; };
                std::vector<LogicalSpanReq> p1_spans;
                std::vector<PendingOuterHdr> p1_items;
                std::unordered_map<ChunkCacheKey, uint32_t, ChunkCacheKeyHash> p1_seen;

                for (const auto &pl : plans) {
                    const auto &cm = pl.cm;
                    if (cm.fd < 0) { run_ok = false; fail_err = EBADF; break; }
                    if (cm.validity_mode == TZDB_VAL_ALL_NULL) continue;
                    const bool needs_outer =
                        (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) ||
                        (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) ||
                        (pl.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT && cm.outer_codec != TENZZA_CODEC_NONE);
                    if (!needs_outer) continue;
                    const ChunkCacheKey key{cm.fd, cm.file_offset};
                    if (ext->outer_cache.count(key) || p1_seen.count(key)) continue;
                    const uint32_t sp0 = cm.subpage_entry.sp_offsets[0];
                    const uint64_t init_len = (sp0 >= sizeof(TzdbOuterFrameHeader) && sp0 <= cm.compressed_bytes)
                                                  ? static_cast<uint64_t>(sp0) : static_cast<uint64_t>(cm.compressed_bytes);
                    if (init_len < sizeof(TzdbOuterFrameHeader)) { run_ok = false; fail_err = EIO; break; }
                    const uint32_t sid = static_cast<uint32_t>(p1_spans.size());
                    p1_spans.push_back(LogicalSpanReq{cm.fd, cm.file_offset, init_len, kInvalidSpanId, 0u});
                    p1_seen.emplace(key, sid);
                    p1_items.push_back(PendingOuterHdr{key, cm, init_len, sid});
                }

                if (run_ok && !p1_spans.empty()) {
                    std::vector<ResolvedSpanLoc> p1_res;
                    std::vector<MergedPhysicalSpan> p1_merged;
                    uint64_t p1_coal = 0ULL;
                    if (!PlanAndExecutePhysicalSpans(p1_spans, cfg_.enable_coalescing != 0u,
                                                     ext->aux_bounce, uring_eng, get_bfd,
                                                     should_abort, p1_res, p1_merged, p1_coal, fail_err)) {
                        run_ok = false;
                    }
                    for (size_t j = 0u; run_ok && j < p1_items.size(); ++j) {
                        const auto &item = p1_items[j];
                        const auto &loc = p1_res[item.span_id];
                        const uint8_t *raw = ext->aux_bounce.ptr + p1_merged[loc.merged_idx].buf_off + loc.offset_in_merged;
                        std::shared_ptr<const CachedOuterChunkInfo> info;
                        if (!ParseAndCacheOuterChunkInfo(item.cm, raw, item.init_len, ext->io_bounce,
                                                         read_into_scratch, pipe_->s_lane1_aux, info, fail_err)) {
                            run_ok = false; break;
                        }
                        ext->outer_cache.emplace(item.key, std::move(info));
                    }
                }
            }

            // Pass 2: Coalesce & read directly into a 4 KiB-aligned PINNED I/O slab.
            struct PendingInnerHdr { ChunkCacheKey key; uint8_t inner_codec; uint32_t hbytes; uint32_t span_id; };
            struct PendingOuterVal { ChunkCacheKey key; uint32_t rg_row_count; uint32_t span_id; };
            std::vector<LogicalSpanReq> p2_spans;
            std::vector<PendingInnerHdr> p2_inner_hdrs;
            std::unordered_map<ChunkCacheKey, uint32_t, ChunkCacheKeyHash> p2_inner_seen;
            std::vector<PendingOuterVal> p2_outer_vals;
            std::unordered_map<ChunkCacheKey, uint32_t, ChunkCacheKeyHash> p2_oval_seen;
            std::vector<ResolvedSpanLoc> p2_res;
            std::vector<MergedPhysicalSpan> p2_merged;
            std::shared_ptr<AlignedIoScratch> p2_bounce;
            uint32_t io_slab_idx = kInvalidSpanId;

            if (run_ok) {
                p2_spans.reserve(plans.size() * 4u);
                auto add_span = [&](int fd, uint64_t off, uint64_t len, uint32_t sqe_i, uint8_t is_sp) -> uint32_t {
                    if (len == 0ULL) return kInvalidSpanId;
                    const uint32_t sid = static_cast<uint32_t>(p2_spans.size());
                    p2_spans.push_back(LogicalSpanReq{fd, off, len, sqe_i, is_sp});
                    return sid;
                };
                auto ensure_inner_hdr = [&](const ProxyChunkAssemblyMeta &cm) {
                    const uint32_t hb = (cm.inner_codec == TZDB_INNER_RAW_FIXED) ? 0u : cm.subpage_entry.header_bytes;
                    if (hb == 0u) return;
                    const ChunkCacheKey key{cm.fd, cm.file_offset};
                    if (ext->inner_hdr_cache.count(key) || p2_inner_seen.count(key)) return;
                    const uint32_t sid = add_span(cm.fd, cm.file_offset, hb, kInvalidSpanId, 0u);
                    p2_inner_seen.emplace(key, sid);
                    p2_inner_hdrs.push_back(PendingInnerHdr{key, cm.inner_codec, hb, sid});
                };
                auto ensure_outer_val = [&](const ProxyChunkAssemblyMeta &cm, const CachedOuterChunkInfo &oi) -> bool {
                    const ChunkCacheKey key{cm.fd, cm.file_offset};
                    if (ext->outer_val_cache.count(key) || p2_oval_seen.count(key)) return true;
                    if (!oi.has_outer_val_block || oi.val_block_idx >= oi.blocks.size()) { fail_err = EIO; return false; }
                    const auto &vbd = oi.blocks[oi.val_block_idx];
                    if (vbd.uncompressed_bytes < tzdb_valid_bitmask_bytes(cm.row_count)) { fail_err = EIO; return false; }
                    const uint32_t sid = add_span(cm.fd, oi.pay_base_file_off + vbd.payload_offset,
                                                  vbd.compressed_bytes, kInvalidSpanId, 0u);
                    p2_oval_seen.emplace(key, sid);
                    p2_outer_vals.push_back(PendingOuterVal{key, cm.row_count, sid});
                    return true;
                };

                for (size_t i = 0u; run_ok && i < plans.size(); ++i) {
                    auto &pl = plans[i];
                    const auto &cm = pl.cm;
                    if (cm.validity_mode == TZDB_VAL_ALL_NULL) continue;
                    const uint32_t sqe_i = static_cast<uint32_t>(i);
                    const uint8_t is_sp = (pl.sqe.opcode == OP_READ_SUBPAGE) ? 1u : 0u;
                    if (pl.eff_layout == TZDB_SP_LAYOUT_WHOLE_RG) {
                        pl.span0 = add_span(cm.fd, cm.file_offset, cm.compressed_bytes, sqe_i, is_sp);
                        continue;
                    }
                    const uint32_t vlen = CodecHasTrailingValidityBitmask(cm.inner_codec, cm.validity_mode)
                                              ? SpValidBitmaskBytes(pl.sp_rows) : 0u;
                    const uint64_t inner_val_off = cm.file_offset + cm.subpage_entry.valid_offset +
                                                   (static_cast<uint64_t>(pl.sp_row_start) / 8ULL);

                    if (pl.eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
                        ensure_inner_hdr(cm);
                        pl.span0 = add_span(cm.fd, pl.sqe.file_offset, pl.sqe.byte_length, sqe_i, 1u);
                        if (vlen > 0u) pl.val_span = add_span(cm.fd, inner_val_off, vlen, sqe_i, 0u);
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) {
                        auto oit = ext->outer_cache.find(ChunkCacheKey{cm.fd, cm.file_offset});
                        if (oit == ext->outer_cache.end()) { run_ok = false; fail_err = EIO; break; }
                        pl.outer_info = oit->second;
                        const uint32_t bi = pl.outer_info->first_sp_blk + pl.sp_local;
                        if (bi >= pl.outer_info->blocks.size()) { run_ok = false; fail_err = EIO; break; }
                        const auto &bd = pl.outer_info->blocks[bi];
                        pl.span0 = add_span(cm.fd, pl.outer_info->pay_base_file_off + bd.payload_offset,
                                            bd.compressed_bytes, sqe_i, 1u);
                        if (vlen > 0u && !ensure_outer_val(cm, *pl.outer_info)) { run_ok = false; break; }
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER) {
                        ensure_inner_hdr(cm);
                        const uint32_t planes = (cm.subpage_entry.flags >> 8u) & 0xFFu;
                        if (planes == 0u || planes > 8u) { run_ok = false; fail_err = EIO; break; }
                        pl.planes = static_cast<uint8_t>(planes);
                        for (uint32_t p = 0u; p < planes; ++p) {
                            pl.plane_spans[p] = add_span(
                                cm.fd, cm.file_offset + cm.subpage_entry.sp_offsets[0] +
                                           static_cast<uint64_t>(p) * cm.row_count + pl.sp_row_start,
                                pl.sp_rows, sqe_i, 1u);
                        }
                        if (vlen > 0u) pl.val_span = add_span(cm.fd, inner_val_off, vlen, sqe_i, 0u);
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
                        auto oit = ext->outer_cache.find(ChunkCacheKey{cm.fd, cm.file_offset});
                        if (oit == ext->outer_cache.end()) { run_ok = false; fail_err = EIO; break; }
                        pl.outer_info = oit->second;
                        const uint32_t planes = (cm.subpage_entry.flags >> 8u) & 0xFFu;
                        const uint32_t nsp = cm.subpage_entry.num_subpages;
                        if (planes == 0u || planes > 8u ||
                            pl.outer_info->first_sp_blk + planes * nsp > pl.outer_info->blocks.size()) {
                            run_ok = false; fail_err = EIO; break;
                        }
                        pl.planes = static_cast<uint8_t>(planes);
                        for (uint32_t p = 0u; p < planes; ++p) {
                            const auto &bd = pl.outer_info->blocks[pl.outer_info->first_sp_blk + p * nsp + pl.sp_local];
                            if (bd.uncompressed_bytes != pl.sp_rows) { run_ok = false; fail_err = EIO; break; }
                            pl.plane_spans[p] = add_span(cm.fd, pl.outer_info->pay_base_file_off + bd.payload_offset,
                                                         bd.compressed_bytes, sqe_i, 1u);
                        }
                        if (run_ok && vlen > 0u && !ensure_outer_val(cm, *pl.outer_info)) { run_ok = false; break; }
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
                        const uint32_t offs_bytes = (pl.sp_rows + 1u) * 4u;
                        if (cm.outer_codec == TENZZA_CODEC_NONE) {
                            pl.span0 = add_span(cm.fd, cm.file_offset + 16ULL + static_cast<uint64_t>(pl.sp_row_start) * 4ULL,
                                                offs_bytes, sqe_i, 1u);
                            pl.span1 = add_span(cm.fd, pl.sqe.file_offset, pl.sqe.byte_length, sqe_i, 1u);
                            if (vlen > 0u) pl.val_span = add_span(cm.fd, inner_val_off, vlen, sqe_i, 0u);
                        } else {
                            auto oit = ext->outer_cache.find(ChunkCacheKey{cm.fd, cm.file_offset});
                            if (oit == ext->outer_cache.end()) { run_ok = false; fail_err = EIO; break; }
                            pl.outer_info = oit->second;
                            const uint32_t nsp = cm.subpage_entry.num_subpages;
                            const uint32_t off_blk = pl.outer_info->first_sp_blk + pl.sp_local;
                            const uint32_t bytes_blk = pl.outer_info->first_sp_blk + nsp + pl.sp_local;
                            if (bytes_blk >= pl.outer_info->blocks.size()) { run_ok = false; fail_err = EIO; break; }
                            const auto &bd_off = pl.outer_info->blocks[off_blk];
                            const auto &bd_bytes = pl.outer_info->blocks[bytes_blk];
                            if (bd_off.uncompressed_bytes != pl.sp_rows * 4u &&
                                bd_off.uncompressed_bytes != (pl.sp_rows + 1u) * 4u) {
                                run_ok = false; fail_err = EIO; break;
                            }
                            pl.span0 = add_span(cm.fd, pl.outer_info->pay_base_file_off + bd_off.payload_offset,
                                                bd_off.compressed_bytes, sqe_i, 1u);
                            pl.span1 = add_span(cm.fd, pl.outer_info->pay_base_file_off + bd_bytes.payload_offset,
                                                bd_bytes.compressed_bytes, sqe_i, 1u);
                            if (vlen > 0u && !ensure_outer_val(cm, *pl.outer_info)) { run_ok = false; break; }
                        }
                    } else {
                        run_ok = false; fail_err = EINVAL; break;
                    }
                }

                uint64_t batch_coal = 0ULL;
                const uint8_t *p2_base = nullptr;
                if (run_ok && !p2_spans.empty()) {
                    io_slab_idx = pipe_->AcquireIoSlab(session_stop_req_, stop_worker_);
                    if (io_slab_idx == kInvalidSpanId) return;
                    auto &slab = pipe_->io_slabs[io_slab_idx];
                    bool slab_overflow = false;
                    if (!PlanAndExecutePhysicalSpansInto(
                            p2_spans, cfg_.enable_coalescing != 0u,
                            [&](size_t need) -> uint8_t * {
                                if (need <= slab.cap) return slab.aligned;
                                slab_overflow = true;
                                return nullptr;
                            },
                            uring_eng, get_bfd, should_abort, p2_res, p2_merged, batch_coal, fail_err)) {
                        if (slab_overflow) {
                            pipe_->ReleaseIoSlab(io_slab_idx);
                            io_slab_idx = kInvalidSpanId;
                            p2_bounce = std::make_shared<AlignedIoScratch>();
                            fail_err = 0; batch_coal = 0ULL;
                            if (!PlanAndExecutePhysicalSpans(
                                    p2_spans, cfg_.enable_coalescing != 0u, *p2_bounce,
                                    uring_eng, get_bfd, should_abort, p2_res, p2_merged, batch_coal, fail_err)) {
                                run_ok = false;
                            } else {
                                p2_base = p2_bounce->ptr;
                            }
                        } else {
                            run_ok = false;
                        }
                    } else {
                        p2_base = slab.aligned;
                    }
                }
                if (run_ok && batch_coal > 0ULL) {
                    const uint64_t tot_c = session_coalesced_ios_.fetch_add(batch_coal, std::memory_order_acq_rel) + batch_coal;
                    __atomic_store_n(&h_hdr_->host_coalesced_ios, tot_c, __ATOMIC_RELEASE);
                }

                auto span_ptr = [&](uint32_t sid) -> const uint8_t * {
                    const auto &loc = p2_res[sid];
                    return p2_base + p2_merged[loc.merged_idx].buf_off + loc.offset_in_merged;
                };

                for (const auto &ih : p2_inner_hdrs) {
                    if (!run_ok) break;
                    const uint8_t *src = span_ptr(ih.span_id);
                    auto hbuf = std::make_shared<std::vector<uint8_t>>(src, src + ih.hbytes);
                    if (ih.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
                        !ExpandVarcharDictSubstreamHeaderIfNeeded(*hbuf)) {
                        run_ok = false; fail_err = EIO; break;
                    }
                    ext->inner_hdr_cache.emplace(ih.key, std::move(hbuf));
                }
                for (const auto &ov : p2_outer_vals) {
                    if (!run_ok) break;
                    const auto &vbd = ext->outer_cache.at(ov.key)->blocks[ext->outer_cache.at(ov.key)->val_block_idx];
                    const uint32_t rg_val_bytes = tzdb_valid_bitmask_bytes(ov.rg_row_count);
                    ext->work_tmp.resize(vbd.uncompressed_bytes);
                    const uint8_t *vsrc = (ov.span_id != kInvalidSpanId) ? span_ptr(ov.span_id) : nullptr;
                    if (!DecompressOuterBlock(vbd.codec, vsrc, vbd.compressed_bytes,
                                              ext->work_tmp.data(), vbd.uncompressed_bytes,
                                              pipe_->s_lane1_aux, fail_err)) {
                        run_ok = false; break;
                    }
                    const size_t tail_start = static_cast<size_t>(vbd.uncompressed_bytes - rg_val_bytes);
                    ext->outer_val_cache.emplace(
                        ov.key, std::make_shared<std::vector<uint8_t>>(
                                    ext->work_tmp.begin() + static_cast<ptrdiff_t>(tail_start), ext->work_tmp.end()));
                }
                for (auto &pl : plans) {
                    if (!run_ok) break;
                    const auto &cm = pl.cm;
                    if (cm.validity_mode == TZDB_VAL_ALL_NULL) continue;
                    const ChunkCacheKey key{cm.fd, cm.file_offset};
                    if (pl.eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER || pl.eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER) {
                        if (cm.inner_codec != TZDB_INNER_RAW_FIXED && cm.subpage_entry.header_bytes > 0u) {
                            auto it = ext->inner_hdr_cache.find(key);
                            if (it != ext->inner_hdr_cache.end()) pl.inner_hdr = it->second;
                        }
                    } else if (CodecHasTrailingValidityBitmask(cm.inner_codec, cm.validity_mode) &&
                               (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS ||
                                pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR ||
                                (pl.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT && cm.outer_codec != TENZZA_CODEC_NONE))) {
                        auto vit = ext->outer_val_cache.find(key);
                        if (vit != ext->outer_val_cache.end()) pl.outer_val_rg = vit->second;
                    }
                }
            }

            if (run_ok) {
                Lane3Job job{};
                job.kind = Lane3JobKind::kExtRead;
                job.io_slab_idx = io_slab_idx;
                job.bounce_fallback = std::move(p2_bounce);
                job.ext_plans = std::move(plans);
                job.p2_res = std::move(p2_res);
                job.p2_merged = std::move(p2_merged);
                {
                    std::lock_guard<std::mutex> lk(pipe_->lane3_mu);
                    pipe_->lane3_queue.push_back(std::move(job));
                }
                pipe_->lane3_cv.notify_one();
            } else {
                if (io_slab_idx != kInvalidSpanId) pipe_->ReleaseIoSlab(io_slab_idx);
                if (fail_err == 0) fail_err = EIO;
                if (fail_err == ECANCELED &&
                    (session_last_errno_.load(std::memory_order_acquire) == TENZZA_PRIM_ERR_CANCELLED ||
                     (session_meta_.cancel_token_handle != 0ULL &&
                      tenzza::runtime::IsCancelTokenTriggered(session_meta_.cancel_token_handle)))) {
                    fail_err = TENZZA_PRIM_ERR_CANCELLED;
                }
                HandleAbort(fail_err);
                // Emit ERROR CQEs only for non-GDS-submitted plans (never duplicate GDS CQEs!).
                if (!plans.empty()) {
                    for (const auto &pl : plans) {
                        EmitCqe(pl.sqe.opcode, pl.sqe.item_id, pl.sqe.slot_idx, pl.sqe.col_idx,
                                CQ_STATUS_ERROR, fail_err, 0ULL);
                    }
                } else {
                    const auto &e = batch[pos];
                    EmitCqe(e.opcode, e.item_id, e.slot_idx, e.col_idx, CQ_STATUS_ERROR, fail_err, 0ULL);
                }
            }
            pos = run_end_idx;
            continue;
        }

        // Legacy Direct Span Path (Non-Extended SQEs -> Pinned I/O Slab -> Lane 3).
        size_t run_end_idx = pos + 1u;
        uint64_t run_start_off = first.file_offset;
        uint64_t run_end_off = first.file_offset + first.byte_length;
        if (cfg_.enable_coalescing != 0u && first.opcode == OP_READ_SUBPAGE &&
            (first.flags & kSqFlagCoalescable) != 0u) {
            while (run_end_idx < batch.size() && (run_end_idx - pos) < kMaxCoalesceRunItems) {
                const GpuIoSqEntry &cand = batch[run_end_idx];
                if (cand.opcode != OP_READ_SUBPAGE || (cand.flags & kSqFlagCoalescable) == 0u ||
                    (cand.flags & kSqFlagAssembleExtended) != 0u || cand.fd != first.fd ||
                    cand.file_offset < run_start_off || cand.file_offset > run_end_off + kCoalesceMaxGapBytes) {
                    break;
                }
                const uint64_t next_end = std::max(run_end_off, cand.file_offset + cand.byte_length);
                if (next_end - run_start_off > kCoalesceMaxSpanBytes) break;
                run_end_off = next_end;
                ++run_end_idx;
            }
        }
        const size_t run_len = run_end_idx - pos;
        if (run_len >= 2u) {
            const uint64_t tot_c = session_coalesced_ios_.fetch_add(run_len - 1u, std::memory_order_acq_rel) + (run_len - 1u);
            __atomic_store_n(&h_hdr_->host_coalesced_ios, tot_c, __ATOMIC_RELEASE);
        }

        const uint32_t io_idx = pipe_->AcquireIoSlab(session_stop_req_, stop_worker_);
        if (io_idx == kInvalidSpanId) return;
        auto &slab = pipe_->io_slabs[io_idx];
        const uint64_t data_read_bytes = run_end_off - run_start_off;
        const uint64_t data_buf_cap = AlignUp4K(run_end_off - AlignDown4K(run_start_off));
        uint64_t data_prefix = 0ULL;
        int io_err = 0;
        bool ok = (data_buf_cap <= slab.cap) &&
                  ExecuteReadSpan(first.fd, run_start_off, data_read_bytes, slab.aligned, slab.cap,
                                  data_prefix, io_err);

        Lane3Job ljob{};
        ljob.kind = Lane3JobKind::kLegacyRead;
        ljob.io_slab_idx = io_idx;
        ljob.legacy_run_start = run_start_off;
        ljob.legacy_data_prefix = data_prefix;
        ljob.legacy_sqes.assign(batch.begin() + static_cast<ptrdiff_t>(pos),
                                batch.begin() + static_cast<ptrdiff_t>(run_end_idx));
        ljob.legacy_hdrs.resize(run_len);
        ljob.legacy_has_hdr.assign(run_len, 0u);
        ljob.legacy_val_bufs.resize(run_len);

        for (size_t k = 0u; ok && k < run_len; ++k) {
            const auto &sqe = ljob.legacy_sqes[k];
            if ((sqe.flags & kSqFlagPrependForBpHeader) != 0u) {
                if (sqe.item_id >= session_meta_.sp_to_rg.size() || sqe.col_idx >= session_meta_.num_payload_cols) {
                    ok = false; io_err = EINVAL; break;
                }
                const size_t midx = static_cast<size_t>(sqe.col_idx) * session_meta_.num_rgs + session_meta_.sp_to_rg[sqe.item_id];
                if (midx >= session_meta_.payload_chunk_file_offsets.size() ||
                    !ReadForBpHeaderCached(sqe.fd, session_meta_.payload_chunk_file_offsets[midx],
                                            ljob.legacy_hdrs[k].data(), io_err)) {
                    ok = false; if (io_err == 0) io_err = EINVAL; break;
                }
                ljob.legacy_has_hdr[k] = 1u;
            }
            if ((sqe.flags & kSqFlagHasValidSpan) != 0u && sqe.aux_len > 0u) {
                uint64_t vpfx = 0ULL;
                if (!read_into_scratch(ext->aux_bounce, sqe.fd, sqe.aux_u64, sqe.aux_len, vpfx, io_err)) {
                    ok = false; break;
                }
                ljob.legacy_val_bufs[k].assign(ext->aux_bounce.ptr + vpfx,
                                               ext->aux_bounce.ptr + vpfx + sqe.aux_len);
            }
        }

        if (!ok) {
            pipe_->ReleaseIoSlab(io_idx);
            if (io_err == 0) io_err = ENOBUFS;
            HandleAbort(io_err);
            for (const auto &e : ljob.legacy_sqes) {
                EmitCqe(e.opcode, e.item_id, e.slot_idx, e.col_idx, CQ_STATUS_ERROR, io_err, 0ULL);
            }
        } else {
            {
                std::lock_guard<std::mutex> lk(pipe_->lane3_mu);
                pipe_->lane3_queue.push_back(std::move(ljob));
            }
            pipe_->lane3_cv.notify_one();
        }
        pos = run_end_idx;
    }
}

void HostIoProxy::ProcessSpillBatch(const std::vector<GpuIoSqEntry> &batch) {
    if (batch.empty()) return;
    ProxyExtSessionState *ext = GetActiveExtState(this);
    if (session_aborted_.load(std::memory_order_acquire) ||
        __atomic_load_n(&h_hdr_->host_abort_flag, __ATOMIC_ACQUIRE) != 0u || ext == nullptr) {
        const int32_t err = session_last_errno_.load(std::memory_order_acquire);
        for (const auto &sqe : batch) {
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR,
                    err != 0 ? err : EIO, 0ULL);
        }
        return;
    }

    std::vector<GpuIoSqEntry> valid_sqes;
    std::vector<uint64_t> spill_ids;
    valid_sqes.reserve(batch.size());
    spill_ids.reserve(batch.size());
    for (const auto &sqe : batch) {
        if (sqe.byte_length == 0ULL || sqe.byte_length > (512ULL << 20) || sqe.dst_gpu_ptr == 0ULL) {
            HandleAbort(EINVAL);
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EINVAL, 0ULL);
            continue;
        }
        const uint64_t sid = (sqe.file_offset != 0ULL) ? sqe.file_offset : next_spill_id_++;
        if (!seen_spill_ids_.insert(sid).second) {
            HandleAbort(EEXIST);
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EEXIST, 0ULL);
            continue;
        }
        valid_sqes.push_back(sqe);
        spill_ids.push_back(sid);
    }
    if (valid_sqes.empty()) return;

    std::vector<uint32_t> xfer_slots;
    if (!pipe_->AcquireXferSlabs(valid_sqes.size(), xfer_slots, session_stop_req_, stop_worker_)) return;

    bool ok = true;
    int err = 0;
    for (size_t i = 0u; i < valid_sqes.size(); ++i) {
        auto &xs = pipe_->xfer_slabs[xfer_slots[i]];
        if (valid_sqes[i].byte_length > xs.cap) {
            ok = false; err = ENOBUFS; break;
        }
        if (hipMemcpyAsync(xs.aligned, reinterpret_cast<const void *>(valid_sqes[i].dst_gpu_ptr),
                           static_cast<size_t>(valid_sqes[i].byte_length), hipMemcpyDeviceToHost,
                           pipe_->s_spill_d2h) != hipSuccess) {
            (void)hipGetLastError(); ok = false; err = EIO; break;
        }
    }
    hipEvent_t batch_ev = pipe_->xfer_slabs[xfer_slots.back()].dma_ev;
    if (ok && hipEventRecord(batch_ev, pipe_->s_spill_d2h) != hipSuccess) {
        (void)hipGetLastError(); ok = false; err = EIO;
    }
    if (!ok) {
        tenzza::runtime::SyncStreamOnDevice(device_id_, pipe_->s_spill_d2h);
        HandleAbort(err != 0 ? err : EIO);
        for (const auto &sqe : valid_sqes) {
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR,
                    err != 0 ? err : EIO, 0ULL);
        }
        pipe_->ReleaseXferSlabs(xfer_slots);
        return;
    }

    SpillWriteJob sjob{std::move(valid_sqes), std::move(spill_ids), std::move(xfer_slots), batch_ev, ext};
    {
        std::lock_guard<std::mutex> lk(pipe_->spill_q_mu);
        ++pipe_->inflight_spill_jobs;
        pipe_->spill_queue.push_back(std::move(sjob));
    }
    pipe_->spill_q_cv.notify_one();
}

void HostIoProxy::ProcessUnspillBatch(const std::vector<GpuIoSqEntry> &batch) {
    if (batch.empty()) return;
    WaitForSpillWrites();

    ProxyExtSessionState *ext = GetActiveExtState(this);
    if (session_aborted_.load(std::memory_order_acquire) ||
        __atomic_load_n(&h_hdr_->host_abort_flag, __ATOMIC_ACQUIRE) != 0u || ext == nullptr) {
        const int32_t err = session_last_errno_.load(std::memory_order_acquire);
        for (const auto &sqe : batch) {
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR,
                    err != 0 ? err : EIO, 0ULL);
        }
        return;
    }

    std::vector<GpuIoSqEntry> valid_sqes;
    std::vector<uint64_t> valid_ids;
    std::vector<SpillSlabEntry> entries;
    valid_sqes.reserve(batch.size());
    valid_ids.reserve(batch.size());
    entries.reserve(batch.size());
    {
        std::lock_guard<std::mutex> slk(ext->spill_mu);
        for (const auto &sqe : batch) {
            const uint64_t sid = sqe.file_offset;
            auto it = ext->spill_entries.find(sid);
            if (it == ext->spill_entries.end() || sqe.dst_gpu_ptr == 0ULL ||
                (sqe.byte_length != 0ULL && sqe.byte_length < it->second.raw_bytes)) {
                if (it != ext->spill_entries.end()) ext->spill_entries.erase(it);
                HandleAbort(EINVAL);
                EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EINVAL, 0ULL);
                continue;
            }
            valid_sqes.push_back(sqe);
            valid_ids.push_back(sid);
            entries.push_back(it->second);
            ext->spill_entries.erase(it);
        }
    }
    if (valid_sqes.empty()) return;

    std::vector<Tier2ReadItem> t2_reads;
    t2_reads.reserve(valid_sqes.size() + kTier2ReadaheadMaxSlabs);
    uint64_t max_part_id = 0ULL;
    uint32_t max_seq_in_part = 0u;
    bool have_t2 = false;

    for (size_t i = 0u; i < entries.size(); ++i) {
        if (entries[i].tier == 1u) {
            have_t2 = true;
            const uint64_t pid = valid_ids[i] >> 32u;
            const uint32_t seq = static_cast<uint32_t>(valid_ids[i] & 0xFFFFFFFFULL);
            if (pid > max_part_id || (pid == max_part_id && seq > max_seq_in_part)) {
                max_part_id = pid; max_seq_in_part = seq;
            }
            if (!ext->readahead_cache.count(valid_ids[i])) {
                t2_reads.push_back(Tier2ReadItem{valid_ids[i], entries[i].location, entries[i].stored_bytes,
                                                 entries[i].aligned_bytes, static_cast<int32_t>(i)});
            }
        }
    }

    if (have_t2 && ext->spill_tmp_fd >= 0 && ext->readahead_bytes < kTier2ReadaheadBudgetBytes) {
        std::lock_guard<std::mutex> slk(ext->spill_mu);
        uint64_t ra_added = 0ULL;
        uint32_t ra_cnt = 0u;
        auto try_add_ra = [&](uint64_t nid) -> bool {
            if (ra_cnt >= kTier2ReadaheadMaxSlabs || ext->readahead_cache.count(nid)) return false;
            auto it = ext->spill_entries.find(nid);
            if (it == ext->spill_entries.end() || it->second.tier != 1u) return false;
            if (ext->readahead_bytes + ra_added + it->second.stored_bytes > kTier2ReadaheadBudgetBytes) return false;
            t2_reads.push_back(Tier2ReadItem{nid, it->second.location, it->second.stored_bytes, it->second.aligned_bytes, -1});
            ra_added += it->second.stored_bytes;
            ++ra_cnt;
            return true;
        };
        for (uint32_t s = 1u; s <= kTier2ReadaheadMaxSlabs && ra_cnt < kTier2ReadaheadMaxSlabs; ++s) {
            (void)try_add_ra((max_part_id << 32u) | static_cast<uint64_t>(max_seq_in_part + s));
        }
    }

    std::vector<const uint8_t *> batch_src_ptrs(valid_sqes.size(), nullptr);
    int io_err = 0;
    if (!t2_reads.empty()) {
        if (ext->spill_tmp_fd < 0) {
            io_err = EIO;
        } else {
            std::sort(t2_reads.begin(), t2_reads.end(),
                      [](const Tier2ReadItem &a, const Tier2ReadItem &b) { return a.file_off < b.file_off; });
            uint64_t total_read_buf = 0ULL;
            std::vector<uint64_t> buf_offs(t2_reads.size(), 0ULL);
            for (size_t k = 0u; k < t2_reads.size(); ++k) {
                buf_offs[k] = total_read_buf;
                total_read_buf += t2_reads[k].aligned_bytes;
            }
            if (!ext->spill_read_bounce.Ensure(static_cast<size_t>(total_read_buf))) {
                io_err = ENOMEM;
            } else {
                io_err = ExecuteTier2SpillReadChunks(
                    *ext, t2_reads, buf_offs, (uring_ != nullptr) ? &uring_->eng : nullptr, [this]() {
                        return session_aborted_.load(std::memory_order_acquire) ||
                               session_stop_req_.load(std::memory_order_acquire) ||
                               stop_worker_.load(std::memory_order_acquire);
                    });
                if (io_err == 0) {
                    for (size_t k = 0u; k < t2_reads.size(); ++k) {
                        const uint8_t *p = ext->spill_read_bounce.ptr + buf_offs[k];
                        if (t2_reads[k].batch_idx >= 0) {
                            batch_src_ptrs[static_cast<size_t>(t2_reads[k].batch_idx)] = p;
                        } else {
                            auto &vec = ext->readahead_cache[t2_reads[k].spill_id];
                            vec.assign(p, p + t2_reads[k].stored_bytes);
                            ext->readahead_bytes += vec.size();
                        }
                    }
                }
            }
        }
    }

    std::vector<uint64_t> consume_ra_ids;
    if (io_err == 0) {
        for (size_t i = 0u; i < entries.size(); ++i) {
            if (batch_src_ptrs[i] != nullptr) continue;
            if (entries[i].tier == 0u) {
                batch_src_ptrs[i] = ext->tier1_store.Ptr(entries[i].location, entries[i].stored_bytes);
                if (batch_src_ptrs[i] == nullptr) { io_err = EIO; break; }
            } else {
                auto rit = ext->readahead_cache.find(valid_ids[i]);
                if (rit == ext->readahead_cache.end() || rit->second.size() < entries[i].stored_bytes) {
                    io_err = EIO; break;
                }
                batch_src_ptrs[i] = rit->second.data();
                consume_ra_ids.push_back(valid_ids[i]);
            }
        }
    }
    if (io_err != 0) {
        HandleAbort(io_err);
        for (const auto &sqe : valid_sqes) {
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, io_err, 0ULL);
        }
        return;
    }

    std::vector<uint32_t> xfer_slots;
    if (!pipe_->AcquireXferSlabs(valid_sqes.size(), xfer_slots, session_stop_req_, stop_worker_)) return;

    std::vector<uint64_t> raw_bytes(valid_sqes.size(), 0ULL);
    for (size_t i = 0u; i < valid_sqes.size(); ++i) {
        raw_bytes[i] = entries[i].raw_bytes;
        if (entries[i].raw_bytes > pipe_->xfer_slabs[xfer_slots[i]].cap) {
            io_err = ENOBUFS; break;
        }
    }
    if (io_err == 0) {
        std::atomic<int> dec_err{0};
        pipe_->codec_pool.ParallelFor(valid_sqes.size(), [&](size_t i) {
            if (dec_err.load(std::memory_order_relaxed) != 0) return;
            uint8_t *dst = pipe_->xfer_slabs[xfer_slots[i]].aligned;
            if (entries[i].codec == TENZZA_CODEC_LZ4_RAW) {
                if (tenzza_cpu_block_decompress(TENZZA_CODEC_LZ4_RAW, batch_src_ptrs[i],
                                                entries[i].stored_bytes, dst,
                                                static_cast<uint32_t>(entries[i].raw_bytes),
                                                nullptr) != TENZZA_CODEC_OK) {
                    int exp = 0;
                    (void)dec_err.compare_exchange_strong(exp, EIO, std::memory_order_acq_rel);
                }
            } else {
                std::memcpy(dst, batch_src_ptrs[i], static_cast<size_t>(entries[i].raw_bytes));
            }
        });
        io_err = dec_err.load(std::memory_order_acquire);
    }

    for (uint64_t rid : consume_ra_ids) {
        auto rit = ext->readahead_cache.find(rid);
        if (rit != ext->readahead_cache.end()) {
            if (ext->readahead_bytes >= rit->second.size()) ext->readahead_bytes -= rit->second.size();
            ext->readahead_cache.erase(rit);
        }
    }
    if (io_err != 0) {
        pipe_->ReleaseXferSlabs(xfer_slots);
        HandleAbort(io_err);
        for (const auto &sqe : valid_sqes) {
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, io_err, 0ULL);
        }
        return;
    }

    Lane3Job ujob{};
    ujob.kind = Lane3JobKind::kUnspill;
    ujob.unspill_sqes = std::move(valid_sqes);
    ujob.unspill_xfer_slots = std::move(xfer_slots);
    ujob.unspill_raw_bytes = std::move(raw_bytes);
    {
        std::lock_guard<std::mutex> lk(pipe_->lane3_mu);
        pipe_->lane3_queue.push_back(std::move(ujob));
    }
    pipe_->lane3_cv.notify_one();
}

void HostIoProxy::WorkerLoop() {
    (void)hipSetDevice(device_id_);
    const uint32_t batch_cap = std::max<uint32_t>(cfg_.max_in_flight_ios, kDefaultMaxInFlightIos);
    std::vector<GpuIoSqEntry> read_batch, spill_batch, unspill_batch;
    read_batch.reserve(batch_cap);
    spill_batch.reserve(kMaxSpillBatchItems);
    unspill_batch.reserve(kMaxSpillBatchItems);

    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this]() {
                return stop_worker_.load(std::memory_order_acquire) || session_active_;
            });
            if (stop_worker_.load(std::memory_order_acquire)) break;
        }

        uint32_t idle_spins = 0u;
        while (true) {
            if (session_meta_.cancel_token_handle != 0ULL &&
                tenzza::runtime::IsCancelTokenTriggered(session_meta_.cancel_token_handle)) {
                HandleAbort(TENZZA_PRIM_ERR_CANCELLED);
            }

            read_batch.clear();
            spill_batch.clear();
            unspill_batch.clear();
            bool saw_shutdown = false, did_work = false, gathering = false;
            auto batch_first_ts = std::chrono::steady_clock::now();
            auto gap_start = batch_first_ts;

            while (read_batch.size() < batch_cap && spill_batch.size() < kMaxSpillBatchItems &&
                   unspill_batch.size() < kMaxSpillBatchItems) {
                const uint32_t idx = sq_head_local_ & ring_mask_;
                if (__atomic_load_n(&h_sq_[idx].ready, __ATOMIC_ACQUIRE) == 0u) {
                    if ((read_batch.empty() && spill_batch.empty() && unspill_batch.empty()) ||
                        session_aborted_.load(std::memory_order_acquire) ||
                        __atomic_load_n(&h_hdr_->host_abort_flag, __ATOMIC_ACQUIRE) != 0u ||
                        session_stop_req_.load(std::memory_order_acquire) ||
                        stop_worker_.load(std::memory_order_acquire)) {
                        break;
                    }
                    const auto now = std::chrono::steady_clock::now();
                    if (!gathering) { gap_start = now; gathering = true; }
                    const auto gap_us =
                        std::chrono::duration_cast<std::chrono::microseconds>(now - gap_start).count();
                    const auto total_us =
                        std::chrono::duration_cast<std::chrono::microseconds>(now - batch_first_ts).count();
                    if (!spill_batch.empty() || !unspill_batch.empty()) {
                        if (gap_us >= 10 || total_us >= 35) break;
                        std::this_thread::yield();
                        continue;
                    }
                    if (cfg_.enable_coalescing == 0u) break;
                    const bool only_rg = (read_batch[0].opcode == OP_READ_RG);
                    if ((only_rg && gap_us >= 20) || gap_us >= 45 || total_us >= 140) break;
                    std::this_thread::yield();
                    continue;
                }

                const GpuIoSqEntry sqe = h_sq_[idx];
                if (sqe.opcode == OP_SPILL_SLAB && (!read_batch.empty() || !unspill_batch.empty())) break;
                if (sqe.opcode == OP_UNSPILL_SLAB && (!read_batch.empty() || !spill_batch.empty())) break;
                if (sqe.opcode != OP_SPILL_SLAB && sqe.opcode != OP_UNSPILL_SLAB &&
                    sqe.opcode != OP_SHUTDOWN && (!spill_batch.empty() || !unspill_batch.empty())) {
                    break;
                }

                __atomic_store_n(&h_sq_[idx].ready, 0u, __ATOMIC_RELEASE);
                ++sq_head_local_;
                __atomic_store_n(&h_hdr_->sq_head, sq_head_local_, __ATOMIC_RELEASE);
                if (!did_work) batch_first_ts = std::chrono::steady_clock::now();
                did_work = true;
                gathering = false;

                if (sqe.opcode == OP_SHUTDOWN) {
                    saw_shutdown = true;
                    EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_OK, 0, 0ULL);
                    break;
                }
                if (sqe.opcode == OP_SPILL_SLAB) spill_batch.push_back(sqe);
                else if (sqe.opcode == OP_UNSPILL_SLAB) unspill_batch.push_back(sqe);
                else read_batch.push_back(sqe);
            }

            if (!read_batch.empty()) { ProcessReadBatch(read_batch); read_batch.clear(); }
            if (!spill_batch.empty()) { ProcessSpillBatch(spill_batch); spill_batch.clear(); }
            if (!unspill_batch.empty()) { ProcessUnspillBatch(unspill_batch); unspill_batch.clear(); }

            if (saw_shutdown || session_stop_req_.load(std::memory_order_acquire) ||
                stop_worker_.load(std::memory_order_acquire)) {
                WaitForSpillWrites();
                WaitForLane3Barrier();
                break;
            }
            if (!did_work) {
                if (idle_spins < 64u) { ++idle_spins; std::this_thread::yield(); }
                else std::this_thread::sleep_for(std::chrono::microseconds(25));
            } else {
                idle_spins = 0u;
            }
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            session_active_ = false;
            session_quiesced_ = true;
        }
        cv_.notify_all();
    }
}

} // namespace tenzza::pipeline::gpu_sched
