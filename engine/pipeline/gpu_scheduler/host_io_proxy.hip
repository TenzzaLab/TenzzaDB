// SPDX-License-Identifier: Apache-2.0
// Pluggable Coalescing Host I/O & Async DMA Proxy for TenzzaDB GPU-Based Scheduler.
// Supports Linux raw io_uring (with O_DIRECT + EINVAL buffered fallback), pread fallback,
// optional cuFile GDS probe, adjacent sub-page coalescing, multi-span & outer-decompressed
// sub-page assembly across all 6 TzdbSubPageLayoutKind layouts, and unified spill backing.
// Portable across NVIDIA CUDA and AMD ROCm HIP (zero raw cuda* APIs, zero stream-0 sync).

#include "pipeline/gpu_scheduler/host_io_proxy.hpp"
#include "pipeline/gpu_scheduler/io_uring_batch.hpp"
#include "pipeline/gpu_scheduler/subpage_decode.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "tenzza_storage_api.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits>
#include <unistd.h>

namespace tenzza::pipeline::gpu_sched {

namespace {

constexpr uint64_t kAlign4K = kIoAlign4K;
constexpr uint64_t kDefaultStagingSlotBytes = 2ULL << 20;
constexpr uint64_t kMaxStagingSlotBytes = 64ULL << 20;
constexpr uint32_t kMaxStagingSlots = 32u;
constexpr uint32_t kMinStagingSlots = 4u;
constexpr uint32_t kMaxCoalesceRunItems = 16u;
constexpr uint64_t kMaxExtSubBatchRawBytes = 32ULL << 20;
constexpr uint64_t kStagingSoftFlushBytes = 1ULL << 20;
constexpr uint32_t kInvalidSpanId = 0xFFFFFFFFu;

inline uint64_t AlignDown4K(uint64_t v) noexcept {
    return IoAlignDown4K(v);
}

inline uint64_t AlignUp4K(uint64_t v) noexcept {
    return IoAlignUp4K(v);
}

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
    reg.active_state.erase(proxy);
}

struct HostIoProxy::UringState {
    IoUringBatchEngine eng;

    bool Init(uint32_t depth) { return eng.Init(depth); }
    void Close() { eng.Close(); }
    bool Ready() const noexcept { return eng.Ready(); }
    int ReadSync(int fd, void *buf, uint32_t len, uint64_t off, ssize_t &got_out) {
        return eng.ReadSync(fd, buf, len, off, got_out);
    }
};

bool HostIoProxy::ProbeIoUring() noexcept {
#ifdef TENZZA_GPUSCHED_HAS_IO_URING
    struct io_uring_params p{};
    const int fd = static_cast<int>(::syscall(SYS_io_uring_setup, 16u, &p));
    if (fd >= 0) {
        ::close(fd);
        return true;
    }
    return false;
#else
    return false;
#endif
}

bool HostIoProxy::ProbeGds(int32_t device_id) noexcept {
    return tenzza_lakehouse_io_probe_transport(device_id) ==
           static_cast<int32_t>(TENZZA_IO_TRANSPORT_GDS_CUFILE);
}

HostIoProxy::HostIoProxy() = default;

HostIoProxy::~HostIoProxy() {
    Shutdown();
}

int32_t HostIoProxy::Init(int32_t device_id, const TenzzaGpuSchedulerConfig &cfg) {
    if (initialized_) return TENZZA_PRIM_OK;
    device_id_ = device_id;
    cfg_ = cfg;

    // Floor to kDefaultSqRingCapacity (2048 -> ~192 KiB < 256 KiB Spec cap) and
    // kDefaultMaxInFlightIos (256) so callers passing legacy defaults (1024/64) still feed
    // multi-RG coalesced io_uring batches without changing external adapter configs.
    const uint32_t req_cap = (cfg_.sq_ring_capacity == 0u) ? kDefaultSqRingCapacity : cfg_.sq_ring_capacity;
    uint32_t cap = NextPow2U32(std::max<uint32_t>(req_cap, kDefaultSqRingCapacity));
    if (cap > kMaxSqRingCapacity) cap = kMaxSqRingCapacity;
    ring_cap_ = cap;
    ring_mask_ = cap - 1u;

    if (cfg_.max_in_flight_ios < kDefaultMaxInFlightIos) {
        cfg_.max_in_flight_ios = kDefaultMaxInFlightIos;
    }
    if (cfg_.max_in_flight_ios > 512u) cfg_.max_in_flight_ios = 512u;
    if (cfg_.host_spill_cap_bytes == 0ULL) cfg_.host_spill_cap_bytes = 256ULL << 20;
    if (cfg_.spill_temp_dir != nullptr && cfg_.spill_temp_dir[0] != '\0') {
        spill_dir_ = cfg_.spill_temp_dir;
    } else {
        const char *env_dir = std::getenv("TENZZA_SPILL_DIR");
        if (env_dir != nullptr && env_dir[0] != '\0') {
            spill_dir_ = env_dir;
        } else {
            spill_dir_ = "/tmp";
        }
    }

    tenzza::runtime::ScopedFenceDeviceGuard dev_guard(device_id_);
    if (!dev_guard.ok) return TENZZA_PRIM_ERR_INVALID_ARG;

    if (hipHostMalloc(&h_hdr_, sizeof(MappedRingHeader), hipHostMallocMapped) != hipSuccess ||
        h_hdr_ == nullptr ||
        hipHostMalloc(&h_sq_, static_cast<size_t>(ring_cap_) * sizeof(GpuIoSqEntry),
                      hipHostMallocMapped) != hipSuccess ||
        h_sq_ == nullptr ||
        hipHostMalloc(&h_cq_, static_cast<size_t>(ring_cap_) * sizeof(GpuIoCqEntry),
                      hipHostMallocMapped) != hipSuccess ||
        h_cq_ == nullptr) {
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

    if (hipStreamCreateWithFlags(&s_dma_, hipStreamNonBlocking) != hipSuccess || s_dma_ == nullptr) {
        (void)hipGetLastError();
        Shutdown();
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    uring_ = new UringState();
    const uint32_t uring_depth = NextPow2U32(std::max<uint32_t>(256u, cfg_.max_in_flight_ios));
    if (uring_->Init(uring_depth)) {
        transport_kind_ = TENZZA_GPUSCHED_TRANSPORT_IO_URING;
    } else {
        transport_kind_ = TENZZA_GPUSCHED_TRANSPORT_PREAD;
    }

    stop_worker_.store(false, std::memory_order_release);
    session_active_ = false;
    session_stop_req_.store(false, std::memory_order_release);
    session_quiesced_ = true;
    initialized_ = true;
    worker_ = std::thread(&HostIoProxy::WorkerLoop, this);
    return TENZZA_PRIM_OK;
}

void HostIoProxy::Shutdown() {
    if (worker_.joinable()) {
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
        worker_.join();
    }

    ClearProxyExtendedMeta(this);
    ClearSessionCaches();
    ReleaseAllSpillRecords();

    tenzza::runtime::ScopedFenceDeviceGuard dev_guard(device_id_);
    if (s_dma_ != nullptr) {
        tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);
    }
    ReleaseStagingPool();

    if (s_dma_ != nullptr) {
        (void)hipStreamDestroy(s_dma_);
        s_dma_ = nullptr;
    }
    if (uring_ != nullptr) {
        uring_->Close();
        delete uring_;
        uring_ = nullptr;
    }
    if (h_cq_ != nullptr) {
        (void)hipHostFree(h_cq_);
        h_cq_ = nullptr;
        d_cq_ = nullptr;
    }
    if (h_sq_ != nullptr) {
        (void)hipHostFree(h_sq_);
        h_sq_ = nullptr;
        d_sq_ = nullptr;
    }
    if (h_hdr_ != nullptr) {
        (void)hipHostFree(h_hdr_);
        h_hdr_ = nullptr;
        d_hdr_ = nullptr;
    }
    initialized_ = false;
}

int32_t HostIoProxy::EnsureStagingPool(uint64_t min_slot_bytes) {
    const uint64_t need_bytes = AlignUp4K(
        std::max<uint64_t>(kDefaultStagingSlotBytes, min_slot_bytes + 65536ULL));
    if (need_bytes > kMaxStagingSlotBytes) {
        return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    }
    if (staging_base_ != nullptr && staging_slot_bytes_ >= need_bytes) {
        return TENZZA_PRIM_OK;
    }

    ReleaseStagingPool();
    tenzza::runtime::ScopedFenceDeviceGuard dev_guard(device_id_);
    if (!dev_guard.ok) return TENZZA_PRIM_ERR_INVALID_ARG;

    uint32_t count = std::min<uint32_t>(cfg_.max_in_flight_ios, kMaxStagingSlots);
    if (count < kMinStagingSlots) count = kMinStagingSlots;
    while (count > kMinStagingSlots && static_cast<uint64_t>(count) * need_bytes > (64ULL << 20)) {
        count /= 2u;
    }

    while (count >= 2u) {
        const size_t total = static_cast<size_t>(count) * static_cast<size_t>(need_bytes) + kAlign4K;
        if (hipHostMalloc(&staging_base_, total, hipHostMallocDefault) == hipSuccess &&
            staging_base_ != nullptr) {
            break;
        }
        (void)hipGetLastError();
        staging_base_ = nullptr;
        count /= 2u;
    }
    if (staging_base_ == nullptr) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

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
        if (slot.dma_ev != nullptr) {
            (void)hipEventDestroy(slot.dma_ev);
            slot.dma_ev = nullptr;
        }
    }
    staging_slots_.clear();
    free_staging_.clear();
    dma_pending_.clear();
    if (staging_base_ != nullptr) {
        (void)hipHostFree(staging_base_);
        staging_base_ = nullptr;
    }
    staging_slot_bytes_ = 0ULL;
    staging_slot_count_ = 0u;
}

void HostIoProxy::ClearSessionCaches() {
    for (const auto &kv : buffered_fds_) {
        if (kv.second >= 0) {
            ::close(kv.second);
        }
    }
    buffered_fds_.clear();
    for_bp_hdr_cache_.clear();
}

void HostIoProxy::ReleaseAllSpillRecords() {
    for (auto &kv : spill_records_) {
        if (kv.second.pinned_buf != nullptr) {
            (void)hipHostFree(kv.second.pinned_buf);
            kv.second.pinned_buf = nullptr;
        }
        if (kv.second.tmp_fd >= 0) {
            ::close(kv.second.tmp_fd);
            kv.second.tmp_fd = -1;
        }
    }
    spill_records_.clear();
    pinned_spill_used_ = 0ULL;
    if (ProxyExtSessionState *ext = GetActiveExtState(this)) {
        ext->CloseSpillFile();
    }
}

int32_t HostIoProxy::BeginQuerySession(const ProxySessionMeta &meta) {
    if (!initialized_) return TENZZA_PRIM_ERR_INVALID_ARG;
    const int32_t st_rc = EnsureStagingPool(meta.min_staging_slot_bytes);
    if (st_rc != TENZZA_PRIM_OK) return st_rc;

    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return session_quiesced_; });

        ClearSessionCaches();
        ReleaseAllSpillRecords();

        // Bind any staged ProxyExtendedMeta into per-session state before waking worker.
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
        session_coalesced_ios_ = 0ULL;
        session_spill_bytes_ = 0ULL;
        session_unspill_bytes_ = 0ULL;
        session_io_errors_ = 0u;
        session_last_errno_ = 0;
        session_aborted_ = false;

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
        std::unique_lock<std::mutex> lk(mu_);
        session_stop_req_.store(true, std::memory_order_release);
        cv_.notify_all();
        cv_.wait(lk, [this]() { return session_quiesced_; });
        summary.coalesced_ios = session_coalesced_ios_;
        summary.spill_bytes = session_spill_bytes_;
        summary.unspill_bytes = session_unspill_bytes_;
        summary.io_error_count = session_io_errors_;
        summary.last_host_errno = session_last_errno_;
        summary.aborted = session_aborted_;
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
    if ((fl & O_DIRECT) == 0) {
        return -1;
    }
#else
    return -1;
#endif
    char proc_path[64];
    std::snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", fd);
    const int bfd = ::open(proc_path, O_RDONLY);
    if (bfd >= 0) {
        buffered_fds_[fd] = bfd;
    }
    return bfd;
}

bool HostIoProxy::ExecuteReadSpan(int fd, uint64_t file_off, uint64_t byte_len,
                                  uint8_t *dst_aligned, uint64_t dst_cap,
                                  uint64_t &prefix_out, int &err_out) {
    prefix_out = 0ULL;
    err_out = 0;
    if (fd < 0) {
        err_out = EBADF;
        return false;
    }
    if (byte_len == 0ULL) return true;
    if (!IsValidIoRange(file_off, byte_len)) {
        err_out = EINVAL;
        return false;
    }

    const uint64_t aligned_off = AlignDown4K(file_off);
    const uint64_t prefix = file_off - aligned_off;
    const uint64_t aligned_len = AlignUp4K(prefix + byte_len);
    if (aligned_len > dst_cap) {
        err_out = ENOBUFS;
        return false;
    }

    auto read_once = [&](int target_fd, uint64_t off, uint64_t len, uint8_t *buf,
                         ssize_t &got) -> int {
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
    uint64_t cur_off = aligned_off;
    uint64_t cur_len = aligned_len;
    uint64_t target_min = prefix + byte_len;
    uint64_t filled = 0ULL;
    bool switched_buffered = false;

    while (filled < target_min) {
        ssize_t got = 0;
        const int rc = read_once(active_fd, cur_off + filled, cur_len - filled,
                                 dst_aligned + filled, got);
        if (rc == 0) {
            if (got <= 0) {
                err_out = EIO;
                return false;
            }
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

bool HostIoProxy::ReadForBpHeaderCached(int fd, uint64_t chunk_off, uint8_t out_hdr[24],
                                        int &err_out) {
    const ForBpHdrKey key{fd, chunk_off};
    auto it = for_bp_hdr_cache_.find(key);
    if (it != for_bp_hdr_cache_.end()) {
        std::memcpy(out_hdr, it->second.data(), 24u);
        return true;
    }
    alignas(4096) uint8_t tmp_page[8192];
    uint64_t prefix = 0ULL;
    if (!ExecuteReadSpan(fd, chunk_off, 24ULL, tmp_page, sizeof(tmp_page), prefix, err_out)) {
        return false;
    }
    std::array<uint8_t, 24> cached{};
    std::memcpy(cached.data(), tmp_page + prefix, 24u);
    for_bp_hdr_cache_[key] = cached;
    std::memcpy(out_hdr, cached.data(), 24u);
    return true;
}

void HostIoProxy::EmitCqe(uint32_t opcode, uint32_t item_id, uint32_t slot_idx, uint32_t col_idx,
                          uint32_t status, int32_t err_code, uint64_t bytes_done) {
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
    if (!session_aborted_) {
        session_aborted_ = true;
        session_last_errno_ = err_code;
    }
    if (err_code != TENZZA_PRIM_ERR_CANCELLED) {
        ++session_io_errors_;
        __atomic_store_n(&h_hdr_->host_io_errors, session_io_errors_, __ATOMIC_RELEASE);
    }
    SignalAbort(err_code);
}

void HostIoProxy::PollCompletedDmas() {
    while (!dma_pending_.empty()) {
        const uint32_t sidx = dma_pending_.front();
        const hipError_t q = hipEventQuery(staging_slots_[sidx].dma_ev);
        if (q == hipSuccess) {
            dma_pending_.erase(dma_pending_.begin());
            auto &slot = staging_slots_[sidx];
            for (size_t i = 0u; i < slot.pending_cqes.size(); ++i) {
                const auto &sqe = slot.pending_cqes[i];
                EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx,
                        CQ_STATUS_OK, 0, slot.pending_bytes[i]);
            }
            slot.pending_cqes.clear();
            slot.pending_bytes.clear();
            free_staging_.push_back(sidx);
        } else if (q == hipErrorNotReady) {
            ClearHipNotReadyLastError();
            break;
        } else {
            (void)hipGetLastError();
            dma_pending_.erase(dma_pending_.begin());
            HandleAbort(EIO);
            auto &slot = staging_slots_[sidx];
            for (const auto &sqe : slot.pending_cqes) {
                EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx,
                        CQ_STATUS_ERROR, EIO, 0ULL);
            }
            slot.pending_cqes.clear();
            slot.pending_bytes.clear();
            free_staging_.push_back(sidx);
        }
    }
}

void HostIoProxy::DrainAllDmas() {
    if (s_dma_ != nullptr) {
        tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);
    }
    for (uint32_t sidx : dma_pending_) {
        staging_slots_[sidx].pending_cqes.clear();
        staging_slots_[sidx].pending_bytes.clear();
        free_staging_.push_back(sidx);
    }
    dma_pending_.clear();
}

void HostIoProxy::ProcessReadBatch(std::vector<GpuIoSqEntry> &batch) {
    if (batch.empty()) return;

    ProxyExtSessionState *ext = GetActiveExtState(this);
    const bool ext_ready = (ext != nullptr && ext->active);

    // Helper: read an arbitrary span into AlignedIoScratch (grows 4K-aligned as needed).
    auto read_into_scratch = [&](AlignedIoScratch &sc, int fd, uint64_t foff, uint64_t len,
                                 uint64_t &prefix_out, int &err_out) -> bool {
        if (fd < 0) {
            err_out = EBADF;
            return false;
        }
        if (len == 0ULL) {
            prefix_out = 0ULL;
            err_out = 0;
            return true;
        }
        if (!IsValidIoRange(foff, len)) {
            err_out = EINVAL;
            return false;
        }
        const uint64_t need = AlignUp4K((foff - AlignDown4K(foff)) + len);
        if (!sc.Ensure(static_cast<size_t>(need))) {
            err_out = ENOMEM;
            return false;
        }
        return ExecuteReadSpan(fd, foff, len, sc.ptr, sc.cap, prefix_out, err_out);
    };

    // Helper: look up extended chunk metadata & destination slot capacity for an SQE.
    auto lookup_ext_sqe = [&](const GpuIoSqEntry &sqe,
                              const ProxyChunkAssemblyMeta *&cm_out,
                              uint64_t &slot_cap_out,
                              uint32_t &sp_local_out,
                              uint32_t &sp_rows_out,
                              uint32_t &sp_row_start_out) -> bool {
        cm_out = nullptr;
        slot_cap_out = 0ULL;
        sp_local_out = 0u;
        sp_rows_out = 0u;
        sp_row_start_out = 0u;
        if (!ext_ready) return false;
        if (sqe.opcode == OP_READ_RG) {
            if (sqe.col_idx >= ext->meta.num_filter_cols || sqe.item_id >= ext->meta.num_rgs) {
                return false;
            }
            cm_out = &ext->meta.filter_chunks[static_cast<size_t>(sqe.col_idx) * ext->meta.num_rgs +
                                              sqe.item_id];
            slot_cap_out = ext->meta.filter_col_slot_caps[sqe.col_idx];
            sp_rows_out = cm_out->row_count;
            return true;
        }
        if (sqe.opcode == OP_READ_SUBPAGE) {
            if (sqe.col_idx >= ext->meta.num_payload_cols ||
                sqe.item_id >= ext->meta.sp_to_rg.size()) {
                return false;
            }
            const uint32_t rg = ext->meta.sp_to_rg[sqe.item_id];
            if (rg >= ext->meta.num_rgs) return false;
            cm_out = &ext->meta.payload_chunks[static_cast<size_t>(sqe.col_idx) * ext->meta.num_rgs +
                                               rg];
            slot_cap_out = ext->meta.payload_col_slot_caps[sqe.col_idx];
            sp_local_out = ext->meta.sp_to_local[sqe.item_id];
            sp_rows_out = ext->meta.sp_to_rows[sqe.item_id];
            sp_row_start_out = ext->meta.sp_to_row_start[sqe.item_id];
            return true;
        }
        return false;
    };

    // Only pre-sort batch for legacy non-extended coalescable SQEs; extended SQEs keep arrival
    // order for low-latency DMA completion while physical disk spans are sorted/coalesced below.
    bool has_legacy_coal = false;
    if (cfg_.enable_coalescing != 0u && batch.size() > 1u) {
        for (const auto &e : batch) {
            if (e.opcode == OP_READ_SUBPAGE && (e.flags & kSqFlagCoalescable) != 0u &&
                (!ext_ready || (e.flags & kSqFlagAssembleExtended) == 0u)) {
                has_legacy_coal = true;
                break;
            }
        }
    }
    if (has_legacy_coal) {
        std::stable_sort(batch.begin(), batch.end(),
                         [](const GpuIoSqEntry &a, const GpuIoSqEntry &b) {
                             const bool ac = (a.opcode == OP_READ_SUBPAGE) &&
                                             ((a.flags & kSqFlagCoalescable) != 0u);
                             const bool bc = (b.opcode == OP_READ_SUBPAGE) &&
                                             ((b.flags & kSqFlagCoalescable) != 0u);
                             if (ac != bc) return ac > bc;
                             if (!ac) return false;
                             if (a.fd != b.fd) return a.fd < b.fd;
                             return a.file_offset < b.file_offset;
                         });
    }

    auto get_bfd = [this](int fd) -> int { return GetBufferedFd(fd); };
    auto should_abort = [this]() -> bool {
        if (session_aborted_ ||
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
        if (session_aborted_ || __atomic_load_n(&h_hdr_->host_abort_flag, __ATOMIC_ACQUIRE) != 0u) {
            const int32_t err = (session_last_errno_ != 0) ? session_last_errno_ : EIO;
            for (size_t k = pos; k < batch.size(); ++k) {
                EmitCqe(batch[k].opcode, batch[k].item_id, batch[k].slot_idx, batch[k].col_idx,
                        CQ_STATUS_ERROR, err, 0ULL);
            }
            return;
        }

        const GpuIoSqEntry &first = batch[pos];
        const bool is_ext = ext_ready && ((first.flags & kSqFlagAssembleExtended) != 0u);

        // ====================================================================
        // Unified Batched Extended Assembly Path (All 6 Layouts + Outer Codecs)
        // Collects physical spans across the entire sub-batch, coalesces adjacent
        // spans (incl. PLANAR_INNER planes & headers), submits via async io_uring,
        // then assembles & streams pipelined H2D DMAs without blocking on I/O.
        // ====================================================================
        if (is_ext) {
            struct ExtSqePlan {
                const ProxyChunkAssemblyMeta *cm = nullptr;
                uint64_t slot_cap = 0ULL;
                uint32_t sp_local = 0u;
                uint32_t sp_rows = 0u;
                uint32_t sp_row_start = 0u;
                uint8_t eff_layout = TZDB_SP_LAYOUT_WHOLE_RG;
                uint8_t planes = 0u;
                uint32_t span0 = kInvalidSpanId;
                uint32_t span1 = kInvalidSpanId;
                uint32_t val_span = kInvalidSpanId;
                uint32_t plane_spans[8] = {
                    kInvalidSpanId, kInvalidSpanId, kInvalidSpanId, kInvalidSpanId,
                    kInvalidSpanId, kInvalidSpanId, kInvalidSpanId, kInvalidSpanId};
            };

            std::vector<ExtSqePlan> plans;
            plans.reserve(batch.size() - pos);
            uint64_t est_raw_bytes = 0ULL;
            size_t run_end_idx = pos;
            bool run_ok = true;
            int fail_err = 0;

            while (run_end_idx < batch.size()) {
                const GpuIoSqEntry &cand = batch[run_end_idx];
                if ((cand.flags & kSqFlagAssembleExtended) == 0u) break;
                ExtSqePlan pl{};
                if (!lookup_ext_sqe(cand, pl.cm, pl.slot_cap, pl.sp_local, pl.sp_rows,
                                    pl.sp_row_start)) {
                    if (plans.empty()) {
                        run_ok = false;
                        fail_err = EINVAL;
                        ++run_end_idx;
                    }
                    break;
                }
                pl.eff_layout = (cand.opcode == OP_READ_RG)
                                    ? static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG)
                                    : pl.cm->eff_layout_kind;
                uint64_t item_est = 0ULL;
                if (pl.cm->validity_mode != TZDB_VAL_ALL_NULL) {
                    if (pl.eff_layout == TZDB_SP_LAYOUT_WHOLE_RG) {
                        item_est = pl.cm->compressed_bytes;
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER ||
                               pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
                        const uint32_t np = (pl.cm->subpage_entry.flags >> 8u) & 0xFFu;
                        item_est = static_cast<uint64_t>(np) * pl.sp_rows + 4096ULL;
                    } else {
                        item_est = cand.byte_length + 4096ULL;
                    }
                }
                if (!plans.empty() && est_raw_bytes + item_est > kMaxExtSubBatchRawBytes) {
                    break;
                }
                est_raw_bytes += item_est;
                plans.push_back(pl);
                ++run_end_idx;
            }

            const size_t run_len = run_end_idx - pos;

            // --- Pass 1: Batch-read any uncached TZMB outer frame headers ---
            if (run_ok) {
                struct PendingOuterHdr {
                    ChunkCacheKey key;
                    const ProxyChunkAssemblyMeta *cm;
                    uint64_t init_len;
                    uint32_t span_id;
                };
                std::vector<LogicalSpanReq> p1_spans;
                std::vector<PendingOuterHdr> p1_items;
                std::unordered_map<ChunkCacheKey, uint32_t, ChunkCacheKeyHash> p1_seen;

                for (size_t i = 0u; i < run_len; ++i) {
                    const auto &pl = plans[i];
                    const auto &cm = *pl.cm;
                    if (cm.fd < 0) {
                        run_ok = false;
                        fail_err = EBADF;
                        break;
                    }
                    if (cm.validity_mode == TZDB_VAL_ALL_NULL) continue;
                    const bool needs_outer =
                        (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) ||
                        (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) ||
                        (pl.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT &&
                         cm.outer_codec != TENZZA_CODEC_NONE);
                    if (!needs_outer) continue;
                    const ChunkCacheKey key{cm.fd, cm.file_offset};
                    if (ext->outer_cache.find(key) != ext->outer_cache.end() ||
                        p1_seen.find(key) != p1_seen.end()) {
                        continue;
                    }
                    const uint32_t sp0 = cm.subpage_entry.sp_offsets[0];
                    const uint64_t init_len =
                        (sp0 >= sizeof(TzdbOuterFrameHeader) && sp0 <= cm.compressed_bytes)
                            ? static_cast<uint64_t>(sp0)
                            : static_cast<uint64_t>(cm.compressed_bytes);
                    if (init_len < sizeof(TzdbOuterFrameHeader)) {
                        run_ok = false;
                        fail_err = EIO;
                        break;
                    }
                    const uint32_t sid = static_cast<uint32_t>(p1_spans.size());
                    p1_spans.push_back(LogicalSpanReq{cm.fd, cm.file_offset, init_len,
                                                      kInvalidSpanId, 0u});
                    p1_seen.emplace(key, sid);
                    p1_items.push_back(PendingOuterHdr{key, &cm, init_len, sid});
                }

                if (run_ok && !p1_spans.empty()) {
                    std::vector<ResolvedSpanLoc> p1_res;
                    std::vector<MergedPhysicalSpan> p1_merged;
                    uint64_t p1_coal = 0ULL;
                    if (!PlanAndExecutePhysicalSpans(p1_spans, cfg_.enable_coalescing != 0u,
                                                     ext->aux_bounce, uring_eng, get_bfd,
                                                     should_abort, p1_res, p1_merged, p1_coal,
                                                     fail_err)) {
                        run_ok = false;
                    }
                    for (size_t j = 0u; run_ok && j < p1_items.size(); ++j) {
                        const auto &item = p1_items[j];
                        const auto &cm = *item.cm;
                        const auto &loc = p1_res[item.span_id];
                        const uint8_t *raw =
                            ext->aux_bounce.ptr + p1_merged[loc.merged_idx].buf_off +
                            loc.offset_in_merged;
                        uint64_t avail_len = item.init_len;

                        CachedOuterChunkInfo info{};
                        std::memcpy(&info.fhdr, raw, sizeof(info.fhdr));
                        if (info.fhdr.magic != TZDB_OUTER_FRAME_MAGIC ||
                            info.fhdr.num_blocks == 0u) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        const uint64_t hdr_total =
                            sizeof(TzdbOuterFrameHeader) +
                            static_cast<uint64_t>(info.fhdr.num_blocks) *
                                sizeof(TzdbOuterBlockDesc);
                        if (hdr_total > cm.compressed_bytes) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        if (hdr_total > avail_len) {
                            uint64_t pfx = 0ULL;
                            if (!read_into_scratch(ext->io_bounce, cm.fd, cm.file_offset,
                                                   hdr_total, pfx, fail_err)) {
                                run_ok = false;
                                break;
                            }
                            raw = ext->io_bounce.ptr + pfx;
                            avail_len = hdr_total;
                        }
                        info.blocks.resize(info.fhdr.num_blocks);
                        std::memcpy(info.blocks.data(), raw + sizeof(TzdbOuterFrameHeader),
                                    static_cast<size_t>(info.fhdr.num_blocks) *
                                        sizeof(TzdbOuterBlockDesc));
                        if (!ValidateOuterFrameBlocks(info.fhdr, info.blocks, cm.compressed_bytes,
                                                      cm.uncompressed_bytes, hdr_total)) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        info.pay_base_file_off = cm.file_offset + hdr_total;
                        info.first_sp_blk = cm.subpage_entry.aux_u32;
                        if (info.first_sp_blk > info.fhdr.num_blocks) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        uint64_t lead_end_rel = hdr_total;
                        uint64_t lead_uncomp_total = 0ULL;
                        for (uint32_t b = 0u; b < info.first_sp_blk; ++b) {
                            const uint64_t bend =
                                hdr_total + static_cast<uint64_t>(info.blocks[b].payload_offset) +
                                static_cast<uint64_t>(info.blocks[b].compressed_bytes);
                            if (bend > lead_end_rel) lead_end_rel = bend;
                            lead_uncomp_total += info.blocks[b].uncompressed_bytes;
                        }
                        if (lead_end_rel > avail_len) {
                            uint64_t pfx = 0ULL;
                            if (!read_into_scratch(ext->io_bounce, cm.fd, cm.file_offset,
                                                   lead_end_rel, pfx, fail_err)) {
                                run_ok = false;
                                break;
                            }
                            raw = ext->io_bounce.ptr + pfx;
                        }
                        info.decompressed_header.resize(static_cast<size_t>(lead_uncomp_total));
                        uint64_t dst_off = 0ULL;
                        for (uint32_t b = 0u; b < info.first_sp_blk; ++b) {
                            const auto &bd = info.blocks[b];
                            if (!DecompressOuterBlock(bd.codec,
                                                      raw + hdr_total + bd.payload_offset,
                                                      bd.compressed_bytes,
                                                      info.decompressed_header.data() + dst_off,
                                                      bd.uncompressed_bytes, s_dma_, fail_err)) {
                                run_ok = false;
                                break;
                            }
                            dst_off += bd.uncompressed_bytes;
                        }
                        if (!run_ok) break;
                        if (cm.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
                            !info.decompressed_header.empty()) {
                            if (!ExpandVarcharDictSubstreamHeaderIfNeeded(
                                    info.decompressed_header)) {
                                run_ok = false;
                                fail_err = EIO;
                                break;
                            }
                        }
                        if (CodecHasTrailingValidityBitmask(cm.inner_codec, cm.validity_mode) &&
                            (cm.subpage_entry.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) != 0u) {
                            info.has_outer_val_block = true;
                            info.val_block_idx = info.fhdr.num_blocks - 1u;
                        }
                        ext->outer_cache.emplace(item.key, std::move(info));
                    }
                }
            }

            // --- Pass 2: Collect all physical spans across the entire sub-batch, coalesce & read ---
            struct PendingInnerHdr {
                ChunkCacheKey key;
                uint8_t inner_codec;
                uint32_t hbytes;
                uint32_t span_id;
            };
            struct PendingOuterVal {
                ChunkCacheKey key;
                uint32_t rg_row_count;
                uint32_t span_id;
            };
            std::vector<LogicalSpanReq> p2_spans;
            std::vector<PendingInnerHdr> p2_inner_hdrs;
            std::unordered_map<ChunkCacheKey, uint32_t, ChunkCacheKeyHash> p2_inner_seen;
            std::vector<PendingOuterVal> p2_outer_vals;
            std::unordered_map<ChunkCacheKey, uint32_t, ChunkCacheKeyHash> p2_oval_seen;
            std::vector<ResolvedSpanLoc> p2_res;
            std::vector<MergedPhysicalSpan> p2_merged;

            if (run_ok) {
                p2_spans.reserve(run_len * 4u);
                auto add_span = [&](int fd, uint64_t off, uint64_t len, uint32_t sqe_i,
                                    uint8_t is_sp_data) -> uint32_t {
                    if (len == 0ULL) return kInvalidSpanId;
                    const uint32_t sid = static_cast<uint32_t>(p2_spans.size());
                    p2_spans.push_back(LogicalSpanReq{fd, off, len, sqe_i, is_sp_data});
                    return sid;
                };
                auto ensure_inner_hdr_span = [&](const ProxyChunkAssemblyMeta &cm) {
                    const uint32_t hbytes =
                        (cm.inner_codec == TZDB_INNER_RAW_FIXED) ? 0u
                                                                 : cm.subpage_entry.header_bytes;
                    if (hbytes == 0u) return;
                    const ChunkCacheKey key{cm.fd, cm.file_offset};
                    if (ext->inner_hdr_cache.find(key) != ext->inner_hdr_cache.end() ||
                        p2_inner_seen.find(key) != p2_inner_seen.end()) {
                        return;
                    }
                    const uint32_t sid = add_span(cm.fd, cm.file_offset, hbytes, kInvalidSpanId, 0u);
                    p2_inner_seen.emplace(key, sid);
                    p2_inner_hdrs.push_back(PendingInnerHdr{key, cm.inner_codec, hbytes, sid});
                };
                auto ensure_outer_val_span = [&](const ProxyChunkAssemblyMeta &cm,
                                                 const CachedOuterChunkInfo &oinfo) -> bool {
                    if (oinfo.val_rg_loaded) return true;
                    if (!oinfo.has_outer_val_block || oinfo.val_block_idx >= oinfo.blocks.size()) {
                        fail_err = EIO;
                        return false;
                    }
                    const auto &vbd = oinfo.blocks[oinfo.val_block_idx];
                    const uint32_t rg_val_bytes = tzdb_valid_bitmask_bytes(cm.row_count);
                    if (vbd.uncompressed_bytes < rg_val_bytes) {
                        fail_err = EIO;
                        return false;
                    }
                    const ChunkCacheKey key{cm.fd, cm.file_offset};
                    if (p2_oval_seen.find(key) != p2_oval_seen.end()) return true;
                    const uint32_t sid = add_span(cm.fd, oinfo.pay_base_file_off + vbd.payload_offset,
                                                  vbd.compressed_bytes, kInvalidSpanId, 0u);
                    p2_oval_seen.emplace(key, sid);
                    p2_outer_vals.push_back(PendingOuterVal{key, cm.row_count, sid});
                    return true;
                };

                for (size_t i = 0u; run_ok && i < run_len; ++i) {
                    const GpuIoSqEntry &sqe = batch[pos + i];
                    auto &pl = plans[i];
                    const auto &cm = *pl.cm;
                    if (cm.validity_mode == TZDB_VAL_ALL_NULL) continue;

                    const uint32_t sqe_i = static_cast<uint32_t>(i);
                    const uint8_t is_sp = (sqe.opcode == OP_READ_SUBPAGE) ? 1u : 0u;

                    if (pl.eff_layout == TZDB_SP_LAYOUT_WHOLE_RG) {
                        pl.span0 = add_span(cm.fd, cm.file_offset, cm.compressed_bytes, sqe_i, is_sp);
                        continue;
                    }

                    const bool has_vbit =
                        CodecHasTrailingValidityBitmask(cm.inner_codec, cm.validity_mode);
                    const uint32_t vlen = has_vbit ? SpValidBitmaskBytes(pl.sp_rows) : 0u;

                    if (pl.eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
                        ensure_inner_hdr_span(cm);
                        pl.span0 = add_span(cm.fd, sqe.file_offset, sqe.byte_length, sqe_i, 1u);
                        if (vlen > 0u) {
                            const uint64_t voff = cm.file_offset + cm.subpage_entry.valid_offset +
                                                  (static_cast<uint64_t>(pl.sp_row_start) / 8ULL);
                            pl.val_span = add_span(cm.fd, voff, vlen, sqe_i, 0u);
                        }
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) {
                        auto oit = ext->outer_cache.find(ChunkCacheKey{cm.fd, cm.file_offset});
                        if (oit == ext->outer_cache.end()) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        const auto &oinfo = oit->second;
                        const uint32_t blk_idx = oinfo.first_sp_blk + pl.sp_local;
                        if (blk_idx >= oinfo.blocks.size()) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        const auto &bd = oinfo.blocks[blk_idx];
                        pl.span0 = add_span(cm.fd, oinfo.pay_base_file_off + bd.payload_offset,
                                            bd.compressed_bytes, sqe_i, 1u);
                        if (vlen > 0u && !ensure_outer_val_span(cm, oinfo)) {
                            run_ok = false;
                            break;
                        }
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER) {
                        ensure_inner_hdr_span(cm);
                        const uint32_t planes = (cm.subpage_entry.flags >> 8u) & 0xFFu;
                        if (planes == 0u || planes > 8u) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        pl.planes = static_cast<uint8_t>(planes);
                        for (uint32_t p = 0u; p < planes; ++p) {
                            const uint64_t p_off =
                                cm.file_offset + cm.subpage_entry.sp_offsets[0] +
                                static_cast<uint64_t>(p) * cm.row_count + pl.sp_row_start;
                            pl.plane_spans[p] = add_span(cm.fd, p_off, pl.sp_rows, sqe_i, 1u);
                        }
                        if (vlen > 0u) {
                            const uint64_t voff = cm.file_offset + cm.subpage_entry.valid_offset +
                                                  (static_cast<uint64_t>(pl.sp_row_start) / 8ULL);
                            pl.val_span = add_span(cm.fd, voff, vlen, sqe_i, 0u);
                        }
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
                        auto oit = ext->outer_cache.find(ChunkCacheKey{cm.fd, cm.file_offset});
                        if (oit == ext->outer_cache.end()) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        const auto &oinfo = oit->second;
                        const uint32_t planes = (cm.subpage_entry.flags >> 8u) & 0xFFu;
                        const uint32_t nsp = cm.subpage_entry.num_subpages;
                        if (planes == 0u || planes > 8u ||
                            oinfo.first_sp_blk + planes * nsp > oinfo.blocks.size()) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        pl.planes = static_cast<uint8_t>(planes);
                        for (uint32_t p = 0u; p < planes; ++p) {
                            const auto &bd = oinfo.blocks[oinfo.first_sp_blk + p * nsp + pl.sp_local];
                            if (bd.uncompressed_bytes != pl.sp_rows) {
                                run_ok = false;
                                fail_err = EIO;
                                break;
                            }
                            pl.plane_spans[p] =
                                add_span(cm.fd, oinfo.pay_base_file_off + bd.payload_offset,
                                         bd.compressed_bytes, sqe_i, 1u);
                        }
                        if (run_ok && vlen > 0u && !ensure_outer_val_span(cm, oinfo)) {
                            run_ok = false;
                            break;
                        }
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
                        const uint32_t offs_bytes = (pl.sp_rows + 1u) * 4u;
                        if (cm.outer_codec == TENZZA_CODEC_NONE) {
                            const uint64_t off_file_pos =
                                cm.file_offset + 16ULL +
                                static_cast<uint64_t>(pl.sp_row_start) * 4ULL;
                            pl.span0 = add_span(cm.fd, off_file_pos, offs_bytes, sqe_i, 1u);
                            pl.span1 = add_span(cm.fd, sqe.file_offset, sqe.byte_length, sqe_i, 1u);
                            if (vlen > 0u) {
                                const uint64_t voff = cm.file_offset + cm.subpage_entry.valid_offset +
                                                      (static_cast<uint64_t>(pl.sp_row_start) / 8ULL);
                                pl.val_span = add_span(cm.fd, voff, vlen, sqe_i, 0u);
                            }
                        } else {
                            auto oit = ext->outer_cache.find(ChunkCacheKey{cm.fd, cm.file_offset});
                            if (oit == ext->outer_cache.end()) {
                                run_ok = false;
                                fail_err = EIO;
                                break;
                            }
                            const auto &oinfo = oit->second;
                            const uint32_t nsp = cm.subpage_entry.num_subpages;
                            const uint32_t off_blk = oinfo.first_sp_blk + pl.sp_local;
                            const uint32_t bytes_blk = oinfo.first_sp_blk + nsp + pl.sp_local;
                            if (bytes_blk >= oinfo.blocks.size()) {
                                run_ok = false;
                                fail_err = EIO;
                                break;
                            }
                            const auto &bd_off = oinfo.blocks[off_blk];
                            const auto &bd_bytes = oinfo.blocks[bytes_blk];
                            if (bd_off.uncompressed_bytes != pl.sp_rows * 4u &&
                                bd_off.uncompressed_bytes != (pl.sp_rows + 1u) * 4u) {
                                run_ok = false;
                                fail_err = EIO;
                                break;
                            }
                            pl.span0 = add_span(cm.fd, oinfo.pay_base_file_off + bd_off.payload_offset,
                                                bd_off.compressed_bytes, sqe_i, 1u);
                            pl.span1 = add_span(cm.fd,
                                                oinfo.pay_base_file_off + bd_bytes.payload_offset,
                                                bd_bytes.compressed_bytes, sqe_i, 1u);
                            if (vlen > 0u && !ensure_outer_val_span(cm, oinfo)) {
                                run_ok = false;
                                break;
                            }
                        }
                    } else {
                        run_ok = false;
                        fail_err = EINVAL;
                        break;
                    }
                }

                uint64_t batch_coal = 0ULL;
                if (run_ok && !p2_spans.empty()) {
                    if (!PlanAndExecutePhysicalSpans(p2_spans, cfg_.enable_coalescing != 0u,
                                                     ext->io_bounce, uring_eng, get_bfd,
                                                     should_abort, p2_res, p2_merged, batch_coal,
                                                     fail_err)) {
                        run_ok = false;
                    }
                }
                if (run_ok && batch_coal > 0ULL) {
                    session_coalesced_ios_ += batch_coal;
                    __atomic_store_n(&h_hdr_->host_coalesced_ios, session_coalesced_ios_,
                                     __ATOMIC_RELEASE);
                }

                auto span_ptr = [&](uint32_t sid) -> const uint8_t * {
                    const auto &loc = p2_res[sid];
                    return ext->io_bounce.ptr + p2_merged[loc.merged_idx].buf_off +
                           loc.offset_in_merged;
                };

                for (size_t j = 0u; run_ok && j < p2_inner_hdrs.size(); ++j) {
                    const auto &ih = p2_inner_hdrs[j];
                    const uint8_t *src = span_ptr(ih.span_id);
                    std::vector<uint8_t> hbuf(src, src + ih.hbytes);
                    if (ih.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                        if (!ExpandVarcharDictSubstreamHeaderIfNeeded(hbuf)) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                    }
                    ext->inner_hdr_cache.emplace(ih.key, std::move(hbuf));
                }

                for (size_t j = 0u; run_ok && j < p2_outer_vals.size(); ++j) {
                    const auto &ov = p2_outer_vals[j];
                    auto &oinfo = ext->outer_cache.at(ov.key);
                    const auto &vbd = oinfo.blocks[oinfo.val_block_idx];
                    const uint32_t rg_val_bytes = tzdb_valid_bitmask_bytes(ov.rg_row_count);
                    ext->work_tmp.resize(vbd.uncompressed_bytes);
                    const uint8_t *vsrc =
                        (ov.span_id != kInvalidSpanId) ? span_ptr(ov.span_id) : nullptr;
                    if (!DecompressOuterBlock(vbd.codec, vsrc, vbd.compressed_bytes,
                                              ext->work_tmp.data(), vbd.uncompressed_bytes, s_dma_,
                                              fail_err)) {
                        run_ok = false;
                        break;
                    }
                    const size_t tail_start =
                        static_cast<size_t>(vbd.uncompressed_bytes - rg_val_bytes);
                    oinfo.decompressed_val_rg.assign(
                        ext->work_tmp.begin() + static_cast<std::ptrdiff_t>(tail_start),
                        ext->work_tmp.end());
                    oinfo.val_rg_loaded = true;
                }
            }

            // --- Pass 3: Zero-I/O Sub-Page Assembly & Pipelined Async H2D DMA ---
            uint32_t cur_sidx = kInvalidSpanId;
            uint64_t stage_cursor = 0ULL;
            size_t fail_from_idx = 0u;

            auto acquire_staging = [&]() -> bool {
                while (free_staging_.empty()) {
                    PollCompletedDmas();
                    if (session_stop_req_.load(std::memory_order_acquire) ||
                        stop_worker_.load(std::memory_order_acquire)) {
                        return false;
                    }
                    if (free_staging_.empty()) std::this_thread::yield();
                }
                cur_sidx = free_staging_.back();
                free_staging_.pop_back();
                auto &sl = staging_slots_[cur_sidx];
                sl.pending_cqes.clear();
                sl.pending_bytes.clear();
                stage_cursor = 0ULL;
                return true;
            };

            auto flush_staging = [&]() -> bool {
                if (cur_sidx == kInvalidSpanId) return true;
                auto &sl = staging_slots_[cur_sidx];
                if (sl.pending_cqes.empty()) {
                    free_staging_.push_back(cur_sidx);
                    cur_sidx = kInvalidSpanId;
                    stage_cursor = 0ULL;
                    return true;
                }
                if (hipEventRecord(sl.dma_ev, s_dma_) != hipSuccess) {
                    (void)hipGetLastError();
                    return false;
                }
                dma_pending_.push_back(cur_sidx);
                cur_sidx = kInvalidSpanId;
                stage_cursor = 0ULL;
                return true;
            };

            auto span_ptr = [&](uint32_t sid) -> const uint8_t * {
                const auto &loc = p2_res[sid];
                return ext->io_bounce.ptr + p2_merged[loc.merged_idx].buf_off +
                       loc.offset_in_merged;
            };

            for (size_t i = 0u; run_ok && i < run_len; ++i) {
                fail_from_idx = i;
                const GpuIoSqEntry &sqe = batch[pos + i];
                const auto &pl = plans[i];
                const auto &cm = *pl.cm;

                if (cur_sidx != kInvalidSpanId && stage_cursor > 0ULL &&
                    (stage_cursor + pl.slot_cap > staging_slot_bytes_ ||
                     stage_cursor >= kStagingSoftFlushBytes)) {
                    if (!flush_staging()) {
                        run_ok = false;
                        fail_err = EIO;
                        break;
                    }
                    PollCompletedDmas();
                }
                if (cur_sidx == kInvalidSpanId) {
                    if (!acquire_staging()) {
                        return;
                    }
                }

                auto &slot = staging_slots_[cur_sidx];
                uint8_t *item_dst = slot.base + stage_cursor;
                const uint64_t item_avail =
                    std::min<uint64_t>(pl.slot_cap, staging_slot_bytes_ - stage_cursor);
                uint64_t assembled_bytes = 0ULL;

                if (cm.validity_mode == TZDB_VAL_ALL_NULL) {
                    assembled_bytes = 0ULL;
                } else if (pl.eff_layout == TZDB_SP_LAYOUT_WHOLE_RG) {
                    const uint8_t *raw_src =
                        (pl.span0 != kInvalidSpanId) ? span_ptr(pl.span0) : nullptr;
                    if (!DecompressOuterFrameToVec(cm.outer_codec, raw_src, cm.compressed_bytes,
                                                   cm.uncompressed_bytes, s_dma_, ext->work_tmp,
                                                   fail_err)) {
                        run_ok = false;
                        break;
                    }
                    if (!PreprocessWholeRgInPlace(ext->work_tmp, cm.inner_codec, cm.validity_mode,
                                                  cm.row_count, cm.elem_bytes)) {
                        run_ok = false;
                        fail_err = EIO;
                        break;
                    }
                    if (ext->work_tmp.size() > item_avail) {
                        run_ok = false;
                        fail_err = ENOBUFS;
                        break;
                    }
                    if (!ext->work_tmp.empty()) {
                        std::memcpy(item_dst, ext->work_tmp.data(), ext->work_tmp.size());
                    }
                    assembled_bytes = ext->work_tmp.size();
                } else {
                    const bool has_vbit =
                        CodecHasTrailingValidityBitmask(cm.inner_codec, cm.validity_mode);
                    const uint32_t vlen = has_vbit ? SpValidBitmaskBytes(pl.sp_rows) : 0u;
                    auto write_sp_hdr = [&](uint32_t hlen, uint32_t doff, uint32_t dlen,
                                            uint32_t voff, uint32_t aoff, uint32_t abytes) {
                        const AssembledSubPageHeader ah{kAssembledSpMagic, hlen, doff,   dlen,
                                                        voff,              aoff, abytes, pl.sp_rows};
                        std::memcpy(item_dst, &ah, sizeof(ah));
                    };
                    auto write_inner_val = [&](uint32_t val_off) {
                        if (vlen > 0u && pl.val_span != kInvalidSpanId) {
                            std::memcpy(item_dst + val_off, span_ptr(pl.val_span), vlen);
                        }
                    };
                    auto write_outer_val = [&](const CachedOuterChunkInfo &oinfo,
                                               uint32_t val_off) -> bool {
                        if (vlen == 0u) return true;
                        const size_t vs = static_cast<size_t>(pl.sp_row_start / 8u);
                        if (vs + vlen > oinfo.decompressed_val_rg.size()) {
                            fail_err = EIO;
                            return false;
                        }
                        std::memcpy(item_dst + val_off, oinfo.decompressed_val_rg.data() + vs, vlen);
                        return true;
                    };
                    auto find_inner_hdr = [&]() -> const std::vector<uint8_t> * {
                        const uint32_t hbytes =
                            (cm.inner_codec == TZDB_INNER_RAW_FIXED) ? 0u
                                                                     : cm.subpage_entry.header_bytes;
                        if (hbytes == 0u) return nullptr;
                        auto it = ext->inner_hdr_cache.find(ChunkCacheKey{cm.fd, cm.file_offset});
                        return (it == ext->inner_hdr_cache.end()) ? nullptr : &it->second;
                    };

                    if (pl.eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
                        const std::vector<uint8_t> *hdr_vec = find_inner_hdr();
                        const uint32_t hdr_len =
                            hdr_vec ? static_cast<uint32_t>(hdr_vec->size()) : 0u;
                        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
                        const uint32_t dlen = static_cast<uint32_t>(sqe.byte_length);
                        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count,
                                                      pl.sp_rows, hdr_vec ? hdr_vec->data() : nullptr,
                                                      hdr_len, dlen, pl.sp_rows)) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(data_off + dlen) : 0u;
                        const uint64_t total_need = (vlen > 0u) ? (val_off + vlen) : (data_off + dlen);
                        if (total_need > item_avail) {
                            run_ok = false;
                            fail_err = ENOBUFS;
                            break;
                        }
                        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, pl.sp_rows);
                        if (hdr_len > 0u) std::memcpy(item_dst + 32u, hdr_vec->data(), hdr_len);
                        if (dlen > 0u && pl.span0 != kInvalidSpanId) {
                            std::memcpy(item_dst + data_off, span_ptr(pl.span0), dlen);
                        }
                        write_inner_val(val_off);
                        assembled_bytes = total_need;
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) {
                        const auto &oinfo = ext->outer_cache.at(ChunkCacheKey{cm.fd, cm.file_offset});
                        const auto &bd = oinfo.blocks[oinfo.first_sp_blk + pl.sp_local];
                        const uint32_t hdr_len =
                            static_cast<uint32_t>(oinfo.decompressed_header.size());
                        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
                        const uint32_t dlen = bd.uncompressed_bytes;
                        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count,
                                                      pl.sp_rows, oinfo.decompressed_header.data(),
                                                      hdr_len, dlen, pl.sp_rows)) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(data_off + dlen) : 0u;
                        const uint64_t total_need = (vlen > 0u) ? (val_off + vlen) : (data_off + dlen);
                        if (total_need > item_avail) {
                            run_ok = false;
                            fail_err = ENOBUFS;
                            break;
                        }
                        const uint8_t *csrc =
                            (pl.span0 != kInvalidSpanId) ? span_ptr(pl.span0) : nullptr;
                        if (!DecompressOuterBlock(bd.codec, csrc, bd.compressed_bytes,
                                                  item_dst + data_off, dlen, s_dma_, fail_err) ||
                            !write_outer_val(oinfo, val_off)) {
                            run_ok = false;
                            break;
                        }
                        if (hdr_len > 0u) {
                            std::memcpy(item_dst + 32u, oinfo.decompressed_header.data(), hdr_len);
                        }
                        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, pl.sp_rows);
                        assembled_bytes = total_need;
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER) {
                        const std::vector<uint8_t> *hdr_vec = find_inner_hdr();
                        const uint32_t hdr_len =
                            hdr_vec ? static_cast<uint32_t>(hdr_vec->size()) : 0u;
                        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
                        const uint32_t dlen = static_cast<uint32_t>(pl.planes) * pl.sp_rows;
                        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count,
                                                      pl.sp_rows, hdr_vec ? hdr_vec->data() : nullptr,
                                                      hdr_len, dlen, pl.sp_rows)) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(data_off + dlen) : 0u;
                        const uint64_t total_need = (vlen > 0u) ? (val_off + vlen) : (data_off + dlen);
                        if (total_need > item_avail) {
                            run_ok = false;
                            fail_err = ENOBUFS;
                            break;
                        }
                        if (hdr_len > 0u) std::memcpy(item_dst + 32u, hdr_vec->data(), hdr_len);
                        for (uint32_t p = 0u; p < pl.planes; ++p) {
                            if (pl.sp_rows > 0u && pl.plane_spans[p] != kInvalidSpanId) {
                                std::memcpy(item_dst + data_off + static_cast<size_t>(p) * pl.sp_rows,
                                            span_ptr(pl.plane_spans[p]), pl.sp_rows);
                            }
                        }
                        write_inner_val(val_off);
                        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, pl.sp_rows);
                        assembled_bytes = total_need;
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
                        const auto &oinfo = ext->outer_cache.at(ChunkCacheKey{cm.fd, cm.file_offset});
                        const uint32_t nsp = cm.subpage_entry.num_subpages;
                        const uint32_t hdr_len =
                            static_cast<uint32_t>(oinfo.decompressed_header.size());
                        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
                        const uint32_t dlen = static_cast<uint32_t>(pl.planes) * pl.sp_rows;
                        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count,
                                                      pl.sp_rows, oinfo.decompressed_header.data(),
                                                      hdr_len, dlen, pl.sp_rows)) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(data_off + dlen) : 0u;
                        const uint64_t total_need = (vlen > 0u) ? (val_off + vlen) : (data_off + dlen);
                        if (total_need > item_avail) {
                            run_ok = false;
                            fail_err = ENOBUFS;
                            break;
                        }
                        if (hdr_len > 0u) {
                            std::memcpy(item_dst + 32u, oinfo.decompressed_header.data(), hdr_len);
                        }
                        for (uint32_t p = 0u; p < pl.planes; ++p) {
                            const auto &bd = oinfo.blocks[oinfo.first_sp_blk + p * nsp + pl.sp_local];
                            const uint8_t *psrc = (pl.plane_spans[p] != kInvalidSpanId)
                                                      ? span_ptr(pl.plane_spans[p])
                                                      : nullptr;
                            if (!DecompressOuterBlock(
                                    bd.codec, psrc, bd.compressed_bytes,
                                    item_dst + data_off + static_cast<size_t>(p) * pl.sp_rows,
                                    pl.sp_rows, s_dma_, fail_err)) {
                                run_ok = false;
                                break;
                            }
                        }
                        if (!run_ok || !write_outer_val(oinfo, val_off)) {
                            run_ok = false;
                            break;
                        }
                        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, pl.sp_rows);
                        assembled_bytes = total_need;
                    } else if (pl.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
                        const uint32_t offs_bytes = (pl.sp_rows + 1u) * 4u;
                        const uint32_t data_off = 32u;
                        const uint32_t aux_off = SpAlignUp8(data_off + offs_bytes);
                        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count,
                                                      pl.sp_rows, nullptr, 0u, offs_bytes, 0u)) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        if (cm.outer_codec == TENZZA_CODEC_NONE) {
                            const uint32_t str_len = static_cast<uint32_t>(sqe.byte_length);
                            const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(aux_off + str_len) : 0u;
                            const uint64_t total_need =
                                (vlen > 0u) ? (val_off + vlen) : (aux_off + str_len);
                            if (total_need > item_avail) {
                                run_ok = false;
                                fail_err = ENOBUFS;
                                break;
                            }
                            if (pl.span0 != kInvalidSpanId) {
                                std::memcpy(item_dst + data_off, span_ptr(pl.span0), offs_bytes);
                            }
                            if (str_len > 0u && pl.span1 != kInvalidSpanId) {
                                std::memcpy(item_dst + aux_off, span_ptr(pl.span1), str_len);
                            }
                            write_inner_val(val_off);
                            write_sp_hdr(0u, data_off, offs_bytes, val_off, aux_off, str_len);
                            assembled_bytes = total_need;
                        } else {
                            const auto &oinfo = ext->outer_cache.at(ChunkCacheKey{cm.fd, cm.file_offset});
                            const uint32_t nsp = cm.subpage_entry.num_subpages;
                            const auto &bd_off = oinfo.blocks[oinfo.first_sp_blk + pl.sp_local];
                            const auto &bd_bytes =
                                oinfo.blocks[oinfo.first_sp_blk + nsp + pl.sp_local];
                            const uint32_t str_len = bd_bytes.uncompressed_bytes;
                            const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(aux_off + str_len) : 0u;
                            const uint64_t total_need =
                                (vlen > 0u) ? (val_off + vlen) : (aux_off + str_len);
                            if (total_need > item_avail) {
                                run_ok = false;
                                fail_err = ENOBUFS;
                                break;
                            }
                            const uint8_t *osrc =
                                (pl.span0 != kInvalidSpanId) ? span_ptr(pl.span0) : nullptr;
                            if (!DecompressOuterBlock(bd_off.codec, osrc, bd_off.compressed_bytes,
                                                      item_dst + data_off, bd_off.uncompressed_bytes,
                                                      s_dma_, fail_err)) {
                                run_ok = false;
                                break;
                            }
                            if (bd_off.uncompressed_bytes == pl.sp_rows * 4u) {
                                const uint32_t off0 =
                                    (pl.sp_rows > 0u) ? SpReadU32Le(item_dst + data_off) : 0u;
                                SpWriteU32Le(item_dst + data_off + static_cast<size_t>(pl.sp_rows) * 4u,
                                             off0 + str_len);
                            }
                            if (str_len > 0u || bd_bytes.compressed_bytes > 0u) {
                                const uint8_t *ssrc =
                                    (pl.span1 != kInvalidSpanId) ? span_ptr(pl.span1) : nullptr;
                                if (!DecompressOuterBlock(bd_bytes.codec, ssrc,
                                                          bd_bytes.compressed_bytes,
                                                          item_dst + aux_off, str_len, s_dma_,
                                                          fail_err)) {
                                    run_ok = false;
                                    break;
                                }
                            }
                            if (!write_outer_val(oinfo, val_off)) {
                                run_ok = false;
                                break;
                            }
                            write_sp_hdr(0u, data_off, offs_bytes, val_off, aux_off, str_len);
                            assembled_bytes = total_need;
                        }
                    } else {
                        run_ok = false;
                        fail_err = EINVAL;
                        break;
                    }
                }

                if (assembled_bytes > 0ULL) {
                    if (hipMemcpyAsync(reinterpret_cast<void *>(sqe.dst_gpu_ptr), item_dst,
                                       static_cast<size_t>(assembled_bytes), hipMemcpyHostToDevice,
                                       s_dma_) != hipSuccess) {
                        (void)hipGetLastError();
                        run_ok = false;
                        fail_err = EIO;
                        break;
                    }
                    stage_cursor = AlignUpBytes(stage_cursor + assembled_bytes, 16ULL);
                }
                slot.pending_cqes.push_back(sqe);
                slot.pending_bytes.push_back(assembled_bytes);
            }

            if (run_ok && cur_sidx != kInvalidSpanId) {
                if (!flush_staging()) {
                    run_ok = false;
                    fail_err = EIO;
                    fail_from_idx = run_len;
                }
            }

            if (!run_ok) {
                if (fail_err == 0) fail_err = EIO;
                if (fail_err == ECANCELED &&
                    (session_last_errno_ == TENZZA_PRIM_ERR_CANCELLED ||
                     (session_meta_.cancel_token_handle != 0ULL &&
                      tenzza::runtime::IsCancelTokenTriggered(session_meta_.cancel_token_handle)))) {
                    fail_err = TENZZA_PRIM_ERR_CANCELLED;
                }
                tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);
                HandleAbort(fail_err);
                if (cur_sidx != kInvalidSpanId) {
                    auto &sl = staging_slots_[cur_sidx];
                    for (const auto &e : sl.pending_cqes) {
                        EmitCqe(e.opcode, e.item_id, e.slot_idx, e.col_idx,
                                CQ_STATUS_ERROR, fail_err, 0ULL);
                    }
                    sl.pending_cqes.clear();
                    sl.pending_bytes.clear();
                    free_staging_.push_back(cur_sidx);
                    cur_sidx = kInvalidSpanId;
                }
                for (size_t i = fail_from_idx; i < run_len; ++i) {
                    const auto &e = batch[pos + i];
                    EmitCqe(e.opcode, e.item_id, e.slot_idx, e.col_idx,
                            CQ_STATUS_ERROR, fail_err, 0ULL);
                }
            }
            pos = run_end_idx;
            continue;
        }

        while (free_staging_.empty()) {
            PollCompletedDmas();
            if (session_stop_req_.load(std::memory_order_acquire) ||
                stop_worker_.load(std::memory_order_acquire)) {
                return;
            }
            if (free_staging_.empty()) std::this_thread::yield();
        }

        // ====================================================================
        // Legacy Direct Span Path (Non-Extended SQEs — Preserved for S3b/Callers)
        // ====================================================================
        auto item_val_reserve = [](const GpuIoSqEntry &e) noexcept -> uint64_t {
            return ((e.flags & kSqFlagHasValidSpan) != 0u && e.aux_len > 0u)
                       ? AlignUp4K(static_cast<uint64_t>(e.aux_len) + kAlign4K)
                       : 0ULL;
        };

        size_t run_end_idx = pos + 1u;
        uint64_t run_start_off = first.file_offset;
        uint64_t run_end_off = first.file_offset + first.byte_length;
        uint64_t run_hdr_count = ((first.flags & kSqFlagPrependForBpHeader) != 0u) ? 1ULL : 0ULL;
        uint64_t run_val_reserve = item_val_reserve(first);
        const bool first_coal = (cfg_.enable_coalescing != 0u) &&
                                (first.opcode == OP_READ_SUBPAGE) &&
                                ((first.flags & kSqFlagCoalescable) != 0u);

        if (first_coal) {
            while (run_end_idx < batch.size() && (run_end_idx - pos) < kMaxCoalesceRunItems) {
                const GpuIoSqEntry &cand = batch[run_end_idx];
                const bool cand_coal = (cand.opcode == OP_READ_SUBPAGE) &&
                                       ((cand.flags & kSqFlagCoalescable) != 0u) &&
                                       ((cand.flags & kSqFlagAssembleExtended) == 0u);
                if (!cand_coal || cand.fd != first.fd) break;
                if (cand.file_offset < run_start_off) break;
                if (cand.file_offset > run_end_off + kCoalesceMaxGapBytes) break;
                const uint64_t next_end = std::max(run_end_off, cand.file_offset + cand.byte_length);
                const uint64_t next_hdr_count =
                    run_hdr_count + (((cand.flags & kSqFlagPrependForBpHeader) != 0u) ? 1ULL : 0ULL);
                const uint64_t next_val_reserve = run_val_reserve + item_val_reserve(cand);
                const uint64_t next_aux_reserve =
                    (next_hdr_count > 0ULL ? AlignUp4K(next_hdr_count * 24ULL) : 0ULL) +
                    next_val_reserve;
                const uint64_t merged_aligned =
                    AlignUp4K(next_end - AlignDown4K(run_start_off)) + kAlign4K;
                if (next_end - run_start_off > kCoalesceMaxSpanBytes ||
                    merged_aligned + next_aux_reserve > staging_slot_bytes_) {
                    break;
                }
                run_end_off = next_end;
                run_hdr_count = next_hdr_count;
                run_val_reserve = next_val_reserve;
                ++run_end_idx;
            }
        }

        const size_t run_len = run_end_idx - pos;
        if (run_len >= 2u) {
            session_coalesced_ios_ += static_cast<uint64_t>(run_len - 1u);
            __atomic_store_n(&h_hdr_->host_coalesced_ios, session_coalesced_ios_, __ATOMIC_RELEASE);
        }

        const uint32_t sidx = free_staging_.back();
        free_staging_.pop_back();
        auto &slot = staging_slots_[sidx];
        slot.pending_cqes.clear();
        slot.pending_bytes.clear();

        uint64_t data_prefix = 0ULL;
        int io_err = 0;
        const uint64_t data_read_bytes = run_end_off - run_start_off;
        const uint64_t data_buf_cap = AlignUp4K(run_end_off - AlignDown4K(run_start_off));
        const bool ok_data =
            (data_buf_cap <= staging_slot_bytes_) &&
            ExecuteReadSpan(first.fd, run_start_off, data_read_bytes, slot.base,
                            staging_slot_bytes_, data_prefix, io_err);

        if (!ok_data) {
            if (io_err == 0) io_err = ENOBUFS;
            HandleAbort(io_err);
            for (size_t k = pos; k < run_end_idx; ++k) {
                EmitCqe(batch[k].opcode, batch[k].item_id, batch[k].slot_idx, batch[k].col_idx,
                        CQ_STATUS_ERROR, io_err, 0ULL);
            }
            free_staging_.push_back(sidx);
            pos = run_end_idx;
            continue;
        }

        const uint64_t hdr_region_base = AlignUp4K(data_prefix + data_read_bytes);
        uint64_t hdr_cursor = hdr_region_base;
        std::array<uint8_t *, kMaxCoalesceRunItems> hdr_ptrs{};
        bool dma_ok = true;
        int fail_err = 0;

        for (size_t k = pos; k < run_end_idx; ++k) {
            const GpuIoSqEntry &sqe = batch[k];
            if ((sqe.flags & kSqFlagPrependForBpHeader) == 0u) continue;
            if (sqe.item_id >= session_meta_.sp_to_rg.size() ||
                sqe.col_idx >= session_meta_.num_payload_cols) {
                dma_ok = false;
                fail_err = EINVAL;
                break;
            }
            const uint32_t rg_idx = session_meta_.sp_to_rg[sqe.item_id];
            const size_t meta_idx =
                static_cast<size_t>(sqe.col_idx) * session_meta_.num_rgs + rg_idx;
            if (meta_idx >= session_meta_.payload_chunk_file_offsets.size()) {
                dma_ok = false;
                fail_err = EINVAL;
                break;
            }
            if (hdr_cursor + 24ULL > staging_slot_bytes_) {
                dma_ok = false;
                fail_err = ENOBUFS;
                break;
            }
            uint8_t *hdr_dst = slot.base + hdr_cursor;
            hdr_cursor += 24ULL;
            const uint64_t chunk_off = session_meta_.payload_chunk_file_offsets[meta_idx];
            if (!ReadForBpHeaderCached(sqe.fd, chunk_off, hdr_dst, fail_err)) {
                dma_ok = false;
                break;
            }
            hdr_ptrs[k - pos] = hdr_dst;
        }

        uint64_t val_cursor = AlignUp4K(hdr_cursor);
        for (size_t k = pos; dma_ok && k < run_end_idx; ++k) {
            const GpuIoSqEntry &sqe = batch[k];
            const uint64_t rel_off = sqe.file_offset - run_start_off;
            const uint8_t *src_data = slot.base + data_prefix + rel_off;
            const uint64_t dst_addr = sqe.dst_gpu_ptr;
            uint64_t hdr_prefix_bytes = 0ULL;
            uint64_t total_transferred = sqe.byte_length;

            if (hdr_ptrs[k - pos] != nullptr) {
                if (hipMemcpyAsync(reinterpret_cast<void *>(dst_addr), hdr_ptrs[k - pos], 24u,
                                   hipMemcpyHostToDevice, s_dma_) != hipSuccess) {
                    (void)hipGetLastError();
                    dma_ok = false;
                    fail_err = EIO;
                    break;
                }
                hdr_prefix_bytes = 24ULL;
                total_transferred += 24ULL;
            }

            if (sqe.byte_length > 0ULL) {
                if (hipMemcpyAsync(reinterpret_cast<void *>(dst_addr + hdr_prefix_bytes),
                                   src_data, static_cast<size_t>(sqe.byte_length),
                                   hipMemcpyHostToDevice, s_dma_) != hipSuccess) {
                    (void)hipGetLastError();
                    dma_ok = false;
                    fail_err = EIO;
                    break;
                }
            }

            if ((sqe.flags & kSqFlagHasValidSpan) != 0u && sqe.aux_len > 0u) {
                const uint64_t val_need = AlignUp4K(static_cast<uint64_t>(sqe.aux_len) + kAlign4K);
                if (val_cursor + val_need > staging_slot_bytes_) {
                    dma_ok = false;
                    fail_err = ENOBUFS;
                    break;
                }
                uint64_t val_prefix = 0ULL;
                if (!ExecuteReadSpan(sqe.fd, sqe.aux_u64, sqe.aux_len, slot.base + val_cursor,
                                     staging_slot_bytes_ - val_cursor, val_prefix, fail_err)) {
                    dma_ok = false;
                    break;
                }
                const uint64_t dst_val_off = AlignUpBytes(hdr_prefix_bytes + sqe.byte_length, 8ULL);
                if (hipMemcpyAsync(reinterpret_cast<void *>(dst_addr + dst_val_off),
                                   slot.base + val_cursor + val_prefix, sqe.aux_len,
                                   hipMemcpyHostToDevice, s_dma_) != hipSuccess) {
                    (void)hipGetLastError();
                    dma_ok = false;
                    fail_err = EIO;
                    break;
                }
                val_cursor += val_need;
                total_transferred += sqe.aux_len;
            }

            slot.pending_cqes.push_back(sqe);
            slot.pending_bytes.push_back(total_transferred);
        }

        if (!dma_ok) {
            if (fail_err == 0) fail_err = EIO;
            tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);
            HandleAbort(fail_err);
            for (size_t k = pos; k < run_end_idx; ++k) {
                EmitCqe(batch[k].opcode, batch[k].item_id, batch[k].slot_idx, batch[k].col_idx,
                        CQ_STATUS_ERROR, fail_err, 0ULL);
            }
            slot.pending_cqes.clear();
            slot.pending_bytes.clear();
            free_staging_.push_back(sidx);
        } else {
            if (hipEventRecord(slot.dma_ev, s_dma_) != hipSuccess) {
                (void)hipGetLastError();
                tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);
                HandleAbort(EIO);
                for (size_t k = pos; k < run_end_idx; ++k) {
                    EmitCqe(batch[k].opcode, batch[k].item_id, batch[k].slot_idx, batch[k].col_idx,
                            CQ_STATUS_ERROR, EIO, 0ULL);
                }
                slot.pending_cqes.clear();
                slot.pending_bytes.clear();
                free_staging_.push_back(sidx);
            } else {
                dma_pending_.push_back(sidx);
            }
        }
        pos = run_end_idx;
    }
}

void HostIoProxy::ProcessSpillOp(const GpuIoSqEntry &sqe) {
    if (session_aborted_ || __atomic_load_n(&h_hdr_->host_abort_flag, __ATOMIC_ACQUIRE) != 0u) {
        const int32_t err = (session_last_errno_ != 0) ? session_last_errno_ : EIO;
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, err, 0ULL);
        return;
    }
    if (sqe.byte_length == 0ULL || sqe.byte_length > (512ULL << 20) || sqe.dst_gpu_ptr == 0ULL) {
        HandleAbort(EINVAL);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EINVAL, 0ULL);
        return;
    }
    const uint64_t spill_id = (sqe.file_offset != 0ULL) ? sqe.file_offset : next_spill_id_++;
    if (spill_records_.find(spill_id) != spill_records_.end()) {
        HandleAbort(EEXIST);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EEXIST, 0ULL);
        return;
    }
    SpillRecord rec{};
    rec.bytes = sqe.byte_length;

    if (sqe.byte_length <= cfg_.host_spill_cap_bytes &&
        pinned_spill_used_ <= cfg_.host_spill_cap_bytes - sqe.byte_length) {
        if (hipHostMalloc(&rec.pinned_buf, static_cast<size_t>(sqe.byte_length),
                          hipHostMallocDefault) == hipSuccess &&
            rec.pinned_buf != nullptr) {
            if (hipMemcpyAsync(rec.pinned_buf, reinterpret_cast<const void *>(sqe.dst_gpu_ptr),
                               static_cast<size_t>(sqe.byte_length), hipMemcpyDeviceToHost,
                               s_dma_) == hipSuccess) {
                tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);
                pinned_spill_used_ += sqe.byte_length;
                spill_records_[spill_id] = rec;
                session_spill_bytes_ += sqe.byte_length;
                __atomic_store_n(&h_hdr_->host_spill_bytes, session_spill_bytes_, __ATOMIC_RELEASE);
                EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx,
                        CQ_STATUS_OK, 0, spill_id);
                return;
            }
            (void)hipGetLastError();
            (void)hipHostFree(rec.pinned_buf);
            rec.pinned_buf = nullptr;
        } else {
            (void)hipGetLastError();
        }
    }

    ProxyExtSessionState *ext = GetActiveExtState(this);
    if (ext == nullptr) {
        HandleAbort(EIO);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EIO, 0ULL);
        return;
    }
    if (ext->spill_tmp_fd < 0) {
        std::string tmpl = spill_dir_ + "/tenzza_gpusched_spill_XXXXXX";
        std::vector<char> path_buf(tmpl.begin(), tmpl.end());
        path_buf.push_back('\0');
        int tfd = ::mkstemp(path_buf.data());
        if (tfd < 0) {
            const int err = errno;
            HandleAbort(err);
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, err, 0ULL);
            return;
        }
        bool use_direct = false;
#ifdef O_DIRECT
        if (cfg_.prefer_o_direct != 0u) {
            const int dfd = ::open(path_buf.data(), O_RDWR | O_DIRECT);
            if (dfd >= 0) {
                ::close(tfd);
                tfd = dfd;
                use_direct = true;
            }
        }
#endif
        (void)::unlink(path_buf.data());
        ext->spill_tmp_fd = tfd;
        ext->spill_tmp_direct = use_direct;
        ext->spill_tmp_next_off = 0ULL;
    }

    const uint64_t aligned_bytes = AlignUp4K(sqe.byte_length);
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (aligned_bytes < sqe.byte_length || aligned_bytes > max_off ||
        ext->spill_tmp_next_off > max_off - aligned_bytes) {
        HandleAbort(EFBIG);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EFBIG, 0ULL);
        return;
    }
    if (!ext->spill_bounce.Ensure(static_cast<size_t>(aligned_bytes))) {
        HandleAbort(ENOMEM);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, ENOMEM, 0ULL);
        return;
    }
    if (aligned_bytes > sqe.byte_length) {
        std::memset(ext->spill_bounce.ptr + sqe.byte_length, 0,
                    static_cast<size_t>(aligned_bytes - sqe.byte_length));
    }
    if (hipMemcpyAsync(ext->spill_bounce.ptr, reinterpret_cast<const void *>(sqe.dst_gpu_ptr),
                       static_cast<size_t>(sqe.byte_length), hipMemcpyDeviceToHost,
                       s_dma_) != hipSuccess) {
        (void)hipGetLastError();
        HandleAbort(EIO);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EIO, 0ULL);
        return;
    }
    tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);

    const uint64_t base_off = ext->spill_tmp_next_off;
    uint64_t target_write = ext->spill_tmp_direct ? aligned_bytes : sqe.byte_length;
    uint64_t written = 0ULL;
    while (written < target_write) {
        const ssize_t n = ::pwrite(ext->spill_tmp_fd, ext->spill_bounce.ptr + written,
                                   static_cast<size_t>(target_write - written),
                                   static_cast<off_t>(base_off + written));
        if (n < 0) {
            if (errno == EINTR) continue;
#ifdef O_DIRECT
            if (errno == EINVAL && ext->spill_tmp_direct) {
                const int fl = ::fcntl(ext->spill_tmp_fd, F_GETFL);
                if (fl >= 0 && ::fcntl(ext->spill_tmp_fd, F_SETFL, fl & ~O_DIRECT) == 0) {
                    ext->spill_tmp_direct = false;
                    target_write = sqe.byte_length;
                    written = 0ULL;
                    continue;
                }
            }
#endif
            const int err = errno;
            HandleAbort(err);
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, err, 0ULL);
            return;
        }
        if (n == 0) {
            HandleAbort(ENOSPC);
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, ENOSPC, 0ULL);
            return;
        }
        written += static_cast<uint64_t>(n);
    }
    ext->spill_tmp_next_off = base_off + aligned_bytes;
    ext->spill_file_offs[spill_id] = base_off;
    rec.tmp_fd = -1;
    spill_records_[spill_id] = rec;
    session_spill_bytes_ += sqe.byte_length;
    __atomic_store_n(&h_hdr_->host_spill_bytes, session_spill_bytes_, __ATOMIC_RELEASE);
    EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_OK, 0, spill_id);
}

void HostIoProxy::ProcessUnspillOp(const GpuIoSqEntry &sqe) {
    if (session_aborted_ || __atomic_load_n(&h_hdr_->host_abort_flag, __ATOMIC_ACQUIRE) != 0u) {
        const int32_t err = (session_last_errno_ != 0) ? session_last_errno_ : EIO;
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, err, 0ULL);
        return;
    }
    const uint64_t spill_id = sqe.file_offset;
    auto it = spill_records_.find(spill_id);
    if (it == spill_records_.end() || sqe.dst_gpu_ptr == 0ULL) {
        HandleAbort(EINVAL);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EINVAL, 0ULL);
        return;
    }
    SpillRecord rec = it->second;
    spill_records_.erase(it);
    ProxyExtSessionState *ext = GetActiveExtState(this);

    if (sqe.byte_length != 0ULL && sqe.byte_length < rec.bytes) {
        if (rec.pinned_buf != nullptr) {
            if (pinned_spill_used_ >= rec.bytes) pinned_spill_used_ -= rec.bytes;
            (void)hipHostFree(rec.pinned_buf);
        }
        if (ext != nullptr) ext->spill_file_offs.erase(spill_id);
        HandleAbort(EINVAL);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EINVAL, 0ULL);
        return;
    }

    bool ok = false;
    int err = 0;
    if (rec.pinned_buf != nullptr) {
        if (hipMemcpyAsync(reinterpret_cast<void *>(sqe.dst_gpu_ptr), rec.pinned_buf,
                           static_cast<size_t>(rec.bytes), hipMemcpyHostToDevice,
                           s_dma_) == hipSuccess) {
            tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);
            ok = true;
        } else {
            (void)hipGetLastError();
            err = EIO;
        }
        if (pinned_spill_used_ >= rec.bytes) pinned_spill_used_ -= rec.bytes;
        (void)hipHostFree(rec.pinned_buf);
    } else if (ext != nullptr && ext->spill_tmp_fd >= 0) {
        auto oit = ext->spill_file_offs.find(spill_id);
        if (oit == ext->spill_file_offs.end()) {
            err = EIO;
        } else {
            const uint64_t base_off = oit->second;
            ext->spill_file_offs.erase(oit);
            const uint64_t aligned_bytes = AlignUp4K(rec.bytes);
            if (!ext->spill_bounce.Ensure(static_cast<size_t>(aligned_bytes))) {
                err = ENOMEM;
            } else {
                uint64_t target_read = ext->spill_tmp_direct ? aligned_bytes : rec.bytes;
                uint64_t got = 0ULL;
                ok = true;
                while (got < target_read) {
                    const ssize_t n = ::pread(ext->spill_tmp_fd, ext->spill_bounce.ptr + got,
                                              static_cast<size_t>(target_read - got),
                                              static_cast<off_t>(base_off + got));
                    if (n < 0) {
                        if (errno == EINTR) continue;
#ifdef O_DIRECT
                        if (errno == EINVAL && ext->spill_tmp_direct) {
                            const int cur_fl = ::fcntl(ext->spill_tmp_fd, F_GETFL);
                            if (cur_fl >= 0 && ::fcntl(ext->spill_tmp_fd, F_SETFL, cur_fl & ~O_DIRECT) == 0) {
                                ext->spill_tmp_direct = false;
                                target_read = rec.bytes;
                                got = 0ULL;
                                continue;
                            }
                        }
#endif
                        err = errno;
                        ok = false;
                        break;
                    }
                    if (n == 0) {
                        if (got >= rec.bytes) break;
                        err = EIO;
                        ok = false;
                        break;
                    }
                    got += static_cast<uint64_t>(n);
                }
                if (ok) {
                    if (hipMemcpyAsync(reinterpret_cast<void *>(sqe.dst_gpu_ptr), ext->spill_bounce.ptr,
                                       static_cast<size_t>(rec.bytes), hipMemcpyHostToDevice,
                                       s_dma_) == hipSuccess) {
                        tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);
                    } else {
                        (void)hipGetLastError();
                        err = EIO;
                        ok = false;
                    }
                }
            }
        }
    }

    if (!ok) {
        HandleAbort(err != 0 ? err : EIO);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx,
                CQ_STATUS_ERROR, err != 0 ? err : EIO, 0ULL);
        return;
    }
    session_unspill_bytes_ += rec.bytes;
    __atomic_store_n(&h_hdr_->host_unspill_bytes, session_unspill_bytes_, __ATOMIC_RELEASE);
    EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_OK, 0, rec.bytes);
}

void HostIoProxy::WorkerLoop() {
    (void)hipSetDevice(device_id_);
    const uint32_t batch_cap = std::max<uint32_t>(cfg_.max_in_flight_ios, kDefaultMaxInFlightIos);
    std::vector<GpuIoSqEntry> read_batch;
    read_batch.reserve(batch_cap);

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

            PollCompletedDmas();

            read_batch.clear();
            bool saw_shutdown = false;
            bool did_work = false;
            auto batch_first_ts = std::chrono::steady_clock::now();
            auto gap_start = batch_first_ts;
            bool gathering = false;

            while (read_batch.size() < batch_cap) {
                const uint32_t idx = sq_head_local_ & ring_mask_;
                if (__atomic_load_n(&h_sq_[idx].ready, __ATOMIC_ACQUIRE) == 0u) {
                    if (read_batch.empty() || cfg_.enable_coalescing == 0u || session_aborted_ ||
                        __atomic_load_n(&h_hdr_->host_abort_flag, __ATOMIC_ACQUIRE) != 0u ||
                        session_stop_req_.load(std::memory_order_acquire) ||
                        stop_worker_.load(std::memory_order_acquire)) {
                        break;
                    }
                    const auto now = std::chrono::steady_clock::now();
                    if (!gathering) {
                        gap_start = now;
                        gathering = true;
                    }
                    const auto gap_us =
                        std::chrono::duration_cast<std::chrono::microseconds>(now - gap_start)
                            .count();
                    const auto total_us =
                        std::chrono::duration_cast<std::chrono::microseconds>(now - batch_first_ts)
                            .count();
                    if (gap_us >= 100 || total_us >= 250) break;
                    PollCompletedDmas();
                    std::this_thread::yield();
                    continue;
                }
                const GpuIoSqEntry sqe = h_sq_[idx];
                __atomic_store_n(&h_sq_[idx].ready, 0u, __ATOMIC_RELEASE);
                ++sq_head_local_;
                __atomic_store_n(&h_hdr_->sq_head, sq_head_local_, __ATOMIC_RELEASE);
                if (read_batch.empty()) {
                    batch_first_ts = std::chrono::steady_clock::now();
                }
                did_work = true;
                gathering = false;

                if (sqe.opcode == OP_SHUTDOWN) {
                    saw_shutdown = true;
                    EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx,
                            CQ_STATUS_OK, 0, 0ULL);
                    break;
                }
                if (sqe.opcode == OP_SPILL_SLAB) {
                    if (!read_batch.empty()) {
                        ProcessReadBatch(read_batch);
                        read_batch.clear();
                    }
                    ProcessSpillOp(sqe);
                    break;
                } else if (sqe.opcode == OP_UNSPILL_SLAB) {
                    if (!read_batch.empty()) {
                        ProcessReadBatch(read_batch);
                        read_batch.clear();
                    }
                    ProcessUnspillOp(sqe);
                    break;
                } else {
                    read_batch.push_back(sqe);
                }
            }

            if (!read_batch.empty()) {
                ProcessReadBatch(read_batch);
                read_batch.clear();
            }

            PollCompletedDmas();

            const bool stop_now =
                saw_shutdown ||
                session_stop_req_.load(std::memory_order_acquire) ||
                stop_worker_.load(std::memory_order_acquire);
            if (stop_now) {
                DrainAllDmas();
                break;
            }
            if (!did_work && dma_pending_.empty()) {
                if (idle_spins < 64u) {
                    ++idle_spins;
                    std::this_thread::yield();
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(25));
                }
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
