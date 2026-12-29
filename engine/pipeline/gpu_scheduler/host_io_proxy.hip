// SPDX-License-Identifier: Apache-2.0
// Pluggable Coalescing Host I/O & Async DMA Proxy for TenzzaDB GPU-Based Scheduler.
// Portable across NVIDIA CUDA and AMD ROCm HIP (zero raw cuda* APIs, zero stream-0 sync).

#include "pipeline/gpu_scheduler/host_io_proxy.hpp"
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
#include <fcntl.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define TENZZA_GPUSCHED_HAS_IO_URING 1
#endif
#endif

namespace tenzza::pipeline::gpu_sched {

namespace {

constexpr uint64_t kAlign4K = 4096ULL;
constexpr uint64_t kDefaultStagingSlotBytes = 2ULL << 20;
constexpr uint64_t kMaxStagingSlotBytes = 64ULL << 20;
constexpr uint32_t kMaxStagingSlots = 32u;
constexpr uint32_t kMinStagingSlots = 4u;
constexpr uint32_t kMaxCoalesceRunItems = 16u;

inline uint64_t AlignDown4K(uint64_t v) noexcept {
    return v & ~(kAlign4K - 1ULL);
}

inline uint64_t AlignUp4K(uint64_t v) noexcept {
    return (v + (kAlign4K - 1ULL)) & ~(kAlign4K - 1ULL);
}

} // namespace

struct HostIoProxy::UringState {
#ifdef TENZZA_GPUSCHED_HAS_IO_URING
    int ring_fd = -1;
    void *sq_ptr = nullptr;
    void *cq_ptr = nullptr;
    struct io_uring_sqe *sqes = nullptr;
    size_t sq_sz = 0u;
    size_t cq_sz = 0u;
    size_t sqes_sz = 0u;
    bool single_mmap = false;
    uint32_t *sq_head = nullptr;
    uint32_t *sq_tail = nullptr;
    uint32_t *sq_mask = nullptr;
    uint32_t *sq_array = nullptr;
    uint32_t *cq_head = nullptr;
    uint32_t *cq_tail = nullptr;
    uint32_t *cq_mask = nullptr;
    struct io_uring_cqe *cqes = nullptr;
    uint32_t sq_entries = 0u;

    bool Init(uint32_t depth) {
        Close();
        struct io_uring_params p{};
        ring_fd = static_cast<int>(::syscall(SYS_io_uring_setup, depth, &p));
        if (ring_fd < 0 || p.sq_entries == 0u) {
            ring_fd = -1;
            return false;
        }
        sq_sz = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
        sqes_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
        single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0u;
        const size_t ring_map_sz = single_mmap ? std::max(sq_sz, cq_sz) : sq_sz;
        sq_ptr = ::mmap(nullptr, ring_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            sq_ptr = nullptr;
            Close();
            return false;
        }
        if (single_mmap) {
            cq_ptr = sq_ptr;
            sq_sz = ring_map_sz;
            cq_sz = 0u;
        } else {
            cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                            ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                cq_ptr = nullptr;
                Close();
                return false;
            }
        }
        void *sqes_map = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes_map == MAP_FAILED) {
            Close();
            return false;
        }
        sqes = static_cast<struct io_uring_sqe *>(sqes_map);
        sq_head = reinterpret_cast<uint32_t *>(static_cast<char *>(sq_ptr) + p.sq_off.head);
        sq_tail = reinterpret_cast<uint32_t *>(static_cast<char *>(sq_ptr) + p.sq_off.tail);
        sq_mask = reinterpret_cast<uint32_t *>(static_cast<char *>(sq_ptr) + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t *>(static_cast<char *>(sq_ptr) + p.sq_off.array);
        cq_head = reinterpret_cast<uint32_t *>(static_cast<char *>(cq_ptr) + p.cq_off.head);
        cq_tail = reinterpret_cast<uint32_t *>(static_cast<char *>(cq_ptr) + p.cq_off.tail);
        cq_mask = reinterpret_cast<uint32_t *>(static_cast<char *>(cq_ptr) + p.cq_off.ring_mask);
        cqes = reinterpret_cast<struct io_uring_cqe *>(static_cast<char *>(cq_ptr) + p.cq_off.cqes);
        sq_entries = p.sq_entries;
        return true;
    }

    void Close() {
        if (sqes != nullptr) {
            ::munmap(sqes, sqes_sz);
            sqes = nullptr;
        }
        if (!single_mmap && cq_ptr != nullptr) {
            ::munmap(cq_ptr, cq_sz);
        }
        cq_ptr = nullptr;
        if (sq_ptr != nullptr) {
            ::munmap(sq_ptr, sq_sz);
            sq_ptr = nullptr;
        }
        if (ring_fd >= 0) {
            ::close(ring_fd);
            ring_fd = -1;
        }
        sq_entries = 0u;
    }

    bool Ready() const noexcept { return ring_fd >= 0 && sqes != nullptr; }

    int ReadSync(int fd, void *buf, uint32_t len, uint64_t off, ssize_t &got_out) {
        if (!Ready()) return ENOSYS;
        uint32_t t = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        const uint32_t idx = t & *sq_mask;
        struct io_uring_sqe &sqe = sqes[idx];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = IORING_OP_READ;
        sqe.fd = fd;
        sqe.off = off;
        sqe.addr = reinterpret_cast<uint64_t>(buf);
        sqe.len = len;
        sqe.user_data = 1ULL;
        sq_array[idx] = idx;
        __atomic_store_n(sq_tail, t + 1u, __ATOMIC_RELEASE);

        uint32_t to_submit = 1u;
        while (__atomic_load_n(cq_head, __ATOMIC_RELAXED) ==
               __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE)) {
            const long rc = ::syscall(SYS_io_uring_enter, ring_fd, to_submit, 1u,
                                      IORING_ENTER_GETEVENTS, nullptr, 0);
            if (rc < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                return errno;
            }
            const uint32_t consumed = static_cast<uint32_t>(rc);
            to_submit = (consumed >= to_submit) ? 0u : (to_submit - consumed);
        }

        uint32_t h = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
        const int32_t res = cqes[h & *cq_mask].res;
        __atomic_store_n(cq_head, h + 1u, __ATOMIC_RELEASE);
        if (res < 0) return -res;
        got_out = static_cast<ssize_t>(res);
        return 0;
    }
#else
    bool Init(uint32_t) { return false; }
    void Close() {}
    bool Ready() const noexcept { return false; }
    int ReadSync(int, void *, uint32_t, uint64_t, ssize_t &) { return ENOSYS; }
#endif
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

    uint32_t cap = (cfg_.sq_ring_capacity == 0u) ? kDefaultSqRingCapacity : cfg_.sq_ring_capacity;
    cap = NextPow2U32(cap);
    if (cap < kMinSqRingCapacity) cap = kMinSqRingCapacity;
    if (cap > kMaxSqRingCapacity) cap = kMaxSqRingCapacity;
    ring_cap_ = cap;
    ring_mask_ = cap - 1u;

    if (cfg_.max_in_flight_ios == 0u) cfg_.max_in_flight_ios = kDefaultMaxInFlightIos;
    if (cfg_.max_in_flight_ios > 256u) cfg_.max_in_flight_ios = 256u;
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

    // Allocate ONLY tiny (< 256 KiB) host-mapped coherent ring (0 bytes GPU VRAM!).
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
    const uint32_t uring_depth = NextPow2U32(std::max<uint32_t>(32u, cfg_.max_in_flight_ios * 2u));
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
    // Cap total staging pinned RAM at ~64 MiB when slot size grows.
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
        session_meta_ = meta;
        sq_head_local_ = 0u;
        cq_tail_local_ = 0u;
        session_coalesced_ios_ = 0ULL;
        session_spill_bytes_ = 0ULL;
        session_unspill_bytes_ = 0ULL;
        session_io_errors_ = 0u;
        session_last_errno_ = 0;
        session_aborted_ = false;

        // Reset mapped ring cleanly while both GPU and proxy worker are quiescent.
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

    // Group adjacent coalescable OP_READ_SUBPAGE requests by (fd, file_offset).
    if (cfg_.enable_coalescing != 0u && batch.size() > 1u) {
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

        // Wait for a free staging slot while polling completed DMAs.
        while (free_staging_.empty()) {
            PollCompletedDmas();
            if (session_stop_req_.load(std::memory_order_acquire) ||
                stop_worker_.load(std::memory_order_acquire)) {
                return;
            }
            if (free_staging_.empty()) std::this_thread::yield();
        }

        auto item_val_reserve = [](const GpuIoSqEntry &e) noexcept -> uint64_t {
            return ((e.flags & kSqFlagHasValidSpan) != 0u && e.aux_len > 0u)
                       ? AlignUp4K(static_cast<uint64_t>(e.aux_len) + kAlign4K)
                       : 0ULL;
        };

        const GpuIoSqEntry &first = batch[pos];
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
                                       ((cand.flags & kSqFlagCoalescable) != 0u);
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

        // Execute ONE physical read covering [run_start_off, run_end_off).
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

        // Pack all 24B FOR_BP headers contiguously first, then AlignUp4K once for validity spans.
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
    if (sqe.byte_length == 0ULL || sqe.dst_gpu_ptr == 0ULL) {
        HandleAbort(EINVAL);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EINVAL, 0ULL);
        return;
    }
    SpillRecord rec{};
    rec.bytes = sqe.byte_length;
    const uint64_t spill_id = next_spill_id_++;

    // Tier-1 pinned host RAM up to cfg_.host_spill_cap_bytes (overflow-safe check).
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

    // Tier-2 unlinked NVMe temp file fallback.
    std::string tmpl = spill_dir_ + "/tenzza_gpusched_spill_XXXXXX";
    std::vector<char> path_buf(tmpl.begin(), tmpl.end());
    path_buf.push_back('\0');
    const int tfd = ::mkstemp(path_buf.data());
    if (tfd < 0) {
        const int err = errno;
        HandleAbort(err);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, err, 0ULL);
        return;
    }
    (void)::unlink(path_buf.data());

    std::vector<uint8_t> bounce(static_cast<size_t>(sqe.byte_length));
    if (hipMemcpyAsync(bounce.data(), reinterpret_cast<const void *>(sqe.dst_gpu_ptr),
                       bounce.size(), hipMemcpyDeviceToHost, s_dma_) != hipSuccess) {
        (void)hipGetLastError();
        ::close(tfd);
        HandleAbort(EIO);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EIO, 0ULL);
        return;
    }
    tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);

    size_t written = 0u;
    while (written < bounce.size()) {
        const ssize_t n = ::pwrite(tfd, bounce.data() + written, bounce.size() - written,
                                   static_cast<off_t>(written));
        if (n < 0) {
            if (errno == EINTR) continue;
            const int err = errno;
            ::close(tfd);
            HandleAbort(err);
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, err, 0ULL);
            return;
        }
        if (n == 0) {
            ::close(tfd);
            HandleAbort(ENOSPC);
            EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, ENOSPC, 0ULL);
            return;
        }
        written += static_cast<size_t>(n);
    }
    rec.tmp_fd = tfd;
    spill_records_[spill_id] = rec;
    session_spill_bytes_ += sqe.byte_length;
    __atomic_store_n(&h_hdr_->host_spill_bytes, session_spill_bytes_, __ATOMIC_RELEASE);
    EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_OK, 0, spill_id);
}

void HostIoProxy::ProcessUnspillOp(const GpuIoSqEntry &sqe) {
    const uint64_t spill_id = sqe.file_offset;
    auto it = spill_records_.find(spill_id);
    if (it == spill_records_.end() || sqe.dst_gpu_ptr == 0ULL) {
        HandleAbort(EINVAL);
        EmitCqe(sqe.opcode, sqe.item_id, sqe.slot_idx, sqe.col_idx, CQ_STATUS_ERROR, EINVAL, 0ULL);
        return;
    }
    SpillRecord rec = it->second;
    spill_records_.erase(it);

    if (sqe.byte_length != 0ULL && sqe.byte_length < rec.bytes) {
        if (rec.pinned_buf != nullptr) {
            if (pinned_spill_used_ >= rec.bytes) pinned_spill_used_ -= rec.bytes;
            (void)hipHostFree(rec.pinned_buf);
        }
        if (rec.tmp_fd >= 0) ::close(rec.tmp_fd);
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
    } else if (rec.tmp_fd >= 0) {
        std::vector<uint8_t> bounce(static_cast<size_t>(rec.bytes));
        size_t got = 0u;
        ok = true;
        while (got < bounce.size()) {
            const ssize_t n = ::pread(rec.tmp_fd, bounce.data() + got, bounce.size() - got,
                                      static_cast<off_t>(got));
            if (n < 0) {
                if (errno == EINTR) continue;
                err = errno;
                ok = false;
                break;
            }
            if (n == 0) {
                err = EIO;
                ok = false;
                break;
            }
            got += static_cast<size_t>(n);
        }
        ::close(rec.tmp_fd);
        if (ok) {
            if (hipMemcpyAsync(reinterpret_cast<void *>(sqe.dst_gpu_ptr), bounce.data(),
                               bounce.size(), hipMemcpyHostToDevice, s_dma_) == hipSuccess) {
                tenzza::runtime::SyncStreamOnDevice(device_id_, s_dma_);
            } else {
                (void)hipGetLastError();
                err = EIO;
                ok = false;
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
    std::vector<GpuIoSqEntry> read_batch;
    read_batch.reserve(64u);

    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this]() {
                return stop_worker_.load(std::memory_order_acquire) || session_active_;
            });
            if (stop_worker_.load(std::memory_order_acquire)) break;
        }

        // Active query polling loop (exits within < 200 us on cancel or session end).
        while (true) {
            if (session_meta_.cancel_token_handle != 0ULL &&
                tenzza::runtime::IsCancelTokenTriggered(session_meta_.cancel_token_handle)) {
                HandleAbort(TENZZA_PRIM_ERR_CANCELLED);
            }

            PollCompletedDmas();

            read_batch.clear();
            bool saw_shutdown = false;
            while (read_batch.size() < cfg_.max_in_flight_ios) {
                const uint32_t idx = sq_head_local_ & ring_mask_;
                if (__atomic_load_n(&h_sq_[idx].ready, __ATOMIC_ACQUIRE) == 0u) break;
                const GpuIoSqEntry sqe = h_sq_[idx];
                __atomic_store_n(&h_sq_[idx].ready, 0u, __ATOMIC_RELEASE);
                ++sq_head_local_;
                __atomic_store_n(&h_hdr_->sq_head, sq_head_local_, __ATOMIC_RELEASE);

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
                } else if (sqe.opcode == OP_UNSPILL_SLAB) {
                    if (!read_batch.empty()) {
                        ProcessReadBatch(read_batch);
                        read_batch.clear();
                    }
                    ProcessUnspillOp(sqe);
                } else {
                    read_batch.push_back(sqe);
                }
            }

            const bool did_work = !read_batch.empty();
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
                std::this_thread::sleep_for(std::chrono::microseconds(50));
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
