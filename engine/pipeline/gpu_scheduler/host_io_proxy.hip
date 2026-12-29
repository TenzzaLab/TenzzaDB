// SPDX-License-Identifier: Apache-2.0
// Pluggable Coalescing Host I/O & Async DMA Proxy for TenzzaDB GPU-Based Scheduler.
// Supports Linux raw io_uring (with O_DIRECT + EINVAL buffered fallback), pread fallback,
// optional cuFile GDS probe, adjacent sub-page coalescing, multi-span & outer-decompressed
// sub-page assembly across all 6 TzdbSubPageLayoutKind layouts, and unified spill backing.
// Portable across NVIDIA CUDA and AMD ROCm HIP (zero raw cuda* APIs, zero stream-0 sync).

#include "pipeline/gpu_scheduler/host_io_proxy.hpp"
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

// ============================================================================
// Optional Host libzstd Dynamic Loader (Zero DT_NEEDED, GPU ZSTD Fallback)
// ============================================================================

struct DynZstdApi {
    using DecompressFn = size_t (*)(void *, size_t, const void *, size_t);
    using IsErrorFn = unsigned (*)(size_t);
    DecompressFn decompress = nullptr;
    IsErrorFn is_error = nullptr;
};

const DynZstdApi &GetDynZstdApi() noexcept {
    static DynZstdApi api{};
    static std::once_flag once;
    std::call_once(once, []() {
        auto try_handle = [](void *h) -> bool {
            if (h == nullptr) return false;
            auto d = reinterpret_cast<DynZstdApi::DecompressFn>(::dlsym(h, "ZSTD_decompress"));
            auto e = reinterpret_cast<DynZstdApi::IsErrorFn>(::dlsym(h, "ZSTD_isError"));
            if (d != nullptr && e != nullptr) {
                api.decompress = d;
                api.is_error = e;
                return true;
            }
            return false;
        };
        if (try_handle(RTLD_DEFAULT)) return;
        const char *libs[] = {"libzstd.so.1", "libzstd.so"};
        for (const char *name : libs) {
            void *h = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (try_handle(h)) return;
        }
    });
    return api;
}

bool DecompressOuterBlock(uint8_t codec, const uint8_t *src, uint32_t src_bytes,
                          uint8_t *dst, uint32_t expected_dst_bytes,
                          hipStream_t s_dma, int &err_out) {
    err_out = 0;
    if (expected_dst_bytes == 0u) {
        if (src_bytes == 0u) return true;
        if (codec == TENZZA_CODEC_NONE) {
            err_out = EIO;
            return false;
        }
    }
    if (codec == TENZZA_CODEC_NONE || codec == TENZZA_CODEC_SNAPPY ||
        codec == TENZZA_CODEC_LZ4_RAW || codec == TENZZA_CODEC_RANS_32 ||
        codec == TENZZA_CODEC_LZ4_RANS) {
        const int32_t rc = tenzza_cpu_block_decompress(
            static_cast<int32_t>(codec), src, src_bytes, dst, expected_dst_bytes, nullptr);
        if (rc != TENZZA_CODEC_OK) {
            err_out = EIO;
            return false;
        }
        return true;
    }
    if (codec == TENZZA_CODEC_ZSTD) {
        const auto &zapi = GetDynZstdApi();
        if (zapi.decompress != nullptr && zapi.is_error != nullptr) {
            const size_t zrc = zapi.decompress(dst, expected_dst_bytes, src, src_bytes);
            if (!zapi.is_error(zrc) && zrc == expected_dst_bytes) {
                return true;
            }
            err_out = EIO;
            return false;
        }
        // Self-contained fallback: in-tree portable GPU RFC 8878 Zstd decompressor on s_dma.
        TenzzaCodecPageDesc pdesc{};
        pdesc.src_offset = 0ULL;
        pdesc.dst_offset = 0ULL;
        pdesc.compressed_bytes = src_bytes;
        pdesc.expected_uncompressed_bytes = expected_dst_bytes;
        pdesc.codec = TENZZA_CODEC_ZSTD;
        pdesc.flags = 0u;
        uint32_t actual = 0u;
        int32_t pstatus = 0;
        const int32_t rc = tenzza_codec_decompress_batch(
            &pdesc, 1u, src, src_bytes, dst, expected_dst_bytes, TENZZA_CODEC_FLAG_HOST_IO,
            reinterpret_cast<TenzzaStream>(s_dma), &actual, &pstatus);
        if (rc != TENZZA_CODEC_OK || pstatus != TENZZA_CODEC_OK || actual != expected_dst_bytes) {
            err_out = EIO;
            return false;
        }
        return true;
    }
    err_out = ENOTSUP;
    return false;
}

bool DecompressOuterFrameToVec(uint8_t outer_codec, const uint8_t *raw_src, uint32_t raw_bytes,
                               uint32_t expected_uncomp, hipStream_t s_dma,
                               std::vector<uint8_t> &out, int &err_out) {
    err_out = 0;
    const uint32_t eff_uncomp = (expected_uncomp > 0u) ? expected_uncomp : raw_bytes;
    if (eff_uncomp == 0u) {
        out.clear();
        return true;
    }
    if (outer_codec == TENZZA_CODEC_NONE) {
        if (raw_bytes < eff_uncomp) {
            err_out = EIO;
            return false;
        }
        out.assign(raw_src, raw_src + eff_uncomp);
        return true;
    }
    if (raw_bytes < sizeof(TzdbOuterFrameHeader)) {
        err_out = EIO;
        return false;
    }
    TzdbOuterFrameHeader fhdr{};
    std::memcpy(&fhdr, raw_src, sizeof(fhdr));
    if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
        fhdr.uncompressed_bytes != eff_uncomp) {
        err_out = EIO;
        return false;
    }
    const uint64_t hdr_total =
        sizeof(TzdbOuterFrameHeader) +
        static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total > raw_bytes) {
        err_out = EIO;
        return false;
    }
    const uint8_t *pay_base = raw_src + hdr_total;
    const uint64_t pay_avail = static_cast<uint64_t>(raw_bytes) - hdr_total;

    out.resize(eff_uncomp);
    uint32_t dst_pos = 0u;
    for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
        TzdbOuterBlockDesc bd{};
        std::memcpy(&bd, raw_src + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd), sizeof(bd));
        if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
            static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
            bd.uncompressed_bytes > eff_uncomp - dst_pos) {
            err_out = EIO;
            return false;
        }
        if (!DecompressOuterBlock(bd.codec, pay_base + bd.payload_offset, bd.compressed_bytes,
                                  out.data() + dst_pos, bd.uncompressed_bytes, s_dma, err_out)) {
            return false;
        }
        dst_pos += bd.uncompressed_bytes;
    }
    if (dst_pos != eff_uncomp) {
        err_out = EIO;
        return false;
    }
    return true;
}

// ============================================================================
// Per-Proxy Extended Session State & Chunk Caches (Zero host_io_proxy.hpp ABI Edits)
// ============================================================================

struct ChunkCacheKey {
    int fd = -1;
    uint64_t chunk_off = 0ULL;

    bool operator==(const ChunkCacheKey &o) const noexcept {
        return fd == o.fd && chunk_off == o.chunk_off;
    }
};

struct ChunkCacheKeyHash {
    size_t operator()(const ChunkCacheKey &k) const noexcept {
        return static_cast<size_t>(
            tzdb_mix64(k.chunk_off ^ 0x517CC1B727220A95ULL) ^
            (static_cast<uint64_t>(static_cast<uint32_t>(k.fd)) * 0x9E3779B97F4A7C15ULL));
    }
};

struct CachedOuterChunkInfo {
    TzdbOuterFrameHeader fhdr{};
    std::vector<TzdbOuterBlockDesc> blocks;
    uint64_t pay_base_file_off = 0ULL;
    uint32_t first_sp_blk = 0u;
    std::vector<uint8_t> decompressed_header;
    bool has_outer_val_block = false;
    uint32_t val_block_idx = 0u;
    bool val_rg_loaded = false;
    std::vector<uint8_t> decompressed_val_rg;
};

struct AlignedIoScratch {
    uint8_t *ptr = nullptr;
    size_t cap = 0u;

    bool Ensure(size_t need) noexcept {
        const size_t aligned_need = static_cast<size_t>(AlignUp4K(std::max<size_t>(need, 8192u)));
        if (ptr != nullptr && cap >= aligned_need) return true;
        void *new_ptr = nullptr;
        if (::posix_memalign(&new_ptr, static_cast<size_t>(kAlign4K), aligned_need) != 0 ||
            new_ptr == nullptr) {
            return false;
        }
        if (ptr != nullptr) std::free(ptr);
        ptr = static_cast<uint8_t *>(new_ptr);
        cap = aligned_need;
        return true;
    }

    void Release() noexcept {
        if (ptr != nullptr) {
            std::free(ptr);
            ptr = nullptr;
        }
        cap = 0u;
    }

    ~AlignedIoScratch() { Release(); }
    AlignedIoScratch() = default;
    AlignedIoScratch(const AlignedIoScratch &) = delete;
    AlignedIoScratch &operator=(const AlignedIoScratch &) = delete;
};

struct ProxyExtSessionState {
    ProxyExtendedMeta meta{};
    bool active = false;
    AlignedIoScratch io_bounce;
    AlignedIoScratch aux_bounce;
    AlignedIoScratch spill_bounce;
    std::unordered_map<ChunkCacheKey, CachedOuterChunkInfo, ChunkCacheKeyHash> outer_cache;
    std::unordered_map<ChunkCacheKey, std::vector<uint8_t>, ChunkCacheKeyHash> inner_hdr_cache;
    std::vector<uint8_t> work_tmp;
    int spill_tmp_fd = -1;
    bool spill_tmp_direct = false;
    uint64_t spill_tmp_next_off = 0ULL;
    std::unordered_map<uint64_t, uint64_t> spill_file_offs;

    void CloseSpillFile() noexcept {
        if (spill_tmp_fd >= 0) {
            ::close(spill_tmp_fd);
            spill_tmp_fd = -1;
        }
        spill_tmp_direct = false;
        spill_tmp_next_off = 0ULL;
        spill_file_offs.clear();
    }

    void ClearCaches() {
        outer_cache.clear();
        inner_hdr_cache.clear();
        work_tmp.clear();
        CloseSpillFile();
    }

    ~ProxyExtSessionState() { CloseSpillFile(); }
};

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
        const uint64_t need = AlignUp4K((foff - AlignDown4K(foff)) + len);
        if (!sc.Ensure(static_cast<size_t>(need))) {
            err_out = ENOMEM;
            return false;
        }
        return ExecuteReadSpan(fd, foff, len, sc.ptr, sc.cap, prefix_out, err_out);
    };

    // Helper: fetch & cache inner header/dict for outer_codec == NONE sliced chunks.
    auto get_cached_inner_hdr = [&](const ProxyChunkAssemblyMeta &cm,
                                    const std::vector<uint8_t> *&hdr_out,
                                    int &err_out) -> bool {
        hdr_out = nullptr;
        const uint32_t hbytes =
            (cm.inner_codec == TZDB_INNER_RAW_FIXED) ? 0u : cm.subpage_entry.header_bytes;
        if (hbytes == 0u) return true;
        const ChunkCacheKey key{cm.fd, cm.file_offset};
        auto it = ext->inner_hdr_cache.find(key);
        if (it != ext->inner_hdr_cache.end()) {
            hdr_out = &it->second;
            return true;
        }
        uint64_t pfx = 0ULL;
        if (!read_into_scratch(ext->aux_bounce, cm.fd, cm.file_offset, hbytes, pfx, err_out)) {
            return false;
        }
        std::vector<uint8_t> hbuf(ext->aux_bounce.ptr + pfx, ext->aux_bounce.ptr + pfx + hbytes);
        if (cm.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            if (!ExpandVarcharDictSubstreamHeaderIfNeeded(hbuf)) {
                err_out = EIO;
                return false;
            }
        }
        auto ins = ext->inner_hdr_cache.emplace(key, std::move(hbuf));
        hdr_out = &ins.first->second;
        return true;
    };

    // Helper: fetch & cache TZMB frame header + block table + decompressed leading blocks.
    auto get_cached_outer_chunk = [&](const ProxyChunkAssemblyMeta &cm,
                                      CachedOuterChunkInfo *&info_out,
                                      int &err_out) -> bool {
        info_out = nullptr;
        const ChunkCacheKey key{cm.fd, cm.file_offset};
        auto it = ext->outer_cache.find(key);
        if (it != ext->outer_cache.end()) {
            info_out = &it->second;
            return true;
        }
        const uint32_t sp0 = cm.subpage_entry.sp_offsets[0];
        uint64_t init_len =
            (sp0 >= sizeof(TzdbOuterFrameHeader) && sp0 <= cm.compressed_bytes)
                ? static_cast<uint64_t>(sp0)
                : static_cast<uint64_t>(cm.compressed_bytes);
        if (init_len < sizeof(TzdbOuterFrameHeader)) {
            err_out = EIO;
            return false;
        }
        uint64_t pfx = 0ULL;
        if (!read_into_scratch(ext->aux_bounce, cm.fd, cm.file_offset, init_len, pfx, err_out)) {
            return false;
        }
        const uint8_t *raw = ext->aux_bounce.ptr + pfx;
        CachedOuterChunkInfo info{};
        std::memcpy(&info.fhdr, raw, sizeof(info.fhdr));
        if (info.fhdr.magic != TZDB_OUTER_FRAME_MAGIC || info.fhdr.num_blocks == 0u) {
            err_out = EIO;
            return false;
        }
        const uint64_t hdr_total =
            sizeof(TzdbOuterFrameHeader) +
            static_cast<uint64_t>(info.fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
        if (hdr_total > cm.compressed_bytes) {
            err_out = EIO;
            return false;
        }
        if (hdr_total > init_len) {
            init_len = hdr_total;
            if (!read_into_scratch(ext->aux_bounce, cm.fd, cm.file_offset, init_len, pfx, err_out)) {
                return false;
            }
            raw = ext->aux_bounce.ptr + pfx;
        }
        info.blocks.resize(info.fhdr.num_blocks);
        std::memcpy(info.blocks.data(), raw + sizeof(TzdbOuterFrameHeader),
                    static_cast<size_t>(info.fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc));
        if (!ValidateOuterFrameBlocks(info.fhdr, info.blocks, cm.compressed_bytes,
                                      cm.uncompressed_bytes, hdr_total)) {
            err_out = EIO;
            return false;
        }
        info.pay_base_file_off = cm.file_offset + hdr_total;
        info.first_sp_blk = cm.subpage_entry.aux_u32;
        if (info.first_sp_blk > info.fhdr.num_blocks) {
            err_out = EIO;
            return false;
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
        if (lead_end_rel > init_len) {
            init_len = lead_end_rel;
            if (!read_into_scratch(ext->aux_bounce, cm.fd, cm.file_offset, init_len, pfx, err_out)) {
                return false;
            }
            raw = ext->aux_bounce.ptr + pfx;
        }

        info.decompressed_header.resize(static_cast<size_t>(lead_uncomp_total));
        uint64_t dst_off = 0ULL;
        for (uint32_t b = 0u; b < info.first_sp_blk; ++b) {
            const auto &bd = info.blocks[b];
            if (!DecompressOuterBlock(bd.codec, raw + hdr_total + bd.payload_offset,
                                      bd.compressed_bytes, info.decompressed_header.data() + dst_off,
                                      bd.uncompressed_bytes, s_dma_, err_out)) {
                return false;
            }
            dst_off += bd.uncompressed_bytes;
        }
        if (cm.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
            !info.decompressed_header.empty()) {
            if (!ExpandVarcharDictSubstreamHeaderIfNeeded(info.decompressed_header)) {
                err_out = EIO;
                return false;
            }
        }
        if (CodecHasTrailingValidityBitmask(cm.inner_codec, cm.validity_mode) &&
            (cm.subpage_entry.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) != 0u) {
            info.has_outer_val_block = true;
            info.val_block_idx = info.fhdr.num_blocks - 1u;
        }
        auto ins = ext->outer_cache.emplace(key, std::move(info));
        info_out = &ins.first->second;
        return true;
    };

    // Helper: lazily read & decompress full-RG trailing outer validity block.
    auto ensure_cached_outer_val = [&](const ProxyChunkAssemblyMeta &cm,
                                       CachedOuterChunkInfo &info,
                                       int &err_out) -> bool {
        if (info.val_rg_loaded) return true;
        if (!info.has_outer_val_block || info.val_block_idx >= info.blocks.size()) {
            err_out = EIO;
            return false;
        }
        const auto &vbd = info.blocks[info.val_block_idx];
        const uint32_t rg_val_bytes = tzdb_valid_bitmask_bytes(cm.row_count);
        if (vbd.uncompressed_bytes < rg_val_bytes) {
            err_out = EIO;
            return false;
        }
        uint64_t vpfx = 0ULL;
        if (!read_into_scratch(ext->aux_bounce, cm.fd, info.pay_base_file_off + vbd.payload_offset,
                               vbd.compressed_bytes, vpfx, err_out)) {
            return false;
        }
        ext->work_tmp.resize(vbd.uncompressed_bytes);
        if (!DecompressOuterBlock(vbd.codec, ext->aux_bounce.ptr + vpfx, vbd.compressed_bytes,
                                  ext->work_tmp.data(), vbd.uncompressed_bytes, s_dma_, err_out)) {
            return false;
        }
        // Validity bitmask sits at exact tail of inner payload (skips any 0..7 leading pad bytes).
        const size_t tail_start = static_cast<size_t>(vbd.uncompressed_bytes - rg_val_bytes);
        info.decompressed_val_rg.assign(ext->work_tmp.begin() + static_cast<std::ptrdiff_t>(tail_start),
                                        ext->work_tmp.end());
        info.val_rg_loaded = true;
        return true;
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

        while (free_staging_.empty()) {
            PollCompletedDmas();
            if (session_stop_req_.load(std::memory_order_acquire) ||
                stop_worker_.load(std::memory_order_acquire)) {
                return;
            }
            if (free_staging_.empty()) std::this_thread::yield();
        }

        const GpuIoSqEntry &first = batch[pos];
        const bool is_ext = ext_ready && ((first.flags & kSqFlagAssembleExtended) != 0u);

        // ====================================================================
        // Extended Assembly Path (All 6 TzdbSubPageLayoutKind + Outer Codecs)
        // ====================================================================
        if (is_ext) {
            const bool first_coal = (cfg_.enable_coalescing != 0u) &&
                                    (first.opcode == OP_READ_SUBPAGE) &&
                                    ((first.flags & kSqFlagCoalescable) != 0u);

            const ProxyChunkAssemblyMeta *first_cm = nullptr;
            uint64_t first_cap = 0ULL;
            uint32_t dummy0 = 0u, dummy1 = 0u, dummy2 = 0u;
            if (!lookup_ext_sqe(first, first_cm, first_cap, dummy0, dummy1, dummy2)) {
                HandleAbort(EINVAL);
                EmitCqe(first.opcode, first.item_id, first.slot_idx, first.col_idx,
                        CQ_STATUS_ERROR, EINVAL, 0ULL);
                ++pos;
                continue;
            }

            size_t run_end_idx = pos + 1u;
            uint64_t run_start_off = first.file_offset;
            uint64_t run_end_off = first.file_offset + first.byte_length;
            uint64_t run_stage_need = AlignUpBytes(first_cap, 16ULL);

            if (first_coal) {
                while (run_end_idx < batch.size() && (run_end_idx - pos) < kMaxCoalesceRunItems) {
                    const GpuIoSqEntry &cand = batch[run_end_idx];
                    if ((cand.flags & kSqFlagAssembleExtended) == 0u ||
                        (cand.flags & kSqFlagCoalescable) == 0u ||
                        cand.opcode != OP_READ_SUBPAGE ||
                        cand.fd != first.fd) {
                        break;
                    }
                    if (cand.file_offset < run_start_off ||
                        cand.file_offset > run_end_off + kCoalesceMaxGapBytes) {
                        break;
                    }
                    const ProxyChunkAssemblyMeta *cand_cm = nullptr;
                    uint64_t cand_cap = 0ULL;
                    if (!lookup_ext_sqe(cand, cand_cm, cand_cap, dummy0, dummy1, dummy2)) break;
                    const uint64_t next_end =
                        std::max(run_end_off, cand.file_offset + cand.byte_length);
                    const uint64_t next_stage = run_stage_need + AlignUpBytes(cand_cap, 16ULL);
                    if (next_end - run_start_off > kCoalesceMaxSpanBytes ||
                        next_stage > staging_slot_bytes_) {
                        break;
                    }
                    run_end_off = next_end;
                    run_stage_need = next_stage;
                    ++run_end_idx;
                }
            }

            const size_t run_len = run_end_idx - pos;
            if (run_len >= 2u) {
                session_coalesced_ios_ += static_cast<uint64_t>(run_len - 1u);
                __atomic_store_n(&h_hdr_->host_coalesced_ios, session_coalesced_ios_,
                                 __ATOMIC_RELEASE);
            }

            const uint32_t sidx = free_staging_.back();
            free_staging_.pop_back();
            auto &slot = staging_slots_[sidx];
            slot.pending_cqes.clear();
            slot.pending_bytes.clear();

            bool run_ok = true;
            int fail_err = 0;
            uint64_t coal_prefix = 0ULL;
            if (first_coal) {
                // Execute ONE coalesced physical read covering [run_start_off, run_end_off).
                if (!read_into_scratch(ext->io_bounce, first.fd, run_start_off,
                                       run_end_off - run_start_off, coal_prefix, fail_err)) {
                    run_ok = false;
                }
            }

            uint64_t stage_cursor = 0ULL;
            for (size_t k = pos; run_ok && k < run_end_idx; ++k) {
                const GpuIoSqEntry &sqe = batch[k];
                const ProxyChunkAssemblyMeta *cm_ptr = nullptr;
                uint64_t slot_cap = 0ULL;
                uint32_t sp_local = 0u, sp_rows = 0u, sp_row_start = 0u;
                if (!lookup_ext_sqe(sqe, cm_ptr, slot_cap, sp_local, sp_rows, sp_row_start)) {
                    run_ok = false;
                    fail_err = EINVAL;
                    break;
                }
                const ProxyChunkAssemblyMeta &cm = *cm_ptr;
                const uint8_t eff_layout =
                    (sqe.opcode == OP_READ_RG)
                        ? static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG)
                        : cm.eff_layout_kind;
                uint8_t *item_dst = slot.base + stage_cursor;
                const uint64_t item_avail = std::min<uint64_t>(
                    slot_cap, staging_slot_bytes_ - stage_cursor);
                uint64_t assembled_bytes = 0ULL;

                if (cm.validity_mode == TZDB_VAL_ALL_NULL) {
                    if (cm.fd < 0) {
                        run_ok = false;
                        fail_err = EBADF;
                        break;
                    }
                    assembled_bytes = 0ULL;
                } else if (eff_layout == TZDB_SP_LAYOUT_WHOLE_RG) {
                    uint64_t rpfx = 0ULL;
                    if (!read_into_scratch(ext->io_bounce, cm.fd, cm.file_offset,
                                           cm.compressed_bytes, rpfx, fail_err)) {
                        run_ok = false;
                        break;
                    }
                    if (!DecompressOuterFrameToVec(cm.outer_codec, ext->io_bounce.ptr + rpfx,
                                                   cm.compressed_bytes, cm.uncompressed_bytes,
                                                   s_dma_, ext->work_tmp, fail_err)) {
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
                    const uint32_t vlen = has_vbit ? SpValidBitmaskBytes(sp_rows) : 0u;
                    auto write_inner_val = [&](uint32_t val_off) -> bool {
                        if (vlen == 0u) return true;
                        const uint64_t vfile_off =
                            cm.file_offset + cm.subpage_entry.valid_offset +
                            (static_cast<uint64_t>(sp_row_start) / 8ULL);
                        uint64_t vpfx = 0ULL;
                        if (!read_into_scratch(ext->aux_bounce, cm.fd, vfile_off, vlen, vpfx,
                                               fail_err)) {
                            return false;
                        }
                        std::memcpy(item_dst + val_off, ext->aux_bounce.ptr + vpfx, vlen);
                        return true;
                    };
                    auto write_outer_val = [&](CachedOuterChunkInfo &oinfo, uint32_t val_off) -> bool {
                        if (vlen == 0u) return true;
                        if (!ensure_cached_outer_val(cm, oinfo, fail_err)) return false;
                        const size_t vs = static_cast<size_t>(sp_row_start / 8u);
                        if (vs + vlen > oinfo.decompressed_val_rg.size()) {
                            fail_err = EIO;
                            return false;
                        }
                        std::memcpy(item_dst + val_off, oinfo.decompressed_val_rg.data() + vs, vlen);
                        return true;
                    };
                    auto write_sp_hdr = [&](uint32_t hlen, uint32_t doff, uint32_t dlen,
                                            uint32_t voff, uint32_t aoff, uint32_t abytes) {
                        const AssembledSubPageHeader ah{kAssembledSpMagic, hlen, doff,   dlen,
                                                        voff,              aoff, abytes, sp_rows};
                        std::memcpy(item_dst, &ah, sizeof(ah));
                    };

                    if (eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
                        const std::vector<uint8_t> *hdr_vec = nullptr;
                        if (!get_cached_inner_hdr(cm, hdr_vec, fail_err)) {
                            run_ok = false;
                            break;
                        }
                        const uint32_t hdr_len =
                            hdr_vec ? static_cast<uint32_t>(hdr_vec->size()) : 0u;
                        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
                        const uint32_t dlen = static_cast<uint32_t>(sqe.byte_length);
                        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count,
                                                      sp_rows, hdr_vec ? hdr_vec->data() : nullptr,
                                                      hdr_len, dlen, sp_rows)) {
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
                        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, sp_rows);
                        if (hdr_len > 0u) std::memcpy(item_dst + 32u, hdr_vec->data(), hdr_len);
                        if (dlen > 0u) {
                            const uint8_t *dsrc = nullptr;
                            if (first_coal) {
                                dsrc = ext->io_bounce.ptr + coal_prefix +
                                       (sqe.file_offset - run_start_off);
                            } else {
                                uint64_t dpfx = 0ULL;
                                if (!read_into_scratch(ext->aux_bounce, cm.fd, sqe.file_offset, dlen,
                                                       dpfx, fail_err)) {
                                    run_ok = false;
                                    break;
                                }
                                dsrc = ext->aux_bounce.ptr + dpfx;
                            }
                            std::memcpy(item_dst + data_off, dsrc, dlen);
                        }
                        if (!write_inner_val(val_off)) {
                            run_ok = false;
                            break;
                        }
                        assembled_bytes = total_need;
                    } else if (eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) {
                        CachedOuterChunkInfo *oinfo = nullptr;
                        if (!get_cached_outer_chunk(cm, oinfo, fail_err)) {
                            run_ok = false;
                            break;
                        }
                        const uint32_t blk_idx = oinfo->first_sp_blk + sp_local;
                        if (blk_idx >= oinfo->blocks.size()) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        const auto &bd = oinfo->blocks[blk_idx];
                        const uint32_t hdr_len =
                            static_cast<uint32_t>(oinfo->decompressed_header.size());
                        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
                        const uint32_t dlen = bd.uncompressed_bytes;
                        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count,
                                                      sp_rows, oinfo->decompressed_header.data(),
                                                      hdr_len, dlen, sp_rows)) {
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
                        const uint64_t exact_blk_off = oinfo->pay_base_file_off + bd.payload_offset;
                        const uint8_t *csrc = nullptr;
                        if (first_coal && sqe.file_offset == exact_blk_off &&
                            sqe.byte_length == bd.compressed_bytes) {
                            csrc = ext->io_bounce.ptr + coal_prefix +
                                   (sqe.file_offset - run_start_off);
                        } else {
                            uint64_t cpfx = 0ULL;
                            if (!read_into_scratch(ext->aux_bounce, cm.fd, exact_blk_off,
                                                   bd.compressed_bytes, cpfx, fail_err)) {
                                run_ok = false;
                                break;
                            }
                            csrc = ext->aux_bounce.ptr + cpfx;
                        }
                        if (!DecompressOuterBlock(bd.codec, csrc, bd.compressed_bytes,
                                                  item_dst + data_off, dlen, s_dma_, fail_err) ||
                            !write_outer_val(*oinfo, val_off)) {
                            run_ok = false;
                            break;
                        }
                        if (hdr_len > 0u) {
                            std::memcpy(item_dst + 32u, oinfo->decompressed_header.data(), hdr_len);
                        }
                        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, sp_rows);
                        assembled_bytes = total_need;
                    } else if (eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER) {
                        const std::vector<uint8_t> *hdr_vec = nullptr;
                        if (!get_cached_inner_hdr(cm, hdr_vec, fail_err)) {
                            run_ok = false;
                            break;
                        }
                        const uint32_t planes = (cm.subpage_entry.flags >> 8u) & 0xFFu;
                        const uint32_t hdr_len =
                            hdr_vec ? static_cast<uint32_t>(hdr_vec->size()) : 0u;
                        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
                        const uint32_t dlen = planes * sp_rows;
                        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count,
                                                      sp_rows, hdr_vec ? hdr_vec->data() : nullptr,
                                                      hdr_len, dlen, sp_rows)) {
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
                        for (uint32_t p = 0u; p < planes; ++p) {
                            const uint64_t p_off =
                                cm.file_offset + cm.subpage_entry.sp_offsets[0] +
                                static_cast<uint64_t>(p) * cm.row_count + sp_row_start;
                            uint64_t ppfx = 0ULL;
                            if (!read_into_scratch(ext->aux_bounce, cm.fd, p_off, sp_rows, ppfx,
                                                   fail_err)) {
                                run_ok = false;
                                break;
                            }
                            if (sp_rows > 0u) {
                                std::memcpy(item_dst + data_off + static_cast<size_t>(p) * sp_rows,
                                            ext->aux_bounce.ptr + ppfx, sp_rows);
                            }
                        }
                        if (!run_ok || !write_inner_val(val_off)) {
                            run_ok = false;
                            break;
                        }
                        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, sp_rows);
                        assembled_bytes = total_need;
                    } else if (eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
                        CachedOuterChunkInfo *oinfo = nullptr;
                        if (!get_cached_outer_chunk(cm, oinfo, fail_err)) {
                            run_ok = false;
                            break;
                        }
                        const uint32_t planes = (cm.subpage_entry.flags >> 8u) & 0xFFu;
                        const uint32_t nsp = cm.subpage_entry.num_subpages;
                        if (oinfo->first_sp_blk + planes * nsp > oinfo->blocks.size()) {
                            run_ok = false;
                            fail_err = EIO;
                            break;
                        }
                        const uint32_t hdr_len =
                            static_cast<uint32_t>(oinfo->decompressed_header.size());
                        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
                        const uint32_t dlen = planes * sp_rows;
                        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count,
                                                      sp_rows, oinfo->decompressed_header.data(),
                                                      hdr_len, dlen, sp_rows)) {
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
                            std::memcpy(item_dst + 32u, oinfo->decompressed_header.data(), hdr_len);
                        }
                        for (uint32_t p = 0u; p < planes; ++p) {
                            const auto &bd = oinfo->blocks[oinfo->first_sp_blk + p * nsp + sp_local];
                            if (bd.uncompressed_bytes != sp_rows) {
                                run_ok = false;
                                fail_err = EIO;
                                break;
                            }
                            uint64_t ppfx = 0ULL;
                            if (!read_into_scratch(ext->aux_bounce, cm.fd,
                                                   oinfo->pay_base_file_off + bd.payload_offset,
                                                   bd.compressed_bytes, ppfx, fail_err) ||
                                !DecompressOuterBlock(
                                    bd.codec, ext->aux_bounce.ptr + ppfx, bd.compressed_bytes,
                                    item_dst + data_off + static_cast<size_t>(p) * sp_rows, sp_rows,
                                    s_dma_, fail_err)) {
                                run_ok = false;
                                break;
                            }
                        }
                        if (!run_ok || !write_outer_val(*oinfo, val_off)) {
                            run_ok = false;
                            break;
                        }
                        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, sp_rows);
                        assembled_bytes = total_need;
                    } else if (eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
                        const uint32_t offs_bytes = (sp_rows + 1u) * 4u;
                        const uint32_t data_off = 32u;
                        const uint32_t aux_off = SpAlignUp8(data_off + offs_bytes);
                        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count,
                                                      sp_rows, nullptr, 0u, offs_bytes, 0u)) {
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
                            const uint64_t off_file_pos =
                                cm.file_offset + 16ULL + static_cast<uint64_t>(sp_row_start) * 4ULL;
                            uint64_t opfx = 0ULL;
                            if (!read_into_scratch(ext->aux_bounce, cm.fd, off_file_pos, offs_bytes,
                                                   opfx, fail_err)) {
                                run_ok = false;
                                break;
                            }
                            std::memcpy(item_dst + data_off, ext->aux_bounce.ptr + opfx, offs_bytes);
                            if (str_len > 0u) {
                                const uint8_t *ssrc = nullptr;
                                if (first_coal) {
                                    ssrc = ext->io_bounce.ptr + coal_prefix +
                                           (sqe.file_offset - run_start_off);
                                } else {
                                    uint64_t spfx = 0ULL;
                                    if (!read_into_scratch(ext->aux_bounce, cm.fd, sqe.file_offset,
                                                           str_len, spfx, fail_err)) {
                                        run_ok = false;
                                        break;
                                    }
                                    ssrc = ext->aux_bounce.ptr + spfx;
                                }
                                std::memcpy(item_dst + aux_off, ssrc, str_len);
                            }
                            if (!write_inner_val(val_off)) {
                                run_ok = false;
                                break;
                            }
                            write_sp_hdr(0u, data_off, offs_bytes, val_off, aux_off, str_len);
                            assembled_bytes = total_need;
                        } else {
                            CachedOuterChunkInfo *oinfo = nullptr;
                            if (!get_cached_outer_chunk(cm, oinfo, fail_err)) {
                                run_ok = false;
                                break;
                            }
                            const uint32_t nsp = cm.subpage_entry.num_subpages;
                            const uint32_t off_blk = oinfo->first_sp_blk + sp_local;
                            const uint32_t bytes_blk = oinfo->first_sp_blk + nsp + sp_local;
                            if (bytes_blk >= oinfo->blocks.size()) {
                                run_ok = false;
                                fail_err = EIO;
                                break;
                            }
                            const auto &bd_off = oinfo->blocks[off_blk];
                            const auto &bd_bytes = oinfo->blocks[bytes_blk];
                            if (bd_off.uncompressed_bytes != sp_rows * 4u &&
                                bd_off.uncompressed_bytes != (sp_rows + 1u) * 4u) {
                                run_ok = false;
                                fail_err = EIO;
                                break;
                            }
                            const uint32_t str_len = bd_bytes.uncompressed_bytes;
                            const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(aux_off + str_len) : 0u;
                            const uint64_t total_need =
                                (vlen > 0u) ? (val_off + vlen) : (aux_off + str_len);
                            if (total_need > item_avail) {
                                run_ok = false;
                                fail_err = ENOBUFS;
                                break;
                            }
                            uint64_t opfx = 0ULL;
                            if (!read_into_scratch(ext->aux_bounce, cm.fd,
                                                   oinfo->pay_base_file_off + bd_off.payload_offset,
                                                   bd_off.compressed_bytes, opfx, fail_err) ||
                                !DecompressOuterBlock(bd_off.codec, ext->aux_bounce.ptr + opfx,
                                                      bd_off.compressed_bytes, item_dst + data_off,
                                                      bd_off.uncompressed_bytes, s_dma_, fail_err)) {
                                run_ok = false;
                                break;
                            }
                            if (bd_off.uncompressed_bytes == sp_rows * 4u) {
                                const uint32_t off0 =
                                    (sp_rows > 0u) ? SpReadU32Le(item_dst + data_off) : 0u;
                                SpWriteU32Le(item_dst + data_off + static_cast<size_t>(sp_rows) * 4u,
                                             off0 + str_len);
                            }
                            if (str_len > 0u || bd_bytes.compressed_bytes > 0u) {
                                uint64_t spfx = 0ULL;
                                if (!read_into_scratch(
                                        ext->aux_bounce, cm.fd,
                                        oinfo->pay_base_file_off + bd_bytes.payload_offset,
                                        bd_bytes.compressed_bytes, spfx, fail_err) ||
                                    !DecompressOuterBlock(bd_bytes.codec, ext->aux_bounce.ptr + spfx,
                                                          bd_bytes.compressed_bytes,
                                                          item_dst + aux_off, str_len, s_dma_,
                                                          fail_err)) {
                                    run_ok = false;
                                    break;
                                }
                            }
                            if (!write_outer_val(*oinfo, val_off)) {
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

            if (!run_ok) {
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
                        EmitCqe(batch[k].opcode, batch[k].item_id, batch[k].slot_idx,
                                batch[k].col_idx, CQ_STATUS_ERROR, EIO, 0ULL);
                    }
                    slot.pending_cqes.clear();
                    slot.pending_bytes.clear();
                    free_staging_.push_back(sidx);
                } else {
                    dma_pending_.push_back(sidx);
                }
            }
            pos = run_end_idx;
            continue;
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

        while (true) {
            if (session_meta_.cancel_token_handle != 0ULL &&
                tenzza::runtime::IsCancelTokenTriggered(session_meta_.cancel_token_handle)) {
                HandleAbort(TENZZA_PRIM_ERR_CANCELLED);
            }

            PollCompletedDmas();

            read_batch.clear();
            bool saw_shutdown = false;
            bool did_work = false;
            while (read_batch.size() < cfg_.max_in_flight_ios) {
                const uint32_t idx = sq_head_local_ & ring_mask_;
                if (__atomic_load_n(&h_sq_[idx].ready, __ATOMIC_ACQUIRE) == 0u) break;
                const GpuIoSqEntry sqe = h_sq_[idx];
                __atomic_store_n(&h_sq_[idx].ready, 0u, __ATOMIC_RELEASE);
                ++sq_head_local_;
                __atomic_store_n(&h_hdr_->sq_head, sq_head_local_, __ATOMIC_RELEASE);
                did_work = true;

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
