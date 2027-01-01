// SPDX-License-Identifier: Apache-2.0
// Open Lakehouse 3-Tier Direct GPU Storage I/O (GDS -> io_uring -> pread).
// Persistent pooled pinned ring slabs, sharded io_uring with registered fixed buffers,
// dynamic worker PreadPool, and pure-dlopen GPUDirect Storage with cached file handles.

#include "runtime/gpu_compat.hpp"
#include "storage/lakehouse_io.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <sys/syscall.h>
#include <sys/uio.h>
#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/mman.h>
#define TENZZA_LAKEHOUSE_URING 1
#endif
#if !defined(TENZZA_GPU_BACKEND_ROCM) && __has_include(<cufile.h>)
#include <cufile.h>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <strings.h>
#define TENZZA_LAKEHOUSE_CUFILE 1
#endif
#endif

namespace tenzza::storage::lakehouse {
namespace {

constexpr size_t kMaxLanesPerDevice = 8u;

inline unsigned char *align_up_4k(unsigned char *ptr) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = (addr + (kAlignment - 1u)) & ~(static_cast<uintptr_t>(kAlignment - 1u));
    return reinterpret_cast<unsigned char *>(aligned);
}

class DeviceScope {
public:
    bool select(int device) {
        if (hipGetDevice(&previous_) != hipSuccess) return false;
        if (previous_ == device) return true;
        changed_ = (hipSetDevice(device) == hipSuccess);
        return changed_;
    }

    ~DeviceScope() {
        if (changed_) (void)hipSetDevice(previous_);
    }

private:
    int previous_ = 0;
    bool changed_ = false;
};

// ============================================================================
// Tier 1: Pure-dlopen GPUDirect Storage (cuFile) with Cached Handles & Batch IO
// ============================================================================

std::atomic<bool> g_direct_reader_constructed{false};

#ifdef TENZZA_LAKEHOUSE_CUFILE
class DirectReader {
public:
    DirectReader() {
        std::ifstream version("/proc/version");
        std::string line;
        if (!std::getline(version, line) || ::strcasestr(line.c_str(), "microsoft") ||
            ::strcasestr(line.c_str(), "wsl")) {
            return;
        }
        // Strictly pure dlopen: NEVER link libcufile in DT_NEEDED.
        library_ = ::dlopen("libcufile.so.0", RTLD_LAZY | RTLD_LOCAL);
        if (!library_) return;

        if (!resolve(open_, "cuFileDriverOpen") ||
            (!resolve(close_, "cuFileDriverClose_v2") && !resolve(close_, "cuFileDriverClose")) ||
            !resolve(register_file_, "cuFileHandleRegister") ||
            !resolve(release_file_, "cuFileHandleDeregister") ||
            !resolve(register_buffer_, "cuFileBufRegister") ||
            !resolve(release_buffer_, "cuFileBufDeregister") || !resolve(read_, "cuFileRead")) {
            return;
        }

        if (open_().err != CU_FILE_SUCCESS) return;

        // Optional property probe: reject compatibility-only mode (no nvidia-fs and no P2P)
        // so auto-selection prefers our zero-copy registered io_uring staging path.
        (void)resolve(get_props_, "cuFileDriverGetProperties");
        bool compat_only = false;
        if (get_props_) {
            CUfileDrvProps_t props{};
            if (get_props_(&props).err == CU_FILE_SUCCESS) {
                const bool has_nvfs = (props.nvfs.major_version != 0u) ||
                                      (props.nvfs.minor_version != 0u) ||
                                      (props.nvfs.dstatusflags != 0u);
                const bool has_p2p = (props.fflags & (1u << CU_FILE_P2P_SUPPORTED)) != 0u;
                compat_only = !has_nvfs && !has_p2p;
                if (props.max_batch_io_size > 0u) {
                    max_batch_io_size_ = std::min<unsigned>(kDepth, props.max_batch_io_size);
                }
                props_batch_supported_ = (props.fflags & (1u << CU_FILE_BATCH_IO_SUPPORTED)) != 0u;
            }
        }
        if (compat_only) {
            (void)close_();
            return;
        }

        // Optional async batch submission symbols.
        if (resolve(batch_setup_, "cuFileBatchIOSetUp") &&
            resolve(batch_submit_, "cuFileBatchIOSubmit") &&
            resolve(batch_get_status_, "cuFileBatchIOGetStatus") &&
            resolve(batch_destroy_, "cuFileBatchIODestroy")) {
            (void)resolve(batch_cancel_, "cuFileBatchIOCancel");
            batch_api_available_ = props_batch_supported_;
        }

        ready_ = true;
    }

    bool available() const { return ready_; }

    void release_fd(int32_t fd) {
        if (!ready_ || fd < 0) return;
        std::shared_ptr<HandleEntry> evicted;
        {
            std::lock_guard<std::mutex> lock(handle_mu_);
            auto it = handle_cache_.find(fd);
            if (it != handle_cache_.end()) {
                evicted = std::move(it->second);
                handle_cache_.erase(it);
            }
        }
        // HandleEntry destructor invokes cuFileHandleDeregister once all in-flight I/Os complete.
        evicted.reset();
    }

    // Executes batch via GDS into persistent registered VRAM staging slab, then async D2D copy
    // onto caller's stream. Returns true if all remaining requests succeeded; on failure sets
    // `fallback_cursor` to the first uncompleted wave so caller falls back cleanly.
    bool read_batch(Cursor cursor, hipStream_t stream, int device, Cursor &fallback_cursor) {
        fallback_cursor = cursor;
        if (!ready_) return false;

        GdsDeviceLane *lane = get_device_lane(device);
        if (!lane) return false;
        std::lock_guard<std::mutex> lane_lock(lane->mu);
        if (!ensure_lane_ready(*lane)) return false;

        bool submitted_on_stream = false;
        const unsigned max_wave_ranges = batch_api_available_ ? max_batch_io_size_ : kDepth;
        // On partial multi-wave failure, synchronize any prior D2D work launched on `stream`
        // before returning false so callers falling back on a different stream cannot race.
        auto drain_on_fail = [&]() {
            if (submitted_on_stream) {
                if (stream != nullptr) {
                    (void)hipStreamSynchronize(stream);
                } else if (lane->busy) {
                    (void)hipEventSynchronize(lane->event);
                }
                lane->busy = false;
            } else if (lane->busy) {
                (void)hipEventSynchronize(lane->event);
                lane->busy = false;
            }
        };

        while (!cursor.done()) {
            const Cursor wave_start = cursor;
            const Wave wave = cursor.next(lane->slab, kGdsSlabBytes, max_wave_ranges);
            if (wave.count == 0u) break;

            // Resolve cached CUfileHandle_t for every range in this wave before starting I/O.
            std::array<std::shared_ptr<HandleEntry>, kDepth> handles{};
            for (unsigned i = 0u; i < wave.count; ++i) {
                handles[i] = get_or_register_handle(wave.ranges[i].fd);
                if (!handles[i]) {
                    drain_on_fail();
                    fallback_cursor = wave_start;
                    return false;
                }
            }

            // Wait only for our own prior D2D copy from `lane->slab` before overwriting it.
            if (lane->busy) {
                if (hipEventSynchronize(lane->event) != hipSuccess) {
                    (void)hipGetLastError();
                    if (submitted_on_stream && stream != nullptr) (void)hipStreamSynchronize(stream);
                    lane->busy = false;
                    fallback_cursor = wave_start;
                    return false;
                }
                lane->busy = false;
            }

            bool wave_ok = false;
            if (batch_api_available_ && lane->batch_handle != nullptr && wave.count > 1u) {
                wave_ok = execute_wave_batch(*lane, wave, handles);
            }
            if (!wave_ok) {
                wave_ok = execute_wave_serial(*lane, wave, handles);
            }
            if (!wave_ok) {
                drain_on_fail();
                fallback_cursor = wave_start;
                return false;
            }

            for (unsigned i = 0u; i < wave.count; ++i) {
                const Range &range = wave.ranges[i];
                const size_t slab_off = static_cast<size_t>(range.host - lane->slab);
                if (hipMemcpyAsync(range.device, lane->slab + slab_off + range.prefix, range.bytes,
                                   hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    drain_on_fail();
                    fallback_cursor = wave_start;
                    return false;
                }
                submitted_on_stream = true;
            }
            if (hipEventRecord(lane->event, stream) != hipSuccess) {
                (void)hipGetLastError();
                drain_on_fail();
                fallback_cursor = wave_start;
                return false;
            }
            lane->busy = true;
        }

        // Only synchronize on legacy default stream; preserve async overlap on explicit streams.
        if (!stream && lane->busy) {
            if (hipEventSynchronize(lane->event) != hipSuccess) return false;
            lane->busy = false;
        }
        return true;
    }

private:
    struct HandleEntry {
        CUfileHandle_t handle = nullptr;
        dev_t dev = 0;
        ino_t ino = 0;
        decltype(&cuFileHandleDeregister) release_fn = nullptr;

        ~HandleEntry() {
            if (handle && release_fn) release_fn(handle);
        }
    };

    struct GdsDeviceLane {
        std::mutex mu;
        unsigned char *slab = nullptr;
        bool slab_registered = false;
        hipEvent_t event = nullptr;
        bool busy = false;
        CUfileBatchHandle_t batch_handle = nullptr;
        bool initialized = false;
    };

    template <typename Function>
    bool resolve(Function &function, const char *name) {
        function = reinterpret_cast<Function>(::dlsym(library_, name));
        return function != nullptr;
    }

    GdsDeviceLane *get_device_lane(int device) {
        std::lock_guard<std::mutex> lock(lane_mu_);
        auto &ptr = device_lanes_[device];
        if (!ptr) ptr = std::make_unique<GdsDeviceLane>();
        return ptr.get();
    }

    bool ensure_lane_ready(GdsDeviceLane &lane) {
        if (lane.initialized) return lane.slab != nullptr && lane.event != nullptr;
        lane.initialized = true;
        if (hipMalloc(&lane.slab, kGdsSlabBytes) != hipSuccess) {
            lane.slab = nullptr;
            return false;
        }
        if (hipEventCreateWithFlags(&lane.event, hipEventDisableTiming) != hipSuccess) {
            (void)hipFree(lane.slab);
            lane.slab = nullptr;
            return false;
        }
        // Register persistent VRAM staging slab ONCE per device.
        lane.slab_registered = (register_buffer_(lane.slab, kGdsSlabBytes, 0).err == CU_FILE_SUCCESS);
        if (batch_api_available_) {
            if (batch_setup_(&lane.batch_handle, max_batch_io_size_).err != CU_FILE_SUCCESS) {
                lane.batch_handle = nullptr;
            }
        }
        return true;
    }

    std::shared_ptr<HandleEntry> get_or_register_handle(int32_t fd) {
        struct stat st{};
        if (::fstat(fd, &st) != 0) return nullptr;

        std::shared_ptr<HandleEntry> stale;
        {
            std::lock_guard<std::mutex> lock(handle_mu_);
            auto it = handle_cache_.find(fd);
            if (it != handle_cache_.end()) {
                if (it->second->dev == st.st_dev && it->second->ino == st.st_ino) {
                    return it->second;
                }
                // fd number was closed and recycled to a different file; evict stale handle.
                stale = std::move(it->second);
                handle_cache_.erase(it);
            }
        }
        stale.reset();

        std::lock_guard<std::mutex> lock(handle_mu_);
        auto it = handle_cache_.find(fd);
        if (it != handle_cache_.end() && it->second->dev == st.st_dev &&
            it->second->ino == st.st_ino) {
            return it->second;
        }
        CUfileDescr_t descriptor{};
        descriptor.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
        descriptor.handle.fd = fd;
        CUfileHandle_t handle = nullptr;
        if (register_file_(&handle, &descriptor).err != CU_FILE_SUCCESS) return nullptr;
        auto entry = std::make_shared<HandleEntry>();
        entry->handle = handle;
        entry->dev = st.st_dev;
        entry->ino = st.st_ino;
        entry->release_fn = release_file_;
        handle_cache_[fd] = entry;
        return entry;
    }

    bool read_exact_cufile(CUfileHandle_t fh, unsigned char *slab, size_t slab_off,
                           const Range &range, size_t already_filled) const {
        size_t filled = already_filled;
        const size_t target = range.prefix + range.bytes;
        while (filled < target) {
            const ssize_t rc = read_(fh, slab, range.read_size - filled,
                                     range.offset + static_cast<off_t>(filled),
                                     static_cast<off_t>(slab_off + filled));
            if (rc <= 0) return false;
            filled += static_cast<size_t>(rc);
        }
        return true;
    }

    bool execute_wave_batch(GdsDeviceLane &lane, const Wave &wave,
                            const std::array<std::shared_ptr<HandleEntry>, kDepth> &handles) const {
        std::array<CUfileIOParams_t, kDepth> params{};
        std::array<CUfileIOEvents_t, kDepth> events{};
        for (unsigned i = 0u; i < wave.count; ++i) {
            const Range &range = wave.ranges[i];
            const size_t slab_off = static_cast<size_t>(range.host - lane.slab);
            params[i].mode = CUFILE_BATCH;
            params[i].u.batch.devPtr_base = lane.slab;
            params[i].u.batch.devPtr_offset = static_cast<off_t>(slab_off);
            params[i].u.batch.file_offset = range.offset;
            params[i].u.batch.size = range.read_size;
            params[i].fh = handles[i]->handle;
            params[i].opcode = CUFILE_READ;
            params[i].cookie = reinterpret_cast<void *>(static_cast<uintptr_t>(i));
        }

        if (batch_submit_(lane.batch_handle, wave.count, params.data(), 0u).err != CU_FILE_SUCCESS) {
            return false;
        }

        unsigned done_count = 0u;
        bool ok = true;
        while (done_count < wave.count) {
            unsigned nr = wave.count - done_count;
            const CUfileError_t st =
                batch_get_status_(lane.batch_handle, 1u, &nr, events.data(), nullptr);
            if (st.err != CU_FILE_SUCCESS || nr == 0u) {
                if (batch_cancel_) (void)batch_cancel_(lane.batch_handle);
                return false;
            }
            for (unsigned e = 0u; e < nr; ++e) {
                const unsigned idx =
                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(events[e].cookie));
                if (idx >= wave.count || events[e].status != CUFILE_COMPLETE) {
                    ok = false;
                    continue;
                }
                const Range &range = wave.ranges[idx];
                const ssize_t got = static_cast<ssize_t>(events[e].ret);
                if (got < 0) {
                    ok = false;
                } else if (static_cast<size_t>(got) < range.prefix + range.bytes) {
                    const size_t slab_off = static_cast<size_t>(range.host - lane.slab);
                    if (!read_exact_cufile(handles[idx]->handle, lane.slab, slab_off, range,
                                           static_cast<size_t>(got))) {
                        ok = false;
                    }
                }
            }
            done_count += nr;
        }
        return ok;
    }

    bool execute_wave_serial(GdsDeviceLane &lane, const Wave &wave,
                             const std::array<std::shared_ptr<HandleEntry>, kDepth> &handles) const {
        for (unsigned i = 0u; i < wave.count; ++i) {
            const Range &range = wave.ranges[i];
            const size_t slab_off = static_cast<size_t>(range.host - lane.slab);
            if (!read_exact_cufile(handles[i]->handle, lane.slab, slab_off, range, 0u)) {
                return false;
            }
        }
        return true;
    }

    using DriverGetPropsFn = CUfileError_t (*)(CUfileDrvProps_t *);
    using BatchSetUpFn = CUfileError_t (*)(CUfileBatchHandle_t *, unsigned);
    using BatchSubmitFn = CUfileError_t (*)(CUfileBatchHandle_t, unsigned, CUfileIOParams_t *,
                                            unsigned int);
    using BatchGetStatusFn = CUfileError_t (*)(CUfileBatchHandle_t, unsigned, unsigned *,
                                               CUfileIOEvents_t *, struct timespec *);
    using BatchCancelFn = CUfileError_t (*)(CUfileBatchHandle_t);
    using BatchDestroyFn = void (*)(CUfileBatchHandle_t);

    void *library_ = nullptr;
    bool ready_ = false;
    bool props_batch_supported_ = true;
    bool batch_api_available_ = false;
    unsigned max_batch_io_size_ = kDepth;

    decltype(&cuFileDriverOpen) open_ = nullptr;
    decltype(&cuFileDriverClose) close_ = nullptr;
    DriverGetPropsFn get_props_ = nullptr;
    decltype(&cuFileHandleRegister) register_file_ = nullptr;
    decltype(&cuFileHandleDeregister) release_file_ = nullptr;
    decltype(&cuFileBufRegister) register_buffer_ = nullptr;
    decltype(&cuFileBufDeregister) release_buffer_ = nullptr;
    decltype(&cuFileRead) read_ = nullptr;
    BatchSetUpFn batch_setup_ = nullptr;
    BatchSubmitFn batch_submit_ = nullptr;
    BatchGetStatusFn batch_get_status_ = nullptr;
    BatchCancelFn batch_cancel_ = nullptr;
    BatchDestroyFn batch_destroy_ = nullptr;

    std::mutex handle_mu_;
    std::unordered_map<int32_t, std::shared_ptr<HandleEntry>> handle_cache_;

    std::mutex lane_mu_;
    std::unordered_map<int, std::unique_ptr<GdsDeviceLane>> device_lanes_;
};
#else
class DirectReader {
public:
    bool available() const { return false; }
    void release_fd(int32_t) {}
    bool read_batch(Cursor cursor, hipStream_t, int, Cursor &fallback_cursor) {
        fallback_cursor = cursor;
        return false;
    }
};
#endif

// Immortal singleton so process exit never races with GPU/cuFile driver teardown.
DirectReader &direct_reader() {
    static DirectReader *reader = []() {
        auto *inst = new DirectReader();
        g_direct_reader_constructed.store(true, std::memory_order_release);
        return inst;
    }();
    return *reader;
}

// ============================================================================
// Tier 2: Persistent io_uring Queue with Registered Fixed Buffers (kDepth=128)
// ============================================================================

enum class UringOutcome {
    kOk = 0,
    kIoError = 1,
    kFallback = 2,
};

#ifdef TENZZA_LAKEHOUSE_URING
class Mapping {
public:
    Mapping() = default;
    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;

    ~Mapping() { unmap(); }

    bool map(int fd, off_t offset, size_t size) {
        unmap();
        size_ = size;
        base_ = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
        return base_ != MAP_FAILED;
    }

    void unmap() {
        if (base_ != MAP_FAILED) {
            ::munmap(base_, size_);
            base_ = MAP_FAILED;
            size_ = 0u;
        }
    }

    template <typename Value>
    Value *at(size_t offset) const {
        return reinterpret_cast<Value *>(static_cast<unsigned char *>(base_) + offset);
    }

private:
    void *base_ = MAP_FAILED;
    size_t size_ = 0u;
};

class ReadQueue {
public:
    ReadQueue() = default;
    ReadQueue(const ReadQueue &) = delete;
    ReadQueue &operator=(const ReadQueue &) = delete;

    ~ReadQueue() { reset(); }

    void reset() {
        entries_.unmap();
        completion_.unmap();
        submission_.unmap();
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        sq_head_ = nullptr;
        sq_tail_ = nullptr;
        indices_ = nullptr;
        sqes_ = nullptr;
        cq_head_ = nullptr;
        cq_tail_ = nullptr;
        results_ = nullptr;
        sq_mask_ = 0u;
        cq_mask_ = 0u;
        sq_entries_ = 0u;
        fixed_buffers_registered_ = false;
        healthy_ = false;
    }

    bool init() {
        reset();
        io_uring_params params{};
        fd_ = static_cast<int>(::syscall(SYS_io_uring_setup, kDepth, &params));
        if (fd_ < 0 || params.sq_entries < kDepth) {
            reset();
            return false;
        }
        const size_t sq_size = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        const size_t cq_size = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        const bool shared = (params.features & IORING_FEAT_SINGLE_MMAP) != 0u;
        if (!submission_.map(fd_, IORING_OFF_SQ_RING, shared ? std::max(sq_size, cq_size) : sq_size) ||
            (!shared && !completion_.map(fd_, IORING_OFF_CQ_RING, cq_size)) ||
            !entries_.map(fd_, IORING_OFF_SQES, params.sq_entries * sizeof(io_uring_sqe))) {
            reset();
            return false;
        }
        const Mapping &cq = shared ? submission_ : completion_;
        sq_head_ = submission_.at<unsigned>(params.sq_off.head);
        sq_tail_ = submission_.at<unsigned>(params.sq_off.tail);
        sq_mask_ = *submission_.at<unsigned>(params.sq_off.ring_mask);
        sq_entries_ = params.sq_entries;
        indices_ = submission_.at<unsigned>(params.sq_off.array);
        sqes_ = entries_.at<io_uring_sqe>(0u);
        cq_head_ = cq.at<unsigned>(params.cq_off.head);
        cq_tail_ = cq.at<unsigned>(params.cq_off.tail);
        cq_mask_ = *cq.at<unsigned>(params.cq_off.ring_mask);
        results_ = cq.at<io_uring_cqe>(params.cq_off.cqes);
        if (enter(0u, 0u) != 0) {
            reset();
            return false;
        }
        healthy_ = true;
        return true;
    }

    bool healthy() const { return healthy_ && fd_ >= 0; }

    void register_buffers(const std::array<unsigned char *, kRingSlots> &slabs) {
#ifdef SYS_io_uring_register
        if (!healthy_ || fd_ < 0 || fixed_buffers_registered_) return;
        struct iovec iovs[kRingSlots]{};
        for (unsigned i = 0u; i < kRingSlots; ++i) {
            if (!slabs[i]) return;
            iovs[i].iov_base = slabs[i];
            iovs[i].iov_len = kSlabBytes;
        }
        long rc = 0;
        do {
            rc = ::syscall(SYS_io_uring_register, fd_, IORING_REGISTER_BUFFERS, iovs, kRingSlots);
        } while (rc < 0 && errno == EINTR);
        // Clean fallback to IORING_OP_READ if ENOMEM/EINVAL/EPERM prevents buffer registration.
        fixed_buffers_registered_ = (rc == 0);
#else
        (void)slabs;
#endif
    }

    UringOutcome read(const Wave &wave, unsigned slot_idx, TenzzaStatus &io_status) {
        io_status = TENZZA_OK;
        if (wave.count == 0u) return UringOutcome::kOk;
        if (!healthy_) return UringOutcome::kFallback;

        struct PendingItem {
            unsigned range_idx;
            unsigned retries;
        };

        std::array<size_t, kDepth> filled{};
        std::array<PendingItem, kDepth> queue{};
        unsigned q_head = 0u;
        unsigned q_tail = wave.count;
        for (unsigned i = 0u; i < wave.count; ++i) {
            queue[i] = {i, 0u};
        }

        unsigned in_flight = 0u;
        unsigned pending_sq_submit = 0u;
        unsigned completed = 0u;
        unsigned stall_iters = 0u;
        bool failed = false;
        bool need_fallback = false;
        TenzzaStatus first_err = TENZZA_OK;

        while (completed < wave.count) {
            // Stage pending ranges into SQ ring.
            if (!failed && q_head != q_tail) {
                unsigned sq_tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
                const unsigned sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
                unsigned sq_free = sq_entries_ - (sq_tail - sq_head);
                const unsigned outstanding = in_flight + pending_sq_submit;
                const unsigned max_add = (sq_entries_ > outstanding) ? (sq_entries_ - outstanding) : 0u;
                if (sq_free > max_add) sq_free = max_add;

                unsigned staged = 0u;
                while (q_head != q_tail && staged < sq_free) {
                    const PendingItem item = queue[q_head & (kDepth - 1u)];
                    ++q_head;
                    const Range &range = wave.ranges[item.range_idx];
                    const size_t done = filled[item.range_idx];
                    const unsigned slot = sq_tail++ & sq_mask_;
                    indices_[slot] = slot;
                    auto &entry = sqes_[slot];
                    std::memset(&entry, 0, sizeof(entry));
                    if (fixed_buffers_registered_) {
                        entry.opcode = IORING_OP_READ_FIXED;
                        entry.buf_index = static_cast<uint16_t>(slot_idx);
                    } else {
                        entry.opcode = IORING_OP_READ;
                    }
                    entry.fd = range.fd;
                    entry.off = static_cast<uint64_t>(range.offset + static_cast<off_t>(done));
                    entry.addr = reinterpret_cast<uintptr_t>(range.host + done);
                    entry.len = static_cast<uint32_t>(range.read_size - done);
                    entry.user_data = (static_cast<uint64_t>(item.retries) << 32u) | item.range_idx;
                    ++staged;
                }
                if (staged > 0u) {
                    __atomic_store_n(sq_tail_, sq_tail, __ATOMIC_RELEASE);
                    pending_sq_submit += staged;
                }
            }

            if (failed && in_flight == 0u && pending_sq_submit == 0u) break;

            unsigned cq_head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
            unsigned cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            const unsigned ready = cq_tail - cq_head;

            if (pending_sq_submit > 0u || ready == 0u) {
                const unsigned total_outstanding = in_flight + pending_sq_submit;
                unsigned min_complete = 0u;
                if (total_outstanding > ready) {
                    const unsigned still_needed = total_outstanding - ready;
                    min_complete = (q_head == q_tail || failed) ? still_needed : 1u;
                }
                unsigned enter_failures = 0u;
                for (;;) {
                    const int rc = enter(pending_sq_submit, min_complete);
                    if (rc >= 0) {
                        const unsigned sub = static_cast<unsigned>(rc);
                        const unsigned consumed = (sub <= pending_sq_submit) ? sub : pending_sq_submit;
                        pending_sq_submit -= consumed;
                        in_flight += consumed;
                        break;
                    }
                    if (errno == EAGAIN || errno == EBUSY) {
                        break;
                    }
                    if (++enter_failures >= 16u) {
                        reset();
                        return UringOutcome::kFallback;
                    }
                    pollfd pfd{fd_, POLLIN, 0};
                    (void)::poll(&pfd, 1, 10);
                }
                cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            }

            // Reap all ready CQEs in a single batch before updating cq_head_.
            unsigned reaped = 0u;
            while (cq_head != cq_tail) {
                const io_uring_cqe cqe = results_[cq_head++ & cq_mask_];
                ++reaped;
                if (in_flight > 0u) --in_flight;
                const unsigned idx = static_cast<unsigned>(cqe.user_data & 0xFFFFFFFFu);
                const unsigned retries = static_cast<unsigned>(cqe.user_data >> 32u);
                if (idx >= wave.count) {
                    reset();
                    return UringOutcome::kFallback;
                }
                const Range &range = wave.ranges[idx];
                const size_t target = range.prefix + range.bytes;
                if (cqe.res > 0) {
                    filled[idx] += static_cast<size_t>(cqe.res);
                    if (filled[idx] >= target) {
                        ++completed;
                    } else if (!failed) {
                        if (filled[idx] >= range.read_size) {
                            failed = true;
                            if (first_err == TENZZA_OK) first_err = TENZZA_ERR_EMPTY_OR_BOUNDS;
                        } else {
                            // POSIX short read: re-queue remaining bytes.
                            queue[q_tail++ & (kDepth - 1u)] = {idx, retries};
                        }
                    }
                } else if (cqe.res == 0) {
                    failed = true;
                    if (first_err == TENZZA_OK) first_err = TENZZA_ERR_EMPTY_OR_BOUNDS;
                } else {
                    const int err = -cqe.res;
                    if ((err == EINTR || err == EAGAIN) && retries < 64u && !failed) {
                        queue[q_tail++ & (kDepth - 1u)] = {idx, retries + 1u};
                    } else if (fixed_buffers_registered_ &&
                               (err == EFAULT || err == EINVAL || err == EOPNOTSUPP)) {
                        fixed_buffers_registered_ = false;
                        failed = true;
                        need_fallback = true;
                    } else if (err == EBADF || err == EINVAL) {
                        failed = true;
                        if (first_err == TENZZA_OK) first_err = TENZZA_ERR_INVALID_ARG;
                    } else if (err == EOPNOTSUPP || err == ENOSYS) {
                        failed = true;
                        need_fallback = true;
                    } else {
                        failed = true;
                        if (first_err == TENZZA_OK) first_err = TENZZA_ERR_CORRUPT_INPUT;
                    }
                }
            }
            if (reaped > 0u) {
                __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);
                stall_iters = 0u;
            } else if (pending_sq_submit == 0u && in_flight == 0u && failed) {
                break;
            } else if (++stall_iters >= 64u) {
                reset();
                return UringOutcome::kFallback;
            }
        }

        if (!failed) return UringOutcome::kOk;
        if (need_fallback) return UringOutcome::kFallback;
        io_status = (first_err != TENZZA_OK) ? first_err : TENZZA_ERR_CORRUPT_INPUT;
        return UringOutcome::kIoError;
    }

private:
    int enter(unsigned submit, unsigned wait) const {
        long result = 0;
        do {
            result = ::syscall(SYS_io_uring_enter, fd_, submit, wait,
                               wait ? IORING_ENTER_GETEVENTS : 0u, nullptr, 0u);
        } while (result < 0 && errno == EINTR);
        return static_cast<int>(result);
    }

    int fd_ = -1;
    Mapping submission_;
    Mapping completion_;
    Mapping entries_;
    unsigned *sq_head_ = nullptr;
    unsigned *sq_tail_ = nullptr;
    unsigned *indices_ = nullptr;
    io_uring_sqe *sqes_ = nullptr;
    unsigned *cq_head_ = nullptr;
    unsigned *cq_tail_ = nullptr;
    io_uring_cqe *results_ = nullptr;
    unsigned sq_mask_ = 0u;
    unsigned cq_mask_ = 0u;
    unsigned sq_entries_ = 0u;
    bool fixed_buffers_registered_ = false;
    bool healthy_ = false;
};
#else
class ReadQueue {
public:
    bool init() { return false; }
    bool healthy() const { return false; }
    void reset() {}
    void register_buffers(const std::array<unsigned char *, kRingSlots> &) {}
    UringOutcome read(const Wave &, unsigned, TenzzaStatus &io_status) {
        io_status = TENZZA_OK;
        return UringOutcome::kFallback;
    }
};
#endif

Transport host_transport() {
    static const Transport transport = []() {
        ReadQueue probe;
        return probe.init() ? TENZZA_IO_TRANSPORT_IO_URING : TENZZA_IO_TRANSPORT_PREAD;
    }();
    return transport;
}

Transport select_transport() {
    const char *mode = std::getenv("TENZZA_IO_TRANSPORT");
    if (mode && std::strcmp(mode, "pread") == 0) return TENZZA_IO_TRANSPORT_PREAD;
    if (mode && std::strcmp(mode, "io_uring") == 0) return host_transport();
    static std::once_flag once;
    static Transport selected = TENZZA_IO_TRANSPORT_PREAD;
    std::call_once(once, [] {
        selected = direct_reader().available() ? TENZZA_IO_TRANSPORT_GDS_CUFILE : host_transport();
    });
    return selected;
}

// ============================================================================
// Tier 3: Persistent Dynamic-Sized Worker PreadPool (Zero Per-Call Spawn/Join)
// ============================================================================

TenzzaStatus read_exact(const Range &range) {
    size_t filled = 0u;
    const size_t target = range.prefix + range.bytes;
    while (filled < target) {
        const ssize_t result = ::pread(range.fd, range.host + filled, range.read_size - filled,
                                       range.offset + static_cast<off_t>(filled));
        if (result < 0 && errno == EINTR) continue;
        if (result < 0) {
            return (errno == EBADF || errno == EINVAL) ? TENZZA_ERR_INVALID_ARG
                                                       : TENZZA_ERR_CORRUPT_INPUT;
        }
        if (result == 0) return TENZZA_ERR_EMPTY_OR_BOUNDS;
        filled += static_cast<size_t>(result);
    }
    return TENZZA_OK;
}

unsigned compute_pread_worker_count() {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    unsigned limit = std::clamp(hw, 4u, 32u);
    if (const char *setting = std::getenv("TENZZA_MAX_CPU_THREADS")) {
        char *end = nullptr;
        const long value = std::strtol(setting, &end, 10);
        if (end != setting && *end == '\0' && value > 0) {
            limit = std::clamp(static_cast<unsigned>(value), 1u, 32u);
        }
    }
    return limit;
}

class PreadPool {
public:
    static PreadPool &instance() {
        static PreadPool pool;
        return pool;
    }

    ~PreadPool() {
        {
            std::lock_guard<std::mutex> lock(queue_mu_);
            stopping_ = true;
        }
        work_cv_.notify_all();
        for (auto &worker : workers_) {
            if (worker.joinable()) worker.join();
        }
    }

    TenzzaStatus read(const Wave &wave) {
        if (wave.count == 0u) return TENZZA_OK;
        if (wave.count == 1u) return read_exact(wave.ranges[0]);

        ensure_workers_started();

        Job job(&wave);
        {
            std::lock_guard<std::mutex> lock(queue_mu_);
            jobs_.push_back(&job);
        }
        work_cv_.notify_all();

        // Calling thread participates directly to minimize scheduling latency.
        for (;;) {
            unsigned idx = wave.count;
            {
                std::lock_guard<std::mutex> lock(queue_mu_);
                if (job.next < wave.count) {
                    idx = job.next++;
                    if (job.next == wave.count) remove_job_locked(&job);
                }
            }
            if (idx >= wave.count) break;
            execute_item(&job, idx);
        }

        {
            std::unique_lock<std::mutex> done_lock(job.done_mu);
            job.done_cv.wait(done_lock, [&job] { return job.finished; });
        }

        for (unsigned i = 0u; i < wave.count; ++i) {
            if (job.status[i] != TENZZA_OK) return job.status[i];
        }
        return TENZZA_OK;
    }

private:
    struct Job {
        explicit Job(const Wave *w) : wave(w), remaining(w->count) {}

        const Wave *wave;
        unsigned next = 0u;
        std::atomic<unsigned> remaining;
        std::array<TenzzaStatus, kDepth> status{};
        std::mutex done_mu;
        std::condition_variable done_cv;
        bool finished = false;
    };

    void ensure_workers_started() {
        std::call_once(start_once_, [this] {
            const unsigned total = compute_pread_worker_count();
            // Spawn persistent helper threads once; calling thread acts as worker 0.
            const unsigned helpers = (total > 1u) ? (total - 1u) : 0u;
            workers_.reserve(helpers);
            for (unsigned i = 0u; i < helpers; ++i) {
                workers_.emplace_back([this] { worker_loop(); });
            }
        });
    }

    void remove_job_locked(Job *target) {
        for (auto it = jobs_.begin(); it != jobs_.end(); ++it) {
            if (*it == target) {
                jobs_.erase(it);
                return;
            }
        }
    }

    static void execute_item(Job *job, unsigned idx) {
        job->status[idx] = read_exact(job->wave->ranges[idx]);
        if (job->remaining.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            std::lock_guard<std::mutex> done_lock(job->done_mu);
            job->finished = true;
            job->done_cv.notify_one();
        }
    }

    void worker_loop() {
        for (;;) {
            Job *job = nullptr;
            unsigned idx = 0u;
            {
                std::unique_lock<std::mutex> lock(queue_mu_);
                work_cv_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
                if (stopping_ && jobs_.empty()) return;
                while (!jobs_.empty()) {
                    Job *front = jobs_.front();
                    if (front->next < front->wave->count) {
                        job = front;
                        idx = front->next++;
                        if (front->next == front->wave->count) jobs_.pop_front();
                        break;
                    }
                    jobs_.pop_front();
                }
            }
            if (job) execute_item(job, idx);
        }
    }

    std::once_flag start_once_;
    std::mutex queue_mu_;
    std::condition_variable work_cv_;
    std::deque<Job *> jobs_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
};

// ============================================================================
// Persistent Per-Device IoLane (StreamRing + Registered io_uring ReadQueue)
// ============================================================================

struct IoLane {
    struct Slot {
        unsigned char *raw = nullptr;
        unsigned char *host = nullptr;
        hipEvent_t event = nullptr;
        bool busy = false;
    };

    int device = 0;
    std::array<Slot, kRingSlots> slots{};
    size_t current = 0u;
    bool ring_ready = false;
    bool uring_probed = false;
    ReadQueue uring;

    TenzzaStatus ensure_ring() {
        if (ring_ready) return TENZZA_OK;
        for (unsigned i = 0u; i < kRingSlots; ++i) {
            if (!slots[i].raw) {
                if (hipHostMalloc(&slots[i].raw, kSlabBytes + kAlignment, hipHostMallocDefault) !=
                    hipSuccess) {
                    return TENZZA_ERR_DEVICE_ALLOC;
                }
                slots[i].host = align_up_4k(slots[i].raw);
            }
            if (!slots[i].event) {
                if (hipEventCreateWithFlags(&slots[i].event, hipEventDisableTiming) != hipSuccess) {
                    return TENZZA_ERR_DEVICE;
                }
            }
        }
        ring_ready = true;
        return TENZZA_OK;
    }

    bool ensure_uring() {
        if (!uring_probed) {
            uring_probed = true;
            if (uring.init()) {
                std::array<unsigned char *, kRingSlots> slabs{};
                for (unsigned i = 0u; i < kRingSlots; ++i) slabs[i] = slots[i].host;
                uring.register_buffers(slabs);
            }
        } else if (!uring.healthy()) {
            // Recreate ring once if a prior kernel hiccup invalidated it.
            if (uring.init()) {
                std::array<unsigned char *, kRingSlots> slabs{};
                for (unsigned i = 0u; i < kRingSlots; ++i) slabs[i] = slots[i].host;
                uring.register_buffers(slabs);
            }
        }
        return uring.healthy();
    }

    TenzzaStatus acquire_slot(unsigned &slot_idx_out, unsigned char *&host_out) {
        const TenzzaStatus init_st = ensure_ring();
        if (init_st != TENZZA_OK) return init_st;
        const unsigned idx = static_cast<unsigned>(current);
        Slot &slot = slots[idx];
        if (slot.busy) {
            if (hipEventSynchronize(slot.event) != hipSuccess) return TENZZA_ERR_DEVICE;
            slot.busy = false;
        }
        slot_idx_out = idx;
        host_out = slot.host;
        return TENZZA_OK;
    }

    TenzzaStatus upload_slot(unsigned slot_idx, const Wave &wave, hipStream_t stream) {
        for (unsigned i = 0u; i < wave.count; ++i) {
            const Range &range = wave.ranges[i];
            if (hipMemcpyAsync(range.device, range.host + range.prefix, range.bytes,
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                if (i > 0u) {
                    (void)hipStreamSynchronize(stream);
                }
                return TENZZA_ERR_DEVICE;
            }
        }
        if (hipEventRecord(slots[slot_idx].event, stream) != hipSuccess) {
            if (wave.count > 0u) {
                (void)hipStreamSynchronize(stream);
            }
            return TENZZA_ERR_DEVICE;
        }
        slots[slot_idx].busy = true;
        current = (current + 1u) % kRingSlots;
        return TENZZA_OK;
    }

    TenzzaStatus sync_busy_slots() {
        for (unsigned i = 0u; i < kRingSlots; ++i) {
            if (slots[i].busy) {
                if (hipEventSynchronize(slots[i].event) != hipSuccess) return TENZZA_ERR_DEVICE;
                slots[i].busy = false;
            }
        }
        return TENZZA_OK;
    }
};

class IoLanePool {
public:
    static IoLanePool &instance() {
        // Immortal singleton so process exit never races with CUDA/HIP runtime teardown.
        static IoLanePool *pool = new IoLanePool();
        return *pool;
    }

    struct Lease {
        IoLanePool *pool = nullptr;
        IoLane *lane = nullptr;

        Lease() = default;
        Lease(IoLanePool *p, IoLane *l) : pool(p), lane(l) {}
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        ~Lease() {
            if (pool && lane) pool->release(lane);
        }
    };

    Lease acquire(int device) {
        DevicePool *dp = get_device_pool(device);
        std::unique_lock<std::mutex> lock(dp->mu);
        for (;;) {
            if (!dp->idle.empty()) {
                IoLane *lane = dp->idle.back();
                dp->idle.pop_back();
                return Lease(this, lane);
            }
            if (dp->total < kMaxLanesPerDevice) {
                ++dp->total;
                lock.unlock();
                auto *lane = new IoLane();
                lane->device = device;
                return Lease(this, lane);
            }
            dp->cv.wait(lock, [dp] { return !dp->idle.empty(); });
        }
    }

private:
    struct DevicePool {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<IoLane *> idle;
        size_t total = 0u;
    };

    DevicePool *get_device_pool(int device) {
        std::lock_guard<std::mutex> lock(map_mu_);
        auto &ptr = pools_[device];
        if (!ptr) ptr = std::make_unique<DevicePool>();
        return ptr.get();
    }

    void release(IoLane *lane) {
        DevicePool *dp = get_device_pool(lane->device);
        {
            std::lock_guard<std::mutex> lock(dp->mu);
            dp->idle.push_back(lane);
        }
        dp->cv.notify_one();
    }

    std::mutex map_mu_;
    std::unordered_map<int, std::unique_ptr<DevicePool>> pools_;
};

TenzzaStatus staged_read(Cursor cursor, hipStream_t stream, int device, Transport &tier) {
    auto lease = IoLanePool::instance().acquire(device);
    IoLane &lane = *lease.lane;
    const TenzzaStatus ring_st = lane.ensure_ring();
    if (ring_st != TENZZA_OK) return ring_st;

    if (tier == TENZZA_IO_TRANSPORT_IO_URING && !lane.ensure_uring()) {
        tier = TENZZA_IO_TRANSPORT_PREAD;
    }

    bool submitted_any = false;
    while (!cursor.done()) {
        unsigned slot_idx = 0u;
        unsigned char *host = nullptr;
        TenzzaStatus status = lane.acquire_slot(slot_idx, host);
        if (status != TENZZA_OK) return status;

        const Wave wave = cursor.next(host, kSlabBytes);
        if (wave.count == 0u) break;

        if (tier == TENZZA_IO_TRANSPORT_IO_URING) {
            TenzzaStatus uring_err = TENZZA_OK;
            const UringOutcome outcome = lane.uring.read(wave, slot_idx, uring_err);
            if (outcome == UringOutcome::kIoError) return uring_err;
            if (outcome == UringOutcome::kFallback) tier = TENZZA_IO_TRANSPORT_PREAD;
        }
        if (tier == TENZZA_IO_TRANSPORT_PREAD) {
            status = PreadPool::instance().read(wave);
            if (status != TENZZA_OK) return status;
        }

        status = lane.upload_slot(slot_idx, wave, stream);
        if (status != TENZZA_OK) return status;
        submitted_any = true;
    }

    // Preserve asynchronous stream execution when caller supplied an explicit stream.
    // Only synchronize slot events for legacy NULL-stream callers.
    if (!stream && submitted_any) {
        return lane.sync_busy_slots();
    }
    return TENZZA_OK;
}

TenzzaStatus execute(const Request *requests, uint32_t count, hipStream_t stream, int device,
                     Transport &tier) {
    if (device < 0 || (count && !requests)) return TENZZA_ERR_INVALID_ARG;
    constexpr uint64_t max_offset = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    for (uint32_t index = 0u; index < count; ++index) {
        const auto &req = requests[index];
        if (req.flags || (req.byte_length && (req.fd < 0 || !req.d_dst_buf))) {
            return TENZZA_ERR_INVALID_ARG;
        }
        if (req.file_offset > max_offset || req.byte_length > max_offset - req.file_offset ||
            req.byte_length > UINTPTR_MAX - reinterpret_cast<uintptr_t>(req.d_dst_buf)) {
            return TENZZA_ERR_OVERFLOW;
        }
    }

    Cursor cursor(requests, count);
    if (cursor.done()) {
        tier = select_transport();
        return TENZZA_OK;
    }

    DeviceScope scope;
    if (!scope.select(device)) return TENZZA_ERR_DEVICE;

    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (stream && hipStreamIsCapturing(stream, &capture) != hipSuccess) return TENZZA_ERR_DEVICE;
    if (capture != hipStreamCaptureStatusNone) return TENZZA_ERR_UNSUPPORTED;

    tier = select_transport();
    if (tier == TENZZA_IO_TRANSPORT_GDS_CUFILE) {
        Cursor fallback_cursor = cursor;
        if (direct_reader().read_batch(cursor, stream, device, fallback_cursor)) {
            return TENZZA_OK;
        }
        tier = host_transport();
        return staged_read(fallback_cursor, stream, device, tier);
    }
    return staged_read(cursor, stream, device, tier);
}

} // namespace

bool ProbeGdsCuFile(int32_t device_id) noexcept {
    if (device_id < 0) return false;
    try {
        return select_transport() == TENZZA_IO_TRANSPORT_GDS_CUFILE;
    } catch (...) {
        return false;
    }
}

bool TryGdsReadBatchDirect(const Request *requests,
                           uint32_t count,
                           TenzzaStream stream,
                           int32_t device_id) noexcept {
    if (device_id < 0 || count == 0u || requests == nullptr) return false;
    try {
        if (select_transport() != TENZZA_IO_TRANSPORT_GDS_CUFILE) return false;
        constexpr uint64_t max_offset = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
        int32_t last_direct_fd = -1;
        for (uint32_t i = 0u; i < count; ++i) {
            const auto &req = requests[i];
            if (req.flags != 0u || req.byte_length == 0ULL || req.fd < 0 || req.d_dst_buf == nullptr) {
                return false;
            }
            if (req.file_offset > max_offset || req.byte_length > max_offset - req.file_offset ||
                req.byte_length > UINTPTR_MAX - reinterpret_cast<uintptr_t>(req.d_dst_buf)) {
                return false;
            }
            if (req.fd != last_direct_fd) {
#ifdef O_DIRECT
                const int fl = ::fcntl(req.fd, F_GETFL);
                if (fl < 0 || (fl & O_DIRECT) == 0) return false;
                last_direct_fd = req.fd;
#else
                return false;
#endif
            }
        }

        DeviceScope scope;
        if (!scope.select(device_id)) return false;

        hipStream_t hip_stream = static_cast<hipStream_t>(stream);
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        if (hip_stream && hipStreamIsCapturing(hip_stream, &capture) != hipSuccess) return false;
        if (capture != hipStreamCaptureStatusNone) return false;

        Cursor cursor(requests, count);
        Cursor fallback_cursor = cursor;
        const bool ok = direct_reader().read_batch(cursor, hip_stream, device_id, fallback_cursor);
        if (!ok && hip_stream != nullptr) {
            (void)hipStreamSynchronize(hip_stream);
        }
        return ok;
    } catch (...) {
        return false;
    }
}

} // namespace tenzza::storage::lakehouse

extern "C" int32_t tenzza_lakehouse_io_probe_transport(int32_t device_id) {
    if (device_id < 0) return TENZZA_ERR_INVALID_ARG;
    try {
        return tenzza::storage::lakehouse::select_transport();
    } catch (...) {
        return TENZZA_IO_TRANSPORT_PREAD;
    }
}

extern "C" int32_t tenzza_lakehouse_io_read_batch(const TenzzaLakehouseIoReadReq *reqs,
                                                   uint32_t num_reqs, TenzzaStream stream,
                                                   int32_t *transport_used_out,
                                                   int32_t device_id) {
    try {
        auto tier = TENZZA_IO_TRANSPORT_PREAD;
        const auto status = tenzza::storage::lakehouse::execute(
            reqs, num_reqs, static_cast<hipStream_t>(stream), device_id, tier);
        if (transport_used_out) *transport_used_out = tier;
        return status;
    } catch (const std::bad_alloc &) {
        return TENZZA_ERR_DEVICE_ALLOC;
    } catch (...) {
        return TENZZA_ERR_DEVICE;
    }
}

extern "C" void tenzza_lakehouse_io_release_fd(int32_t fd) {
    if (fd < 0) return;
    if (!tenzza::storage::lakehouse::g_direct_reader_constructed.load(std::memory_order_acquire)) {
        return;
    }
    try {
        tenzza::storage::lakehouse::direct_reader().release_fd(fd);
    } catch (...) {
    }
}
