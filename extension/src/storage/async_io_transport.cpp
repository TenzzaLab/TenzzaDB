// SPDX-License-Identifier: Apache-2.0
// Runtime-probed asynchronous storage I/O transport:
//   1. Native GPUDirect Storage (libcufile.so.0 via dlopen, rejecting compat mode / non-O_DIRECT)
//   2. Direct Linux io_uring (SYS_io_uring_setup / SYS_io_uring_enter, zero liburing dependency)
//   3. Multi-threaded POSIX pread pool fallback (inline for 1 request, up to 4 threads for batches)
// Strict -std=c++11; zero external library build dependencies.

#include "storage/compressed_storage_source.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <dlfcn.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <sys/vfs.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

// Cap individual POSIX/io_uring read sizes to stay strictly within Linux MAX_RW_COUNT.
static const uint64_t kMaxSingleReadBytes = 0x7ffff000ULL;

static std::string ToLowerAscii(const char *s) {
    std::string out;
    if (!s) {
        return out;
    }
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s); *p != '\0'; ++p) {
        out.push_back(static_cast<char>(std::tolower(*p)));
    }
    return out;
}

static std::string FormatErrno(const char *op, int err) {
    std::string msg(op ? op : "io");
    msg += " failed: ";
    const char *desc = std::strerror(err);
    msg += (desc ? desc : "unknown error");
    return msg;
}

static bool ValidateRequestList(const std::vector<IoReadRequest> &requests,
                                std::string *error_out) {
    for (size_t i = 0; i < requests.size(); ++i) {
        const IoReadRequest &req = requests[i];
        if (req.fd < 0) {
            if (error_out) {
                *error_out = "invalid file descriptor in IoReadRequest";
            }
            return false;
        }
        if (req.byte_length > 0ULL && req.dst_buffer == nullptr) {
            if (error_out) {
                *error_out = "null destination buffer for non-empty IoReadRequest";
            }
            return false;
        }
    }
    return true;
}

static bool PreadFullHost(const IoReadRequest &req, std::string *error_out) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (req.dst_is_device) {
        if (error_out) {
            *error_out = "POSIX pread transport cannot read directly into device memory";
        }
        return false;
    }
    if (req.byte_length == 0ULL) {
        return true;
    }
    uint8_t *dst = static_cast<uint8_t *>(req.dst_buffer);
    uint64_t done = 0ULL;
    while (done < req.byte_length) {
        const uint64_t rem = req.byte_length - done;
        const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, kMaxSingleReadBytes));
        const off_t off = static_cast<off_t>(req.file_offset + done);
        const ssize_t n = ::pread(req.fd, dst + done, want, off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (error_out) {
                *error_out = FormatErrno("pread", errno);
            }
            return false;
        }
        if (n == 0) {
            if (error_out) {
                *error_out = "pread reached unexpected EOF before completing requested byte range";
            }
            return false;
        }
        done += static_cast<uint64_t>(n);
    }
    return true;
#else
    (void)req;
    if (error_out) {
        *error_out = "POSIX pread is unsupported on this platform";
    }
    return false;
#endif
}

// ============================================================================
// Tier 3: Multi-Threaded POSIX pread Pool (Inline for 1 Request, <= 8 Threads)
// ============================================================================

class PreadAsyncIoTransport : public AsyncIoTransport {
public:
    IoTransportKind Kind() const override { return IoTransportKind::PREAD; }
    const char *KindName() const override { return IoTransportKindToName(IoTransportKind::PREAD); }

    bool ReadBatch(const std::vector<IoReadRequest> &requests,
                   std::string *error_out = nullptr) override {
        if (requests.empty()) {
            return true;
        }
        if (!ValidateRequestList(requests, error_out)) {
            return false;
        }
        if (requests.size() == 1u) {
            return PreadFullHost(requests[0], error_out);
        }

        const size_t num_workers = std::min<size_t>(8u, requests.size());
        std::atomic<size_t> next_idx(0u);
        std::atomic<bool> failed(false);
        std::mutex err_mu;
        std::string first_err;

        auto worker_fn = [&]() {
            for (;;) {
                if (failed.load(std::memory_order_acquire)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= requests.size()) {
                    return;
                }
                std::string local_err;
                if (!PreadFullHost(requests[idx], &local_err)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = local_err;
                    }
                    return;
                }
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(num_workers - 1u);
        try {
            for (size_t t = 1u; t < num_workers; ++t) {
                threads.push_back(std::thread(worker_fn));
            }
        } catch (...) {
            // Fall back to finishing remaining items on the caller thread if thread creation fails.
        }

        worker_fn();
        for (size_t i = 0; i < threads.size(); ++i) {
            if (threads[i].joinable()) {
                threads[i].join();
            }
        }

        if (failed.load(std::memory_order_acquire)) {
            if (error_out) {
                *error_out = first_err;
            }
            return false;
        }
        return true;
    }
};

// ============================================================================
// Tier 2: Direct Linux io_uring Transport (Syscalls Only, Zero liburing)
// ============================================================================

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)

static inline int SysIoUringSetup(unsigned entries, struct io_uring_params *params) {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, params));
}

static inline int SysIoUringEnter(int ring_fd, unsigned to_submit, unsigned min_complete,
                                  unsigned flags) {
    return static_cast<int>(
        ::syscall(__NR_io_uring_enter, ring_fd, to_submit, min_complete, flags, nullptr, 0));
}

class IoUringAsyncIoTransport : public AsyncIoTransport {
public:
    static std::shared_ptr<AsyncIoTransport> TryCreate(
        const std::shared_ptr<AsyncIoTransport> &fallback) {
        static const unsigned kRingEntries = 128u;
        struct io_uring_params params;
        std::memset(&params, 0, sizeof(params));

        const int ring_fd = SysIoUringSetup(kRingEntries, &params);
        if (ring_fd < 0) {
            return std::shared_ptr<AsyncIoTransport>();
        }
        if (params.sq_entries == 0u || params.cq_entries == 0u) {
            ::close(ring_fd);
            return std::shared_ptr<AsyncIoTransport>();
        }

        size_t sq_ring_sz =
            static_cast<size_t>(params.sq_off.array) +
            static_cast<size_t>(params.sq_entries) * sizeof(uint32_t);
        size_t cq_ring_sz =
            static_cast<size_t>(params.cq_off.cqes) +
            static_cast<size_t>(params.cq_entries) * sizeof(struct io_uring_cqe);
        const bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0u;
        if (single_mmap) {
            if (cq_ring_sz > sq_ring_sz) {
                sq_ring_sz = cq_ring_sz;
            }
            cq_ring_sz = sq_ring_sz;
        }

        void *sq_ring = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE,
                               MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ring == MAP_FAILED) {
            ::close(ring_fd);
            return std::shared_ptr<AsyncIoTransport>();
        }

        void *cq_ring = sq_ring;
        if (!single_mmap) {
            cq_ring = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ring == MAP_FAILED) {
                ::munmap(sq_ring, sq_ring_sz);
                ::close(ring_fd);
                return std::shared_ptr<AsyncIoTransport>();
            }
        }

        const size_t sqes_sz =
            static_cast<size_t>(params.sq_entries) * sizeof(struct io_uring_sqe);
        void *sqes = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) {
            if (!single_mmap) {
                ::munmap(cq_ring, cq_ring_sz);
            }
            ::munmap(sq_ring, sq_ring_sz);
            ::close(ring_fd);
            return std::shared_ptr<AsyncIoTransport>();
        }

        std::shared_ptr<IoUringAsyncIoTransport> transport(new IoUringAsyncIoTransport(
            ring_fd, params, sq_ring, sq_ring_sz, cq_ring, cq_ring_sz, single_mmap,
            static_cast<struct io_uring_sqe *>(sqes), sqes_sz, fallback));
        return transport;
    }

    ~IoUringAsyncIoTransport() override {
        if (sqes_ && sqes_sz_ > 0u) {
            ::munmap(sqes_, sqes_sz_);
        }
        if (!single_mmap_ && cq_ring_ && cq_ring_sz_ > 0u) {
            ::munmap(cq_ring_, cq_ring_sz_);
        }
        if (sq_ring_ && sq_ring_sz_ > 0u) {
            ::munmap(sq_ring_, sq_ring_sz_);
        }
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
        }
    }

    IoTransportKind Kind() const override { return IoTransportKind::IO_URING; }
    const char *KindName() const override {
        return IoTransportKindToName(IoTransportKind::IO_URING);
    }

    bool ReadBatch(const std::vector<IoReadRequest> &requests,
                   std::string *error_out = nullptr) override {
        if (requests.empty()) {
            return true;
        }
        if (!ValidateRequestList(requests, error_out)) {
            return false;
        }
        // Device destination buffers cannot be populated by host io_uring reads: delegate to
        // fallback (which fails closed cleanly).
        for (size_t i = 0; i < requests.size(); ++i) {
            if (requests[i].dst_is_device) {
                return fallback_->ReadBatch(requests, error_out);
            }
        }

        bool need_pread_fallback = false;
        std::string local_err;
        bool ok = false;

        {
            std::lock_guard<std::mutex> lk(ring_mu_);
            ok = ExecuteBatchLocked(requests, need_pread_fallback, local_err);
        }

        if (need_pread_fallback) {
            return fallback_->ReadBatch(requests, error_out);
        }
        if (!ok && error_out) {
            *error_out = local_err;
        }
        return ok;
    }

private:
    struct PendingOp {
        int fd;
        uint64_t file_offset;
        uint64_t remaining;
        uint8_t *dst;
    };

    IoUringAsyncIoTransport(int ring_fd, const struct io_uring_params &params,
                            void *sq_ring, size_t sq_ring_sz,
                            void *cq_ring, size_t cq_ring_sz, bool single_mmap,
                            struct io_uring_sqe *sqes, size_t sqes_sz,
                            const std::shared_ptr<AsyncIoTransport> &fallback)
        : ring_fd_(ring_fd),
          sq_ring_(sq_ring),
          sq_ring_sz_(sq_ring_sz),
          cq_ring_(cq_ring),
          cq_ring_sz_(cq_ring_sz),
          single_mmap_(single_mmap),
          sqes_(sqes),
          sqes_sz_(sqes_sz),
          sq_entries_(params.sq_entries),
          fallback_(fallback) {
        uint8_t *sq_base = static_cast<uint8_t *>(sq_ring_);
        uint8_t *cq_base = static_cast<uint8_t *>(cq_ring_);
        sq_head_ = reinterpret_cast<uint32_t *>(sq_base + params.sq_off.head);
        sq_tail_ = reinterpret_cast<uint32_t *>(sq_base + params.sq_off.tail);
        sq_mask_ = *reinterpret_cast<uint32_t *>(sq_base + params.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<uint32_t *>(sq_base + params.sq_off.array);

        cq_head_ = reinterpret_cast<uint32_t *>(cq_base + params.cq_off.head);
        cq_tail_ = reinterpret_cast<uint32_t *>(cq_base + params.cq_off.tail);
        cq_mask_ = *reinterpret_cast<uint32_t *>(cq_base + params.cq_off.ring_mask);
        cqes_ = reinterpret_cast<struct io_uring_cqe *>(cq_base + params.cq_off.cqes);
    }

    static bool IsFallbackErrno(int err) {
        return err == ENOSYS || err == EPERM || err == EINVAL || err == EOPNOTSUPP;
    }

    bool ExecuteBatchLocked(const std::vector<IoReadRequest> &requests,
                            bool &need_pread_fallback, std::string &error_out) {
        need_pread_fallback = false;

        std::vector<PendingOp> ops(requests.size());
        std::vector<size_t> ready_queue;
        ready_queue.reserve(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            ops[i].fd = requests[i].fd;
            ops[i].file_offset = requests[i].file_offset;
            ops[i].remaining = requests[i].byte_length;
            ops[i].dst = static_cast<uint8_t *>(requests[i].dst_buffer);
            if (ops[i].remaining > 0ULL) {
                ready_queue.push_back(i);
            }
        }
        if (ready_queue.empty()) {
            return true;
        }

        size_t cursor = 0u;
        bool had_fatal_error = false;
        std::vector<size_t> retry_queue;

        while (cursor < ready_queue.size() && !had_fatal_error && !need_pread_fallback) {
            const uint32_t sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            uint32_t sq_tail = *sq_tail_;
            const uint32_t sq_free = sq_entries_ - (sq_tail - sq_head);
            const size_t avail = ready_queue.size() - cursor;
            const uint32_t batch_n = static_cast<uint32_t>(
                std::min<size_t>(avail, static_cast<size_t>(sq_free)));
            if (batch_n == 0u) {
                need_pread_fallback = true;
                return false;
            }

            for (uint32_t b = 0u; b < batch_n; ++b) {
                const size_t op_idx = ready_queue[cursor + b];
                const PendingOp &op = ops[op_idx];
                const uint32_t slot = sq_tail & sq_mask_;
                struct io_uring_sqe &sqe = sqes_[slot];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = IORING_OP_READ;
                sqe.fd = op.fd;
                sqe.off = op.file_offset;
                sqe.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(op.dst));
                sqe.len = static_cast<uint32_t>(
                    std::min<uint64_t>(op.remaining, kMaxSingleReadBytes));
                sqe.user_data = static_cast<uint64_t>(op_idx);
                sq_array_[slot] = slot;
                ++sq_tail;
            }
            cursor += batch_n;
            __atomic_store_n(sq_tail_, sq_tail, __ATOMIC_RELEASE);

            uint32_t to_submit = batch_n;
            uint32_t reaped = 0u;
            while (reaped < batch_n) {
                const uint32_t wait_for = batch_n - reaped;
                const int ret =
                    SysIoUringEnter(ring_fd_, to_submit, wait_for, IORING_ENTER_GETEVENTS);
                if (ret < 0) {
                    const int err = errno;
                    if (err == EINTR) {
                        continue;
                    }
                    if (IsFallbackErrno(err)) {
                        need_pread_fallback = true;
                        return false;
                    }
                    error_out = FormatErrno("io_uring_enter", err);
                    return false;
                }
                if (static_cast<uint32_t>(ret) >= to_submit) {
                    to_submit = 0u;
                } else {
                    to_submit -= static_cast<uint32_t>(ret);
                }

                uint32_t cq_head = *cq_head_;
                const uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                while (cq_head != cq_tail) {
                    const struct io_uring_cqe cqe = cqes_[cq_head & cq_mask_];
                    ++cq_head;
                    ++reaped;

                    const size_t op_idx = static_cast<size_t>(cqe.user_data);
                    if (op_idx >= ops.size()) {
                        if (!had_fatal_error) {
                            had_fatal_error = true;
                            error_out = "io_uring returned out-of-range user_data";
                        }
                        continue;
                    }

                    if (cqe.res < 0) {
                        const int err = -cqe.res;
                        if (err == EINTR || err == EAGAIN) {
                            retry_queue.push_back(op_idx);
                        } else if (IsFallbackErrno(err)) {
                            need_pread_fallback = true;
                        } else if (!had_fatal_error) {
                            had_fatal_error = true;
                            error_out = FormatErrno("io_uring read", err);
                        }
                        continue;
                    }
                    if (cqe.res == 0) {
                        if (!had_fatal_error) {
                            had_fatal_error = true;
                            error_out =
                                "io_uring read reached unexpected EOF before requested length";
                        }
                        continue;
                    }

                    const uint64_t got = static_cast<uint64_t>(cqe.res);
                    PendingOp &op = ops[op_idx];
                    if (got > op.remaining) {
                        if (!had_fatal_error) {
                            had_fatal_error = true;
                            error_out = "io_uring read returned more bytes than requested";
                        }
                        continue;
                    }
                    op.file_offset += got;
                    op.dst += got;
                    op.remaining -= got;
                    if (op.remaining > 0ULL) {
                        retry_queue.push_back(op_idx);
                    }
                }
                __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);
            }

            if (cursor == ready_queue.size() && !retry_queue.empty()) {
                ready_queue.swap(retry_queue);
                retry_queue.clear();
                cursor = 0u;
            }
        }

        return !had_fatal_error && !need_pread_fallback;
    }

    int ring_fd_;
    void *sq_ring_;
    size_t sq_ring_sz_;
    void *cq_ring_;
    size_t cq_ring_sz_;
    bool single_mmap_;
    struct io_uring_sqe *sqes_;
    size_t sqes_sz_;
    uint32_t sq_entries_;

    uint32_t *sq_head_;
    uint32_t *sq_tail_;
    uint32_t sq_mask_;
    uint32_t *sq_array_;

    uint32_t *cq_head_;
    uint32_t *cq_tail_;
    uint32_t cq_mask_;
    struct io_uring_cqe *cqes_;

    std::mutex ring_mu_;
    std::shared_ptr<AsyncIoTransport> fallback_;
};

#endif // __linux__ && __NR_io_uring_setup && __NR_io_uring_enter

// ============================================================================
// Tier 1: Native GPUDirect Storage via Runtime dlopen("libcufile.so.0")
// ============================================================================

#if defined(__linux__)

// Minimal ABI-compatible cuFile C declarations (zero compile-time CUDA/cuFile headers).
struct TenzzaCuFileError {
    int err;
    int cu_err;
};

struct TenzzaCuFileDrvProps {
    unsigned int nvfs_major_version;
    unsigned int nvfs_minor_version;
    size_t poll_thresh_size;
    size_t max_direct_io_size;
    unsigned int dstatusflags;
    unsigned int dcontrolflags;
    unsigned int fflags;
    unsigned int max_device_cache_size;
    unsigned int per_buffer_cache_size;
    unsigned int max_pinned_memory_size;
    unsigned int max_batch_io_timeout_msecs;
    unsigned char _reserved_padding[256];
};

struct TenzzaCuFileDescr {
    int type; // CU_FILE_HANDLE_TYPE_OPAQUE_FD = 1
    union {
        int fd;
        void *handle;
    } handle;
    const void *fs_ops;
};

typedef void *TenzzaCuFileHandle;
typedef TenzzaCuFileError (*FnCuFileDriverOpen)();
typedef TenzzaCuFileError (*FnCuFileDriverClose)();
typedef TenzzaCuFileError (*FnCuFileDriverGetProperties)(TenzzaCuFileDrvProps *);
typedef TenzzaCuFileError (*FnCuFileHandleRegister)(TenzzaCuFileHandle *, TenzzaCuFileDescr *);
typedef void (*FnCuFileHandleDeregister)(TenzzaCuFileHandle);
typedef ssize_t (*FnCuFileRead)(TenzzaCuFileHandle, void *, size_t, off_t, off_t);

static bool IsWslKernel() {
    struct utsname u;
    if (::uname(&u) != 0) {
        return false;
    }
    const std::string rel = ToLowerAscii(u.release);
    const std::string ver = ToLowerAscii(u.version);
    return rel.find("microsoft") != std::string::npos ||
           rel.find("wsl") != std::string::npos ||
           ver.find("microsoft") != std::string::npos;
}

static bool HasNativeNvfsKernelDriver() {
    struct stat st;
    return ::stat("/proc/driver/nvidia-fs/version", &st) == 0;
}

static bool ProbePathSupportsDirectIo(const std::string &sample_path) {
    if (sample_path.empty()) {
        return true;
    }
    struct statfs sfs;
    if (::statfs(sample_path.c_str(), &sfs) != 0) {
        return false;
    }
    const uint64_t fs_type = static_cast<uint64_t>(sfs.f_type);
    // Reject memory-backed, overlay, FUSE, and 9p/DrvFs mounts where GDS falls back to compat
    // double-buffering or O_DIRECT is unsupported.
    static const uint64_t kTmpfsMagic = 0x01021994ULL;
    static const uint64_t kRamfsMagic = 0x858458f6ULL;
    static const uint64_t kOverlayfsMagic = 0x794c7630ULL;
    static const uint64_t kV9fsMagic = 0x01021997ULL;
    static const uint64_t kFuseMagic = 0x65735546ULL;
    if (fs_type == kTmpfsMagic || fs_type == kRamfsMagic ||
        fs_type == kOverlayfsMagic || fs_type == kV9fsMagic || fs_type == kFuseMagic) {
        return false;
    }

#ifdef O_DIRECT
    int flags = O_RDONLY | O_DIRECT;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(sample_path.c_str(), flags);
    if (fd < 0) {
        return false;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return false;
    }
    bool direct_read_ok = true;
    if (st.st_size >= 4096) {
        void *aligned_buf = nullptr;
        if (::posix_memalign(&aligned_buf, 4096u, 4096u) == 0 && aligned_buf != nullptr) {
            const ssize_t n = ::pread(fd, aligned_buf, 4096u, 0);
            direct_read_ok = (n == 4096);
            std::free(aligned_buf);
        } else {
            direct_read_ok = false;
        }
    }
    ::close(fd);
    return direct_read_ok;
#else
    return false;
#endif
}

struct CuFileDynamicRuntime {
    void *dl_handle;
    FnCuFileDriverOpen driver_open;
    FnCuFileDriverClose driver_close;
    FnCuFileDriverGetProperties driver_get_props;
    FnCuFileHandleRegister handle_register;
    FnCuFileHandleDeregister handle_deregister;
    FnCuFileRead file_read;
    bool available;

    CuFileDynamicRuntime()
        : dl_handle(nullptr),
          driver_open(nullptr),
          driver_close(nullptr),
          driver_get_props(nullptr),
          handle_register(nullptr),
          handle_deregister(nullptr),
          file_read(nullptr),
          available(false) {}

    static const CuFileDynamicRuntime &Get() {
        static CuFileDynamicRuntime *inst = InitOnce();
        return *inst;
    }

private:
    static CuFileDynamicRuntime *InitOnce() {
        CuFileDynamicRuntime *rt = new CuFileDynamicRuntime();
        // Explicitly reject WSL2 / compat-mode environments lacking native nvidia-fs.
        if (IsWslKernel() || !HasNativeNvfsKernelDriver()) {
            return rt;
        }
        rt->dl_handle = ::dlopen("libcufile.so.0", RTLD_LAZY | RTLD_LOCAL);
        if (!rt->dl_handle) {
            return rt;
        }
        rt->driver_open =
            reinterpret_cast<FnCuFileDriverOpen>(::dlsym(rt->dl_handle, "cuFileDriverOpen"));
        rt->driver_close =
            reinterpret_cast<FnCuFileDriverClose>(::dlsym(rt->dl_handle, "cuFileDriverClose"));
        rt->driver_get_props = reinterpret_cast<FnCuFileDriverGetProperties>(
            ::dlsym(rt->dl_handle, "cuFileDriverGetProperties"));
        rt->handle_register = reinterpret_cast<FnCuFileHandleRegister>(
            ::dlsym(rt->dl_handle, "cuFileHandleRegister"));
        rt->handle_deregister = reinterpret_cast<FnCuFileHandleDeregister>(
            ::dlsym(rt->dl_handle, "cuFileHandleDeregister"));
        rt->file_read =
            reinterpret_cast<FnCuFileRead>(::dlsym(rt->dl_handle, "cuFileRead"));
        if (!rt->driver_open || !rt->driver_get_props || !rt->handle_register ||
            !rt->handle_deregister || !rt->file_read) {
            ::dlclose(rt->dl_handle);
            rt->dl_handle = nullptr;
            return rt;
        }

        const TenzzaCuFileError open_err = rt->driver_open();
        if (open_err.err != 0) {
            ::dlclose(rt->dl_handle);
            rt->dl_handle = nullptr;
            return rt;
        }
        TenzzaCuFileDrvProps props;
        std::memset(&props, 0, sizeof(props));
        const TenzzaCuFileError prop_err = rt->driver_get_props(&props);
        if (prop_err.err != 0 || (props.nvfs_major_version == 0u && props.dstatusflags == 0u)) {
            if (rt->driver_close) {
                rt->driver_close();
            }
            ::dlclose(rt->dl_handle);
            rt->dl_handle = nullptr;
            return rt;
        }
        rt->available = true;
        return rt;
    }
};

class GdsAsyncIoTransport : public AsyncIoTransport {
public:
    static std::shared_ptr<AsyncIoTransport> TryCreate(
        const std::string &sample_path, const std::shared_ptr<AsyncIoTransport> &host_fallback) {
        const CuFileDynamicRuntime &rt = CuFileDynamicRuntime::Get();
        if (!rt.available) {
            return std::shared_ptr<AsyncIoTransport>();
        }
        if (!ProbePathSupportsDirectIo(sample_path)) {
            return std::shared_ptr<AsyncIoTransport>();
        }
        return std::shared_ptr<AsyncIoTransport>(new GdsAsyncIoTransport(&rt, host_fallback));
    }

    IoTransportKind Kind() const override { return IoTransportKind::GDS; }
    const char *KindName() const override { return IoTransportKindToName(IoTransportKind::GDS); }

    bool ReadBatch(const std::vector<IoReadRequest> &requests,
                   std::string *error_out = nullptr) override {
        if (requests.empty()) {
            return true;
        }
        if (!ValidateRequestList(requests, error_out)) {
            return false;
        }

        std::vector<IoReadRequest> host_reqs;
        std::vector<IoReadRequest> dev_reqs;
        for (size_t i = 0; i < requests.size(); ++i) {
            if (requests[i].dst_is_device) {
                dev_reqs.push_back(requests[i]);
            } else {
                host_reqs.push_back(requests[i]);
            }
        }

        if (!host_reqs.empty() && !host_fallback_->ReadBatch(host_reqs, error_out)) {
            return false;
        }
        for (size_t i = 0; i < dev_reqs.size(); ++i) {
            if (!ReadOneDeviceRequest(dev_reqs[i], error_out)) {
                return false;
            }
        }
        return true;
    }

private:
    GdsAsyncIoTransport(const CuFileDynamicRuntime *rt,
                        const std::shared_ptr<AsyncIoTransport> &host_fallback)
        : rt_(rt), host_fallback_(host_fallback) {}

    bool ReadOneDeviceRequest(const IoReadRequest &req, std::string *error_out) {
        if (req.byte_length == 0ULL) {
            return true;
        }
        TenzzaCuFileDescr descr;
        std::memset(&descr, 0, sizeof(descr));
        descr.type = 1; // CU_FILE_HANDLE_TYPE_OPAQUE_FD
        descr.handle.fd = req.fd;

        TenzzaCuFileHandle cf_handle = nullptr;
        const TenzzaCuFileError reg_err = rt_->handle_register(&cf_handle, &descr);
        if (reg_err.err != 0 || cf_handle == nullptr) {
            if (error_out) {
                *error_out = "cuFileHandleRegister failed";
            }
            return false;
        }

        bool ok = true;
        uint64_t done = 0ULL;
        while (done < req.byte_length) {
            const uint64_t rem = req.byte_length - done;
            const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, kMaxSingleReadBytes));
            const ssize_t n = rt_->file_read(
                cf_handle, req.dst_buffer, want,
                static_cast<off_t>(req.file_offset + done),
                static_cast<off_t>(done));
            if (n < 0) {
                if (error_out) {
                    *error_out = "cuFileRead failed";
                }
                ok = false;
                break;
            }
            if (n == 0) {
                if (error_out) {
                    *error_out = "cuFileRead reached unexpected EOF";
                }
                ok = false;
                break;
            }
            done += static_cast<uint64_t>(n);
        }

        rt_->handle_deregister(cf_handle);
        return ok;
    }

    const CuFileDynamicRuntime *rt_;
    std::shared_ptr<AsyncIoTransport> host_fallback_;
};

#endif // __linux__

} // namespace

std::shared_ptr<AsyncIoTransport> CreateBestAsyncIoTransport(const std::string &sample_path) {
    std::shared_ptr<AsyncIoTransport> pread_transport(new PreadAsyncIoTransport());

    const std::string forced = ToLowerAscii(std::getenv("TENZZA_IO_TRANSPORT"));
    if (forced == "pread") {
        return pread_transport;
    }

    std::shared_ptr<AsyncIoTransport> uring_transport;
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    uring_transport = IoUringAsyncIoTransport::TryCreate(pread_transport);
#endif
    std::shared_ptr<AsyncIoTransport> host_best =
        uring_transport ? uring_transport : pread_transport;

    if (forced == "io_uring") {
        return host_best;
    }

#if defined(__linux__)
    if (forced.empty() || forced == "auto" || forced == "gds") {
        std::shared_ptr<AsyncIoTransport> gds =
            GdsAsyncIoTransport::TryCreate(sample_path, host_best);
        if (gds) {
            return gds;
        }
    }
#else
    (void)sample_path;
#endif

    return host_best;
}

} // namespace tenzza
} // namespace duckdb
