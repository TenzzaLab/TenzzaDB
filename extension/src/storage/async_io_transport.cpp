// SPDX-License-Identifier: Apache-2.0
// Runtime-probed asynchronous storage I/O transport:
//   1. Native GPUDirect Storage (libcufile.so.0 via dlopen, cached CUfileHandle_t + batch I/O)
//   2. Direct Linux io_uring (thread-local sharded rings, 4 KiB fixed buffers, pipelined SQ/CQ)
//   3. Persistent reusable POSIX pread worker pool (dynamically sized, inline for 1 request)
// Strict -std=c++11; zero external library build dependencies.

#include "storage/compressed_storage_source.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <dlfcn.h>
#include <linux/io_uring.h>
#include <sched.h>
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

static size_t DetectPreadPoolWorkerCount() {
    auto parse_env_threads = [](const char *name) -> size_t {
        const char *val = std::getenv(name);
        if (!val || !*val) {
            return 0u;
        }
        char *end = nullptr;
        const long parsed = std::strtol(val, &end, 10);
        if (end == val || parsed <= 0L) {
            return 0u;
        }
        return static_cast<size_t>(std::min<long>(parsed, 64L));
    };

    const size_t env_threads = parse_env_threads("TENZZA_MAX_CPU_THREADS");
    if (env_threads > 0u) {
        return env_threads;
    }
    const size_t env_cores = parse_env_threads("TENZZA_MAX_CPU_CORES");
    if (env_cores > 0u) {
        return env_cores;
    }

    size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int aff = CPU_COUNT(&mask);
        if (aff > 0) {
            hw = static_cast<size_t>(aff);
        }
    }
#endif
    if (hw < 4u) {
        hw = 4u;
    } else if (hw > 32u) {
        hw = 32u;
    }
    return hw;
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
// Tier 3: Persistent Reusable POSIX pread Worker Pool (Zero Per-Batch Spawns)
// ============================================================================

class PreadWorkerPool {
public:
    static PreadWorkerPool &Get() {
        // Immortal singleton avoids teardown order issues during shared-library unload.
        static PreadWorkerPool *inst = new PreadWorkerPool();
        return *inst;
    }

    bool RunBatch(const std::vector<IoReadRequest> &requests, std::string *error_out) {
        if (requests.size() <= 1u || workers_.empty()) {
            for (size_t i = 0; i < requests.size(); ++i) {
                if (!PreadFullHost(requests[i], error_out)) {
                    return false;
                }
            }
            return true;
        }

        BatchJob job(&requests);
        const size_t want_helpers = std::min<size_t>(workers_.size(), requests.size() - 1u);
        {
            std::lock_guard<std::mutex> lk(mu_);
            job.in_queue = true;
            jobs_.push_back(&job);
        }
        if (want_helpers == 1u) {
            cv_.notify_one();
        } else {
            cv_.notify_all();
        }

        // Caller participates directly so small batches incur zero idle wait latency.
        DrainJob(&job);

        {
            std::unique_lock<std::mutex> lk(mu_);
            if (job.in_queue) {
                RemoveJobLocked(&job);
            }
            job.done_cv.wait(lk, [&]() { return job.active_workers == 0u; });
        }

        if (job.failed.load(std::memory_order_acquire)) {
            if (error_out) {
                *error_out = job.first_err;
            }
            return false;
        }
        return true;
    }

private:
    struct BatchJob {
        const std::vector<IoReadRequest> *requests;
        std::atomic<size_t> next_idx;
        std::atomic<bool> failed;
        std::mutex err_mu;
        std::string first_err;
        std::condition_variable done_cv;
        size_t active_workers;
        bool in_queue;

        explicit BatchJob(const std::vector<IoReadRequest> *reqs)
            : requests(reqs),
              next_idx(0u),
              failed(false),
              active_workers(0u),
              in_queue(false) {}
    };

    PreadWorkerPool() {
        const size_t total_threads = DetectPreadPoolWorkerCount();
        // Reserve one slot for caller participation; keep at least 1 helper when total_threads > 1.
        const size_t helper_count = (total_threads > 1u) ? (total_threads - 1u) : 0u;
        workers_.reserve(helper_count);
        try {
            for (size_t i = 0; i < helper_count; ++i) {
                workers_.push_back(std::thread(&PreadWorkerPool::WorkerLoop, this));
            }
        } catch (...) {
            // Continue with any helper threads that started cleanly; caller still drains inline.
        }
    }

    void RemoveJobLocked(BatchJob *job) {
        for (size_t i = 0; i < jobs_.size(); ++i) {
            if (jobs_[i] == job) {
                jobs_.erase(jobs_.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
        job->in_queue = false;
    }

    static void ExecuteOneItem(BatchJob *job, size_t idx) {
        std::string local_err;
        if (!PreadFullHost((*job->requests)[idx], &local_err)) {
            if (!job->failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(job->err_mu);
                job->first_err = local_err;
            }
        }
    }

    static void DrainJob(BatchJob *job) {
        const size_t n = job->requests->size();
        for (;;) {
            if (job->failed.load(std::memory_order_acquire)) {
                return;
            }
            const size_t idx = job->next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= n) {
                return;
            }
            ExecuteOneItem(job, idx);
        }
    }

    void WorkerLoop() {
        for (;;) {
            BatchJob *job = nullptr;
            size_t first_idx = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return !jobs_.empty(); });
                while (!jobs_.empty()) {
                    BatchJob *cand = jobs_.front();
                    if (cand->failed.load(std::memory_order_acquire)) {
                        RemoveJobLocked(cand);
                        continue;
                    }
                    const size_t idx = cand->next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= cand->requests->size()) {
                        RemoveJobLocked(cand);
                        continue;
                    }
                    job = cand;
                    first_idx = idx;
                    ++job->active_workers;
                    break;
                }
            }
            if (!job) {
                continue;
            }

            ExecuteOneItem(job, first_idx);
            DrainJob(job);

            {
                std::lock_guard<std::mutex> lk(mu_);
                --job->active_workers;
                if (job->active_workers == 0u && !job->in_queue) {
                    job->done_cv.notify_one();
                }
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<BatchJob *> jobs_;
    std::vector<std::thread> workers_;
};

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
        return PreadWorkerPool::Get().RunBatch(requests, error_out);
    }
};

// ============================================================================
// Tier 2: Direct Linux io_uring Transport (Thread-Local Sharded Rings,
//         4 KiB Pre-Registered Fixed Buffers, Continuous Pipelined SQ/CQ)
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

#if defined(__NR_io_uring_register)
static inline int SysIoUringRegister(int ring_fd, unsigned opcode, void *arg, unsigned nr_args) {
    return static_cast<int>(::syscall(__NR_io_uring_register, ring_fd, opcode, arg, nr_args));
}
#endif

class ThreadLocalIoUring {
public:
    static const unsigned kRingEntries = 256u;
    static const size_t kFixedBufAlign = 4096u;
    static const size_t kPrimaryFixedBufCount = 16u;
    static const size_t kPrimaryFixedBufBytes = 256u * 1024u;
    static const size_t kCompactFixedBufCount = 8u;
    static const size_t kCompactFixedBufBytes = 64u * 1024u;

    ThreadLocalIoUring()
        : ring_fd_(-1),
          sq_ring_(nullptr),
          sq_ring_sz_(0u),
          cq_ring_(nullptr),
          cq_ring_sz_(0u),
          single_mmap_(false),
          sqes_(nullptr),
          sqes_sz_(0u),
          sq_entries_(0u),
          cq_entries_(0u),
          sq_head_(nullptr),
          sq_tail_(nullptr),
          sq_mask_(0u),
          sq_array_(nullptr),
          cq_head_(nullptr),
          cq_tail_(nullptr),
          cq_mask_(0u),
          cqes_(nullptr),
          fixed_slab_(nullptr),
          fixed_buf_count_(0u),
          fixed_buf_bytes_(0u),
          fixed_bufs_registered_(false),
          initialized_(false),
          usable_(false) {}

    ~ThreadLocalIoUring() { Destroy(); }

    static bool ProbeKernelSupport() {
        struct io_uring_params params;
        std::memset(&params, 0, sizeof(params));
        const int fd = SysIoUringSetup(kRingEntries, &params);
        if (fd < 0) {
            return false;
        }
        const bool ok = (params.sq_entries > 0u && params.cq_entries > 0u);
        ::close(fd);
        return ok;
    }

    static ThreadLocalIoUring &GetForCurrentThread() {
        static thread_local ThreadLocalIoUring tls_ring;
        return tls_ring;
    }

    bool EnsureInitialized() {
        if (initialized_) {
            return usable_;
        }
        initialized_ = true;
        usable_ = InitRing();
        return usable_;
    }

    bool ExecuteBatch(const std::vector<IoReadRequest> &requests, bool &need_pread_fallback,
                      std::string &error_out) {
        need_pread_fallback = false;
        if (!EnsureInitialized()) {
            need_pread_fallback = true;
            return false;
        }

        std::vector<PendingOp> ops(requests.size());
        std::deque<size_t> ready_queue;
        for (size_t i = 0; i < requests.size(); ++i) {
            ops[i].fd = requests[i].fd;
            ops[i].file_offset = requests[i].file_offset;
            ops[i].remaining = requests[i].byte_length;
            ops[i].dst = static_cast<uint8_t *>(requests[i].dst_buffer);
            ops[i].fixed_slot = -1;
            if (ops[i].remaining > 0ULL) {
                ready_queue.push_back(i);
            }
        }
        if (ready_queue.empty()) {
            return true;
        }

        // Track available pre-registered 4 KiB-aligned fixed buffer slots locally for this call.
        std::vector<int> free_fixed_slots;
        if (fixed_bufs_registered_ && fixed_buf_count_ > 0u) {
            free_fixed_slots.reserve(fixed_buf_count_);
            for (int s = static_cast<int>(fixed_buf_count_) - 1; s >= 0; --s) {
                free_fixed_slots.push_back(s);
            }
        }

        const uint32_t max_in_flight = std::min<uint32_t>(sq_entries_, cq_entries_);
        uint32_t in_flight = 0u;
        uint32_t unsubmitted = 0u;
        bool had_fatal_error = false;
        bool disable_fixed_bufs = false;

        auto harvest_cqes = [&]() {
            uint32_t cq_head = *cq_head_;
            const uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            while (cq_head != cq_tail) {
                const struct io_uring_cqe cqe = cqes_[cq_head & cq_mask_];
                ++cq_head;
                if (in_flight > 0u) {
                    --in_flight;
                }

                const size_t op_idx = static_cast<size_t>(cqe.user_data);
                if (op_idx >= ops.size()) {
                    if (!had_fatal_error) {
                        had_fatal_error = true;
                        error_out = "io_uring returned out-of-range user_data";
                    }
                    continue;
                }

                PendingOp &op = ops[op_idx];
                const int used_slot = op.fixed_slot;
                op.fixed_slot = -1;
                const uint8_t *fixed_ptr =
                    (used_slot >= 0) ? (fixed_slab_ + static_cast<size_t>(used_slot) * fixed_buf_bytes_)
                                     : nullptr;

                if (cqe.res < 0) {
                    if (used_slot >= 0) {
                        free_fixed_slots.push_back(used_slot);
                    }
                    const int err = -cqe.res;
                    if (used_slot >= 0 && (err == EINVAL || err == EOPNOTSUPP || err == EFAULT)) {
                        // Kernel declined READ_FIXED for this fd/request: disable fixed path and
                        // cleanly retry with unregistered IORING_OP_READ.
                        disable_fixed_bufs = true;
                        if (!had_fatal_error && !need_pread_fallback) {
                            ready_queue.push_back(op_idx);
                        }
                    } else if (err == EINTR || err == EAGAIN) {
                        if (!had_fatal_error && !need_pread_fallback) {
                            ready_queue.push_back(op_idx);
                        }
                    } else if (IsFallbackErrno(err)) {
                        need_pread_fallback = true;
                    } else if (!had_fatal_error) {
                        had_fatal_error = true;
                        error_out = FormatErrno("io_uring read", err);
                    }
                    continue;
                }

                if (cqe.res == 0) {
                    if (used_slot >= 0) {
                        free_fixed_slots.push_back(used_slot);
                    }
                    if (!had_fatal_error) {
                        had_fatal_error = true;
                        error_out = "io_uring read reached unexpected EOF before requested length";
                    }
                    continue;
                }

                const uint64_t got = static_cast<uint64_t>(cqe.res);
                if (got > op.remaining ||
                    (used_slot >= 0 && got > static_cast<uint64_t>(fixed_buf_bytes_))) {
                    if (used_slot >= 0) {
                        free_fixed_slots.push_back(used_slot);
                    }
                    if (!had_fatal_error) {
                        had_fatal_error = true;
                        error_out = "io_uring read returned more bytes than requested";
                    }
                    continue;
                }

                if (fixed_ptr != nullptr) {
                    std::memcpy(op.dst, fixed_ptr, static_cast<size_t>(got));
                    free_fixed_slots.push_back(used_slot);
                }
                op.file_offset += got;
                op.dst += got;
                op.remaining -= got;
                if (op.remaining > 0ULL && !had_fatal_error && !need_pread_fallback) {
                    ready_queue.push_back(op_idx);
                }
            }
            __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);
        };

        while ((!ready_queue.empty() && !had_fatal_error && !need_pread_fallback) ||
               in_flight > 0u || unsubmitted > 0u) {
            if (!ready_queue.empty() && !had_fatal_error && !need_pread_fallback) {
                const uint32_t sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
                uint32_t sq_tail = *sq_tail_;
                const uint32_t sq_used = sq_tail - sq_head;
                const uint32_t sq_free = (sq_used < sq_entries_) ? (sq_entries_ - sq_used) : 0u;
                const uint32_t total_queued = in_flight + unsubmitted;
                const uint32_t cq_budget =
                    (total_queued < max_in_flight) ? (max_in_flight - total_queued) : 0u;
                uint32_t can_fill = std::min<uint32_t>(sq_free, cq_budget);

                uint32_t filled = 0u;
                while (can_fill > 0u && !ready_queue.empty()) {
                    const size_t op_idx = ready_queue.front();
                    ready_queue.pop_front();
                    PendingOp &op = ops[op_idx];
                    const uint32_t slot = sq_tail & sq_mask_;
                    struct io_uring_sqe &sqe = sqes_[slot];
                    std::memset(&sqe, 0, sizeof(sqe));

                    const uint32_t want = static_cast<uint32_t>(
                        std::min<uint64_t>(op.remaining, kMaxSingleReadBytes));
                    const bool use_fixed = fixed_bufs_registered_ && !disable_fixed_bufs &&
                                           !free_fixed_slots.empty() &&
                                           want <= static_cast<uint32_t>(fixed_buf_bytes_);
                    if (use_fixed) {
                        const int fslot = free_fixed_slots.back();
                        free_fixed_slots.pop_back();
                        op.fixed_slot = fslot;
                        uint8_t *fbuf =
                            fixed_slab_ + static_cast<size_t>(fslot) * fixed_buf_bytes_;
                        sqe.opcode = IORING_OP_READ_FIXED;
                        sqe.fd = op.fd;
                        sqe.off = op.file_offset;
                        sqe.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fbuf));
                        sqe.len = want;
                        sqe.buf_index = static_cast<uint16_t>(fslot);
                    } else {
                        op.fixed_slot = -1;
                        sqe.opcode = IORING_OP_READ;
                        sqe.fd = op.fd;
                        sqe.off = op.file_offset;
                        sqe.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(op.dst));
                        sqe.len = want;
                    }
                    sqe.user_data = static_cast<uint64_t>(op_idx);
                    sq_array_[slot] = slot;
                    ++sq_tail;
                    ++unsubmitted;
                    ++filled;
                    --can_fill;
                }
                if (filled > 0u) {
                    __atomic_store_n(sq_tail_, sq_tail, __ATOMIC_RELEASE);
                }
            }

            if (unsubmitted == 0u && in_flight == 0u) {
                if (!ready_queue.empty() && !had_fatal_error && !need_pread_fallback) {
                    need_pread_fallback = true;
                }
                break;
            }

            // Continuous pipelined SQ/CQ draining:
            // - While more requests remain in ready_queue, wake as soon as 1 CQE completes so
            //   the freed SQ slots are immediately refilled and NVMe QD stays saturated.
            // - Once ready_queue is empty (or draining after error), reap remaining in-flight
            //   operations in one coalesced syscall.
            const uint32_t active_after_submit = in_flight + unsubmitted;
            const bool more_to_feed =
                !ready_queue.empty() && !had_fatal_error && !need_pread_fallback;
            const uint32_t min_complete = more_to_feed ? 1u : active_after_submit;

            const int ret =
                SysIoUringEnter(ring_fd_, unsubmitted, min_complete, IORING_ENTER_GETEVENTS);
            if (ret < 0) {
                const int err = errno;
                if (err == EINTR) {
                    harvest_cqes();
                    continue;
                }
                // Ring state may have unsubmitted/in-flight SQEs; tear down this thread's ring
                // so stale completions can never leak into a subsequent batch.
                Destroy();
                usable_ = false;
                if (IsFallbackErrno(err)) {
                    need_pread_fallback = true;
                    return false;
                }
                error_out = FormatErrno("io_uring_enter", err);
                return false;
            }

            const uint32_t submitted = std::min<uint32_t>(static_cast<uint32_t>(ret), unsubmitted);
            unsubmitted -= submitted;
            in_flight += submitted;

            harvest_cqes();
        }

        if (disable_fixed_bufs) {
            UnregisterFixedBuffers();
        }
        return !had_fatal_error && !need_pread_fallback;
    }

private:
    struct PendingOp {
        int fd;
        uint64_t file_offset;
        uint64_t remaining;
        uint8_t *dst;
        int fixed_slot;
    };

    static bool IsFallbackErrno(int err) {
        return err == ENOSYS || err == EPERM || err == EINVAL || err == EOPNOTSUPP;
    }

    bool TryRegisterFixedBuffers(size_t buf_count, size_t buf_bytes) {
#if defined(__NR_io_uring_register)
        if (ring_fd_ < 0 || buf_count == 0u || buf_bytes == 0u) {
            return false;
        }
        void *slab = nullptr;
        const size_t total_bytes = buf_count * buf_bytes;
        if (::posix_memalign(&slab, kFixedBufAlign, total_bytes) != 0 || slab == nullptr) {
            return false;
        }
        std::vector<struct iovec> iovs(buf_count);
        uint8_t *base = static_cast<uint8_t *>(slab);
        for (size_t i = 0; i < buf_count; ++i) {
            iovs[i].iov_base = base + i * buf_bytes;
            iovs[i].iov_len = buf_bytes;
        }
        if (SysIoUringRegister(ring_fd_, IORING_REGISTER_BUFFERS, iovs.data(),
                               static_cast<unsigned>(buf_count)) != 0) {
            std::free(slab);
            return false;
        }
        fixed_slab_ = base;
        fixed_buf_count_ = buf_count;
        fixed_buf_bytes_ = buf_bytes;
        fixed_bufs_registered_ = true;
        return true;
#else
        (void)buf_count;
        (void)buf_bytes;
        return false;
#endif
    }

    void UnregisterFixedBuffers() {
#if defined(__NR_io_uring_register)
        if (fixed_bufs_registered_ && ring_fd_ >= 0) {
            (void)SysIoUringRegister(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
        }
#endif
        fixed_bufs_registered_ = false;
        if (fixed_slab_ != nullptr) {
            std::free(fixed_slab_);
            fixed_slab_ = nullptr;
        }
        fixed_buf_count_ = 0u;
        fixed_buf_bytes_ = 0u;
    }

    bool InitRing() {
        struct io_uring_params params;
        std::memset(&params, 0, sizeof(params));

        const int ring_fd = SysIoUringSetup(kRingEntries, &params);
        if (ring_fd < 0) {
            return false;
        }
        if (params.sq_entries == 0u || params.cq_entries == 0u) {
            ::close(ring_fd);
            return false;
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
            return false;
        }

        void *cq_ring = sq_ring;
        if (!single_mmap) {
            cq_ring = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ring == MAP_FAILED) {
                ::munmap(sq_ring, sq_ring_sz);
                ::close(ring_fd);
                return false;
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
            return false;
        }

        ring_fd_ = ring_fd;
        sq_ring_ = sq_ring;
        sq_ring_sz_ = sq_ring_sz;
        cq_ring_ = cq_ring;
        cq_ring_sz_ = cq_ring_sz;
        single_mmap_ = single_mmap;
        sqes_ = static_cast<struct io_uring_sqe *>(sqes);
        sqes_sz_ = sqes_sz;
        sq_entries_ = params.sq_entries;
        cq_entries_ = params.cq_entries;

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

        // Best-effort 4 KiB-aligned fixed buffer registration (gracefully falls back to
        // unregistered IORING_OP_READ if RLIMIT_MEMLOCK or kernel policy declines registration).
        if (!TryRegisterFixedBuffers(kPrimaryFixedBufCount, kPrimaryFixedBufBytes)) {
            (void)TryRegisterFixedBuffers(kCompactFixedBufCount, kCompactFixedBufBytes);
        }
        return true;
    }

    void Destroy() {
        UnregisterFixedBuffers();
        if (sqes_ && sqes_sz_ > 0u) {
            ::munmap(sqes_, sqes_sz_);
            sqes_ = nullptr;
            sqes_sz_ = 0u;
        }
        if (!single_mmap_ && cq_ring_ && cq_ring_sz_ > 0u) {
            ::munmap(cq_ring_, cq_ring_sz_);
            cq_ring_ = nullptr;
            cq_ring_sz_ = 0u;
        }
        if (sq_ring_ && sq_ring_sz_ > 0u) {
            ::munmap(sq_ring_, sq_ring_sz_);
            sq_ring_ = nullptr;
            sq_ring_sz_ = 0u;
        }
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
        sq_entries_ = 0u;
        cq_entries_ = 0u;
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
    uint32_t cq_entries_;

    uint32_t *sq_head_;
    uint32_t *sq_tail_;
    uint32_t sq_mask_;
    uint32_t *sq_array_;

    uint32_t *cq_head_;
    uint32_t *cq_tail_;
    uint32_t cq_mask_;
    struct io_uring_cqe *cqes_;

    uint8_t *fixed_slab_;
    size_t fixed_buf_count_;
    size_t fixed_buf_bytes_;
    bool fixed_bufs_registered_;

    bool initialized_;
    bool usable_;
};

class IoUringAsyncIoTransport : public AsyncIoTransport {
public:
    static std::shared_ptr<AsyncIoTransport> TryCreate(
        const std::shared_ptr<AsyncIoTransport> &fallback) {
        if (!ThreadLocalIoUring::ProbeKernelSupport()) {
            return std::shared_ptr<AsyncIoTransport>();
        }
        return std::shared_ptr<AsyncIoTransport>(new IoUringAsyncIoTransport(fallback));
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

        // Lock-free per-thread ring: concurrent column loaders operate on independent rings.
        bool need_pread_fallback = false;
        std::string local_err;
        ThreadLocalIoUring &ring = ThreadLocalIoUring::GetForCurrentThread();
        const bool ok = ring.ExecuteBatch(requests, need_pread_fallback, local_err);

        if (need_pread_fallback) {
            return fallback_->ReadBatch(requests, error_out);
        }
        if (!ok && error_out) {
            *error_out = local_err;
        }
        return ok;
    }

private:
    explicit IoUringAsyncIoTransport(const std::shared_ptr<AsyncIoTransport> &fallback)
        : fallback_(fallback) {}

    std::shared_ptr<AsyncIoTransport> fallback_;
};

#endif // __linux__ && __NR_io_uring_setup && __NR_io_uring_enter

// ============================================================================
// Tier 1: Native GPUDirect Storage via Runtime dlopen("libcufile.so.0")
//         (Cached CUfileHandle_t + Optional cuFileBatchIO* Batched Reads)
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
    unsigned int max_batch_io_size;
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
typedef void *TenzzaCuFileBatchHandle;

static const int kCuFileBatchMode = 1; // CUFILE_BATCH
static const int kCuFileOpcodeRead = 0; // CUFILE_READ
static const int kCuFileStatusComplete = 0x0000010; // CUFILE_COMPLETE
static const unsigned int kCuFileFeatBatchIoBit = (1u << 1); // CU_FILE_BATCH_IO_SUPPORTED

struct TenzzaCuFileIOParams {
    int mode;
    union {
        struct {
            void *devPtr_base;
            off_t file_offset;
            off_t devPtr_offset;
            size_t size;
        } batch;
    } u;
    TenzzaCuFileHandle fh;
    int opcode;
    void *cookie;
};

struct TenzzaCuFileIOEvents {
    void *cookie;
    int status;
    size_t ret;
};

typedef TenzzaCuFileError (*FnCuFileDriverOpen)();
typedef TenzzaCuFileError (*FnCuFileDriverClose)();
typedef TenzzaCuFileError (*FnCuFileDriverGetProperties)(TenzzaCuFileDrvProps *);
typedef TenzzaCuFileError (*FnCuFileHandleRegister)(TenzzaCuFileHandle *, TenzzaCuFileDescr *);
typedef void (*FnCuFileHandleDeregister)(TenzzaCuFileHandle);
typedef ssize_t (*FnCuFileRead)(TenzzaCuFileHandle, void *, size_t, off_t, off_t);
typedef TenzzaCuFileError (*FnCuFileBatchIOSetUp)(TenzzaCuFileBatchHandle *, unsigned);
typedef TenzzaCuFileError (*FnCuFileBatchIOSubmit)(TenzzaCuFileBatchHandle, unsigned,
                                                   TenzzaCuFileIOParams *, unsigned int);
typedef TenzzaCuFileError (*FnCuFileBatchIOGetStatus)(TenzzaCuFileBatchHandle, unsigned,
                                                      unsigned *, TenzzaCuFileIOEvents *,
                                                      struct timespec *);
typedef void (*FnCuFileBatchIODestroy)(TenzzaCuFileBatchHandle);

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
    FnCuFileBatchIOSetUp batch_setup;
    FnCuFileBatchIOSubmit batch_submit;
    FnCuFileBatchIOGetStatus batch_get_status;
    FnCuFileBatchIODestroy batch_destroy;
    unsigned int max_batch_io_size;
    bool has_batch_io;
    bool available;

    CuFileDynamicRuntime()
        : dl_handle(nullptr),
          driver_open(nullptr),
          driver_close(nullptr),
          driver_get_props(nullptr),
          handle_register(nullptr),
          handle_deregister(nullptr),
          file_read(nullptr),
          batch_setup(nullptr),
          batch_submit(nullptr),
          batch_get_status(nullptr),
          batch_destroy(nullptr),
          max_batch_io_size(128u),
          has_batch_io(false),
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
            reinterpret_cast<FnCuFileDriverClose>(::dlsym(rt->dl_handle, "cuFileDriverClose_v2"));
        if (!rt->driver_close) {
            rt->driver_close = reinterpret_cast<FnCuFileDriverClose>(
                ::dlsym(rt->dl_handle, "cuFileDriverClose"));
        }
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

        // Optional batched GDS I/O symbols (zero link dependency; fallback to cuFileRead if absent).
        rt->batch_setup = reinterpret_cast<FnCuFileBatchIOSetUp>(
            ::dlsym(rt->dl_handle, "cuFileBatchIOSetUp"));
        rt->batch_submit = reinterpret_cast<FnCuFileBatchIOSubmit>(
            ::dlsym(rt->dl_handle, "cuFileBatchIOSubmit"));
        rt->batch_get_status = reinterpret_cast<FnCuFileBatchIOGetStatus>(
            ::dlsym(rt->dl_handle, "cuFileBatchIOGetStatus"));
        rt->batch_destroy = reinterpret_cast<FnCuFileBatchIODestroy>(
            ::dlsym(rt->dl_handle, "cuFileBatchIODestroy"));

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

        const bool batch_syms_ok =
            (rt->batch_setup != nullptr && rt->batch_submit != nullptr &&
             rt->batch_get_status != nullptr && rt->batch_destroy != nullptr);
        const bool batch_feat_ok =
            (props.fflags == 0u) || ((props.fflags & kCuFileFeatBatchIoBit) != 0u);
        rt->has_batch_io = batch_syms_ok && batch_feat_ok;
        if (props.max_batch_io_size > 0u) {
            rt->max_batch_io_size = std::min<unsigned int>(props.max_batch_io_size, 128u);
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

    ~GdsAsyncIoTransport() override {
        std::lock_guard<std::mutex> lk(handle_mu_);
        handle_cache_.clear();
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
                if (requests[i].byte_length > 0ULL) {
                    dev_reqs.push_back(requests[i]);
                }
            } else {
                host_reqs.push_back(requests[i]);
            }
        }

        if (!host_reqs.empty() && !host_fallback_->ReadBatch(host_reqs, error_out)) {
            return false;
        }
        if (dev_reqs.empty()) {
            return true;
        }
        return ReadDeviceBatch(dev_reqs, error_out);
    }

private:
    static const size_t kMaxCachedHandles = 64u;

    struct CuFileHandleGuard {
        const CuFileDynamicRuntime *rt;
        TenzzaCuFileHandle handle;
        dev_t dev;
        ino_t ino;
        uint64_t last_use;

        CuFileHandleGuard(const CuFileDynamicRuntime *r, TenzzaCuFileHandle h, dev_t d, ino_t i,
                          uint64_t u)
            : rt(r), handle(h), dev(d), ino(i), last_use(u) {}

        ~CuFileHandleGuard() {
            if (rt && rt->handle_deregister && handle) {
                rt->handle_deregister(handle);
            }
        }
    };

    struct BatchSlice {
        std::shared_ptr<CuFileHandleGuard> handle;
        void *dst_base;
        uint64_t file_offset;
        uint64_t dst_offset;
        uint64_t length;
    };

    GdsAsyncIoTransport(const CuFileDynamicRuntime *rt,
                        const std::shared_ptr<AsyncIoTransport> &host_fallback)
        : rt_(rt), host_fallback_(host_fallback), lru_clock_(0ULL) {}

    std::shared_ptr<CuFileHandleGuard> AcquireCachedHandle(int fd, std::string *error_out) {
        struct stat st;
        if (::fstat(fd, &st) != 0) {
            if (error_out) {
                *error_out = FormatErrno("fstat", errno);
            }
            return std::shared_ptr<CuFileHandleGuard>();
        }

        std::lock_guard<std::mutex> lk(handle_mu_);
        std::unordered_map<int, std::shared_ptr<CuFileHandleGuard> >::iterator it =
            handle_cache_.find(fd);
        if (it != handle_cache_.end()) {
            if (it->second->dev == st.st_dev && it->second->ino == st.st_ino) {
                it->second->last_use = ++lru_clock_;
                return it->second;
            }
            // POSIX fd was recycled for a different inode: drop stale registration first.
            handle_cache_.erase(it);
        }

        if (handle_cache_.size() >= kMaxCachedHandles) {
            int victim_fd = -1;
            uint64_t oldest_use = ~0ULL;
            for (std::unordered_map<int, std::shared_ptr<CuFileHandleGuard> >::iterator cit =
                     handle_cache_.begin();
                 cit != handle_cache_.end(); ++cit) {
                if (cit->second->last_use < oldest_use) {
                    oldest_use = cit->second->last_use;
                    victim_fd = cit->first;
                }
            }
            if (victim_fd >= 0) {
                handle_cache_.erase(victim_fd);
            }
        }

        TenzzaCuFileDescr descr;
        std::memset(&descr, 0, sizeof(descr));
        descr.type = 1; // CU_FILE_HANDLE_TYPE_OPAQUE_FD
        descr.handle.fd = fd;

        TenzzaCuFileHandle cf_handle = nullptr;
        const TenzzaCuFileError reg_err = rt_->handle_register(&cf_handle, &descr);
        if (reg_err.err != 0 || cf_handle == nullptr) {
            if (error_out) {
                *error_out = "cuFileHandleRegister failed";
            }
            return std::shared_ptr<CuFileHandleGuard>();
        }

        std::shared_ptr<CuFileHandleGuard> guard(
            new CuFileHandleGuard(rt_, cf_handle, st.st_dev, st.st_ino, ++lru_clock_));
        handle_cache_[fd] = guard;
        return guard;
    }

    bool ReadSliceWithHandle(const BatchSlice &slice, std::string *error_out) {
        uint64_t done = 0ULL;
        while (done < slice.length) {
            const uint64_t rem = slice.length - done;
            const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, kMaxSingleReadBytes));
            const ssize_t n = rt_->file_read(
                slice.handle->handle, slice.dst_base, want,
                static_cast<off_t>(slice.file_offset + done),
                static_cast<off_t>(slice.dst_offset + done));
            if (n < 0) {
                if (error_out) {
                    *error_out = "cuFileRead failed";
                }
                return false;
            }
            if (n == 0) {
                if (error_out) {
                    *error_out = "cuFileRead reached unexpected EOF";
                }
                return false;
            }
            done += static_cast<uint64_t>(n);
        }
        return true;
    }

    bool ReadDeviceBatch(const std::vector<IoReadRequest> &dev_reqs, std::string *error_out) {
        std::vector<BatchSlice> slices;
        slices.reserve(dev_reqs.size());
        for (size_t i = 0; i < dev_reqs.size(); ++i) {
            const IoReadRequest &req = dev_reqs[i];
            std::shared_ptr<CuFileHandleGuard> h = AcquireCachedHandle(req.fd, error_out);
            if (!h) {
                return false;
            }
            uint64_t off = 0ULL;
            while (off < req.byte_length) {
                const uint64_t len =
                    std::min<uint64_t>(req.byte_length - off, kMaxSingleReadBytes);
                BatchSlice s;
                s.handle = h;
                s.dst_base = req.dst_buffer;
                s.file_offset = req.file_offset + off;
                s.dst_offset = off;
                s.length = len;
                slices.push_back(s);
                off += len;
            }
        }

        if (!rt_->has_batch_io || slices.size() <= 1u) {
            for (size_t i = 0; i < slices.size(); ++i) {
                if (!ReadSliceWithHandle(slices[i], error_out)) {
                    return false;
                }
            }
            return true;
        }

        const size_t max_chunk = std::max<size_t>(1u, static_cast<size_t>(rt_->max_batch_io_size));
        for (size_t base = 0u; base < slices.size(); base += max_chunk) {
            const size_t nr = std::min<size_t>(max_chunk, slices.size() - base);
            if (nr <= 1u) {
                if (!ReadSliceWithHandle(slices[base], error_out)) {
                    return false;
                }
                continue;
            }

            TenzzaCuFileBatchHandle batch_handle = nullptr;
            const TenzzaCuFileError setup_err =
                rt_->batch_setup(&batch_handle, static_cast<unsigned>(nr));
            if (setup_err.err != 0 || batch_handle == nullptr) {
                // Clean fallback to cached-handle cuFileRead for remaining slices.
                for (size_t j = base; j < slices.size(); ++j) {
                    if (!ReadSliceWithHandle(slices[j], error_out)) {
                        return false;
                    }
                }
                return true;
            }

            struct BatchGuard {
                FnCuFileBatchIODestroy destroy_fn;
                TenzzaCuFileBatchHandle handle;
                ~BatchGuard() {
                    if (destroy_fn && handle) {
                        destroy_fn(handle);
                    }
                }
            } batch_guard = {rt_->batch_destroy, batch_handle};

            std::vector<TenzzaCuFileIOParams> params(nr);
            for (size_t k = 0; k < nr; ++k) {
                const BatchSlice &s = slices[base + k];
                std::memset(&params[k], 0, sizeof(params[k]));
                params[k].mode = kCuFileBatchMode;
                params[k].u.batch.devPtr_base = s.dst_base;
                params[k].u.batch.file_offset = static_cast<off_t>(s.file_offset);
                params[k].u.batch.devPtr_offset = static_cast<off_t>(s.dst_offset);
                params[k].u.batch.size = static_cast<size_t>(s.length);
                params[k].fh = s.handle->handle;
                params[k].opcode = kCuFileOpcodeRead;
                params[k].cookie = reinterpret_cast<void *>(static_cast<uintptr_t>(k));
            }

            const TenzzaCuFileError sub_err =
                rt_->batch_submit(batch_handle, static_cast<unsigned>(nr), params.data(), 0u);
            if (sub_err.err != 0) {
                for (size_t j = base; j < slices.size(); ++j) {
                    if (!ReadSliceWithHandle(slices[j], error_out)) {
                        return false;
                    }
                }
                return true;
            }

            std::vector<TenzzaCuFileIOEvents> events(nr);
            std::vector<BatchSlice> partial_tails;
            size_t completed = 0u;
            while (completed < nr) {
                unsigned want_nr = static_cast<unsigned>(nr - completed);
                const TenzzaCuFileError st_err =
                    rt_->batch_get_status(batch_handle, 1u, &want_nr, events.data(), nullptr);
                if (st_err.err != 0) {
                    if (error_out) {
                        *error_out = "cuFileBatchIOGetStatus failed";
                    }
                    return false;
                }
                for (unsigned e = 0u; e < want_nr; ++e) {
                    const TenzzaCuFileIOEvents &ev = events[e];
                    const size_t k = static_cast<size_t>(reinterpret_cast<uintptr_t>(ev.cookie));
                    if (k >= nr) {
                        if (error_out) {
                            *error_out = "cuFileBatchIOGetStatus returned invalid cookie";
                        }
                        return false;
                    }
                    const ssize_t got = static_cast<ssize_t>(ev.ret);
                    if (ev.status != kCuFileStatusComplete || got < 0) {
                        if (error_out) {
                            *error_out = "cuFileBatchIOSubmit read failed";
                        }
                        return false;
                    }
                    if (got == 0) {
                        if (error_out) {
                            *error_out = "cuFileBatchIOSubmit reached unexpected EOF";
                        }
                        return false;
                    }
                    const BatchSlice &orig = slices[base + k];
                    const uint64_t got_u64 = static_cast<uint64_t>(got);
                    if (got_u64 > orig.length) {
                        if (error_out) {
                            *error_out = "cuFileBatchIOSubmit returned more bytes than requested";
                        }
                        return false;
                    }
                    if (got_u64 < orig.length) {
                        BatchSlice tail = orig;
                        tail.file_offset += got_u64;
                        tail.dst_offset += got_u64;
                        tail.length -= got_u64;
                        partial_tails.push_back(tail);
                    }
                }
                completed += static_cast<size_t>(want_nr);
            }

            for (size_t p = 0; p < partial_tails.size(); ++p) {
                if (!ReadSliceWithHandle(partial_tails[p], error_out)) {
                    return false;
                }
            }
        }
        return true;
    }

    const CuFileDynamicRuntime *rt_;
    std::shared_ptr<AsyncIoTransport> host_fallback_;
    std::mutex handle_mu_;
    std::unordered_map<int, std::shared_ptr<CuFileHandleGuard> > handle_cache_;
    uint64_t lru_clock_;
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
