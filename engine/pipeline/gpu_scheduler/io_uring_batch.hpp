// SPDX-License-Identifier: Apache-2.0
// Internal Async Batched io_uring Engine & Unified Physical-Span Coalescer
// for the TenzzaDB GPU-Based Scheduler Host I/O Proxy.
// Preserves 4 KiB-aligned O_DIRECT offsets/lengths/buffers with transparent per-span
// EINVAL buffered fallback and exact pread fallback when io_uring is unavailable.
#pragma once

#include "pipeline/gpu_scheduler/ring_protocol.hpp"
#include "pipeline/gpu_scheduler/subpage_decode.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "tenzza_storage_api.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define TENZZA_GPUSCHED_HAS_IO_URING 1
#endif
#endif

namespace tenzza::pipeline::gpu_sched {

inline constexpr uint64_t kIoAlign4K = 4096ULL;

inline uint64_t IoAlignDown4K(uint64_t v) noexcept {
    return v & ~(kIoAlign4K - 1ULL);
}

inline uint64_t IoAlignUp4K(uint64_t v) noexcept {
    return (v + (kIoAlign4K - 1ULL)) & ~(kIoAlign4K - 1ULL);
}

inline bool IsValidIoRange(uint64_t file_off, uint64_t byte_len) noexcept {
    constexpr uint64_t kMaxIoOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (byte_len > kMaxIoOff || file_off > kMaxIoOff - byte_len) return false;
    if (file_off + byte_len > kMaxIoOff - (kIoAlign4K - 1ULL)) return false;
    return true;
}

// Reusable 4 KiB-aligned host scratch buffer for O_DIRECT physical reads and spill bounce.
struct AlignedIoScratch {
    uint8_t *ptr = nullptr;
    size_t cap = 0u;

    bool Ensure(size_t need) noexcept {
        const size_t aligned_need =
            static_cast<size_t>(IoAlignUp4K(std::max<size_t>(need, 8192u)));
        if (ptr != nullptr && cap >= aligned_need) return true;
        void *new_ptr = nullptr;
        if (::posix_memalign(&new_ptr, static_cast<size_t>(kIoAlign4K), aligned_need) != 0 ||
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

struct PhysicalReadReq {
    int fd = -1;
    uint64_t offset = 0ULL;     // 4 KiB-aligned file offset
    uint32_t length = 0u;       // 4 KiB-aligned read length (<= 0x7FFFF000u)
    uint32_t min_bytes = 0u;    // Minimum bytes required (max_raw_end - aligned_off)
    uint8_t *buf = nullptr;     // 4 KiB-aligned destination buffer
    ssize_t bytes_read = 0;     // Output bytes read
    int err_code = 0;           // 0 on success, positive POSIX errno on failure
};

struct PhysicalWriteReq {
    int fd = -1;
    uint64_t offset = 0ULL;     // 4 KiB-aligned file offset when O_DIRECT
    uint32_t length = 0u;       // Write length (<= 0x7FFFF000u)
    const uint8_t *buf = nullptr;
    ssize_t bytes_written = 0;
    int err_code = 0;
};

struct LogicalSpanReq {
    int fd = -1;
    uint64_t file_offset = 0ULL;
    uint64_t byte_length = 0ULL;
    uint32_t sqe_idx = 0xFFFFFFFFu;
    uint8_t is_subpage_data = 0u;
};

struct MergedPhysicalSpan {
    int fd = -1;
    uint64_t aligned_off = 0ULL;
    uint64_t aligned_end = 0ULL;
    uint64_t max_raw_end = 0ULL;
    uint64_t buf_off = 0ULL;
    int err_code = 0;
};

struct ResolvedSpanLoc {
    uint32_t merged_idx = 0u;
    uint64_t offset_in_merged = 0ULL;
};

// Raw Linux io_uring async batch reader (zero liburing dependency).
struct IoUringBatchEngine {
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
    uint32_t cq_entries = 0u;

    bool Init(uint32_t depth) {
        Close();
        struct io_uring_params p{};
        uint32_t try_depth = std::max<uint32_t>(16u, depth);
        while (try_depth >= 16u) {
            std::memset(&p, 0, sizeof(p));
            ring_fd = static_cast<int>(::syscall(SYS_io_uring_setup, try_depth, &p));
            if (ring_fd >= 0 && p.sq_entries > 0u) break;
            ring_fd = -1;
            if (try_depth <= 16u) return false;
            try_depth /= 2u;
        }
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
        cq_entries = (p.cq_entries > 0u) ? p.cq_entries : p.sq_entries;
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
        cq_entries = 0u;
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
                const int e = errno;
                if (e == EINTR || e == EAGAIN) continue;
                Close();
                return e;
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

    // Submits and reaps up to sq_entries/cq_entries concurrent IORING_OP_READ ops in flight.
    // Retries short reads and EINTR/EAGAIN automatically; stops enqueueing immediately on
    // abort/cancel or fatal io_uring_enter error while safely reaping kernel-owned in-flight ops.
    template <typename ShouldAbortFn>
    void ReadBatch(std::vector<PhysicalReadReq> &reqs, ShouldAbortFn &&should_abort) {
        const size_t n = reqs.size();
        if (n == 0u) return;
        if (!Ready()) {
            for (auto &r : reqs) r.err_code = ENOSYS;
            return;
        }

        const uint32_t max_in_flight =
            std::max<uint32_t>(1u, std::min<uint32_t>(sq_entries, cq_entries));
        std::vector<uint32_t> filled(n, 0u);
        std::vector<size_t> pending;
        pending.reserve(n);

        for (size_t i = 0u; i < n; ++i) {
            reqs[i].bytes_read = 0;
            reqs[i].err_code = 0;
            if (reqs[i].fd < 0) {
                reqs[i].err_code = EBADF;
                continue;
            }
            if (reqs[i].min_bytes == 0u || reqs[i].length == 0u) {
                continue;
            }
            if (reqs[i].buf == nullptr) {
                reqs[i].err_code = EINVAL;
                continue;
            }
            pending.push_back(i);
        }

        size_t pend_cursor = 0u;
        uint32_t kernel_inflight = 0u;
        uint32_t unsubmitted = 0u;
        bool fatal_err = false;
        int fatal_errno = 0;
        bool aborted = false;
        const uint32_t smask = *sq_mask;
        const uint32_t cmask = *cq_mask;
        uint32_t local_sq_tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);

        auto fail_remaining = [&](int err) {
            while (pend_cursor < pending.size()) {
                auto &r = reqs[pending[pend_cursor++]];
                if (r.err_code == 0) r.err_code = err;
            }
            for (size_t i = 0u; i < n; ++i) {
                if (reqs[i].err_code == 0 && filled[i] < reqs[i].min_bytes &&
                    reqs[i].min_bytes > 0u) {
                    reqs[i].err_code = err;
                }
            }
        };

        auto drain_cqes = [&]() {
            uint32_t h = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            const uint32_t t = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            while (h != t) {
                const struct io_uring_cqe &cqe = cqes[h & cmask];
                const size_t idx = static_cast<size_t>(cqe.user_data);
                const int32_t res = cqe.res;
                ++h;
                if (kernel_inflight > 0u) --kernel_inflight;
                if (idx >= n) continue;
                auto &req = reqs[idx];
                if (res > 0) {
                    const uint32_t got = static_cast<uint32_t>(res);
                    filled[idx] += got;
                    req.bytes_read = static_cast<ssize_t>(filled[idx]);
                    if (filled[idx] >= req.min_bytes) {
                        if (!fatal_err && !aborted) req.err_code = 0;
                    } else if (fatal_err || aborted) {
                        if (req.err_code == 0) req.err_code = fatal_err ? fatal_errno : ECANCELED;
                    } else if (filled[idx] < req.length) {
                        pending.push_back(idx);
                    } else {
                        req.err_code = EIO;
                    }
                } else if (res == 0) {
                    if (filled[idx] >= req.min_bytes) {
                        if (!fatal_err && !aborted) req.err_code = 0;
                    } else if (req.err_code == 0) {
                        req.err_code = fatal_err ? fatal_errno : (aborted ? ECANCELED : EIO);
                    }
                } else {
                    const int err = -res;
                    if (!fatal_err && !aborted && (err == EINTR || err == EAGAIN)) {
                        pending.push_back(idx);
                    } else if (req.err_code == 0) {
                        req.err_code = fatal_err ? fatal_errno : (aborted ? ECANCELED : err);
                    }
                }
            }
            __atomic_store_n(cq_head, h, __ATOMIC_RELEASE);
        };

        while (pend_cursor < pending.size() || unsubmitted > 0u || kernel_inflight > 0u) {
            if (!aborted && !fatal_err && should_abort()) {
                aborted = true;
                fail_remaining(ECANCELED);
            }

            if (!aborted && !fatal_err) {
                const uint32_t sq_h = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                uint32_t added = 0u;
                while (pend_cursor < pending.size() &&
                       (kernel_inflight + unsubmitted) < max_in_flight &&
                       (local_sq_tail - sq_h) < sq_entries) {
                    const size_t idx = pending[pend_cursor++];
                    const auto &req = reqs[idx];
                    const uint32_t done = filled[idx];
                    const uint32_t rem = req.length - done;
                    const uint32_t slot = local_sq_tail & smask;
                    struct io_uring_sqe &sqe = sqes[slot];
                    std::memset(&sqe, 0, sizeof(sqe));
                    sqe.opcode = IORING_OP_READ;
                    sqe.fd = req.fd;
                    sqe.off = req.offset + done;
                    sqe.addr = reinterpret_cast<uint64_t>(req.buf + done);
                    sqe.len = rem;
                    sqe.user_data = static_cast<uint64_t>(idx);
                    sq_array[slot] = slot;
                    ++local_sq_tail;
                    ++added;
                    ++unsubmitted;
                }
                if (added > 0u) {
                    __atomic_store_n(sq_tail, local_sq_tail, __ATOMIC_RELEASE);
                }
            }

            if (unsubmitted == 0u && kernel_inflight == 0u) break;

            const uint32_t avail_cq =
                __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE) -
                __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            if (avail_cq > 0u && unsubmitted == 0u) {
                drain_cqes();
                continue;
            }

            const uint32_t total_active = kernel_inflight + unsubmitted;
            const uint32_t want_complete =
                (!aborted && pend_cursor < pending.size())
                    ? std::min<uint32_t>(total_active, std::max<uint32_t>(1u, max_in_flight / 4u))
                    : total_active;
            const uint32_t enter_min = (avail_cq >= want_complete) ? 0u : want_complete;
            const uint32_t enter_flags = (enter_min > 0u) ? IORING_ENTER_GETEVENTS : 0u;

            const long rc = ::syscall(SYS_io_uring_enter, ring_fd, unsubmitted, enter_min,
                                      enter_flags, nullptr, 0);
            if (rc < 0) {
                const int err = errno;
                if (err == EINTR || err == EAGAIN || err == EBUSY) {
                    drain_cqes();
                    continue;
                }
                // Fatal io_uring_enter error: never re-enter kernel or re-enqueue; poll any
                // already-in-flight CQEs up to a bounded timeout so kernel DMA finishes before
                // scratch reuse, then Close() the desynchronized ring for clean pread fallback.
                fatal_err = true;
                fatal_errno = err;
                fail_remaining(err);
                unsubmitted = 0u;
                const auto drain_t0 = std::chrono::steady_clock::now();
                while (kernel_inflight > 0u) {
                    drain_cqes();
                    if (kernel_inflight == 0u) break;
                    if (std::chrono::steady_clock::now() - drain_t0 >
                        std::chrono::milliseconds(500)) {
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                Close();
                break;
            }
            const uint32_t consumed = std::min<uint32_t>(unsubmitted, static_cast<uint32_t>(rc));
            unsubmitted -= consumed;
            kernel_inflight += consumed;
            drain_cqes();
        }
    }

    // Submits and reaps up to sq_entries/cq_entries concurrent IORING_OP_WRITE ops in flight.
    // Retries short writes and EINTR/EAGAIN automatically; stops immediately on abort/fatal error.
    template <typename ShouldAbortFn>
    void WriteBatch(std::vector<PhysicalWriteReq> &reqs, ShouldAbortFn &&should_abort) {
        const size_t n = reqs.size();
        if (n == 0u) return;
        if (!Ready()) {
            for (auto &r : reqs) r.err_code = ENOSYS;
            return;
        }

        const uint32_t max_in_flight =
            std::max<uint32_t>(1u, std::min<uint32_t>(sq_entries, cq_entries));
        std::vector<uint32_t> written(n, 0u);
        std::vector<size_t> pending;
        pending.reserve(n);

        for (size_t i = 0u; i < n; ++i) {
            reqs[i].bytes_written = 0;
            reqs[i].err_code = 0;
            if (reqs[i].fd < 0) {
                reqs[i].err_code = EBADF;
                continue;
            }
            if (reqs[i].length == 0u) continue;
            if (reqs[i].buf == nullptr) {
                reqs[i].err_code = EINVAL;
                continue;
            }
            pending.push_back(i);
        }

        size_t pend_cursor = 0u;
        uint32_t kernel_inflight = 0u;
        uint32_t unsubmitted = 0u;
        bool fatal_err = false;
        int fatal_errno = 0;
        bool aborted = false;
        const uint32_t smask = *sq_mask;
        const uint32_t cmask = *cq_mask;
        uint32_t local_sq_tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);

        auto fail_remaining = [&](int err) {
            while (pend_cursor < pending.size()) {
                auto &r = reqs[pending[pend_cursor++]];
                if (r.err_code == 0) r.err_code = err;
            }
            for (size_t i = 0u; i < n; ++i) {
                if (reqs[i].err_code == 0 && written[i] < reqs[i].length) {
                    reqs[i].err_code = err;
                }
            }
        };

        auto drain_cqes = [&]() {
            uint32_t h = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            const uint32_t t = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            while (h != t) {
                const struct io_uring_cqe &cqe = cqes[h & cmask];
                const size_t idx = static_cast<size_t>(cqe.user_data);
                const int32_t res = cqe.res;
                ++h;
                if (kernel_inflight > 0u) --kernel_inflight;
                if (idx >= n) continue;
                auto &req = reqs[idx];
                if (res > 0) {
                    written[idx] += static_cast<uint32_t>(res);
                    req.bytes_written = static_cast<ssize_t>(written[idx]);
                    if (written[idx] >= req.length) {
                        if (!fatal_err && !aborted) req.err_code = 0;
                    } else if (fatal_err || aborted) {
                        if (req.err_code == 0) req.err_code = fatal_err ? fatal_errno : ECANCELED;
                    } else {
                        pending.push_back(idx);
                    }
                } else if (res == 0) {
                    if (req.err_code == 0) req.err_code = ENOSPC;
                } else {
                    const int err = -res;
                    if (!fatal_err && !aborted && (err == EINTR || err == EAGAIN)) {
                        pending.push_back(idx);
                    } else if (req.err_code == 0) {
                        req.err_code = fatal_err ? fatal_errno : (aborted ? ECANCELED : err);
                    }
                }
            }
            __atomic_store_n(cq_head, h, __ATOMIC_RELEASE);
        };

        while (pend_cursor < pending.size() || unsubmitted > 0u || kernel_inflight > 0u) {
            if (!aborted && !fatal_err && should_abort()) {
                aborted = true;
                fail_remaining(ECANCELED);
            }

            if (!aborted && !fatal_err) {
                const uint32_t sq_h = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                uint32_t added = 0u;
                while (pend_cursor < pending.size() &&
                       (kernel_inflight + unsubmitted) < max_in_flight &&
                       (local_sq_tail - sq_h) < sq_entries) {
                    const size_t idx = pending[pend_cursor++];
                    const auto &req = reqs[idx];
                    const uint32_t done = written[idx];
                    const uint32_t rem = req.length - done;
                    const uint32_t slot = local_sq_tail & smask;
                    struct io_uring_sqe &sqe = sqes[slot];
                    std::memset(&sqe, 0, sizeof(sqe));
                    sqe.opcode = IORING_OP_WRITE;
                    sqe.fd = req.fd;
                    sqe.off = req.offset + done;
                    sqe.addr = reinterpret_cast<uint64_t>(req.buf + done);
                    sqe.len = rem;
                    sqe.user_data = static_cast<uint64_t>(idx);
                    sq_array[slot] = slot;
                    ++local_sq_tail;
                    ++added;
                    ++unsubmitted;
                }
                if (added > 0u) {
                    __atomic_store_n(sq_tail, local_sq_tail, __ATOMIC_RELEASE);
                }
            }

            if (unsubmitted == 0u && kernel_inflight == 0u) break;

            const uint32_t avail_cq =
                __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE) -
                __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            if (avail_cq > 0u && unsubmitted == 0u) {
                drain_cqes();
                continue;
            }

            const uint32_t total_active = kernel_inflight + unsubmitted;
            const uint32_t want_complete =
                (!aborted && pend_cursor < pending.size())
                    ? std::min<uint32_t>(total_active, std::max<uint32_t>(1u, max_in_flight / 4u))
                    : total_active;
            const uint32_t enter_min = (avail_cq >= want_complete) ? 0u : want_complete;
            const uint32_t enter_flags = (enter_min > 0u) ? IORING_ENTER_GETEVENTS : 0u;

            const long rc = ::syscall(SYS_io_uring_enter, ring_fd, unsubmitted, enter_min,
                                      enter_flags, nullptr, 0);
            if (rc < 0) {
                const int err = errno;
                if (err == EINTR || err == EAGAIN || err == EBUSY) {
                    drain_cqes();
                    continue;
                }
                fatal_err = true;
                fatal_errno = err;
                fail_remaining(err);
                unsubmitted = 0u;
                const auto drain_t0 = std::chrono::steady_clock::now();
                while (kernel_inflight > 0u) {
                    drain_cqes();
                    if (kernel_inflight == 0u) break;
                    if (std::chrono::steady_clock::now() - drain_t0 >
                        std::chrono::milliseconds(500)) {
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                Close();
                break;
            }
            const uint32_t consumed = std::min<uint32_t>(unsubmitted, static_cast<uint32_t>(rc));
            unsubmitted -= consumed;
            kernel_inflight += consumed;
            drain_cqes();
        }
    }
#else
    bool Init(uint32_t) { return false; }
    void Close() {}
    bool Ready() const noexcept { return false; }
    int ReadSync(int, void *, uint32_t, uint64_t, ssize_t &) { return ENOSYS; }
    template <typename ShouldAbortFn>
    void ReadBatch(std::vector<PhysicalReadReq> &reqs, ShouldAbortFn &&) {
        for (auto &r : reqs) r.err_code = ENOSYS;
    }
    template <typename ShouldAbortFn>
    void WriteBatch(std::vector<PhysicalWriteReq> &reqs, ShouldAbortFn &&) {
        for (auto &r : reqs) r.err_code = ENOSYS;
    }
#endif
};

inline int FallbackPwriteReq(PhysicalWriteReq &req) {
    if (req.fd < 0) return EBADF;
    if (req.length == 0u) return 0;
    uint32_t written = 0u;
    while (written < req.length) {
        ssize_t n = 0;
        do {
            n = ::pwrite(req.fd, req.buf + written, static_cast<size_t>(req.length - written),
                         static_cast<off_t>(req.offset + written));
        } while (n < 0 && errno == EINTR);
        if (n < 0) return errno;
        if (n == 0) return ENOSPC;
        written += static_cast<uint32_t>(n);
    }
    req.bytes_written = static_cast<ssize_t>(written);
    return 0;
}

// Executes a single physical read via pread (with EINVAL O_DIRECT -> buffered fd retry).
template <typename GetBufferedFdFn>
inline int FallbackPreadReq(PhysicalReadReq &req, GetBufferedFdFn &&get_buffered_fd) {
    if (req.fd < 0) return EBADF;
    if (req.min_bytes == 0u || req.length == 0u) return 0;

    auto pread_loop = [](int target_fd, uint8_t *buf, uint64_t off, uint32_t len,
                         uint32_t min_need, ssize_t &got_total) -> int {
        uint32_t filled = 0u;
        while (filled < min_need) {
            ssize_t n = 0;
            do {
                n = ::pread(target_fd, buf + filled, static_cast<size_t>(len - filled),
                            static_cast<off_t>(off + filled));
            } while (n < 0 && errno == EINTR);
            if (n < 0) return errno;
            if (n == 0) return EIO;
            filled += static_cast<uint32_t>(n);
        }
        got_total = static_cast<ssize_t>(filled);
        return 0;
    };

    int rc = pread_loop(req.fd, req.buf, req.offset, req.length, req.min_bytes, req.bytes_read);
    if (rc == EINVAL) {
        const int bfd = get_buffered_fd(req.fd);
        if (bfd >= 0) {
            rc = pread_loop(bfd, req.buf, req.offset, req.min_bytes, req.min_bytes, req.bytes_read);
        }
    }
    return rc;
}

// Sorts, coalesces (respecting kCoalesceMaxGapBytes / kCoalesceMaxSpanBytes and O_DIRECT 4 KiB
// alignment), allocates via `ensure_buf(total_bytes) -> 4K-aligned ptr`, and executes all merged
// spans in ONE batched io_uring pass (zero host bounce when backed by pinned host memory).
template <typename EnsureBufFn, typename GetBufferedFdFn, typename ShouldAbortFn>
inline bool PlanAndExecutePhysicalSpansInto(const std::vector<LogicalSpanReq> &logical_spans,
                                            bool enable_coalescing,
                                            EnsureBufFn &&ensure_buf,
                                            IoUringBatchEngine *uring,
                                            GetBufferedFdFn &&get_buffered_fd,
                                            ShouldAbortFn &&should_abort,
                                            std::vector<ResolvedSpanLoc> &resolved_out,
                                            std::vector<MergedPhysicalSpan> &merged_out,
                                            uint64_t &coalesced_ios_out,
                                            int &first_err_out) {
    resolved_out.assign(logical_spans.size(), ResolvedSpanLoc{});
    merged_out.clear();
    coalesced_ios_out = 0ULL;
    first_err_out = 0;
    if (logical_spans.empty()) return true;
    if (should_abort()) {
        first_err_out = ECANCELED;
        return false;
    }

    std::vector<size_t> order;
    order.reserve(logical_spans.size());
    for (size_t i = 0u; i < logical_spans.size(); ++i) {
        if (logical_spans[i].fd < 0) {
            first_err_out = EBADF;
            return false;
        }
        if (logical_spans[i].byte_length == 0ULL) continue;
        if (!IsValidIoRange(logical_spans[i].file_offset, logical_spans[i].byte_length)) {
            first_err_out = EINVAL;
            return false;
        }
        order.push_back(i);
    }
    if (order.empty()) return true;

    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const auto &sa = logical_spans[a];
        const auto &sb = logical_spans[b];
        if (sa.fd != sb.fd) return sa.fd < sb.fd;
        if (sa.file_offset != sb.file_offset) return sa.file_offset < sb.file_offset;
        return sa.byte_length < sb.byte_length;
    });

    merged_out.reserve(order.size());
    std::vector<std::pair<uint32_t, uint32_t>> subpage_sqe_pairs;
    subpage_sqe_pairs.reserve(order.size());

    for (size_t idx : order) {
        const auto &s = logical_spans[idx];
        const uint64_t a_off = IoAlignDown4K(s.file_offset);
        const uint64_t raw_end = s.file_offset + s.byte_length;
        const uint64_t a_end = IoAlignUp4K(raw_end);

        bool merged = false;
        if (enable_coalescing && !merged_out.empty()) {
            auto &cur = merged_out.back();
            if (cur.fd == s.fd &&
                (a_off <= cur.aligned_end || (a_off - cur.aligned_end) <= kCoalesceMaxGapBytes)) {
                const uint64_t next_a_end = std::max(cur.aligned_end, a_end);
                if (next_a_end - cur.aligned_off <= kCoalesceMaxSpanBytes) {
                    cur.aligned_end = next_a_end;
                    cur.max_raw_end = std::max(cur.max_raw_end, raw_end);
                    merged = true;
                }
            }
        }
        if (!merged) {
            merged_out.push_back(MergedPhysicalSpan{s.fd, a_off, a_end, raw_end, 0ULL, 0});
        }
        const uint32_t midx = static_cast<uint32_t>(merged_out.size() - 1u);
        resolved_out[idx] = ResolvedSpanLoc{midx, s.file_offset - merged_out[midx].aligned_off};
        if (s.is_subpage_data != 0u && s.sqe_idx != 0xFFFFFFFFu) {
            subpage_sqe_pairs.emplace_back(midx, s.sqe_idx);
        }
    }

    if (enable_coalescing && subpage_sqe_pairs.size() >= 2u) {
        std::sort(subpage_sqe_pairs.begin(), subpage_sqe_pairs.end());
        subpage_sqe_pairs.erase(std::unique(subpage_sqe_pairs.begin(), subpage_sqe_pairs.end()),
                                subpage_sqe_pairs.end());
        size_t i = 0u;
        while (i < subpage_sqe_pairs.size()) {
            size_t j = i + 1u;
            while (j < subpage_sqe_pairs.size() &&
                   subpage_sqe_pairs[j].first == subpage_sqe_pairs[i].first) {
                ++j;
            }
            if (j - i >= 2u) {
                coalesced_ios_out += static_cast<uint64_t>((j - i) - 1u);
            }
            i = j;
        }
    }

    uint64_t total_buf_bytes = 0ULL;
    const uint64_t max_size_t = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    for (auto &m : merged_out) {
        m.buf_off = total_buf_bytes;
        const uint64_t span_len = m.aligned_end - m.aligned_off;
        if (span_len > 0x7FFFF000ULL || total_buf_bytes > max_size_t - span_len) {
            first_err_out = ENOBUFS;
            return false;
        }
        total_buf_bytes += span_len;
    }
    uint8_t *dst_base = ensure_buf(static_cast<size_t>(total_buf_bytes));
    if (dst_base == nullptr) {
        first_err_out = ENOMEM;
        return false;
    }

    std::vector<PhysicalReadReq> reqs(merged_out.size());
    for (size_t i = 0u; i < merged_out.size(); ++i) {
        const auto &m = merged_out[i];
        reqs[i].fd = m.fd;
        reqs[i].offset = m.aligned_off;
        reqs[i].length = static_cast<uint32_t>(m.aligned_end - m.aligned_off);
        reqs[i].min_bytes = static_cast<uint32_t>(m.max_raw_end - m.aligned_off);
        reqs[i].buf = dst_base + m.buf_off;
    }

    if (uring != nullptr && uring->Ready()) {
        uring->ReadBatch(reqs, should_abort);
        for (size_t i = 0u; i < reqs.size(); ++i) {
            if (should_abort()) {
                if (reqs[i].err_code == 0) reqs[i].err_code = ECANCELED;
                first_err_out = ECANCELED;
                return false;
            }
            if (reqs[i].err_code == EINVAL) {
                const int bfd = get_buffered_fd(reqs[i].fd);
                if (bfd >= 0) {
                    PhysicalReadReq breq = reqs[i];
                    breq.fd = bfd;
                    breq.length = breq.min_bytes;
                    reqs[i].err_code = FallbackPreadReq(breq, [&](int) { return -1; });
                    reqs[i].bytes_read = breq.bytes_read;
                }
            }
        }
    } else {
        for (size_t i = 0u; i < reqs.size(); ++i) {
            if (should_abort()) {
                reqs[i].err_code = ECANCELED;
                first_err_out = ECANCELED;
                return false;
            }
            reqs[i].err_code = FallbackPreadReq(reqs[i], get_buffered_fd);
        }
    }

    for (size_t i = 0u; i < reqs.size(); ++i) {
        merged_out[i].err_code = reqs[i].err_code;
        if (reqs[i].err_code != 0 && first_err_out == 0) {
            first_err_out = reqs[i].err_code;
        }
    }
    return first_err_out == 0;
}

template <typename GetBufferedFdFn, typename ShouldAbortFn>
inline bool PlanAndExecutePhysicalSpans(const std::vector<LogicalSpanReq> &logical_spans,
                                        bool enable_coalescing,
                                        AlignedIoScratch &scratch,
                                        IoUringBatchEngine *uring,
                                        GetBufferedFdFn &&get_buffered_fd,
                                        ShouldAbortFn &&should_abort,
                                        std::vector<ResolvedSpanLoc> &resolved_out,
                                        std::vector<MergedPhysicalSpan> &merged_out,
                                        uint64_t &coalesced_ios_out,
                                        int &first_err_out) {
    return PlanAndExecutePhysicalSpansInto(
        logical_spans, enable_coalescing,
        [&scratch](size_t need) -> uint8_t * { return scratch.Ensure(need) ? scratch.ptr : nullptr; },
        uring, std::forward<GetBufferedFdFn>(get_buffered_fd),
        std::forward<ShouldAbortFn>(should_abort), resolved_out, merged_out, coalesced_ios_out,
        first_err_out);
}

// ============================================================================
// Optional Host libzstd Dynamic Loader & Outer Block Decompression Helpers
// ============================================================================

struct DynZstdApi {
    using DecompressFn = size_t (*)(void *, size_t, const void *, size_t);
    using IsErrorFn = unsigned (*)(size_t);
    DecompressFn decompress = nullptr;
    IsErrorFn is_error = nullptr;
};

inline const DynZstdApi &GetDynZstdApi() noexcept {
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

inline bool DecompressOuterBlock(uint8_t codec, const uint8_t *src, uint32_t src_bytes,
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
        TenzzaCodecPageDesc pdesc{};
        pdesc.compressed_bytes = src_bytes;
        pdesc.expected_uncompressed_bytes = expected_dst_bytes;
        pdesc.codec = TENZZA_CODEC_ZSTD;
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

inline bool DecompressOuterFrameToVec(uint8_t outer_codec, const uint8_t *raw_src,
                                      uint32_t raw_bytes, uint32_t expected_uncomp,
                                      hipStream_t s_dma, std::vector<uint8_t> &out, int &err_out) {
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
// Fast Self-Contained CPU LZ4 Raw Block Compressor (Spill Slab Compression)
// 100% compatible with tenzza_cpu_block_decompress(TENZZA_CODEC_LZ4_RAW).
// Zero heap allocations, zero DT_NEEDED, early exit when incompressible.
// ============================================================================

inline bool FastLz4CompressBlock(const uint8_t *src, uint32_t src_len, uint8_t *dst,
                                 uint32_t max_out, uint32_t &out_len) noexcept {
    out_len = 0u;
    if (src_len == 0u) return true;
    if (src == nullptr || dst == nullptr || max_out == 0u) return false;

    constexpr uint32_t kHashBits = 12u;
    constexpr uint32_t kHashSize = 1u << kHashBits;
    constexpr uint32_t kMinMatch = 4u;
    constexpr uint32_t kLastLiterals = 5u;
    constexpr uint32_t kMfLimit = 12u;
    constexpr uint32_t kMaxDist = 65535u;

    auto read_u32 = [](const uint8_t *p) noexcept -> uint32_t {
        uint32_t v = 0u;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    auto hash4 = [](uint32_t v) noexcept -> uint32_t {
        return (v * 2654435761u) >> (32u - kHashBits);
    };

    uint32_t ht[kHashSize];
    std::memset(ht, 0xFF, sizeof(ht));

    uint32_t op = 0u;
    uint32_t anchor = 0u;

    if (src_len >= kMfLimit) {
        const uint32_t mflimit = src_len - kMfLimit;
        const uint32_t matchlimit = src_len - kLastLiterals;
        ht[hash4(read_u32(src))] = 0u;
        uint32_t ip = 1u;

        while (ip <= mflimit) {
            uint32_t search_nb = 1u << 6u;
            uint32_t match_pos = 0xFFFFFFFFu;

            while (ip <= mflimit) {
                const uint32_t v = read_u32(src + ip);
                const uint32_t h = hash4(v);
                const uint32_t cand = ht[h];
                ht[h] = ip;
                if (cand < ip && (ip - cand) <= kMaxDist && read_u32(src + cand) == v) {
                    match_pos = cand;
                    break;
                }
                const uint32_t step = search_nb >> 6u;
                ++search_nb;
                if (step > mflimit - ip) {
                    ip = mflimit + 1u;
                    break;
                }
                ip += step;
            }
            if (match_pos == 0xFFFFFFFFu) break;

            while (ip > anchor && match_pos > 0u && src[ip - 1u] == src[match_pos - 1u]) {
                --ip;
                --match_pos;
            }

            uint32_t mlen = kMinMatch;
            while (ip + mlen + 4u <= matchlimit &&
                   read_u32(src + ip + mlen) == read_u32(src + match_pos + mlen)) {
                mlen += 4u;
            }
            while (ip + mlen < matchlimit && src[ip + mlen] == src[match_pos + mlen]) {
                ++mlen;
            }

            const uint32_t lit_len = ip - anchor;
            const uint32_t off = ip - match_pos;
            const uint32_t ml_code = mlen - kMinMatch;
            const uint32_t lit_ext = (lit_len >= 15u) ? (((lit_len - 15u) / 255u) + 1u) : 0u;
            const uint32_t ml_ext = (ml_code >= 15u) ? (((ml_code - 15u) / 255u) + 1u) : 0u;
            const uint64_t need = 1ULL + lit_ext + lit_len + 2ULL + ml_ext;
            if (need > static_cast<uint64_t>(max_out - op)) return false;

            const uint32_t lit_nib = (lit_len < 15u) ? lit_len : 15u;
            const uint32_t ml_nib = (ml_code < 15u) ? ml_code : 15u;
            dst[op++] = static_cast<uint8_t>((lit_nib << 4u) | ml_nib);
            if (lit_len >= 15u) {
                uint32_t rem = lit_len - 15u;
                while (rem >= 255u) {
                    dst[op++] = 255u;
                    rem -= 255u;
                }
                dst[op++] = static_cast<uint8_t>(rem);
            }
            if (lit_len > 0u) {
                std::memcpy(dst + op, src + anchor, lit_len);
                op += lit_len;
            }
            dst[op++] = static_cast<uint8_t>(off & 0xFFu);
            dst[op++] = static_cast<uint8_t>((off >> 8u) & 0xFFu);
            if (ml_code >= 15u) {
                uint32_t rem = ml_code - 15u;
                while (rem >= 255u) {
                    dst[op++] = 255u;
                    rem -= 255u;
                }
                dst[op++] = static_cast<uint8_t>(rem);
            }

            ip += mlen;
            anchor = ip;
            if (ip <= mflimit) {
                const uint32_t prev_p = ip - 2u;
                ht[hash4(read_u32(src + prev_p))] = prev_p;
            }
        }
    }

    const uint32_t last_lit = src_len - anchor;
    const uint32_t lit_ext = (last_lit >= 15u) ? (((last_lit - 15u) / 255u) + 1u) : 0u;
    const uint64_t need = 1ULL + lit_ext + last_lit;
    if (need > static_cast<uint64_t>(max_out - op)) return false;
    dst[op++] = static_cast<uint8_t>(((last_lit < 15u) ? last_lit : 15u) << 4u);
    if (last_lit >= 15u) {
        uint32_t rem = last_lit - 15u;
        while (rem >= 255u) {
            dst[op++] = 255u;
            rem -= 255u;
        }
        dst[op++] = static_cast<uint8_t>(rem);
    }
    if (last_lit > 0u) {
        std::memcpy(dst + op, src + anchor, last_lit);
        op += last_lit;
    }
    out_len = op;
    return true;
}

// ============================================================================
// Persistent Lane-2 Parallel Codec Pool (Zero thread_local, Clean Shutdown)
// ============================================================================

class HostCodecThreadPool {
public:
    HostCodecThreadPool() = default;
    ~HostCodecThreadPool() { Shutdown(); }
    HostCodecThreadPool(const HostCodecThreadPool &) = delete;
    HostCodecThreadPool &operator=(const HostCodecThreadPool &) = delete;

    void Shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_ = true;
        }
        cv_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        started_ = false;
        stopping_ = false;
    }

    template <typename Fn>
    void ParallelFor(size_t count, Fn &&fn) {
        if (count == 0u) return;
        if (count == 1u) {
            fn(0u);
            return;
        }
        EnsureStarted();
        if (workers_.empty()) {
            for (size_t i = 0u; i < count; ++i) fn(i);
            return;
        }

        TaskState task{};
        task.count = count;
        task.fn = [&](size_t idx) { fn(idx); };
        const size_t n_helpers = std::min(workers_.size(), count - 1u);
        task.target_helpers = n_helpers;
        task.active_helpers.store(n_helpers, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            tasks_.push_back(&task);
        }
        if (n_helpers >= workers_.size()) {
            cv_.notify_all();
        } else {
            for (size_t i = 0u; i < n_helpers; ++i) cv_.notify_one();
        }

        // Calling thread participates directly to avoid wakeup latency.
        for (;;) {
            const size_t idx = task.next.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= count) break;
            task.fn(idx);
        }

        // Reclaim any helper slots not yet picked up by worker threads so small batches
        // never wait on OS wakeup latency just to observe `next >= count`.
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t unclaimed = task.active_helpers.exchange(0u, std::memory_order_acq_rel);
            if (unclaimed > 0u) {
                for (auto it = tasks_.begin(); it != tasks_.end(); ++it) {
                    if (*it == &task) {
                        tasks_.erase(it);
                        break;
                    }
                }
                std::lock_guard<std::mutex> dlk(task.done_mu);
                task.target_helpers -= unclaimed;
            }
        }

        std::unique_lock<std::mutex> dlk(task.done_mu);
        task.done_cv.wait(dlk, [&]() { return task.helpers_finished == task.target_helpers; });
    }

private:
    struct TaskState {
        size_t count = 0u;
        std::atomic<size_t> next{0u};
        std::atomic<size_t> active_helpers{0u};
        std::function<void(size_t)> fn;
        std::mutex done_mu;
        std::condition_variable done_cv;
        size_t helpers_finished = 0u;
        size_t target_helpers = 0u;
    };

    void EnsureStarted() {
        std::lock_guard<std::mutex> lk(mu_);
        if (started_ || stopping_) return;
        started_ = true;
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0u) hw = 4u;
        const unsigned total = std::clamp(hw / 2u, 2u, 8u);
        const unsigned helpers = (total > 1u) ? (total - 1u) : 0u;
        workers_.reserve(helpers);
        for (unsigned i = 0u; i < helpers; ++i) {
            workers_.emplace_back([this]() { WorkerMain(); });
        }
    }

    void WorkerMain() {
        for (;;) {
            TaskState *task = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty()) return;
                while (!tasks_.empty()) {
                    TaskState *front = tasks_.front();
                    size_t rem = front->active_helpers.load(std::memory_order_relaxed);
                    if (rem > 0u && front->active_helpers.compare_exchange_strong(
                                        rem, rem - 1u, std::memory_order_acq_rel)) {
                        task = front;
                        if (rem == 1u) tasks_.pop_front();
                        break;
                    }
                    if (rem == 0u) tasks_.pop_front();
                }
            }
            if (task == nullptr) continue;
            for (;;) {
                const size_t idx = task->next.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= task->count) break;
                task->fn(idx);
            }
            {
                std::lock_guard<std::mutex> dlk(task->done_mu);
                ++task->helpers_finished;
                if (task->helpers_finished == task->target_helpers) {
                    task->done_cv.notify_one();
                }
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<TaskState *> tasks_;
    std::vector<std::thread> workers_;
    bool started_ = false;
    bool stopping_ = false;
};

// ============================================================================
// Zero-Bounce Whole-RG Validators & Direct-to-Pinned Outer Decompression
// ============================================================================

inline bool InnerCodecNeedsHostMutation(uint8_t inner_codec, const uint8_t *raw,
                                        size_t len) noexcept {
    switch (inner_codec) {
        case TZDB_INNER_RLE:
        case TZDB_INNER_DELTA_FOR_BP:
        case TZDB_INNER_ALP:
            return true;
        case TZDB_INNER_BYTE_SPLIT: {
            if (raw == nullptr || len < sizeof(TzdbInnerByteSplitHeader)) return true;
            TzdbInnerByteSplitHeader hdr{};
            std::memcpy(&hdr, raw, sizeof(hdr));
            return ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) && (hdr.num_rows > 64u);
        }
        case TZDB_INNER_VARCHAR_DICT_SUBSTREAM: {
            if (raw == nullptr || len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return true;
            TzdbInnerVarcharDictSubstreamHeader sh{};
            std::memcpy(&sh, raw, sizeof(sh));
            return sh.ends_mode == 1u;
        }
        default:
            return false;
    }
}

inline bool ValidateWholeRgReadOnly(const uint8_t *buf, size_t buf_size, uint8_t inner_codec,
                                    uint8_t validity_mode, uint32_t row_count,
                                    uint8_t elem_bytes) noexcept {
    if (validity_mode == TZDB_VAL_ALL_NULL || row_count == 0u) return true;
    if (buf == nullptr) return false;
    const uint64_t vbytes = CodecHasTrailingValidityBitmask(inner_codec, validity_mode)
                                ? static_cast<uint64_t>(SpValidBitmaskBytes(row_count))
                                : 0ULL;
    auto span_ok = [&](uint64_t data_end) noexcept -> bool {
        if (data_end > buf_size) return false;
        if (vbytes == 0ULL) return true;
        const uint64_t voff = SpAlignUp8U64(data_end);
        return voff >= data_end && voff <= buf_size && vbytes <= buf_size - voff;
    };

    switch (inner_codec) {
        case TZDB_INNER_CONSTANT:
            return span_ok((elem_bytes == 16u) ? 16ULL : 8ULL);
        case TZDB_INNER_RAW_FIXED: {
            if (buf_size < sizeof(TzdbInnerRawFixedHeader)) return false;
            TzdbInnerRawFixedHeader h{};
            std::memcpy(&h, buf, sizeof(h));
            return h.num_rows == row_count && h.elem_bytes == elem_bytes &&
                   span_ok(16ULL + static_cast<uint64_t>(row_count) * elem_bytes);
        }
        case TZDB_INNER_FOR_BP: {
            if (buf_size < sizeof(TzdbInnerForBpHeader)) return false;
            TzdbInnerForBpHeader h{};
            std::memcpy(&h, buf, sizeof(h));
            return h.num_rows == row_count && h.elem_bytes == elem_bytes && h.bit_width <= 64u &&
                   span_ok(24ULL + SpBitpackBytesU64Wide(row_count, h.bit_width));
        }
        case TZDB_INNER_DICT_BP: {
            if (buf_size < sizeof(TzdbInnerDictBpHeader)) return false;
            TzdbInnerDictBpHeader h{};
            std::memcpy(&h, buf, sizeof(h));
            if (h.num_dict == 0u || h.elem_bytes != elem_bytes || h.bit_width > 32u ||
                h.num_rows != row_count) {
                return false;
            }
            const uint64_t dp = SpAlignUp4U64(static_cast<uint64_t>(h.num_dict) * elem_bytes);
            return span_ok(24ULL + dp + SpBitpackBytesU64Wide(row_count, h.bit_width));
        }
        case TZDB_INNER_DICT_BYTE_SPLIT: {
            if (buf_size < sizeof(TzdbInnerDictBsHeader)) return false;
            TzdbInnerDictBsHeader h{};
            std::memcpy(&h, buf, sizeof(h));
            if (h.num_dict == 0u || h.elem_bytes != elem_bytes ||
                (h.code_bytes != 1u && h.code_bytes != 2u) || h.num_rows != row_count) {
                return false;
            }
            const uint64_t dp = SpAlignUp8U64(static_cast<uint64_t>(h.num_dict) * elem_bytes);
            return span_ok(32ULL + dp + static_cast<uint64_t>(h.code_bytes) * row_count);
        }
        case TZDB_INNER_BYTE_SPLIT: {
            if (buf_size < sizeof(TzdbInnerByteSplitHeader)) return false;
            TzdbInnerByteSplitHeader h{};
            std::memcpy(&h, buf, sizeof(h));
            if ((h.flags & kBsHasCheckpointsFlag) != 0u || h.num_rows != row_count ||
                h.elem_bytes != elem_bytes || h.active_bytes == 0u || h.active_bytes > 8u) {
                return false;
            }
            return span_ok(32ULL + static_cast<uint64_t>(h.active_bytes) * h.num_rows);
        }
        case TZDB_INNER_VARCHAR_CONSTANT: {
            if (buf_size < sizeof(TzdbInnerVarcharConstHeader)) return false;
            TzdbInnerVarcharConstHeader h{};
            std::memcpy(&h, buf, sizeof(h));
            return h.num_rows == row_count && span_ok(16ULL + static_cast<uint64_t>(h.str_len));
        }
        case TZDB_INNER_VARCHAR_RAW: {
            if (buf_size < sizeof(TzdbInnerVarcharRawHeader)) return false;
            TzdbInnerVarcharRawHeader h{};
            std::memcpy(&h, buf, sizeof(h));
            if (h.num_rows != row_count) return false;
            const uint64_t boff = 16ULL + (static_cast<uint64_t>(row_count) + 1ULL) * 4ULL;
            return span_ok(boff + static_cast<uint64_t>(h.total_bytes));
        }
        case TZDB_INNER_VARCHAR_SORTED_FC_DICT: {
            if (buf_size < sizeof(TzdbInnerVarcharFcDictHeader)) return false;
            TzdbInnerVarcharFcDictHeader h{};
            std::memcpy(&h, buf, sizeof(h));
            if (h.dict_entries == 0u || h.restart_interval == 0u || h.bit_width > 32u) return false;
            const uint64_t ng =
                (static_cast<uint64_t>(h.dict_entries) + h.restart_interval - 1ULL) /
                h.restart_interval;
            const uint64_t off_codes = 32ULL + ng * 8ULL + SpAlignUp4U64(h.fc_stream_bytes);
            const uint64_t cbytes = SpBitpackBytesU64Wide(row_count, h.bit_width);
            return off_codes <= buf_size && cbytes <= buf_size - off_codes;
        }
        case TZDB_INNER_VARCHAR_DICT_SUBSTREAM: {
            if (buf_size < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
            TzdbInnerVarcharDictSubstreamHeader sh{};
            std::memcpy(&sh, buf, sizeof(sh));
            if (sh.num_rows != row_count || sh.dict_entries == 0u ||
                sh.code_bytes < 1u || sh.code_bytes > 3u ||
                (sh.ends_mode != 0u && sh.ends_mode != 2u)) {
                return false;
            }
            const uint64_t ng =
                (static_cast<uint64_t>(sh.dict_entries) + TZDB_FC_RESTART_INTERVAL - 1ULL) /
                TZDB_FC_RESTART_INTERVAL;
            const uint64_t exp_ends = (sh.ends_mode == 2u)
                                          ? (ng * 8ULL)
                                          : (static_cast<uint64_t>(sh.dict_entries) * 4ULL);
            if (sh.ends_bytes != exp_ends) return false;
            const uint64_t mid = (sh.ends_mode == 2u) ? SpAlignUp8U64(sh.fc_stream_bytes)
                                                      : SpAlignUp8U64(sh.total_dict_bytes);
            const uint64_t off_codes = 32ULL + SpAlignUp8U64(sh.ends_bytes) + mid;
            const uint64_t cbytes = static_cast<uint64_t>(sh.code_bytes) * row_count;
            return off_codes <= buf_size && cbytes <= buf_size - off_codes;
        }
        default:
            return false;
    }
}

// Decompresses an outer TZMB frame directly into `dst` (e.g. pinned staging slot),
// running blocks in parallel on `pool` when multi-block. Zero intermediate std::vector bounce!
inline bool DecompressOuterFrameInto(uint8_t outer_codec, const uint8_t *raw_src,
                                     uint32_t raw_bytes, uint32_t expected_uncomp,
                                     uint8_t *dst, uint64_t dst_cap, hipStream_t s_dma,
                                     HostCodecThreadPool *pool, uint64_t &out_bytes, int &err_out) {
    err_out = 0;
    out_bytes = 0ULL;
    const uint32_t eff_uncomp = (expected_uncomp > 0u) ? expected_uncomp : raw_bytes;
    if (eff_uncomp == 0u) return true;
    if (eff_uncomp > dst_cap || dst == nullptr) {
        err_out = ENOBUFS;
        return false;
    }
    if (outer_codec == TENZZA_CODEC_NONE) {
        if (raw_bytes < eff_uncomp) {
            err_out = EIO;
            return false;
        }
        std::memcpy(dst, raw_src, eff_uncomp);
        out_bytes = eff_uncomp;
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

    std::vector<TzdbOuterBlockDesc> bds(fhdr.num_blocks);
    std::vector<uint32_t> dst_offs(fhdr.num_blocks, 0u);
    uint32_t dst_pos = 0u;
    bool all_cpu_safe = true;
    const auto &zapi = GetDynZstdApi();
    for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
        std::memcpy(&bds[b], raw_src + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(TzdbOuterBlockDesc),
                    sizeof(TzdbOuterBlockDesc));
        if (static_cast<uint64_t>(bds[b].payload_offset) > pay_avail ||
            static_cast<uint64_t>(bds[b].compressed_bytes) > pay_avail - bds[b].payload_offset ||
            bds[b].uncompressed_bytes > eff_uncomp - dst_pos) {
            err_out = EIO;
            return false;
        }
        dst_offs[b] = dst_pos;
        dst_pos += bds[b].uncompressed_bytes;
        if (bds[b].codec == TENZZA_CODEC_ZSTD && (zapi.decompress == nullptr || zapi.is_error == nullptr)) {
            all_cpu_safe = false;
        }
    }
    if (dst_pos != eff_uncomp) {
        err_out = EIO;
        return false;
    }

    if (pool != nullptr && fhdr.num_blocks >= 2u && all_cpu_safe) {
        std::atomic<int> first_err{0};
        pool->ParallelFor(fhdr.num_blocks, [&](size_t b) {
            if (first_err.load(std::memory_order_relaxed) != 0) return;
            int local_err = 0;
            if (!DecompressOuterBlock(bds[b].codec, pay_base + bds[b].payload_offset,
                                      bds[b].compressed_bytes, dst + dst_offs[b],
                                      bds[b].uncompressed_bytes, s_dma, local_err)) {
                int expected = 0;
                (void)first_err.compare_exchange_strong(expected, local_err != 0 ? local_err : EIO,
                                                        std::memory_order_acq_rel);
            }
        });
        const int fe = first_err.load(std::memory_order_acquire);
        if (fe != 0) {
            err_out = fe;
            return false;
        }
    } else {
        for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
            if (!DecompressOuterBlock(bds[b].codec, pay_base + bds[b].payload_offset,
                                      bds[b].compressed_bytes, dst + dst_offs[b],
                                      bds[b].uncompressed_bytes, s_dma, err_out)) {
                return false;
            }
        }
    }
    out_bytes = eff_uncomp;
    return true;
}

// ============================================================================
// Reusable 4 KiB-Aligned Pinned Host Slab Pool (Zero Per-Slab hipHostMalloc)
// ============================================================================

struct PinnedHostIoSlab {
    uint8_t *raw = nullptr;
    uint8_t *aligned = nullptr;
    size_t cap = 0u;
    hipEvent_t dma_ev = nullptr;
    std::vector<GpuIoSqEntry> pending_cqes;
    std::vector<uint64_t> pending_bytes;

    bool Ensure(size_t need, int32_t device_id) {
        const size_t aligned_need =
            static_cast<size_t>(IoAlignUp4K(std::max<size_t>(need, 65536u)));
        if (aligned != nullptr && cap >= aligned_need) return true;
        tenzza::runtime::ScopedFenceDeviceGuard dg(device_id);
        if (!dg.ok) return false;
        uint8_t *new_raw = nullptr;
        if (hipHostMalloc(&new_raw, aligned_need + static_cast<size_t>(kIoAlign4K),
                          hipHostMallocDefault) != hipSuccess ||
            new_raw == nullptr) {
            (void)hipGetLastError();
            return false;
        }
        if (raw != nullptr) (void)hipHostFree(raw);
        raw = new_raw;
        const uintptr_t addr = (reinterpret_cast<uintptr_t>(raw) + (kIoAlign4K - 1u)) &
                               ~(static_cast<uintptr_t>(kIoAlign4K - 1u));
        aligned = reinterpret_cast<uint8_t *>(addr);
        cap = aligned_need;
        if (dma_ev == nullptr) {
            if (hipEventCreateWithFlags(&dma_ev, hipEventDisableTiming) != hipSuccess) {
                (void)hipGetLastError();
                dma_ev = nullptr;
                return false;
            }
        }
        return true;
    }

    void Release(int32_t device_id) noexcept {
        if (dma_ev != nullptr || raw != nullptr) {
            tenzza::runtime::ScopedFenceDeviceGuard dg(device_id);
            if (dma_ev != nullptr) {
                (void)hipEventDestroy(dma_ev);
                dma_ev = nullptr;
            }
            if (raw != nullptr) {
                (void)hipHostFree(raw);
                raw = nullptr;
            }
        }
        aligned = nullptr;
        cap = 0u;
        pending_cqes.clear();
        pending_bytes.clear();
    }
};

// Chunked compressed Tier-1 host spill store (zero per-slab hipHostMalloc/Free).
struct Tier1CompressedSpillStore {
    static constexpr size_t kChunkBytes = 4u << 20;
    std::vector<std::vector<uint8_t>> chunks;
    uint64_t used_bytes = 0ULL;

    bool TryAppend(const uint8_t *data, uint32_t len, uint64_t cap_bytes,
                   uint64_t &loc_out) {
        if (len > cap_bytes || used_bytes > cap_bytes - len) return false;
        if (chunks.empty() || chunks.back().size() + len > chunks.back().capacity()) {
            const size_t alloc_sz = std::max<size_t>(kChunkBytes, static_cast<size_t>(len));
            std::vector<uint8_t> ch;
            ch.reserve(alloc_sz);
            chunks.push_back(std::move(ch));
        }
        auto &back = chunks.back();
        const uint32_t cidx = static_cast<uint32_t>(chunks.size() - 1u);
        const uint32_t coff = static_cast<uint32_t>(back.size());
        back.insert(back.end(), data, data + len);
        used_bytes += len;
        loc_out = (static_cast<uint64_t>(cidx) << 32u) | static_cast<uint64_t>(coff);
        return true;
    }

    const uint8_t *Ptr(uint64_t loc, uint32_t len) const noexcept {
        const uint32_t cidx = static_cast<uint32_t>(loc >> 32u);
        const uint32_t coff = static_cast<uint32_t>(loc & 0xFFFFFFFFULL);
        if (cidx >= chunks.size() || coff > chunks[cidx].size() ||
            len > chunks[cidx].size() - coff) {
            return nullptr;
        }
        return chunks[cidx].data() + coff;
    }

    void Clear() {
        chunks.clear();
        used_bytes = 0ULL;
    }
};

struct SpillSlabEntry {
    uint64_t raw_bytes = 0ULL;
    uint32_t stored_bytes = 0u;
    uint32_t aligned_bytes = 0u;
    uint8_t codec = TENZZA_CODEC_NONE;
    uint8_t tier = 0u; // 0 = Tier-1 compressed host arena, 1 = Tier-2 NVMe temp file
    uint8_t _pad[2] = {0u, 0u};
    uint64_t location = 0ULL; // Tier-1 chunk|off or Tier-2 file offset
};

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
};

struct ProxyExtSessionState {
    ProxyExtendedMeta meta{};
    bool active = false;
    AlignedIoScratch io_bounce;
    AlignedIoScratch aux_bounce;
    AlignedIoScratch spill_write_bounce;
    AlignedIoScratch spill_read_bounce;
    std::unordered_map<ChunkCacheKey, std::shared_ptr<const CachedOuterChunkInfo>, ChunkCacheKeyHash>
        outer_cache;
    std::unordered_map<ChunkCacheKey, std::shared_ptr<const std::vector<uint8_t>>, ChunkCacheKeyHash>
        inner_hdr_cache;
    std::unordered_map<ChunkCacheKey, std::shared_ptr<const std::vector<uint8_t>>, ChunkCacheKeyHash>
        outer_val_cache;
    std::vector<uint8_t> work_tmp;

    // Async Compressed Spill state (Tier-1 compressed arena + Tier-2 io_uring unlinked temp file).
    std::mutex spill_mu;
    Tier1CompressedSpillStore tier1_store;
    std::unordered_map<uint64_t, SpillSlabEntry> spill_entries;
    std::unordered_map<uint64_t, std::vector<uint8_t>> readahead_cache;
    uint64_t readahead_bytes = 0ULL;
    int spill_tmp_fd = -1;
    bool spill_tmp_direct = false;
    uint64_t spill_tmp_next_off = 0ULL;
    IoUringBatchEngine spill_write_uring;

    void CloseSpillFile() noexcept {
        std::lock_guard<std::mutex> lk(spill_mu);
        if (spill_tmp_fd >= 0) {
            ::close(spill_tmp_fd);
            spill_tmp_fd = -1;
        }
        spill_tmp_direct = false;
        spill_tmp_next_off = 0ULL;
        spill_entries.clear();
        readahead_cache.clear();
        readahead_bytes = 0ULL;
        tier1_store.Clear();
    }

    void ClearCaches() {
        outer_cache.clear();
        inner_hdr_cache.clear();
        outer_val_cache.clear();
        work_tmp.clear();
        CloseSpillFile();
    }

    ~ProxyExtSessionState() {
        CloseSpillFile();
        spill_write_uring.Close();
    }
};

// ============================================================================
// Extended SQE Plan & Direct-to-Pinned Sub-Page / Whole-RG Assembly Helper
// ============================================================================

inline constexpr uint32_t kProxyInvalidSpanId = 0xFFFFFFFFu;

struct ExtSqePlanItem {
    GpuIoSqEntry sqe{};
    ProxyChunkAssemblyMeta cm{};
    uint64_t slot_cap = 0ULL;
    uint32_t sp_local = 0u;
    uint32_t sp_rows = 0u;
    uint32_t sp_row_start = 0u;
    uint8_t eff_layout = TZDB_SP_LAYOUT_WHOLE_RG;
    uint8_t planes = 0u;
    uint32_t span0 = kProxyInvalidSpanId;
    uint32_t span1 = kProxyInvalidSpanId;
    uint32_t val_span = kProxyInvalidSpanId;
    uint32_t plane_spans[8] = {
        kProxyInvalidSpanId, kProxyInvalidSpanId, kProxyInvalidSpanId, kProxyInvalidSpanId,
        kProxyInvalidSpanId, kProxyInvalidSpanId, kProxyInvalidSpanId, kProxyInvalidSpanId};
    std::shared_ptr<const CachedOuterChunkInfo> outer_info;
    std::shared_ptr<const std::vector<uint8_t>> inner_hdr;
    std::shared_ptr<const std::vector<uint8_t>> outer_val_rg;
};

template <typename SpanPtrFn>
inline bool AssembleExtSqeItem(const ExtSqePlanItem &pl, SpanPtrFn &&span_ptr,
                               uint8_t *item_dst, uint64_t item_avail,
                               hipStream_t gpu_codec_st, HostCodecThreadPool *inner_pool,
                               uint64_t &assembled_out, int &item_err) {
    assembled_out = 0ULL;
    item_err = 0;
    const auto &sqe = pl.sqe;
    const auto &cm = pl.cm;

    if (pl.eff_layout == TZDB_SP_LAYOUT_WHOLE_RG) {
        const uint8_t *raw_src = (pl.span0 != kProxyInvalidSpanId) ? span_ptr(pl.span0) : nullptr;
        const uint32_t eff_uncomp = (cm.uncompressed_bytes > 0u) ? cm.uncompressed_bytes
                                                                 : cm.compressed_bytes;
        const bool maybe_mutates = (cm.inner_codec == TZDB_INNER_RLE ||
                                    cm.inner_codec == TZDB_INNER_DELTA_FOR_BP ||
                                    cm.inner_codec == TZDB_INNER_BYTE_SPLIT ||
                                    cm.inner_codec == TZDB_INNER_ALP ||
                                    cm.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM);
        if (!maybe_mutates) {
            uint64_t dec_bytes = 0ULL;
            if (!DecompressOuterFrameInto(cm.outer_codec, raw_src, cm.compressed_bytes,
                                          eff_uncomp, item_dst, item_avail, gpu_codec_st,
                                          inner_pool, dec_bytes, item_err)) {
                return false;
            }
            if (!ValidateWholeRgReadOnly(item_dst, static_cast<size_t>(dec_bytes),
                                         cm.inner_codec, cm.validity_mode, cm.row_count,
                                         cm.elem_bytes)) {
                item_err = EIO;
                return false;
            }
            assembled_out = dec_bytes;
            return true;
        }
        std::vector<uint8_t> tmp;
        if (!DecompressOuterFrameToVec(cm.outer_codec, raw_src, cm.compressed_bytes,
                                       cm.uncompressed_bytes, gpu_codec_st, tmp, item_err)) {
            return false;
        }
        if (!PreprocessWholeRgInPlace(tmp, cm.inner_codec, cm.validity_mode, cm.row_count,
                                      cm.elem_bytes)) {
            item_err = EIO;
            return false;
        }
        if (tmp.size() > item_avail) { item_err = ENOBUFS; return false; }
        if (!tmp.empty()) std::memcpy(item_dst, tmp.data(), tmp.size());
        assembled_out = tmp.size();
        return true;
    }

    const bool has_vbit = CodecHasTrailingValidityBitmask(cm.inner_codec, cm.validity_mode);
    const uint32_t vlen = has_vbit ? SpValidBitmaskBytes(pl.sp_rows) : 0u;
    auto write_sp_hdr = [&](uint32_t hlen, uint32_t doff, uint32_t dlen, uint32_t voff,
                            uint32_t aoff, uint32_t abytes) {
        const AssembledSubPageHeader ah{kAssembledSpMagic, hlen, doff,   dlen,
                                        voff,              aoff, abytes, pl.sp_rows};
        std::memcpy(item_dst, &ah, sizeof(ah));
    };
    auto write_inner_val = [&](uint32_t val_off) {
        if (vlen > 0u && pl.val_span != kProxyInvalidSpanId) {
            std::memcpy(item_dst + val_off, span_ptr(pl.val_span), vlen);
        }
    };
    auto write_outer_val = [&](uint32_t val_off) -> bool {
        if (vlen == 0u) return true;
        const size_t vs = static_cast<size_t>(pl.sp_row_start / 8u);
        if (!pl.outer_val_rg || vs + vlen > pl.outer_val_rg->size()) { item_err = EIO; return false; }
        std::memcpy(item_dst + val_off, pl.outer_val_rg->data() + vs, vlen);
        return true;
    };

    if (pl.eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
        const uint32_t hdr_len = pl.inner_hdr ? static_cast<uint32_t>(pl.inner_hdr->size()) : 0u;
        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
        const uint32_t dlen = static_cast<uint32_t>(sqe.byte_length);
        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count, pl.sp_rows,
                                      pl.inner_hdr ? pl.inner_hdr->data() : nullptr, hdr_len,
                                      dlen, pl.sp_rows)) {
            item_err = EIO;
            return false;
        }
        const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(data_off + dlen) : 0u;
        const uint64_t total_need = (vlen > 0u) ? (val_off + vlen) : (data_off + dlen);
        if (total_need > item_avail) { item_err = ENOBUFS; return false; }
        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, pl.sp_rows);
        if (hdr_len > 0u) std::memcpy(item_dst + 32u, pl.inner_hdr->data(), hdr_len);
        if (dlen > 0u && pl.span0 != kProxyInvalidSpanId) {
            std::memcpy(item_dst + data_off, span_ptr(pl.span0), dlen);
        }
        write_inner_val(val_off);
        assembled_out = total_need;
        return true;
    }
    if (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) {
        if (!pl.outer_info) { item_err = EIO; return false; }
        const auto &oinfo = *pl.outer_info;
        const auto &bd = oinfo.blocks[oinfo.first_sp_blk + pl.sp_local];
        const uint32_t hdr_len = static_cast<uint32_t>(oinfo.decompressed_header.size());
        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
        const uint32_t dlen = bd.uncompressed_bytes;
        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count, pl.sp_rows,
                                      oinfo.decompressed_header.data(), hdr_len, dlen, pl.sp_rows)) {
            item_err = EIO;
            return false;
        }
        const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(data_off + dlen) : 0u;
        const uint64_t total_need = (vlen > 0u) ? (val_off + vlen) : (data_off + dlen);
        if (total_need > item_avail) { item_err = ENOBUFS; return false; }
        const uint8_t *csrc = (pl.span0 != kProxyInvalidSpanId) ? span_ptr(pl.span0) : nullptr;
        if (!DecompressOuterBlock(bd.codec, csrc, bd.compressed_bytes, item_dst + data_off, dlen,
                                  gpu_codec_st, item_err) ||
            !write_outer_val(val_off)) {
            return false;
        }
        if (hdr_len > 0u) std::memcpy(item_dst + 32u, oinfo.decompressed_header.data(), hdr_len);
        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, pl.sp_rows);
        assembled_out = total_need;
        return true;
    }
    if (pl.eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER) {
        const uint32_t hdr_len = pl.inner_hdr ? static_cast<uint32_t>(pl.inner_hdr->size()) : 0u;
        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
        const uint32_t dlen = static_cast<uint32_t>(pl.planes) * pl.sp_rows;
        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count, pl.sp_rows,
                                      pl.inner_hdr ? pl.inner_hdr->data() : nullptr, hdr_len,
                                      dlen, pl.sp_rows)) {
            item_err = EIO;
            return false;
        }
        const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(data_off + dlen) : 0u;
        const uint64_t total_need = (vlen > 0u) ? (val_off + vlen) : (data_off + dlen);
        if (total_need > item_avail) { item_err = ENOBUFS; return false; }
        if (hdr_len > 0u) std::memcpy(item_dst + 32u, pl.inner_hdr->data(), hdr_len);
        for (uint32_t p = 0u; p < pl.planes; ++p) {
            if (pl.sp_rows > 0u && pl.plane_spans[p] != kProxyInvalidSpanId) {
                std::memcpy(item_dst + data_off + static_cast<size_t>(p) * pl.sp_rows,
                            span_ptr(pl.plane_spans[p]), pl.sp_rows);
            }
        }
        write_inner_val(val_off);
        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, pl.sp_rows);
        assembled_out = total_need;
        return true;
    }
    if (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
        if (!pl.outer_info) { item_err = EIO; return false; }
        const auto &oinfo = *pl.outer_info;
        const uint32_t nsp = cm.subpage_entry.num_subpages;
        const uint32_t hdr_len = static_cast<uint32_t>(oinfo.decompressed_header.size());
        const uint32_t data_off = 32u + SpAlignUp8(hdr_len);
        const uint32_t dlen = static_cast<uint32_t>(pl.planes) * pl.sp_rows;
        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count, pl.sp_rows,
                                      oinfo.decompressed_header.data(), hdr_len, dlen, pl.sp_rows)) {
            item_err = EIO;
            return false;
        }
        const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(data_off + dlen) : 0u;
        const uint64_t total_need = (vlen > 0u) ? (val_off + vlen) : (data_off + dlen);
        if (total_need > item_avail) { item_err = ENOBUFS; return false; }
        if (hdr_len > 0u) std::memcpy(item_dst + 32u, oinfo.decompressed_header.data(), hdr_len);
        for (uint32_t p = 0u; p < pl.planes; ++p) {
            const auto &bd = oinfo.blocks[oinfo.first_sp_blk + p * nsp + pl.sp_local];
            const uint8_t *psrc = (pl.plane_spans[p] != kProxyInvalidSpanId)
                                      ? span_ptr(pl.plane_spans[p])
                                      : nullptr;
            if (!DecompressOuterBlock(bd.codec, psrc, bd.compressed_bytes,
                                      item_dst + data_off + static_cast<size_t>(p) * pl.sp_rows,
                                      pl.sp_rows, gpu_codec_st, item_err)) {
                return false;
            }
        }
        if (!write_outer_val(val_off)) return false;
        write_sp_hdr(hdr_len, data_off, dlen, val_off, 0u, pl.sp_rows);
        assembled_out = total_need;
        return true;
    }
    if (pl.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
        const uint32_t offs_bytes = (pl.sp_rows + 1u) * 4u;
        const uint32_t data_off = 32u;
        const uint32_t aux_off = SpAlignUp8(data_off + offs_bytes);
        if (!ValidateAssembledSubPage(cm.inner_codec, cm.elem_bytes, cm.row_count, pl.sp_rows,
                                      nullptr, 0u, offs_bytes, 0u)) {
            item_err = EIO;
            return false;
        }
        if (cm.outer_codec == TENZZA_CODEC_NONE) {
            const uint32_t str_len = static_cast<uint32_t>(sqe.byte_length);
            const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(aux_off + str_len) : 0u;
            const uint64_t total_need = (vlen > 0u) ? (val_off + vlen) : (aux_off + str_len);
            if (total_need > item_avail) { item_err = ENOBUFS; return false; }
            if (pl.span0 != kProxyInvalidSpanId) std::memcpy(item_dst + data_off, span_ptr(pl.span0), offs_bytes);
            if (str_len > 0u && pl.span1 != kProxyInvalidSpanId) {
                std::memcpy(item_dst + aux_off, span_ptr(pl.span1), str_len);
            }
            write_inner_val(val_off);
            write_sp_hdr(0u, data_off, offs_bytes, val_off, aux_off, str_len);
            assembled_out = total_need;
            return true;
        }
        if (!pl.outer_info) { item_err = EIO; return false; }
        const auto &oinfo = *pl.outer_info;
        const uint32_t nsp = cm.subpage_entry.num_subpages;
        const auto &bd_off = oinfo.blocks[oinfo.first_sp_blk + pl.sp_local];
        const auto &bd_bytes = oinfo.blocks[oinfo.first_sp_blk + nsp + pl.sp_local];
        const uint32_t str_len = bd_bytes.uncompressed_bytes;
        const uint32_t val_off = (vlen > 0u) ? SpAlignUp8(aux_off + str_len) : 0u;
        const uint64_t total_need = (vlen > 0u) ? (val_off + vlen) : (aux_off + str_len);
        if (total_need > item_avail) { item_err = ENOBUFS; return false; }
        const uint8_t *osrc = (pl.span0 != kProxyInvalidSpanId) ? span_ptr(pl.span0) : nullptr;
        if (!DecompressOuterBlock(bd_off.codec, osrc, bd_off.compressed_bytes,
                                  item_dst + data_off, bd_off.uncompressed_bytes, gpu_codec_st,
                                  item_err)) {
            return false;
        }
        if (bd_off.uncompressed_bytes == pl.sp_rows * 4u) {
            const uint32_t off0 = (pl.sp_rows > 0u) ? SpReadU32Le(item_dst + data_off) : 0u;
            SpWriteU32Le(item_dst + data_off + static_cast<size_t>(pl.sp_rows) * 4u, off0 + str_len);
        }
        if (str_len > 0u || bd_bytes.compressed_bytes > 0u) {
            const uint8_t *ssrc = (pl.span1 != kProxyInvalidSpanId) ? span_ptr(pl.span1) : nullptr;
            if (!DecompressOuterBlock(bd_bytes.codec, ssrc, bd_bytes.compressed_bytes,
                                      item_dst + aux_off, str_len, gpu_codec_st, item_err)) {
                return false;
            }
        }
        if (!write_outer_val(val_off)) return false;
        write_sp_hdr(0u, data_off, offs_bytes, val_off, aux_off, str_len);
        assembled_out = total_need;
        return true;
    }
    item_err = EINVAL;
    return false;
}

template <typename ReadIntoScratchFn>
inline bool ParseAndCacheOuterChunkInfo(const ProxyChunkAssemblyMeta &cm, const uint8_t *raw,
                                        uint64_t avail_len, AlignedIoScratch &io_bounce,
                                        ReadIntoScratchFn &&read_into_scratch,
                                        hipStream_t gpu_codec_st,
                                        std::shared_ptr<const CachedOuterChunkInfo> &info_out,
                                        int &err_out) {
    err_out = 0;
    auto info = std::make_shared<CachedOuterChunkInfo>();
    std::memcpy(&info->fhdr, raw, sizeof(info->fhdr));
    if (info->fhdr.magic != TZDB_OUTER_FRAME_MAGIC || info->fhdr.num_blocks == 0u) {
        err_out = EIO;
        return false;
    }
    const uint64_t hdr_total =
        sizeof(TzdbOuterFrameHeader) +
        static_cast<uint64_t>(info->fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total > cm.compressed_bytes) {
        err_out = EIO;
        return false;
    }
    if (hdr_total > avail_len) {
        uint64_t pfx = 0ULL;
        if (!read_into_scratch(io_bounce, cm.fd, cm.file_offset, hdr_total, pfx, err_out)) {
            return false;
        }
        raw = io_bounce.ptr + pfx;
        avail_len = hdr_total;
    }
    info->blocks.resize(info->fhdr.num_blocks);
    std::memcpy(info->blocks.data(), raw + sizeof(TzdbOuterFrameHeader),
                static_cast<size_t>(info->fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc));
    if (!ValidateOuterFrameBlocks(info->fhdr, info->blocks, cm.compressed_bytes,
                                  cm.uncompressed_bytes, hdr_total)) {
        err_out = EIO;
        return false;
    }
    info->pay_base_file_off = cm.file_offset + hdr_total;
    info->first_sp_blk = cm.subpage_entry.aux_u32;
    if (info->first_sp_blk > info->fhdr.num_blocks) {
        err_out = EIO;
        return false;
    }
    uint64_t lead_end_rel = hdr_total, lead_uncomp_total = 0ULL;
    for (uint32_t b = 0u; b < info->first_sp_blk; ++b) {
        lead_end_rel = std::max(lead_end_rel,
                                hdr_total + static_cast<uint64_t>(info->blocks[b].payload_offset) +
                                    static_cast<uint64_t>(info->blocks[b].compressed_bytes));
        lead_uncomp_total += info->blocks[b].uncompressed_bytes;
    }
    if (lead_end_rel > avail_len) {
        uint64_t pfx = 0ULL;
        if (!read_into_scratch(io_bounce, cm.fd, cm.file_offset, lead_end_rel, pfx, err_out)) {
            return false;
        }
        raw = io_bounce.ptr + pfx;
    }
    info->decompressed_header.resize(static_cast<size_t>(lead_uncomp_total));
    uint64_t dst_off = 0ULL;
    for (uint32_t b = 0u; b < info->first_sp_blk; ++b) {
        const auto &bd = info->blocks[b];
        if (!DecompressOuterBlock(bd.codec, raw + hdr_total + bd.payload_offset,
                                  bd.compressed_bytes, info->decompressed_header.data() + dst_off,
                                  bd.uncompressed_bytes, gpu_codec_st, err_out)) {
            return false;
        }
        dst_off += bd.uncompressed_bytes;
    }
    if (cm.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
        !info->decompressed_header.empty() &&
        !ExpandVarcharDictSubstreamHeaderIfNeeded(info->decompressed_header)) {
        err_out = EIO;
        return false;
    }
    if (CodecHasTrailingValidityBitmask(cm.inner_codec, cm.validity_mode) &&
        (cm.subpage_entry.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) != 0u) {
        info->has_outer_val_block = true;
        info->val_block_idx = info->fhdr.num_blocks - 1u;
    }
    info_out = std::move(info);
    return true;
}

template <typename AbortFn>
inline int ExecuteTier2SpillWriteChunks(ProxyExtSessionState &ext, uint64_t base_off,
                                        uint64_t total_aligned, AbortFn &&should_abort) {
    auto run_chunks = [&](bool use_uring) -> int {
        constexpr uint64_t kMaxWriteChunk = 4ULL << 20;
        std::vector<PhysicalWriteReq> wreqs;
        for (uint64_t off = 0ULL; off < total_aligned; off += kMaxWriteChunk) {
            const uint32_t clen = static_cast<uint32_t>(
                std::min<uint64_t>(kMaxWriteChunk, total_aligned - off));
            wreqs.push_back(PhysicalWriteReq{
                ext.spill_tmp_fd, base_off + off, clen, ext.spill_write_bounce.ptr + off, 0, 0});
        }
        if (use_uring && ext.spill_write_uring.Ready()) {
            ext.spill_write_uring.WriteBatch(wreqs, should_abort);
            for (const auto &r : wreqs) {
                if (r.err_code != 0) return r.err_code;
            }
            return 0;
        }
        for (auto &r : wreqs) {
            const int rc = FallbackPwriteReq(r);
            if (rc != 0) return rc;
        }
        return 0;
    };
    int rc = run_chunks(true);
#ifdef O_DIRECT
    if (rc == EINVAL && ext.spill_tmp_direct) {
        const int fl = ::fcntl(ext.spill_tmp_fd, F_GETFL);
        if (fl >= 0 && ::fcntl(ext.spill_tmp_fd, F_SETFL, fl & ~O_DIRECT) == 0) {
            ext.spill_tmp_direct = false;
            rc = run_chunks(true);
        }
    }
#endif
    if (rc == ENOSYS) rc = run_chunks(false);
    return rc;
}

struct Tier2ReadItem {
    uint64_t spill_id = 0ULL;
    uint64_t file_off = 0ULL;
    uint32_t stored_bytes = 0u;
    uint32_t aligned_bytes = 0u;
    int32_t batch_idx = -1;
};

template <typename AbortFn>
inline int ExecuteTier2SpillReadChunks(ProxyExtSessionState &ext,
                                       const std::vector<Tier2ReadItem> &reads,
                                       const std::vector<uint64_t> &buf_offs,
                                       IoUringBatchEngine *uring_eng,
                                       AbortFn &&should_abort) {
    auto exec_read = [&](bool use_uring) -> int {
        std::vector<PhysicalReadReq> rreqs(reads.size());
        for (size_t k = 0u; k < reads.size(); ++k) {
            rreqs[k].fd = ext.spill_tmp_fd;
            rreqs[k].offset = reads[k].file_off;
            rreqs[k].length = ext.spill_tmp_direct ? reads[k].aligned_bytes : reads[k].stored_bytes;
            rreqs[k].min_bytes = reads[k].stored_bytes;
            rreqs[k].buf = ext.spill_read_bounce.ptr + buf_offs[k];
        }
        if (use_uring && uring_eng != nullptr && uring_eng->Ready()) {
            uring_eng->ReadBatch(rreqs, should_abort);
            for (const auto &r : rreqs) {
                if (r.err_code != 0) return r.err_code;
            }
            return 0;
        }
        for (auto &r : rreqs) {
            const int rc = FallbackPreadReq(r, [](int) { return -1; });
            if (rc != 0) return rc;
        }
        return 0;
    };
    int rc = exec_read(true);
#ifdef O_DIRECT
    if (rc == EINVAL && ext.spill_tmp_direct) {
        const int fl = ::fcntl(ext.spill_tmp_fd, F_GETFL);
        if (fl >= 0 && ::fcntl(ext.spill_tmp_fd, F_SETFL, fl & ~O_DIRECT) == 0) {
            ext.spill_tmp_direct = false;
            rc = exec_read(true);
        }
    }
#endif
    if (rc == ENOSYS) rc = exec_read(false);
    return rc;
}

inline bool IsGdsEligibleWholeRgCodec(uint8_t inner_codec) noexcept {
    switch (inner_codec) {
        case TZDB_INNER_CONSTANT:
        case TZDB_INNER_RAW_FIXED:
        case TZDB_INNER_FOR_BP:
        case TZDB_INNER_DICT_BP:
        case TZDB_INNER_DICT_BYTE_SPLIT:
        case TZDB_INNER_VARCHAR_CONSTANT:
        case TZDB_INNER_VARCHAR_RAW:
        case TZDB_INNER_VARCHAR_SORTED_FC_DICT:
            return true;
        default:
            return false;
    }
}

// Conservative upper bound on physical aligned bytes required for one extended SQE
// in Pass 2 (including uncached inner headers, trailing validity bitmasks, and
// worst-case 4 KiB page-alignment & coalescing-gap expansion per physical span).
inline uint64_t EstimateExtSqePhysicalBytes(const ExtSqePlanItem &pl,
                                            const ProxyExtSessionState &ext) noexcept {
    const auto &cm = pl.cm;
    if (cm.validity_mode == TZDB_VAL_ALL_NULL) return 0ULL;
    constexpr uint64_t kSpanOverhead = kIoAlign4K + kCoalesceMaxGapBytes;
    const ChunkCacheKey key{cm.fd, cm.file_offset};
    uint64_t est = 0ULL;
    if (pl.eff_layout == TZDB_SP_LAYOUT_WHOLE_RG) {
        return IoAlignUp4K(cm.compressed_bytes) + kSpanOverhead;
    }
    if (pl.eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER ||
        pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
        const uint64_t planes = std::max<uint64_t>(1ULL, (cm.subpage_entry.flags >> 8u) & 0xFFu);
        est += planes * (IoAlignUp4K(pl.sp_rows) + kSpanOverhead);
    } else if (pl.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
        est += IoAlignUp4K((static_cast<uint64_t>(pl.sp_rows) + 1ULL) * 4ULL) + kSpanOverhead;
        est += IoAlignUp4K(pl.sqe.byte_length) + kSpanOverhead;
    } else {
        est += IoAlignUp4K(pl.sqe.byte_length) + kSpanOverhead;
    }
    if ((pl.eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER ||
         pl.eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER) &&
        cm.inner_codec != TZDB_INNER_RAW_FIXED && cm.subpage_entry.header_bytes > 0u &&
        ext.inner_hdr_cache.find(key) == ext.inner_hdr_cache.end()) {
        est += IoAlignUp4K(cm.subpage_entry.header_bytes) + kSpanOverhead;
    }
    if (CodecHasTrailingValidityBitmask(cm.inner_codec, cm.validity_mode)) {
        const bool is_outer =
            (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) ||
            (pl.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) ||
            (pl.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT && cm.outer_codec != TENZZA_CODEC_NONE);
        if (is_outer) {
            if (ext.outer_val_cache.find(key) == ext.outer_val_cache.end()) {
                est += IoAlignUp4K(tzdb_valid_bitmask_bytes(cm.row_count) + 64ULL) + kSpanOverhead;
            }
        } else {
            est += IoAlignUp4K(SpValidBitmaskBytes(pl.sp_rows)) + kSpanOverhead;
        }
    }
    return est;
}

enum class Lane3JobKind : uint8_t {
    kExtRead = 0u,
    kLegacyRead = 1u,
    kGdsDone = 2u,
    kUnspill = 3u,
    kBarrier = 4u,
};

struct Lane3Job {
    Lane3JobKind kind = Lane3JobKind::kExtRead;
    uint64_t barrier_id = 0ULL;
    uint32_t io_slab_idx = kProxyInvalidSpanId;
    std::shared_ptr<AlignedIoScratch> bounce_fallback;
    std::vector<ExtSqePlanItem> ext_plans;
    std::vector<ResolvedSpanLoc> p2_res;
    std::vector<MergedPhysicalSpan> p2_merged;

    std::vector<GpuIoSqEntry> legacy_sqes;
    uint64_t legacy_run_start = 0ULL;
    uint64_t legacy_data_prefix = 0ULL;
    std::vector<std::array<uint8_t, 24>> legacy_hdrs;
    std::vector<uint8_t> legacy_has_hdr;
    std::vector<std::vector<uint8_t>> legacy_val_bufs;

    hipEvent_t gds_ev = nullptr;
    std::vector<GpuIoSqEntry> gds_sqes;
    std::vector<uint64_t> gds_bytes;

    std::vector<GpuIoSqEntry> unspill_sqes;
    std::vector<uint32_t> unspill_xfer_slots;
    std::vector<uint64_t> unspill_raw_bytes;
};

struct PendingUnspillBatch {
    hipEvent_t dma_ev = nullptr;
    std::vector<GpuIoSqEntry> sqes;
    std::vector<uint32_t> xfer_slots;
    std::vector<uint64_t> raw_bytes;
};

struct PendingGdsBatch {
    hipEvent_t dma_ev = nullptr;
    std::vector<GpuIoSqEntry> sqes;
    std::vector<uint64_t> bytes;
};

struct SpillWriteJob {
    std::vector<GpuIoSqEntry> sqes;
    std::vector<uint64_t> spill_ids;
    std::vector<uint32_t> xfer_slots;
    hipEvent_t d2h_ev = nullptr;
    ProxyExtSessionState *ext = nullptr;
};

} // namespace tenzza::pipeline::gpu_sched
