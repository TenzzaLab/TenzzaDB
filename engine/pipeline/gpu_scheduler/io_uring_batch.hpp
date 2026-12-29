// SPDX-License-Identifier: Apache-2.0
// Internal Async Batched io_uring Engine & Unified Physical-Span Coalescer
// for the TenzzaDB GPU-Based Scheduler Host I/O Proxy.
// Preserves 4 KiB-aligned O_DIRECT offsets/lengths/buffers with transparent per-span
// EINVAL buffered fallback and exact pread fallback when io_uring is unavailable.
#pragma once

#include "pipeline/gpu_scheduler/ring_protocol.hpp"
#include "pipeline/gpu_scheduler/subpage_decode.hpp"
#include "runtime/gpu_compat.hpp"
#include "tenzza_storage_api.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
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
#else
    bool Init(uint32_t) { return false; }
    void Close() {}
    bool Ready() const noexcept { return false; }
    int ReadSync(int, void *, uint32_t, uint64_t, ssize_t &) { return ENOSYS; }
    template <typename ShouldAbortFn>
    void ReadBatch(std::vector<PhysicalReadReq> &reqs, ShouldAbortFn &&) {
        for (auto &r : reqs) r.err_code = ENOSYS;
    }
#endif
};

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
// alignment), allocates into `scratch`, and executes all merged spans in ONE batched io_uring pass.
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
    if (!scratch.Ensure(static_cast<size_t>(total_buf_bytes))) {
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
        reqs[i].buf = scratch.ptr + m.buf_off;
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

} // namespace tenzza::pipeline::gpu_sched
