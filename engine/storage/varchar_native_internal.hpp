// SPDX-License-Identifier: Apache-2.0
// Internal shared staging pool, pinned double-buffered uploader, and RAII helpers
// for native compressed VARCHAR storage (TENZZA_COL_VARCHAR_NATIVE_COMP).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#pragma once

#include "runtime/fast_pool.hpp"
#include "storage/column_store_internal.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <thread>
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC_RTC__)
#include <emmintrin.h>
#endif

namespace tenzza::storage::internal {

void *TzdbVarcharAsyncBegin(uint32_t max_wave_chunks, void *stream_opaque);
uint32_t *TzdbVarcharAsyncErrDevPtr(void *session_opaque);
void TzdbVarcharAsyncMarkSynced(void *session_opaque);
void TzdbVarcharAsyncDestroy(void *session_opaque);
int32_t TzdbVarcharAsyncEnqueueWave(void *session_opaque, int ring_slot,
                                    const ::TzdbVarcharDecodeChunkDesc *chunks,
                                    uint32_t num_chunks, const uint8_t *d_src_buf,
                                    const uint8_t *h_src_buf, size_t src_total_bytes,
                                    const uint8_t *seg_bw, const uint64_t *seg_packed_off,
                                    uint8_t *d_bytes, size_t bytes_cap, uint32_t *d_dict_ends,
                                    size_t dict_ends_cap, uint8_t *d_packed_base,
                                    uint32_t *d_dict_weights, ::TzdbVarcharDecodedRgMeta *out_rg_meta,
                                    bool weights_prezeroed, bool *out_did_sync);

void WarmupVarcharNativeUploadModule(hipStream_t stream);

static_assert(tenzza::tl::kVNativeEncLocalDict == TENZZA_VNATIVE_SEG_LOCAL_DICT, "enc mismatch");
static_assert(tenzza::tl::kVNativeEncFsst == TENZZA_VNATIVE_SEG_FSST, "enc mismatch");
static_assert(tenzza::tl::kVNativeEncUncompInblock == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK,
              "enc mismatch");
static_assert(tenzza::tl::kVNativeEncFallbackFlat == TENZZA_VNATIVE_SEG_FALLBACK_FLAT, "enc mismatch");
static_assert(tenzza::tl::kVNativeEncDictFsst == TENZZA_VNATIVE_SEG_DICT_FSST, "enc mismatch");
static_assert(tenzza::tl::kVNativeValidAllValid == TENZZA_VALID_ALL_VALID, "valid mismatch");
static_assert(tenzza::tl::kVNativeValidAllNull == TENZZA_VALID_ALL_NULL, "valid mismatch");
static_assert(tenzza::tl::kVNativeValidBitmask == TENZZA_VALID_BITMASK, "valid mismatch");

namespace vnative_detail {

constexpr uint32_t kVNativeMaxSegs = 1u << 20;
constexpr uint32_t kVNativeMaxLocalId = 1u << 28;
constexpr uint32_t kVNativeUploadTileRows = 4096u;

struct VNativeSegTile {
    uint32_t seg_idx;
    uint32_t start; // entry start (for LOCAL_DICT entry pass) or row start
    uint32_t count; // entry count or row count
    uint32_t _pad;
};

struct VNativeOptionalDevicePoolOps {
    using AllocFn = int32_t (*)(uint64_t, void **, int32_t);
    using FreeFn = int32_t (*)(void *, int32_t);
    AllocFn alloc_fn = nullptr;
    FreeFn free_fn = nullptr;
};

const VNativeOptionalDevicePoolOps &GetVNativeOptionalDevicePoolOps();

inline bool TryAllocVNativeViaDevicePool(void **out_ptr, size_t bytes) {
    if (!out_ptr || bytes == 0u) return false;
    *out_ptr = nullptr;
    const auto &ops = GetVNativeOptionalDevicePoolOps();
    if (!ops.alloc_fn || !ops.free_fn) return false;
    void *p = nullptr;
    if (ops.alloc_fn(static_cast<uint64_t>(bytes), &p, 0) == 0 && p != nullptr) {
        *out_ptr = p;
        return true;
    }
    return false;
}

inline void FreeVNativeViaDevicePool(void *ptr) {
    if (!ptr) return;
    const auto &ops = GetVNativeOptionalDevicePoolOps();
    if (ops.free_fn) {
        (void)ops.free_fn(ptr, 0);
    } else {
        (void)hipFree(ptr);
    }
}

// Temporary GPU allocation RAII guard routed through DevicePool (freed strictly outside Store().mu).
struct TempGpuBuf {
    void *ptr = nullptr;
    size_t bytes = 0u;
    bool from_pool = false;
    hipStream_t sync_stream = nullptr;
    void Reset() {
        if (ptr) {
            if (sync_stream) (void)hipStreamSynchronize(sync_stream);
            if (from_pool) FreeVNativeViaDevicePool(ptr);
            else (void)hipFree(ptr);
            ptr = nullptr;
            bytes = 0u;
            from_pool = false;
            sync_stream = nullptr;
        }
    }
    ~TempGpuBuf() { Reset(); }
    template <class T>
    bool Alloc(size_t count, const void *protect = nullptr) {
        Reset();
        const size_t need = std::max<size_t>(16u, Align256(count * sizeof(T)));
        void *tp = nullptr;
        if (TryAllocVNativeViaDevicePool(&tp, need)) {
            ptr = tp;
            bytes = need;
            from_pool = true;
            return true;
        }
        T *p = nullptr;
        if (!StoreAllocWithEvict(&p, need, protect)) return false;
        ptr = p;
        bytes = need;
        from_pool = false;
        return true;
    }
    template <class T>
    T *As() const {
        return static_cast<T *>(ptr);
    }
};

struct UploadSpan {
    const void *src = nullptr;
    size_t len = 0u;
    size_t dst_off = 0u;
};

struct StagingCopyPiece {
    const uint8_t *src = nullptr;
    size_t buf_off = 0u;
    size_t len = 0u;
    size_t gap_off = 0u;
    size_t gap_len = 0u;
    size_t byte_prefix = 0u;
};

// Persistent reusable host staging thread pool (zero per-chunk std::thread spawn overhead).
// Intentionally immortal singleton so process teardown never races with detached worker threads.
class StagingCopyPool {
public:
    static StagingCopyPool &Instance();

    static unsigned ResolveThreadCount() {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0u) hw = 4u;
        unsigned cap = 4u;
        if (const char *env = std::getenv("TENZZA_MAX_CPU_THREADS")) {
            const long v = std::strtol(env, nullptr, 10);
            if (v >= 1L && v <= 32L) cap = std::min<unsigned>(8u, static_cast<unsigned>(v));
        }
        return std::max<unsigned>(1u, std::min<unsigned>(cap, hw));
    }

    void CopyPiecesParallel(uint8_t *dst_buf, const StagingCopyPiece *pieces, size_t num_pieces,
                            size_t total_copy_bytes) {
        if (num_pieces == 0u || total_copy_bytes == 0u) return;
        const unsigned max_t = ResolveThreadCount();
        const unsigned want_t = std::min<unsigned>(
            max_t,
            static_cast<unsigned>(std::max<size_t>(1u, total_copy_bytes / (512u << 10))));
        if (want_t <= 1u) {
            CopyRange(dst_buf, pieces, num_pieces, 0u, total_copy_bytes);
            return;
        }
        std::unique_lock<std::mutex> call_lk(call_mu_, std::try_to_lock);
        if (!call_lk.owns_lock()) {
            // Another concurrent uploader is already saturating the worker pool.
            CopyRange(dst_buf, pieces, num_pieces, 0u, total_copy_bytes);
            return;
        }
        EnsureWorkers(max_t - 1u);
        const unsigned active_workers = std::min<unsigned>(want_t - 1u, num_workers_);
        const unsigned total_t = active_workers + 1u;
        if (active_workers == 0u) {
            CopyRange(dst_buf, pieces, num_pieces, 0u, total_copy_bytes);
            return;
        }

        const size_t per_t = (total_copy_bytes + total_t - 1u) / total_t;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_dst_ = dst_buf;
            cur_pieces_ = pieces;
            cur_num_pieces_ = num_pieces;
            cur_total_bytes_ = total_copy_bytes;
            cur_per_t_ = per_t;
            cur_active_workers_ = active_workers;
            done_count_.store(0u, std::memory_order_relaxed);
            gen_atomic_.fetch_add(1ULL, std::memory_order_release);
        }
        cv_start_.notify_all();

        // Caller thread executes slice 0 [0, min(per_t, total_copy_bytes)).
        const size_t my_hi = std::min<size_t>(per_t, total_copy_bytes);
        CopyRange(dst_buf, pieces, num_pieces, 0u, my_hi);

        // Adaptive spin wait (zero futex wake latency during back-to-back 16 MiB chunks).
        for (unsigned sp = 0u; sp < 4096u; ++sp) {
            if (done_count_.load(std::memory_order_acquire) >= active_workers) return;
            CpuPause();
        }
        if (done_count_.load(std::memory_order_acquire) < active_workers) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() {
                return done_count_.load(std::memory_order_acquire) >= active_workers;
            });
        }
    }

private:
    static inline void CpuPause() {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC_RTC__) && defined(__SSE2__)
        _mm_pause();
#endif
    }

    static void CopyRange(uint8_t *dst_buf, const StagingCopyPiece *pieces, size_t num_pieces,
                          size_t lo, size_t hi) {
        if (lo >= hi || num_pieces == 0u) return;
        // Binary search for the first piece with byte_prefix + len > lo.
        size_t l = 0u, r = num_pieces;
        while (l < r) {
            const size_t m = l + ((r - l) >> 1u);
            if (pieces[m].byte_prefix + pieces[m].len <= lo) l = m + 1u;
            else r = m;
        }
        for (size_t idx = l; idx < num_pieces; ++idx) {
            const StagingCopyPiece &pc = pieces[idx];
            if (pc.byte_prefix >= hi) break;
            if (pc.gap_len > 0u && pc.byte_prefix >= lo && pc.byte_prefix < hi) {
                std::memset(dst_buf + pc.gap_off, 0, pc.gap_len);
            }
            const size_t seg_lo = (lo > pc.byte_prefix) ? (lo - pc.byte_prefix) : 0u;
            const size_t seg_hi =
                (hi < pc.byte_prefix + pc.len) ? (hi - pc.byte_prefix) : pc.len;
            if (seg_hi > seg_lo) {
                std::memcpy(dst_buf + pc.buf_off + seg_lo, pc.src + seg_lo, seg_hi - seg_lo);
            }
        }
    }

    void EnsureWorkers(unsigned target_workers) {
        if (workers_ready_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (workers_ready_.load(std::memory_order_relaxed)) return;
        num_workers_ = target_workers;
        for (unsigned w = 0u; w < num_workers_; ++w) {
            std::thread([this, w]() { WorkerLoop(w); }).detach();
        }
        workers_ready_.store(true, std::memory_order_release);
    }

    void WorkerLoop(unsigned worker_idx) {
        uint64_t seen_gen = 0ULL;
        while (true) {
            uint64_t next_gen = seen_gen;
            for (unsigned sp = 0u; sp < 4096u; ++sp) {
                next_gen = gen_atomic_.load(std::memory_order_acquire);
                if (next_gen != seen_gen) break;
                CpuPause();
            }
            uint8_t *dst = nullptr;
            const StagingCopyPiece *pieces = nullptr;
            size_t num_pieces = 0u;
            size_t total_bytes = 0u;
            size_t per_t = 0u;
            unsigned active_workers = 0u;
            if (next_gen == seen_gen) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() {
                    return gen_atomic_.load(std::memory_order_acquire) != seen_gen;
                });
                seen_gen = gen_atomic_.load(std::memory_order_relaxed);
                dst = cur_dst_;
                pieces = cur_pieces_;
                num_pieces = cur_num_pieces_;
                total_bytes = cur_total_bytes_;
                per_t = cur_per_t_;
                active_workers = cur_active_workers_;
            } else {
                seen_gen = next_gen;
                dst = cur_dst_;
                pieces = cur_pieces_;
                num_pieces = cur_num_pieces_;
                total_bytes = cur_total_bytes_;
                per_t = cur_per_t_;
                active_workers = cur_active_workers_;
            }
            if (worker_idx < active_workers) {
                const size_t slice_idx = static_cast<size_t>(worker_idx) + 1u;
                const size_t lo = std::min<size_t>(slice_idx * per_t, total_bytes);
                const size_t hi = std::min<size_t>((slice_idx + 1u) * per_t, total_bytes);
                CopyRange(dst, pieces, num_pieces, lo, hi);
                if (done_count_.fetch_add(1u, std::memory_order_acq_rel) + 1u >= active_workers) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::atomic<bool> workers_ready_{false};
    std::atomic<unsigned> done_count_{0u};
    std::atomic<uint64_t> gen_atomic_{0ULL};
    unsigned num_workers_ = 0u;
    uint8_t *cur_dst_ = nullptr;
    const StagingCopyPiece *cur_pieces_ = nullptr;
    size_t cur_num_pieces_ = 0u;
    size_t cur_total_bytes_ = 0u;
    size_t cur_per_t_ = 0u;
    unsigned cur_active_workers_ = 0u;
};

// Ping-pong 2 x 16 MiB double-buffered pinned H2D uploader holding strictly ONE PinnedSlotLease.
// Overlaps multi-threaded CPU staging into half (cur ^ 1) concurrently with PCIe DMA of half (cur).
class PinnedStreamUploader {
public:
    explicit PinnedStreamUploader(tenzza::runtime::fast_pool::PinnedSlotLease &lease) : lease_(lease) {
        buf_[0] = lease_.pinned;
        buf_[1] = lease_.pinned;
        ev_[0] = lease_.event;
        ev_[1] = nullptr;
        half_bytes_ = lease_.bytes;
        if (lease_.bytes >= 131072u) {
            hipEvent_t e1 = nullptr;
            if (hipEventCreateWithFlags(&e1, hipEventDisableTiming) == hipSuccess && e1) {
                ev1_owned_ = e1;
                ev_[1] = e1;
                half_bytes_ = (lease_.bytes / 2u) & ~size_t(255u);
                buf_[1] = lease_.pinned + half_bytes_;
                double_buf_ = true;
            } else {
                (void)hipGetLastError();
            }
        }
    }

    ~PinnedStreamUploader() {
        (void)SyncAll();
        if (ev1_owned_) {
            (void)hipEventDestroy(ev1_owned_);
            ev1_owned_ = nullptr;
        }
    }

    PinnedStreamUploader(const PinnedStreamUploader &) = delete;
    PinnedStreamUploader &operator=(const PinnedStreamUploader &) = delete;

    bool BeginTarget(void *d_target) {
        if (!Flush()) return false;
        dst_base_ = static_cast<uint8_t *>(d_target);
        dst_cursor_ = 0u;
        return true;
    }

    // Uploads sorted non-overlapping spans into a single device allocation `d_target`.
    // Dispatches multi-threaded host staging into the ping-pong pinned half-buffer for large uploads
    // while strictly preserving cross-allocation DMA boundaries via BeginTarget() + Flush().
    bool UploadSpans(void *d_target, const UploadSpan *spans, size_t count, size_t total_len) {
        if (!BeginTarget(d_target)) return false;
        if (count == 0u || total_len == 0u) return true;
        if (total_len < (4ULL << 20) || !double_buf_ || half_bytes_ < (2ULL << 20)) {
            for (size_t i = 0u; i < count; ++i) {
                if (spans[i].len > 0u && !Append(spans[i].src, spans[i].len, spans[i].dst_off)) {
                    return false;
                }
            }
            return Flush();
        }

        auto &pool = StagingCopyPool::Instance();
        std::vector<StagingCopyPiece> pieces;
        pieces.reserve(256u);
        size_t s_idx = 0u;
        size_t s_pos = 0u;

        while (s_idx < count) {
            while (s_idx < count && s_pos >= spans[s_idx].len) {
                ++s_idx;
                s_pos = 0u;
            }
            if (s_idx >= count) break;
            if (!spans[s_idx].src) return false;

            const size_t chunk_dst = spans[s_idx].dst_off + s_pos;
            size_t buf_used = 0u;
            size_t copy_bytes = 0u;
            pieces.clear();

            while (s_idx < count && buf_used < half_bytes_) {
                const UploadSpan &sp = spans[s_idx];
                if (s_pos >= sp.len) {
                    ++s_idx;
                    s_pos = 0u;
                    continue;
                }
                if (!sp.src) return false;
                const size_t cur_dst = sp.dst_off + s_pos;
                const size_t expected = chunk_dst + buf_used;
                size_t gap = 0u;
                if (cur_dst != expected) {
                    if (cur_dst > expected) {
                        const size_t diff = cur_dst - expected;
                        if (diff <= 256u && buf_used + diff < half_bytes_) {
                            gap = diff;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                const size_t gap_off = buf_used;
                buf_used += gap;
                const size_t space = half_bytes_ - buf_used;
                const size_t rem = sp.len - s_pos;
                const size_t take = std::min(rem, space);
                pieces.push_back({static_cast<const uint8_t *>(sp.src) + s_pos, buf_used, take,
                                  gap_off, gap, copy_bytes});
                buf_used += take;
                copy_bytes += take;
                s_pos += take;
                if (s_pos == sp.len) {
                    ++s_idx;
                    s_pos = 0u;
                }
            }

            if (buf_used > 0u) {
                if (!WaitCurrentHalf()) return false;
                pool.CopyPiecesParallel(buf_[cur_], pieces.data(), pieces.size(), copy_bytes);
                dst_cursor_ = chunk_dst;
                buf_used_ = buf_used;
                if (!Flush()) return false;
            }
        }
        return true;
    }

    bool Append(const void *src, size_t len, size_t dst_offset) {
        if (len == 0u) return true;
        if (!dst_base_ || !src) return false;
        const size_t expected = dst_cursor_ + buf_used_;
        if (dst_offset != expected) {
            if (dst_offset > expected) {
                const size_t gap = dst_offset - expected;
                if (gap <= 256u && buf_used_ + gap <= half_bytes_) {
                    if (buf_used_ == 0u && !WaitCurrentHalf()) return false;
                    std::memset(buf_[cur_] + buf_used_, 0, gap);
                    buf_used_ += gap;
                } else {
                    if (!Flush()) return false;
                    dst_cursor_ = dst_offset;
                }
            } else {
                if (!Flush()) return false;
                dst_cursor_ = dst_offset;
            }
        }
        const uint8_t *p = static_cast<const uint8_t *>(src);
        while (len > 0u) {
            if (buf_used_ == half_bytes_) {
                if (!Flush()) return false;
            }
            if (buf_used_ == 0u && !WaitCurrentHalf()) return false;
            const size_t space = half_bytes_ - buf_used_;
            const size_t take = std::min(len, space);
            std::memcpy(buf_[cur_] + buf_used_, p, take);
            buf_used_ += take;
            p += take;
            len -= take;
        }
        return true;
    }

    bool Flush() {
        if (buf_used_ == 0u) return true;
        if (hipMemcpyAsync(dst_base_ + dst_cursor_, buf_[cur_], buf_used_,
                           hipMemcpyHostToDevice, lease_.stream) != hipSuccess ||
            hipEventRecord(ev_[cur_], lease_.stream) != hipSuccess) {
            return false;
        }
        in_flight_[cur_] = true;
        dst_cursor_ += buf_used_;
        buf_used_ = 0u;
        if (double_buf_) {
            cur_ ^= 1u;
            return true;
        }
        return WaitCurrentHalf();
    }

    bool SyncAll() {
        bool ok = true;
        for (int i = 0; i < 2; ++i) {
            if (in_flight_[i]) {
                if (hipEventSynchronize(ev_[i]) != hipSuccess) ok = false;
                in_flight_[i] = false;
            }
        }
        return ok;
    }

    void MarkStreamSynced() {
        in_flight_[0] = false;
        in_flight_[1] = false;
    }

private:
    bool WaitCurrentHalf() {
        if (in_flight_[cur_]) {
            if (hipEventSynchronize(ev_[cur_]) != hipSuccess) return false;
            in_flight_[cur_] = false;
        }
        return true;
    }

    tenzza::runtime::fast_pool::PinnedSlotLease &lease_;
    uint8_t *buf_[2]{nullptr, nullptr};
    hipEvent_t ev_[2]{nullptr, nullptr};
    hipEvent_t ev1_owned_ = nullptr;
    bool in_flight_[2]{false, false};
    bool double_buf_ = false;
    uint32_t cur_ = 0u;
    size_t half_bytes_ = 0u;
    uint8_t *dst_base_ = nullptr;
    size_t dst_cursor_ = 0u;
    size_t buf_used_ = 0u;
};

} // namespace vnative_detail
} // namespace tenzza::storage::internal
