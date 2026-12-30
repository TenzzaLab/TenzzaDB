// SPDX-License-Identifier: Apache-2.0
// Native compressed fixed-width column upload engine (DuckDB segments & batch .tzdb -> TENZZA_COL_FIXED_COMP):
//   - GPU RLE prefix sum + PinnedRingPool async staging + batch TZDB decoded segment min/max
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/fixed_comp_internal.hpp"
#include "runtime/fast_pool.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <thread>

namespace tenzza::storage::internal {
namespace {
using namespace fixed_comp_detail;

// ============================================================================
// 2. Upload Engine: GPU RLE Prefix Sum + PinnedRingPool Async Staging
// ============================================================================

__global__ void BuildRlePrefixKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                     const uint8_t *__restrict__ d_payload,
                                     const uint32_t *__restrict__ d_rle_seg_ids,
                                     uint32_t num_rle_segs,
                                     uint32_t *__restrict__ d_rle_prefix) {
    __shared__ uint32_t s_scan[256];
    const uint32_t tx = threadIdx.x;
    for (uint32_t idx = blockIdx.x; idx < num_rle_segs; idx += gridDim.x) {
        const FixedCompSegDesc seg = d_segs[d_rle_seg_ids[idx]];
        const uint32_t E = seg.entry_count;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        uint32_t *out_prefix = d_rle_prefix + seg.rle_prefix_off;

        uint32_t carry = 0u;
        for (uint32_t base = 0u; base < E; base += 256u) {
            const uint32_t k = base + tx;
            const uint32_t rl =
                (k < E) ? static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u)) : 0u;
            s_scan[tx] = rl;
            __syncthreads();
            for (uint32_t off = 1u; off < 256u; off <<= 1u) {
                const uint32_t add = (tx >= off) ? s_scan[tx - off] : 0u;
                __syncthreads();
                s_scan[tx] += add;
                __syncthreads();
            }
            if (k < E) {
                // Exclusive prefix sum: prefix[k] = sum(rl[0..k-1]); safely handles rl == 0.
                out_prefix[k] = carry + (s_scan[tx] - rl);
            }
            carry += s_scan[255u];
            __syncthreads();
        }
        if (tx == 0u) {
            out_prefix[E] = carry;
        }
        __syncthreads();
    }
}


class StagingCopyPool {
public:
    StagingCopyPool() {
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned nw = std::min<unsigned>(5u, (hw > 1u) ? (hw - 1u) : 1u);
        workers_.reserve(nw);
        for (unsigned i = 0u; i < nw; ++i) {
            workers_.emplace_back([this]() { WorkerLoop(); });
        }
    }

    ~StagingCopyPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    uint32_t TotalThreads() const { return static_cast<uint32_t>(workers_.size() + 1u); }

    void Run(uint32_t total_tasks, void (*fn)(const void *, uint32_t), const void *ctx) {
        if (total_tasks == 0u) return;
        if (total_tasks == 1u) {
            fn(ctx, 0u);
            return;
        }
        Job job;
        job.fn = fn;
        job.ctx = ctx;
        job.total = total_tasks;
        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_.push_back(&job);
        }
        cv_work_.notify_all();

        uint32_t local_done = 0u;
        for (;;) {
            const uint32_t idx = job.next.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= total_tasks) break;
            fn(ctx, idx);
            ++local_done;
        }

        std::unique_lock<std::mutex> lk(mu_);
        job.done += local_done;
        auto it = std::find(jobs_.begin(), jobs_.end(), &job);
        if (it != jobs_.end()) jobs_.erase(it);
        cv_done_.wait(lk, [&]() { return job.done == job.total && job.active_workers == 0u; });
    }

private:
    struct Job {
        void (*fn)(const void *, uint32_t) = nullptr;
        const void *ctx = nullptr;
        uint32_t total = 0u;
        std::atomic<uint32_t> next{0u};
        uint32_t done = 0u;
        uint32_t active_workers = 0u;
    };

    void WorkerLoop() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            Job *picked = nullptr;
            cv_work_.wait(lk, [&]() {
                if (stop_) return true;
                for (Job *j : jobs_) {
                    if (j->next.load(std::memory_order_relaxed) < j->total) {
                        picked = j;
                        return true;
                    }
                }
                return false;
            });
            if (stop_ && !picked) return;
            if (!picked) continue;
            picked->active_workers += 1u;
            lk.unlock();

            uint32_t local_done = 0u;
            for (;;) {
                const uint32_t idx = picked->next.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= picked->total) break;
                picked->fn(picked->ctx, idx);
                ++local_done;
            }

            lk.lock();
            picked->done += local_done;
            picked->active_workers -= 1u;
            if (picked->done == picked->total && picked->active_workers == 0u) {
                cv_done_.notify_all();
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::deque<Job *> jobs_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
};

static StagingCopyPool &GetStagingCopyPool() {
    static StagingCopyPool pool;
    return pool;
}

struct PayloadStageSpan {
    uint64_t off = 0ULL;
    const uint8_t *src = nullptr;
    uint32_t copy_bytes = 0u;
    uint32_t pad_bytes = 0u;
};

struct ParallelWindowCtx {
    const PayloadStageSpan *spans = nullptr;
    size_t num_spans = 0u;
    uint8_t *dst_half = nullptr;
    uint64_t win_start = 0ULL;
    size_t win_len = 0u;
    uint32_t num_chunks = 1u;
};

static void StageWindowChunkWorker(const void *vctx, uint32_t chunk_idx) {
    const auto &c = *static_cast<const ParallelWindowCtx *>(vctx);
    const uint64_t win_end = c.win_start + static_cast<uint64_t>(c.win_len);
    const uint64_t raw_lo =
        c.win_start + (static_cast<uint64_t>(c.win_len) * static_cast<uint64_t>(chunk_idx)) /
                          static_cast<uint64_t>(c.num_chunks);
    const uint64_t raw_hi =
        c.win_start + (static_cast<uint64_t>(c.win_len) * static_cast<uint64_t>(chunk_idx + 1u)) /
                          static_cast<uint64_t>(c.num_chunks);
    const uint64_t c_lo =
        (chunk_idx == 0u) ? c.win_start : std::max<uint64_t>(c.win_start, raw_lo & ~63ULL);
    const uint64_t c_hi = (chunk_idx + 1u == c.num_chunks)
                              ? win_end
                              : std::max<uint64_t>(c.win_start, raw_hi & ~63ULL);
    if (c_lo >= c_hi || c.num_spans == 0u) return;

    // Locate first span whose range can overlap c_lo (spans are sorted and contiguous).
    size_t lo = 0u;
    size_t hi = c.num_spans;
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1u);
        if (c.spans[mid].off <= c_lo) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    size_t idx = (lo > 0u) ? (lo - 1u) : 0u;
    while (idx < c.num_spans && c.spans[idx].off < c_hi) {
        const PayloadStageSpan &sp = c.spans[idx];
        const uint64_t s_off = sp.off;
        const uint64_t s_copy_end = s_off + static_cast<uint64_t>(sp.copy_bytes);
        const uint64_t s_pad_end = s_copy_end + static_cast<uint64_t>(sp.pad_bytes);
        const uint64_t cp_lo = std::max<uint64_t>(c_lo, s_off);
        const uint64_t cp_hi = std::min<uint64_t>(c_hi, s_copy_end);
        if (cp_lo < cp_hi) {
            std::memcpy(c.dst_half + static_cast<size_t>(cp_lo - c.win_start),
                        sp.src + static_cast<size_t>(cp_lo - s_off),
                        static_cast<size_t>(cp_hi - cp_lo));
        }
        const uint64_t pd_lo = std::max<uint64_t>(c_lo, s_copy_end);
        const uint64_t pd_hi = std::min<uint64_t>(c_hi, s_pad_end);
        if (pd_lo < pd_hi) {
            std::memset(c.dst_half + static_cast<size_t>(pd_lo - c.win_start), 0,
                        static_cast<size_t>(pd_hi - pd_lo));
        }
        ++idx;
    }
}

// Coalesced 2 x 16 MiB ping-pong double-buffered H2D stager inside ONE PinnedSlotLease
// (<= 32 MiB/slot, strictly outside ExecContextSlot). Contiguous segment payloads are coalesced into
// ONE hipMemcpyAsync per half-buffer; half A transfers over PCIe while CPU stages half B,
// synchronizing only when reusing an in-flight half.
struct PinnedStager {
    tenzza::runtime::fast_pool::PinnedSlotLease &slot;
    hipEvent_t ev_other = nullptr;
    bool own_ev_other = false;
    size_t half_bytes = 0u;
    uint8_t *buf[2]{nullptr, nullptr};
    hipEvent_t ev[2]{nullptr, nullptr};
    bool inflight[2]{false, false};
    int cur = 0;
    size_t used = 0u;
    const void *run_alloc_base = nullptr;
    uint8_t *run_d_dst = nullptr;
    size_t run_stage_off = 0u;
    size_t run_len = 0u;

    explicit PinnedStager(tenzza::runtime::fast_pool::PinnedSlotLease &s) : slot(s) {
        ev[0] = slot.event;
        if (slot.bytes >= 65536u &&
            hipEventCreateWithFlags(&ev_other, hipEventDisableTiming) == hipSuccess) {
            own_ev_other = true;
            ev[1] = ev_other;
            half_bytes = (slot.bytes >> 1u) & ~static_cast<size_t>(255u);
            buf[0] = slot.pinned;
            buf[1] = slot.pinned + half_bytes;
        } else {
            ev[1] = slot.event;
            half_bytes = slot.bytes;
            buf[0] = slot.pinned;
            buf[1] = slot.pinned;
        }
    }

    ~PinnedStager() {
        if (own_ev_other && ev_other) {
            if (inflight[1]) {
                (void)hipEventSynchronize(ev_other);
            }
            (void)hipEventDestroy(ev_other);
        }
    }

    bool FlushRun() {
        if (run_len == 0u) return true;
        if (hipMemcpyAsync(run_d_dst, buf[cur] + run_stage_off, run_len, hipMemcpyHostToDevice,
                           slot.stream) != hipSuccess) {
            return false;
        }
        run_alloc_base = nullptr;
        run_d_dst = nullptr;
        run_stage_off = 0u;
        run_len = 0u;
        return true;
    }

    bool FlipHalf() {
        if (!FlushRun()) return false;
        if (used > 0u) {
            if (hipEventRecord(ev[cur], slot.stream) != hipSuccess) return false;
            inflight[cur] = true;
        }
        if (own_ev_other) {
            cur ^= 1;
        }
        if (inflight[cur]) {
            if (hipEventSynchronize(ev[cur]) != hipSuccess) return false;
            inflight[cur] = false;
        }
        used = 0u;
        run_alloc_base = nullptr;
        run_d_dst = nullptr;
        run_stage_off = 0u;
        run_len = 0u;
        return true;
    }

    bool FlushAll() { return FlushRun(); }

    // Parallelizes contiguous segment staging into each ping-pong half-buffer across reusable
    // CPU workers while preserving strict single-allocation (`alloc_base`) H2D coalescing safety.
    bool StageParallelContiguous(const void *alloc_base, uint8_t *d_base,
                                 const PayloadStageSpan *spans, size_t num_spans,
                                 uint64_t total_bytes) {
        if (total_bytes == 0ULL || num_spans == 0u) return true;
        if (used > 0u) {
            if (!FlipHalf()) return false;
        }
        auto &pool = GetStagingCopyPool();
        const uint32_t max_chunks = pool.TotalThreads();
        uint64_t win_start = 0ULL;
        while (win_start < total_bytes) {
            const size_t win_len =
                static_cast<size_t>(std::min<uint64_t>(half_bytes, total_bytes - win_start));
            ParallelWindowCtx ctx;
            ctx.spans = spans;
            ctx.num_spans = num_spans;
            ctx.dst_half = buf[cur];
            ctx.win_start = win_start;
            ctx.win_len = win_len;
            ctx.num_chunks = (win_len >= (1ULL << 20)) ? max_chunks : 1u;
            if (ctx.num_chunks > 1u) {
                pool.Run(ctx.num_chunks, StageWindowChunkWorker, &ctx);
            } else {
                StageWindowChunkWorker(&ctx, 0u);
            }
            run_alloc_base = alloc_base;
            run_d_dst = d_base + win_start;
            run_stage_off = 0u;
            run_len = win_len;
            used = win_len;
            win_start += static_cast<uint64_t>(win_len);
            if (win_start < total_bytes) {
                if (!FlipHalf()) return false;
            }
        }
        return true;
    }

    // Coalesces contiguous H2D copies strictly within the same hipMalloc allocation (`alloc_base`).
    // Never merges across distinct device allocations even when their virtual addresses are adjacent.
    bool StageAndCopy(const void *alloc_base, void *d_dst, const void *h_src, size_t copy_bytes,
                      size_t pad_zero_bytes = 0u) {
        const size_t total = copy_bytes + pad_zero_bytes;
        if (total == 0u) return true;
        const uint8_t *src = static_cast<const uint8_t *>(h_src);
        uint8_t *dst = static_cast<uint8_t *>(d_dst);
        if (total <= half_bytes) {
            if (used + total > half_bytes) {
                if (!FlipHalf()) return false;
            }
            uint8_t *stage = buf[cur] + used;
            if (copy_bytes > 0u) std::memcpy(stage, src, copy_bytes);
            if (pad_zero_bytes > 0u) std::memset(stage + copy_bytes, 0, pad_zero_bytes);
            if (run_len > 0u && run_alloc_base == alloc_base && run_d_dst + run_len == dst) {
                run_len += total;
            } else {
                if (!FlushRun()) return false;
                run_alloc_base = alloc_base;
                run_d_dst = dst;
                run_stage_off = used;
                run_len = total;
            }
            used += total;
            return true;
        }
        // Oversized single buffer (> half_bytes): stream through ping-pong halves!
        size_t off = 0u;
        while (off < copy_bytes) {
            const size_t chunk = std::min<size_t>(half_bytes, copy_bytes - off);
            if (!StageAndCopy(alloc_base, dst + off, src + off, chunk, 0u)) return false;
            off += chunk;
        }
        size_t pad_rem = pad_zero_bytes;
        size_t pad_off = copy_bytes;
        while (pad_rem > 0u) {
            const size_t chunk = std::min<size_t>(half_bytes, pad_rem);
            if (!StageAndCopy(alloc_base, dst + pad_off, nullptr, 0u, chunk)) return false;
            pad_off += chunk;
            pad_rem -= chunk;
        }
        return true;
    }
};

static std::shared_ptr<GpuFixedCompCol> BuildFixedCompCol(
    const TenzzaFixedCompSegInput *segs, uint32_t num_segs, uint64_t total_rows,
    int32_t src_width_bytes, int32_t is_signed_i, int32_t has_null_i,
    uint64_t allowed_base_row = 0ULL) {
    if (!segs || num_segs == 0u || total_rows == 0ULL) return nullptr;
    if (src_width_bytes != 1 && src_width_bytes != 2 && src_width_bytes != 4 &&
        src_width_bytes != 8) {
        return nullptr;
    }
    if (!EnsureDevice0()) return nullptr;

    auto col = std::make_shared<GpuFixedCompCol>();
    col->total_rows = total_rows;
    col->src_width = static_cast<uint8_t>(src_width_bytes);
    col->is_signed = (is_signed_i != 0);

    col->h_segs.reserve(num_segs);
    col->h_seg_min.reserve(num_segs);
    col->h_seg_max.reserve(num_segs);

    std::vector<uint32_t> src_indices;
    src_indices.reserve(num_segs);
    std::vector<uint32_t> rle_seg_ids;

    uint64_t payload_cursor = 0ULL;
    uint64_t valid_cursor = 0ULL;
    uint64_t rle_prefix_cursor = 0ULL;
    uint64_t accum_rows = 0ULL;
    uint64_t rle_nonnull_rows = 0ULL;

    bool any_seg_has_null = (has_null_i != 0);
    bool any_nonnull_seg = false;
    bool all_nonnull_have_minmax = true;
    bool all_bp_supported = true;
    bool any_delta_for = false;
    int64_t gmin = std::numeric_limits<int64_t>::max();
    int64_t gmax = std::numeric_limits<int64_t>::min();

    uint64_t base_row = 0ULL;
    bool base_row_set = false;

    for (uint32_t i = 0u; i < num_segs; ++i) {
        const TenzzaFixedCompSegInput &in = segs[i];
        if (in.row_count == 0u) continue;
        if (!base_row_set) {
            base_row = in.row_start;
            if (base_row != 0ULL && base_row != allowed_base_row) return nullptr;
            base_row_set = true;
        }
        if (in.row_start != base_row + accum_rows) return nullptr;

        const uint8_t w = (in.src_width != 0u) ? in.src_width : col->src_width;
        if (w != 1u && w != 2u && w != 4u && w != 8u) return nullptr;

        FixedCompSegDesc d{};
        d.row_start = accum_rows; // always normalized 0-based within this GpuFixedCompCol
        d.row_count = in.row_count;
        d.encoding = in.encoding;
        d.src_width = w;
        d.is_signed = (in.is_signed != 0u) ? 1u : 0u;
        d.seg_has_null = (in.seg_has_null != 0u) ? 1u : 0u;
        d.valid_kind = in.valid_kind;
        d.const_val = in.const_val;

        // Validate validity descriptor
        if (d.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL) {
            d.valid_kind = TENZZA_VALID_ALL_NULL;
            d.seg_has_null = 1u;
        } else if (d.valid_kind == TENZZA_VALID_ALL_NULL) {
            d.seg_has_null = 1u;
        } else if (d.valid_kind == TENZZA_VALID_BITMASK) {
            const uint64_t need_valid = ((static_cast<uint64_t>(d.row_count) + 63ULL) / 64ULL) * 8ULL;
            if (!in.valid_bits_ptr || static_cast<uint64_t>(in.valid_bytes) < need_valid) {
                return nullptr;
            }
            d.seg_has_null = 1u;
            d.valid_off = valid_cursor;
            d.valid_bytes = static_cast<uint32_t>(need_valid);
            valid_cursor += (need_valid + 7ULL) & ~7ULL;
        } else if (d.valid_kind != TENZZA_VALID_ALL_VALID) {
            return nullptr;
        }
        if (d.seg_has_null != 0u) any_seg_has_null = true;

        // Validate encoding & payload bounds
        if (d.encoding == TENZZA_FIXED_SEG_CONST_VAL || d.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL) {
            d.payload_off = 0ULL;
            d.payload_bytes = 0u;
        } else if (d.encoding == TENZZA_FIXED_SEG_RLE) {
            if (!in.payload_ptr || in.payload_bytes < 8u || in.aux_off < 8u ||
                in.aux_off > in.payload_bytes || in.entry_count == 0u) {
                return nullptr;
            }
            if ((in.aux_off - 8u) / w < in.entry_count) return nullptr;
            if ((in.payload_bytes - in.aux_off) / sizeof(uint16_t) < in.entry_count) return nullptr;
            if (rle_prefix_cursor + static_cast<uint64_t>(in.entry_count) + 1ULL >
                static_cast<uint64_t>(UINT32_MAX)) {
                return nullptr;
            }
            d.payload_off = payload_cursor; // 256B aligned => payload_off + 8 is always 8B aligned
            d.payload_bytes = in.payload_bytes;
            d.aux_off = in.aux_off;
            d.entry_count = in.entry_count;
            d.rle_prefix_off = static_cast<uint32_t>(rle_prefix_cursor);
            rle_prefix_cursor += static_cast<uint64_t>(in.entry_count) + 1ULL;
            payload_cursor += Align256(static_cast<size_t>(in.payload_bytes));
            rle_seg_ids.push_back(static_cast<uint32_t>(col->h_segs.size()));
        } else if (d.encoding == TENZZA_FIXED_SEG_BITPACKING) {
            const uint32_t expected_groups = (d.row_count + kBpGroupSize - 1u) / kBpGroupSize;
            const uint32_t groups = (in.entry_count != 0u) ? in.entry_count : expected_groups;
            if (!in.payload_ptr || in.payload_bytes < 8u || in.aux_off < 8u ||
                in.aux_off > in.payload_bytes || groups != expected_groups ||
                in.aux_off < 8u + groups * 4u) {
                return nullptr;
            }
            d.payload_off = payload_cursor;
            d.payload_bytes = in.payload_bytes;
            d.aux_off = in.aux_off;
            d.entry_count = groups;
            payload_cursor += Align256(static_cast<size_t>(in.payload_bytes));
            const auto *bp_base = static_cast<const uint8_t *>(in.payload_ptr);
            for (uint32_t g = 0u; g < groups; ++g) {
                const uint32_t need_off = (g + 1u) * 4u;
                if (d.aux_off < need_off || d.aux_off > d.payload_bytes) {
                    all_bp_supported = false;
                    break;
                }
                const uint8_t *mp = bp_base + (d.aux_off - need_off);
                const uint32_t enc = static_cast<uint32_t>(mp[0]) |
                                     (static_cast<uint32_t>(mp[1]) << 8u) |
                                     (static_cast<uint32_t>(mp[2]) << 16u) |
                                     (static_cast<uint32_t>(mp[3]) << 24u);
                const uint8_t mode = static_cast<uint8_t>(enc >> 24u);
                if (mode == TENZZA_BP_DELTA_FOR) {
                    any_delta_for = true;
                }
                if (mode != TENZZA_BP_CONSTANT && mode != TENZZA_BP_CONSTANT_DELTA &&
                    mode != TENZZA_BP_FOR) {
                    all_bp_supported = false;
                }
            }
        } else if (d.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
            if (!in.payload_ptr ||
                static_cast<uint64_t>(d.row_count) * static_cast<uint64_t>(w) >
                    static_cast<uint64_t>(in.payload_bytes)) {
                return nullptr;
            }
            d.payload_off = payload_cursor;
            d.payload_bytes = in.payload_bytes;
            payload_cursor += Align256(static_cast<size_t>(in.payload_bytes));
        } else {
            return nullptr;
        }

        // Direct BaseStatistics ZoneMap import (zero CPU scan / decompression)
        if (d.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || d.valid_kind == TENZZA_VALID_ALL_NULL) {
            d.min_val = std::numeric_limits<int64_t>::max();
            d.max_val = std::numeric_limits<int64_t>::min();
            d.has_minmax = 0u;
        } else {
            any_nonnull_seg = true;
            if (d.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
                d.min_val = d.const_val;
                d.max_val = d.const_val;
                d.has_minmax = 1u;
            } else if (in.has_minmax != 0 && in.min_val <= in.max_val) {
                d.min_val = in.min_val;
                d.max_val = in.max_val;
                d.has_minmax = 1u;
            } else {
                d.min_val = std::numeric_limits<int64_t>::max();
                d.max_val = std::numeric_limits<int64_t>::min();
                d.has_minmax = 0u;
                all_nonnull_have_minmax = false;
            }
            if (d.has_minmax != 0u) {
                if (d.min_val < gmin) gmin = d.min_val;
                if (d.max_val > gmax) gmax = d.max_val;
            }
        }

        if ((d.encoding == TENZZA_FIXED_SEG_RLE || d.encoding == TENZZA_FIXED_SEG_CONST_VAL) &&
            d.seg_has_null == 0u && d.valid_kind == TENZZA_VALID_ALL_VALID) {
            rle_nonnull_rows += d.row_count;
        }

        col->h_segs.push_back(d);
        col->h_seg_min.push_back(d.min_val);
        col->h_seg_max.push_back(d.max_val);
        src_indices.push_back(i);
        accum_rows += d.row_count;
    }

    if (accum_rows != total_rows || col->h_segs.empty()) return nullptr;

    col->num_segs = static_cast<uint32_t>(col->h_segs.size());
    col->has_null = any_seg_has_null;
    if (any_nonnull_seg && all_nonnull_have_minmax && gmin <= gmax) {
        col->has_minmax = true;
        col->min_val = gmin;
        col->max_val = gmax;
    } else {
        col->has_minmax = false;
        col->min_val = 0;
        col->max_val = 0;
    }
    col->rle_row_fraction =
        static_cast<float>(static_cast<double>(rle_nonnull_rows) / static_cast<double>(total_rows));
    col->bp_supported_checked = true;
    col->bp_supported = all_bp_supported;
    col->has_delta_for = any_delta_for;

    const size_t alloc_payload = std::max<size_t>(256u, static_cast<size_t>(payload_cursor));
    const size_t alloc_valid = (valid_cursor > 0ULL) ? Align256(static_cast<size_t>(valid_cursor)) : 0u;
    const size_t alloc_segs = Align256(static_cast<size_t>(col->num_segs) * sizeof(FixedCompSegDesc));
    const size_t alloc_rle_prefix =
        (rle_prefix_cursor > 0ULL) ? Align256(static_cast<size_t>(rle_prefix_cursor) * sizeof(uint32_t)) : 0u;

    col->payload_bytes = alloc_payload;
    col->valid_bytes = alloc_valid;
    col->rle_prefix_count = static_cast<size_t>(rle_prefix_cursor);
    col->vram_bytes = alloc_payload + alloc_valid + alloc_segs + alloc_rle_prefix;

    // Proactively enforce unified budget strictly outside Store().mu with idle pool trim.
    EvictStoreForBudgetOutsideLock(col->vram_bytes);

    if (!StoreAllocWithEvict(&col->d_payload, alloc_payload, nullptr)) return nullptr;
    if (alloc_valid > 0u && !StoreAllocWithEvict(&col->d_valid_bits, alloc_valid, nullptr)) {
        return nullptr;
    }
    if (!StoreAllocWithEvict(&col->d_segs, alloc_segs, nullptr)) return nullptr;
    if (alloc_rle_prefix > 0u &&
        !StoreAllocWithEvict(&col->d_rle_prefix, alloc_rle_prefix, nullptr)) {
        return nullptr;
    }

    // Optional small device array for RLE segment indices (only during upload prefix build).
    uint32_t *d_rle_ids_tmp = nullptr;
    struct TmpDevGuard {
        uint32_t **ptr;
        ~TmpDevGuard() {
            if (*ptr) (void)hipFree(*ptr);
        }
    } rle_ids_guard{&d_rle_ids_tmp};
    if (!rle_seg_ids.empty()) {
        if (!StoreAllocWithEvict(&d_rle_ids_tmp,
                                 Align256(rle_seg_ids.size() * sizeof(uint32_t)), nullptr)) {
            return nullptr;
        }
    }

    // Acquire at most ONE PinnedSlotLease strictly outside ExecContextSlot and Store().mu.
    const size_t total_h2d =
        static_cast<size_t>(payload_cursor) + static_cast<size_t>(valid_cursor) +
        static_cast<size_t>(col->num_segs) * sizeof(FixedCompSegDesc) +
        rle_seg_ids.size() * sizeof(uint32_t);
    const size_t req_slot =
        (total_h2d >= (1ULL << 20))
            ? tenzza::runtime::fast_pool::kPinnedSlotBytes
            : std::min<size_t>(std::max<size_t>(total_h2d * 2u, 65536u),
                               tenzza::runtime::fast_pool::kPinnedSlotBytes);
    tenzza::runtime::fast_pool::PinnedSlotLease slot = tenzza::runtime::fast_pool::AcquirePinnedSlot(req_slot, true);
    if (!slot.valid) return nullptr;

    PinnedStager stager(slot);

    // 1. Upload segment payloads (each padded to 256B boundary so payload_off is 256B aligned)
    if (payload_cursor == 0ULL) {
        if (hipMemsetAsync(col->d_payload, 0, alloc_payload, slot.stream) != hipSuccess) {
            return nullptr;
        }
    } else if (payload_cursor >= (16ULL << 20) && stager.half_bytes >= (1ULL << 20)) {
        std::vector<PayloadStageSpan> spans;
        spans.reserve(col->num_segs);
        for (uint32_t s = 0u; s < col->num_segs; ++s) {
            const FixedCompSegDesc &d = col->h_segs[s];
            if (d.payload_bytes == 0u) continue;
            const TenzzaFixedCompSegInput &in = segs[src_indices[s]];
            const size_t aligned = Align256(static_cast<size_t>(d.payload_bytes));
            const size_t pad = aligned - static_cast<size_t>(d.payload_bytes);
            spans.push_back({d.payload_off, static_cast<const uint8_t *>(in.payload_ptr),
                             d.payload_bytes, static_cast<uint32_t>(pad)});
        }
        if (!stager.StageParallelContiguous(col->d_payload, col->d_payload, spans.data(),
                                            spans.size(), payload_cursor)) {
            return nullptr;
        }
    } else {
        for (uint32_t s = 0u; s < col->num_segs; ++s) {
            const FixedCompSegDesc &d = col->h_segs[s];
            if (d.payload_bytes == 0u) continue;
            const TenzzaFixedCompSegInput &in = segs[src_indices[s]];
            const size_t aligned = Align256(static_cast<size_t>(d.payload_bytes));
            const size_t pad = aligned - static_cast<size_t>(d.payload_bytes);
            if (!stager.StageAndCopy(col->d_payload, col->d_payload + d.payload_off, in.payload_ptr,
                                     static_cast<size_t>(d.payload_bytes), pad)) {
                return nullptr;
            }
        }
    }

    // 2. Upload packed validity bitmasks (8B aligned)
    if (valid_cursor > 0ULL) {
        for (uint32_t s = 0u; s < col->num_segs; ++s) {
            const FixedCompSegDesc &d = col->h_segs[s];
            if (d.valid_kind != TENZZA_VALID_BITMASK || d.valid_bytes == 0u) continue;
            const TenzzaFixedCompSegInput &in = segs[src_indices[s]];
            const size_t aligned = (static_cast<size_t>(d.valid_bytes) + 7u) & ~7u;
            const size_t pad = aligned - static_cast<size_t>(d.valid_bytes);
            if (!stager.StageAndCopy(col->d_valid_bits,
                                     reinterpret_cast<uint8_t *>(col->d_valid_bits) + d.valid_off,
                                     in.valid_bits_ptr, static_cast<size_t>(d.valid_bytes), pad)) {
                return nullptr;
            }
        }
    }

    // 3. Upload FixedCompSegDesc array
    if (!stager.StageAndCopy(col->d_segs, col->d_segs, col->h_segs.data(),
                             static_cast<size_t>(col->num_segs) * sizeof(FixedCompSegDesc))) {
        return nullptr;
    }

    // 4. Compute GPU RLE prefix sums on slot.stream
    if (!rle_seg_ids.empty()) {
        if (!stager.StageAndCopy(d_rle_ids_tmp, d_rle_ids_tmp, rle_seg_ids.data(),
                                 rle_seg_ids.size() * sizeof(uint32_t))) {
            return nullptr;
        }
        if (!stager.FlushAll()) return nullptr;
        const uint32_t nr = static_cast<uint32_t>(rle_seg_ids.size());
        const uint32_t grid = std::min<uint32_t>(nr, 4096u);
        BuildRlePrefixKernel<<<grid, 256, 0, slot.stream>>>(col->d_segs, col->d_payload,
                                                            d_rle_ids_tmp, nr, col->d_rle_prefix);
        if (hipGetLastError() != hipSuccess) return nullptr;
    } else {
        if (!stager.FlushAll()) return nullptr;
    }

    // Ensure all H2D copies & RLE prefix scans finish before publishing into Store().
    if (hipEventRecord(slot.event, slot.stream) != hipSuccess ||
        hipEventSynchronize(slot.event) != hipSuccess) {
        return nullptr;
    }
    stager.inflight[0] = false;
    stager.inflight[1] = false;
    slot.Release();
    return col;
}

__global__ void ComputeTzdbDecodedSegMinMaxKernel(const TzdbDecodedSegMeta *__restrict__ d_meta,
                                                  uint32_t num_dec,
                                                  const uint8_t *__restrict__ d_payload,
                                                  const uint64_t *__restrict__ d_valid_bits,
                                                  uint8_t src_width, uint8_t is_signed,
                                                  int64_t *__restrict__ d_min_out,
                                                  int64_t *__restrict__ d_max_out,
                                                  uint32_t *__restrict__ d_cnt_out,
                                                  uint32_t *__restrict__ d_hi64_out) {
    __shared__ int64_t s_min[256];
    __shared__ int64_t s_max[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_hi64[256];
    const uint32_t tx = threadIdx.x;

    for (uint32_t b = blockIdx.x; b < num_dec; b += gridDim.x) {
        const TzdbDecodedSegMeta m = d_meta[b];
        const uint8_t *base = d_payload + m.payload_off;
        const bool has_valid = (m.valid_kind == TENZZA_VALID_BITMASK && d_valid_bits != nullptr);
        const uint64_t *vwords = has_valid ? (d_valid_bits + (m.valid_off >> 3u)) : nullptr;

        int64_t lmin = INT64_MAX;
        int64_t lmax = INT64_MIN;
        uint32_t lcnt = 0u;
        uint32_t lhi64 = 0u;
        for (uint32_t r = tx; r < m.row_count; r += 256u) {
            if (!has_valid || (((vwords[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL)) {
                const uint64_t raw =
                    ReadAlignedRawU(base + static_cast<size_t>(r) * src_width, src_width);
                if (src_width == 8u && is_signed == 0u && (raw >> 63u) != 0ULL) {
                    lhi64 = 1u;
                }
                const int64_t v = ExtendFixedRaw(raw, src_width, is_signed);
                if (v < lmin) lmin = v;
                if (v > lmax) lmax = v;
                ++lcnt;
            }
        }
        s_min[tx] = lmin;
        s_max[tx] = lmax;
        s_cnt[tx] = lcnt;
        s_hi64[tx] = lhi64;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) {
                if (s_min[tx + off] < s_min[tx]) s_min[tx] = s_min[tx + off];
                if (s_max[tx + off] > s_max[tx]) s_max[tx] = s_max[tx + off];
                s_cnt[tx] += s_cnt[tx + off];
                s_hi64[tx] |= s_hi64[tx + off];
            }
            __syncthreads();
        }
        if (tx == 0u) {
            d_min_out[b] = s_min[0];
            d_max_out[b] = s_max[0];
            d_cnt_out[b] = s_cnt[0];
            d_hi64_out[b] = s_hi64[0];
        }
        __syncthreads();
    }
}

static std::shared_ptr<GpuFixedCompCol> BuildTzdbFixedCompColImpl(
    const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks, const uint8_t *src_buf,
    size_t src_total_bytes, uint64_t total_rows, int32_t has_null_i, int32_t col_type,
    uint64_t allowed_base_row = 0ULL) {
    (void)has_null_i;
    if (!chunks || num_chunks == 0u || total_rows == 0ULL) return nullptr;
    uint8_t src_width = 0u;
    bool is_signed = false;
    bool is_floating = false;
    if (!ResolveTzdbFixedType(col_type, src_width, is_signed, is_floating)) return nullptr;
    if (!EnsureDevice0()) return nullptr;

    auto col = std::make_shared<GpuFixedCompCol>();
    col->total_rows = total_rows;
    col->src_width = src_width;
    col->is_signed = is_signed;
    col->h_segs.reserve(num_chunks);
    col->h_seg_min.reserve(num_chunks);
    col->h_seg_max.reserve(num_chunks);

    struct TzdbFixedDecItem {
        uint32_t seg_idx = 0u;
        uint64_t slot_row_off = 0ULL;
        ::TzdbFixedDecodeChunkDesc chunk{};
    };
    std::vector<TzdbFixedDecItem> dec_items;
    dec_items.reserve(num_chunks);

    bool all_zero_dst_off = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (chunks[i].row_count > 0u && chunks[i].dst_row_offset != 0ULL) {
            all_zero_dst_off = false;
            break;
        }
    }

    uint64_t base_row = 0ULL;
    bool base_row_set = false;
    uint64_t accum_rows = 0ULL;
    uint64_t slot_row_off = 0ULL;
    uint64_t rle_nonnull_rows = 0ULL;
    bool any_bitmask = false;
    bool any_seg_has_null = false;
    bool any_bitmask_pre = false;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (chunks[i].row_count > 0u && chunks[i].validity_mode == TZDB_VAL_BITMASK) {
            any_bitmask_pre = true;
            break;
        }
    }

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const ::TzdbFixedDecodeChunkDesc &c = chunks[i];
        if (c.row_count == 0u) continue;
        if (c.elem_bytes != static_cast<uint32_t>(src_width)) return nullptr;
        if (!all_zero_dst_off) {
            if (!base_row_set) {
                base_row = c.dst_row_offset;
                if (base_row != 0ULL && base_row != allowed_base_row) return nullptr;
                base_row_set = true;
            }
            if (c.dst_row_offset != base_row + accum_rows) return nullptr;
        }
        if (c.validity_mode > TZDB_VAL_BITMASK) return nullptr;

        FixedCompSegDesc d{};
        d.row_start = accum_rows; // always normalized 0-based within this GpuFixedCompCol
        d.row_count = c.row_count;
        d.src_width = src_width;
        d.is_signed = is_signed ? 1u : 0u;
        d.min_val = std::numeric_limits<int64_t>::max();
        d.max_val = std::numeric_limits<int64_t>::min();
        d.has_minmax = 0u;

        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            d.encoding = TENZZA_FIXED_SEG_CONST_ALL_NULL;
            d.valid_kind = TENZZA_VALID_ALL_NULL;
            d.seg_has_null = 1u;
            any_seg_has_null = true;
        } else if (c.inner_codec == TZDB_INNER_CONSTANT && c.validity_mode == TZDB_VAL_ALL_VALID) {
            if (c.src_offset > src_total_bytes ||
                static_cast<size_t>(c.compressed_bytes) > src_total_bytes - c.src_offset) {
                return nullptr;
            }
            if (c.compressed_bytes > 0u && !src_buf) return nullptr;
            uint64_t raw_u64 = 0ULL;
            if (c.outer_codec == TENZZA_CODEC_NONE) {
                if (c.compressed_bytes < 8u) return nullptr;
                raw_u64 = tzdb_read_u64_le(src_buf + c.src_offset);
            } else {
                if (c.uncompressed_bytes < 8u || c.uncompressed_bytes > 64u) return nullptr;
                uint8_t dec_const[64] = {0};
                if (tenzza_cpu_tzdb_decompress_outer(c.outer_codec, src_buf + c.src_offset,
                                                      c.compressed_bytes, dec_const,
                                                      c.uncompressed_bytes) != TENZZA_CODEC_OK) {
                    return nullptr;
                }
                raw_u64 = tzdb_read_u64_le(dec_const);
            }
            const int64_t cv = ExtendFixedRaw(raw_u64, src_width, is_signed ? 1u : 0u);
            d.encoding = TENZZA_FIXED_SEG_CONST_VAL;
            d.valid_kind = TENZZA_VALID_ALL_VALID;
            d.seg_has_null = 0u;
            d.const_val = cv;
            const bool u64_ovf = (!is_signed && src_width == 8u && (raw_u64 >> 63u) != 0ULL);
            if (!is_floating && !u64_ovf) {
                d.min_val = cv;
                d.max_val = cv;
                d.has_minmax = 1u;
            }
            rle_nonnull_rows += static_cast<uint64_t>(d.row_count);
        } else {
            if (c.src_offset > src_total_bytes ||
                static_cast<size_t>(c.compressed_bytes) > src_total_bytes - c.src_offset) {
                return nullptr;
            }
            if (c.compressed_bytes > 0u && !src_buf) return nullptr;
            d.encoding = TENZZA_FIXED_SEG_UNCOMPRESSED;
            d.payload_off = slot_row_off * static_cast<uint64_t>(src_width);
            d.payload_bytes = static_cast<uint32_t>(
                static_cast<uint64_t>(c.row_count) * static_cast<uint64_t>(src_width));
            if (c.validity_mode == TZDB_VAL_BITMASK) {
                d.valid_kind = TENZZA_VALID_BITMASK;
                d.seg_has_null = 1u;
                d.valid_off = (slot_row_off >> 6u) * 8ULL;
                d.valid_bytes = tzdb_valid_bitmask_bytes(c.row_count);
                any_bitmask = true;
                any_seg_has_null = true;
            } else {
                d.valid_kind = TENZZA_VALID_ALL_VALID;
                d.seg_has_null = 0u;
            }
            TzdbFixedDecItem item{};
            item.seg_idx = static_cast<uint32_t>(col->h_segs.size());
            item.slot_row_off = slot_row_off;
            item.chunk = c;
            dec_items.push_back(item);
            slot_row_off += any_bitmask_pre
                                ? ((static_cast<uint64_t>(c.row_count) + 255ULL) & ~255ULL)
                                : static_cast<uint64_t>(c.row_count);
        }

        col->h_segs.push_back(d);
        col->h_seg_min.push_back(d.min_val);
        col->h_seg_max.push_back(d.max_val);
        accum_rows += static_cast<uint64_t>(c.row_count);
    }

    if (accum_rows != total_rows || col->h_segs.empty()) return nullptr;

    col->num_segs = static_cast<uint32_t>(col->h_segs.size());
    col->has_null = any_seg_has_null;
    col->rle_row_fraction =
        static_cast<float>(static_cast<double>(rle_nonnull_rows) / static_cast<double>(total_rows));
    col->bp_supported_checked = true;
    col->bp_supported = true;
    col->has_delta_for = false;

    const size_t alloc_payload = std::max<size_t>(
        256u, Align256(static_cast<size_t>(slot_row_off) * static_cast<size_t>(src_width)));
    const size_t alloc_valid =
        any_bitmask ? Align256(static_cast<size_t>(slot_row_off >> 6u) * 8u) : 0u;
    const size_t alloc_segs =
        Align256(static_cast<size_t>(col->num_segs) * sizeof(FixedCompSegDesc));

    col->payload_bytes = alloc_payload;
    col->valid_bytes = alloc_valid;
    col->rle_prefix_count = 0u;
    col->vram_bytes = alloc_payload + alloc_valid + alloc_segs;

    EvictStoreForBudgetOutsideLock(col->vram_bytes);

    if (!StoreAllocWithEvict(&col->d_payload, alloc_payload, nullptr)) return nullptr;
    if (alloc_valid > 0u && !StoreAllocWithEvict(&col->d_valid_bits, alloc_valid, nullptr)) {
        return nullptr;
    }
    if (!StoreAllocWithEvict(&col->d_segs, alloc_segs, nullptr)) return nullptr;

    size_t est_h2d = static_cast<size_t>(col->num_segs) * sizeof(FixedCompSegDesc);
    for (const auto &it : dec_items) est_h2d += static_cast<size_t>(it.chunk.compressed_bytes);
    const size_t req_slot =
        (est_h2d >= (1ULL << 20))
            ? tenzza::runtime::fast_pool::kPinnedSlotBytes
            : std::min<size_t>(std::max<size_t>(est_h2d * 2u, 65536u),
                               tenzza::runtime::fast_pool::kPinnedSlotBytes);
    tenzza::runtime::fast_pool::PinnedSlotLease slot = tenzza::runtime::fast_pool::AcquirePinnedSlot(req_slot, true);
    if (!slot.valid) return nullptr;

    PinnedStager stager(slot);

    if (!dec_items.empty()) {
        if (col->d_valid_bits != nullptr && alloc_valid > 0u) {
            if (hipMemsetAsync(col->d_valid_bits, 0, alloc_valid, slot.stream) != hipSuccess) {
                return nullptr;
            }
        }

        uint8_t *d_src = nullptr;
        size_t d_src_cap = 0u;
        struct DevSrcGuard {
            uint8_t **ptr;
            hipStream_t sync_stream;
            ~DevSrcGuard() {
                if (*ptr) {
                    if (sync_stream) (void)hipStreamSynchronize(sync_stream);
                    (void)hipFree(*ptr);
                    *ptr = nullptr;
                }
            }
        } src_guard{&d_src, slot.stream};

        constexpr uint64_t kMaxBatchUncompBytes = 128ULL << 20;
        std::vector<::TzdbFixedDecodeChunkDesc> batch_descs;
        std::vector<PayloadStageSpan> batch_spans;

        size_t idx = 0u;
        while (idx < dec_items.size()) {
            batch_descs.clear();
            batch_spans.clear();
            uint64_t batch_uncomp = 0ULL;
            uint64_t batch_compacted = 0ULL;

            while (idx < dec_items.size()) {
                const auto &it = dec_items[idx];
                const uint64_t add_u = static_cast<uint64_t>(it.chunk.uncompressed_bytes);
                if (!batch_descs.empty() && batch_uncomp + add_u > kMaxBatchUncompBytes) {
                    break;
                }
                const uint64_t aligned_off = tzdb_align_up_u64(batch_compacted, 8u);
                const uint32_t pad_before = static_cast<uint32_t>(aligned_off - batch_compacted);
                if (pad_before > 0u && !batch_spans.empty()) {
                    batch_spans.back().pad_bytes += pad_before;
                }
                batch_compacted = aligned_off;

                ::TzdbFixedDecodeChunkDesc bd = it.chunk;
                bd.src_offset = batch_compacted;
                bd.dst_row_offset = it.slot_row_off;
                batch_descs.push_back(bd);

                if (it.chunk.compressed_bytes > 0u) {
                    batch_spans.push_back({batch_compacted, src_buf + it.chunk.src_offset,
                                           it.chunk.compressed_bytes, 0u});
                    batch_compacted += static_cast<uint64_t>(it.chunk.compressed_bytes);
                }
                batch_uncomp += add_u;
                ++idx;
            }

            const size_t need_src =
                std::max<size_t>(256u, Align256(static_cast<size_t>(batch_compacted)));
            if (need_src > d_src_cap) {
                if (d_src) {
                    (void)hipStreamSynchronize(slot.stream);
                    (void)hipFree(d_src);
                    d_src = nullptr;
                    d_src_cap = 0u;
                }
                if (!StoreAllocWithEvict(&d_src, need_src, nullptr)) return nullptr;
                d_src_cap = need_src;
            }

            if (batch_compacted >= (16ULL << 20) && stager.half_bytes >= (1ULL << 20) &&
                !batch_spans.empty()) {
                if (!stager.StageParallelContiguous(d_src, d_src, batch_spans.data(),
                                                    batch_spans.size(), batch_compacted)) {
                    return nullptr;
                }
            } else {
                for (const auto &sp : batch_spans) {
                    if (!stager.StageAndCopy(d_src, d_src + sp.off, sp.src,
                                             static_cast<size_t>(sp.copy_bytes),
                                             static_cast<size_t>(sp.pad_bytes))) {
                        return nullptr;
                    }
                }
            }
            if (!stager.FlushAll()) return nullptr;

            int32_t dec_rc = TENZZA_CODEC_ERR_DEVICE;
            for (int attempt = 0;; ++attempt) {
                dec_rc = tenzza_tzdb_decode_fixed_batch(
                    batch_descs.data(), static_cast<uint32_t>(batch_descs.size()), d_src,
                    static_cast<size_t>(batch_compacted), col->d_payload, alloc_payload,
                    col->d_valid_bits, alloc_valid,
                    TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE,
                    static_cast<void *>(slot.stream));
                if (dec_rc != TENZZA_CODEC_ERR_DEVICE) break;
                if (attempt == 0) {
                    DrainAllIdleScratchPools(0);
                    continue;
                }
                std::vector<std::shared_ptr<void>> garbage;
                bool evicted = false;
                {
                    tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
                    std::unique_lock<std::shared_mutex> lk(Store().mu);
                    evicted = Store().EvictOneOldestLocked(garbage);
                }
                garbage.clear();
                if (!evicted) break;
            }
            if (dec_rc != TENZZA_CODEC_OK) return nullptr;

            // tenzza_tzdb_decode_fixed_batch synchronizes slot.stream before returning.
            stager.inflight[0] = false;
            stager.inflight[1] = false;
            stager.used = 0u;
        }

        // Release temporary compressed device buffer immediately.
        src_guard.sync_stream = nullptr;
        if (d_src) {
            (void)hipFree(d_src);
            d_src = nullptr;
        }

        if (!is_floating) {
            const uint32_t num_dec = static_cast<uint32_t>(dec_items.size());
            std::vector<TzdbDecodedSegMeta> h_meta(num_dec);
            for (uint32_t k = 0u; k < num_dec; ++k) {
                const FixedCompSegDesc &seg = col->h_segs[dec_items[k].seg_idx];
                h_meta[k].payload_off = seg.payload_off;
                h_meta[k].valid_off = seg.valid_off;
                h_meta[k].row_count = seg.row_count;
                h_meta[k].valid_kind = seg.valid_kind;
                h_meta[k]._pad[0] = 0u;
                h_meta[k]._pad[1] = 0u;
                h_meta[k]._pad[2] = 0u;
            }

            const size_t mm_bytes = Align256(static_cast<size_t>(num_dec) * sizeof(TzdbDecodedSegMeta)) +
                                    2u * Align256(static_cast<size_t>(num_dec) * sizeof(int64_t)) +
                                    2u * Align256(static_cast<size_t>(num_dec) * sizeof(uint32_t));
            uint8_t *d_mm_raw = nullptr;
            struct MmBufGuard {
                uint8_t **ptr;
                hipStream_t sync_stream;
                ~MmBufGuard() {
                    if (*ptr) {
                        if (sync_stream) (void)hipStreamSynchronize(sync_stream);
                        (void)hipFree(*ptr);
                        *ptr = nullptr;
                    }
                }
            } mm_guard{&d_mm_raw, slot.stream};
            if (!StoreAllocWithEvict(&d_mm_raw, mm_bytes, nullptr)) return nullptr;

            BumpAlloc mba(d_mm_raw, mm_bytes);
            auto *d_meta = mba.Alloc<TzdbDecodedSegMeta>(num_dec);
            auto *d_min_out = mba.Alloc<int64_t>(num_dec);
            auto *d_max_out = mba.Alloc<int64_t>(num_dec);
            auto *d_cnt_out = mba.Alloc<uint32_t>(num_dec);
            auto *d_hi64_out = mba.Alloc<uint32_t>(num_dec);
            if (!d_meta || !d_min_out || !d_max_out || !d_cnt_out || !d_hi64_out) return nullptr;

            if (!stager.StageAndCopy(d_mm_raw, d_meta, h_meta.data(),
                                     static_cast<size_t>(num_dec) * sizeof(TzdbDecodedSegMeta)) ||
                !stager.FlushAll()) {
                return nullptr;
            }

            const uint32_t grid = std::min<uint32_t>(num_dec, 4096u);
            ComputeTzdbDecodedSegMinMaxKernel<<<grid, 256, 0, slot.stream>>>(
                d_meta, num_dec, col->d_payload, col->d_valid_bits, src_width,
                is_signed ? 1u : 0u, d_min_out, d_max_out, d_cnt_out, d_hi64_out);

            std::vector<int64_t> h_min(num_dec);
            std::vector<int64_t> h_max(num_dec);
            std::vector<uint32_t> h_cnt(num_dec);
            std::vector<uint32_t> h_hi64(num_dec);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_min.data(), d_min_out,
                               static_cast<size_t>(num_dec) * sizeof(int64_t),
                               hipMemcpyDeviceToHost, slot.stream) != hipSuccess ||
                hipMemcpyAsync(h_max.data(), d_max_out,
                               static_cast<size_t>(num_dec) * sizeof(int64_t),
                               hipMemcpyDeviceToHost, slot.stream) != hipSuccess ||
                hipMemcpyAsync(h_cnt.data(), d_cnt_out,
                               static_cast<size_t>(num_dec) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, slot.stream) != hipSuccess ||
                hipMemcpyAsync(h_hi64.data(), d_hi64_out,
                               static_cast<size_t>(num_dec) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, slot.stream) != hipSuccess ||
                hipStreamSynchronize(slot.stream) != hipSuccess) {
                return nullptr;
            }
            mm_guard.sync_stream = nullptr;
            stager.inflight[0] = false;
            stager.inflight[1] = false;
            stager.used = 0u;

            for (uint32_t k = 0u; k < num_dec; ++k) {
                const uint32_t s = dec_items[k].seg_idx;
                FixedCompSegDesc &seg = col->h_segs[s];
                if (h_cnt[k] == 0u) {
                    seg.min_val = std::numeric_limits<int64_t>::max();
                    seg.max_val = std::numeric_limits<int64_t>::min();
                    seg.has_minmax = 0u;
                } else if (h_hi64[k] == 0u && h_min[k] <= h_max[k]) {
                    seg.min_val = h_min[k];
                    seg.max_val = h_max[k];
                    seg.has_minmax = 1u;
                } else {
                    seg.min_val = std::numeric_limits<int64_t>::max();
                    seg.max_val = std::numeric_limits<int64_t>::min();
                    seg.has_minmax = 0u;
                }
                col->h_seg_min[s] = seg.min_val;
                col->h_seg_max[s] = seg.max_val;
            }
        }
    } else {
        if (hipMemsetAsync(col->d_payload, 0, alloc_payload, slot.stream) != hipSuccess) {
            return nullptr;
        }
    }

    // Aggregate column-wide exact min/max bounds across all non-null segments.
    bool any_nonnull_seg = false;
    bool all_nonnull_have_minmax = !is_floating;
    int64_t gmin = std::numeric_limits<int64_t>::max();
    int64_t gmax = std::numeric_limits<int64_t>::min();
    for (const FixedCompSegDesc &seg : col->h_segs) {
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            continue;
        }
        if (seg.has_minmax != 0u) {
            any_nonnull_seg = true;
            if (seg.min_val < gmin) gmin = seg.min_val;
            if (seg.max_val > gmax) gmax = seg.max_val;
        } else {
            // Either all-NULL bitmask segment (0 valid rows) or floating/u64-overflow segment.
            if (seg.valid_kind != TENZZA_VALID_BITMASK || is_floating ||
                (!is_signed && src_width == 8u)) {
                all_nonnull_have_minmax = false;
            }
        }
    }
    if (any_nonnull_seg && all_nonnull_have_minmax && gmin <= gmax) {
        col->has_minmax = true;
        col->min_val = gmin;
        col->max_val = gmax;
    } else {
        col->has_minmax = false;
        col->min_val = 0;
        col->max_val = 0;
    }

    // Upload finalized FixedCompSegDesc array.
    if (!stager.StageAndCopy(col->d_segs, col->d_segs, col->h_segs.data(),
                             static_cast<size_t>(col->num_segs) * sizeof(FixedCompSegDesc)) ||
        !stager.FlushAll()) {
        return nullptr;
    }

    if (hipEventRecord(slot.event, slot.stream) != hipSuccess ||
        hipEventSynchronize(slot.event) != hipSuccess) {
        return nullptr;
    }
    stager.inflight[0] = false;
    stager.inflight[1] = false;
    slot.Release();
    return col;
}

__global__ void WarmupFixedCompUploadNoopKernel() {}

} // namespace

namespace fixed_comp_detail {
void LaunchComputeTzdbDecodedSegMinMax(uint32_t grid, const TzdbDecodedSegMeta *d_meta,
                                       uint32_t num_dec, const uint8_t *d_payload,
                                       const uint64_t *d_valid_bits, uint8_t src_width,
                                       uint8_t is_signed, int64_t *d_min_out, int64_t *d_max_out,
                                       uint32_t *d_cnt_out, uint32_t *d_hi64_out,
                                       hipStream_t stream) {
    ComputeTzdbDecodedSegMinMaxKernel<<<grid, 256, 0, stream>>>(
        d_meta, num_dec, d_payload, d_valid_bits, src_width, is_signed, d_min_out, d_max_out,
        d_cnt_out, d_hi64_out);
}
} // namespace fixed_comp_detail

using namespace fixed_comp_detail;

int StoreUploadFixedComp(TenzzaColKey key, const TenzzaFixedCompSegInput *segs, uint32_t num_segs,
                         uint64_t total_rows, int32_t src_width_bytes, int32_t is_signed,
                         int32_t has_null) {
    if (!segs || num_segs == 0u || total_rows == 0ULL) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    auto col = BuildFixedCompCol(segs, num_segs, total_rows, src_width_bytes, is_signed, has_null);
    if (!col) return -1;

    const uint64_t segs_delta = static_cast<uint64_t>(col->num_segs);
    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = TENZZA_COL_FIXED_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->fixed_comp = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry), segs_delta);
    flight.MarkSuccess();
    return 0;
}

std::shared_ptr<GpuFixedCompCol> BuildTzdbFixedCompCol(
    const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks, const uint8_t *src_buf,
    size_t src_total_bytes, uint64_t total_rows, int32_t has_null, int32_t col_type,
    uint64_t allowed_base_row) {
    return BuildTzdbFixedCompColImpl(chunks, num_chunks, src_buf, src_total_bytes, total_rows,
                                     has_null, col_type, allowed_base_row);
}

int StoreUploadTzdbFixedCol(TenzzaColKey key, const ::TzdbFixedDecodeChunkDesc *chunks,
                            uint32_t num_chunks, const uint8_t *src_buf, size_t src_total_bytes,
                            uint64_t total_rows, int32_t has_null, int32_t col_type) {
    if (!chunks || num_chunks == 0u || total_rows == 0ULL) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    auto col = BuildTzdbFixedCompColImpl(chunks, num_chunks, src_buf, src_total_bytes, total_rows,
                                         has_null, col_type, 0ULL);
    if (!col) return -1;

    const uint64_t segs_delta = static_cast<uint64_t>(col->num_segs);
    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = TENZZA_COL_FIXED_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->fixed_comp = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry), segs_delta);
    flight.MarkSuccess();
    return 0;
}

void WarmupFixedCompUploadModule(hipStream_t stream) {
    WarmupFixedCompUploadNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}

} // namespace tenzza::storage::internal
