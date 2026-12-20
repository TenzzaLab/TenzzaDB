// SPDX-License-Identifier: Apache-2.0
// Native compressed fixed-width column upload & 2-tier GPU execution engine
// (Constant, RLE, 4-mode BitPacking, Uncompressed + per-segment validity bitmasks).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero spin-waits, zero LibTorch).
#include "runtime/gpu_device_profile.hpp"
#include "tqex_fast_pool.hpp"
#include "tqex_gpu_column_store_internal.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <list>
#include <thread>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace tqex_gpu_store_internal {

void DrainAllIdleScratchPools(int device_id = 0);
void TrimIdlePoolsIfStoreWouldEvict(size_t incoming_bytes);
void EvictStoreForBudgetOutsideLock(size_t incoming_bytes);

void *TzdbFixedAsyncBegin(uint32_t max_wave_chunks, void *stream_opaque);
int32_t TzdbFixedAsyncEnqueueWave(void *session_opaque, int ring_slot,
                                  const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
                                  const uint8_t *d_src_buf, const uint8_t *h_src_buf,
                                  size_t src_total_bytes, void *d_dst_vals_void,
                                  size_t dst_values_bytes, uint64_t *d_dst_valid,
                                  size_t dst_valid_bytes, bool *out_did_sync);
int32_t TzdbFixedAsyncCheckErrorAndEnd(void *session_opaque);
void TzdbFixedAsyncDestroy(void *session_opaque);

namespace {

constexpr uint32_t kBpGroupSize = 2048u;
constexpr uint32_t kFixedCompMaxCands = 16384u;
constexpr uint64_t kFixedCompEmptyMask = 0x5A5A5A5A5A5A5A5AULL;
constexpr uint32_t kFixedCompSketchBits = 23u;
constexpr uint32_t kFixedCompSketchSize = 1u << kFixedCompSketchBits; // 32 MiB L2-resident sketch
constexpr uint32_t kFixedCompSketchMask = kFixedCompSketchSize - 1u;
constexpr uint32_t kFixedCompInlineMaxBatch = 256u;
constexpr uint64_t kFixedCompMaxSubCapPerGroup = 1ULL << 25;
constexpr uint64_t kFixedCompMaxSubCapTotal = 1ULL << 26;
constexpr uint32_t kFixedCompTileRows = 1u << 20; // 1M rows per tight-VRAM streaming tile

// ============================================================================
// 1. Unaligned-Safe Device Helpers, Validity Bitmasks & BitPacking Unpacker
// ============================================================================

__device__ __forceinline__ uint16_t ReadUnalignedU16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t ReadUnalignedU32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint64_t ReadUnalignedU64(const uint8_t *p) {
    return static_cast<uint64_t>(ReadUnalignedU32(p)) |
           (static_cast<uint64_t>(ReadUnalignedU32(p + 4)) << 32);
}

__device__ __forceinline__ uint64_t ReadUnalignedRawU(const uint8_t *p, uint8_t width) {
    if (width == 1u) return static_cast<uint64_t>(p[0]);
    if (width == 2u) return static_cast<uint64_t>(ReadUnalignedU16(p));
    if (width == 4u) return static_cast<uint64_t>(ReadUnalignedU32(p));
    return ReadUnalignedU64(p);
}

// Aligned fixed-width load for payloads guaranteed aligned to `width` bytes
// (e.g., 256B-aligned uncompressed segments or 8B-aligned RLE value arrays at payload_off + 8).
__device__ __forceinline__ uint64_t ReadAlignedRawU(const uint8_t *p, uint8_t width) {
    if (width == 1u) return static_cast<uint64_t>(p[0]);
    if (width == 2u) return static_cast<uint64_t>(*reinterpret_cast<const uint16_t *>(p));
    if (width == 4u) return static_cast<uint64_t>(*reinterpret_cast<const uint32_t *>(p));
    return *reinterpret_cast<const uint64_t *>(p);
}

#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ unsigned FcLaneId() {
    return threadIdx.x & static_cast<unsigned>(warpSize - 1);
}
template <class T>
__device__ __forceinline__ T FcSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up(val, delta);
}
template <class T>
__device__ __forceinline__ T FcSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down(val, delta);
}
template <class T>
__device__ __forceinline__ T FcAtomicLoadRelaxed(const T *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
__device__ __forceinline__ unsigned FcLaneId() { return threadIdx.x & 31u; }
template <class T>
__device__ __forceinline__ T FcSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T FcSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T FcAtomicLoadRelaxed(const T *ptr) {
    cuda::atomic_ref<const T, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_relaxed);
}
#endif

__device__ __forceinline__ unsigned FcBlockReduceSum256(unsigned val) {
    __shared__ unsigned s_wave_sums[8];
    const unsigned tx = threadIdx.x;
    const unsigned ws = static_cast<unsigned>(warpSize);
    const unsigned lane = tx & (ws - 1u);
    const unsigned wid = tx / ws;
    const unsigned nwaves = 256u / ws;
    for (unsigned off = ws >> 1; off > 0u; off >>= 1) {
        val += FcSubgroupShflDown(val, off);
    }
    if (lane == 0u) s_wave_sums[wid] = val;
    __syncthreads();
    unsigned total = 0u;
    if (tx == 0u) {
        for (unsigned w = 0u; w < nwaves; ++w) total += s_wave_sums[w];
    }
    return total;
}

__host__ __device__ __forceinline__ int64_t ExtendFixedRaw(uint64_t raw, uint8_t width,
                                                           uint8_t is_signed) {
    if (width == 1u) {
        return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw))
                         : static_cast<int64_t>(static_cast<uint8_t>(raw));
    }
    if (width == 2u) {
        return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw))
                         : static_cast<int64_t>(static_cast<uint16_t>(raw));
    }
    if (width == 4u) {
        return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw))
                         : static_cast<int64_t>(static_cast<uint32_t>(raw));
    }
    return static_cast<int64_t>(raw);
}

// Exact signed 128-bit accumulation of (val * weight) into (acc_hi << 32) + acc_lo.
// Valid for any int64_t val and any weight <= 2^31.
__host__ __device__ __forceinline__ void AddWeighted128(int64_t &acc_hi, int64_t &acc_lo,
                                                        int64_t val, uint64_t weight) {
    if (weight == 0ULL) return;
    const int64_t vlo = val & 0xFFFFFFFFLL;
    const int64_t vhi = (val - vlo) >> 32;
    const int64_t prod_lo = static_cast<int64_t>(static_cast<uint64_t>(vlo) * weight);
    const int64_t lo_part = prod_lo & 0xFFFFFFFFLL;
    const int64_t carry = (prod_lo - lo_part) >> 32;
    acc_lo += lo_part;
    acc_hi += vhi * static_cast<int64_t>(weight) + carry;
}

__host__ __device__ __forceinline__ void Normalize128(int64_t &hi, int64_t &lo) {
    const int64_t lo_part = lo & 0xFFFFFFFFLL;
    hi += (lo - lo_part) >> 32;
    lo = lo_part;
}

__host__ __device__ __forceinline__ bool EvalReducePred(int64_t v, int32_t pred_op,
                                                        int64_t cmp_val) {
    if (pred_op == PRED_NE) return v != cmp_val;
    if (pred_op == PRED_EQ) return v == cmp_val;
    if (pred_op == PRED_GT) return v > cmp_val;
    return v < cmp_val;
}

__device__ __forceinline__ bool SegRowValidDev(const FixedCompSegDesc &seg,
                                               const uint64_t *__restrict__ d_valid_bits,
                                               uint32_t local_row) {
    if (seg.valid_kind == TQEX_VALID_ALL_VALID) return true;
    if (seg.valid_kind == TQEX_VALID_ALL_NULL) return false;
    const uint64_t *words = d_valid_bits + (seg.valid_off >> 3);
    return ((words[local_row >> 6] >> (local_row & 63u)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ uint32_t CountValidRangeDev(const FixedCompSegDesc &seg,
                                                       const uint64_t *__restrict__ d_valid_bits,
                                                       uint32_t start_row, uint32_t count) {
    if (count == 0u || seg.valid_kind == TQEX_VALID_ALL_NULL) return 0u;
    if (seg.valid_kind == TQEX_VALID_ALL_VALID) return count;
    const uint64_t *words = d_valid_bits + (seg.valid_off >> 3);
    const uint32_t end_row = start_row + count;
    const uint32_t w0 = start_row >> 6;
    const uint32_t w1 = (end_row - 1u) >> 6;
    const uint32_t b0 = start_row & 63u;
    const uint32_t b1 = (end_row - 1u) & 63u;
    const uint64_t mask0 = (~0ULL) << b0;
    const uint64_t mask1 = (b1 == 63u) ? (~0ULL) : ((1ULL << (b1 + 1u)) - 1ULL);
    if (w0 == w1) {
        return static_cast<uint32_t>(__popcll(words[w0] & mask0 & mask1));
    }
    uint32_t total = static_cast<uint32_t>(__popcll(words[w0] & mask0));
    for (uint32_t w = w0 + 1u; w < w1; ++w) {
        total += static_cast<uint32_t>(__popcll(words[w]));
    }
    total += static_cast<uint32_t>(__popcll(words[w1] & mask1));
    return total;
}

__device__ __forceinline__ bool HasAnyValidInRangeDev(const FixedCompSegDesc &seg,
                                                      const uint64_t *__restrict__ d_valid_bits,
                                                      uint32_t start_row, uint32_t count) {
    if (count == 0u || seg.valid_kind == TQEX_VALID_ALL_NULL) return false;
    if (seg.valid_kind == TQEX_VALID_ALL_VALID) return true;
    const uint64_t *words = d_valid_bits + (seg.valid_off >> 3);
    const uint32_t end_row = start_row + count;
    const uint32_t w0 = start_row >> 6;
    const uint32_t w1 = (end_row - 1u) >> 6;
    const uint32_t b0 = start_row & 63u;
    const uint32_t b1 = (end_row - 1u) & 63u;
    const uint64_t mask0 = (~0ULL) << b0;
    const uint64_t mask1 = (b1 == 63u) ? (~0ULL) : ((1ULL << (b1 + 1u)) - 1ULL);
    if (w0 == w1) {
        return (words[w0] & mask0 & mask1) != 0ULL;
    }
    if ((words[w0] & mask0) != 0ULL) return true;
    for (uint32_t w = w0 + 1u; w < w1; ++w) {
        if (words[w] != 0ULL) return true;
    }
    return (words[w1] & mask1) != 0ULL;
}

// Finds run index k in [0, entry_count - 1] such that prefix[k] <= local_row < prefix[k + 1].
// Automatically skips zero-length runs anywhere (beginning, middle, or trailing).
__device__ __forceinline__ uint32_t FindRleRunDev(const uint32_t *__restrict__ prefix,
                                                  uint32_t entry_count, uint32_t local_row) {
    uint32_t lo = 1u;
    uint32_t hi = entry_count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (prefix[mid] <= local_row) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo > 0u) ? (lo - 1u) : 0u;
}

__device__ __forceinline__ uint32_t FindRleRunBoundedDev(const uint32_t *__restrict__ prefix,
                                                         uint32_t r_lo, uint32_t r_hi,
                                                         uint32_t local_row) {
    uint32_t lo = r_lo + 1u;
    uint32_t hi = r_hi + 1u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (prefix[mid] <= local_row) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo > 0u) ? (lo - 1u) : r_lo;
}

__device__ __forceinline__ uint32_t FindSegForRowDev(const FixedCompSegDesc *__restrict__ d_segs,
                                                     uint32_t seg_lo, uint32_t seg_hi,
                                                     uint64_t row) {
    uint32_t lo = seg_lo;
    uint32_t hi = seg_hi;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (d_segs[mid].row_start <= row) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

struct BpGroupHeader {
    uint8_t mode;
    uint8_t bit_width;
    uint32_t payload_off;
    uint64_t frame_raw;
    uint64_t const_raw;
    uint64_t delta_raw;
};

__device__ __forceinline__ BpGroupHeader DecodeBpGroupHeaderDev(const uint8_t *seg_base,
                                                                const FixedCompSegDesc &seg,
                                                                uint32_t group_idx) {
    BpGroupHeader h{};
    const uint32_t meta_pos = seg.aux_off - (group_idx + 1u) * 4u;
    const uint32_t enc = ReadUnalignedU32(seg_base + meta_pos);
    h.mode = static_cast<uint8_t>(enc >> 24);
    const uint32_t off = enc & 0x00FFFFFFu;
    const uint8_t *gptr = seg_base + off;
    const uint8_t w = seg.src_width;
    const uint8_t max_bits = static_cast<uint8_t>(w * 8u);

    if (h.mode == TQEX_BP_CONSTANT) {
        h.const_raw = ReadUnalignedRawU(gptr, w);
        h.payload_off = off + w;
    } else if (h.mode == TQEX_BP_CONSTANT_DELTA) {
        h.frame_raw = ReadUnalignedRawU(gptr, w);
        h.const_raw = ReadUnalignedRawU(gptr + w, w);
        h.payload_off = off + 2u * w;
    } else if (h.mode == TQEX_BP_FOR) {
        h.frame_raw = ReadUnalignedRawU(gptr, w);
        uint32_t bw = static_cast<uint32_t>(ReadUnalignedRawU(gptr + w, w));
        if (bw > max_bits) bw = max_bits;
        h.bit_width = static_cast<uint8_t>(bw);
        h.payload_off = off + 2u * w;
    } else if (h.mode == TQEX_BP_DELTA_FOR) {
        h.frame_raw = ReadUnalignedRawU(gptr, w);
        uint32_t bw = static_cast<uint32_t>(ReadUnalignedRawU(gptr + w, w));
        if (bw > max_bits) bw = max_bits;
        h.bit_width = static_cast<uint8_t>(bw);
        h.delta_raw = ReadUnalignedRawU(gptr + 2u * w, w);
        h.payload_off = off + 3u * w;
    }
    return h;
}

// Cooperatively loads `slice_subblocks` (1..8) 32-element bitpacked sub-blocks from unaligned
// `src_packed` into 4-byte-aligned shared memory `s_bp[512]` (at most 2048 bytes).
// Caller MUST call __syncthreads() before overwriting s_bp in the next iteration.
__device__ __forceinline__ void LoadBpSliceToSmem(const uint8_t *__restrict__ src_packed,
                                                  uint32_t sub0, uint32_t slice_subblocks,
                                                  uint32_t bw, uint32_t *__restrict__ s_bp,
                                                  uint32_t tx) {
    const uint32_t nbytes = slice_subblocks * 4u * bw;
    if (nbytes == 0u) return;
    const uint8_t *__restrict__ in = src_packed + static_cast<size_t>(sub0) * 4u * bw;
    uint8_t *__restrict__ out = reinterpret_cast<uint8_t *>(s_bp);
    for (uint32_t b = tx; b < nbytes; b += 256u) {
        out[b] = in[b];
    }
}

// Extracts element `lane` (0..31) of sub-block `sb` (0..7) from 4-byte-aligned `s_bp`.
// Exact LSB-first FastPFor bit order across 1B/2B/4B/8B and all bit widths 0..64.
__device__ __forceinline__ uint64_t ExtractBpU64FromSmem(const uint32_t *__restrict__ s_bp,
                                                         uint32_t sb, uint32_t lane, uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint32_t *__restrict__ words = s_bp + sb * bw;
    const uint32_t bit_pos = lane * bw;
    const uint32_t widx = bit_pos >> 5;
    const uint32_t shift = bit_pos & 31u;
    uint64_t val = static_cast<uint64_t>(words[widx]) >> shift;
    if (shift + bw > 32u) {
        val |= static_cast<uint64_t>(words[widx + 1u]) << (32u - shift);
    }
    if (shift + bw > 64u) {
        val |= static_cast<uint64_t>(words[widx + 2u]) << (64u - shift);
    }
    if (bw < 64u) {
        val &= (1ULL << bw) - 1ULL;
    }
    return val;
}

// Wave32/wave64-portable block-wide inclusive prefix sum over 256 uint64_t values in SMEM.
__device__ __forceinline__ void BlockInclusiveScanU64(uint64_t *__restrict__ s_scan, uint32_t tx) {
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint64_t add = (tx >= off) ? s_scan[tx - off] : 0ULL;
        __syncthreads();
        s_scan[tx] += add;
        __syncthreads();
    }
}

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

static bool EnsureDevice0() {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return false;
    }
    return true;
}

static uint32_t GetGpuCuCountFixedComp() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
        (void)hipGetLastError();
        dev = 0;
    }
    return tqex_hw::GetGpuDeviceProfile(dev).multiprocessor_count;
}

static size_t GetDeviceL2BytesFixedComp() {
    static const size_t kCached = []() -> size_t {
        int dev = 0;
        int l2 = 0;
        size_t l2_bytes = 4ULL << 20;
        if (hipGetDevice(&dev) == hipSuccess &&
            hipDeviceGetAttribute(&l2, hipDeviceAttributeL2CacheSize, dev) == hipSuccess &&
            l2 >= (1 << 20)) {
            l2_bytes = static_cast<size_t>(l2);
        }
        const size_t cu_est = static_cast<size_t>(GetGpuCuCountFixedComp()) * (512ULL << 10);
        return std::min<size_t>(160ULL << 20, std::max<size_t>(l2_bytes, cu_est));
    }();
    return kCached;
}

// Lightweight reusable host memcpy worker pool (up to 5 background threads + caller = 6 threads)
// used strictly for pure CPU staging of large (>= 16 MiB) segment payloads into ping-pong pinned
// half-buffers so PCIe DMA is never starved by single-thread memcpy throughput.
// Workers perform zero GPU/HIP calls and support concurrent callers safely without deadlock.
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
    tqex_fast_pool::PinnedSlotLease &slot;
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

    explicit PinnedStager(tqex_fast_pool::PinnedSlotLease &s) : slot(s) {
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
    const TqexFixedCompSegInput *segs, uint32_t num_segs, uint64_t total_rows,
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
        const TqexFixedCompSegInput &in = segs[i];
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
        if (d.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL) {
            d.valid_kind = TQEX_VALID_ALL_NULL;
            d.seg_has_null = 1u;
        } else if (d.valid_kind == TQEX_VALID_ALL_NULL) {
            d.seg_has_null = 1u;
        } else if (d.valid_kind == TQEX_VALID_BITMASK) {
            const uint64_t need_valid = ((static_cast<uint64_t>(d.row_count) + 63ULL) / 64ULL) * 8ULL;
            if (!in.valid_bits_ptr || static_cast<uint64_t>(in.valid_bytes) < need_valid) {
                return nullptr;
            }
            d.seg_has_null = 1u;
            d.valid_off = valid_cursor;
            d.valid_bytes = static_cast<uint32_t>(need_valid);
            valid_cursor += (need_valid + 7ULL) & ~7ULL;
        } else if (d.valid_kind != TQEX_VALID_ALL_VALID) {
            return nullptr;
        }
        if (d.seg_has_null != 0u) any_seg_has_null = true;

        // Validate encoding & payload bounds
        if (d.encoding == TQEX_FIXED_SEG_CONST_VAL || d.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL) {
            d.payload_off = 0ULL;
            d.payload_bytes = 0u;
        } else if (d.encoding == TQEX_FIXED_SEG_RLE) {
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
        } else if (d.encoding == TQEX_FIXED_SEG_BITPACKING) {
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
                if (mode == TQEX_BP_DELTA_FOR) {
                    any_delta_for = true;
                }
                if (mode != TQEX_BP_CONSTANT && mode != TQEX_BP_CONSTANT_DELTA &&
                    mode != TQEX_BP_FOR) {
                    all_bp_supported = false;
                }
            }
        } else if (d.encoding == TQEX_FIXED_SEG_UNCOMPRESSED) {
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
        if (d.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL || d.valid_kind == TQEX_VALID_ALL_NULL) {
            d.min_val = std::numeric_limits<int64_t>::max();
            d.max_val = std::numeric_limits<int64_t>::min();
            d.has_minmax = 0u;
        } else {
            any_nonnull_seg = true;
            if (d.encoding == TQEX_FIXED_SEG_CONST_VAL) {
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

        if ((d.encoding == TQEX_FIXED_SEG_RLE || d.encoding == TQEX_FIXED_SEG_CONST_VAL) &&
            d.seg_has_null == 0u && d.valid_kind == TQEX_VALID_ALL_VALID) {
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
            ? tqex_fast_pool::kPinnedSlotBytes
            : std::min<size_t>(std::max<size_t>(total_h2d * 2u, 65536u),
                               tqex_fast_pool::kPinnedSlotBytes);
    tqex_fast_pool::PinnedSlotLease slot = tqex_fast_pool::AcquirePinnedSlot(req_slot, true);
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
            const TqexFixedCompSegInput &in = segs[src_indices[s]];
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
            const TqexFixedCompSegInput &in = segs[src_indices[s]];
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
            if (d.valid_kind != TQEX_VALID_BITMASK || d.valid_bytes == 0u) continue;
            const TqexFixedCompSegInput &in = segs[src_indices[s]];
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

static bool ResolveTzdbFixedType(int32_t col_type, uint8_t &src_width_out, bool &is_signed_out,
                                 bool &is_floating_out) {
    is_floating_out = false;
    switch (static_cast<::TzdbLogicalType>(col_type)) {
    case TZDB_TYPE_BOOL:
    case TZDB_TYPE_UINT8:
        src_width_out = 1u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT8:
        src_width_out = 1u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_UINT16:
        src_width_out = 2u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT16:
    case TZDB_TYPE_DECIMAL_16:
        src_width_out = 2u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_UINT32:
        src_width_out = 4u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_DATE:
    case TZDB_TYPE_DECIMAL_32:
        src_width_out = 4u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_UINT64:
        src_width_out = 8u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
    case TZDB_TYPE_DECIMAL_64:
        src_width_out = 8u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_FLOAT:
        src_width_out = 4u;
        is_signed_out = true;
        is_floating_out = true;
        return true;
    case TZDB_TYPE_DOUBLE:
        src_width_out = 8u;
        is_signed_out = true;
        is_floating_out = true;
        return true;
    default:
        return false;
    }
}

struct TzdbDecodedSegMeta {
    uint64_t payload_off;
    uint64_t valid_off;
    uint32_t row_count;
    uint8_t valid_kind;
    uint8_t _pad[3];
};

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
        const bool has_valid = (m.valid_kind == TQEX_VALID_BITMASK && d_valid_bits != nullptr);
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
            d.encoding = TQEX_FIXED_SEG_CONST_ALL_NULL;
            d.valid_kind = TQEX_VALID_ALL_NULL;
            d.seg_has_null = 1u;
            any_seg_has_null = true;
        } else if (c.inner_codec == TZDB_INNER_CONSTANT && c.validity_mode == TZDB_VAL_ALL_VALID) {
            if (c.src_offset > src_total_bytes ||
                static_cast<size_t>(c.compressed_bytes) > src_total_bytes - c.src_offset) {
                return nullptr;
            }
            if (c.compressed_bytes > 0u && !src_buf) return nullptr;
            uint64_t raw_u64 = 0ULL;
            if (c.outer_codec == TQEX_CODEC_NONE) {
                if (c.compressed_bytes < 8u) return nullptr;
                raw_u64 = tzdb_read_u64_le(src_buf + c.src_offset);
            } else {
                if (c.uncompressed_bytes < 8u || c.uncompressed_bytes > 64u) return nullptr;
                uint8_t dec_const[64] = {0};
                if (tqex_cpu_tzdb_decompress_outer_v1(c.outer_codec, src_buf + c.src_offset,
                                                      c.compressed_bytes, dec_const,
                                                      c.uncompressed_bytes) != TQEX_CODEC_OK) {
                    return nullptr;
                }
                raw_u64 = tzdb_read_u64_le(dec_const);
            }
            const int64_t cv = ExtendFixedRaw(raw_u64, src_width, is_signed ? 1u : 0u);
            d.encoding = TQEX_FIXED_SEG_CONST_VAL;
            d.valid_kind = TQEX_VALID_ALL_VALID;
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
            d.encoding = TQEX_FIXED_SEG_UNCOMPRESSED;
            d.payload_off = slot_row_off * static_cast<uint64_t>(src_width);
            d.payload_bytes = static_cast<uint32_t>(
                static_cast<uint64_t>(c.row_count) * static_cast<uint64_t>(src_width));
            if (c.validity_mode == TZDB_VAL_BITMASK) {
                d.valid_kind = TQEX_VALID_BITMASK;
                d.seg_has_null = 1u;
                d.valid_off = (slot_row_off >> 6u) * 8ULL;
                d.valid_bytes = tzdb_valid_bitmask_bytes(c.row_count);
                any_bitmask = true;
                any_seg_has_null = true;
            } else {
                d.valid_kind = TQEX_VALID_ALL_VALID;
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
            ? tqex_fast_pool::kPinnedSlotBytes
            : std::min<size_t>(std::max<size_t>(est_h2d * 2u, 65536u),
                               tqex_fast_pool::kPinnedSlotBytes);
    tqex_fast_pool::PinnedSlotLease slot = tqex_fast_pool::AcquirePinnedSlot(req_slot, true);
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

            int32_t dec_rc = TQEX_CODEC_ERR_DEVICE;
            for (int attempt = 0;; ++attempt) {
                dec_rc = tqex_gpu_tzdb_decode_fixed_batch_v1(
                    batch_descs.data(), static_cast<uint32_t>(batch_descs.size()), d_src,
                    static_cast<size_t>(batch_compacted), col->d_payload, alloc_payload,
                    col->d_valid_bits, alloc_valid,
                    TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE,
                    static_cast<void *>(slot.stream));
                if (dec_rc != TQEX_CODEC_ERR_DEVICE) break;
                if (attempt == 0) {
                    DrainAllIdleScratchPools(0);
                    continue;
                }
                std::vector<std::shared_ptr<void>> garbage;
                bool evicted = false;
                {
                    tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
                    std::lock_guard<std::mutex> lk(Store().mu);
                    evicted = Store().EvictOneOldestLocked(garbage);
                }
                garbage.clear();
                if (!evicted) break;
            }
            if (dec_rc != TQEX_CODEC_OK) return nullptr;

            // tqex_gpu_tzdb_decode_fixed_batch_v1 synchronizes slot.stream before returning.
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
        if (seg.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TQEX_VALID_ALL_NULL) {
            continue;
        }
        if (seg.has_minmax != 0u) {
            any_nonnull_seg = true;
            if (seg.min_val < gmin) gmin = seg.min_val;
            if (seg.max_val > gmax) gmax = seg.max_val;
        } else {
            // Either all-NULL bitmask segment (0 valid rows) or floating/u64-overflow segment.
            if (seg.valid_kind != TQEX_VALID_BITMASK || is_floating ||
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

// ============================================================================
// 3. Tier B GPU Warp-Unpack Kernels (Full Column & 2M-Row Tile Streaming)
// ============================================================================

template <class DstT>
__global__ void UnpackFixedCompRangeKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                           const uint8_t *__restrict__ d_payload,
                                           const uint64_t *__restrict__ d_valid_bits,
                                           const uint32_t *__restrict__ d_rle_prefix,
                                           uint32_t seg_lo, uint32_t seg_hi,
                                           uint64_t tile_start, uint32_t tile_rows,
                                           DstT *__restrict__ d_out_data,
                                           uint8_t *__restrict__ d_out_valid) {
    __shared__ uint32_t s_bp[512];
    __shared__ uint64_t s_scan[256];
    __shared__ uint32_t s_meta[6];

    const uint32_t tx = threadIdx.x;
    const uint64_t tile_end = tile_start + static_cast<uint64_t>(tile_rows);
    const uint64_t num_chunks = (static_cast<uint64_t>(tile_rows) + 2047ULL) / 2048ULL;

    for (uint64_t chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const uint64_t c_start = tile_start + chunk * 2048ULL;
        const uint64_t c_end = (c_start + 2048ULL < tile_end) ? (c_start + 2048ULL) : tile_end;
        if (c_start >= c_end) continue;

        __syncthreads();
        if (tx == 0u) {
            s_meta[0] = FindSegForRowDev(d_segs, seg_lo, seg_hi, c_start);
        }
        __syncthreads();
        uint32_t s_idx = s_meta[0];

        uint64_t cur = c_start;
        while (cur < c_end && s_idx < seg_hi) {
            const FixedCompSegDesc seg = d_segs[s_idx];
            const uint64_t seg_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
            if (seg_end <= cur) {
                ++s_idx;
                continue;
            }
            const uint64_t sub_start = cur;
            const uint64_t sub_end = (seg_end < c_end) ? seg_end : c_end;
            const uint32_t loc_start = static_cast<uint32_t>(sub_start - seg.row_start);
            const uint32_t loc_end = static_cast<uint32_t>(sub_end - seg.row_start);
            const uint32_t sub_n = loc_end - loc_start;
            const uint32_t out_base = static_cast<uint32_t>(sub_start - tile_start);

            if (seg.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
                seg.valid_kind == TQEX_VALID_ALL_NULL) {
                for (uint32_t i = tx; i < sub_n; i += 256u) {
                    d_out_data[out_base + i] = static_cast<DstT>(0);
                    if (d_out_valid) d_out_valid[out_base + i] = 0u;
                }
            } else if (seg.encoding == TQEX_FIXED_SEG_CONST_VAL) {
                const DstT cv = static_cast<DstT>(seg.const_val);
                if (!d_out_valid) {
                    for (uint32_t i = tx; i < sub_n; i += 256u) {
                        d_out_data[out_base + i] = cv;
                    }
                } else {
                    for (uint32_t i = tx; i < sub_n; i += 256u) {
                        d_out_data[out_base + i] = cv;
                        d_out_valid[out_base + i] =
                            SegRowValidDev(seg, d_valid_bits, loc_start + i) ? 1u : 0u;
                    }
                }
            } else if (seg.encoding == TQEX_FIXED_SEG_UNCOMPRESSED) {
                const uint8_t *base = d_payload + seg.payload_off;
                const uint8_t w = seg.src_width;
                const uint8_t sgn = seg.is_signed;
                for (uint32_t i = tx; i < sub_n; i += 256u) {
                    const uint32_t lr = loc_start + i;
                    const uint64_t raw = ReadUnalignedRawU(base + static_cast<size_t>(lr) * w, w);
                    d_out_data[out_base + i] = static_cast<DstT>(ExtendFixedRaw(raw, w, sgn));
                    if (d_out_valid) {
                        d_out_valid[out_base + i] =
                            SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                    }
                }
            } else if (seg.encoding == TQEX_FIXED_SEG_RLE) {
                const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
                const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
                const uint8_t w = seg.src_width;
                const uint8_t sgn = seg.is_signed;
                if (tx == 0u) {
                    s_meta[1] = FindRleRunDev(prefix, seg.entry_count, loc_start);
                    s_meta[2] = FindRleRunDev(prefix, seg.entry_count, loc_end - 1u);
                }
                __syncthreads();
                const uint32_t r_lo = s_meta[1];
                const uint32_t r_hi = s_meta[2];
                __syncthreads();
                if (r_lo == r_hi) {
                    const DstT v = static_cast<DstT>(
                        ExtendFixedRaw(ReadUnalignedRawU(vals_ptr + static_cast<size_t>(r_lo) * w, w),
                                       w, sgn));
                    for (uint32_t i = tx; i < sub_n; i += 256u) {
                        d_out_data[out_base + i] = v;
                        if (d_out_valid) {
                            d_out_valid[out_base + i] =
                                SegRowValidDev(seg, d_valid_bits, loc_start + i) ? 1u : 0u;
                        }
                    }
                } else {
                    // 256-row cooperative SMEM unpack: caches run prefixes + values in shared memory
                    // to eliminate global-memory binary search probes even on short-run RLE columns.
                    for (uint32_t t = 0u; t < sub_n; t += 256u) {
                        const uint32_t t_n = (t + 256u < sub_n) ? 256u : (sub_n - t);
                        const uint32_t t_loc0 = loc_start + t;
                        const uint32_t t_loc1 = t_loc0 + t_n - 1u;
                        if (tx == 0u) {
                            s_meta[3] = FindRleRunBoundedDev(prefix, r_lo, r_hi, t_loc0);
                            s_meta[4] = FindRleRunBoundedDev(prefix, s_meta[3], r_hi, t_loc1);
                        }
                        __syncthreads();
                        const uint32_t tr_lo = s_meta[3];
                        const uint32_t tr_hi = s_meta[4];
                        if (tr_lo == tr_hi) {
                            if (tx < t_n) {
                                const uint64_t raw = ReadUnalignedRawU(
                                    vals_ptr + static_cast<size_t>(tr_lo) * w, w);
                                d_out_data[out_base + t + tx] =
                                    static_cast<DstT>(ExtendFixedRaw(raw, w, sgn));
                                if (d_out_valid) {
                                    d_out_valid[out_base + t + tx] =
                                        SegRowValidDev(seg, d_valid_bits, t_loc0 + tx) ? 1u : 0u;
                                }
                            }
                        } else {
                            const uint32_t nruns = tr_hi - tr_lo + 1u;
                            if (nruns <= 256u) {
                                if (tx < nruns) {
                                    s_bp[tx] = prefix[tr_lo + tx];
                                    const uint64_t raw = ReadUnalignedRawU(
                                        vals_ptr + static_cast<size_t>(tr_lo + tx) * w, w);
                                    s_scan[tx] =
                                        static_cast<uint64_t>(ExtendFixedRaw(raw, w, sgn));
                                }
                                if (tx == 0u) {
                                    s_bp[nruns] = prefix[tr_lo + nruns];
                                }
                                __syncthreads();
                                if (tx < t_n) {
                                    const uint32_t lr = t_loc0 + tx;
                                    uint32_t lo = 1u;
                                    uint32_t hi = nruns;
                                    while (lo < hi) {
                                        const uint32_t mid = lo + ((hi - lo) >> 1u);
                                        if (s_bp[mid] <= lr) {
                                            lo = mid + 1u;
                                        } else {
                                            hi = mid;
                                        }
                                    }
                                    const uint32_t rk_loc = lo - 1u;
                                    d_out_data[out_base + t + tx] =
                                        static_cast<DstT>(static_cast<int64_t>(s_scan[rk_loc]));
                                    if (d_out_valid) {
                                        d_out_valid[out_base + t + tx] =
                                            SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                                    }
                                }
                            } else if (tx < t_n) {
                                const uint32_t lr = t_loc0 + tx;
                                const uint32_t rk = FindRleRunBoundedDev(prefix, tr_lo, tr_hi, lr);
                                const uint64_t raw = ReadUnalignedRawU(
                                    vals_ptr + static_cast<size_t>(rk) * w, w);
                                d_out_data[out_base + t + tx] =
                                    static_cast<DstT>(ExtendFixedRaw(raw, w, sgn));
                                if (d_out_valid) {
                                    d_out_valid[out_base + t + tx] =
                                        SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            } else if (seg.encoding == TQEX_FIXED_SEG_BITPACKING) {
                const uint8_t *seg_base = d_payload + seg.payload_off;
                const uint8_t w = seg.src_width;
                const uint8_t sgn = seg.is_signed;
                const uint32_t g_lo = loc_start / kBpGroupSize;
                const uint32_t g_hi = (loc_end - 1u) / kBpGroupSize;

                for (uint32_t g = g_lo; g <= g_hi; ++g) {
                    const uint32_t g_row0 = g * kBpGroupSize;
                    const uint32_t g_rows =
                        (g_row0 + kBpGroupSize < seg.row_count) ? kBpGroupSize : (seg.row_count - g_row0);
                    const uint32_t g_row1 = g_row0 + g_rows;
                    const uint32_t emit0 = (loc_start > g_row0) ? loc_start : g_row0;
                    const uint32_t emit1 = (loc_end < g_row1) ? loc_end : g_row1;

                    const BpGroupHeader gh = DecodeBpGroupHeaderDev(seg_base, seg, g);
                    if (gh.mode == TQEX_BP_CONSTANT) {
                        const DstT v = static_cast<DstT>(ExtendFixedRaw(gh.const_raw, w, sgn));
                        for (uint32_t lr = emit0 + tx; lr < emit1; lr += 256u) {
                            const uint32_t oi = out_base + (lr - loc_start);
                            d_out_data[oi] = v;
                            if (d_out_valid) {
                                d_out_valid[oi] = SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                            }
                        }
                    } else if (gh.mode == TQEX_BP_CONSTANT_DELTA) {
                        for (uint32_t lr = emit0 + tx; lr < emit1; lr += 256u) {
                            const uint32_t gi = lr - g_row0;
                            const uint64_t raw =
                                gh.const_raw * static_cast<uint64_t>(gi) + gh.frame_raw;
                            const uint32_t oi = out_base + (lr - loc_start);
                            d_out_data[oi] = static_cast<DstT>(ExtendFixedRaw(raw, w, sgn));
                            if (d_out_valid) {
                                d_out_valid[oi] = SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                            }
                        }
                    } else if (gh.mode == TQEX_BP_FOR) {
                        const uint8_t *packed = seg_base + gh.payload_off;
                        const uint32_t bw = gh.bit_width;
                        const uint32_t first_tile = (emit0 - g_row0) & ~255u;
                        const uint32_t last_end = emit1 - g_row0;
                        for (uint32_t t0 = first_tile; t0 < last_end; t0 += 256u) {
                            const uint32_t t_rows =
                                (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                            const uint32_t sub0 = t0 >> 5;
                            const uint32_t nsubs = (t_rows + 31u) >> 5;
                            LoadBpSliceToSmem(packed, sub0, nsubs, bw, s_bp, tx);
                            __syncthreads();
                            if (tx < t_rows) {
                                const uint32_t lr = g_row0 + t0 + tx;
                                if (lr >= emit0 && lr < emit1) {
                                    const uint64_t u =
                                        ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                                    const uint32_t oi = out_base + (lr - loc_start);
                                    d_out_data[oi] = static_cast<DstT>(
                                        ExtendFixedRaw(u + gh.frame_raw, w, sgn));
                                    if (d_out_valid) {
                                        d_out_valid[oi] =
                                            SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    } else if (gh.mode == TQEX_BP_DELTA_FOR) {
                        // Must scan from gi = 0 up to emit1 - g_row0 so prefix sum is exact.
                        const uint8_t *packed = seg_base + gh.payload_off;
                        const uint32_t bw = gh.bit_width;
                        const uint32_t stop_gi = emit1 - g_row0;
                        uint64_t carry = gh.delta_raw;
                        for (uint32_t t0 = 0u; t0 < stop_gi; t0 += 256u) {
                            const uint32_t t_rows =
                                (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                            const uint32_t sub0 = t0 >> 5;
                            const uint32_t nsubs = (t_rows + 31u) >> 5;
                            LoadBpSliceToSmem(packed, sub0, nsubs, bw, s_bp, tx);
                            __syncthreads();
                            uint64_t delta_u = 0ULL;
                            if (tx < t_rows) {
                                const uint64_t u =
                                    ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                                delta_u = u + gh.frame_raw;
                            }
                            s_scan[tx] = delta_u;
                            BlockInclusiveScanU64(s_scan, tx);
                            if (tx < t_rows) {
                                const uint32_t lr = g_row0 + t0 + tx;
                                if (lr >= emit0 && lr < emit1) {
                                    const uint64_t pref = carry + s_scan[tx];
                                    const uint32_t oi = out_base + (lr - loc_start);
                                    d_out_data[oi] = static_cast<DstT>(ExtendFixedRaw(pref, w, sgn));
                                    if (d_out_valid) {
                                        d_out_valid[oi] =
                                            SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                                    }
                                }
                            }
                            carry += s_scan[255u];
                            __syncthreads();
                        }
                    }
                }
            }

            __syncthreads();
            cur = sub_end;
            if (cur >= seg_end) ++s_idx;
        }
    }
}

template <class T>
__global__ void ComputeFlatBlockMinMaxKernel(const T *__restrict__ vals,
                                             const uint8_t *__restrict__ valid,
                                             uint64_t n, uint32_t num_blocks,
                                             int64_t *__restrict__ d_bmin,
                                             int64_t *__restrict__ d_bmax) {
    __shared__ int64_t s_min[256];
    __shared__ int64_t s_max[256];
    const uint32_t tx = threadIdx.x;

    for (uint32_t b = blockIdx.x; b < num_blocks; b += gridDim.x) {
        const uint64_t s = static_cast<uint64_t>(b) * 65536ULL;
        const uint64_t e = (s + 65536ULL < n) ? (s + 65536ULL) : n;
        int64_t mn = INT64_MAX;
        int64_t mx = INT64_MIN;
        for (uint64_t i = s + tx; i < e; i += 256ULL) {
            if (!valid || valid[i] != 0u) {
                const int64_t v = static_cast<int64_t>(vals[i]);
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
        s_min[tx] = mn;
        s_max[tx] = mx;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) {
                if (s_min[tx + off] < s_min[tx]) s_min[tx] = s_min[tx + off];
                if (s_max[tx + off] > s_max[tx]) s_max[tx] = s_max[tx + off];
            }
            __syncthreads();
        }
        if (tx == 0u) {
            d_bmin[b] = s_min[0];
            d_bmax[b] = s_max[0];
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. Tier A Direct Compressed Reductions (FixedCompReduce)
// ============================================================================

struct ReduceWorkItem {
    uint32_t seg_idx;
    uint32_t start; // RLE entry start, BP group start, or row start
    uint32_t end;   // RLE entry end, BP group end, or row end
};

template <int OpKind>
__global__ void FixedCompReduceRleKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                         const uint8_t *__restrict__ d_payload,
                                         const uint64_t *__restrict__ d_valid_bits,
                                         const uint32_t *__restrict__ d_rle_prefix,
                                         const ReduceWorkItem *__restrict__ items,
                                         uint32_t num_items,
                                         int32_t pred_op, int64_t cmp_val,
                                         int64_t *__restrict__ d_out,
                                         int32_t *__restrict__ d_mm) {
    __shared__ int64_t s_a[256];
    __shared__ int64_t s_b[256];
    __shared__ int64_t s_c[256];
    const uint32_t tx = threadIdx.x;

    int64_t l_hi = 0LL, l_lo = 0LL, l_cnt = 0LL;
    int32_t l_min = INT32_MAX, l_max = INT32_MIN;

    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool nonnull = (seg.seg_has_null == 0u && seg.valid_kind == TQEX_VALID_ALL_VALID);

        for (uint32_t k = it.start + tx; k < it.end; k += 256u) {
            const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u));
            if (rl == 0u) continue;
            const uint32_t vc = nonnull ? rl : CountValidRangeDev(seg, d_valid_bits, prefix[k], rl);
            if (vc == 0u) continue;
            const int64_t v =
                ExtendFixedRaw(ReadUnalignedRawU(vals_ptr + static_cast<size_t>(k) * w, w), w, sgn);
            if constexpr (OpKind == RES_OP_FILTER_COUNT) {
                if (EvalReducePred(v, pred_op, cmp_val)) {
                    l_cnt += static_cast<int64_t>(vc);
                }
            } else if constexpr (OpKind == RES_OP_REDUCE_1COL) {
                AddWeighted128(l_hi, l_lo, v, static_cast<uint64_t>(vc));
                l_cnt += static_cast<int64_t>(vc);
            } else if constexpr (OpKind == RES_OP_MINMAX) {
                const int32_t v32 = static_cast<int32_t>(v);
                if (v32 < l_min) l_min = v32;
                if (v32 > l_max) l_max = v32;
                l_cnt += static_cast<int64_t>(vc);
            }
        }
    }

    if constexpr (OpKind == RES_OP_FILTER_COUNT) {
        s_c[tx] = l_cnt;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) s_c[tx] += s_c[tx + off];
            __syncthreads();
        }
        if (tx == 0u && s_c[0] != 0LL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_out[0]), static_cast<U64>(s_c[0]));
        }
    } else if constexpr (OpKind == RES_OP_REDUCE_1COL) {
        Normalize128(l_hi, l_lo);
        s_a[tx] = l_hi;
        s_b[tx] = l_lo;
        s_c[tx] = l_cnt;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) {
                s_a[tx] += s_a[tx + off];
                s_b[tx] += s_b[tx + off];
                s_c[tx] += s_c[tx + off];
            }
            __syncthreads();
        }
        if (tx == 0u && s_c[0] != 0LL) {
            Normalize128(s_a[0], s_b[0]);
            if (s_a[0] != 0LL) atomicAdd(reinterpret_cast<U64 *>(&d_out[0]), static_cast<U64>(s_a[0]));
            if (s_b[0] != 0LL) atomicAdd(reinterpret_cast<U64 *>(&d_out[1]), static_cast<U64>(s_b[0]));
            atomicAdd(reinterpret_cast<U64 *>(&d_out[2]), static_cast<U64>(s_c[0]));
        }
    } else if constexpr (OpKind == RES_OP_MINMAX) {
        s_a[tx] = static_cast<int64_t>(l_min);
        s_b[tx] = static_cast<int64_t>(l_max);
        s_c[tx] = l_cnt;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) {
                if (s_a[tx + off] < s_a[tx]) s_a[tx] = s_a[tx + off];
                if (s_b[tx + off] > s_b[tx]) s_b[tx] = s_b[tx + off];
                s_c[tx] += s_c[tx + off];
            }
            __syncthreads();
        }
        if (tx == 0u && s_c[0] > 0LL) {
            atomicMin(&d_mm[0], static_cast<int32_t>(s_a[0]));
            atomicMax(&d_mm[1], static_cast<int32_t>(s_b[0]));
            atomicAdd(reinterpret_cast<U64 *>(&d_out[0]), static_cast<U64>(s_c[0]));
        }
    }
}

template <int OpKind>
__global__ void FixedCompReduceBpKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                        const uint8_t *__restrict__ d_payload,
                                        const uint64_t *__restrict__ d_valid_bits,
                                        const uint32_t *__restrict__ d_bp_segs,
                                        const uint32_t *__restrict__ d_bp_prefix,
                                        uint32_t num_bp_segs, uint32_t total_groups,
                                        int32_t pred_op, int64_t cmp_val,
                                        int64_t *__restrict__ d_out,
                                        int32_t *__restrict__ d_mm) {
    __shared__ uint32_t s_bp[512];
    __shared__ uint64_t s_scan[256];
    __shared__ int64_t s_a[256];
    __shared__ int64_t s_b[256];
    __shared__ int64_t s_c[256];
    const uint32_t tx = threadIdx.x;

    int64_t l_hi = 0LL, l_lo = 0LL, l_cnt = 0LL;
    int32_t l_min = INT32_MAX, l_max = INT32_MIN;

    auto fold_val = [&](int64_t v) {
        if constexpr (OpKind == RES_OP_FILTER_COUNT) {
            if (EvalReducePred(v, pred_op, cmp_val)) ++l_cnt;
        } else if constexpr (OpKind == RES_OP_REDUCE_1COL) {
            const int64_t lo = v & 0xFFFFFFFFLL;
            l_hi += (v - lo) >> 32;
            l_lo += lo;
            ++l_cnt;
        } else if constexpr (OpKind == RES_OP_MINMAX) {
            const int32_t v32 = static_cast<int32_t>(v);
            if (v32 < l_min) l_min = v32;
            if (v32 > l_max) l_max = v32;
            ++l_cnt;
        }
    };

    for (uint32_t gid = blockIdx.x; gid < total_groups; gid += gridDim.x) {
        // Binary search which BitPacking segment owns global group `gid`.
        uint32_t lo = 0u, hi = num_bp_segs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_bp_prefix[mid] <= gid) lo = mid;
            else hi = mid;
        }
        const FixedCompSegDesc seg = d_segs[d_bp_segs[lo]];
        const uint32_t g = gid - d_bp_prefix[lo];
        const uint32_t g_row0 = g * kBpGroupSize;
        const uint32_t g_rows =
            (g_row0 + kBpGroupSize < seg.row_count) ? kBpGroupSize : (seg.row_count - g_row0);
        const uint8_t *seg_base = d_payload + seg.payload_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TQEX_VALID_BITMASK);

        const BpGroupHeader gh = DecodeBpGroupHeaderDev(seg_base, seg, g);
        if (gh.mode == TQEX_BP_CONSTANT) {
            if (tx == 0u) {
                const uint32_t vc =
                    has_valid ? CountValidRangeDev(seg, d_valid_bits, g_row0, g_rows) : g_rows;
                if (vc > 0u) {
                    const int64_t v = ExtendFixedRaw(gh.const_raw, w, sgn);
                    if constexpr (OpKind == RES_OP_FILTER_COUNT) {
                        if (EvalReducePred(v, pred_op, cmp_val)) l_cnt += static_cast<int64_t>(vc);
                    } else if constexpr (OpKind == RES_OP_REDUCE_1COL) {
                        AddWeighted128(l_hi, l_lo, v, static_cast<uint64_t>(vc));
                        l_cnt += static_cast<int64_t>(vc);
                    } else if constexpr (OpKind == RES_OP_MINMAX) {
                        const int32_t v32 = static_cast<int32_t>(v);
                        if (v32 < l_min) l_min = v32;
                        if (v32 > l_max) l_max = v32;
                        l_cnt += static_cast<int64_t>(vc);
                    }
                }
            }
        } else if (gh.mode == TQEX_BP_CONSTANT_DELTA) {
            for (uint32_t i = tx; i < g_rows; i += 256u) {
                if (!has_valid || SegRowValidDev(seg, d_valid_bits, g_row0 + i)) {
                    const int64_t v = ExtendFixedRaw(
                        gh.const_raw * static_cast<uint64_t>(i) + gh.frame_raw, w, sgn);
                    fold_val(v);
                }
            }
        } else if (gh.mode == TQEX_BP_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                if (tx < t_rows) {
                    const uint32_t lr = g_row0 + t0 + tx;
                    if (!has_valid || SegRowValidDev(seg, d_valid_bits, lr)) {
                        const uint64_t u = ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                        fold_val(ExtendFixedRaw(u + gh.frame_raw, w, sgn));
                    }
                }
                __syncthreads();
            }
        } else if (gh.mode == TQEX_BP_DELTA_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            uint64_t carry = gh.delta_raw;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                uint64_t delta_u = 0ULL;
                if (tx < t_rows) {
                    delta_u = ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw) + gh.frame_raw;
                }
                s_scan[tx] = delta_u;
                BlockInclusiveScanU64(s_scan, tx);
                if (tx < t_rows) {
                    const uint32_t lr = g_row0 + t0 + tx;
                    if (!has_valid || SegRowValidDev(seg, d_valid_bits, lr)) {
                        fold_val(ExtendFixedRaw(carry + s_scan[tx], w, sgn));
                    }
                }
                carry += s_scan[255u];
                __syncthreads();
            }
        }
        __syncthreads();
    }

    if constexpr (OpKind == RES_OP_FILTER_COUNT) {
        s_c[tx] = l_cnt;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) s_c[tx] += s_c[tx + off];
            __syncthreads();
        }
        if (tx == 0u && s_c[0] != 0LL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_out[0]), static_cast<U64>(s_c[0]));
        }
    } else if constexpr (OpKind == RES_OP_REDUCE_1COL) {
        Normalize128(l_hi, l_lo);
        s_a[tx] = l_hi;
        s_b[tx] = l_lo;
        s_c[tx] = l_cnt;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) {
                s_a[tx] += s_a[tx + off];
                s_b[tx] += s_b[tx + off];
                s_c[tx] += s_c[tx + off];
            }
            __syncthreads();
        }
        if (tx == 0u && s_c[0] != 0LL) {
            Normalize128(s_a[0], s_b[0]);
            if (s_a[0] != 0LL) atomicAdd(reinterpret_cast<U64 *>(&d_out[0]), static_cast<U64>(s_a[0]));
            if (s_b[0] != 0LL) atomicAdd(reinterpret_cast<U64 *>(&d_out[1]), static_cast<U64>(s_b[0]));
            atomicAdd(reinterpret_cast<U64 *>(&d_out[2]), static_cast<U64>(s_c[0]));
        }
    } else if constexpr (OpKind == RES_OP_MINMAX) {
        s_a[tx] = static_cast<int64_t>(l_min);
        s_b[tx] = static_cast<int64_t>(l_max);
        s_c[tx] = l_cnt;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) {
                if (s_a[tx + off] < s_a[tx]) s_a[tx] = s_a[tx + off];
                if (s_b[tx + off] > s_b[tx]) s_b[tx] = s_b[tx + off];
                s_c[tx] += s_c[tx + off];
            }
            __syncthreads();
        }
        if (tx == 0u && s_c[0] > 0LL) {
            atomicMin(&d_mm[0], static_cast<int32_t>(s_a[0]));
            atomicMax(&d_mm[1], static_cast<int32_t>(s_b[0]));
            atomicAdd(reinterpret_cast<U64 *>(&d_out[0]), static_cast<U64>(s_c[0]));
        }
    }
}

template <int OpKind>
__global__ void FixedCompReduceUncompKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                            const uint8_t *__restrict__ d_payload,
                                            const uint64_t *__restrict__ d_valid_bits,
                                            const ReduceWorkItem *__restrict__ items,
                                            uint32_t num_items,
                                            int32_t pred_op, int64_t cmp_val,
                                            int64_t *__restrict__ d_out,
                                            int32_t *__restrict__ d_mm) {
    __shared__ int64_t s_a[256];
    __shared__ int64_t s_b[256];
    __shared__ int64_t s_c[256];
    const uint32_t tx = threadIdx.x;

    int64_t l_hi = 0LL, l_lo = 0LL, l_cnt = 0LL;
    int32_t l_min = INT32_MAX, l_max = INT32_MIN;

    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool is_const = (seg.encoding == TQEX_FIXED_SEG_CONST_VAL);
        const uint8_t *base = is_const ? nullptr : (d_payload + seg.payload_off);
        const bool has_valid = (seg.valid_kind == TQEX_VALID_BITMASK);

        if (is_const) {
            if (tx == 0u) {
                const uint32_t vc =
                    CountValidRangeDev(seg, d_valid_bits, it.start, it.end - it.start);
                if (vc > 0u) {
                    const int64_t v = seg.const_val;
                    if constexpr (OpKind == RES_OP_FILTER_COUNT) {
                        if (EvalReducePred(v, pred_op, cmp_val)) l_cnt += static_cast<int64_t>(vc);
                    } else if constexpr (OpKind == RES_OP_REDUCE_1COL) {
                        AddWeighted128(l_hi, l_lo, v, static_cast<uint64_t>(vc));
                        l_cnt += static_cast<int64_t>(vc);
                    } else if constexpr (OpKind == RES_OP_MINMAX) {
                        const int32_t v32 = static_cast<int32_t>(v);
                        if (v32 < l_min) l_min = v32;
                        if (v32 > l_max) l_max = v32;
                        l_cnt += static_cast<int64_t>(vc);
                    }
                }
            }
            continue;
        }

        for (uint32_t lr = it.start + tx; lr < it.end; lr += 256u) {
            if (has_valid && !SegRowValidDev(seg, d_valid_bits, lr)) continue;
            const int64_t v =
                ExtendFixedRaw(ReadUnalignedRawU(base + static_cast<size_t>(lr) * w, w), w, sgn);
            if constexpr (OpKind == RES_OP_FILTER_COUNT) {
                if (EvalReducePred(v, pred_op, cmp_val)) ++l_cnt;
            } else if constexpr (OpKind == RES_OP_REDUCE_1COL) {
                const int64_t lo = v & 0xFFFFFFFFLL;
                l_hi += (v - lo) >> 32;
                l_lo += lo;
                ++l_cnt;
            } else if constexpr (OpKind == RES_OP_MINMAX) {
                const int32_t v32 = static_cast<int32_t>(v);
                if (v32 < l_min) l_min = v32;
                if (v32 > l_max) l_max = v32;
                ++l_cnt;
            }
        }
    }

    if constexpr (OpKind == RES_OP_FILTER_COUNT) {
        s_c[tx] = l_cnt;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) s_c[tx] += s_c[tx + off];
            __syncthreads();
        }
        if (tx == 0u && s_c[0] != 0LL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_out[0]), static_cast<U64>(s_c[0]));
        }
    } else if constexpr (OpKind == RES_OP_REDUCE_1COL) {
        Normalize128(l_hi, l_lo);
        s_a[tx] = l_hi;
        s_b[tx] = l_lo;
        s_c[tx] = l_cnt;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) {
                s_a[tx] += s_a[tx + off];
                s_b[tx] += s_b[tx + off];
                s_c[tx] += s_c[tx + off];
            }
            __syncthreads();
        }
        if (tx == 0u && s_c[0] != 0LL) {
            Normalize128(s_a[0], s_b[0]);
            if (s_a[0] != 0LL) atomicAdd(reinterpret_cast<U64 *>(&d_out[0]), static_cast<U64>(s_a[0]));
            if (s_b[0] != 0LL) atomicAdd(reinterpret_cast<U64 *>(&d_out[1]), static_cast<U64>(s_b[0]));
            atomicAdd(reinterpret_cast<U64 *>(&d_out[2]), static_cast<U64>(s_c[0]));
        }
    } else if constexpr (OpKind == RES_OP_MINMAX) {
        s_a[tx] = static_cast<int64_t>(l_min);
        s_b[tx] = static_cast<int64_t>(l_max);
        s_c[tx] = l_cnt;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) {
                if (s_a[tx + off] < s_a[tx]) s_a[tx] = s_a[tx + off];
                if (s_b[tx + off] > s_b[tx]) s_b[tx] = s_b[tx + off];
                s_c[tx] += s_c[tx + off];
            }
            __syncthreads();
        }
        if (tx == 0u && s_c[0] > 0LL) {
            atomicMin(&d_mm[0], static_cast<int32_t>(s_a[0]));
            atomicMax(&d_mm[1], static_cast<int32_t>(s_b[0]));
            atomicAdd(reinterpret_cast<U64 *>(&d_out[0]), static_cast<U64>(s_c[0]));
        }
    }
}

// Flat fallback helper used only when RES_OP_REDUCE_2COL mixes COL_FIXED and COL_FIXED_COMP.
__global__ void FlatReduce1ColExact128Kernel(const void *__restrict__ data, uint8_t width,
                                             const uint8_t *__restrict__ valid, uint64_t n,
                                             int64_t *__restrict__ d_out) {
    __shared__ int64_t s_hi[256];
    __shared__ int64_t s_lo[256];
    __shared__ int64_t s_cnt[256];
    int64_t lhi = 0LL, llo = 0LL, lcnt = 0LL;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
        if (!valid || valid[i] != 0u) {
            const int64_t v = ReadFixedValDev(data, width, i);
            const int64_t lo = v & 0xFFFFFFFFLL;
            lhi += (v - lo) >> 32;
            llo += lo;
            ++lcnt;
        }
    }
    const uint32_t tx = threadIdx.x;
    Normalize128(lhi, llo);
    s_hi[tx] = lhi;
    s_lo[tx] = llo;
    s_cnt[tx] = lcnt;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s_hi[tx] += s_hi[tx + off];
            s_lo[tx] += s_lo[tx + off];
            s_cnt[tx] += s_cnt[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0u && s_cnt[0] != 0LL) {
        Normalize128(s_hi[0], s_lo[0]);
        if (s_hi[0] != 0LL) atomicAdd(reinterpret_cast<U64 *>(&d_out[0]), static_cast<U64>(s_hi[0]));
        if (s_lo[0] != 0LL) atomicAdd(reinterpret_cast<U64 *>(&d_out[1]), static_cast<U64>(s_lo[0]));
        atomicAdd(reinterpret_cast<U64 *>(&d_out[2]), static_cast<U64>(s_cnt[0]));
    }
}

struct Reduce1ColOut {
    int64_t hi = 0;
    int64_t lo = 0;
    int64_t count = 0;
    int32_t min_i32 = INT32_MAX;
    int32_t max_i32 = INT32_MIN;
};

static int RunFixedCompReduceSingleLocked(const GpuFixedCompCol &c, int32_t op_kind,
                                          int32_t pred_op, int64_t cmp_val,
                                          tqex_arena_pool::ExecSlotLease &sc,
                                          Reduce1ColOut &res) {
    res = Reduce1ColOut{};
    if (op_kind == RES_OP_MINMAX) {
        if (c.has_minmax && (c.min_val < INT32_MIN || c.max_val > INT32_MAX)) return 1;
        if (!c.has_minmax && (c.src_width == 8u || (c.src_width == 4u && !c.is_signed))) return 1;
        // O(1) instant ZoneMap path when non-null and storage min/max are available!
        if (!c.has_null && c.has_minmax) {
            res.count = static_cast<int64_t>(c.total_rows);
            res.min_i32 = static_cast<int32_t>(c.min_val);
            res.max_i32 = static_cast<int32_t>(c.max_val);
            return 0;
        }
    }

    int64_t host_hi = 0LL, host_lo = 0LL, host_cnt = 0LL;
    int32_t host_min = INT32_MAX, host_max = INT32_MIN;

    std::vector<ReduceWorkItem> rle_items;
    std::vector<ReduceWorkItem> uncomp_items;
    std::vector<uint32_t> bp_segs;
    std::vector<uint32_t> bp_prefix;
    uint32_t total_bp_groups = 0u;

    for (uint32_t s = 0u; s < c.num_segs; ++s) {
        const FixedCompSegDesc &seg = c.h_segs[s];
        if (seg.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TQEX_VALID_ALL_NULL) {
            continue;
        }

        // ZoneMap pruning & O(1) full-include for FILTER_COUNT
        if (op_kind == RES_OP_FILTER_COUNT && seg.has_minmax != 0u) {
            const int64_t mn = seg.min_val;
            const int64_t mx = seg.max_val;
            bool all_false = false;
            bool all_true = false;
            if (pred_op == PRED_EQ) {
                all_false = (cmp_val < mn || cmp_val > mx);
                all_true = (mn == cmp_val && mx == cmp_val);
            } else if (pred_op == PRED_NE) {
                all_false = (mn == cmp_val && mx == cmp_val);
                all_true = (cmp_val < mn || cmp_val > mx);
            } else if (pred_op == PRED_GT) {
                all_false = (mx <= cmp_val);
                all_true = (mn > cmp_val);
            } else { // PRED_LT
                all_false = (mn >= cmp_val);
                all_true = (mx < cmp_val);
            }
            if (all_false) continue;
            if (all_true && seg.seg_has_null == 0u && seg.valid_kind == TQEX_VALID_ALL_VALID) {
                host_cnt += static_cast<int64_t>(seg.row_count);
                continue;
            }
        }

        // O(1) host folding for all-valid CONST_VAL segments
        if (seg.encoding == TQEX_FIXED_SEG_CONST_VAL && seg.valid_kind == TQEX_VALID_ALL_VALID) {
            if (op_kind == RES_OP_FILTER_COUNT) {
                if (EvalReducePred(seg.const_val, pred_op, cmp_val)) {
                    host_cnt += static_cast<int64_t>(seg.row_count);
                }
            } else if (op_kind == RES_OP_REDUCE_1COL) {
                AddWeighted128(host_hi, host_lo, seg.const_val,
                               static_cast<uint64_t>(seg.row_count));
                Normalize128(host_hi, host_lo);
                host_cnt += static_cast<int64_t>(seg.row_count);
            } else if (op_kind == RES_OP_MINMAX) {
                const int32_t v32 = static_cast<int32_t>(seg.const_val);
                if (v32 < host_min) host_min = v32;
                if (v32 > host_max) host_max = v32;
                host_cnt += static_cast<int64_t>(seg.row_count);
            }
            continue;
        }

        if (seg.encoding == TQEX_FIXED_SEG_RLE) {
            constexpr uint32_t kRleChunk = 4096u;
            for (uint32_t off = 0u; off < seg.entry_count; off += kRleChunk) {
                const uint32_t end = std::min<uint32_t>(seg.entry_count, off + kRleChunk);
                rle_items.push_back({s, off, end});
            }
        } else if (seg.encoding == TQEX_FIXED_SEG_BITPACKING) {
            bp_segs.push_back(s);
            bp_prefix.push_back(total_bp_groups);
            total_bp_groups += seg.entry_count;
        } else {
            // UNCOMPRESSED or nullable CONST_VAL
            constexpr uint32_t kRowChunk = 65536u;
            for (uint32_t off = 0u; off < seg.row_count; off += kRowChunk) {
                const uint32_t end = std::min<uint32_t>(seg.row_count, off + kRowChunk);
                uncomp_items.push_back({s, off, end});
            }
        }
    }

    if (rle_items.empty() && bp_segs.empty() && uncomp_items.empty()) {
        Normalize128(host_hi, host_lo);
        res.hi = host_hi;
        res.lo = host_lo;
        res.count = host_cnt;
        if (host_cnt > 0LL) {
            res.min_i32 = host_min;
            res.max_i32 = host_max;
        }
        return 0;
    }

    const size_t need = 4096u + Align256(rle_items.size() * sizeof(ReduceWorkItem)) +
                        Align256(uncomp_items.size() * sizeof(ReduceWorkItem)) +
                        2u * Align256(bp_segs.size() * sizeof(uint32_t));
    if (!sc.Ensure(need)) return -1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    int64_t *d_out = ba.Alloc<int64_t>(4u);
    int32_t *d_mm = ba.Alloc<int32_t>(2u);
    ReduceWorkItem *d_rle_items =
        rle_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(rle_items.size());
    ReduceWorkItem *d_uncomp_items =
        uncomp_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(uncomp_items.size());
    uint32_t *d_bp_segs = bp_segs.empty() ? nullptr : ba.Alloc<uint32_t>(bp_segs.size());
    uint32_t *d_bp_pref = bp_prefix.empty() ? nullptr : ba.Alloc<uint32_t>(bp_prefix.size());

    if (hipMemsetAsync(d_out, 0, 4u * sizeof(int64_t), stream) != hipSuccess) return -1;
    if (op_kind == RES_OP_MINMAX) {
        int32_t *h_init = reinterpret_cast<int32_t *>(sc.h_meta());
        h_init[0] = INT32_MAX;
        h_init[1] = INT32_MIN;
        if (hipMemcpyAsync(d_mm, h_init, 2u * sizeof(int32_t), hipMemcpyHostToDevice, stream) !=
            hipSuccess) {
            return -1;
        }
    }

    if (!rle_items.empty()) {
        if (hipMemcpyAsync(d_rle_items, rle_items.data(),
                           rle_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
        const uint32_t grid = std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()), 2048u);
        if (op_kind == RES_OP_FILTER_COUNT) {
            FixedCompReduceRleKernel<RES_OP_FILTER_COUNT><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                static_cast<uint32_t>(rle_items.size()), pred_op, cmp_val, d_out, d_mm);
        } else if (op_kind == RES_OP_REDUCE_1COL) {
            FixedCompReduceRleKernel<RES_OP_REDUCE_1COL><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                static_cast<uint32_t>(rle_items.size()), pred_op, cmp_val, d_out, d_mm);
        } else {
            FixedCompReduceRleKernel<RES_OP_MINMAX><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                static_cast<uint32_t>(rle_items.size()), pred_op, cmp_val, d_out, d_mm);
        }
    }

    if (!bp_segs.empty()) {
        if (hipMemcpyAsync(d_bp_segs, bp_segs.data(), bp_segs.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_bp_pref, bp_prefix.data(), bp_prefix.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        const uint32_t grid = std::min<uint32_t>(total_bp_groups, 4096u);
        if (op_kind == RES_OP_FILTER_COUNT) {
            FixedCompReduceBpKernel<RES_OP_FILTER_COUNT><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                static_cast<uint32_t>(bp_segs.size()), total_bp_groups, pred_op, cmp_val, d_out,
                d_mm);
        } else if (op_kind == RES_OP_REDUCE_1COL) {
            FixedCompReduceBpKernel<RES_OP_REDUCE_1COL><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                static_cast<uint32_t>(bp_segs.size()), total_bp_groups, pred_op, cmp_val, d_out,
                d_mm);
        } else {
            FixedCompReduceBpKernel<RES_OP_MINMAX><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                static_cast<uint32_t>(bp_segs.size()), total_bp_groups, pred_op, cmp_val, d_out,
                d_mm);
        }
    }

    if (!uncomp_items.empty()) {
        if (hipMemcpyAsync(d_uncomp_items, uncomp_items.data(),
                           uncomp_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
        const uint32_t grid = std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()), 2048u);
        if (op_kind == RES_OP_FILTER_COUNT) {
            FixedCompReduceUncompKernel<RES_OP_FILTER_COUNT><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                static_cast<uint32_t>(uncomp_items.size()), pred_op, cmp_val, d_out, d_mm);
        } else if (op_kind == RES_OP_REDUCE_1COL) {
            FixedCompReduceUncompKernel<RES_OP_REDUCE_1COL><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                static_cast<uint32_t>(uncomp_items.size()), pred_op, cmp_val, d_out, d_mm);
        } else {
            FixedCompReduceUncompKernel<RES_OP_MINMAX><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                static_cast<uint32_t>(uncomp_items.size()), pred_op, cmp_val, d_out, d_mm);
        }
    }

    int64_t *h_out = reinterpret_cast<int64_t *>(sc.h_meta() + 64u);
    int32_t *h_mm = reinterpret_cast<int32_t *>(sc.h_meta() + 128u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_out, d_out, 3u * sizeof(int64_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess) {
        return -1;
    }
    if (op_kind == RES_OP_MINMAX) {
        if (hipMemcpyAsync(h_mm, d_mm, 2u * sizeof(int32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess) {
            return -1;
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return -1;

    if (op_kind == RES_OP_FILTER_COUNT) {
        res.count = host_cnt + h_out[0];
        res.lo = res.count;
    } else if (op_kind == RES_OP_REDUCE_1COL) {
        host_hi += h_out[0];
        host_lo += h_out[1];
        Normalize128(host_hi, host_lo);
        res.hi = host_hi;
        res.lo = host_lo;
        res.count = host_cnt + h_out[2];
    } else if (op_kind == RES_OP_MINMAX) {
        res.count = host_cnt + h_out[0];
        if (h_out[0] > 0LL) {
            if (h_mm[0] < host_min) host_min = h_mm[0];
            if (h_mm[1] > host_max) host_max = h_mm[1];
        }
        if (res.count > 0LL) {
            res.min_i32 = host_min;
            res.max_i32 = host_max;
        }
    }
    return 0;
}

// ============================================================================
// 5. Tier A Direct Compressed COUNT(DISTINCT int64) (FixedCompDistinctI64)
// ============================================================================

__device__ __forceinline__ void DistinctInsertHashDev(uint64_t uv,
                                                      uint64_t *__restrict__ d_table,
                                                      uint32_t mask,
                                                      uint32_t &local_new,
                                                      uint32_t &local_zero,
                                                      uint32_t *__restrict__ d_retry) {
    if (uv == 0ULL) {
        local_zero = 1u;
        return;
    }
    const uint32_t base = MixU64To32(uv);
    for (uint32_t p = 0u; p < 512u; ++p) {
        const uint32_t s = (base + p) & mask;
        const uint64_t cur = FcAtomicLoadRelaxed(d_table + s);
        if (cur == uv) return;
        if (cur == 0ULL) {
            const uint64_t prev = static_cast<uint64_t>(
                atomicCAS(reinterpret_cast<U64 *>(d_table + s), static_cast<U64>(0ULL),
                          static_cast<U64>(uv)));
            if (prev == 0ULL) {
                ++local_new;
                return;
            }
            if (prev == uv) return;
        }
    }
    atomicOr(d_retry, 1u);
}

__device__ __forceinline__ void DistinctMarkBitDev(int64_t v, int64_t min_val,
                                                   uint32_t *__restrict__ d_bits) {
    const uint32_t idx =
        static_cast<uint32_t>(static_cast<uint64_t>(v) - static_cast<uint64_t>(min_val));
    const uint32_t w = idx >> 5;
    const uint32_t b = 1u << (idx & 31u);
    if ((FcAtomicLoadRelaxed(d_bits + w) & b) == 0u) {
        atomicOr(d_bits + w, b);
    }
}

template <bool UseBitset>
__launch_bounds__(256)
__global__ void FixedCompDistinctRleKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                           const uint8_t *__restrict__ d_payload,
                                           const uint64_t *__restrict__ d_valid_bits,
                                           const uint32_t *__restrict__ d_rle_prefix,
                                           const ReduceWorkItem *__restrict__ items,
                                           uint32_t num_items,
                                           int64_t min_val, uint32_t *__restrict__ d_bits,
                                           uint64_t *__restrict__ d_table, uint32_t mask,
                                           uint64_t *__restrict__ d_cnt,
                                           uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_zero;
    __shared__ uint32_t s_abort;
    const uint32_t tx = threadIdx.x;
    const unsigned lane = FcLaneId();
    if (tx == 0u) {
        s_zero = 0u;
        s_abort = 0u;
    }
    __syncthreads();

    uint32_t local_new = 0u;
    uint32_t local_zero = 0u;
    bool has_last = false;
    uint64_t last_uv = 0ULL;

    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        if constexpr (!UseBitset) {
            if (wi != blockIdx.x) {
                __syncthreads();
                if (tx == 0u) s_abort = FcAtomicLoadRelaxed(d_retry);
                __syncthreads();
                if (s_abort != 0u) break;
            }
        }
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool nonnull = (seg.seg_has_null == 0u && seg.valid_kind == TQEX_VALID_ALL_VALID);

        for (uint32_t k_base = it.start; k_base < it.end; k_base += 256u) {
            const uint32_t k = k_base + tx;
            bool ok = (k < it.end);
            int64_t v = 0LL;
            if (ok) {
                const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u));
                if (rl == 0u || (!nonnull && !HasAnyValidInRangeDev(seg, d_valid_bits, prefix[k], rl))) {
                    ok = false;
                } else {
                    v = ExtendFixedRaw(
                        ReadAlignedRawU(vals_ptr + static_cast<size_t>(k) * w, w), w, sgn);
                }
            }
            const U64 uv = ok ? static_cast<U64>(v) : 0ULL;
            const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
            const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
            if (!ok) continue;
            const bool dup_lane = (lane > 0u) && (prev_ok != 0u) && (prev_uv == uv);
            const bool dup_self = has_last && (static_cast<uint64_t>(uv) == last_uv);
            has_last = true;
            last_uv = static_cast<uint64_t>(uv);
            if (dup_lane || dup_self) continue;

            if constexpr (UseBitset) {
                DistinctMarkBitDev(v, min_val, d_bits);
            } else {
                DistinctInsertHashDev(static_cast<uint64_t>(uv), d_table, mask, local_new,
                                      local_zero, d_retry);
            }
        }
    }

    if constexpr (!UseBitset) {
        if (local_zero != 0u) atomicOr(&s_zero, 1u);
        const unsigned blk_new = FcBlockReduceSum256(local_new);
        if (tx == 0u) {
            if (blk_new > 0u) {
                atomicAdd(reinterpret_cast<U64 *>(d_cnt), static_cast<U64>(blk_new));
            }
            if (s_zero != 0u) {
                atomicCAS(reinterpret_cast<U64 *>(d_cnt + 1), static_cast<U64>(0ULL),
                          static_cast<U64>(1ULL));
            }
        }
    }
}

template <bool UseBitset>
__launch_bounds__(256)
__global__ void FixedCompDistinctBpKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                          const uint8_t *__restrict__ d_payload,
                                          const uint64_t *__restrict__ d_valid_bits,
                                          const uint32_t *__restrict__ d_bp_segs,
                                          const uint32_t *__restrict__ d_bp_prefix,
                                          uint32_t num_bp_segs, uint32_t total_groups,
                                          int64_t min_val, uint32_t *__restrict__ d_bits,
                                          uint64_t *__restrict__ d_table, uint32_t mask,
                                          uint64_t *__restrict__ d_cnt,
                                          uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_bp[512];
    __shared__ uint64_t s_scan[256];
    __shared__ uint32_t s_zero;
    __shared__ uint32_t s_abort;
    const uint32_t tx = threadIdx.x;
    const unsigned lane = FcLaneId();
    if (tx == 0u) {
        s_zero = 0u;
        s_abort = 0u;
    }
    __syncthreads();

    uint32_t local_new = 0u;
    uint32_t local_zero = 0u;
    bool has_last = false;
    int64_t last_v = 0LL;

    auto emit = [&](int64_t v) {
        if (has_last && v == last_v) return;
        has_last = true;
        last_v = v;
        if constexpr (UseBitset) {
            DistinctMarkBitDev(v, min_val, d_bits);
        } else {
            DistinctInsertHashDev(static_cast<uint64_t>(v), d_table, mask, local_new, local_zero,
                                  d_retry);
        }
    };

    for (uint32_t gid = blockIdx.x; gid < total_groups; gid += gridDim.x) {
        if constexpr (!UseBitset) {
            if (gid != blockIdx.x) {
                if (tx == 0u) s_abort = FcAtomicLoadRelaxed(d_retry);
                __syncthreads();
                if (s_abort != 0u) break;
            }
        }
        uint32_t lo = 0u, hi = num_bp_segs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_bp_prefix[mid] <= gid) lo = mid;
            else hi = mid;
        }
        const FixedCompSegDesc seg = d_segs[d_bp_segs[lo]];
        const uint32_t g = gid - d_bp_prefix[lo];
        const uint32_t g_row0 = g * kBpGroupSize;
        const uint32_t g_rows =
            (g_row0 + kBpGroupSize < seg.row_count) ? kBpGroupSize : (seg.row_count - g_row0);
        const uint8_t *seg_base = d_payload + seg.payload_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TQEX_VALID_BITMASK);

        const BpGroupHeader gh = DecodeBpGroupHeaderDev(seg_base, seg, g);
        if (gh.mode == TQEX_BP_CONSTANT) {
            if (tx == 0u) {
                if (!has_valid || HasAnyValidInRangeDev(seg, d_valid_bits, g_row0, g_rows)) {
                    emit(ExtendFixedRaw(gh.const_raw, w, sgn));
                }
            }
        } else if (gh.mode == TQEX_BP_CONSTANT_DELTA) {
            for (uint32_t i_base = 0u; i_base < g_rows; i_base += 256u) {
                const uint32_t i = i_base + tx;
                const bool ok = (i < g_rows) &&
                                (!has_valid || SegRowValidDev(seg, d_valid_bits, g_row0 + i));
                const int64_t v = ok ? ExtendFixedRaw(
                                           gh.const_raw * static_cast<uint64_t>(i) + gh.frame_raw,
                                           w, sgn)
                                     : 0LL;
                const U64 uv = static_cast<U64>(v);
                const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
                const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
                if (ok && !((lane > 0u) && (prev_ok != 0u) && (prev_uv == uv))) {
                    emit(v);
                }
            }
        } else if (gh.mode == TQEX_BP_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                const uint32_t lr = g_row0 + t0 + tx;
                const bool ok = (tx < t_rows) &&
                                (!has_valid || SegRowValidDev(seg, d_valid_bits, lr));
                const int64_t v =
                    ok ? ExtendFixedRaw(ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw) +
                                            gh.frame_raw,
                                        w, sgn)
                       : 0LL;
                const U64 uv = static_cast<U64>(v);
                const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
                const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
                if (ok && !((lane > 0u) && (prev_ok != 0u) && (prev_uv == uv))) {
                    emit(v);
                }
                __syncthreads();
            }
        } else if (gh.mode == TQEX_BP_DELTA_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            uint64_t carry = gh.delta_raw;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                uint64_t delta_u = 0ULL;
                if (tx < t_rows) {
                    delta_u = ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw) + gh.frame_raw;
                }
                s_scan[tx] = delta_u;
                BlockInclusiveScanU64(s_scan, tx);
                const uint32_t lr = g_row0 + t0 + tx;
                const bool ok = (tx < t_rows) &&
                                (!has_valid || SegRowValidDev(seg, d_valid_bits, lr));
                const int64_t v = ok ? ExtendFixedRaw(carry + s_scan[tx], w, sgn) : 0LL;
                const U64 uv = static_cast<U64>(v);
                const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
                const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
                if (ok && !((lane > 0u) && (prev_ok != 0u) && (prev_uv == uv))) {
                    emit(v);
                }
                carry += s_scan[255u];
                __syncthreads();
            }
        }
        __syncthreads();
    }

    if constexpr (!UseBitset) {
        if (local_zero != 0u) atomicOr(&s_zero, 1u);
        const unsigned blk_new = FcBlockReduceSum256(local_new);
        if (tx == 0u) {
            if (blk_new > 0u) {
                atomicAdd(reinterpret_cast<U64 *>(d_cnt), static_cast<U64>(blk_new));
            }
            if (s_zero != 0u) {
                atomicCAS(reinterpret_cast<U64 *>(d_cnt + 1), static_cast<U64>(0ULL),
                          static_cast<U64>(1ULL));
            }
        }
    }
}

template <bool UseBitset>
__launch_bounds__(256)
__global__ void FixedCompDistinctUncompKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                              const uint8_t *__restrict__ d_payload,
                                              const uint64_t *__restrict__ d_valid_bits,
                                              const ReduceWorkItem *__restrict__ items,
                                              uint32_t num_items,
                                              int64_t min_val, uint32_t *__restrict__ d_bits,
                                              uint64_t *__restrict__ d_table, uint32_t mask,
                                              uint64_t *__restrict__ d_cnt,
                                              uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_zero;
    __shared__ uint32_t s_abort;
    const uint32_t tx = threadIdx.x;
    const unsigned lane = FcLaneId();
    if (tx == 0u) {
        s_zero = 0u;
        s_abort = 0u;
    }
    __syncthreads();

    uint32_t local_new = 0u;
    uint32_t local_zero = 0u;
    bool has_last = false;
    int64_t last_v = 0LL;

    auto emit = [&](int64_t v) {
        if (has_last && v == last_v) return;
        has_last = true;
        last_v = v;
        if constexpr (UseBitset) {
            DistinctMarkBitDev(v, min_val, d_bits);
        } else {
            DistinctInsertHashDev(static_cast<uint64_t>(v), d_table, mask, local_new, local_zero,
                                  d_retry);
        }
    };

    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        if constexpr (!UseBitset) {
            if (wi != blockIdx.x) {
                __syncthreads();
                if (tx == 0u) s_abort = FcAtomicLoadRelaxed(d_retry);
                __syncthreads();
                if (s_abort != 0u) break;
            }
        }
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        if (seg.encoding == TQEX_FIXED_SEG_CONST_VAL) {
            if (tx == 0u) {
                if (HasAnyValidInRangeDev(seg, d_valid_bits, it.start, it.end - it.start)) {
                    emit(seg.const_val);
                }
            }
            continue;
        }
        const uint8_t *base = d_payload + seg.payload_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TQEX_VALID_BITMASK);
        for (uint32_t lr_base = it.start; lr_base < it.end; lr_base += 256u) {
            const uint32_t lr = lr_base + tx;
            const bool ok =
                (lr < it.end) && (!has_valid || SegRowValidDev(seg, d_valid_bits, lr));
            const int64_t v =
                ok ? ExtendFixedRaw(ReadAlignedRawU(base + static_cast<size_t>(lr) * w, w), w, sgn)
                   : 0LL;
            const U64 uv = static_cast<U64>(v);
            const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
            const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
            if (ok && !((lane > 0u) && (prev_ok != 0u) && (prev_uv == uv))) {
                emit(v);
            }
        }
    }

    if constexpr (!UseBitset) {
        if (local_zero != 0u) atomicOr(&s_zero, 1u);
        const unsigned blk_new = FcBlockReduceSum256(local_new);
        if (tx == 0u) {
            if (blk_new > 0u) {
                atomicAdd(reinterpret_cast<U64 *>(d_cnt), static_cast<U64>(blk_new));
            }
            if (s_zero != 0u) {
                atomicCAS(reinterpret_cast<U64 *>(d_cnt + 1), static_cast<U64>(0ULL),
                          static_cast<U64>(1ULL));
            }
        }
    }
}

__global__ void FixedCompBitsetPopcountKernel(const uint32_t *__restrict__ bits, uint32_t nw,
                                              uint64_t *__restrict__ out_cnt) {
    __shared__ uint64_t s[256];
    uint64_t acc = 0ULL;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < nw; i += gridDim.x * 256u) {
        acc += static_cast<uint64_t>(__popc(bits[i]));
    }
    const uint32_t tx = threadIdx.x;
    s[tx] = acc;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s[tx] += s[tx + off];
        __syncthreads();
    }
    if (tx == 0u && s[0] != 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(out_cnt), static_cast<U64>(s[0]));
    }
}

// L2-Resident 16-Way Radix-Partitioned Distinct Kernels for high-cardinality compressed columns.
// Eliminates DRAM random-access cache misses when the full distinct hash table exceeds GPU L2.
constexpr uint32_t kDistParts = 16u;
constexpr uint32_t kDistPartShift = 28u;
constexpr uint32_t kDistPartBlks = 256u;

__launch_bounds__(256)
__global__ void FixedCompDistinctPartHistRleKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                                   const uint8_t *__restrict__ d_payload,
                                                   const uint64_t *__restrict__ d_valid_bits,
                                                   const uint32_t *__restrict__ d_rle_prefix,
                                                   const ReduceWorkItem *__restrict__ items,
                                                   uint32_t num_items,
                                                   uint32_t *__restrict__ d_blk_hist,
                                                   uint64_t *__restrict__ d_cnt) {
    __shared__ uint32_t s_hist[kDistParts];
    __shared__ uint32_t s_zero;
    const uint32_t tx = threadIdx.x;
    const unsigned lane = FcLaneId();
    if (tx < kDistParts) s_hist[tx] = 0u;
    if (tx == 0u) s_zero = 0u;
    __syncthreads();

    const uint32_t per_blk = (num_items + kDistPartBlks - 1u) / kDistPartBlks;
    const uint32_t wi_lo = blockIdx.x * per_blk;
    const uint32_t wi_hi = (wi_lo + per_blk < num_items) ? (wi_lo + per_blk) : num_items;

    uint32_t local_zero = 0u;
    bool has_last = false;
    uint64_t last_uv = 0ULL;

    for (uint32_t wi = wi_lo; wi < wi_hi; ++wi) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool nonnull = (seg.seg_has_null == 0u && seg.valid_kind == TQEX_VALID_ALL_VALID);

        for (uint32_t k_base = it.start; k_base < it.end; k_base += 256u) {
            const uint32_t k = k_base + tx;
            bool ok = (k < it.end);
            int64_t v = 0LL;
            if (ok) {
                const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u));
                if (rl == 0u || (!nonnull && !HasAnyValidInRangeDev(seg, d_valid_bits, prefix[k], rl))) {
                    ok = false;
                } else {
                    v = ExtendFixedRaw(
                        ReadAlignedRawU(vals_ptr + static_cast<size_t>(k) * w, w), w, sgn);
                }
            }
            const U64 uv = ok ? static_cast<U64>(v) : 0ULL;
            const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
            const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
            if (!ok) continue;
            const bool dup_lane = (lane > 0u) && (prev_ok != 0u) && (prev_uv == uv);
            const bool dup_self = has_last && (static_cast<uint64_t>(uv) == last_uv);
            has_last = true;
            last_uv = static_cast<uint64_t>(uv);
            if (dup_lane || dup_self) continue;

            if (uv == 0ULL) {
                local_zero = 1u;
            } else {
                const uint32_t p = MixU64To32(static_cast<uint64_t>(uv)) >> kDistPartShift;
                atomicAdd(s_hist + p, 1u);
            }
        }
    }

    if (local_zero != 0u) atomicOr(&s_zero, 1u);
    __syncthreads();
    if (tx < kDistParts) {
        d_blk_hist[tx * kDistPartBlks + blockIdx.x] = s_hist[tx];
    }
    if (tx == 0u && s_zero != 0u) {
        atomicCAS(reinterpret_cast<U64 *>(d_cnt + 1), static_cast<U64>(0ULL),
                  static_cast<U64>(1ULL));
    }
}

__launch_bounds__(256)
__global__ void FixedCompDistinctPartScanKernel(const uint32_t *__restrict__ d_blk_hist,
                                                uint32_t *__restrict__ d_blk_off,
                                                uint32_t *__restrict__ d_part_off) {
    __shared__ uint32_t s[256];
    const uint32_t tx = threadIdx.x;
    uint32_t running = 0u;
    if (tx == 0u) d_part_off[0] = 0u;
    for (uint32_t p = 0u; p < kDistParts; ++p) {
        const uint32_t v = d_blk_hist[p * kDistPartBlks + tx];
        s[tx] = v;
        __syncthreads();
        for (uint32_t off = 1u; off < 256u; off <<= 1u) {
            const uint32_t add = (tx >= off) ? s[tx - off] : 0u;
            __syncthreads();
            s[tx] += add;
            __syncthreads();
        }
        d_blk_off[p * kDistPartBlks + tx] = running + (s[tx] - v);
        running += s[255u];
        if (tx == 0u) d_part_off[p + 1u] = running;
        __syncthreads();
    }
}

__launch_bounds__(256)
__global__ void FixedCompDistinctPartScatterRleKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                                      const uint8_t *__restrict__ d_payload,
                                                      const uint64_t *__restrict__ d_valid_bits,
                                                      const uint32_t *__restrict__ d_rle_prefix,
                                                      const ReduceWorkItem *__restrict__ items,
                                                      uint32_t num_items,
                                                      const uint32_t *__restrict__ d_blk_off,
                                                      uint64_t *__restrict__ d_part_vals) {
    __shared__ uint32_t s_off[kDistParts];
    const uint32_t tx = threadIdx.x;
    const unsigned lane = FcLaneId();
    if (tx < kDistParts) {
        s_off[tx] = d_blk_off[tx * kDistPartBlks + blockIdx.x];
    }
    __syncthreads();

    const uint32_t per_blk = (num_items + kDistPartBlks - 1u) / kDistPartBlks;
    const uint32_t wi_lo = blockIdx.x * per_blk;
    const uint32_t wi_hi = (wi_lo + per_blk < num_items) ? (wi_lo + per_blk) : num_items;

    bool has_last = false;
    uint64_t last_uv = 0ULL;

    for (uint32_t wi = wi_lo; wi < wi_hi; ++wi) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool nonnull = (seg.seg_has_null == 0u && seg.valid_kind == TQEX_VALID_ALL_VALID);

        for (uint32_t k_base = it.start; k_base < it.end; k_base += 256u) {
            const uint32_t k = k_base + tx;
            bool ok = (k < it.end);
            int64_t v = 0LL;
            if (ok) {
                const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u));
                if (rl == 0u || (!nonnull && !HasAnyValidInRangeDev(seg, d_valid_bits, prefix[k], rl))) {
                    ok = false;
                } else {
                    v = ExtendFixedRaw(
                        ReadAlignedRawU(vals_ptr + static_cast<size_t>(k) * w, w), w, sgn);
                }
            }
            const U64 uv = ok ? static_cast<U64>(v) : 0ULL;
            const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
            const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
            if (!ok) continue;
            const bool dup_lane = (lane > 0u) && (prev_ok != 0u) && (prev_uv == uv);
            const bool dup_self = has_last && (static_cast<uint64_t>(uv) == last_uv);
            has_last = true;
            last_uv = static_cast<uint64_t>(uv);
            if (dup_lane || dup_self || uv == 0ULL) continue;

            const uint32_t p = MixU64To32(static_cast<uint64_t>(uv)) >> kDistPartShift;
            const uint32_t dst = atomicAdd(s_off + p, 1u);
            d_part_vals[dst] = static_cast<uint64_t>(uv);
        }
    }
}

__launch_bounds__(256)
__global__ void ClearU64L2IfNonEmptyKernel(const uint32_t *__restrict__ d_part_off, uint32_t part,
                                           uint64_t *__restrict__ d_ht, uint32_t ht_cap,
                                           const uint32_t *__restrict__ d_retry) {
    if (d_part_off[part] >= d_part_off[part + 1u] || FcAtomicLoadRelaxed(d_retry) != 0u) return;
    uint4 *__restrict__ dst4 = reinterpret_cast<uint4 *>(d_ht);
    const uint32_t n4 = ht_cap >> 1u;
    const uint4 z4{0u, 0u, 0u, 0u};
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < n4; i += gridDim.x * 256u) {
        dst4[i] = z4;
    }
}

__launch_bounds__(256)
__global__ void ProbePartitionL2Kernel(const uint64_t *__restrict__ d_part_vals,
                                       const uint32_t *__restrict__ d_part_off, uint32_t part,
                                       uint64_t *__restrict__ d_ht, uint32_t ht_mask,
                                       uint64_t *__restrict__ d_cnt,
                                       uint32_t *__restrict__ d_retry) {
    const uint32_t p_lo = d_part_off[part];
    const uint32_t p_hi = d_part_off[part + 1u];
    if (p_lo >= p_hi || FcAtomicLoadRelaxed(d_retry) != 0u) return;

    uint32_t local_new = 0u;
    uint32_t local_zero = 0u;
    for (uint32_t i = p_lo + blockIdx.x * 256u + threadIdx.x; i < p_hi; i += gridDim.x * 256u) {
        DistinctInsertHashDev(d_part_vals[i], d_ht, ht_mask, local_new, local_zero, d_retry);
    }
    const unsigned blk_new = FcBlockReduceSum256(local_new);
    if (threadIdx.x == 0u && blk_new > 0u) {
        atomicAdd(reinterpret_cast<U64 *>(d_cnt), static_cast<U64>(blk_new));
    }
}

// ============================================================================
// 6. Tier A Direct Compressed GROUP BY COUNT(*) Top-N (FixedCompCountTopN)
// ============================================================================

struct FixedCompCountSlot {
    uint64_t key_enc; // 0 = empty; else key ^ kFixedCompEmptyMask
    uint64_t count;
};

__device__ __forceinline__ void FixedCompHashAddWeightedDev(
    int64_t v, uint64_t weight, FixedCompCountSlot *__restrict__ table, uint32_t mask,
    uint32_t *__restrict__ retry, uint64_t hash_xor) {
    if (weight == 0ULL) return;
    const uint64_t enc = static_cast<uint64_t>(v) ^ kFixedCompEmptyMask;
    if (enc == 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(&table[mask + 1u].count), static_cast<U64>(weight));
        return;
    }
    const uint32_t base = MixU64To32(static_cast<uint64_t>(v) ^ hash_xor) & mask;
    for (uint32_t p = 0u; p < 512u; ++p) {
        const uint32_t s = (base + p) & mask;
        const uint64_t cur = table[s].key_enc;
        if (cur == enc) {
            atomicAdd(reinterpret_cast<U64 *>(&table[s].count), static_cast<U64>(weight));
            return;
        }
        if (cur == 0ULL) {
            const uint64_t prev = static_cast<uint64_t>(
                atomicCAS(reinterpret_cast<U64 *>(&table[s].key_enc), static_cast<U64>(0ULL),
                          static_cast<U64>(enc)));
            if (prev == 0ULL || prev == enc) {
                atomicAdd(reinterpret_cast<U64 *>(&table[s].count), static_cast<U64>(weight));
                return;
            }
        }
    }
    atomicOr(retry, 1u);
}

// Mode: 0 = dense array, 1 = direct hash table, 2 = L2 sketch pass, 3 = sketch-filtered hash insert
template <int Mode>
__device__ __forceinline__ void CountEmitWeightedDev(
    int64_t v, uint64_t weight, int64_t min_key, int32_t has_ne, int64_t ne_val,
    uint64_t *__restrict__ d_dense, FixedCompCountSlot *__restrict__ d_table, uint32_t table_mask,
    uint32_t *__restrict__ d_sketch, uint32_t sketch_mask, uint32_t sketch_thresh,
    uint32_t *__restrict__ d_retry) {
    if (weight == 0ULL) return;
    if (has_ne && v == ne_val) return;
    if constexpr (Mode == 0) {
        const uint32_t slot =
            static_cast<uint32_t>(static_cast<uint64_t>(v) - static_cast<uint64_t>(min_key));
        atomicAdd(reinterpret_cast<U64 *>(d_dense + slot), static_cast<U64>(weight));
    } else if constexpr (Mode == 1) {
        FixedCompHashAddWeightedDev(v, weight, d_table, table_mask, d_retry, 0ULL);
    } else if constexpr (Mode == 2) {
        const uint32_t b = MixU64To32(static_cast<uint64_t>(v)) & sketch_mask;
        atomicAdd(d_sketch + b, static_cast<uint32_t>(weight));
    } else {
        const uint32_t b = MixU64To32(static_cast<uint64_t>(v)) & sketch_mask;
        if (d_sketch[b] >= sketch_thresh) {
            FixedCompHashAddWeightedDev(v, weight, d_table, table_mask, d_retry,
                                        0x9E3779B97F4A7C15ULL);
        }
    }
}

template <int Mode>
__global__ void FixedCompCountRleKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                        const uint8_t *__restrict__ d_payload,
                                        const uint64_t *__restrict__ d_valid_bits,
                                        const uint32_t *__restrict__ d_rle_prefix,
                                        const ReduceWorkItem *__restrict__ items,
                                        uint32_t num_items,
                                        int64_t min_key, int32_t has_ne, int64_t ne_val,
                                        uint64_t *__restrict__ d_dense,
                                        FixedCompCountSlot *__restrict__ d_table,
                                        uint32_t table_mask,
                                        uint32_t *__restrict__ d_sketch, uint32_t sketch_mask,
                                        uint32_t sketch_thresh,
                                        uint64_t *__restrict__ d_null_cnt,
                                        uint32_t *__restrict__ d_retry) {
    uint64_t local_null = 0ULL;
    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool nonnull = (seg.seg_has_null == 0u && seg.valid_kind == TQEX_VALID_ALL_VALID);

        for (uint32_t k = it.start + threadIdx.x; k < it.end; k += 256u) {
            const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u));
            if (rl == 0u) continue;
            const uint32_t vc = nonnull ? rl : CountValidRangeDev(seg, d_valid_bits, prefix[k], rl);
            if (!has_ne && vc < rl) {
                local_null += static_cast<uint64_t>(rl - vc);
            }
            if (vc > 0u) {
                const int64_t v = ExtendFixedRaw(
                    ReadUnalignedRawU(vals_ptr + static_cast<size_t>(k) * w, w), w, sgn);
                CountEmitWeightedDev<Mode>(v, static_cast<uint64_t>(vc), min_key, has_ne, ne_val,
                                           d_dense, d_table, table_mask, d_sketch, sketch_mask,
                                           sketch_thresh, d_retry);
            }
        }
    }
    if (local_null > 0ULL && d_null_cnt) {
        atomicAdd(reinterpret_cast<U64 *>(d_null_cnt), static_cast<U64>(local_null));
    }
}

template <int Mode>
__global__ void FixedCompCountBpKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                       const uint8_t *__restrict__ d_payload,
                                       const uint64_t *__restrict__ d_valid_bits,
                                       const uint32_t *__restrict__ d_bp_segs,
                                       const uint32_t *__restrict__ d_bp_prefix,
                                       uint32_t num_bp_segs, uint32_t total_groups,
                                       int64_t min_key, int32_t has_ne, int64_t ne_val,
                                       uint64_t *__restrict__ d_dense,
                                       FixedCompCountSlot *__restrict__ d_table,
                                       uint32_t table_mask,
                                       uint32_t *__restrict__ d_sketch, uint32_t sketch_mask,
                                       uint32_t sketch_thresh,
                                       uint64_t *__restrict__ d_null_cnt,
                                       uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_bp[512];
    __shared__ uint64_t s_scan[256];
    const uint32_t tx = threadIdx.x;

    bool has_cur = false;
    int64_t cur_v = 0LL;
    uint64_t cur_c = 0ULL;
    uint64_t local_null = 0ULL;

    auto flush_cur = [&]() {
        if (has_cur && cur_c > 0ULL) {
            CountEmitWeightedDev<Mode>(cur_v, cur_c, min_key, has_ne, ne_val, d_dense, d_table,
                                       table_mask, d_sketch, sketch_mask, sketch_thresh, d_retry);
            cur_c = 0ULL;
            has_cur = false;
        }
    };

    auto push_val = [&](int64_t v) {
        if (has_ne && v == ne_val) return;
        if (has_cur && v == cur_v) {
            ++cur_c;
        } else {
            flush_cur();
            has_cur = true;
            cur_v = v;
            cur_c = 1ULL;
        }
    };

    for (uint32_t gid = blockIdx.x; gid < total_groups; gid += gridDim.x) {
        uint32_t lo = 0u, hi = num_bp_segs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_bp_prefix[mid] <= gid) lo = mid;
            else hi = mid;
        }
        const FixedCompSegDesc seg = d_segs[d_bp_segs[lo]];
        const uint32_t g = gid - d_bp_prefix[lo];
        const uint32_t g_row0 = g * kBpGroupSize;
        const uint32_t g_rows =
            (g_row0 + kBpGroupSize < seg.row_count) ? kBpGroupSize : (seg.row_count - g_row0);
        const uint8_t *seg_base = d_payload + seg.payload_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TQEX_VALID_BITMASK);

        const BpGroupHeader gh = DecodeBpGroupHeaderDev(seg_base, seg, g);
        if (gh.mode == TQEX_BP_CONSTANT) {
            if (tx == 0u) {
                const uint32_t vc =
                    has_valid ? CountValidRangeDev(seg, d_valid_bits, g_row0, g_rows) : g_rows;
                if (!has_ne && vc < g_rows) {
                    local_null += static_cast<uint64_t>(g_rows - vc);
                }
                if (vc > 0u) {
                    CountEmitWeightedDev<Mode>(ExtendFixedRaw(gh.const_raw, w, sgn),
                                               static_cast<uint64_t>(vc), min_key, has_ne, ne_val,
                                               d_dense, d_table, table_mask, d_sketch, sketch_mask,
                                               sketch_thresh, d_retry);
                }
            }
        } else if (gh.mode == TQEX_BP_CONSTANT_DELTA) {
            for (uint32_t i = tx; i < g_rows; i += 256u) {
                if (has_valid && !SegRowValidDev(seg, d_valid_bits, g_row0 + i)) {
                    if (!has_ne) ++local_null;
                    continue;
                }
                push_val(
                    ExtendFixedRaw(gh.const_raw * static_cast<uint64_t>(i) + gh.frame_raw, w, sgn));
            }
        } else if (gh.mode == TQEX_BP_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                if (tx < t_rows) {
                    const uint32_t lr = g_row0 + t0 + tx;
                    if (has_valid && !SegRowValidDev(seg, d_valid_bits, lr)) {
                        if (!has_ne) ++local_null;
                    } else {
                        const uint64_t u = ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                        push_val(ExtendFixedRaw(u + gh.frame_raw, w, sgn));
                    }
                }
                __syncthreads();
            }
        } else if (gh.mode == TQEX_BP_DELTA_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            uint64_t carry = gh.delta_raw;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                uint64_t delta_u = 0ULL;
                if (tx < t_rows) {
                    delta_u = ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw) + gh.frame_raw;
                }
                s_scan[tx] = delta_u;
                BlockInclusiveScanU64(s_scan, tx);
                if (tx < t_rows) {
                    const uint32_t lr = g_row0 + t0 + tx;
                    if (has_valid && !SegRowValidDev(seg, d_valid_bits, lr)) {
                        if (!has_ne) ++local_null;
                    } else {
                        push_val(ExtendFixedRaw(carry + s_scan[tx], w, sgn));
                    }
                }
                carry += s_scan[255u];
                __syncthreads();
            }
        }
        __syncthreads();
    }

    flush_cur();
    if (local_null > 0ULL && d_null_cnt) {
        atomicAdd(reinterpret_cast<U64 *>(d_null_cnt), static_cast<U64>(local_null));
    }
}

template <int Mode>
__global__ void FixedCompCountUncompKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                           const uint8_t *__restrict__ d_payload,
                                           const uint64_t *__restrict__ d_valid_bits,
                                           const ReduceWorkItem *__restrict__ items,
                                           uint32_t num_items,
                                           int64_t min_key, int32_t has_ne, int64_t ne_val,
                                           uint64_t *__restrict__ d_dense,
                                           FixedCompCountSlot *__restrict__ d_table,
                                           uint32_t table_mask,
                                           uint32_t *__restrict__ d_sketch, uint32_t sketch_mask,
                                           uint32_t sketch_thresh,
                                           uint64_t *__restrict__ d_null_cnt,
                                           uint32_t *__restrict__ d_retry) {
    bool has_cur = false;
    int64_t cur_v = 0LL;
    uint64_t cur_c = 0ULL;
    uint64_t local_null = 0ULL;

    auto flush_cur = [&]() {
        if (has_cur && cur_c > 0ULL) {
            CountEmitWeightedDev<Mode>(cur_v, cur_c, min_key, has_ne, ne_val, d_dense, d_table,
                                       table_mask, d_sketch, sketch_mask, sketch_thresh, d_retry);
            cur_c = 0ULL;
            has_cur = false;
        }
    };

    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        if (seg.encoding == TQEX_FIXED_SEG_CONST_VAL) {
            if (threadIdx.x == 0u) {
                const uint32_t cnt = it.end - it.start;
                const uint32_t vc = CountValidRangeDev(seg, d_valid_bits, it.start, cnt);
                if (!has_ne && vc < cnt) local_null += static_cast<uint64_t>(cnt - vc);
                if (vc > 0u) {
                    CountEmitWeightedDev<Mode>(seg.const_val, static_cast<uint64_t>(vc), min_key,
                                               has_ne, ne_val, d_dense, d_table, table_mask,
                                               d_sketch, sketch_mask, sketch_thresh, d_retry);
                }
            }
            continue;
        }
        const uint8_t *base = d_payload + seg.payload_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TQEX_VALID_BITMASK);
        for (uint32_t lr = it.start + threadIdx.x; lr < it.end; lr += 256u) {
            if (has_valid && !SegRowValidDev(seg, d_valid_bits, lr)) {
                if (!has_ne) ++local_null;
                continue;
            }
            const int64_t v =
                ExtendFixedRaw(ReadUnalignedRawU(base + static_cast<size_t>(lr) * w, w), w, sgn);
            if (has_ne && v == ne_val) continue;
            if (has_cur && v == cur_v) {
                ++cur_c;
            } else {
                flush_cur();
                has_cur = true;
                cur_v = v;
                cur_c = 1ULL;
            }
        }
    }

    flush_cur();
    if (local_null > 0ULL && d_null_cnt) {
        atomicAdd(reinterpret_cast<U64 *>(d_null_cnt), static_cast<U64>(local_null));
    }
}

__global__ void FixedCompCountHistKernel(const FixedCompCountSlot *__restrict__ table,
                                         uint32_t cap, uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c > 0ULL && table[i].key_enc != 0ULL) {
            const uint32_t bin = 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
            atomicAdd(sh + bin, 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x] != 0u) {
        atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
    }
}

__global__ void FixedCompSketchHistKernel(const uint32_t *__restrict__ sketch, uint32_t sketch_size,
                                          uint32_t *__restrict__ bin_cnt,
                                          uint64_t *__restrict__ bin_rows) {
    __shared__ uint32_t s_cnt[32];
    __shared__ uint64_t s_rows[32];
    const uint32_t tx = threadIdx.x;
    if (tx < 32u) {
        s_cnt[tx] = 0u;
        s_rows[tx] = 0ULL;
    }
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + tx; i < sketch_size; i += gridDim.x * 256u) {
        const uint32_t c = sketch[i];
        if (c > 0u) {
            const uint32_t bin = 31u - static_cast<uint32_t>(__clz(static_cast<int>(c)));
            atomicAdd(s_cnt + bin, 1u);
            atomicAdd(reinterpret_cast<U64 *>(s_rows + bin), static_cast<U64>(c));
        }
    }
    __syncthreads();
    if (tx < 32u && s_cnt[tx] > 0u) {
        atomicAdd(bin_cnt + tx, s_cnt[tx]);
        atomicAdd(reinterpret_cast<U64 *>(bin_rows + tx), static_cast<U64>(s_rows[tx]));
    }
}

__global__ void FixedCompCountCollectKernel(const FixedCompCountSlot *__restrict__ table,
                                            uint32_t cap, uint64_t min_cnt,
                                            FixedCountRow *__restrict__ out,
                                            uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c >= min_cnt && table[i].key_enc != 0ULL) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kFixedCompMaxCands) {
                out[pos] = {static_cast<int64_t>(table[i].key_enc ^ kFixedCompEmptyMask), c, 0, 0};
            }
        }
    }
}

// ============================================================================
// 7. Tier A ZoneMap-Pruned Compressed Point Lookup (FixedCompPointSelectI64)
// ============================================================================

__global__ void FixedCompPointSelectRleKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                              const uint8_t *__restrict__ d_payload,
                                              const uint64_t *__restrict__ d_valid_bits,
                                              const uint32_t *__restrict__ d_rle_prefix,
                                              const ReduceWorkItem *__restrict__ items,
                                              uint32_t num_items, int64_t eq_val,
                                              uint32_t max_rows,
                                              uint32_t *__restrict__ out_rids,
                                              uint32_t *__restrict__ out_cnt) {
    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool nonnull = (seg.seg_has_null == 0u && seg.valid_kind == TQEX_VALID_ALL_VALID);

        for (uint32_t k = it.start + threadIdx.x; k < it.end; k += 256u) {
            const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u));
            if (rl == 0u) continue;
            const int64_t v =
                ExtendFixedRaw(ReadUnalignedRawU(vals_ptr + static_cast<size_t>(k) * w, w), w, sgn);
            if (v != eq_val) continue;
            const uint32_t base_loc = prefix[k];
            if (nonnull) {
                const uint32_t pos = atomicAdd(out_cnt, rl);
                if (pos < max_rows) {
                    const uint32_t take = (pos + rl <= max_rows) ? rl : (max_rows - pos);
                    const uint32_t base_abs = static_cast<uint32_t>(seg.row_start) + base_loc;
                    for (uint32_t j = 0u; j < take; ++j) {
                        out_rids[pos + j] = base_abs + j;
                    }
                }
            } else {
                for (uint32_t j = 0u; j < rl; ++j) {
                    const uint32_t lr = base_loc + j;
                    if (SegRowValidDev(seg, d_valid_bits, lr)) {
                        const uint32_t pos = atomicAdd(out_cnt, 1u);
                        if (pos < max_rows) {
                            out_rids[pos] = static_cast<uint32_t>(seg.row_start) + lr;
                        }
                    }
                }
            }
        }
    }
}

__global__ void FixedCompPointSelectBpKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                             const uint8_t *__restrict__ d_payload,
                                             const uint64_t *__restrict__ d_valid_bits,
                                             const uint32_t *__restrict__ d_bp_segs,
                                             const uint32_t *__restrict__ d_bp_prefix,
                                             uint32_t num_bp_segs, uint32_t total_groups,
                                             int64_t eq_val, uint32_t max_rows,
                                             uint32_t *__restrict__ out_rids,
                                             uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t s_bp[512];
    __shared__ uint64_t s_scan[256];
    const uint32_t tx = threadIdx.x;

    for (uint32_t gid = blockIdx.x; gid < total_groups; gid += gridDim.x) {
        uint32_t lo = 0u, hi = num_bp_segs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_bp_prefix[mid] <= gid) lo = mid;
            else hi = mid;
        }
        const FixedCompSegDesc seg = d_segs[d_bp_segs[lo]];
        const uint32_t g = gid - d_bp_prefix[lo];
        const uint32_t g_row0 = g * kBpGroupSize;
        const uint32_t g_rows =
            (g_row0 + kBpGroupSize < seg.row_count) ? kBpGroupSize : (seg.row_count - g_row0);
        const uint8_t *seg_base = d_payload + seg.payload_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TQEX_VALID_BITMASK);
        const uint32_t seg_abs = static_cast<uint32_t>(seg.row_start);

        const BpGroupHeader gh = DecodeBpGroupHeaderDev(seg_base, seg, g);
        if (gh.mode == TQEX_BP_CONSTANT) {
            if (ExtendFixedRaw(gh.const_raw, w, sgn) == eq_val) {
                for (uint32_t i = tx; i < g_rows; i += 256u) {
                    const uint32_t lr = g_row0 + i;
                    if (!has_valid || SegRowValidDev(seg, d_valid_bits, lr)) {
                        const uint32_t pos = atomicAdd(out_cnt, 1u);
                        if (pos < max_rows) out_rids[pos] = seg_abs + lr;
                    }
                }
            }
        } else if (gh.mode == TQEX_BP_CONSTANT_DELTA) {
            for (uint32_t i = tx; i < g_rows; i += 256u) {
                const uint32_t lr = g_row0 + i;
                if (has_valid && !SegRowValidDev(seg, d_valid_bits, lr)) continue;
                const int64_t v =
                    ExtendFixedRaw(gh.const_raw * static_cast<uint64_t>(i) + gh.frame_raw, w, sgn);
                if (v == eq_val) {
                    const uint32_t pos = atomicAdd(out_cnt, 1u);
                    if (pos < max_rows) out_rids[pos] = seg_abs + lr;
                }
            }
        } else if (gh.mode == TQEX_BP_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                if (tx < t_rows) {
                    const uint32_t lr = g_row0 + t0 + tx;
                    if (!has_valid || SegRowValidDev(seg, d_valid_bits, lr)) {
                        const uint64_t u = ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                        if (ExtendFixedRaw(u + gh.frame_raw, w, sgn) == eq_val) {
                            const uint32_t pos = atomicAdd(out_cnt, 1u);
                            if (pos < max_rows) out_rids[pos] = seg_abs + lr;
                        }
                    }
                }
                __syncthreads();
            }
        } else if (gh.mode == TQEX_BP_DELTA_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            uint64_t carry = gh.delta_raw;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                uint64_t delta_u = 0ULL;
                if (tx < t_rows) {
                    delta_u = ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw) + gh.frame_raw;
                }
                s_scan[tx] = delta_u;
                BlockInclusiveScanU64(s_scan, tx);
                if (tx < t_rows) {
                    const uint32_t lr = g_row0 + t0 + tx;
                    if (!has_valid || SegRowValidDev(seg, d_valid_bits, lr)) {
                        if (ExtendFixedRaw(carry + s_scan[tx], w, sgn) == eq_val) {
                            const uint32_t pos = atomicAdd(out_cnt, 1u);
                            if (pos < max_rows) out_rids[pos] = seg_abs + lr;
                        }
                    }
                }
                carry += s_scan[255u];
                __syncthreads();
            }
        }
        __syncthreads();
    }
}

__global__ void FixedCompPointSelectUncompKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                                 const uint8_t *__restrict__ d_payload,
                                                 const uint64_t *__restrict__ d_valid_bits,
                                                 const ReduceWorkItem *__restrict__ items,
                                                 uint32_t num_items, int64_t eq_val,
                                                 uint32_t max_rows,
                                                 uint32_t *__restrict__ out_rids,
                                                 uint32_t *__restrict__ out_cnt) {
    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint32_t seg_abs = static_cast<uint32_t>(seg.row_start);
        const bool is_const = (seg.encoding == TQEX_FIXED_SEG_CONST_VAL);
        const uint8_t *base = is_const ? nullptr : (d_payload + seg.payload_off);
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TQEX_VALID_BITMASK);

        if (is_const && seg.const_val != eq_val) continue;

        for (uint32_t lr = it.start + threadIdx.x; lr < it.end; lr += 256u) {
            if (has_valid && !SegRowValidDev(seg, d_valid_bits, lr)) continue;
            const int64_t v =
                is_const ? seg.const_val
                         : ExtendFixedRaw(ReadUnalignedRawU(base + static_cast<size_t>(lr) * w, w),
                                          w, sgn);
            if (v == eq_val) {
                const uint32_t pos = atomicAdd(out_cnt, 1u);
                if (pos < max_rows) out_rids[pos] = seg_abs + lr;
            }
        }
    }
}

// ============================================================================
// 8. Tier A Per-Segment RLE-Aware Grouped Distinct + Aggs
// ============================================================================

enum MergedDistIntervalKind : uint8_t {
    IV_BOTH_RLE_NONNULL = 0,
    IV_KEY_PACKED_DIST_RLE_NONNULL = 1,
    IV_FALLBACK_ROWWISE = 2,
};

struct MergedDistInterval {
    uint64_t row_start;
    uint64_t row_end;
    uint32_t k_seg_idx;
    uint32_t d_seg_idx;
    uint8_t kind;
    uint8_t _pad[7];
};

struct MergedStatsRleInterval {
    uint64_t row_start;
    uint64_t row_end;
    uint32_t k_seg_idx;
    uint32_t s_seg_idx;
    uint32_t a_seg_idx;
    uint32_t _pad;
};

struct KeyPackedWorkTask {
    uint32_t iv_idx;
    uint32_t unit_start; // BP group idx, or local row start for non-BP k_seg
    uint32_t unit_end;   // BP group end (exclusive), or local row end
    uint32_t _pad;
};

struct BothRleChunkTask {
    uint64_t row_start;
    uint64_t row_end;
    uint32_t k_seg_idx;
    uint32_t d_seg_idx;
};

// Lightweight cursor over a non-null RLE or non-null CONST_VAL segment.
struct NonNullRleCursor {
    uint64_t cur_row = 0ULL;
    uint64_t run_end = 0ULL;
    int64_t val = 0LL;
    uint32_t run_idx = 0u;
    uint32_t entry_count = 0u;
    uint8_t is_const = 0u;
    uint8_t src_width = 8u;
    uint8_t is_signed = 1u;
    const uint8_t *vals_ptr = nullptr;
    const uint8_t *counts_ptr = nullptr;
    const uint32_t *prefix = nullptr;
    uint64_t seg_row_start = 0ULL;

    __device__ __forceinline__ void Init(const FixedCompSegDesc &seg,
                                         const uint8_t *d_payload,
                                         const uint32_t *d_rle_prefix,
                                         uint64_t start_abs_row) {
        cur_row = start_abs_row;
        seg_row_start = seg.row_start;
        src_width = seg.src_width;
        is_signed = seg.is_signed;
        if (seg.encoding == TQEX_FIXED_SEG_CONST_VAL) {
            is_const = 1u;
            val = seg.const_val;
            run_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
            entry_count = 1u;
            run_idx = 0u;
        } else {
            is_const = 0u;
            vals_ptr = d_payload + seg.payload_off + 8u;
            counts_ptr = d_payload + seg.payload_off + seg.aux_off;
            prefix = d_rle_prefix + seg.rle_prefix_off;
            entry_count = seg.entry_count;
            const uint32_t loc = static_cast<uint32_t>(start_abs_row - seg.row_start);
            run_idx = FindRleRunDev(prefix, entry_count, loc);
            const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + run_idx * 2u));
            run_end = seg.row_start + static_cast<uint64_t>(prefix[run_idx] + rl);
            val = ExtendFixedRaw(
                ReadUnalignedRawU(vals_ptr + static_cast<size_t>(run_idx) * src_width, src_width),
                src_width, is_signed);
        }
    }

    __device__ __forceinline__ void AdvanceTo(uint64_t next_abs_row) {
        cur_row = next_abs_row;
        if (is_const || cur_row < run_end) return;
        ++run_idx;
        while (run_idx < entry_count) {
            const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + run_idx * 2u));
            if (rl == 0u) {
                ++run_idx;
                continue;
            }
            const uint64_t r_end = seg_row_start + static_cast<uint64_t>(prefix[run_idx] + rl);
            if (r_end > cur_row) {
                run_end = r_end;
                val = ExtendFixedRaw(
                    ReadUnalignedRawU(vals_ptr + static_cast<size_t>(run_idx) * src_width,
                                      src_width),
                    src_width, is_signed);
                return;
            }
            ++run_idx;
        }
        run_end = cur_row;
    }
};

__device__ __forceinline__ void InlineDistinctInsertDev(
    uint32_t wu, uint64_t uv,
    const uint32_t *__restrict__ sh_off, const uint32_t *__restrict__ sh_cap,
    uint32_t *__restrict__ sh_dist, uint32_t *__restrict__ sh_zero,
    uint64_t *__restrict__ d_val_sets, uint32_t *__restrict__ d_retry) {
    if (uv == 0ULL) {
        if (sh_zero[wu] == 0u) atomicOr(sh_zero + wu, 1u);
        return;
    }
    const uint32_t cap = sh_cap[wu];
    uint64_t *__restrict__ set_ptr = d_val_sets + static_cast<size_t>(sh_off[wu]);
    uint32_t pos = static_cast<uint32_t>(
        (static_cast<uint64_t>(MixU64To32(uv)) * static_cast<uint64_t>(cap)) >> 32);
    const uint32_t max_probes = (cap < 1024u) ? cap : 1024u;
    for (uint32_t p = 0u; p < max_probes; ++p) {
        const uint64_t cur = set_ptr[pos];
        if (cur == uv) return;
        if (cur == 0ULL) {
            const uint64_t prev = static_cast<uint64_t>(
                atomicCAS(reinterpret_cast<U64 *>(set_ptr + pos), static_cast<U64>(0ULL),
                          static_cast<U64>(uv)));
            if (prev == 0ULL) {
                atomicAdd(sh_dist + wu, 1u);
                return;
            }
            if (prev == uv) return;
        }
        if (++pos == cap) pos = 0u;
    }
    atomicOr(d_retry, 1u);
}

// Step 1 (multi-column RLE intervals): 2/3-pointer run-interval merge for non-null RLE/CONST.
template <bool HasSum, bool HasAvg>
__global__ void MergedRleGroupStatsKernel(
    const FixedCompSegDesc *__restrict__ k_segs, const uint8_t *__restrict__ k_payload,
    const uint32_t *__restrict__ k_prefix, int64_t min_key,
    const FixedCompSegDesc *__restrict__ s_segs, const uint8_t *__restrict__ s_payload,
    const uint32_t *__restrict__ s_prefix,
    const FixedCompSegDesc *__restrict__ a_segs, const uint8_t *__restrict__ a_payload,
    const uint32_t *__restrict__ a_prefix,
    const MergedStatsRleInterval *__restrict__ chunks, uint32_t num_chunks,
    uint64_t *__restrict__ d_rows,
    int64_t *__restrict__ d_sum_hi, int64_t *__restrict__ d_sum_lo, uint64_t *__restrict__ d_sum_n,
    int64_t *__restrict__ d_avg_hi, int64_t *__restrict__ d_avg_lo, uint64_t *__restrict__ d_avg_n) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;

    for (uint32_t ci = tid; ci < num_chunks; ci += stride) {
        const MergedStatsRleInterval ch = chunks[ci];
        if (ch.row_start >= ch.row_end) continue;

        NonNullRleCursor ck{};
        ck.Init(k_segs[ch.k_seg_idx], k_payload, k_prefix, ch.row_start);
        NonNullRleCursor cs{};
        if constexpr (HasSum) {
            cs.Init(s_segs[ch.s_seg_idx], s_payload, s_prefix, ch.row_start);
        }
        NonNullRleCursor ca{};
        if constexpr (HasAvg) {
            ca.Init(a_segs[ch.a_seg_idx], a_payload, a_prefix, ch.row_start);
        }

        uint32_t cur_slot = 0xFFFFFFFFu;
        uint64_t acc_rows = 0ULL;
        int64_t acc_sh = 0LL, acc_sl = 0LL, acc_ah = 0LL, acc_al = 0LL;

        auto flush_slot = [&]() {
            if (cur_slot == 0xFFFFFFFFu || acc_rows == 0ULL) return;
            atomicAdd(reinterpret_cast<U64 *>(d_rows + cur_slot), static_cast<U64>(acc_rows));
            if constexpr (HasSum) {
                Normalize128(acc_sh, acc_sl);
                if (acc_sh != 0LL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_sum_hi + cur_slot),
                              static_cast<U64>(acc_sh));
                }
                if (acc_sl != 0LL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_sum_lo + cur_slot),
                              static_cast<U64>(acc_sl));
                }
                if (d_sum_n) {
                    atomicAdd(reinterpret_cast<U64 *>(d_sum_n + cur_slot),
                              static_cast<U64>(acc_rows));
                }
            }
            if constexpr (HasAvg) {
                Normalize128(acc_ah, acc_al);
                if (acc_ah != 0LL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_avg_hi + cur_slot),
                              static_cast<U64>(acc_ah));
                }
                if (acc_al != 0LL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_avg_lo + cur_slot),
                              static_cast<U64>(acc_al));
                }
                if (d_avg_n) {
                    atomicAdd(reinterpret_cast<U64 *>(d_avg_n + cur_slot),
                              static_cast<U64>(acc_rows));
                }
            }
            acc_rows = 0ULL;
            acc_sh = 0LL;
            acc_sl = 0LL;
            acc_ah = 0LL;
            acc_al = 0LL;
        };

        uint64_t row = ch.row_start;
        while (row < ch.row_end) {
            uint64_t next_end = ch.row_end;
            if (ck.run_end < next_end) next_end = ck.run_end;
            if constexpr (HasSum) {
                if (cs.run_end < next_end) next_end = cs.run_end;
            }
            if constexpr (HasAvg) {
                if (ca.run_end < next_end) next_end = ca.run_end;
            }
            if (next_end <= row) break;
            const uint64_t step = next_end - row;
            const uint32_t slot = static_cast<uint32_t>(
                static_cast<uint64_t>(ck.val) - static_cast<uint64_t>(min_key));
            if (slot != cur_slot) {
                flush_slot();
                cur_slot = slot;
            }
            acc_rows += step;
            if constexpr (HasSum) {
                AddWeighted128(acc_sh, acc_sl, cs.val, step);
            }
            if constexpr (HasAvg) {
                AddWeighted128(acc_ah, acc_al, ca.val, step);
            }
            row = next_end;
            if (row < ch.row_end) {
                ck.AdvanceTo(row);
                if constexpr (HasSum) cs.AdvanceTo(row);
                if constexpr (HasAvg) ca.AdvanceTo(row);
            }
        }
        flush_slot();
    }
}

// Step 1 (tile fallback for mixed/BitPacking/nullable multi-column intervals)
// Uses a 256/512-slot LDS hot-slot combiner to eliminate global atomic contention on skewed groups.
template <bool HasSum, bool HasAvg>
__launch_bounds__(256)
__global__ void DenseGroupStatsTileKernel(
    const void *__restrict__ k_data, uint8_t k_w, const uint8_t *__restrict__ k_valid,
    int64_t min_key, uint32_t span,
    const void *__restrict__ s_data, uint8_t s_w, const uint8_t *__restrict__ s_valid,
    const void *__restrict__ a_data, uint8_t a_w, const uint8_t *__restrict__ a_valid,
    uint64_t k_off, uint64_t s_off, uint64_t a_off, uint32_t n,
    uint64_t *__restrict__ d_rows,
    int64_t *__restrict__ d_sum_hi, int64_t *__restrict__ d_sum_lo, uint64_t *__restrict__ d_sum_n,
    int64_t *__restrict__ d_avg_hi, int64_t *__restrict__ d_avg_lo, uint64_t *__restrict__ d_avg_n) {
    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (static_cast<uint64_t>(n) + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= n) return;
    const uint64_t blk_end = (blk_start + chunk < n) ? (blk_start + chunk) : n;

    constexpr uint32_t kCap = (HasSum || HasAvg) ? 256u : 512u;
    constexpr uint32_t kMask = kCap - 1u;
    constexpr uint32_t kShift = (HasSum || HasAvg) ? 24u : 23u;
    constexpr uint32_t kSumCap = HasSum ? kCap : 1u;
    constexpr uint32_t kAvgCap = HasAvg ? kCap : 1u;

    __shared__ uint32_t s_slot[kCap];
    __shared__ uint32_t s_rows[kCap];
    __shared__ int64_t s_sum_hi[kSumCap];
    __shared__ int64_t s_sum_lo[kSumCap];
    __shared__ uint32_t s_sum_n[kSumCap];
    __shared__ int64_t s_avg_hi[kAvgCap];
    __shared__ int64_t s_avg_lo[kAvgCap];
    __shared__ uint32_t s_avg_n[kAvgCap];

    const bool direct_map = (span < kCap);
    #pragma unroll
    for (uint32_t j = threadIdx.x; j < kCap; j += 256u) {
        if (!direct_map) s_slot[j] = 0xFFFFFFFFu;
        s_rows[j] = 0u;
        if constexpr (HasSum) {
            s_sum_hi[j] = 0LL;
            s_sum_lo[j] = 0LL;
            s_sum_n[j] = 0u;
        }
        if constexpr (HasAvg) {
            s_avg_hi[j] = 0LL;
            s_avg_lo[j] = 0LL;
            s_avg_n[j] = 0u;
        }
    }
    __syncthreads();

    uint32_t cur_slot = 0xFFFFFFFFu;
    uint32_t acc_rows = 0u;
    int64_t acc_sh = 0LL, acc_sl = 0LL, acc_ah = 0LL, acc_al = 0LL;
    uint32_t acc_sn = 0u, acc_an = 0u;

    auto flush = [&]() {
        if (cur_slot == 0xFFFFFFFFu || acc_rows == 0u) return;
        uint32_t idx = 0xFFFFFFFFu;
        if (direct_map) {
            idx = cur_slot;
        } else {
            const uint32_t base = ((cur_slot ^ (cur_slot >> 11)) * 0x9E3779B1u) >> kShift;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t pos = (base + p) & kMask;
                const uint32_t cur = *static_cast<const volatile uint32_t *>(s_slot + pos);
                if (cur == cur_slot) {
                    idx = pos;
                    break;
                }
                if (cur == 0xFFFFFFFFu) {
                    const uint32_t prev = atomicCAS(s_slot + pos, 0xFFFFFFFFu, cur_slot);
                    if (prev == 0xFFFFFFFFu || prev == cur_slot) {
                        idx = pos;
                        break;
                    }
                }
            }
        }
        if (idx != 0xFFFFFFFFu) {
            atomicAdd(s_rows + idx, acc_rows);
            if constexpr (HasSum) {
                Normalize128(acc_sh, acc_sl);
                if (acc_sh != 0LL)
                    atomicAdd(reinterpret_cast<U64 *>(s_sum_hi + idx), static_cast<U64>(acc_sh));
                if (acc_sl != 0LL)
                    atomicAdd(reinterpret_cast<U64 *>(s_sum_lo + idx), static_cast<U64>(acc_sl));
                if (d_sum_n && acc_sn != 0u) atomicAdd(s_sum_n + idx, acc_sn);
            }
            if constexpr (HasAvg) {
                Normalize128(acc_ah, acc_al);
                if (acc_ah != 0LL)
                    atomicAdd(reinterpret_cast<U64 *>(s_avg_hi + idx), static_cast<U64>(acc_ah));
                if (acc_al != 0LL)
                    atomicAdd(reinterpret_cast<U64 *>(s_avg_lo + idx), static_cast<U64>(acc_al));
                if (d_avg_n && acc_an != 0u) atomicAdd(s_avg_n + idx, acc_an);
            }
        } else {
            atomicAdd(reinterpret_cast<U64 *>(d_rows + cur_slot), static_cast<U64>(acc_rows));
            if constexpr (HasSum) {
                Normalize128(acc_sh, acc_sl);
                if (acc_sh != 0LL)
                    atomicAdd(reinterpret_cast<U64 *>(d_sum_hi + cur_slot),
                              static_cast<U64>(acc_sh));
                if (acc_sl != 0LL)
                    atomicAdd(reinterpret_cast<U64 *>(d_sum_lo + cur_slot),
                              static_cast<U64>(acc_sl));
                if (d_sum_n && acc_sn != 0u)
                    atomicAdd(reinterpret_cast<U64 *>(d_sum_n + cur_slot),
                              static_cast<U64>(acc_sn));
            }
            if constexpr (HasAvg) {
                Normalize128(acc_ah, acc_al);
                if (acc_ah != 0LL)
                    atomicAdd(reinterpret_cast<U64 *>(d_avg_hi + cur_slot),
                              static_cast<U64>(acc_ah));
                if (acc_al != 0LL)
                    atomicAdd(reinterpret_cast<U64 *>(d_avg_lo + cur_slot),
                              static_cast<U64>(acc_al));
                if (d_avg_n && acc_an != 0u)
                    atomicAdd(reinterpret_cast<U64 *>(d_avg_n + cur_slot),
                              static_cast<U64>(acc_an));
            }
        }
        acc_rows = 0u;
        acc_sh = 0LL;
        acc_sl = 0LL;
        acc_sn = 0u;
        acc_ah = 0LL;
        acc_al = 0LL;
        acc_an = 0u;
    };

    for (uint64_t i = blk_start + threadIdx.x; i < blk_end; i += 256ULL) {
        const uint64_t ki = k_off + i;
        const uint32_t slot =
            (!k_valid || k_valid[ki] != 0u)
                ? static_cast<uint32_t>(static_cast<uint64_t>(ReadFixedValDev(k_data, k_w, ki)) -
                                        static_cast<uint64_t>(min_key))
                : span;
        if (slot != cur_slot) {
            flush();
            cur_slot = slot;
        }
        ++acc_rows;
        if constexpr (HasSum) {
            const uint64_t si = s_off + i;
            if (!s_valid || s_valid[si] != 0u) {
                const int64_t sv = ReadFixedValDev(s_data, s_w, si);
                const int64_t lo = sv & 0xFFFFFFFFLL;
                acc_sh += (sv - lo) >> 32;
                acc_sl += lo;
                if (d_sum_n) ++acc_sn;
            }
        }
        if constexpr (HasAvg) {
            const uint64_t ai = a_off + i;
            if (!a_valid || a_valid[ai] != 0u) {
                const int64_t av = ReadFixedValDev(a_data, a_w, ai);
                const int64_t lo = av & 0xFFFFFFFFLL;
                acc_ah += (av - lo) >> 32;
                acc_al += lo;
                if (d_avg_n) ++acc_an;
            }
        }
    }
    flush();
    __syncthreads();

    #pragma unroll
    for (uint32_t j = threadIdx.x; j < kCap; j += 256u) {
        const uint32_t rc = s_rows[j];
        if (rc == 0u) continue;
        const uint32_t sl = direct_map ? j : s_slot[j];
        atomicAdd(reinterpret_cast<U64 *>(d_rows + sl), static_cast<U64>(rc));
        if constexpr (HasSum) {
            int64_t hi = s_sum_hi[j];
            int64_t lo = s_sum_lo[j];
            Normalize128(hi, lo);
            if (hi != 0LL) atomicAdd(reinterpret_cast<U64 *>(d_sum_hi + sl), static_cast<U64>(hi));
            if (lo != 0LL) atomicAdd(reinterpret_cast<U64 *>(d_sum_lo + sl), static_cast<U64>(lo));
            if (d_sum_n && s_sum_n[j] != 0u)
                atomicAdd(reinterpret_cast<U64 *>(d_sum_n + sl), static_cast<U64>(s_sum_n[j]));
        }
        if constexpr (HasAvg) {
            int64_t hi = s_avg_hi[j];
            int64_t lo = s_avg_lo[j];
            Normalize128(hi, lo);
            if (hi != 0LL) atomicAdd(reinterpret_cast<U64 *>(d_avg_hi + sl), static_cast<U64>(hi));
            if (lo != 0LL) atomicAdd(reinterpret_cast<U64 *>(d_avg_lo + sl), static_cast<U64>(lo));
            if (d_avg_n && s_avg_n[j] != 0u)
                atomicAdd(reinterpret_cast<U64 *>(d_avg_n + sl), static_cast<U64>(s_avg_n[j]));
        }
    }
}

// Step 2 Kernel A (IV_BOTH_RLE_NONNULL): 2-pointer run-interval merge advancing by min(rem_k, rem_d).
// Strictly gated on !seg_has_null && TQEX_VALID_ALL_VALID for BOTH key and distinct segments!
__global__ void GroupedDistBothRleKernel(
    const FixedCompSegDesc *__restrict__ k_segs, const uint8_t *__restrict__ k_payload,
    const uint32_t *__restrict__ k_prefix, int64_t min_key,
    const FixedCompSegDesc *__restrict__ d_segs, const uint8_t *__restrict__ d_payload,
    const uint32_t *__restrict__ d_prefix,
    const BothRleChunkTask *__restrict__ chunks, uint32_t num_chunks,
    const int16_t *__restrict__ d_slot_to_w,
    const uint32_t *__restrict__ d_sub_off, const uint32_t *__restrict__ d_sub_cap,
    uint32_t num_w,
    uint64_t *__restrict__ d_val_sets, uint64_t *__restrict__ d_w_dist,
    uint32_t *__restrict__ d_zero_seen, uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t sh_off[kFixedCompInlineMaxBatch];
    __shared__ uint32_t sh_cap[kFixedCompInlineMaxBatch];
    __shared__ uint32_t sh_dist[kFixedCompInlineMaxBatch];
    __shared__ uint32_t sh_zero[kFixedCompInlineMaxBatch];

    const uint32_t tx = threadIdx.x;
    if (tx < num_w) {
        sh_off[tx] = d_sub_off[tx];
        sh_cap[tx] = d_sub_cap[tx];
        sh_dist[tx] = 0u;
        sh_zero[tx] = 0u;
    }
    __syncthreads();

    uint32_t last_wu = 0xFFFFFFFFu;
    uint64_t last_uv = 0ULL;

    const uint32_t tid = blockIdx.x * 256u + tx;
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t ci = tid; ci < num_chunks; ci += stride) {
        const BothRleChunkTask ch = chunks[ci];
        if (ch.row_start >= ch.row_end) continue;

        NonNullRleCursor ck{};
        ck.Init(k_segs[ch.k_seg_idx], k_payload, k_prefix, ch.row_start);
        NonNullRleCursor cd{};
        cd.Init(d_segs[ch.d_seg_idx], d_payload, d_prefix, ch.row_start);

        uint64_t row = ch.row_start;
        while (row < ch.row_end) {
            uint64_t next_end = (ck.run_end < cd.run_end) ? ck.run_end : cd.run_end;
            if (ch.row_end < next_end) next_end = ch.row_end;
            if (next_end <= row) break;

            const uint32_t slot = static_cast<uint32_t>(
                static_cast<uint64_t>(ck.val) - static_cast<uint64_t>(min_key));
            const int16_t w = d_slot_to_w[slot];
            if (w >= 0) {
                const uint32_t wu = static_cast<uint32_t>(w);
                const uint64_t uv = static_cast<uint64_t>(cd.val);
                if (wu != last_wu || uv != last_uv) {
                    last_wu = wu;
                    last_uv = uv;
                    InlineDistinctInsertDev(wu, uv, sh_off, sh_cap, sh_dist, sh_zero, d_val_sets,
                                            d_retry);
                }
            }

            row = next_end;
            if (row < ch.row_end) {
                ck.AdvanceTo(row);
                cd.AdvanceTo(row);
            }
        }
    }

    __syncthreads();
    if (tx < num_w) {
        if (sh_dist[tx] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_w_dist + tx), static_cast<U64>(sh_dist[tx]));
        }
        if (sh_zero[tx] != 0u) {
            atomicOr(d_zero_seen + tx, 1u);
        }
    }
}

// Step 2 Kernel B (IV_KEY_PACKED_DIST_RLE_NONNULL): unpack key across non-null RLE/CONST distinct
// segment and collapse duplicate (w, dist_val) in registers/SMEM before global hash probes!
__global__ void GroupedDistKeyPackedDistRleKernel(
    const FixedCompSegDesc *__restrict__ k_segs, const uint8_t *__restrict__ k_payload,
    const uint64_t *__restrict__ k_valid_bits, const uint32_t *__restrict__ k_prefix,
    int64_t min_key, uint32_t span,
    const FixedCompSegDesc *__restrict__ d_segs, const uint8_t *__restrict__ d_payload,
    const uint32_t *__restrict__ d_prefix,
    const MergedDistInterval *__restrict__ intervals,
    const KeyPackedWorkTask *__restrict__ tasks, uint32_t num_tasks,
    const int16_t *__restrict__ d_slot_to_w,
    const uint32_t *__restrict__ d_sub_off, const uint32_t *__restrict__ d_sub_cap,
    uint32_t num_w,
    uint64_t *__restrict__ d_val_sets, uint64_t *__restrict__ d_w_dist,
    uint32_t *__restrict__ d_zero_seen, uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t sh_off[kFixedCompInlineMaxBatch];
    __shared__ uint32_t sh_cap[kFixedCompInlineMaxBatch];
    __shared__ uint32_t sh_dist[kFixedCompInlineMaxBatch];
    __shared__ uint32_t sh_zero[kFixedCompInlineMaxBatch];
    __shared__ uint32_t s_bp[512];
    __shared__ uint64_t s_scan[256];
    __shared__ int16_t s_w[256];
    __shared__ uint32_t s_drun[256];
    __shared__ uint32_t s_seen_w[8];
    __shared__ uint32_t s_run_bounds[2];

    const uint32_t tx = threadIdx.x;
    if (tx < num_w) {
        sh_off[tx] = d_sub_off[tx];
        sh_cap[tx] = d_sub_cap[tx];
        sh_dist[tx] = 0u;
        sh_zero[tx] = 0u;
    }
    __syncthreads();

    auto process_tile_smem = [&](const FixedCompSegDesc &dseg, uint64_t tile_abs0,
                                 uint32_t tile_n, uint64_t iv_start, uint64_t iv_end) {
        const uint64_t clip0 = (tile_abs0 > iv_start) ? tile_abs0 : iv_start;
        const uint64_t clip1 = (tile_abs0 + tile_n < iv_end) ? (tile_abs0 + tile_n) : iv_end;
        if (clip0 >= clip1) return;

        const bool d_is_const = (dseg.encoding == TQEX_FIXED_SEG_CONST_VAL);
        if (d_is_const) {
            if (tx < 8u) s_seen_w[tx] = 0u;
            __syncthreads();
            const int16_t w = s_w[tx];
            if (tx < tile_n && w >= 0) {
                atomicOr(s_seen_w + (static_cast<uint32_t>(w) >> 5),
                         1u << (static_cast<uint32_t>(w) & 31u));
            }
            __syncthreads();
            if (tx < num_w && ((s_seen_w[tx >> 5] >> (tx & 31u)) & 1u) != 0u) {
                InlineDistinctInsertDev(tx, static_cast<uint64_t>(dseg.const_val), sh_off, sh_cap,
                                        sh_dist, sh_zero, d_val_sets, d_retry);
            }
            __syncthreads();
            return;
        }

        const uint32_t *d_pref = d_prefix + dseg.rle_prefix_off;
        const uint8_t *d_vals = d_payload + dseg.payload_off + 8u;
        if (tx == 0u) {
            s_run_bounds[0] = FindRleRunDev(d_pref, dseg.entry_count,
                                            static_cast<uint32_t>(clip0 - dseg.row_start));
            s_run_bounds[1] = FindRleRunDev(d_pref, dseg.entry_count,
                                            static_cast<uint32_t>((clip1 - 1ULL) - dseg.row_start));
        }
        __syncthreads();
        const uint32_t r_lo = s_run_bounds[0];
        const uint32_t r_hi = s_run_bounds[1];

        if (r_lo == r_hi) {
            // Fast path: ONE distinct RLE run spans the entire 256-row tile!
            // Collapse all 256 rows via 256-bit SMEM group bitmask into <= num_w global probes!
            if (tx < 8u) s_seen_w[tx] = 0u;
            __syncthreads();
            const int16_t w = s_w[tx];
            if (tx < tile_n && w >= 0) {
                atomicOr(s_seen_w + (static_cast<uint32_t>(w) >> 5),
                         1u << (static_cast<uint32_t>(w) & 31u));
            }
            __syncthreads();
            if (tx < num_w && ((s_seen_w[tx >> 5] >> (tx & 31u)) & 1u) != 0u) {
                const uint64_t uv = static_cast<uint64_t>(ExtendFixedRaw(
                    ReadUnalignedRawU(d_vals + static_cast<size_t>(r_lo) * dseg.src_width,
                                      dseg.src_width),
                    dseg.src_width, dseg.is_signed));
                InlineDistinctInsertDev(tx, uv, sh_off, sh_cap, sh_dist, sh_zero, d_val_sets,
                                        d_retry);
            }
            __syncthreads();
            return;
        }

        // General multi-run tile: find per-row run in [r_lo, r_hi] and collapse SMEM duplicates.
        uint32_t my_run = 0xFFFFFFFFu;
        const int16_t my_w = (tx < tile_n) ? s_w[tx] : static_cast<int16_t>(-1);
        if (my_w >= 0) {
            const uint32_t d_loc = static_cast<uint32_t>((tile_abs0 + tx) - dseg.row_start);
            my_run = FindRleRunBoundedDev(d_pref, r_lo, r_hi, d_loc);
        }
        s_drun[tx] = my_run;
        __syncthreads();

        if (my_w >= 0) {
            bool dup = false;
            const uint32_t back = (tx < 8u) ? tx : 8u;
            for (uint32_t j = 1u; j <= back; ++j) {
                if (s_drun[tx - j] == my_run && s_w[tx - j] == my_w) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                const uint64_t uv = static_cast<uint64_t>(ExtendFixedRaw(
                    ReadUnalignedRawU(d_vals + static_cast<size_t>(my_run) * dseg.src_width,
                                      dseg.src_width),
                    dseg.src_width, dseg.is_signed));
                InlineDistinctInsertDev(static_cast<uint32_t>(my_w), uv, sh_off, sh_cap, sh_dist,
                                        sh_zero, d_val_sets, d_retry);
            }
        }
        __syncthreads();
    };

    for (uint32_t ti = blockIdx.x; ti < num_tasks; ti += gridDim.x) {
        const KeyPackedWorkTask task = tasks[ti];
        const MergedDistInterval iv = intervals[task.iv_idx];
        const FixedCompSegDesc kseg = k_segs[iv.k_seg_idx];
        const FixedCompSegDesc dseg = d_segs[iv.d_seg_idx];
        const uint8_t kw = kseg.src_width;
        const uint8_t ksgn = kseg.is_signed;
        const bool k_has_valid = (kseg.valid_kind == TQEX_VALID_BITMASK);
        const bool k_all_null =
            (kseg.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
             kseg.valid_kind == TQEX_VALID_ALL_NULL);

        auto key_to_w = [&](uint32_t k_loc, int64_t kv) -> int16_t {
            if (k_all_null || (k_has_valid && !SegRowValidDev(kseg, k_valid_bits, k_loc))) {
                return d_slot_to_w[span];
            }
            const uint32_t slot = static_cast<uint32_t>(
                static_cast<uint64_t>(kv) - static_cast<uint64_t>(min_key));
            return d_slot_to_w[slot];
        };

        if (kseg.encoding == TQEX_FIXED_SEG_BITPACKING) {
            const uint8_t *k_base = k_payload + kseg.payload_off;
            for (uint32_t g = task.unit_start; g < task.unit_end; ++g) {
                const uint32_t g_row0 = g * kBpGroupSize;
                const uint32_t g_rows = (g_row0 + kBpGroupSize < kseg.row_count)
                                            ? kBpGroupSize
                                            : (kseg.row_count - g_row0);
                const BpGroupHeader gh = DecodeBpGroupHeaderDev(k_base, kseg, g);

                if (gh.mode == TQEX_BP_CONSTANT) {
                    const int64_t kv = ExtendFixedRaw(gh.const_raw, kw, ksgn);
                    for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                        const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                        const uint64_t tile_abs0 = kseg.row_start + g_row0 + t0;
                        int16_t w = -1;
                        if (tx < t_rows) {
                            const uint64_t rabs = tile_abs0 + tx;
                            if (rabs >= iv.row_start && rabs < iv.row_end) {
                                w = key_to_w(g_row0 + t0 + tx, kv);
                            }
                        }
                        s_w[tx] = w;
                        __syncthreads();
                        process_tile_smem(dseg, tile_abs0, t_rows, iv.row_start, iv.row_end);
                    }
                } else if (gh.mode == TQEX_BP_CONSTANT_DELTA) {
                    for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                        const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                        const uint64_t tile_abs0 = kseg.row_start + g_row0 + t0;
                        int16_t w = -1;
                        if (tx < t_rows) {
                            const uint64_t rabs = tile_abs0 + tx;
                            if (rabs >= iv.row_start && rabs < iv.row_end) {
                                const uint32_t gi = t0 + tx;
                                const int64_t kv = ExtendFixedRaw(
                                    gh.const_raw * static_cast<uint64_t>(gi) + gh.frame_raw, kw,
                                    ksgn);
                                w = key_to_w(g_row0 + gi, kv);
                            }
                        }
                        s_w[tx] = w;
                        __syncthreads();
                        process_tile_smem(dseg, tile_abs0, t_rows, iv.row_start, iv.row_end);
                    }
                } else if (gh.mode == TQEX_BP_FOR) {
                    const uint8_t *packed = k_base + gh.payload_off;
                    const uint32_t bw = gh.bit_width;
                    for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                        const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                        const uint64_t tile_abs0 = kseg.row_start + g_row0 + t0;
                        if (tile_abs0 + t_rows <= iv.row_start || tile_abs0 >= iv.row_end) continue;
                        LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                        __syncthreads();
                        int16_t w = -1;
                        if (tx < t_rows) {
                            const uint64_t rabs = tile_abs0 + tx;
                            if (rabs >= iv.row_start && rabs < iv.row_end) {
                                const uint64_t u =
                                    ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                                w = key_to_w(g_row0 + t0 + tx,
                                             ExtendFixedRaw(u + gh.frame_raw, kw, ksgn));
                            }
                        }
                        s_w[tx] = w;
                        __syncthreads();
                        process_tile_smem(dseg, tile_abs0, t_rows, iv.row_start, iv.row_end);
                    }
                } else if (gh.mode == TQEX_BP_DELTA_FOR) {
                    const uint8_t *packed = k_base + gh.payload_off;
                    const uint32_t bw = gh.bit_width;
                    uint64_t carry = gh.delta_raw;
                    for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                        const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                        const uint64_t tile_abs0 = kseg.row_start + g_row0 + t0;
                        if (tile_abs0 >= iv.row_end) break;
                        LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                        __syncthreads();
                        uint64_t delta_u = 0ULL;
                        if (tx < t_rows) {
                            delta_u =
                                ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw) + gh.frame_raw;
                        }
                        s_scan[tx] = delta_u;
                        BlockInclusiveScanU64(s_scan, tx);
                        int16_t w = -1;
                        if (tx < t_rows) {
                            const uint64_t rabs = tile_abs0 + tx;
                            if (rabs >= iv.row_start && rabs < iv.row_end) {
                                w = key_to_w(g_row0 + t0 + tx,
                                             ExtendFixedRaw(carry + s_scan[tx], kw, ksgn));
                            }
                        }
                        carry += s_scan[255u];
                        s_w[tx] = w;
                        __syncthreads();
                        process_tile_smem(dseg, tile_abs0, t_rows, iv.row_start, iv.row_end);
                    }
                }
            }
        } else {
            // UNCOMPRESSED, nullable CONST, CONST_ALL_NULL, or nullable RLE key segment
            const uint8_t *k_uncomp =
                (kseg.encoding == TQEX_FIXED_SEG_UNCOMPRESSED) ? (k_payload + kseg.payload_off) : nullptr;
            const uint8_t *k_rle_vals =
                (kseg.encoding == TQEX_FIXED_SEG_RLE) ? (k_payload + kseg.payload_off + 8u) : nullptr;
            const uint32_t *k_rle_pref =
                (kseg.encoding == TQEX_FIXED_SEG_RLE) ? (k_prefix + kseg.rle_prefix_off) : nullptr;

            for (uint32_t loc0 = task.unit_start; loc0 < task.unit_end; loc0 += 256u) {
                const uint32_t t_rows =
                    (loc0 + 256u < task.unit_end) ? 256u : (task.unit_end - loc0);
                const uint64_t tile_abs0 = kseg.row_start + loc0;
                int16_t w = -1;
                if (tx < t_rows) {
                    const uint32_t lr = loc0 + tx;
                    int64_t kv = 0LL;
                    if (!k_all_null && (!k_has_valid || SegRowValidDev(kseg, k_valid_bits, lr))) {
                        if (kseg.encoding == TQEX_FIXED_SEG_CONST_VAL) {
                            kv = kseg.const_val;
                        } else if (kseg.encoding == TQEX_FIXED_SEG_UNCOMPRESSED) {
                            kv = ExtendFixedRaw(
                                ReadUnalignedRawU(k_uncomp + static_cast<size_t>(lr) * kw, kw), kw,
                                ksgn);
                        } else if (kseg.encoding == TQEX_FIXED_SEG_RLE) {
                            const uint32_t rk = FindRleRunDev(k_rle_pref, kseg.entry_count, lr);
                            kv = ExtendFixedRaw(
                                ReadUnalignedRawU(k_rle_vals + static_cast<size_t>(rk) * kw, kw),
                                kw, ksgn);
                        }
                    }
                    w = key_to_w(lr, kv);
                }
                s_w[tx] = w;
                __syncthreads();
                process_tile_smem(dseg, tile_abs0, t_rows, iv.row_start, iv.row_end);
            }
        }
    }

    __syncthreads();
    if (tx < num_w) {
        if (sh_dist[tx] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_w_dist + tx), static_cast<U64>(sh_dist[tx]));
        }
        if (sh_zero[tx] != 0u) {
            atomicOr(d_zero_seen + tx, 1u);
        }
    }
}

// Step 2 Kernel C (IV_FALLBACK_ROWWISE): exact row-by-row validity intersection on unpacked tile.
__global__ void GroupedDistTileRowwiseKernel(
    const void *__restrict__ k_data, uint8_t k_w, const uint8_t *__restrict__ k_valid,
    int64_t min_key, uint32_t span,
    const void *__restrict__ d_data, uint8_t d_w, const uint8_t *__restrict__ d_valid,
    uint32_t n,
    const int16_t *__restrict__ d_slot_to_w,
    const uint32_t *__restrict__ d_sub_off, const uint32_t *__restrict__ d_sub_cap,
    uint32_t num_w,
    uint64_t *__restrict__ d_val_sets, uint64_t *__restrict__ d_w_dist,
    uint32_t *__restrict__ d_zero_seen, uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t sh_off[kFixedCompInlineMaxBatch];
    __shared__ uint32_t sh_cap[kFixedCompInlineMaxBatch];
    __shared__ uint32_t sh_dist[kFixedCompInlineMaxBatch];
    __shared__ uint32_t sh_zero[kFixedCompInlineMaxBatch];

    const uint32_t tx = threadIdx.x;
    if (tx < num_w) {
        sh_off[tx] = d_sub_off[tx];
        sh_cap[tx] = d_sub_cap[tx];
        sh_dist[tx] = 0u;
        sh_zero[tx] = 0u;
    }
    __syncthreads();

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (static_cast<uint64_t>(n) + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= n) return;
    const uint64_t blk_end = (blk_start + chunk < n) ? (blk_start + chunk) : n;

    uint32_t last_wu = 0xFFFFFFFFu;
    uint64_t last_uv = 0ULL;
    for (uint64_t i = blk_start + tx; i < blk_end; i += 256ULL) {
        const uint32_t slot =
            (!k_valid || k_valid[i] != 0u)
                ? static_cast<uint32_t>(static_cast<uint64_t>(ReadFixedValDev(k_data, k_w, i)) -
                                        static_cast<uint64_t>(min_key))
                : span;
        const int16_t w = d_slot_to_w[slot];
        if (w < 0) continue;
        if (d_valid && d_valid[i] == 0u) continue;
        const uint32_t wu = static_cast<uint32_t>(w);
        const uint64_t uv = static_cast<uint64_t>(ReadFixedValDev(d_data, d_w, i));
        if (wu == last_wu && uv == last_uv) continue;
        last_wu = wu;
        last_uv = uv;
        InlineDistinctInsertDev(wu, uv, sh_off, sh_cap, sh_dist, sh_zero, d_val_sets, d_retry);
    }

    __syncthreads();
    if (tx < num_w) {
        if (sh_dist[tx] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_w_dist + tx), static_cast<U64>(sh_dist[tx]));
        }
        if (sh_zero[tx] != 0u) {
            atomicOr(d_zero_seen + tx, 1u);
        }
    }
}

__global__ void FixedCompIntDistinctGatherKernel(
    const uint32_t *__restrict__ slots, uint32_t num_slots,
    int64_t min_key, uint32_t span,
    const uint64_t *__restrict__ d_rows,
    const int64_t *__restrict__ d_sum_hi, const int64_t *__restrict__ d_sum_lo,
    const uint64_t *__restrict__ d_sum_n,
    const int64_t *__restrict__ d_avg_hi, const int64_t *__restrict__ d_avg_lo,
    const uint64_t *__restrict__ d_avg_n,
    ResIntDistinctRow *__restrict__ out) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= num_slots) return;
    const uint32_t s = slots[i];
    ResIntDistinctRow r{};
    if (s == span) {
        r.key = 0;
        r.key_is_null = 1;
    } else {
        r.key = static_cast<int64_t>(static_cast<uint64_t>(min_key) + static_cast<uint64_t>(s));
        r.key_is_null = 0;
    }
    r.rows = d_rows[s];
    if (d_sum_n) {
        r.sum_hi = d_sum_hi[s];
        r.sum_lo = d_sum_lo[s];
        r.sum_n = d_sum_n[s];
    }
    if (d_avg_n) {
        r.avg_sum_hi = d_avg_hi[s];
        r.avg_sum_lo = d_avg_lo[s];
        r.avg_n = d_avg_n[s];
    }
    out[i] = r;
}

enum class CompSubCapMode : int32_t {
    kOptimistic = 0,
    kTight = 1,
    kSafe = 2,
};

static inline uint32_t CalcCompInlineSubCap(uint64_t group_rows, CompSubCapMode mode) {
    uint64_t mult = 0ULL;
    if (mode == CompSubCapMode::kOptimistic) {
        mult = (group_rows <= 8192ULL)
                   ? (group_rows * 2ULL)
                   : std::max<uint64_t>(16384ULL, (group_rows * 9ULL + 19ULL) / 20ULL);
    } else if (mode == CompSubCapMode::kTight) {
        mult = (group_rows * 3ULL + 1ULL) / 2ULL;
    } else {
        mult = group_rows * 2ULL;
    }
    const uint64_t clamped =
        std::min<uint64_t>(std::max<uint64_t>(mult, 64ULL), kFixedCompMaxSubCapPerGroup);
    return static_cast<uint32_t>((clamped + 63ULL) & ~63ULL);
}

static inline bool IsSegNonNullRleOrConst(const FixedCompSegDesc &seg) {
    return (seg.encoding == TQEX_FIXED_SEG_RLE || seg.encoding == TQEX_FIXED_SEG_CONST_VAL) &&
           seg.seg_has_null == 0u && seg.valid_kind == TQEX_VALID_ALL_VALID;
}

} // namespace

// ============================================================================
// Public Internal Entry Points (namespace tqex_gpu_store_internal)
// ============================================================================

uint8_t FixedCompAutoNarrowWidth(const GpuFixedCompCol &col) {
    if (col.has_minmax) {
        if (col.min_val >= -128LL && col.max_val <= 127LL) return 1u;
        if (col.min_val >= -32768LL && col.max_val <= 32767LL) return 2u;
        if (col.min_val >= INT32_MIN && col.max_val <= INT32_MAX) return 4u;
        return 8u;
    }
    if (col.is_signed) return col.src_width;
    if (col.src_width == 1u) return 2u;
    if (col.src_width == 2u) return 4u;
    return 8u;
}

bool ShouldUseFixedCompTileStreaming(const GpuFixedCompCol &col) {
    const uint8_t dst_w = FixedCompAutoNarrowWidth(col);
    const uint32_t num_blocks = static_cast<uint32_t>((col.total_rows + 65535ULL) / 65536ULL);
    const size_t flat_bytes = static_cast<size_t>(col.total_rows) * dst_w +
                              (col.has_null ? static_cast<size_t>(col.total_rows) : 0u) +
                              2u * static_cast<size_t>(num_blocks) * sizeof(int64_t);
    size_t budget = 0u;
    {
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        budget = Store().Budget();
    }
    return flat_bytes > budget / 3u;
}

int StoreUploadFixedComp(ColKey key, const TqexFixedCompSegInput *segs, uint32_t num_segs,
                         uint64_t total_rows, int32_t src_width_bytes, int32_t is_signed,
                         int32_t has_null) {
    if (!segs || num_segs == 0u || total_rows == 0ULL) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    auto col = BuildFixedCompCol(segs, num_segs, total_rows, src_width_bytes, is_signed, has_null);
    if (!col) return -1;

    const uint64_t segs_delta = static_cast<uint64_t>(col->num_segs);
    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = COL_FIXED_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->fixed_comp = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry), segs_delta);
    flight.MarkSuccess();
    return 0;
}

int StoreUploadSparseRgFixed(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                             uint32_t rg_idx, uint64_t rg_start, uint32_t rg_count,
                             const TqexFixedCompSegInput *segs, uint32_t num_segs,
                             int32_t src_width_bytes, int32_t is_signed, int32_t has_null) {
    if (!segs || num_segs == 0u || rg_count == 0u) return -1;
    SparseRgKey rkey{table_hash, row_count, col_idx, rg_idx};
    SparseRgUploadFlightGuard flight(rkey);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    auto col = BuildFixedCompCol(segs, num_segs, static_cast<uint64_t>(rg_count), src_width_bytes,
                                 is_signed, has_null, rg_start);
    if (!col) return -1;

    const uint64_t segs_delta = static_cast<uint64_t>(col->num_segs);
    auto slice = std::make_shared<GpuSparseRgSlice>();
    slice->layout = COL_FIXED_COMP;
    slice->rg_start = rg_start;
    slice->rg_count = rg_count;
    slice->vram_bytes = col->vram_bytes;
    slice->fixed_comp = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(slice->vram_bytes);
    Store().InsertSparseRg(rkey, std::move(slice), segs_delta);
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

int StoreUploadTzdbFixedCol(ColKey key, const ::TzdbFixedDecodeChunkDesc *chunks,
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
    entry->layout = COL_FIXED_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->fixed_comp = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry), segs_delta);
    flight.MarkSuccess();
    return 0;
}

using TzdbFixedWaveReadFn = int (*)(void *ctx, uint32_t rg_begin, uint32_t rg_end,
                                    uint8_t *dst_pinned_4k, size_t dst_cap,
                                    ::TzdbFixedDecodeChunkDesc *wave_descs,
                                    size_t *out_bytes_written);

struct TzdbRleGpuJob {
    uint64_t src_offset;
    uint64_t dst_payload_off;
    uint32_t dst_prefix_off;
    uint32_t max_runs;
    uint32_t src_bytes;
    uint32_t row_count;
    uint8_t use_inner;
    uint8_t _pad[3];
};

struct TzdbRleGpuOutMeta {
    uint32_t num_runs;
    uint32_t aux_off;
    uint32_t seg_bytes;
    uint32_t status; // 0 = OK, 1 = run length > 65535 (needs host split), 2 = corrupt/overflow
};

struct TzdbForBpEncodeJob {
    uint64_t src_row_off;
    uint64_t dst_payload_off;
    uint64_t frame_raw;
    uint32_t row_count;
    uint32_t num_groups;
    uint32_t group_stride;
    uint32_t aux_off;
    uint32_t group_start_gid;
    uint8_t bit_width;
    uint8_t _pad[3];
};

struct TzdbNarrowFlatJob {
    uint64_t src_row_off;
    uint64_t dst_payload_off;
    uint32_t row_count;
    uint32_t tile_start;
};

__device__ __forceinline__ uint32_t ReadU32UnalignedDev(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

__host__ __device__ __forceinline__ void WriteUnalignedRawU(uint8_t *p, uint64_t v, uint8_t w) {
    for (uint8_t b = 0u; b < w; ++b) {
        p[b] = static_cast<uint8_t>((v >> (static_cast<uint32_t>(b) * 8u)) & 0xFFULL);
    }
}

__global__ void ConvertTzdbRleBatchKernel(
    const TzdbRleGpuJob *__restrict__ jobs, uint32_t num_jobs,
    const uint8_t *__restrict__ d_src, const uint8_t *__restrict__ d_rle_inner,
    uint8_t *__restrict__ d_payload, uint32_t *__restrict__ d_rle_prefix,
    uint8_t src_width, uint8_t src_is_signed, uint8_t dst_width,
    TzdbRleGpuOutMeta *__restrict__ d_out_meta) {
    const uint32_t j = blockIdx.x;
    if (j >= num_jobs) return;
    const uint32_t tx = threadIdx.x;
    const TzdbRleGpuJob job = jobs[j];

    __shared__ uint32_t s_hdr[4]; // [0]=num_runs, [1]=aux_off, [2]=seg_bytes, [3]=hdr_bad
    if (tx == 0u) {
        s_hdr[0] = 0u;
        s_hdr[1] = 0u;
        s_hdr[2] = 0u;
        s_hdr[3] = 0u;
        const uint8_t *in_base = (job.use_inner != 0u) ? d_rle_inner : d_src;
        if (in_base == nullptr || job.src_bytes < sizeof(TzdbInnerRleHeader)) {
            s_hdr[3] = 2u;
        } else {
            const uint8_t *hp = in_base + job.src_offset;
            const uint32_t n = ReadU32UnalignedDev(hp + 0u);
            const uint32_t eb = ReadU32UnalignedDev(hp + 4u);
            const uint32_t nr = ReadU32UnalignedDev(hp + 8u);
            const uint32_t vpadded = ((n * static_cast<uint32_t>(src_width)) + 3u) & ~3u;
            const uint64_t need_in = static_cast<uint64_t>(sizeof(TzdbInnerRleHeader)) +
                                     static_cast<uint64_t>(vpadded) +
                                     static_cast<uint64_t>(n) * 4ULL;
            if (n == 0u || n > job.max_runs || eb != static_cast<uint32_t>(src_width) ||
                nr != job.row_count || need_in > static_cast<uint64_t>(job.src_bytes)) {
                s_hdr[3] = 2u;
            } else {
                const uint32_t aux_off =
                    (8u + n * static_cast<uint32_t>(dst_width) + 1u) & ~1u;
                const uint32_t seg_bytes =
                    aux_off + n * static_cast<uint32_t>(sizeof(uint16_t));
                s_hdr[0] = n;
                s_hdr[1] = aux_off;
                s_hdr[2] = seg_bytes;
            }
        }
    }
    __syncthreads();
    if (s_hdr[3] != 0u) {
        if (tx == 0u) {
            d_out_meta[j] = TzdbRleGpuOutMeta{0u, 0u, 0u, s_hdr[3]};
        }
        return;
    }

    const uint32_t n = s_hdr[0];
    const uint32_t dst_aux_off = s_hdr[1];
    const uint32_t dst_seg_bytes = s_hdr[2];
    const uint32_t vpadded = ((n * static_cast<uint32_t>(src_width)) + 3u) & ~3u;
    const uint8_t *in_base = (job.use_inner != 0u) ? d_rle_inner : d_src;
    const uint8_t *src_vals = in_base + job.src_offset + sizeof(TzdbInnerRleHeader);
    const uint8_t *src_lens_bytes = src_vals + vpadded;

    uint8_t *dst_seg = d_payload + job.dst_payload_off;
    if (tx < 8u) dst_seg[tx] = 0u;
    uint8_t *dst_vals = dst_seg + 8u;
    uint16_t *dst_lens = reinterpret_cast<uint16_t *>(dst_seg + dst_aux_off);
    uint32_t *dst_pref = d_rle_prefix + job.dst_prefix_off;

    // 1. Copy/narrow values[n] from src_width into dst_width.
    if (dst_width == src_width) {
        const uint32_t val_bytes = n * static_cast<uint32_t>(src_width);
        if ((reinterpret_cast<uintptr_t>(src_vals) & 3u) == 0u) {
            const uint32_t val_words = val_bytes >> 2u;
            const uint32_t *sv_w = reinterpret_cast<const uint32_t *>(src_vals);
            uint32_t *dv_w = reinterpret_cast<uint32_t *>(dst_vals);
            for (uint32_t i = tx; i < val_words; i += 256u) {
                dv_w[i] = sv_w[i];
            }
            for (uint32_t b = (val_words << 2u) + tx; b < val_bytes; b += 256u) {
                dst_vals[b] = src_vals[b];
            }
        } else {
            for (uint32_t b = tx; b < val_bytes; b += 256u) {
                dst_vals[b] = src_vals[b];
            }
        }
    } else if (dst_width == 1u) {
        auto *dv = reinterpret_cast<int8_t *>(dst_vals);
        for (uint32_t i = tx; i < n; i += 256u) {
            const uint64_t raw =
                ReadUnalignedRawU(src_vals + static_cast<size_t>(i) * src_width, src_width);
            dv[i] = static_cast<int8_t>(ExtendFixedRaw(raw, src_width, src_is_signed));
        }
    } else if (dst_width == 2u) {
        auto *dv = reinterpret_cast<int16_t *>(dst_vals);
        for (uint32_t i = tx; i < n; i += 256u) {
            const uint64_t raw =
                ReadUnalignedRawU(src_vals + static_cast<size_t>(i) * src_width, src_width);
            dv[i] = static_cast<int16_t>(ExtendFixedRaw(raw, src_width, src_is_signed));
        }
    } else {
        auto *dv = reinterpret_cast<int32_t *>(dst_vals);
        for (uint32_t i = tx; i < n; i += 256u) {
            const uint64_t raw =
                ReadUnalignedRawU(src_vals + static_cast<size_t>(i) * src_width, src_width);
            dv[i] = static_cast<int32_t>(ExtendFixedRaw(raw, src_width, src_is_signed));
        }
    }

    // 2. Narrow uint32_t run lengths -> uint16_t + exact exclusive prefix sum in tiles of 256.
    __shared__ uint32_t s_scan[256];
    __shared__ uint32_t s_carry;
    __shared__ uint32_t s_bad;
    if (tx == 0u) {
        s_carry = 0u;
        s_bad = 0u;
    }
    __syncthreads();

    for (uint32_t base = 0u; base < n; base += 256u) {
        const uint32_t idx = base + tx;
        uint32_t v = 0u;
        if (idx < n) {
            v = ReadU32UnalignedDev(src_lens_bytes + static_cast<size_t>(idx) * 4u);
            if (v == 0u || v > 65535u) {
                atomicOr(&s_bad, 1u);
                v = (v > 65535u) ? 65535u : 0u;
            }
            dst_lens[idx] = static_cast<uint16_t>(v);
        }
        s_scan[tx] = v;
        __syncthreads();
        for (uint32_t off = 1u; off < 256u; off <<= 1u) {
            const uint32_t add = (tx >= off) ? s_scan[tx - off] : 0u;
            __syncthreads();
            s_scan[tx] += add;
            __syncthreads();
        }
        const uint32_t tile_carry = s_carry;
        if (idx < n) {
            dst_pref[idx] = tile_carry + (s_scan[tx] - v);
        }
        __syncthreads();
        if (tx == 255u) {
            s_carry = tile_carry + s_scan[255];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        dst_pref[n] = s_carry;
        const uint32_t st = (s_bad != 0u || s_carry != job.row_count) ? 1u : 0u;
        d_out_meta[j] = TzdbRleGpuOutMeta{n, dst_aux_off, dst_seg_bytes, st};
    }
}

// Single-pass GPU FOR BitPacking encoder producing bit-exact TQEX_FIXED_SEG_BITPACKING
// (TQEX_BP_FOR, 2048-row groups, 32-element LSB-first sub-blocks) directly into d_payload.
__global__ void EncodeForBpBatchKernel(const TzdbForBpEncodeJob *__restrict__ jobs,
                                       uint32_t num_jobs, uint32_t total_groups,
                                       const uint8_t *__restrict__ d_wave_wide,
                                       uint8_t *__restrict__ d_payload,
                                       uint8_t src_w, uint8_t src_sgn, uint8_t dst_w) {
    __shared__ uint32_t s_bp[512];
    const uint32_t tx = threadIdx.x;
    const uint32_t sb_loc = tx >> 5u;
    const uint32_t lane = tx & 31u;

    for (uint32_t gid = blockIdx.x; gid < total_groups; gid += gridDim.x) {
        uint32_t lo = 0u, hi = num_jobs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (jobs[mid].group_start_gid <= gid) lo = mid;
            else hi = mid;
        }
        const TzdbForBpEncodeJob job = jobs[lo];
        const uint32_t g = gid - job.group_start_gid;
        const uint32_t g_row0 = g * kBpGroupSize;
        const uint32_t g_rows = (g_row0 + kBpGroupSize < job.row_count)
                                    ? kBpGroupSize
                                    : (job.row_count - g_row0);
        const uint32_t bw = static_cast<uint32_t>(job.bit_width);
        const uint32_t off_g = 8u + g * job.group_stride;
        uint8_t *seg_base = d_payload + job.dst_payload_off;

        if (tx == 0u) {
            if (g == 0u) {
                for (uint32_t z = 0u; z < 8u; ++z) seg_base[z] = 0u;
            }
            WriteUnalignedRawU(seg_base + off_g, job.frame_raw, dst_w);
            WriteUnalignedRawU(seg_base + off_g + dst_w, static_cast<uint64_t>(bw), dst_w);
            const uint32_t enc =
                (static_cast<uint32_t>(TQEX_BP_FOR) << 24u) | (off_g & 0x00FFFFFFu);
            WriteUnalignedRawU(seg_base + job.aux_off - (g + 1u) * 4u,
                               static_cast<uint64_t>(enc), 4u);
        }

        const uint64_t mask = (bw < 64u) ? ((1ULL << bw) - 1ULL) : (~0ULL);
        for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
            const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
            const uint32_t nsubs = (t_rows + 31u) >> 5u;
            const uint32_t total_words = nsubs * bw;
            for (uint32_t i = tx; i < total_words; i += 256u) {
                s_bp[i] = 0u;
            }
            __syncthreads();

            if (tx < t_rows) {
                const uint64_t src_row =
                    job.src_row_off + static_cast<uint64_t>(g_row0 + t0 + tx);
                const uint64_t raw =
                    ReadAlignedRawU(d_wave_wide + static_cast<size_t>(src_row) * src_w, src_w);
                const int64_t sv = ExtendFixedRaw(raw, src_w, src_sgn);
                const uint64_t u = (static_cast<uint64_t>(sv) - job.frame_raw) & mask;
                const uint32_t bit_pos = lane * bw;
                const uint32_t widx = bit_pos >> 5u;
                const uint32_t shift = bit_pos & 31u;
                uint32_t *words = s_bp + sb_loc * bw;
                atomicOr(&words[widx], static_cast<uint32_t>(u << shift));
                if (shift + bw > 32u) {
                    atomicOr(&words[widx + 1u], static_cast<uint32_t>(u >> (32u - shift)));
                }
                if (shift + bw > 64u) {
                    atomicOr(&words[widx + 2u], static_cast<uint32_t>(u >> (64u - shift)));
                }
            }
            __syncthreads();

            const uint32_t sub0 = t0 >> 5u;
            uint8_t *dst_packed =
                seg_base + off_g + 2u * dst_w + static_cast<size_t>(sub0) * 4u * bw;
            const uint8_t *src_bytes = reinterpret_cast<const uint8_t *>(s_bp);
            const uint32_t nbytes = total_words * 4u;
            for (uint32_t b = tx; b < nbytes; b += 256u) {
                dst_packed[b] = src_bytes[b];
            }
            __syncthreads();
        }
    }
}

__global__ void NarrowFlatCopyBatchKernel(const TzdbNarrowFlatJob *__restrict__ jobs,
                                          uint32_t num_jobs, uint32_t total_tiles,
                                          const uint8_t *__restrict__ d_wave_wide,
                                          uint8_t *__restrict__ d_payload,
                                          uint8_t src_w, uint8_t src_sgn, uint8_t dst_w) {
    const uint32_t tx = threadIdx.x;
    for (uint32_t tid_blk = blockIdx.x; tid_blk < total_tiles; tid_blk += gridDim.x) {
        uint32_t lo = 0u, hi = num_jobs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (jobs[mid].tile_start <= tid_blk) lo = mid;
            else hi = mid;
        }
        const TzdbNarrowFlatJob job = jobs[lo];
        const uint32_t tile = tid_blk - job.tile_start;
        const uint32_t off = tile * 2048u;
        const uint32_t take = (off + 2048u < job.row_count) ? 2048u : (job.row_count - off);
        const uint8_t *src_base =
            d_wave_wide + static_cast<size_t>(job.src_row_off + off) * src_w;
        uint8_t *dst_base = d_payload + job.dst_payload_off + static_cast<size_t>(off) * dst_w;

        if (dst_w == 1u) {
            auto *dp = reinterpret_cast<int8_t *>(dst_base);
            for (uint32_t i = tx; i < take; i += 256u) {
                const uint64_t raw = ReadAlignedRawU(src_base + static_cast<size_t>(i) * src_w, src_w);
                dp[i] = static_cast<int8_t>(ExtendFixedRaw(raw, src_w, src_sgn));
            }
        } else if (dst_w == 2u) {
            auto *dp = reinterpret_cast<int16_t *>(dst_base);
            for (uint32_t i = tx; i < take; i += 256u) {
                const uint64_t raw = ReadAlignedRawU(src_base + static_cast<size_t>(i) * src_w, src_w);
                dp[i] = static_cast<int16_t>(ExtendFixedRaw(raw, src_w, src_sgn));
            }
        } else if (dst_w == 4u) {
            auto *dp = reinterpret_cast<int32_t *>(dst_base);
            for (uint32_t i = tx; i < take; i += 256u) {
                const uint64_t raw = ReadAlignedRawU(src_base + static_cast<size_t>(i) * src_w, src_w);
                dp[i] = static_cast<int32_t>(ExtendFixedRaw(raw, src_w, src_sgn));
            }
        } else {
            auto *dp = reinterpret_cast<uint64_t *>(dst_base);
            for (uint32_t i = tx; i < take; i += 256u) {
                const uint64_t raw = ReadAlignedRawU(src_base + static_cast<size_t>(i) * src_w, src_w);
                dp[i] = raw;
            }
        }
    }
}

static bool IsExactDenseFlatForFixedCol(const GpuFixedCompCol &fc, uint8_t dst_w) {
    if (fc.total_rows == 0ULL || fc.num_segs == 0u || !fc.d_payload || fc.has_null) {
        return false;
    }
    if (dst_w != fc.src_width) return false;
    if (!fc.is_signed) {
        if (!fc.has_minmax || fc.min_val < 0LL) return false;
        if (dst_w == 1u && fc.max_val > 127LL) return false;
        if (dst_w == 2u && fc.max_val > 32767LL) return false;
        if (dst_w == 4u && fc.max_val > INT32_MAX) return false;
    }
    for (uint32_t s = 0u; s < fc.num_segs; ++s) {
        const FixedCompSegDesc &seg = fc.h_segs[s];
        if (seg.encoding != TQEX_FIXED_SEG_UNCOMPRESSED ||
            seg.valid_kind != TQEX_VALID_ALL_VALID ||
            seg.src_width != dst_w ||
            seg.payload_off != seg.row_start * static_cast<uint64_t>(dst_w)) {
            return false;
        }
    }
    return true;
}

static std::shared_ptr<GpuFixedCol> WrapAliasedFlatPin(
    const std::shared_ptr<GpuFixedCompCol> &comp,
    const std::shared_ptr<GpuFixedCol> &flat) {
    if (!flat) return nullptr;
    if (!comp || flat->d_data != static_cast<void *>(comp->d_payload)) return flat;
    struct AliasPin {
        std::shared_ptr<GpuFixedCompCol> comp;
        std::shared_ptr<GpuFixedCol> flat;
    };
    auto pin = std::make_shared<AliasPin>(AliasPin{comp, flat});
    return std::shared_ptr<GpuFixedCol>(pin, pin->flat.get());
}

static bool CompactNarrowFixedCompInPlace(GpuFixedCompCol &col, uint8_t dst_w, hipStream_t stream,
                                          uint8_t *pinned_stage = nullptr,
                                          size_t pinned_cap = 0u) {
    if (col.total_rows == 0ULL || col.num_segs == 0u || col.has_null || !col.d_segs) {
        return false;
    }
    if (dst_w != 1u && dst_w != 2u && dst_w != 4u && dst_w != 8u) return false;

    const size_t narrow_payload = std::max<size_t>(
        256u, Align256(static_cast<size_t>(col.total_rows) * static_cast<size_t>(dst_w)));
    uint8_t *d_narrow = nullptr;
    if (!StoreAllocWithEvict(&d_narrow, narrow_payload, nullptr)) {
        return false;
    }

    constexpr uint64_t kMaxChunkRows = 1ULL << 30;
    for (uint64_t off = 0ULL; off < col.total_rows; off += kMaxChunkRows) {
        const uint32_t take =
            static_cast<uint32_t>(std::min<uint64_t>(kMaxChunkRows, col.total_rows - off));
        if (UnpackFixedCompTile(col, off, take, dst_w,
                                d_narrow + static_cast<size_t>(off) * dst_w, nullptr,
                                stream) != 0) {
            (void)hipStreamSynchronize(stream);
            (void)hipFree(d_narrow);
            return false;
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        (void)hipFree(d_narrow);
        return false;
    }

    if (col.d_payload) {
        (void)hipFree(col.d_payload);
    }
    if (col.d_rle_prefix) {
        (void)hipFree(col.d_rle_prefix);
    }
    col.d_payload = d_narrow;
    col.payload_bytes = narrow_payload;
    col.d_rle_prefix = nullptr;
    col.rle_prefix_count = 0u;
    col.src_width = dst_w;
    col.is_signed = true;
    col.rle_row_fraction = 0.0f;

    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        FixedCompSegDesc &seg = col.h_segs[s];
        seg.encoding = TQEX_FIXED_SEG_UNCOMPRESSED;
        seg.src_width = dst_w;
        seg.is_signed = 1u;
        seg.seg_has_null = 0u;
        seg.valid_kind = TQEX_VALID_ALL_VALID;
        seg.payload_off = seg.row_start * static_cast<uint64_t>(dst_w);
        seg.payload_bytes =
            static_cast<uint32_t>(static_cast<uint64_t>(seg.row_count) * static_cast<uint64_t>(dst_w));
        seg.aux_off = 0u;
        seg.entry_count = 0u;
        seg.rle_prefix_off = 0u;
        seg.valid_off = 0ULL;
        seg.valid_bytes = 0u;
    }

    const size_t alloc_segs =
        Align256(static_cast<size_t>(col.num_segs) * sizeof(FixedCompSegDesc));
    col.vram_bytes = narrow_payload + alloc_segs;

    const size_t segs_h2d_bytes =
        static_cast<size_t>(col.num_segs) * sizeof(FixedCompSegDesc);
    const void *segs_src = col.h_segs.data();
    if (pinned_stage != nullptr && segs_h2d_bytes <= pinned_cap) {
        std::memcpy(pinned_stage, col.h_segs.data(), segs_h2d_bytes);
        segs_src = pinned_stage;
    }
    if (hipMemcpyAsync(col.d_segs, segs_src, segs_h2d_bytes, hipMemcpyHostToDevice, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    return true;
}

// Immortal 4-slot pool of non-blocking copy streams & events for 3-stage fixed streaming overlap.
struct FixedAsyncPipeSlot {
    hipStream_t copy_stream = nullptr;
    hipEvent_t h2d_done[2] = {nullptr, nullptr};
    hipEvent_t compute_done[2] = {nullptr, nullptr};
    bool ready = false;
};

struct FixedAsyncPipePool {
    static constexpr uint32_t kNumSlots = 4u;
    std::mutex mu;
    uint32_t busy_mask = 0u;
    FixedAsyncPipeSlot slots[kNumSlots]{};

    static FixedAsyncPipePool &Instance() {
        static auto *inst = new FixedAsyncPipePool();
        return *inst;
    }
};

struct FixedAsyncPipeLease {
    hipStream_t copy_stream = nullptr;
    hipStream_t compute_stream = nullptr;
    hipEvent_t h2d_done[2] = {nullptr, nullptr};
    hipEvent_t compute_done[2] = {nullptr, nullptr};
    int slot_idx = -1;
    bool owned = false;
    bool dirty = false;

    bool Acquire(hipStream_t comp_stream) {
        compute_stream = comp_stream;
        auto &pool = FixedAsyncPipePool::Instance();
        int picked = -1;
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            for (uint32_t i = 0u; i < FixedAsyncPipePool::kNumSlots; ++i) {
                if ((pool.busy_mask & (1u << i)) == 0u) {
                    pool.busy_mask |= (1u << i);
                    picked = static_cast<int>(i);
                    break;
                }
            }
        }
        if (picked >= 0) {
            auto &sl = pool.slots[picked];
            if (!sl.ready) {
                if (hipStreamCreateWithFlags(&sl.copy_stream, hipStreamNonBlocking) != hipSuccess ||
                    hipEventCreateWithFlags(&sl.h2d_done[0], hipEventDisableTiming) != hipSuccess ||
                    hipEventCreateWithFlags(&sl.h2d_done[1], hipEventDisableTiming) != hipSuccess ||
                    hipEventCreateWithFlags(&sl.compute_done[0], hipEventDisableTiming) != hipSuccess ||
                    hipEventCreateWithFlags(&sl.compute_done[1], hipEventDisableTiming) != hipSuccess) {
                    (void)hipGetLastError();
                    if (sl.copy_stream) { (void)hipStreamDestroy(sl.copy_stream); sl.copy_stream = nullptr; }
                    for (int k = 0; k < 2; ++k) {
                        if (sl.h2d_done[k]) { (void)hipEventDestroy(sl.h2d_done[k]); sl.h2d_done[k] = nullptr; }
                        if (sl.compute_done[k]) { (void)hipEventDestroy(sl.compute_done[k]); sl.compute_done[k] = nullptr; }
                    }
                    std::lock_guard<std::mutex> lk(pool.mu);
                    pool.busy_mask &= ~(1u << static_cast<uint32_t>(picked));
                    return false;
                }
                sl.ready = true;
            }
            slot_idx = picked;
            copy_stream = sl.copy_stream;
            h2d_done[0] = sl.h2d_done[0];
            h2d_done[1] = sl.h2d_done[1];
            compute_done[0] = sl.compute_done[0];
            compute_done[1] = sl.compute_done[1];
            return true;
        }
        owned = true;
        if (hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) != hipSuccess ||
            hipEventCreateWithFlags(&h2d_done[0], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&h2d_done[1], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&compute_done[0], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&compute_done[1], hipEventDisableTiming) != hipSuccess) {
            (void)hipGetLastError();
            Release();
            return false;
        }
        return true;
    }

    void MarkDirty() { dirty = true; }
    void ClearDirty() { dirty = false; }

    void Release() {
        if (dirty) {
            if (copy_stream) (void)hipStreamSynchronize(copy_stream);
            if (compute_stream) (void)hipStreamSynchronize(compute_stream);
            (void)hipGetLastError();
            dirty = false;
        }
        if (owned) {
            for (int k = 0; k < 2; ++k) {
                if (h2d_done[k]) { (void)hipEventDestroy(h2d_done[k]); h2d_done[k] = nullptr; }
                if (compute_done[k]) { (void)hipEventDestroy(compute_done[k]); compute_done[k] = nullptr; }
            }
            if (copy_stream) { (void)hipStreamDestroy(copy_stream); copy_stream = nullptr; }
            owned = false;
        }
        if (slot_idx >= 0) {
            auto &pool = FixedAsyncPipePool::Instance();
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.busy_mask &= ~(1u << static_cast<uint32_t>(slot_idx));
            slot_idx = -1;
        }
        copy_stream = nullptr;
        compute_stream = nullptr;
    }

    ~FixedAsyncPipeLease() { Release(); }
};

struct OptionalTcrPoolOps {
    using AllocFn = int32_t (*)(uint64_t, void **, int32_t);
    using FreeFn = int32_t (*)(void *, int32_t);
    AllocFn alloc_fn = nullptr;
    FreeFn free_fn = nullptr;
};

static const OptionalTcrPoolOps &GetOptionalTcrPoolOps() {
    static const OptionalTcrPoolOps ops = []() -> OptionalTcrPoolOps {
        OptionalTcrPoolOps res{};
#if !defined(_WIN32)
        auto resolve = [](const char *sym_name) -> void * {
            void *sym = dlsym(RTLD_DEFAULT, sym_name);
            if (!sym) {
                Dl_info info{};
                if (dladdr(reinterpret_cast<const void *>(&GetOptionalTcrPoolOps), &info) != 0 &&
                    info.dli_fname != nullptr) {
                    if (void *self_h = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY)) {
                        sym = dlsym(self_h, sym_name);
                        dlclose(self_h);
                    }
                }
            }
            return sym;
        };
        void *sa = resolve("tqex_tcr_device_alloc_v1");
        void *sf = resolve("tqex_tcr_device_free_v1");
        if (sa && sf) {
            std::memcpy(&res.alloc_fn, &sa, sizeof(res.alloc_fn));
            std::memcpy(&res.free_fn, &sf, sizeof(res.free_fn));
        }
#endif
        return res;
    }();
    return ops;
}

static bool TryAllocViaOptionalTcrPool(void **out_ptr, size_t bytes) {
    if (!out_ptr || bytes == 0u) return false;
    *out_ptr = nullptr;
    const auto &ops = GetOptionalTcrPoolOps();
    if (!ops.alloc_fn || !ops.free_fn) return false;
    void *p = nullptr;
    if (ops.alloc_fn(static_cast<uint64_t>(bytes), &p, 0) == 0 && p != nullptr) {
        *out_ptr = p;
        return true;
    }
    return false;
}

static void FreeViaOptionalTcrPool(void *ptr) {
    if (!ptr) return;
    const auto &ops = GetOptionalTcrPoolOps();
    if (ops.free_fn) {
        (void)ops.free_fn(ptr, 0);
    } else {
        (void)hipFree(ptr);
    }
}

struct FixedTempTcrBuf {
    uint8_t *ptr = nullptr;
    size_t cap = 0u;
    bool from_tcr = false;
    hipStream_t sync_stream = nullptr;

    void Reset() {
        if (ptr) {
            if (sync_stream) (void)hipStreamSynchronize(sync_stream);
            if (from_tcr) FreeViaOptionalTcrPool(ptr);
            else (void)hipFree(ptr);
            ptr = nullptr;
            cap = 0u;
            from_tcr = false;
            sync_stream = nullptr;
        }
    }

    bool Alloc(size_t bytes, const void *protect = nullptr) {
        Reset();
        const size_t need = std::max<size_t>(256u, Align256(bytes));
        void *p = nullptr;
        if (TryAllocViaOptionalTcrPool(&p, need)) {
            ptr = static_cast<uint8_t *>(p);
            cap = need;
            from_tcr = true;
            return true;
        }
        uint8_t *sp = nullptr;
        if (!StoreAllocWithEvict(&sp, need, protect)) return false;
        ptr = sp;
        cap = need;
        from_tcr = false;
        return true;
    }

    ~FixedTempTcrBuf() { Reset(); }
};

static std::shared_ptr<GpuFixedCompCol> BuildTzdbFixedCompColStreamImpl(
    const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks, uint64_t total_rows,
    int32_t has_null_i, int32_t col_type, TzdbFixedWaveReadFn wave_read_fn, void *wave_ctx) {
    (void)has_null_i;
    if (!chunks || num_chunks == 0u || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        !wave_read_fn) {
        return nullptr;
    }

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

    struct DecItem {
        uint32_t chunk_idx;
        uint32_t seg_idx;
        uint64_t slot_row_off;
        uint64_t bp_frame_raw;
        uint32_t bp_num_groups;
        uint32_t bp_group_stride;
        uint32_t bp_aux_off;
        uint8_t bp_bit_width;
        bool is_bp;
    };
    std::vector<DecItem> dec_items;
    dec_items.reserve(num_chunks);

    std::vector<int32_t> chunk_to_dec(num_chunks, -1);
    std::vector<int32_t> chunk_to_const_seg(num_chunks, -1);
    std::vector<int32_t> chunk_to_rle_seg(num_chunks, -1);
    std::vector<uint32_t> chunk_rle_max_runs(num_chunks, 0u);

    const uint32_t gpu_codec_caps = tqex_gpu_codec_probe_v1();
    auto outer_supported_for_rle = [gpu_codec_caps](uint8_t oc) -> bool {
        if (oc == TQEX_CODEC_NONE || oc == TQEX_CODEC_ZSTD) return true;
        if (oc == TQEX_CODEC_LZ4_RAW) return (gpu_codec_caps & TQEX_CODEC_CAP_LZ4_RAW) != 0u;
        if (oc == TQEX_CODEC_SNAPPY) return (gpu_codec_caps & TQEX_CODEC_CAP_SNAPPY) != 0u;
        if (oc == TQEX_CODEC_RANS_32) return (gpu_codec_caps & TQEX_CODEC_CAP_RANS_32) != 0u;
        if (oc == TQEX_CODEC_LZ4_RANS) return (gpu_codec_caps & TQEX_CODEC_CAP_LZ4_RANS) != 0u;
        return false;
    };

    const bool int_i64_safe = (!is_floating && (is_signed || src_width < 8u));
    bool any_bitmask_pre = false;
    bool all_pre_minmax = int_i64_safe;
    int64_t pre_min = std::numeric_limits<int64_t>::max();
    int64_t pre_max = std::numeric_limits<int64_t>::min();
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u) continue;
        if (c.validity_mode == TZDB_VAL_BITMASK) {
            any_bitmask_pre = true;
        }
        if (c.validity_mode != TZDB_VAL_ALL_NULL) {
            if (int_i64_safe && c.has_minmax != 0u && c.min_val <= c.max_val) {
                if (c.min_val < pre_min) pre_min = c.min_val;
                if (c.max_val > pre_max) pre_max = c.max_val;
            } else {
                all_pre_minmax = false;
            }
        }
    }
    uint8_t est_narrow_w = src_width;
    if (int_i64_safe && all_pre_minmax && pre_min <= pre_max) {
        if (pre_min >= -128LL && pre_max <= 127LL) est_narrow_w = 1u;
        else if (pre_min >= -32768LL && pre_max <= 32767LL) est_narrow_w = 2u;
        else if (pre_min >= INT32_MIN && pre_max <= INT32_MAX) est_narrow_w = 4u;
        else est_narrow_w = 8u;
    }
    const bool can_narrow =
        (int_i64_safe && !any_bitmask_pre && all_pre_minmax && pre_min <= pre_max &&
         est_narrow_w < src_width);
    const uint8_t eff_w = can_narrow ? est_narrow_w : src_width;
    const bool eff_signed = can_narrow ? true : is_signed;

    uint64_t accum_rows = 0ULL;
    uint64_t slot_row_off = 0ULL;
    uint64_t rle_nonnull_rows = 0ULL;
    size_t total_bp_reserved = 0u;
    size_t total_rle_reserved = 0u;
    size_t total_rle_max_prefix = 0u;
    bool any_bitmask = false;
    bool any_seg_has_null = false;
    bool any_bp_seg = false;

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u) continue;
        if (c.elem_bytes != static_cast<uint32_t>(src_width) || c.validity_mode > TZDB_VAL_BITMASK) {
            return nullptr;
        }
        FixedCompSegDesc d{};
        d.row_start = accum_rows;
        d.row_count = c.row_count;
        d.src_width = eff_w;
        d.is_signed = eff_signed ? 1u : 0u;
        const bool seg_mm_ok = (int_i64_safe && c.has_minmax != 0u && c.min_val <= c.max_val);
        if (seg_mm_ok) {
            d.min_val = c.min_val;
            d.max_val = c.max_val;
            d.has_minmax = 1u;
        } else {
            d.min_val = std::numeric_limits<int64_t>::max();
            d.max_val = std::numeric_limits<int64_t>::min();
            d.has_minmax = 0u;
        }

        const uint32_t seg_idx = static_cast<uint32_t>(col->h_segs.size());
        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            d.encoding = TQEX_FIXED_SEG_CONST_ALL_NULL;
            d.valid_kind = TQEX_VALID_ALL_NULL;
            d.seg_has_null = 1u;
            d.min_val = std::numeric_limits<int64_t>::max();
            d.max_val = std::numeric_limits<int64_t>::min();
            d.has_minmax = 0u;
            any_seg_has_null = true;
        } else if (c.validity_mode == TZDB_VAL_ALL_VALID &&
                   (c.inner_codec == TZDB_INNER_CONSTANT ||
                    (seg_mm_ok && c.min_val == c.max_val))) {
            d.encoding = TQEX_FIXED_SEG_CONST_VAL;
            d.valid_kind = TQEX_VALID_ALL_VALID;
            d.seg_has_null = 0u;
            if (seg_mm_ok && c.min_val == c.max_val) {
                d.const_val = c.min_val;
            } else {
                chunk_to_const_seg[i] = static_cast<int32_t>(seg_idx);
            }
            rle_nonnull_rows += static_cast<uint64_t>(c.row_count);
        } else {
            const size_t chunk_flat_bytes =
                static_cast<size_t>(c.row_count) * static_cast<size_t>(eff_w);

            bool rle_eligible = false;
            size_t chunk_max_runs = 0u;
            size_t chunk_rle_bound = 0u;
            size_t chunk_rle_vram = 0u;
            if (c.inner_codec == TZDB_INNER_RLE && c.validity_mode == TZDB_VAL_ALL_VALID &&
                seg_mm_ok && outer_supported_for_rle(c.outer_codec) &&
                c.uncompressed_bytes >= sizeof(TzdbInnerRleHeader)) {
                const uint32_t body_bytes =
                    c.uncompressed_bytes - static_cast<uint32_t>(sizeof(TzdbInnerRleHeader));
                chunk_max_runs =
                    static_cast<size_t>(body_bytes / (static_cast<uint32_t>(src_width) + 4u)) +
                    static_cast<size_t>(c.row_count / 65535u) + 4u;
                chunk_rle_bound =
                    Align256(8u + chunk_max_runs * (static_cast<size_t>(eff_w) + 2u) + 4u);
                chunk_rle_vram = chunk_rle_bound + (chunk_max_runs + 1u) * sizeof(uint32_t);
                // Keep RLE on GPU for <= 4B columns with >= 60% VRAM savings so large 8B/4B
                // high-entropy key columns stay zero-unpack dense flat and never thrash MRU cache.
                rle_eligible = (eff_w <= 4u) && (chunk_rle_vram * 100u < chunk_flat_bytes * 40u);
            }

            bool bp_eligible = false;
            uint8_t bp_bw = 0u;
            uint32_t bp_groups = 0u;
            uint32_t bp_stride = 0u;
            uint32_t bp_seg_bytes = 0u;
            size_t bp_vram = 0u;
            if (!any_bitmask_pre && c.validity_mode == TZDB_VAL_ALL_VALID && seg_mm_ok &&
                c.min_val < c.max_val) {
                const uint64_t span =
                    static_cast<uint64_t>(c.max_val) - static_cast<uint64_t>(c.min_val);
                uint32_t bw = 0u;
                for (uint64_t tmp = span; tmp > 0ULL; tmp >>= 1u) {
                    ++bw;
                }
                const uint32_t max_bp_bw =
                    std::min<uint32_t>(56u, static_cast<uint32_t>(eff_w) * 8u - 1u);
                if (bw >= 1u && bw <= max_bp_bw) {
                    const uint32_t ng = (c.row_count + kBpGroupSize - 1u) / kBpGroupSize;
                    const uint32_t gstride =
                        (2u * static_cast<uint32_t>(eff_w) + 256u * bw + 3u) & ~3u;
                    const uint32_t last_rows = c.row_count - (ng - 1u) * kBpGroupSize;
                    const uint32_t last_nsubs = (last_rows + 31u) / 32u;
                    const uint64_t last_off =
                        8ULL + static_cast<uint64_t>(ng - 1u) * static_cast<uint64_t>(gstride);
                    const uint64_t last_end =
                        (last_off + 2ULL * static_cast<uint64_t>(eff_w) +
                         static_cast<uint64_t>(last_nsubs) * 4ULL * static_cast<uint64_t>(bw) +
                         3ULL) &
                        ~3ULL;
                    const uint64_t bp_seg_u64 = last_end + static_cast<uint64_t>(ng) * 4ULL;
                    if (bp_seg_u64 < (15ULL << 20)) {
                        bp_seg_bytes = static_cast<uint32_t>(bp_seg_u64);
                        bp_vram = Align256(static_cast<size_t>(bp_seg_bytes));
                        // Keep FOR BitPacking only for ultra-high-ratio narrow columns (>= 65%
                        // VRAM savings & <= 4B width) so large hot key columns stay zero-unpack
                        // flat and never thrash FixedCompMruFlatCache on multi-column queries.
                        bp_eligible = (eff_w <= 4u) && (bp_vram * 100u < chunk_flat_bytes * 35u);
                        bp_bw = static_cast<uint8_t>(bw);
                        bp_groups = ng;
                        bp_stride = gstride;
                    }
                }
            }

            if (rle_eligible && (!bp_eligible || chunk_rle_vram <= bp_vram)) {
                d.encoding = TQEX_FIXED_SEG_RLE;
                d.valid_kind = TQEX_VALID_ALL_VALID;
                d.seg_has_null = 0u;
                d.payload_off =
                    static_cast<uint64_t>(total_rle_reserved); // shifted by rle_payload_base below
                d.rle_prefix_off = static_cast<uint32_t>(total_rle_max_prefix);
                total_rle_reserved += chunk_rle_bound;
                total_rle_max_prefix += chunk_max_runs + 1u;
                chunk_to_rle_seg[i] = static_cast<int32_t>(seg_idx);
                chunk_rle_max_runs[i] = static_cast<uint32_t>(chunk_max_runs);
                rle_nonnull_rows += static_cast<uint64_t>(c.row_count);
            } else if (bp_eligible) {
                d.encoding = TQEX_FIXED_SEG_BITPACKING;
                d.valid_kind = TQEX_VALID_ALL_VALID;
                d.seg_has_null = 0u;
                d.payload_off =
                    static_cast<uint64_t>(total_bp_reserved); // shifted by bp_payload_base below
                d.payload_bytes = bp_seg_bytes;
                d.aux_off = bp_seg_bytes;
                d.entry_count = bp_groups;
                total_bp_reserved += bp_vram;
                chunk_to_dec[i] = static_cast<int32_t>(dec_items.size());
                dec_items.push_back(DecItem{i, seg_idx, 0ULL, static_cast<uint64_t>(c.min_val),
                                            bp_groups, bp_stride, bp_seg_bytes, bp_bw, true});
                any_bp_seg = true;
            } else {
                d.encoding = TQEX_FIXED_SEG_UNCOMPRESSED;
                d.payload_off = slot_row_off * static_cast<uint64_t>(eff_w);
                d.payload_bytes = static_cast<uint32_t>(
                    static_cast<uint64_t>(c.row_count) * static_cast<uint64_t>(eff_w));
                if (c.validity_mode == TZDB_VAL_BITMASK) {
                    d.valid_kind = TQEX_VALID_BITMASK;
                    d.seg_has_null = 1u;
                    d.valid_off = (slot_row_off >> 6u) * 8ULL;
                    d.valid_bytes = tzdb_valid_bitmask_bytes(c.row_count);
                    any_bitmask = true;
                    any_seg_has_null = true;
                } else {
                    d.valid_kind = TQEX_VALID_ALL_VALID;
                    d.seg_has_null = 0u;
                }
                chunk_to_dec[i] = static_cast<int32_t>(dec_items.size());
                dec_items.push_back(DecItem{i, seg_idx, slot_row_off, 0ULL, 0u, 0u, 0u, 0u, false});
                slot_row_off += any_bitmask_pre
                                    ? ((static_cast<uint64_t>(c.row_count) + 255ULL) & ~255ULL)
                                    : static_cast<uint64_t>(c.row_count);
            }
        }
        col->h_segs.push_back(d);
        col->h_seg_min.push_back(d.min_val);
        col->h_seg_max.push_back(d.max_val);
        accum_rows += static_cast<uint64_t>(c.row_count);
    }
    if (accum_rows != total_rows || col->h_segs.empty()) return nullptr;

    col->num_segs = static_cast<uint32_t>(col->h_segs.size());
    col->src_width = eff_w;
    col->is_signed = eff_signed;
    col->has_null = any_seg_has_null;
    col->rle_row_fraction =
        static_cast<float>(static_cast<double>(rle_nonnull_rows) / static_cast<double>(total_rows));
    col->bp_supported_checked = true;
    col->bp_supported = true;
    col->has_delta_for = false;

    const size_t flat_payload_bytes =
        (slot_row_off > 0ULL)
            ? Align256(static_cast<size_t>(slot_row_off) * static_cast<size_t>(eff_w))
            : 0u;
    const size_t bp_payload_base = flat_payload_bytes;
    const size_t rle_payload_base = flat_payload_bytes + total_bp_reserved;
    for (auto &seg : col->h_segs) {
        if (seg.encoding == TQEX_FIXED_SEG_BITPACKING) {
            seg.payload_off += static_cast<uint64_t>(bp_payload_base);
        } else if (seg.encoding == TQEX_FIXED_SEG_RLE) {
            seg.payload_off += static_cast<uint64_t>(rle_payload_base);
        }
    }
    const size_t alloc_payload =
        std::max<size_t>(256u, flat_payload_bytes + total_bp_reserved + total_rle_reserved);
    const size_t alloc_valid =
        any_bitmask ? Align256(static_cast<size_t>(slot_row_off >> 6u) * 8u) : 0u;
    const size_t alloc_segs =
        Align256(static_cast<size_t>(col->num_segs) * sizeof(FixedCompSegDesc));
    const size_t alloc_rle_prefix =
        (total_rle_max_prefix > 0u) ? Align256(total_rle_max_prefix * sizeof(uint32_t)) : 0u;

    col->payload_bytes = alloc_payload;
    col->valid_bytes = alloc_valid;
    col->rle_prefix_count = static_cast<uint32_t>(total_rle_max_prefix);
    col->vram_bytes = alloc_payload + alloc_valid + alloc_segs + alloc_rle_prefix;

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

    size_t est_uncomp_total = 0u;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (chunks[i].validity_mode != TZDB_VAL_ALL_NULL &&
            (chunk_to_dec[i] >= 0 || chunk_to_rle_seg[i] >= 0 || chunk_to_const_seg[i] >= 0)) {
            est_uncomp_total += static_cast<size_t>(tzdb_align_up_u64(
                std::max<uint64_t>(chunks[i].uncompressed_bytes, chunks[i].compressed_bytes),
                4096u));
        }
    }
    const size_t want_slot = std::min<size_t>(
        tqex_fast_pool::DefaultPinnedSlotBytes(),
        std::max<size_t>(8ULL << 20, est_uncomp_total * 2u + (2ULL << 20)));
    tqex_fast_pool::PinnedSlotLease slot = tqex_fast_pool::AcquirePinnedSlot(want_slot, true);
    if (!slot.valid) return nullptr;

    const bool need_wave_stage = !dec_items.empty() && ((eff_w != src_width) || any_bp_seg);
    bool any_wave_work = !dec_items.empty() || (total_rle_reserved > 0u);
    if (!any_wave_work) {
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            if (chunk_to_const_seg[i] >= 0) {
                any_wave_work = true;
                break;
            }
        }
    }

    if (any_wave_work) {
        if (col->d_valid_bits != nullptr && alloc_valid > 0u) {
            if (hipMemsetAsync(col->d_valid_bits, 0, alloc_valid, slot.stream) != hipSuccess) {
                (void)hipGetLastError();
                return nullptr;
            }
        }

        // Partition chunks into waves matching half of the acquired PinnedSlotLease and a bounded
        // 48 MiB wide-decode staging buffer when streaming narrowing or FOR BitPacking is active.
        const size_t kMaxWaveBytes =
            (slot.bytes >= (256ULL << 20)) ? (120ULL << 20)
            : (slot.bytes >= (128ULL << 20)) ? (60ULL << 20)
            : (slot.bytes >= (64ULL << 20)) ? (30ULL << 20)
            : (slot.bytes >= (32ULL << 20)) ? (15ULL << 20)
            : (slot.bytes >= (16ULL << 20)) ? (7ULL << 20)
                                            : (3ULL << 20);
        constexpr size_t kMaxWaveWideBytes = 48ULL << 20;
        struct WaveRange {
            uint32_t c0;
            uint32_t c1;
            size_t need_buf;
            uint64_t dec_rows;
        };
        std::vector<WaveRange> waves;
        size_t max_slot_bytes = 0u;
        uint32_t max_wave_chunks = 0u;
        uint64_t max_wave_dec_rows = 0ULL;
        for (uint32_t c0 = 0u; c0 < num_chunks;) {
            uint32_t c1 = c0;
            size_t w_bytes = 0u;
            uint64_t w_dec_rows = 0ULL;
            while (c1 < num_chunks) {
                const auto &c = chunks[c1];
                const bool chunk_active =
                    (chunk_to_dec[c1] >= 0 || chunk_to_rle_seg[c1] >= 0 ||
                     chunk_to_const_seg[c1] >= 0);
                const size_t u = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                     ? 0u
                                     : static_cast<size_t>(
                                           tzdb_align_up_u64(c.uncompressed_bytes, 4096u));
                const size_t k = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                     ? 0u
                                     : static_cast<size_t>(
                                           tzdb_align_up_u64(c.compressed_bytes, 4096u));
                const size_t add = std::max<size_t>(u, k) + 8192u;
                const uint64_t dec_add =
                    (chunk_to_dec[c1] >= 0) ? static_cast<uint64_t>(c.row_count) : 0ULL;
                const bool over_pinned = (c1 > c0 && w_bytes + add > kMaxWaveBytes);
                const bool over_wide =
                    (c1 > c0 && need_wave_stage && dec_add > 0ULL &&
                     (w_dec_rows + dec_add) * static_cast<uint64_t>(src_width) >
                         static_cast<uint64_t>(kMaxWaveWideBytes));
                if (over_pinned || over_wide) break;
                if (chunk_active || c.validity_mode != TZDB_VAL_ALL_NULL) {
                    w_bytes += add;
                }
                w_dec_rows += dec_add;
                ++c1;
            }
            const size_t need =
                tzdb_align_up_u64(std::max<size_t>(4096u, w_bytes + 65536u), 4096u);
            waves.push_back(WaveRange{c0, c1, need, w_dec_rows});
            if (need > max_slot_bytes) max_slot_bytes = need;
            if (c1 - c0 > max_wave_chunks) max_wave_chunks = c1 - c0;
            if (w_dec_rows > max_wave_dec_rows) max_wave_dec_rows = w_dec_rows;
            c0 = c1;
        }

        // Strict reverse-order RAII:
        //   sess_guard -> ring -> d_src_priv -> d_rle_meta -> d_rle_inner -> d_wave_wide ->
        //   d_post_jobs -> pipe -> rs -> reader_thr/join_guard
        struct AsyncFixedSessionGuard {
            void *sess = nullptr;
            ~AsyncFixedSessionGuard() {
                if (sess) {
                    TzdbFixedAsyncDestroy(sess);
                    sess = nullptr;
                }
            }
        } sess_guard;
        if (!dec_items.empty()) {
            sess_guard.sess =
                TzdbFixedAsyncBegin(max_wave_chunks, static_cast<void *>(slot.stream));
            if (!sess_guard.sess) return nullptr;
        }

        // 2-slot 4 KiB-aligned pinned host ring buffer: zero-alloc borrow from PinnedSlotLease
        // whenever 2 * max_slot_bytes <= slot.bytes (or single-wave <= slot.bytes); falls back to
        // hipHostMalloc only for oversized chunks.
        struct PinnedRing2 {
            uint8_t *buf[2] = {nullptr, nullptr};
            size_t cap = 0u;
            bool owned = false;
            bool Init(size_t bytes, size_t num_waves, uint8_t *pool_pinned, size_t pool_bytes) {
                if (num_waves <= 1u && pool_pinned != nullptr && bytes <= pool_bytes) {
                    buf[0] = pool_pinned;
                    buf[1] = nullptr;
                    cap = pool_bytes;
                    owned = false;
                    return true;
                }
                const size_t half_pool = (pool_bytes >> 1u) & ~static_cast<size_t>(4095u);
                if (pool_pinned != nullptr && bytes <= half_pool) {
                    buf[0] = pool_pinned;
                    buf[1] = pool_pinned + half_pool;
                    cap = half_pool;
                    owned = false;
                    return true;
                }
                cap = bytes;
                owned = true;
                for (int s = 0; s < 2; ++s) {
                    if (hipHostMalloc(&buf[s], bytes, hipHostMallocNonCoherent) != hipSuccess) {
                        (void)hipGetLastError();
                        Free();
                        return false;
                    }
                }
                return true;
            }
            void Free() {
                if (owned) {
                    for (int s = 0; s < 2; ++s) {
                        if (buf[s]) {
                            (void)hipHostFree(buf[s]);
                            buf[s] = nullptr;
                        }
                    }
                } else {
                    buf[0] = nullptr;
                    buf[1] = nullptr;
                }
                cap = 0u;
                owned = false;
            }
            ~PinnedRing2() { Free(); }
        } ring;
        if (!ring.Init(max_slot_bytes, waves.size(), slot.pinned, slot.bytes)) return nullptr;

        FixedTempTcrBuf d_src_priv[2];
        uint8_t *d_src_slot[2] = {nullptr, nullptr};
        size_t d_src_slot_cap[2] = {0u, 0u};

        {
            const size_t half_dev =
                (slot.device_staging_bytes >> 1u) & ~static_cast<size_t>(255u);
            const size_t want_dev = std::max<size_t>(256u, Align256(max_slot_bytes));
            if (waves.size() >= 2u && slot.device_staging != nullptr && want_dev <= half_dev) {
                d_src_slot[0] = slot.device_staging;
                d_src_slot[1] = slot.device_staging + half_dev;
                d_src_slot_cap[0] = half_dev;
                d_src_slot_cap[1] = half_dev;
            } else {
                if (slot.device_staging != nullptr && want_dev <= slot.device_staging_bytes) {
                    d_src_slot[0] = slot.device_staging;
                    d_src_slot_cap[0] = slot.device_staging_bytes;
                } else {
                    if (!d_src_priv[0].Alloc(want_dev, nullptr)) return nullptr;
                    d_src_slot[0] = d_src_priv[0].ptr;
                    d_src_slot_cap[0] = d_src_priv[0].cap;
                }
                if (waves.size() >= 2u && !dec_items.empty()) {
                    if (!d_src_priv[1].Alloc(want_dev, nullptr)) return nullptr;
                    d_src_slot[1] = d_src_priv[1].ptr;
                    d_src_slot_cap[1] = d_src_priv[1].cap;
                } else {
                    d_src_slot[1] = d_src_slot[0];
                    d_src_slot_cap[1] = d_src_slot_cap[0];
                }
            }
        }

        FixedTempTcrBuf d_rle_meta_buf;
        FixedTempTcrBuf d_rle_inner_buf;
        FixedTempTcrBuf d_wave_wide_buf;
        uint8_t *d_wave_wide = nullptr;
        size_t wave_wide_bytes = 0u;
        if (need_wave_stage && max_wave_dec_rows > 0ULL) {
            wave_wide_bytes = std::max<size_t>(
                256u, Align256(static_cast<size_t>(max_wave_dec_rows) *
                               static_cast<size_t>(src_width)));
            if (!d_wave_wide_buf.Alloc(wave_wide_bytes, nullptr)) return nullptr;
            d_wave_wide = d_wave_wide_buf.ptr;
        }

        FixedTempTcrBuf d_post_jobs[2];
        std::vector<TzdbForBpEncodeJob> h_bp_jobs_slot[2];
        std::vector<TzdbNarrowFlatJob> h_flat_jobs_slot[2];

        FixedAsyncPipeLease pipe;
        if (!pipe.Acquire(slot.stream)) return nullptr;

        bool slot_compute_pending[2] = {false, false};
        bool any_async_fixed = false;

        auto launch_wave_post_encode = [&](int s_slot, uint32_t total_bp_groups,
                                           uint32_t total_flat_tiles) -> bool {
            const auto &bp_jobs = h_bp_jobs_slot[s_slot];
            const auto &flat_jobs = h_flat_jobs_slot[s_slot];
            if (bp_jobs.empty() && flat_jobs.empty()) return true;
            const size_t bp_bytes =
                Align256(bp_jobs.size() * sizeof(TzdbForBpEncodeJob));
            const size_t flat_bytes =
                Align256(flat_jobs.size() * sizeof(TzdbNarrowFlatJob));
            const size_t need_pj = std::max<size_t>(256u, bp_bytes + flat_bytes);
            if (need_pj > d_post_jobs[s_slot].cap) {
                if (d_post_jobs[s_slot].ptr) {
                    if (hipStreamSynchronize(slot.stream) != hipSuccess) {
                        (void)hipGetLastError();
                        return false;
                    }
                    slot_compute_pending[0] = false;
                    slot_compute_pending[1] = false;
                }
                if (!d_post_jobs[s_slot].Alloc(need_pj, nullptr)) return false;
            }
            if (!bp_jobs.empty()) {
                auto *d_bp = reinterpret_cast<TzdbForBpEncodeJob *>(d_post_jobs[s_slot].ptr);
                if (hipMemcpyAsync(d_bp, bp_jobs.data(),
                                   bp_jobs.size() * sizeof(TzdbForBpEncodeJob),
                                   hipMemcpyHostToDevice, slot.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return false;
                }
                const uint32_t grid = std::min<uint32_t>(total_bp_groups, 65535u);
                EncodeForBpBatchKernel<<<grid, 256, 0, slot.stream>>>(
                    d_bp, static_cast<uint32_t>(bp_jobs.size()), total_bp_groups, d_wave_wide,
                    col->d_payload, src_width, is_signed ? 1u : 0u, eff_w);
                if (hipGetLastError() != hipSuccess) return false;
            }
            if (!flat_jobs.empty()) {
                auto *d_fl =
                    reinterpret_cast<TzdbNarrowFlatJob *>(d_post_jobs[s_slot].ptr + bp_bytes);
                if (hipMemcpyAsync(d_fl, flat_jobs.data(),
                                   flat_jobs.size() * sizeof(TzdbNarrowFlatJob),
                                   hipMemcpyHostToDevice, slot.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return false;
                }
                const uint32_t grid = std::min<uint32_t>(total_flat_tiles, 65535u);
                NarrowFlatCopyBatchKernel<<<grid, 256, 0, slot.stream>>>(
                    d_fl, static_cast<uint32_t>(flat_jobs.size()), total_flat_tiles, d_wave_wide,
                    col->d_payload, src_width, is_signed ? 1u : 0u, eff_w);
                if (hipGetLastError() != hipSuccess) return false;
            }
            return true;
        };

        {
            struct RingState {
                std::mutex mu;
                std::condition_variable cv;
                bool ready[2] = {false, false};
                bool need_h2d_wait[2] = {false, false};
                bool failed = false;
                bool abort = false;
                size_t wave_bytes[2] = {0u, 0u};
                std::vector<::TzdbFixedDecodeChunkDesc> wave_descs[2];
            } rs;

            std::thread reader_thr([&]() {
                (void)hipSetDevice(0);
                for (size_t wi = 0u; wi < waves.size(); ++wi) {
                    const int s = static_cast<int>(wi & 1u);
                    bool wait_h2d = false;
                    {
                        std::unique_lock<std::mutex> lk(rs.mu);
                        rs.cv.wait(lk, [&]() { return !rs.ready[s] || rs.abort; });
                        if (rs.abort) return;
                        wait_h2d = rs.need_h2d_wait[s];
                        rs.need_h2d_wait[s] = false;
                    }
                    if (wait_h2d) {
                        (void)hipEventSynchronize(pipe.h2d_done[s]);
                    }
                    const WaveRange &wr = waves[wi];
                    const uint32_t wn = wr.c1 - wr.c0;
                    std::vector<::TzdbFixedDecodeChunkDesc> descs(wn);
                    for (uint32_t k = 0u; k < wn; ++k) {
                        descs[k] = chunks[wr.c0 + k];
                    }
                    size_t got_bytes = 0u;
                    const int rrc = wave_read_fn(wave_ctx, wr.c0, wr.c1, ring.buf[s], ring.cap,
                                                 descs.data(), &got_bytes);
                    {
                        std::lock_guard<std::mutex> lk(rs.mu);
                        if (rrc != 0 || got_bytes > ring.cap) {
                            rs.failed = true;
                            rs.ready[s] = true;
                            rs.cv.notify_all();
                            return;
                        }
                        rs.wave_descs[s] = std::move(descs);
                        rs.wave_bytes[s] = got_bytes;
                        rs.ready[s] = true;
                        rs.cv.notify_all();
                    }
                }
            });

            struct ThreadJoinGuard {
                std::thread &t;
                RingState &rs;
                ~ThreadJoinGuard() {
                    {
                        std::lock_guard<std::mutex> lk(rs.mu);
                        rs.abort = true;
                        rs.cv.notify_all();
                    }
                    if (t.joinable()) t.join();
                }
            } join_guard{reader_thr, rs};

            for (size_t wi = 0u; wi < waves.size(); ++wi) {
                const int s = static_cast<int>(wi & 1u);
                size_t got_bytes = 0u;
                std::vector<::TzdbFixedDecodeChunkDesc> raw_descs;
                {
                    std::unique_lock<std::mutex> lk(rs.mu);
                    rs.cv.wait(lk, [&]() { return rs.ready[s]; });
                    if (rs.failed) return nullptr;
                    got_bytes = rs.wave_bytes[s];
                    raw_descs = std::move(rs.wave_descs[s]);
                }

                // Wait for any previous async compute on slot `s` before mutating slot `s` job
                // vectors or device source buffer.
                if (slot_compute_pending[s]) {
                    if (hipEventSynchronize(pipe.compute_done[s]) != hipSuccess) {
                        (void)hipGetLastError();
                        return nullptr;
                    }
                    slot_compute_pending[s] = false;
                }

                const WaveRange &wr = waves[wi];
                std::vector<::TzdbFixedDecodeChunkDesc> dec_descs;
                dec_descs.reserve(raw_descs.size());
                std::vector<TzdbRleGpuJob> rle_jobs;
                std::vector<uint32_t> rle_job_k;
                std::vector<uint32_t> rle_job_seg;
                std::vector<TqexGpuCodecPageDesc> rle_outer_pages;
                uint64_t rle_inner_cursor = 0ULL;

                h_bp_jobs_slot[s].clear();
                h_flat_jobs_slot[s].clear();
                uint64_t wave_dec_row_off = 0ULL;
                uint32_t wave_bp_groups = 0u;
                uint32_t wave_flat_tiles = 0u;

                for (uint32_t k = 0u; k < static_cast<uint32_t>(raw_descs.size()); ++k) {
                    const uint32_t gi = wr.c0 + k;
                    const int32_t cseg = chunk_to_const_seg[gi];
                    if (cseg >= 0) {
                        const auto &rc = raw_descs[k];
                        if (rc.src_offset > got_bytes ||
                            static_cast<size_t>(rc.compressed_bytes) > got_bytes - rc.src_offset) {
                            return nullptr;
                        }
                        uint64_t raw_u64 = 0ULL;
                        if (rc.outer_codec == TQEX_CODEC_NONE) {
                            if (rc.compressed_bytes < 8u) return nullptr;
                            raw_u64 = tzdb_read_u64_le(ring.buf[s] + rc.src_offset);
                        } else {
                            if (rc.uncompressed_bytes < 8u || rc.uncompressed_bytes > 64u) {
                                return nullptr;
                            }
                            uint8_t dec_const[64] = {0};
                            if (tqex_cpu_tzdb_decompress_outer_v1(
                                    rc.outer_codec, ring.buf[s] + rc.src_offset,
                                    rc.compressed_bytes, dec_const,
                                    rc.uncompressed_bytes) != TQEX_CODEC_OK) {
                                return nullptr;
                            }
                            raw_u64 = tzdb_read_u64_le(dec_const);
                        }
                        const int64_t cv = ExtendFixedRaw(raw_u64, src_width, is_signed ? 1u : 0u);
                        FixedCompSegDesc &seg = col->h_segs[static_cast<size_t>(cseg)];
                        seg.const_val = cv;
                        const bool u64_ovf =
                            (!is_signed && src_width == 8u && (raw_u64 >> 63u) != 0ULL);
                        if (!is_floating && !u64_ovf) {
                            seg.min_val = cv;
                            seg.max_val = cv;
                            seg.has_minmax = 1u;
                            col->h_seg_min[static_cast<size_t>(cseg)] = cv;
                            col->h_seg_max[static_cast<size_t>(cseg)] = cv;
                        }
                        continue;
                    }
                    const int32_t rseg = chunk_to_rle_seg[gi];
                    if (rseg >= 0) {
                        const auto &rc = raw_descs[k];
                        if (rc.src_offset > got_bytes ||
                            static_cast<size_t>(rc.compressed_bytes) > got_bytes - rc.src_offset) {
                            return nullptr;
                        }
                        const FixedCompSegDesc &seg = col->h_segs[static_cast<size_t>(rseg)];
                        TzdbRleGpuJob job{};
                        job.dst_payload_off = seg.payload_off;
                        job.dst_prefix_off = seg.rle_prefix_off;
                        job.max_runs = chunk_rle_max_runs[gi];
                        job.row_count = rc.row_count;
                        if (rc.outer_codec == TQEX_CODEC_NONE) {
                            if (rc.compressed_bytes < sizeof(TzdbInnerRleHeader)) return nullptr;
                            job.src_offset = rc.src_offset;
                            job.src_bytes = rc.compressed_bytes;
                            job.use_inner = 0u;
                        } else {
                            if (rc.compressed_bytes < sizeof(TzdbOuterFrameHeader) ||
                                rc.uncompressed_bytes < sizeof(TzdbInnerRleHeader)) {
                                return nullptr;
                            }
                            TzdbOuterFrameHeader fhdr{};
                            std::memcpy(&fhdr, ring.buf[s] + rc.src_offset, sizeof(fhdr));
                            if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
                                fhdr.uncompressed_bytes != rc.uncompressed_bytes) {
                                return nullptr;
                            }
                            const uint64_t table_bytes =
                                static_cast<uint64_t>(fhdr.num_blocks) *
                                sizeof(TzdbOuterBlockDesc);
                            if (sizeof(TzdbOuterFrameHeader) + table_bytes >
                                static_cast<uint64_t>(rc.compressed_bytes)) {
                                return nullptr;
                            }
                            const uint64_t hdr_total = sizeof(TzdbOuterFrameHeader) + table_bytes;
                            const uint64_t pay_base = rc.src_offset + hdr_total;
                            const uint64_t pay_avail =
                                static_cast<uint64_t>(rc.compressed_bytes) - hdr_total;
                            const uint8_t *blocks_bytes =
                                ring.buf[s] + rc.src_offset + sizeof(TzdbOuterFrameHeader);
                            const uint64_t dst_start = tzdb_align_up_u64(rle_inner_cursor, 8u);
                            uint64_t dst_cur = dst_start;
                            uint64_t sum_uncomp = 0ULL;
                            for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
                                TzdbOuterBlockDesc bd{};
                                std::memcpy(&bd,
                                            blocks_bytes +
                                                static_cast<size_t>(b) * sizeof(TzdbOuterBlockDesc),
                                            sizeof(bd));
                                if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                                    static_cast<uint64_t>(bd.compressed_bytes) >
                                        pay_avail - bd.payload_offset ||
                                    static_cast<uint64_t>(bd.uncompressed_bytes) >
                                        static_cast<uint64_t>(rc.uncompressed_bytes) - sum_uncomp) {
                                    return nullptr;
                                }
                                if (bd.uncompressed_bytes > 0u) {
                                    TqexGpuCodecPageDesc pd{};
                                    pd.src_offset = pay_base + bd.payload_offset;
                                    pd.dst_offset = dst_cur;
                                    pd.compressed_bytes = bd.compressed_bytes;
                                    pd.expected_uncompressed_bytes = bd.uncompressed_bytes;
                                    pd.codec = static_cast<int32_t>(bd.codec);
                                    pd.flags = 0u;
                                    rle_outer_pages.push_back(pd);
                                    dst_cur += bd.uncompressed_bytes;
                                    sum_uncomp += bd.uncompressed_bytes;
                                }
                            }
                            if (sum_uncomp != static_cast<uint64_t>(rc.uncompressed_bytes)) {
                                return nullptr;
                            }
                            job.src_offset = dst_start;
                            job.src_bytes = rc.uncompressed_bytes;
                            job.use_inner = 1u;
                            rle_inner_cursor = dst_cur;
                        }
                        rle_jobs.push_back(job);
                        rle_job_k.push_back(k);
                        rle_job_seg.push_back(static_cast<uint32_t>(rseg));
                        continue;
                    }
                    const int32_t di = chunk_to_dec[gi];
                    if (di < 0) continue;
                    const DecItem &item = dec_items[static_cast<size_t>(di)];
                    ::TzdbFixedDecodeChunkDesc bd = raw_descs[k];
                    if (need_wave_stage) {
                        bd.dst_row_offset = wave_dec_row_off;
                        const FixedCompSegDesc &seg = col->h_segs[item.seg_idx];
                        if (item.is_bp) {
                            h_bp_jobs_slot[s].push_back(TzdbForBpEncodeJob{
                                wave_dec_row_off, seg.payload_off, item.bp_frame_raw,
                                bd.row_count, item.bp_num_groups, item.bp_group_stride,
                                item.bp_aux_off, wave_bp_groups, item.bp_bit_width, {0u, 0u, 0u}});
                            wave_bp_groups += item.bp_num_groups;
                        } else {
                            const uint32_t tiles = (bd.row_count + 2047u) / 2048u;
                            h_flat_jobs_slot[s].push_back(TzdbNarrowFlatJob{
                                wave_dec_row_off, seg.payload_off, bd.row_count, wave_flat_tiles});
                            wave_flat_tiles += tiles;
                        }
                        wave_dec_row_off += static_cast<uint64_t>(bd.row_count);
                    } else {
                        bd.dst_row_offset = item.slot_row_off;
                    }
                    dec_descs.push_back(bd);
                }

                bool release_wait_h2d = false;
                if (!dec_descs.empty() || !rle_jobs.empty()) {
                    const size_t need_src = std::max<size_t>(256u, Align256(got_bytes));
                    if (need_src > d_src_slot_cap[s]) {
                        if (hipStreamSynchronize(pipe.copy_stream) != hipSuccess ||
                            hipStreamSynchronize(slot.stream) != hipSuccess) {
                            (void)hipGetLastError();
                            return nullptr;
                        }
                        slot_compute_pending[0] = false;
                        slot_compute_pending[1] = false;
                        if (!d_src_priv[s].Alloc(need_src, nullptr)) return nullptr;
                        d_src_slot[s] = d_src_priv[s].ptr;
                        d_src_slot_cap[s] = d_src_priv[s].cap;
                    }
                    uint8_t *d_src_use = d_src_slot[s];

                    bool wave_all_none_no_rle = rle_jobs.empty() && !dec_descs.empty();
                    if (wave_all_none_no_rle) {
                        for (const auto &bd : dec_descs) {
                            if (bd.validity_mode != TZDB_VAL_ALL_NULL &&
                                bd.uncompressed_bytes > 0u &&
                                (bd.outer_codec != TQEX_CODEC_NONE ||
                                 bd.inner_codec == TZDB_INNER_RLE)) {
                                wave_all_none_no_rle = false;
                                break;
                            }
                        }
                    }

                    void *dec_dst_ptr =
                        need_wave_stage ? static_cast<void *>(d_wave_wide)
                                        : static_cast<void *>(col->d_payload);
                    const size_t dec_dst_bytes =
                        need_wave_stage ? wave_wide_bytes : flat_payload_bytes;

                    pipe.MarkDirty();
                    if (wave_all_none_no_rle && sess_guard.sess != nullptr) {
                        // Fast 3-stage overlapped async path: ZERO per-wave hipStreamSynchronize!
                        if (got_bytes > 0u) {
                            if (hipMemcpyAsync(d_src_use, ring.buf[s], got_bytes,
                                               hipMemcpyHostToDevice, pipe.copy_stream) !=
                                    hipSuccess ||
                                hipEventRecord(pipe.h2d_done[s], pipe.copy_stream) != hipSuccess ||
                                hipStreamWaitEvent(slot.stream, pipe.h2d_done[s], 0u) !=
                                    hipSuccess) {
                                (void)hipGetLastError();
                                return nullptr;
                            }
                            release_wait_h2d = true;
                        }
                        bool did_sync = false;
                        const int32_t dec_rc = TzdbFixedAsyncEnqueueWave(
                            sess_guard.sess, s, dec_descs.data(),
                            static_cast<uint32_t>(dec_descs.size()), d_src_use, ring.buf[s],
                            got_bytes, dec_dst_ptr, dec_dst_bytes, col->d_valid_bits, alloc_valid,
                            &did_sync);
                        if (dec_rc != TQEX_CODEC_OK) return nullptr;
                        if (need_wave_stage &&
                            !launch_wave_post_encode(s, wave_bp_groups, wave_flat_tiles)) {
                            return nullptr;
                        }
                        any_async_fixed = true;
                        if (hipEventRecord(pipe.compute_done[s], slot.stream) != hipSuccess) {
                            (void)hipGetLastError();
                            return nullptr;
                        }
                        slot_compute_pending[s] = true;
                    } else {
                        // Sync fallback for RLE or GPU-compressed outer waves.
                        if (slot_compute_pending[1 - s]) {
                            if (hipStreamSynchronize(slot.stream) != hipSuccess) {
                                (void)hipGetLastError();
                                return nullptr;
                            }
                            slot_compute_pending[1 - s] = false;
                        }
                        if (got_bytes > 0u) {
                            if (hipMemcpyAsync(d_src_use, ring.buf[s], got_bytes,
                                               hipMemcpyHostToDevice, slot.stream) != hipSuccess) {
                                (void)hipGetLastError();
                                return nullptr;
                            }
                        }

                        std::vector<TzdbRleGpuOutMeta> h_rle_out;
                        if (!rle_jobs.empty()) {
                            if (!rle_outer_pages.empty()) {
                                const size_t need_inner = std::max<size_t>(
                                    256u, Align256(static_cast<size_t>(rle_inner_cursor)));
                                if (need_inner > d_rle_inner_buf.cap) {
                                    if (d_rle_inner_buf.ptr) {
                                        (void)hipStreamSynchronize(slot.stream);
                                    }
                                    if (!d_rle_inner_buf.Alloc(need_inner, nullptr)) {
                                        return nullptr;
                                    }
                                }
                                int32_t orc = TQEX_CODEC_ERR_DEVICE;
                                for (int attempt = 0; attempt < 32; ++attempt) {
                                    orc = tqex_gpu_decompress_batch_v1(
                                        rle_outer_pages.data(),
                                        static_cast<uint32_t>(rle_outer_pages.size()), d_src_use,
                                        got_bytes, d_rle_inner_buf.ptr,
                                        static_cast<size_t>(rle_inner_cursor),
                                        TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE,
                                        static_cast<void *>(slot.stream), nullptr, nullptr);
                                    if (orc != TQEX_CODEC_ERR_DEVICE) break;
                                    if (attempt == 0) {
                                        DrainAllIdleScratchPools(0);
                                        continue;
                                    }
                                    std::vector<std::shared_ptr<void>> garbage;
                                    bool evicted = false;
                                    {
                                        tqex_lock_order::ScopedLockLevel lock_guard(
                                            tqex_lock_order::kStoreMu);
                                        std::lock_guard<std::mutex> lk(Store().mu);
                                        evicted = Store().EvictOneOldestLocked(garbage);
                                    }
                                    garbage.clear();
                                    if (!evicted) break;
                                }
                                if (orc != TQEX_CODEC_OK) return nullptr;
                            }

                            const uint32_t n_rle = static_cast<uint32_t>(rle_jobs.size());
                            const size_t jobs_bytes =
                                Align256(static_cast<size_t>(n_rle) * sizeof(TzdbRleGpuJob));
                            const size_t out_bytes =
                                Align256(static_cast<size_t>(n_rle) * sizeof(TzdbRleGpuOutMeta));
                            const size_t need_meta = jobs_bytes + out_bytes;
                            if (need_meta > d_rle_meta_buf.cap) {
                                if (d_rle_meta_buf.ptr) {
                                    (void)hipStreamSynchronize(slot.stream);
                                }
                                if (!d_rle_meta_buf.Alloc(need_meta, nullptr)) {
                                    return nullptr;
                                }
                            }
                            auto *d_jobs = reinterpret_cast<TzdbRleGpuJob *>(d_rle_meta_buf.ptr);
                            auto *d_out = reinterpret_cast<TzdbRleGpuOutMeta *>(
                                d_rle_meta_buf.ptr + jobs_bytes);
                            h_rle_out.assign(n_rle, TzdbRleGpuOutMeta{0u, 0u, 0u, 0u});
                            if (hipMemcpyAsync(d_jobs, rle_jobs.data(),
                                               static_cast<size_t>(n_rle) * sizeof(TzdbRleGpuJob),
                                               hipMemcpyHostToDevice, slot.stream) != hipSuccess) {
                                (void)hipGetLastError();
                                return nullptr;
                            }
                            ConvertTzdbRleBatchKernel<<<n_rle, 256, 0, slot.stream>>>(
                                d_jobs, n_rle, d_src_use, d_rle_inner_buf.ptr, col->d_payload,
                                col->d_rle_prefix, src_width, is_signed ? 1u : 0u, eff_w, d_out);
                            if (hipGetLastError() != hipSuccess ||
                                hipMemcpyAsync(h_rle_out.data(), d_out,
                                               static_cast<size_t>(n_rle) *
                                                   sizeof(TzdbRleGpuOutMeta),
                                               hipMemcpyDeviceToHost, slot.stream) != hipSuccess) {
                                (void)hipGetLastError();
                                return nullptr;
                            }
                        }

                        if (!dec_descs.empty()) {
                            int32_t dec_rc = TQEX_CODEC_ERR_DEVICE;
                            bool did_sync = false;
                            for (int attempt = 0; attempt < 32; ++attempt) {
                                if (sess_guard.sess != nullptr) {
                                    dec_rc = TzdbFixedAsyncEnqueueWave(
                                        sess_guard.sess, s, dec_descs.data(),
                                        static_cast<uint32_t>(dec_descs.size()), d_src_use,
                                        ring.buf[s], got_bytes, dec_dst_ptr, dec_dst_bytes,
                                        col->d_valid_bits, alloc_valid, &did_sync);
                                } else {
                                    dec_rc = tqex_gpu_tzdb_decode_fixed_batch_v1(
                                        dec_descs.data(), static_cast<uint32_t>(dec_descs.size()),
                                        d_src_use, got_bytes, dec_dst_ptr, dec_dst_bytes,
                                        col->d_valid_bits, alloc_valid,
                                        TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE,
                                        static_cast<void *>(slot.stream));
                                    did_sync = true;
                                }
                                if (dec_rc != TQEX_CODEC_ERR_DEVICE) break;
                                if (attempt == 0) {
                                    DrainAllIdleScratchPools(0);
                                    continue;
                                }
                                std::vector<std::shared_ptr<void>> garbage;
                                bool evicted = false;
                                {
                                    tqex_lock_order::ScopedLockLevel lock_guard(
                                        tqex_lock_order::kStoreMu);
                                    std::lock_guard<std::mutex> lk(Store().mu);
                                    evicted = Store().EvictOneOldestLocked(garbage);
                                }
                                garbage.clear();
                                if (!evicted) break;
                            }
                            if (dec_rc != TQEX_CODEC_OK) return nullptr;
                            if (need_wave_stage) {
                                if (!launch_wave_post_encode(s, wave_bp_groups, wave_flat_tiles)) {
                                    return nullptr;
                                }
                                did_sync = false;
                            }
                            if (!did_sync) {
                                if (hipStreamSynchronize(slot.stream) != hipSuccess) {
                                    (void)hipGetLastError();
                                    return nullptr;
                                }
                            }
                            any_async_fixed = true;
                        } else if (!rle_jobs.empty()) {
                            if (hipStreamSynchronize(slot.stream) != hipSuccess) {
                                (void)hipGetLastError();
                                return nullptr;
                            }
                        }

                        // Finalize RLE segment descriptors from GPU metadata and handle rare >65535
                        // run-length splits cleanly on host into the pre-reserved slots.
                        for (size_t j = 0u; j < h_rle_out.size(); ++j) {
                            const TzdbRleGpuOutMeta &om = h_rle_out[j];
                            if (om.status == 2u) return nullptr;
                            FixedCompSegDesc &seg = col->h_segs[rle_job_seg[j]];
                            if (om.status == 0u) {
                                seg.entry_count = om.num_runs;
                                seg.aux_off = om.aux_off;
                                seg.payload_bytes = om.seg_bytes;
                                continue;
                            }
                            const auto &rc = raw_descs[rle_job_k[j]];
                            const TzdbRleGpuJob &job = rle_jobs[j];
                            std::vector<uint8_t> d2h_inner;
                            const uint8_t *in_p = nullptr;
                            if (job.use_inner == 0u) {
                                in_p = ring.buf[s] + job.src_offset;
                            } else {
                                d2h_inner.resize(job.src_bytes);
                                if (hipMemcpyAsync(d2h_inner.data(),
                                                   d_rle_inner_buf.ptr + job.src_offset,
                                                   job.src_bytes, hipMemcpyDeviceToHost,
                                                   slot.stream) != hipSuccess ||
                                    hipStreamSynchronize(slot.stream) != hipSuccess) {
                                    (void)hipGetLastError();
                                    return nullptr;
                                }
                                in_p = d2h_inner.data();
                            }
                            TzdbInnerRleHeader rh{};
                            std::memcpy(&rh, in_p, sizeof(rh));
                            const uint32_t vpadded = tzdb_align_up_u32(rh.num_runs * src_width, 4u);
                            const uint8_t *rv = in_p + sizeof(rh);
                            const uint32_t *rl = reinterpret_cast<const uint32_t *>(rv + vpadded);

                            uint32_t entry_count = 0u;
                            uint64_t row_sum = 0ULL;
                            for (uint32_t r = 0u; r < rh.num_runs; ++r) {
                                const uint32_t len = rl[r];
                                if (len == 0u) return nullptr;
                                row_sum += static_cast<uint64_t>(len);
                                entry_count += (len + 65534u) / 65535u;
                            }
                            if (row_sum != static_cast<uint64_t>(rc.row_count) ||
                                entry_count == 0u || entry_count > job.max_runs) {
                                return nullptr;
                            }
                            const uint32_t aux_off =
                                (8u + entry_count * static_cast<uint32_t>(eff_w) + 1u) & ~1u;
                            const uint32_t seg_bytes =
                                aux_off + entry_count * static_cast<uint32_t>(sizeof(uint16_t));
                            std::vector<uint8_t> tmp_seg(seg_bytes, 0u);
                            std::vector<uint32_t> tmp_pref;
                            tmp_pref.reserve(static_cast<size_t>(entry_count) + 1u);
                            tmp_pref.push_back(0u);
                            uint8_t *dst_vals = tmp_seg.data() + 8u;
                            uint16_t *dst_lens =
                                reinterpret_cast<uint16_t *>(tmp_seg.data() + aux_off);
                            uint32_t psum = 0u;
                            uint32_t out_e = 0u;
                            for (uint32_t r = 0u; r < rh.num_runs; ++r) {
                                const uint8_t *vp = rv + static_cast<size_t>(r) * src_width;
                                uint64_t raw_v = 0ULL;
                                for (uint8_t b = 0u; b < src_width; ++b) {
                                    raw_v |= static_cast<uint64_t>(vp[b])
                                             << (static_cast<uint32_t>(b) * 8u);
                                }
                                const uint64_t store_v =
                                    (eff_w < src_width)
                                        ? static_cast<uint64_t>(ExtendFixedRaw(
                                              raw_v, src_width, is_signed ? 1u : 0u))
                                        : raw_v;
                                uint32_t rem = rl[r];
                                while (rem > 0u) {
                                    const uint16_t step =
                                        static_cast<uint16_t>(std::min<uint32_t>(rem, 65535u));
                                    WriteUnalignedRawU(
                                        dst_vals + static_cast<size_t>(out_e) * eff_w, store_v,
                                        eff_w);
                                    dst_lens[out_e] = step;
                                    psum += static_cast<uint32_t>(step);
                                    tmp_pref.push_back(psum);
                                    ++out_e;
                                    rem -= static_cast<uint32_t>(step);
                                }
                            }
                            seg.payload_bytes = seg_bytes;
                            seg.aux_off = aux_off;
                            seg.entry_count = entry_count;
                            if (hipMemcpyAsync(col->d_payload + seg.payload_off, tmp_seg.data(),
                                               seg_bytes, hipMemcpyHostToDevice, slot.stream) !=
                                    hipSuccess ||
                                hipMemcpyAsync(col->d_rle_prefix + seg.rle_prefix_off,
                                               tmp_pref.data(), tmp_pref.size() * sizeof(uint32_t),
                                               hipMemcpyHostToDevice, slot.stream) != hipSuccess ||
                                hipStreamSynchronize(slot.stream) != hipSuccess) {
                                (void)hipGetLastError();
                                return nullptr;
                            }
                        }
                    }
                }

                // Release pinned slot back to producer.
                {
                    std::lock_guard<std::mutex> lk(rs.mu);
                    rs.need_h2d_wait[s] = release_wait_h2d;
                    rs.ready[s] = false;
                    rs.cv.notify_all();
                }
            }
        }

        // One single final error check + sync for all async fixed decode waves.
        if (sess_guard.sess != nullptr) {
            void *sptr = sess_guard.sess;
            sess_guard.sess = nullptr;
            if (any_async_fixed) {
                if (TzdbFixedAsyncCheckErrorAndEnd(sptr) != TQEX_CODEC_OK) return nullptr;
                pipe.ClearDirty();
            } else {
                TzdbFixedAsyncDestroy(sptr);
            }
        }
    }

    if (!dec_items.empty()) {
        // Compute per-segment MinMax on GPU ONLY for segments lacking exact ZoneMap bounds.
        if (!is_floating) {
            std::vector<DecItem> need_mm;
            need_mm.reserve(dec_items.size());
            for (const auto &it : dec_items) {
                if (!it.is_bp && col->h_segs[it.seg_idx].has_minmax == 0u) {
                    need_mm.push_back(it);
                }
            }
            if (!need_mm.empty()) {
                const uint32_t num_dec = static_cast<uint32_t>(need_mm.size());
                std::vector<TzdbDecodedSegMeta> h_meta(num_dec);
                for (uint32_t k = 0u; k < num_dec; ++k) {
                    const FixedCompSegDesc &seg = col->h_segs[need_mm[k].seg_idx];
                    h_meta[k].payload_off = seg.payload_off;
                    h_meta[k].valid_off = seg.valid_off;
                    h_meta[k].row_count = seg.row_count;
                    h_meta[k].valid_kind = seg.valid_kind;
                    h_meta[k]._pad[0] = 0u;
                    h_meta[k]._pad[1] = 0u;
                    h_meta[k]._pad[2] = 0u;
                }
                const size_t mm_bytes =
                    Align256(static_cast<size_t>(num_dec) * sizeof(TzdbDecodedSegMeta)) +
                    2u * Align256(static_cast<size_t>(num_dec) * sizeof(int64_t)) +
                    2u * Align256(static_cast<size_t>(num_dec) * sizeof(uint32_t));
                FixedTempTcrBuf d_mm_raw;
                uint8_t *d_mm_use = nullptr;
                size_t d_mm_cap = 0u;
                if (slot.device_staging != nullptr && mm_bytes <= slot.device_staging_bytes) {
                    d_mm_use = slot.device_staging;
                    d_mm_cap = slot.device_staging_bytes;
                } else {
                    if (!d_mm_raw.Alloc(mm_bytes, nullptr)) return nullptr;
                    d_mm_raw.sync_stream = slot.stream;
                    d_mm_use = d_mm_raw.ptr;
                    d_mm_cap = d_mm_raw.cap;
                }

                BumpAlloc mba(d_mm_use, d_mm_cap);
                auto *d_meta = mba.Alloc<TzdbDecodedSegMeta>(num_dec);
                auto *d_min_out = mba.Alloc<int64_t>(num_dec);
                auto *d_max_out = mba.Alloc<int64_t>(num_dec);
                auto *d_cnt_out = mba.Alloc<uint32_t>(num_dec);
                auto *d_hi64_out = mba.Alloc<uint32_t>(num_dec);
                if (!d_meta || !d_min_out || !d_max_out || !d_cnt_out || !d_hi64_out) {
                    return nullptr;
                }

                if (hipMemcpyAsync(d_meta, h_meta.data(),
                                   static_cast<size_t>(num_dec) * sizeof(TzdbDecodedSegMeta),
                                   hipMemcpyHostToDevice, slot.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
                const uint32_t grid = std::min<uint32_t>(num_dec, 4096u);
                ComputeTzdbDecodedSegMinMaxKernel<<<grid, 256, 0, slot.stream>>>(
                    d_meta, num_dec, col->d_payload, col->d_valid_bits, eff_w,
                    eff_signed ? 1u : 0u, d_min_out, d_max_out, d_cnt_out, d_hi64_out);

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
                    (void)hipGetLastError();
                    return nullptr;
                }
                d_mm_raw.sync_stream = nullptr;
                for (uint32_t k = 0u; k < num_dec; ++k) {
                    const uint32_t si = need_mm[k].seg_idx;
                    FixedCompSegDesc &seg = col->h_segs[si];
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
                    col->h_seg_min[si] = seg.min_val;
                    col->h_seg_max[si] = seg.max_val;
                }
            }
        }
    } else if (total_rle_reserved == 0u && total_bp_reserved == 0u) {
        if (hipMemsetAsync(col->d_payload, 0, alloc_payload, slot.stream) != hipSuccess) {
            (void)hipGetLastError();
            return nullptr;
        }
    }

    // Aggregate column-wide exact min/max bounds across all non-null segments.
    bool any_nonnull_seg = false;
    bool all_nonnull_have_minmax = !is_floating;
    int64_t gmin = std::numeric_limits<int64_t>::max();
    int64_t gmax = std::numeric_limits<int64_t>::min();
    for (const FixedCompSegDesc &seg : col->h_segs) {
        if (seg.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TQEX_VALID_ALL_NULL) {
            continue;
        }
        if (seg.has_minmax != 0u) {
            any_nonnull_seg = true;
            if (seg.min_val < gmin) gmin = seg.min_val;
            if (seg.max_val > gmax) gmax = seg.max_val;
        } else {
            if (seg.valid_kind != TQEX_VALID_BITMASK || is_floating ||
                (!eff_signed && eff_w == 8u)) {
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

    bool will_compact = false;
    uint8_t compact_w = 0u;
    if (!is_floating && !col->has_null && col->has_minmax && col->total_rows > 0ULL) {
        compact_w = FixedCompAutoNarrowWidth(*col);
        const size_t narrow_payload = std::max<size_t>(
            256u, Align256(static_cast<size_t>(col->total_rows) * static_cast<size_t>(compact_w)));
        if (!IsExactDenseFlatForFixedCol(*col, compact_w) &&
            col->vram_bytes * 100u >= narrow_payload * 80u) {
            will_compact = true;
        }
    }

    const size_t segs_h2d_bytes =
        static_cast<size_t>(col->num_segs) * sizeof(FixedCompSegDesc);
    const void *segs_src = col->h_segs.data();
    if (slot.pinned != nullptr && segs_h2d_bytes <= slot.bytes) {
        std::memcpy(slot.pinned, col->h_segs.data(), segs_h2d_bytes);
        segs_src = slot.pinned;
    }
    if (hipMemcpyAsync(col->d_segs, segs_src, segs_h2d_bytes, hipMemcpyHostToDevice,
                       slot.stream) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }

    // Compact wide/mixed non-null integer columns into exact narrowed dense flat segments when
    // compressed storage does not save >= 20% VRAM over the auto-narrowed width (1B/2B/4B/8B).
    // Preserves COL_FIXED_COMP layout and enables zero-copy lazy_flat aliasing (0x duplication).
    if (will_compact) {
        if (!CompactNarrowFixedCompInPlace(*col, compact_w, slot.stream, slot.pinned, slot.bytes)) {
            if (hipStreamSynchronize(slot.stream) != hipSuccess) {
                (void)hipGetLastError();
                return nullptr;
            }
        }
    } else if (hipStreamSynchronize(slot.stream) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }

    slot.Release();
    return col;
}

int StoreUploadTzdbFixedStream(ColKey key, const ::TzdbFixedDecodeChunkDesc *chunks,
                               uint32_t num_chunks, uint64_t total_rows, int32_t has_null,
                               int32_t col_type, TzdbFixedWaveReadFn wave_read_fn,
                               void *wave_ctx) {
    if (!chunks || num_chunks == 0u || total_rows == 0ULL || !wave_read_fn) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    auto col = BuildTzdbFixedCompColStreamImpl(chunks, num_chunks, total_rows, has_null, col_type,
                                               wave_read_fn, wave_ctx);
    if (!col) return -1;

    const uint64_t segs_delta = static_cast<uint64_t>(col->num_segs);
    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = COL_FIXED_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->fixed_comp = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry), segs_delta);
    flight.MarkSuccess();
    return 0;
}

int UnpackFixedCompTile(const GpuFixedCompCol &col, uint64_t tile_start, uint32_t tile_rows,
                        uint8_t dst_width, void *d_dst_data, uint8_t *d_dst_valid,
                        hipStream_t stream) {
    if (tile_rows == 0u) return 0;
    if (!d_dst_data || tile_start + static_cast<uint64_t>(tile_rows) > col.total_rows) return -1;
    if (dst_width != 1u && dst_width != 2u && dst_width != 4u && dst_width != 8u) return -1;
    if (col.num_segs == 0u || !col.d_segs) return -1;

    const uint64_t tile_end = tile_start + static_cast<uint64_t>(tile_rows);
    // Binary search overlapping segment range [seg_lo, seg_hi) on host in O(log num_segs).
    uint32_t lo = 0u, hi = col.num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (col.h_segs[mid].row_start + col.h_segs[mid].row_count <= tile_start) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    const uint32_t seg_lo = lo;
    hi = col.num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (col.h_segs[mid].row_start < tile_end) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    const uint32_t seg_hi = lo;
    if (seg_lo >= seg_hi) return -1;

    const uint32_t num_chunks = (tile_rows + 2047u) / 2048u;
    const uint32_t grid = std::min<uint32_t>(num_chunks, 65535u);
    if (dst_width == 1u) {
        UnpackFixedCompRangeKernel<int8_t><<<grid, 256, 0, stream>>>(
            col.d_segs, col.d_payload, col.d_valid_bits, col.d_rle_prefix, seg_lo, seg_hi,
            tile_start, tile_rows, static_cast<int8_t *>(d_dst_data), d_dst_valid);
    } else if (dst_width == 2u) {
        UnpackFixedCompRangeKernel<int16_t><<<grid, 256, 0, stream>>>(
            col.d_segs, col.d_payload, col.d_valid_bits, col.d_rle_prefix, seg_lo, seg_hi,
            tile_start, tile_rows, static_cast<int16_t *>(d_dst_data), d_dst_valid);
    } else if (dst_width == 4u) {
        UnpackFixedCompRangeKernel<int32_t><<<grid, 256, 0, stream>>>(
            col.d_segs, col.d_payload, col.d_valid_bits, col.d_rle_prefix, seg_lo, seg_hi,
            tile_start, tile_rows, static_cast<int32_t *>(d_dst_data), d_dst_valid);
    } else {
        UnpackFixedCompRangeKernel<int64_t><<<grid, 256, 0, stream>>>(
            col.d_segs, col.d_payload, col.d_valid_bits, col.d_rle_prefix, seg_lo, seg_hi,
            tile_start, tile_rows, static_cast<int64_t *>(d_dst_data), d_dst_valid);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

namespace {

struct FixedUnpackStreamPool {
    static constexpr uint32_t kNumSlots = 4u;
    std::mutex mu;
    uint32_t busy_mask = 0u;
    hipStream_t streams[kNumSlots] = {nullptr, nullptr, nullptr, nullptr};

    static FixedUnpackStreamPool &Instance() {
        static auto *inst = new FixedUnpackStreamPool();
        return *inst;
    }
};

struct FixedUnpackStreamLease {
    hipStream_t stream = nullptr;
    int slot_idx = -1;
    bool owned = false;

    bool Acquire(hipStream_t caller_stream) {
        if (caller_stream != nullptr) {
            stream = caller_stream;
            return true;
        }
        auto &pool = FixedUnpackStreamPool::Instance();
        int picked = -1;
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            for (uint32_t i = 0u; i < FixedUnpackStreamPool::kNumSlots; ++i) {
                if ((pool.busy_mask & (1u << i)) == 0u) {
                    pool.busy_mask |= (1u << i);
                    picked = static_cast<int>(i);
                    break;
                }
            }
        }
        if (picked >= 0) {
            if (pool.streams[picked] == nullptr) {
                if (hipStreamCreateWithFlags(&pool.streams[picked], hipStreamNonBlocking) !=
                    hipSuccess) {
                    (void)hipGetLastError();
                    std::lock_guard<std::mutex> lk(pool.mu);
                    pool.busy_mask &= ~(1u << static_cast<uint32_t>(picked));
                    return false;
                }
            }
            slot_idx = picked;
            stream = pool.streams[picked];
            return true;
        }
        if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) {
            (void)hipGetLastError();
            stream = nullptr;
            return false;
        }
        owned = true;
        return true;
    }

    void Release() {
        if (owned && stream) {
            (void)hipStreamDestroy(stream);
            owned = false;
        }
        if (slot_idx >= 0) {
            auto &pool = FixedUnpackStreamPool::Instance();
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.busy_mask &= ~(1u << static_cast<uint32_t>(slot_idx));
            slot_idx = -1;
        }
        stream = nullptr;
    }

    ~FixedUnpackStreamLease() { Release(); }
};

// Tiny host-only LRU cache of 64K-block ZoneMaps (~24 KiB host RAM per 100M-row column) so
// ephemeral unpacks of compressed columns never re-run ComputeFlatBlockMinMaxKernel.
struct FixedCompHostZmEntry {
    std::weak_ptr<GpuFixedCompCol> owner;
    int64_t min_val = 0LL;
    int64_t max_val = 0LL;
    std::vector<int64_t> h_blk_min;
    std::vector<int64_t> h_blk_max;
};

struct FixedCompHostZmCache {
    static constexpr size_t kMaxEntries = 256u;
    std::mutex mu;
    std::list<FixedCompHostZmEntry> lru;

    static FixedCompHostZmCache &Instance() {
        static auto *inst = new FixedCompHostZmCache();
        return *inst;
    }

    bool Lookup(const std::shared_ptr<GpuFixedCompCol> &owner_sp, uint32_t num_blocks,
                int64_t &min_out, int64_t &max_out, std::vector<int64_t> &h_min_out,
                std::vector<int64_t> &h_max_out) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lru.begin(); it != lru.end();) {
            auto sp = it->owner.lock();
            if (!sp) {
                it = lru.erase(it);
                continue;
            }
            if (sp.get() == owner_sp.get() && it->h_blk_min.size() == num_blocks &&
                it->h_blk_max.size() == num_blocks) {
                min_out = it->min_val;
                max_out = it->max_val;
                h_min_out = it->h_blk_min;
                h_max_out = it->h_blk_max;
                lru.splice(lru.end(), lru, it);
                return true;
            }
            ++it;
        }
        return false;
    }

    void Insert(const std::shared_ptr<GpuFixedCompCol> &owner_sp, int64_t min_val, int64_t max_val,
                const std::vector<int64_t> &h_min, const std::vector<int64_t> &h_max) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lru.begin(); it != lru.end();) {
            auto sp = it->owner.lock();
            if (!sp || sp.get() == owner_sp.get()) {
                it = lru.erase(it);
            } else {
                ++it;
            }
        }
        while (lru.size() >= kMaxEntries) {
            lru.pop_front();
        }
        FixedCompHostZmEntry e{};
        e.owner = owner_sp;
        e.min_val = min_val;
        e.max_val = max_val;
        e.h_blk_min = h_min;
        e.h_blk_max = h_max;
        lru.push_back(std::move(e));
    }
};

// Bounded, drainable LRU cache of unpacked flat views for compressed COL_FIXED_COMP columns.
// Keeps resident GpuColumnStore compressed while avoiding redundant unpacks across consecutive
// queries on the same column; drained BEFORE any TcrPool trim or Store eviction under pressure.
struct FixedCompMruFlatEntry {
    std::weak_ptr<GpuFixedCompCol> owner;
    std::shared_ptr<GpuFixedCol> flat;
    size_t vram_bytes = 0u;
    size_t data_cap_bytes = 0u;
    bool data_from_tcr = false;
};

struct FixedCompMruFlatCache {
    std::mutex mu;
    std::list<FixedCompMruFlatEntry> lru;
    size_t cached_bytes = 0u;

    static FixedCompMruFlatCache &Instance() {
        static auto *inst = new FixedCompMruFlatCache();
        return *inst;
    }

    static size_t CapacityBytes(int device_id, size_t held_bytes, size_t *free_out = nullptr,
                                size_t *reserve_out = nullptr) {
        const auto &profile = tqex_hw::GetGpuDeviceProfile(device_id);
        size_t free_b = 0u, total_b = 0u;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
            (void)hipGetLastError();
            free_b = static_cast<size_t>(profile.total_vram_bytes / 2ULL);
        }
        if (free_out) *free_out = free_b;
        if (reserve_out) *reserve_out = static_cast<size_t>(profile.ScratchReserveBytes());
        const uint64_t eff_free =
            static_cast<uint64_t>(free_b) + static_cast<uint64_t>(held_bytes);
        return static_cast<size_t>(profile.FixedCompMruCapBytes(eff_free));
    }

    std::shared_ptr<GpuFixedCol> Lookup(const std::shared_ptr<GpuFixedCompCol> &owner_sp) {
        std::vector<std::shared_ptr<GpuFixedCol>> expired_drops;
        std::shared_ptr<GpuFixedCol> hit;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end();) {
                auto sp = it->owner.lock();
                if (!sp) {
                    cached_bytes =
                        (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                    expired_drops.push_back(std::move(it->flat));
                    it = lru.erase(it);
                    continue;
                }
                if (sp.get() == owner_sp.get()) {
                    hit = it->flat;
                    lru.splice(lru.end(), lru, it);
                    break;
                }
                ++it;
            }
        }
        expired_drops.clear();
        return hit;
    }

    void PrepareRoomAndTrySteal(size_t data_bytes, size_t valid_bytes, void *&stolen_data_out,
                                size_t &stolen_cap_out) {
        stolen_data_out = nullptr;
        stolen_cap_out = 0u;
        size_t cur_cached = 0u;
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_cached = cached_bytes;
        }
        size_t free_b = 0u;
        size_t reserve_b = 0u;
        const size_t cap = CapacityBytes(0, cur_cached, &free_b, &reserve_b);
        const size_t incoming_bytes = data_bytes + valid_bytes;
        const size_t max_steal_cap = std::max<size_t>(cap, data_bytes * 2u);
        std::vector<std::shared_ptr<GpuFixedCol>> to_drop;
        auto try_steal_from = [&](FixedCompMruFlatEntry &ent) {
            if (stolen_data_out != nullptr || !ent.data_from_tcr || !ent.flat ||
                ent.flat->d_data == nullptr || ent.flat.use_count() != 1) {
                return;
            }
            if (ent.data_cap_bytes >= data_bytes && ent.data_cap_bytes <= max_steal_cap &&
                ent.data_cap_bytes + valid_bytes <= cap) {
                stolen_data_out = ent.flat->d_data;
                stolen_cap_out = ent.data_cap_bytes;
                ent.flat->d_data = nullptr;
            }
        };
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end();) {
                if (it->owner.expired()) {
                    cached_bytes =
                        (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                    try_steal_from(*it);
                    to_drop.push_back(std::move(it->flat));
                    it = lru.erase(it);
                } else {
                    ++it;
                }
            }
            if (incoming_bytes <= cap) {
                for (auto it = lru.begin();
                     it != lru.end() && cached_bytes + incoming_bytes > cap;) {
                    if (it->flat.use_count() == 1) {
                        cached_bytes =
                            (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                        try_steal_from(*it);
                        to_drop.push_back(std::move(it->flat));
                        it = lru.erase(it);
                    } else {
                        ++it;
                    }
                }
            } else {
                // Ephemeral unpack (> cap): only reclaim idle MRU entries when physical free VRAM
                // is genuinely below `incoming_bytes + reserve_b`, and only for the actual deficit.
                const uint64_t need_free =
                    static_cast<uint64_t>(incoming_bytes) + static_cast<uint64_t>(reserve_b);
                if (static_cast<uint64_t>(free_b) < need_free) {
                    const uint64_t deficit = need_free - static_cast<uint64_t>(free_b);
                    uint64_t reclaimed = 0ULL;
                    for (auto it = lru.begin(); it != lru.end() && reclaimed < deficit;) {
                        if (it->flat.use_count() == 1) {
                            reclaimed += static_cast<uint64_t>(it->vram_bytes);
                            cached_bytes = (it->vram_bytes <= cached_bytes)
                                               ? (cached_bytes - it->vram_bytes)
                                               : 0u;
                            to_drop.push_back(std::move(it->flat));
                            it = lru.erase(it);
                        } else {
                            ++it;
                        }
                    }
                }
            }
        }
        // Release slabs strictly outside mu so TcrPool can immediately recycle them.
        to_drop.clear();
    }

    std::shared_ptr<GpuFixedCol> InsertOrReuse(const std::shared_ptr<GpuFixedCompCol> &owner_sp,
                                               std::shared_ptr<GpuFixedCol> flat_sp,
                                               size_t data_cap_bytes, size_t valid_bytes,
                                               bool data_from_tcr) {
        const size_t flat_bytes = data_cap_bytes + valid_bytes;
        if (!owner_sp || !flat_sp) return flat_sp;
        size_t cur_cached = 0u;
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_cached = cached_bytes;
        }
        size_t free_b = 0u;
        size_t reserve_b = 0u;
        size_t cap = CapacityBytes(0, cur_cached + flat_bytes, &free_b, &reserve_b);
        const size_t tight_floor = std::min<size_t>(512ULL << 20, reserve_b / 2u);
        if (free_b < tight_floor) {
            cap = std::min<size_t>(cap, free_b / 2u);
        }
        if (flat_bytes > cap) return flat_sp;
        std::vector<std::shared_ptr<GpuFixedCol>> to_drop;
        std::shared_ptr<GpuFixedCol> result = flat_sp;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end();) {
                auto sp = it->owner.lock();
                if (!sp) {
                    cached_bytes =
                        (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                    to_drop.push_back(std::move(it->flat));
                    it = lru.erase(it);
                    continue;
                }
                if (sp.get() == owner_sp.get()) {
                    result = it->flat;
                    lru.splice(lru.end(), lru, it);
                    to_drop.push_back(std::move(flat_sp));
                    break;
                }
                ++it;
            }
            if (result.get() == flat_sp.get()) {
                for (auto it = lru.begin();
                     it != lru.end() && cached_bytes + flat_bytes > cap;) {
                    if (it->flat.use_count() == 1) {
                        cached_bytes =
                            (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                        to_drop.push_back(std::move(it->flat));
                        it = lru.erase(it);
                    } else {
                        ++it;
                    }
                }
                if (cached_bytes + flat_bytes <= cap) {
                    lru.push_back(FixedCompMruFlatEntry{owner_sp, flat_sp, flat_bytes,
                                                        data_cap_bytes, data_from_tcr});
                    cached_bytes += flat_bytes;
                }
            }
        }
        to_drop.clear();
        return result;
    }

    void DrainUnpinned() {
        std::vector<std::shared_ptr<GpuFixedCol>> to_drop;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end();) {
                if (it->owner.expired() || it->flat.use_count() == 1) {
                    cached_bytes =
                        (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                    to_drop.push_back(std::move(it->flat));
                    it = lru.erase(it);
                } else {
                    ++it;
                }
            }
        }
        to_drop.clear();
    }
};

} // namespace

void DrainFixedCompMruFlatCache() {
    FixedCompMruFlatCache::Instance().DrainUnpinned();
}

std::shared_ptr<GpuFixedCol> LookupFixedCompMruFlat(
    const std::shared_ptr<GpuFixedCompCol> &owner_sp) {
    if (!owner_sp) return nullptr;
    return FixedCompMruFlatCache::Instance().Lookup(owner_sp);
}

std::shared_ptr<GpuFixedCol> EnsureFixedCompFlat(const ColKey &key,
                                                 const std::shared_ptr<GpuColEntry> &entry,
                                                 hipStream_t stream) {
    if (!entry) return nullptr;
    if (entry->layout == COL_FIXED && entry->fixed) return entry->fixed;
    if (entry->layout != COL_FIXED_COMP || !entry->fixed_comp) return nullptr;

    auto existing = Store().GetLazyFlat(entry);
    if (existing) return WrapAliasedFlatPin(entry->fixed_comp, existing);

    if (!EnsureDevice0()) return nullptr;
    const GpuFixedCompCol &fc = *entry->fixed_comp;
    if (fc.total_rows == 0ULL) return nullptr;

    const uint8_t dst_w = FixedCompAutoNarrowWidth(fc);
    const uint32_t num_blocks = static_cast<uint32_t>((fc.total_rows + 65535ULL) / 65536ULL);
    const size_t data_bytes = static_cast<size_t>(fc.total_rows) * dst_w;
    const size_t valid_bytes = fc.has_null ? static_cast<size_t>(fc.total_rows) : 0u;
    const size_t zm_bytes = static_cast<size_t>(num_blocks) * sizeof(int64_t);
    const bool alias_payload = IsExactDenseFlatForFixedCol(fc, dst_w);
    // Keep genuinely compressed columns (>= 20% VRAM savings) compressed in Store(); materialize
    // flat views on demand via the bounded TcrPool-backed MRU flat scratch cache instead of
    // permanently attaching lazy_flat or promoting back to dense flat.
    // Never evict warm resident store columns solely to cache a derived lazy flat view: if
    // Store().used_bytes + flat_bytes > Store().Budget(), route to MRU/ephemeral scratch.
    bool use_mru_scratch =
        (!alias_payload && data_bytes > 0u && fc.vram_bytes * 100u < data_bytes * 80u);
    const size_t flat_bytes = alias_payload ? 0u : (data_bytes + valid_bytes);
    if (!alias_payload && !use_mru_scratch) {
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        const size_t limit = Store().Budget();
        const bool fits_budget =
            (flat_bytes <= limit / 3u && entry->vram_bytes + flat_bytes <= limit &&
             flat_bytes <= limit && Store().used_bytes <= limit - flat_bytes);
        const bool fits_pin =
            (!entry->pinned || Store().PinnedBytesLocked() + flat_bytes <= Store().PinBudgetLocked());
        if (!fits_budget || !fits_pin) {
            use_mru_scratch = true;
        }
    }

    void *stolen_mru_data = nullptr;
    size_t stolen_mru_cap = 0u;
    if (use_mru_scratch) {
        if (auto mru_hit = FixedCompMruFlatCache::Instance().Lookup(entry->fixed_comp)) {
            return mru_hit;
        }
        FixedCompMruFlatCache::Instance().PrepareRoomAndTrySteal(
            data_bytes, valid_bytes, stolen_mru_data, stolen_mru_cap);
    }

    void *alloc_data = nullptr;
    uint8_t *alloc_valid = nullptr;
    size_t alloc_data_cap = data_bytes;
    bool data_from_tcr = false;
    bool valid_from_tcr = false;
    if (!alias_payload) {
        if (use_mru_scratch) {
            if (stolen_mru_data != nullptr) {
                alloc_data = stolen_mru_data;
                alloc_data_cap = stolen_mru_cap;
                data_from_tcr = true;
            } else {
                data_from_tcr = TryAllocViaOptionalTcrPool(&alloc_data, data_bytes);
                if (!data_from_tcr &&
                    !StoreAllocWithEvict(&alloc_data, data_bytes, /*protect=*/entry.get())) {
                    return nullptr;
                }
            }
            if (fc.has_null) {
                void *vp = nullptr;
                valid_from_tcr = TryAllocViaOptionalTcrPool(&vp, valid_bytes);
                if (!valid_from_tcr &&
                    !StoreAllocWithEvict(&vp, valid_bytes, /*protect=*/entry.get())) {
                    if (data_from_tcr) FreeViaOptionalTcrPool(alloc_data);
                    else (void)hipFree(alloc_data);
                    return nullptr;
                }
                alloc_valid = static_cast<uint8_t *>(vp);
            }
        } else {
            if (!StoreAllocWithEvict(&alloc_data, data_bytes, /*protect=*/entry.get())) {
                return nullptr;
            }
            if (fc.has_null &&
                !StoreAllocWithEvict(&alloc_valid, valid_bytes, /*protect=*/entry.get())) {
                (void)hipFree(alloc_data);
                return nullptr;
            }
        }
    }

    std::shared_ptr<GpuFixedCol> flat;
    if (alias_payload) {
        flat = std::shared_ptr<GpuFixedCol>(
            new GpuFixedCol(),
            [](GpuFixedCol *p) {
                if (!p) return;
                p->d_data = nullptr; // Non-owning alias of parent GpuFixedCompCol::d_payload.
                delete p;
            });
        flat->d_data = fc.d_payload;
    } else if (data_from_tcr || valid_from_tcr) {
        flat = std::shared_ptr<GpuFixedCol>(
            new GpuFixedCol(),
            [data_from_tcr, valid_from_tcr](GpuFixedCol *p) {
                if (!p) return;
                if (p->d_data && data_from_tcr) {
                    FreeViaOptionalTcrPool(p->d_data);
                    p->d_data = nullptr;
                }
                if (p->d_valid && valid_from_tcr) {
                    FreeViaOptionalTcrPool(p->d_valid);
                    p->d_valid = nullptr;
                }
                delete p;
            });
        flat->d_data = alloc_data;
        flat->d_valid = alloc_valid;
    } else {
        flat = std::make_shared<GpuFixedCol>();
        flat->d_data = alloc_data;
        flat->d_valid = alloc_valid;
    }
    flat->rows = fc.total_rows;
    flat->width = dst_w;
    flat->has_null = fc.has_null;
    flat->num_blocks = num_blocks;
    flat->vram_bytes = flat_bytes;

    // Determine whether host 64K-block ZoneMaps can be populated without any GPU reduction.
    bool all_all_null = true;
    bool segs_fine_enough = true;
    for (uint32_t s = 0u; s < fc.num_segs; ++s) {
        if (fc.h_segs[s].encoding != TQEX_FIXED_SEG_CONST_ALL_NULL &&
            fc.h_segs[s].valid_kind != TQEX_VALID_ALL_NULL) {
            all_all_null = false;
            if (fc.h_segs[s].row_count > 65536u &&
                fc.h_segs[s].encoding != TQEX_FIXED_SEG_CONST_VAL) {
                segs_fine_enough = false;
            }
        }
    }

    bool zm_ready = false;
    if (all_all_null || (fc.has_minmax && segs_fine_enough)) {
        flat->min_val = fc.has_minmax ? fc.min_val : 0LL;
        flat->max_val = fc.has_minmax ? fc.max_val : 0LL;
        flat->h_blk_min.assign(num_blocks, std::numeric_limits<int64_t>::max());
        flat->h_blk_max.assign(num_blocks, std::numeric_limits<int64_t>::min());
        uint32_t seg_cursor = 0u;
        for (uint32_t b = 0u; b < num_blocks; ++b) {
            const uint64_t b0 = static_cast<uint64_t>(b) * 65536ULL;
            const uint64_t b1 = std::min<uint64_t>(fc.total_rows, b0 + 65536ULL);
            while (seg_cursor < fc.num_segs &&
                   fc.h_segs[seg_cursor].row_start + fc.h_segs[seg_cursor].row_count <= b0) {
                ++seg_cursor;
            }
            int64_t mn = std::numeric_limits<int64_t>::max();
            int64_t mx = std::numeric_limits<int64_t>::min();
            for (uint32_t s = seg_cursor; s < fc.num_segs && fc.h_segs[s].row_start < b1; ++s) {
                if (fc.h_segs[s].has_minmax != 0u) {
                    if (fc.h_segs[s].min_val < mn) mn = fc.h_segs[s].min_val;
                    if (fc.h_segs[s].max_val > mx) mx = fc.h_segs[s].max_val;
                }
            }
            flat->h_blk_min[b] = mn;
            flat->h_blk_max[b] = mx;
        }
        zm_ready = true;
    } else if (FixedCompHostZmCache::Instance().Lookup(entry->fixed_comp, num_blocks, flat->min_val,
                                                       flat->max_val, flat->h_blk_min,
                                                       flat->h_blk_max)) {
        zm_ready = true;
    }

    const bool need_gpu_work = (!alias_payload) || (!zm_ready);
    FixedUnpackStreamLease stream_lease;
    if (need_gpu_work) {
        if (!stream_lease.Acquire(stream)) return nullptr;
        hipStream_t eff_stream = stream_lease.stream;

        // Pure-GPU warp-unpack in VRAM (bypassed completely when aliasing contiguous d_payload!).
        if (!alias_payload) {
            constexpr uint64_t kMaxChunkRows = 1ULL << 30;
            for (uint64_t off = 0ULL; off < fc.total_rows; off += kMaxChunkRows) {
                const uint32_t take =
                    static_cast<uint32_t>(std::min<uint64_t>(kMaxChunkRows, fc.total_rows - off));
                void *dst_ptr =
                    static_cast<uint8_t *>(flat->d_data) + static_cast<size_t>(off) * dst_w;
                uint8_t *val_ptr = flat->d_valid ? (flat->d_valid + off) : nullptr;
                if (UnpackFixedCompTile(fc, off, take, dst_w, dst_ptr, val_ptr, eff_stream) != 0) {
                    return nullptr;
                }
            }
        }

        if (!zm_ready) {
            const size_t tmp_zm_total = Align256(zm_bytes) * 2u;
            void *d_tmp_zm = nullptr;
            bool zm_from_tcr = TryAllocViaOptionalTcrPool(&d_tmp_zm, tmp_zm_total);
            if (!zm_from_tcr &&
                !StoreAllocWithEvict(&d_tmp_zm, tmp_zm_total, /*protect=*/entry.get())) {
                return nullptr;
            }
            struct TmpZmGuard {
                void *ptr = nullptr;
                bool from_tcr = false;
                hipStream_t sync_s = nullptr;
                ~TmpZmGuard() {
                    if (ptr) {
                        if (sync_s) (void)hipStreamSynchronize(sync_s);
                        if (from_tcr) FreeViaOptionalTcrPool(ptr);
                        else (void)hipFree(ptr);
                        ptr = nullptr;
                    }
                }
            } zm_guard{d_tmp_zm, zm_from_tcr, eff_stream};

            auto *d_zm_min = static_cast<int64_t *>(d_tmp_zm);
            auto *d_zm_max = reinterpret_cast<int64_t *>(
                static_cast<uint8_t *>(d_tmp_zm) + Align256(zm_bytes));

            const uint32_t zgrid = std::min<uint32_t>(num_blocks, 4096u);
            if (dst_w == 1u) {
                ComputeFlatBlockMinMaxKernel<int8_t><<<zgrid, 256, 0, eff_stream>>>(
                    static_cast<const int8_t *>(flat->d_data), flat->d_valid, fc.total_rows,
                    num_blocks, d_zm_min, d_zm_max);
            } else if (dst_w == 2u) {
                ComputeFlatBlockMinMaxKernel<int16_t><<<zgrid, 256, 0, eff_stream>>>(
                    static_cast<const int16_t *>(flat->d_data), flat->d_valid, fc.total_rows,
                    num_blocks, d_zm_min, d_zm_max);
            } else if (dst_w == 4u) {
                ComputeFlatBlockMinMaxKernel<int32_t><<<zgrid, 256, 0, eff_stream>>>(
                    static_cast<const int32_t *>(flat->d_data), flat->d_valid, fc.total_rows,
                    num_blocks, d_zm_min, d_zm_max);
            } else {
                ComputeFlatBlockMinMaxKernel<int64_t><<<zgrid, 256, 0, eff_stream>>>(
                    static_cast<const int64_t *>(flat->d_data), flat->d_valid, fc.total_rows,
                    num_blocks, d_zm_min, d_zm_max);
            }
            flat->h_blk_min.resize(num_blocks);
            flat->h_blk_max.resize(num_blocks);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(flat->h_blk_min.data(), d_zm_min, zm_bytes, hipMemcpyDeviceToHost,
                               eff_stream) != hipSuccess ||
                hipMemcpyAsync(flat->h_blk_max.data(), d_zm_max, zm_bytes, hipMemcpyDeviceToHost,
                               eff_stream) != hipSuccess ||
                hipStreamSynchronize(eff_stream) != hipSuccess) {
                return nullptr;
            }
            zm_guard.sync_s = nullptr;
            int64_t gmin = std::numeric_limits<int64_t>::max();
            int64_t gmax = std::numeric_limits<int64_t>::min();
            for (uint32_t b = 0u; b < num_blocks; ++b) {
                if (flat->h_blk_min[b] <= flat->h_blk_max[b]) {
                    if (flat->h_blk_min[b] < gmin) gmin = flat->h_blk_min[b];
                    if (flat->h_blk_max[b] > gmax) gmax = flat->h_blk_max[b];
                }
            }
            if (gmin <= gmax) {
                flat->min_val = gmin;
                flat->max_val = gmax;
            } else {
                flat->min_val = 0LL;
                flat->max_val = 0LL;
            }
            FixedCompHostZmCache::Instance().Insert(entry->fixed_comp, flat->min_val, flat->max_val,
                                                    flat->h_blk_min, flat->h_blk_max);
        } else if (!alias_payload) {
            if (hipStreamSynchronize(eff_stream) != hipSuccess) {
                (void)hipGetLastError();
                return nullptr;
            }
        }
    }

    if (use_mru_scratch) {
        if (Store().Find(key) == entry) {
            return FixedCompMruFlatCache::Instance().InsertOrReuse(
                entry->fixed_comp, std::move(flat), alloc_data_cap, valid_bytes, data_from_tcr);
        }
        return flat;
    }

    // When a large non-null uncompressed-sized column (>= 32 MiB and >= 80% of flat size)
    // materializes a flat copy, replace the store entry with a single unified narrowed
    // COL_FIXED_COMP + zero-copy aliased lazy_flat ONLY if doing so evicts zero warm columns.
    bool can_promote_without_evict = false;
    const size_t alloc_segs_est =
        Align256(static_cast<size_t>(fc.num_segs) * sizeof(FixedCompSegDesc));
    if (!alias_payload && !fc.has_null && fc.has_minmax && fc.num_segs > 0u &&
        fc.vram_bytes >= (32ULL << 20) && fc.vram_bytes * 100u >= flat_bytes * 80u) {
        const size_t promoted_vram = data_bytes + alloc_segs_est;
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        const size_t limit = Store().Budget();
        const size_t base_used =
            (Store().used_bytes >= entry->vram_bytes) ? (Store().used_bytes - entry->vram_bytes) : 0u;
        can_promote_without_evict =
            (flat_bytes <= limit / 3u && promoted_vram <= limit && base_used <= limit - promoted_vram);
    }
    if (can_promote_without_evict && Store().Find(key) == entry) {
        const size_t alloc_segs = alloc_segs_est;
        auto promoted_comp = std::make_shared<GpuFixedCompCol>();
        if (StoreAllocWithEvict(&promoted_comp->d_segs, alloc_segs, /*protect=*/entry.get())) {
            promoted_comp->total_rows = fc.total_rows;
            promoted_comp->src_width = dst_w;
            promoted_comp->is_signed = true;
            promoted_comp->has_null = false;
            promoted_comp->has_minmax = true;
            promoted_comp->min_val = flat->min_val;
            promoted_comp->max_val = flat->max_val;
            promoted_comp->rle_row_fraction = 0.0f;
            promoted_comp->bp_supported_checked = true;
            promoted_comp->bp_supported = true;
            promoted_comp->has_delta_for = false;
            promoted_comp->num_segs = fc.num_segs;
            promoted_comp->h_segs = fc.h_segs;
            promoted_comp->h_seg_min = fc.h_seg_min;
            promoted_comp->h_seg_max = fc.h_seg_max;
            for (uint32_t s = 0u; s < promoted_comp->num_segs; ++s) {
                FixedCompSegDesc &seg = promoted_comp->h_segs[s];
                seg.encoding = TQEX_FIXED_SEG_UNCOMPRESSED;
                seg.src_width = dst_w;
                seg.is_signed = 1u;
                seg.seg_has_null = 0u;
                seg.valid_kind = TQEX_VALID_ALL_VALID;
                seg.payload_off = seg.row_start * static_cast<uint64_t>(dst_w);
                seg.payload_bytes = static_cast<uint32_t>(
                    static_cast<uint64_t>(seg.row_count) * static_cast<uint64_t>(dst_w));
                seg.aux_off = 0u;
                seg.entry_count = 0u;
                seg.rle_prefix_off = 0u;
                seg.valid_off = 0ULL;
                seg.valid_bytes = 0u;
            }
            hipStream_t pstream = stream_lease.stream;
            if (!pstream && !stream_lease.Acquire(stream)) {
                (void)hipGetLastError();
            } else {
                pstream = stream_lease.stream;
                if (hipMemcpyAsync(promoted_comp->d_segs, promoted_comp->h_segs.data(),
                                   static_cast<size_t>(promoted_comp->num_segs) *
                                       sizeof(FixedCompSegDesc),
                                   hipMemcpyHostToDevice, pstream) == hipSuccess &&
                    hipStreamSynchronize(pstream) == hipSuccess) {
                    promoted_comp->d_payload = static_cast<uint8_t *>(flat->d_data);
                    promoted_comp->payload_bytes = data_bytes;
                    promoted_comp->vram_bytes = data_bytes + alloc_segs;

                    auto aliased = std::shared_ptr<GpuFixedCol>(
                        new GpuFixedCol(),
                        [](GpuFixedCol *p) {
                            if (!p) return;
                            p->d_data = nullptr; // Owned by parent GpuFixedCompCol::d_payload.
                            delete p;
                        });
                    aliased->rows = flat->rows;
                    aliased->width = flat->width;
                    aliased->has_null = false;
                    aliased->min_val = flat->min_val;
                    aliased->max_val = flat->max_val;
                    aliased->d_data = promoted_comp->d_payload;
                    aliased->d_valid = nullptr;
                    aliased->num_blocks = flat->num_blocks;
                    aliased->h_blk_min = std::move(flat->h_blk_min);
                    aliased->h_blk_max = std::move(flat->h_blk_max);
                    aliased->vram_bytes = 0u;

                    flat->d_data = nullptr;

                    promoted_comp->lazy_flat = aliased;
                    auto promoted_entry = std::make_shared<GpuColEntry>();
                    promoted_entry->layout = COL_FIXED_COMP;
                    promoted_entry->vram_bytes = promoted_comp->vram_bytes;
                    promoted_entry->fixed_comp = promoted_comp;
                    (void)Store().TryReplaceWithoutEvict(key, entry, std::move(promoted_entry));
                    return WrapAliasedFlatPin(promoted_comp, aliased);
                }
                (void)hipGetLastError();
            }
        }
    }

    // Publish orphan-free (returns ephemerally without leak if evicted or > Budget()/3).
    auto attached = Store().AttachLazyFlat(key, entry, std::move(flat));
    return alias_payload ? WrapAliasedFlatPin(entry->fixed_comp, attached) : attached;
}

int FixedCompReduce(const std::shared_ptr<GpuColEntry> &e0,
                    const std::shared_ptr<GpuColEntry> &e1,
                    int32_t op_kind, int32_t pred_op, int64_t cmp_val,
                    FixedReduceResult *out) {
    if (!out || !e0) return -1;
    std::memset(out, 0, sizeof(*out));
    out->min_i32 = INT32_MAX;
    out->max_i32 = INT32_MIN;

    if (op_kind == RES_OP_REDUCE_2COL) {
        if (!e1) return -1;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u);
        if (!sc) return -1;

        auto reduce_one = [&](const std::shared_ptr<GpuColEntry> &e, Reduce1ColOut &r) -> int {
            if (e->layout == COL_FIXED_COMP && e->fixed_comp) {
                return RunFixedCompReduceSingleLocked(*e->fixed_comp, RES_OP_REDUCE_1COL, 0, 0, sc,
                                                      r);
            }
            if (e->layout == COL_FIXED && e->fixed) {
                const auto &fc = *e->fixed;
                if (!sc.Ensure(4096u)) return -1;
                hipStream_t stream = sc.stream();
                int64_t *d_out = reinterpret_cast<int64_t *>(sc.d_base());
                if (hipMemsetAsync(d_out, 0, 3u * sizeof(int64_t), stream) != hipSuccess) return -1;
                FlatReduce1ColExact128Kernel<<<512, 256, 0, stream>>>(
                    fc.d_data, fc.width, fc.d_valid, fc.rows, d_out);
                int64_t *h_out = reinterpret_cast<int64_t *>(sc.h_meta());
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_out, d_out, 3u * sizeof(int64_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                r.hi = h_out[0];
                r.lo = h_out[1];
                Normalize128(r.hi, r.lo);
                r.count = h_out[2];
                return 0;
            }
            return 1;
        };

        Reduce1ColOut r0{}, r1{};
        int rc = reduce_one(e0, r0);
        if (rc != 0) return rc;
        rc = reduce_one(e1, r1);
        if (rc != 0) return rc;

        out->sum0_hi = r0.hi;
        out->sum0_lo = r0.lo;
        out->count0 = r0.count;
        out->sum1_hi = r1.hi;
        out->sum1 = r1.lo;
        out->count1 = r1.count;
        return 0;
    }

    if (e0->layout != COL_FIXED_COMP || !e0->fixed_comp) return 1;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u);
    if (!sc) return -1;
    Reduce1ColOut r0{};
    const int rc = RunFixedCompReduceSingleLocked(*e0->fixed_comp, op_kind, pred_op, cmp_val, sc, r0);
    if (rc != 0) return rc;
    if (op_kind == RES_OP_FILTER_COUNT) {
        out->sum0_lo = r0.count;
        out->count0 = r0.count;
    } else if (op_kind == RES_OP_REDUCE_1COL) {
        out->sum0_hi = r0.hi;
        out->sum0_lo = r0.lo;
        out->count0 = r0.count;
    } else if (op_kind == RES_OP_MINMAX) {
        out->count0 = r0.count;
        if (r0.count > 0LL) {
            out->min_i32 = r0.min_i32;
            out->max_i32 = r0.max_i32;
        }
    } else {
        return -1;
    }
    return 0;
}

int FixedCompDistinctI64(const std::shared_ptr<GpuColEntry> &entry, uint64_t *distinct_out) {
    if (!distinct_out || !entry) return -1;
    if (entry->layout != COL_FIXED_COMP || !entry->fixed_comp) return 1;
    const GpuFixedCompCol &c = *entry->fixed_comp;
    if (c.total_rows == 0ULL) {
        *distinct_out = 0ULL;
        return 0;
    }

    std::vector<ReduceWorkItem> rle_items;
    std::vector<ReduceWorkItem> uncomp_items;
    std::vector<uint32_t> bp_segs;
    std::vector<uint32_t> bp_prefix;
    uint32_t total_bp_groups = 0u;
    uint64_t item_upper_bound = 0ULL;

    for (uint32_t s = 0u; s < c.num_segs; ++s) {
        const FixedCompSegDesc &seg = c.h_segs[s];
        if (seg.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TQEX_VALID_ALL_NULL) {
            continue;
        }
        if (seg.encoding == TQEX_FIXED_SEG_CONST_VAL) {
            uncomp_items.push_back({s, 0u, seg.row_count});
            item_upper_bound += 1ULL;
        } else if (seg.encoding == TQEX_FIXED_SEG_RLE) {
            constexpr uint32_t kRleChunk = 4096u;
            for (uint32_t off = 0u; off < seg.entry_count; off += kRleChunk) {
                rle_items.push_back(
                    {s, off, std::min<uint32_t>(seg.entry_count, off + kRleChunk)});
            }
            item_upper_bound += seg.entry_count;
        } else if (seg.encoding == TQEX_FIXED_SEG_BITPACKING) {
            bp_segs.push_back(s);
            bp_prefix.push_back(total_bp_groups);
            total_bp_groups += seg.entry_count;
            item_upper_bound += seg.row_count;
        } else {
            constexpr uint32_t kRowChunk = 65536u;
            for (uint32_t off = 0u; off < seg.row_count; off += kRowChunk) {
                uncomp_items.push_back(
                    {s, off, std::min<uint32_t>(seg.row_count, off + kRowChunk)});
            }
            item_upper_bound += seg.row_count;
        }
    }

    if (rle_items.empty() && bp_segs.empty() && uncomp_items.empty()) {
        *distinct_out = 0ULL;
        return 0;
    }

    const uint64_t udiff = (c.has_minmax && c.max_val >= c.min_val)
                               ? (static_cast<uint64_t>(c.max_val) -
                                  static_cast<uint64_t>(c.min_val))
                               : UINT64_MAX;
    const bool use_bitset = (udiff < (1ULL << 25)); // <= 32M span => <= 4 MiB bitset (zero retries!)
    const uint32_t nw = use_bitset ? static_cast<uint32_t>(((udiff + 1ULL) + 31ULL) / 32ULL) : 0u;

    uint32_t cap = 4096u;
    if (!use_bitset) {
        const uint32_t max_init_cap =
            (c.src_width == 1u) ? 4096u : ((c.src_width == 2u) ? (1u << 17) : (1u << 25));
        const uint64_t goal = std::min<uint64_t>(item_upper_bound * 2ULL,
                                                 static_cast<uint64_t>(max_init_cap));
        while (static_cast<uint64_t>(cap) < goal && cap < max_init_cap) cap <<= 1u;
    }

    const size_t work_bytes = Align256(rle_items.size() * sizeof(ReduceWorkItem)) +
                              Align256(uncomp_items.size() * sizeof(ReduceWorkItem)) +
                              2u * Align256(bp_segs.size() * sizeof(uint32_t));

    const size_t init_state_bytes =
        use_bitset ? Align256(static_cast<size_t>(nw) * sizeof(uint32_t))
                   : Align256(static_cast<size_t>(cap) * sizeof(uint64_t));
    const auto dist_lane =
        (use_bitset && (work_bytes + init_state_bytes + 4096u <= tqex_arena_pool::kFastSlotMaxResidentBytes))
            ? tqex_arena_pool::ExecLane::FAST
            : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(dist_lane, 0u);
    if (!sc) return 1;

    // Fast Path P0: L2-Resident 16-Way Radix-Partitioned Distinct for high-cardinality RLE columns.
    // Replaces DRAM-bound random probes into a 256-512 MiB table with sequential scatter + 16
    // L2-resident (8-16 MiB) per-partition hash probes; transparently falls back on retry/budget.
    if (!use_bitset && !rle_items.empty() && bp_segs.empty() && uncomp_items.empty() &&
        item_upper_bound >= 4000000ULL && item_upper_bound <= 48000000ULL) {
        const size_t l2_bytes = GetDeviceL2BytesFixedComp();
        const uint32_t max_l2_cap = (l2_bytes >= (32ULL << 20)) ? (1u << 21) : (1u << 20);
        const uint64_t est_per_part = (item_upper_bound + kDistParts - 1ULL) / kDistParts;
        uint32_t ht_cap = 65536u;
        while (static_cast<uint64_t>(ht_cap) < est_per_part * 2ULL && ht_cap < max_l2_cap) {
            ht_cap <<= 1u;
        }
        const size_t part_need =
            Align256(rle_items.size() * sizeof(ReduceWorkItem)) +
            Align256(static_cast<size_t>(item_upper_bound) * sizeof(uint64_t)) +
            Align256(static_cast<size_t>(ht_cap) * sizeof(uint64_t)) +
            2u * Align256(static_cast<size_t>(kDistParts) * kDistPartBlks * sizeof(uint32_t)) +
            8192u;
        if (sc.Ensure(part_need)) {
            hipStream_t stream = sc.stream();
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            ReduceWorkItem *d_rle_items = ba.Alloc<ReduceWorkItem>(rle_items.size());
            uint64_t *d_part_vals = ba.Alloc<uint64_t>(static_cast<size_t>(item_upper_bound));
            uint64_t *d_ht = ba.Alloc<uint64_t>(ht_cap);
            uint32_t *d_blk_hist = ba.Alloc<uint32_t>(kDistParts * kDistPartBlks);
            uint32_t *d_blk_off = ba.Alloc<uint32_t>(kDistParts * kDistPartBlks);
            uint32_t *d_part_off = ba.Alloc<uint32_t>(kDistParts + 1u);
            uint64_t *d_cnt = ba.Alloc<uint64_t>(2u);
            uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
            if (d_rle_items && d_part_vals && d_ht && d_blk_hist && d_blk_off && d_part_off &&
                d_cnt && d_retry) {
                const size_t rle_bytes = rle_items.size() * sizeof(ReduceWorkItem);
                const void *rle_src = rle_items.data();
                uint8_t *hm_ptr = sc.h_meta();
                const size_t hm_cap = sc.h_meta_cap();
                if (hm_ptr && hm_cap >= 128u && rle_bytes <= hm_cap - 128u) {
                    std::memcpy(hm_ptr + 128u, rle_items.data(), rle_bytes);
                    rle_src = hm_ptr + 128u;
                }
                if (hipMemcpyAsync(d_rle_items, rle_src, rle_bytes, hipMemcpyHostToDevice,
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_cnt, 0, 2u * sizeof(uint64_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                const uint32_t nrle = static_cast<uint32_t>(rle_items.size());
                FixedCompDistinctPartHistRleKernel<<<kDistPartBlks, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items, nrle,
                    d_blk_hist, d_cnt);
                FixedCompDistinctPartScanKernel<<<1, 256, 0, stream>>>(d_blk_hist, d_blk_off,
                                                                       d_part_off);
                FixedCompDistinctPartScatterRleKernel<<<kDistPartBlks, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items, nrle,
                    d_blk_off, d_part_vals);

                const uint32_t pgrid = std::max<uint32_t>(256u, GetGpuCuCountFixedComp() * 4u);
                const uint32_t ht_mask = ht_cap - 1u;
                for (uint32_t p = 0u; p < kDistParts; ++p) {
                    ClearU64L2IfNonEmptyKernel<<<pgrid, 256, 0, stream>>>(
                        d_part_off, p, d_ht, ht_cap, d_retry);
                    ProbePartitionL2Kernel<<<pgrid, 256, 0, stream>>>(
                        d_part_vals, d_part_off, p, d_ht, ht_mask, d_cnt, d_retry);
                }

                uint64_t *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
                uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_cnt, d_cnt, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (*h_retry == 0u) {
                    *distinct_out = h_cnt[0] + h_cnt[1];
                    return 0;
                }
            }
        }
    }

    const int max_attempts = use_bitset ? 1 : 3;

    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        const size_t state_bytes =
            use_bitset ? Align256(static_cast<size_t>(nw) * sizeof(uint32_t))
                       : Align256(static_cast<size_t>(cap) * sizeof(uint64_t));
        const size_t need = work_bytes + state_bytes + 4096u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream();

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_bits = use_bitset ? ba.Alloc<uint32_t>(nw) : nullptr;
        uint64_t *d_table = use_bitset ? nullptr : ba.Alloc<uint64_t>(cap);
        uint64_t *d_cnt = ba.Alloc<uint64_t>(2u);
        uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
        ReduceWorkItem *d_rle_items =
            rle_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(rle_items.size());
        ReduceWorkItem *d_uncomp_items =
            uncomp_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(uncomp_items.size());
        uint32_t *d_bp_segs = bp_segs.empty() ? nullptr : ba.Alloc<uint32_t>(bp_segs.size());
        uint32_t *d_bp_pref = bp_prefix.empty() ? nullptr : ba.Alloc<uint32_t>(bp_prefix.size());

        if (use_bitset) {
            if (hipMemsetAsync(d_bits, 0, static_cast<size_t>(nw) * sizeof(uint32_t), stream) !=
                hipSuccess) {
                return -1;
            }
        } else {
            if (hipMemsetAsync(d_table, 0, static_cast<size_t>(cap) * sizeof(uint64_t), stream) !=
                hipSuccess) {
                return -1;
            }
        }
        if (hipMemsetAsync(d_cnt, 0, 2u * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }

        const uint32_t mask = use_bitset ? 0u : (cap - 1u);

        if (!rle_items.empty()) {
            if (hipMemcpyAsync(d_rle_items, rle_items.data(),
                               rle_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid =
                std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()),
                                   std::max<uint32_t>(256u, GetGpuCuCountFixedComp() * 8u));
            if (use_bitset) {
                FixedCompDistinctRleKernel<true><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                    static_cast<uint32_t>(rle_items.size()), c.min_val, d_bits, d_table, mask,
                    d_cnt, d_retry);
            } else {
                FixedCompDistinctRleKernel<false><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                    static_cast<uint32_t>(rle_items.size()), c.min_val, d_bits, d_table, mask,
                    d_cnt, d_retry);
            }
        }

        if (!bp_segs.empty()) {
            if (hipMemcpyAsync(d_bp_segs, bp_segs.data(), bp_segs.size() * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(d_bp_pref, bp_prefix.data(), bp_prefix.size() * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid = std::min<uint32_t>(total_bp_groups, 4096u);
            if (use_bitset) {
                FixedCompDistinctBpKernel<true><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                    static_cast<uint32_t>(bp_segs.size()), total_bp_groups, c.min_val, d_bits,
                    d_table, mask, d_cnt, d_retry);
            } else {
                FixedCompDistinctBpKernel<false><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                    static_cast<uint32_t>(bp_segs.size()), total_bp_groups, c.min_val, d_bits,
                    d_table, mask, d_cnt, d_retry);
            }
        }

        if (!uncomp_items.empty()) {
            if (hipMemcpyAsync(d_uncomp_items, uncomp_items.data(),
                               uncomp_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid =
                std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()),
                                   std::max<uint32_t>(256u, GetGpuCuCountFixedComp() * 8u));
            if (use_bitset) {
                FixedCompDistinctUncompKernel<true><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                    static_cast<uint32_t>(uncomp_items.size()), c.min_val, d_bits, d_table, mask,
                    d_cnt, d_retry);
            } else {
                FixedCompDistinctUncompKernel<false><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                    static_cast<uint32_t>(uncomp_items.size()), c.min_val, d_bits, d_table, mask,
                    d_cnt, d_retry);
            }
        }

        if (use_bitset) {
            const uint32_t pgrid = std::min<uint32_t>((nw + 255u) / 256u, 512u);
            FixedCompBitsetPopcountKernel<<<pgrid, 256, 0, stream>>>(d_bits, nw, d_cnt);
        }

        uint64_t *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
        uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt, d_cnt, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (use_bitset || *h_retry == 0u) {
            *distinct_out = use_bitset ? h_cnt[0] : (h_cnt[0] + h_cnt[1]);
            return 0;
        }
        if (cap >= (1u << 27)) return 1;
        cap <<= 1u;
    }
    return 1;
}

int FixedCompCountTopN(const std::shared_ptr<GpuColEntry> &entry, int32_t has_filter_ne,
                       int64_t filter_ne_val, unsigned window, FixedCountRow *out,
                       unsigned *written) {
    if (!out || !written || !window || !entry) return -1;
    *written = 0u;
    if (entry->layout != COL_FIXED_COMP || !entry->fixed_comp) return 1;
    const GpuFixedCompCol &c = *entry->fixed_comp;
    if (c.total_rows == 0ULL) return 0;

    uint64_t host_null_cnt = 0ULL;
    std::unordered_map<int64_t, uint64_t> host_const_cnts;
    std::vector<ReduceWorkItem> const_val_items;
    std::vector<ReduceWorkItem> rle_items;
    std::vector<ReduceWorkItem> uncomp_items;
    std::vector<uint32_t> bp_segs;
    std::vector<uint32_t> bp_prefix;
    uint32_t total_bp_groups = 0u;

    for (uint32_t s = 0u; s < c.num_segs; ++s) {
        const FixedCompSegDesc &seg = c.h_segs[s];
        if (seg.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TQEX_VALID_ALL_NULL) {
            if (!has_filter_ne) host_null_cnt += seg.row_count;
            continue;
        }
        if (seg.encoding == TQEX_FIXED_SEG_CONST_VAL && seg.valid_kind == TQEX_VALID_ALL_VALID) {
            if (!has_filter_ne || seg.const_val != filter_ne_val) {
                host_const_cnts[seg.const_val] += seg.row_count;
                const_val_items.push_back({s, 0u, seg.row_count});
            }
            continue;
        }
        if (seg.encoding == TQEX_FIXED_SEG_RLE) {
            constexpr uint32_t kRleChunk = 4096u;
            for (uint32_t off = 0u; off < seg.entry_count; off += kRleChunk) {
                rle_items.push_back(
                    {s, off, std::min<uint32_t>(seg.entry_count, off + kRleChunk)});
            }
        } else if (seg.encoding == TQEX_FIXED_SEG_BITPACKING) {
            bp_segs.push_back(s);
            bp_prefix.push_back(total_bp_groups);
            total_bp_groups += seg.entry_count;
        } else {
            constexpr uint32_t kRowChunk = 65536u;
            for (uint32_t off = 0u; off < seg.row_count; off += kRowChunk) {
                uncomp_items.push_back(
                    {s, off, std::min<uint32_t>(seg.row_count, off + kRowChunk)});
            }
        }
    }

    auto emit_sorted_rows = [&](std::vector<FixedCountRow> &rows) -> int {
        std::sort(rows.begin(), rows.end(), [](const FixedCountRow &a, const FixedCountRow &b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.is_null != b.is_null) return a.is_null < b.is_null;
            return a.key < b.key;
        });
        const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
        if (take > 0u) std::memcpy(out, rows.data(), static_cast<size_t>(take) * sizeof(FixedCountRow));
        *written = take;
        return 0;
    };

    // All segments folded on host in O(num_segs)
    if (rle_items.empty() && bp_segs.empty() && uncomp_items.empty()) {
        std::vector<FixedCountRow> rows;
        rows.reserve(host_const_cnts.size() + 1u);
        for (const auto &kv : host_const_cnts) {
            if (kv.second > 0ULL) rows.push_back({kv.first, kv.second, 0, 0});
        }
        if (host_null_cnt > 0ULL) rows.push_back({0, host_null_cnt, 1, 0});
        return emit_sorted_rows(rows);
    }

    const size_t work_bytes = Align256(rle_items.size() * sizeof(ReduceWorkItem)) +
                              Align256(uncomp_items.size() * sizeof(ReduceWorkItem)) +
                              2u * Align256(bp_segs.size() * sizeof(uint32_t));

    // Path 1: Bounded-span direct dense array (<= 262,144 bins, <= 2 MiB, L2-resident!)
    const uint64_t udiff = (c.has_minmax && c.max_val >= c.min_val)
                               ? (static_cast<uint64_t>(c.max_val) -
                                  static_cast<uint64_t>(c.min_val))
                               : UINT64_MAX;
    const uint64_t span = (c.has_minmax && c.max_val >= c.min_val && udiff < 262144ULL)
                              ? (udiff + 1ULL)
                              : 0ULL;
    const auto cnt_lane = (span > 0ULL && span <= 262144ULL)
                              ? tqex_arena_pool::ExecLane::FAST
                              : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(cnt_lane, 0u);
    if (!sc) return 1;

    if (span > 0ULL && span <= 262144ULL) {
        const size_t need = work_bytes + Align256(static_cast<size_t>(span) * sizeof(uint64_t)) + 4096u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream();
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint64_t *d_cnts = ba.Alloc<uint64_t>(span);
        uint64_t *d_null = ba.Alloc<uint64_t>(1u);
        ReduceWorkItem *d_rle_items =
            rle_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(rle_items.size());
        ReduceWorkItem *d_uncomp_items =
            uncomp_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(uncomp_items.size());
        uint32_t *d_bp_segs = bp_segs.empty() ? nullptr : ba.Alloc<uint32_t>(bp_segs.size());
        uint32_t *d_bp_pref = bp_prefix.empty() ? nullptr : ba.Alloc<uint32_t>(bp_prefix.size());

        if (hipMemsetAsync(d_cnts, 0, static_cast<size_t>(span) * sizeof(uint64_t), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_null, 0, sizeof(uint64_t), stream) != hipSuccess) {
            return -1;
        }
        if (!rle_items.empty()) {
            if (hipMemcpyAsync(d_rle_items, rle_items.data(),
                               rle_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid = std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()), 2048u);
            FixedCompCountRleKernel<0><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                static_cast<uint32_t>(rle_items.size()), c.min_val, has_filter_ne, filter_ne_val,
                d_cnts, nullptr, 0u, nullptr, 0u, 0u, d_null, nullptr);
        }
        if (!bp_segs.empty()) {
            if (hipMemcpyAsync(d_bp_segs, bp_segs.data(), bp_segs.size() * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(d_bp_pref, bp_prefix.data(), bp_prefix.size() * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid = std::min<uint32_t>(total_bp_groups, 4096u);
            FixedCompCountBpKernel<0><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                static_cast<uint32_t>(bp_segs.size()), total_bp_groups, c.min_val, has_filter_ne,
                filter_ne_val, d_cnts, nullptr, 0u, nullptr, 0u, 0u, d_null, nullptr);
        }
        if (!uncomp_items.empty()) {
            if (hipMemcpyAsync(d_uncomp_items, uncomp_items.data(),
                               uncomp_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid =
                std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()), 2048u);
            FixedCompCountUncompKernel<0><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                static_cast<uint32_t>(uncomp_items.size()), c.min_val, has_filter_ne, filter_ne_val,
                d_cnts, nullptr, 0u, nullptr, 0u, 0u, d_null, nullptr);
        }

        std::vector<uint64_t> h_cnts(static_cast<size_t>(span));
        uint64_t h_null = 0ULL;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnts.data(), d_cnts, static_cast<size_t>(span) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(&h_null, d_null, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        for (const auto &kv : host_const_cnts) {
            const uint64_t idx =
                static_cast<uint64_t>(kv.first) - static_cast<uint64_t>(c.min_val);
            if (idx < span) h_cnts[static_cast<size_t>(idx)] += kv.second;
        }
        std::vector<FixedCountRow> rows;
        for (uint64_t i = 0ULL; i < span; ++i) {
            if (h_cnts[static_cast<size_t>(i)] > 0ULL) {
                rows.push_back(
                    {static_cast<int64_t>(static_cast<uint64_t>(c.min_val) + i),
                     h_cnts[static_cast<size_t>(i)], 0, 0});
            }
        }
        const uint64_t total_null = host_null_cnt + h_null;
        if (total_null > 0ULL) rows.push_back({0, total_null, 1, 0});
        return emit_sorted_rows(rows);
    }

    // Include any all-valid CONST_VAL segments as O(1) weighted GPU items for Path 2A / Path 2B
    if (!const_val_items.empty()) {
        uncomp_items.insert(uncomp_items.end(), const_val_items.begin(), const_val_items.end());
    }
    const size_t work_bytes_p2 = Align256(rle_items.size() * sizeof(ReduceWorkItem)) +
                                 Align256(uncomp_items.size() * sizeof(ReduceWorkItem)) +
                                 2u * Align256(bp_segs.size() * sizeof(uint32_t));

    // Path 2A: Exact L2-Resident 32 MiB Upper-Bound Weighted Frequency Sketch for large tables
    if (c.total_rows >= 20000000ULL && c.total_rows < (1ULL << 31) && window <= 64u) {
        const size_t sketch_need =
            work_bytes_p2 + Align256(static_cast<size_t>(kFixedCompSketchSize) * sizeof(uint32_t)) +
            Align256(static_cast<size_t>((1u << 21) + 1u) * sizeof(FixedCompCountSlot)) +
            Align256(static_cast<size_t>(kFixedCompMaxCands) * sizeof(FixedCountRow)) + 8192u;
        if (sc.Ensure(sketch_need)) {
            hipStream_t stream = sc.stream();
            BumpAlloc sba(sc.d_base(), sc.d_cap());
            uint32_t *d_sketch = sba.Alloc<uint32_t>(kFixedCompSketchSize);
            FixedCompCountSlot *d_stable = sba.Alloc<FixedCompCountSlot>((1u << 21) + 1u);
            FixedCountRow *d_scands = sba.Alloc<FixedCountRow>(kFixedCompMaxCands);
            uint32_t *d_bin_cnt = sba.Alloc<uint32_t>(32u);
            uint64_t *d_bin_rows = sba.Alloc<uint64_t>(32u);
            uint32_t *d_shist = sba.Alloc<uint32_t>(64u);
            uint32_t *d_scand_cnt = sba.Alloc<uint32_t>(1u);
            uint64_t *d_snull = sba.Alloc<uint64_t>(1u);
            uint32_t *d_sretry = sba.Alloc<uint32_t>(1u);
            ReduceWorkItem *d_rle_items =
                rle_items.empty() ? nullptr : sba.Alloc<ReduceWorkItem>(rle_items.size());
            ReduceWorkItem *d_uncomp_items =
                uncomp_items.empty() ? nullptr : sba.Alloc<ReduceWorkItem>(uncomp_items.size());
            uint32_t *d_bp_segs = bp_segs.empty() ? nullptr : sba.Alloc<uint32_t>(bp_segs.size());
            uint32_t *d_bp_pref =
                bp_prefix.empty() ? nullptr : sba.Alloc<uint32_t>(bp_prefix.size());

            bool upload_ok =
                hipMemsetAsync(d_sketch, 0,
                               static_cast<size_t>(kFixedCompSketchSize) * sizeof(uint32_t),
                               stream) == hipSuccess &&
                hipMemsetAsync(d_bin_cnt, 0, 32u * sizeof(uint32_t), stream) == hipSuccess &&
                hipMemsetAsync(d_bin_rows, 0, 32u * sizeof(uint64_t), stream) == hipSuccess &&
                hipMemsetAsync(d_snull, 0, sizeof(uint64_t), stream) == hipSuccess;
            if (upload_ok && !rle_items.empty()) {
                upload_ok = hipMemcpyAsync(d_rle_items, rle_items.data(),
                                           rle_items.size() * sizeof(ReduceWorkItem),
                                           hipMemcpyHostToDevice, stream) == hipSuccess;
            }
            if (upload_ok && !bp_segs.empty()) {
                upload_ok =
                    hipMemcpyAsync(d_bp_segs, bp_segs.data(), bp_segs.size() * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream) == hipSuccess &&
                    hipMemcpyAsync(d_bp_pref, bp_prefix.data(), bp_prefix.size() * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream) == hipSuccess;
            }
            if (upload_ok && !uncomp_items.empty()) {
                upload_ok = hipMemcpyAsync(d_uncomp_items, uncomp_items.data(),
                                           uncomp_items.size() * sizeof(ReduceWorkItem),
                                           hipMemcpyHostToDevice, stream) == hipSuccess;
            }
            if (!upload_ok) return -1;

            // Pass 1: Build upper-bound weighted frequency sketch
            if (!rle_items.empty()) {
                const uint32_t g = std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()), 2048u);
                FixedCompCountRleKernel<2><<<g, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                    static_cast<uint32_t>(rle_items.size()), 0LL, has_filter_ne, filter_ne_val,
                    nullptr, nullptr, 0u, d_sketch, kFixedCompSketchMask, 0u, d_snull, nullptr);
            }
            if (!bp_segs.empty()) {
                const uint32_t g = std::min<uint32_t>(total_bp_groups, 4096u);
                FixedCompCountBpKernel<2><<<g, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                    static_cast<uint32_t>(bp_segs.size()), total_bp_groups, 0LL, has_filter_ne,
                    filter_ne_val, nullptr, nullptr, 0u, d_sketch, kFixedCompSketchMask, 0u,
                    d_snull, nullptr);
            }
            if (!uncomp_items.empty()) {
                const uint32_t g =
                    std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()), 2048u);
                FixedCompCountUncompKernel<2><<<g, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                    static_cast<uint32_t>(uncomp_items.size()), 0LL, has_filter_ne, filter_ne_val,
                    nullptr, nullptr, 0u, d_sketch, kFixedCompSketchMask, 0u, d_snull, nullptr);
            }
            FixedCompSketchHistKernel<<<1024, 256, 0, stream>>>(
                d_sketch, kFixedCompSketchSize, d_bin_cnt, d_bin_rows);

            uint32_t *h_bin_cnt = reinterpret_cast<uint32_t *>(sc.h_meta());
            uint64_t *h_bin_rows = reinterpret_cast<uint64_t *>(sc.h_meta() + 256u);
            uint64_t *h_snull = reinterpret_cast<uint64_t *>(sc.h_meta() + 512u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_bin_cnt, d_bin_cnt, 32u * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_bin_rows, d_bin_rows, 32u * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_snull, d_snull, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }

            const uint64_t null_val = host_null_cnt + *h_snull;
            const uint64_t target_buckets = std::max<uint64_t>(uint64_t(window) * 4ULL, 64ULL);
            const uint64_t min_mega_buckets = std::max<uint64_t>(uint64_t(window) * 2ULL, 24ULL);
            uint64_t cum_buckets = 0ULL;
            uint64_t cum_rows = 0ULL;
            int sketch_T_bit = -1;
            uint64_t sel_buckets = 0ULL;
            for (int b = 31; b >= 2; --b) {
                cum_buckets += h_bin_cnt[b];
                cum_rows += h_bin_rows[b];
                if (cum_rows > 20000000ULL || cum_buckets > 524288ULL) break;
                if (cum_buckets >= target_buckets && cum_rows <= 4000000ULL) {
                    sketch_T_bit = b;
                    sel_buckets = cum_buckets;
                    break;
                }
                if (cum_rows > 4000000ULL && b >= 8 && cum_buckets >= min_mega_buckets) {
                    sketch_T_bit = b;
                    sel_buckets = cum_buckets;
                    break;
                }
            }

            if (sketch_T_bit >= 2) {
                const uint32_t sketch_T = 1u << sketch_T_bit;
                const uint32_t hcap = (sel_buckets <= 65536ULL) ? (1u << 20) : (1u << 21);
                if (hipMemsetAsync(d_stable, 0,
                                   static_cast<size_t>(hcap + 1u) * sizeof(FixedCompCountSlot),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_shist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_scand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_sretry, 0, sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                // Pass 2: Exact weighted hash insert for keys with sketch[b] >= sketch_T
                if (!rle_items.empty()) {
                    const uint32_t g =
                        std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()), 2048u);
                    FixedCompCountRleKernel<3><<<g, 256, 0, stream>>>(
                        c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                        static_cast<uint32_t>(rle_items.size()), 0LL, has_filter_ne, filter_ne_val,
                        nullptr, d_stable, hcap - 1u, d_sketch, kFixedCompSketchMask, sketch_T,
                        nullptr, d_sretry);
                }
                if (!bp_segs.empty()) {
                    const uint32_t g = std::min<uint32_t>(total_bp_groups, 4096u);
                    FixedCompCountBpKernel<3><<<g, 256, 0, stream>>>(
                        c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                        static_cast<uint32_t>(bp_segs.size()), total_bp_groups, 0LL, has_filter_ne,
                        filter_ne_val, nullptr, d_stable, hcap - 1u, d_sketch, kFixedCompSketchMask,
                        sketch_T, nullptr, d_sretry);
                }
                if (!uncomp_items.empty()) {
                    const uint32_t g =
                        std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()), 2048u);
                    FixedCompCountUncompKernel<3><<<g, 256, 0, stream>>>(
                        c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                        static_cast<uint32_t>(uncomp_items.size()), 0LL, has_filter_ne,
                        filter_ne_val, nullptr, d_stable, hcap - 1u, d_sketch, kFixedCompSketchMask,
                        sketch_T, nullptr, d_sretry);
                }
                FixedCompCountHistKernel<<<1024, 256, 0, stream>>>(d_stable, hcap, d_shist);

                uint32_t *h_shist = reinterpret_cast<uint32_t *>(sc.h_meta());
                uint32_t *h_sretry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
                uint64_t *h_ssent = reinterpret_cast<uint64_t *>(sc.h_meta() + 576u);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_shist, d_shist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipMemcpyAsync(h_sretry, d_sretry, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipMemcpyAsync(h_ssent, &d_stable[hcap].count, sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (*h_sretry == 0u) {
                    const uint64_t sketch_T64 = static_cast<uint64_t>(sketch_T);
                    const uint64_t sent_val = *h_ssent;
                    uint64_t valid_ge_T = ((sent_val >= sketch_T64) ? 1ULL : 0ULL) +
                                          ((null_val >= sketch_T64) ? 1ULL : 0ULL);
                    for (int b = 63; b >= sketch_T_bit; --b) valid_ge_T += h_shist[b];
                    if (valid_ge_T >= window) {
                        uint64_t cum_g = 0ULL;
                        uint64_t min_thresh = sketch_T64;
                        for (int b = 63; b >= sketch_T_bit; --b) {
                            cum_g += h_shist[b];
                            const uint64_t lo_b = 1ULL << b;
                            const uint64_t extra = ((sent_val >= lo_b) ? 1ULL : 0ULL) +
                                                   ((null_val >= lo_b) ? 1ULL : 0ULL);
                            if (cum_g + extra >= window) {
                                min_thresh = lo_b;
                                break;
                            }
                        }
                        uint32_t *h_cc = reinterpret_cast<uint32_t *>(sc.h_meta() + 640u);
                        FixedCompCountCollectKernel<<<1024, 256, 0, stream>>>(
                            d_stable, hcap, min_thresh, d_scands, d_scand_cnt);
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_cc, d_scand_cnt, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return -1;
                        }
                        uint32_t cand_cnt = *h_cc;
                        bool sketch_ok = true;
                        if (cand_cnt > kFixedCompMaxCands) {
                            if (hipMemsetAsync(d_scand_cnt, 0, sizeof(uint32_t), stream) !=
                                hipSuccess) {
                                return -1;
                            }
                            FixedCompCountCollectKernel<<<1024, 256, 0, stream>>>(
                                d_stable, hcap, min_thresh + 1ULL, d_scands, d_scand_cnt);
                            if (hipGetLastError() != hipSuccess ||
                                hipMemcpyAsync(h_cc, d_scand_cnt, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipStreamSynchronize(stream) != hipSuccess) {
                                return -1;
                            }
                            const uint32_t hi_cnt = *h_cc;
                            const uint64_t extra_hi =
                                ((sent_val >= min_thresh + 1ULL) ? 1ULL : 0ULL) +
                                ((null_val >= min_thresh + 1ULL) ? 1ULL : 0ULL);
                            if (hi_cnt + extra_hi >= window && hi_cnt <= kFixedCompMaxCands) {
                                cand_cnt = hi_cnt;
                            } else {
                                sketch_ok = false;
                            }
                        }
                        if (sketch_ok) {
                            std::vector<FixedCountRow> rows;
                            rows.reserve(static_cast<size_t>(cand_cnt) + 2u);
                            if (cand_cnt > 0u) {
                                rows.resize(cand_cnt);
                                if (hipMemcpyAsync(rows.data(), d_scands,
                                                   static_cast<size_t>(cand_cnt) *
                                                       sizeof(FixedCountRow),
                                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                    hipStreamSynchronize(stream) != hipSuccess) {
                                    return -1;
                                }
                            }
                            if (sent_val > 0ULL) {
                                rows.push_back(
                                    {static_cast<int64_t>(kFixedCompEmptyMask), sent_val, 0, 0});
                            }
                            if (null_val > 0ULL) rows.push_back({0, null_val, 1, 0});
                            std::sort(rows.begin(), rows.end(),
                                      [](const FixedCountRow &a, const FixedCountRow &b) {
                                          if (a.count != b.count) return a.count > b.count;
                                          if (a.is_null != b.is_null) return a.is_null < b.is_null;
                                          return a.key < b.key;
                                      });
                            if (rows.size() >= window && rows[window - 1u].count >= sketch_T64) {
                                std::memcpy(out, rows.data(),
                                            static_cast<size_t>(window) * sizeof(FixedCountRow));
                                *written = window;
                                return 0;
                            }
                        }
                    }
                }
            }
        }
    }

    // Path 2B: Direct open-addressed weighted GPU hash table
    uint32_t cap = (c.total_rows >= (1ULL << 25)) ? (1u << 25) : (1u << 23);
    if (c.total_rows < (1ULL << 20)) {
        cap = 4096u;
        while (cap < c.total_rows * 2ULL && cap < (1u << 21)) cap <<= 1u;
    }
    const size_t need = work_bytes_p2 +
                        Align256(static_cast<size_t>(cap + 1u) * sizeof(FixedCompCountSlot)) +
                        Align256(static_cast<size_t>(kFixedCompMaxCands) * sizeof(FixedCountRow)) +
                        8192u;
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    FixedCompCountSlot *d_table = ba.Alloc<FixedCompCountSlot>(cap + 1u);
    FixedCountRow *d_cands = ba.Alloc<FixedCountRow>(kFixedCompMaxCands);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
    uint64_t *d_null = ba.Alloc<uint64_t>(1u);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
    ReduceWorkItem *d_rle_items =
        rle_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(rle_items.size());
    ReduceWorkItem *d_uncomp_items =
        uncomp_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(uncomp_items.size());
    uint32_t *d_bp_segs = bp_segs.empty() ? nullptr : ba.Alloc<uint32_t>(bp_segs.size());
    uint32_t *d_bp_pref = bp_prefix.empty() ? nullptr : ba.Alloc<uint32_t>(bp_prefix.size());

    if (hipMemsetAsync(d_table, 0, static_cast<size_t>(cap + 1u) * sizeof(FixedCompCountSlot),
                       stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_null, 0, sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    if (!rle_items.empty()) {
        if (hipMemcpyAsync(d_rle_items, rle_items.data(),
                           rle_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
        const uint32_t g = std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()), 2048u);
        FixedCompCountRleKernel<1><<<g, 256, 0, stream>>>(
            c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
            static_cast<uint32_t>(rle_items.size()), 0LL, has_filter_ne, filter_ne_val, nullptr,
            d_table, cap - 1u, nullptr, 0u, 0u, d_null, d_retry);
    }
    if (!bp_segs.empty()) {
        if (hipMemcpyAsync(d_bp_segs, bp_segs.data(), bp_segs.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_bp_pref, bp_prefix.data(), bp_prefix.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        const uint32_t g = std::min<uint32_t>(total_bp_groups, 4096u);
        FixedCompCountBpKernel<1><<<g, 256, 0, stream>>>(
            c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
            static_cast<uint32_t>(bp_segs.size()), total_bp_groups, 0LL, has_filter_ne,
            filter_ne_val, nullptr, d_table, cap - 1u, nullptr, 0u, 0u, d_null, d_retry);
    }
    if (!uncomp_items.empty()) {
        if (hipMemcpyAsync(d_uncomp_items, uncomp_items.data(),
                           uncomp_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
        const uint32_t g = std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()), 2048u);
        FixedCompCountUncompKernel<1><<<g, 256, 0, stream>>>(
            c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
            static_cast<uint32_t>(uncomp_items.size()), 0LL, has_filter_ne, filter_ne_val, nullptr,
            d_table, cap - 1u, nullptr, 0u, 0u, d_null, d_retry);
    }

    FixedCompCountHistKernel<<<1024, 256, 0, stream>>>(d_table, cap, d_hist);
    uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
    uint64_t *h_null = reinterpret_cast<uint64_t *>(sc.h_meta() + 576u);
    uint64_t *h_sent = reinterpret_cast<uint64_t *>(sc.h_meta() + 640u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_null, d_null, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_sent, &d_table[cap].count, sizeof(uint64_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (*h_retry != 0u) return 1;

    const uint64_t total_null = host_null_cnt + *h_null;
    const uint64_t sent_val = *h_sent;
    uint64_t total_groups = 0ULL;
    uint64_t min_thresh = 1ULL;
    for (int b = 63; b >= 0; --b) {
        total_groups += h_hist[b];
        const uint64_t lo_b = (b == 0) ? 1ULL : (1ULL << b);
        const uint64_t extra =
            ((sent_val >= lo_b) ? 1ULL : 0ULL) + ((total_null >= lo_b) ? 1ULL : 0ULL);
        if (total_groups + extra >= window) {
            min_thresh = lo_b;
            break;
        }
    }

    uint32_t cand_cnt = 0u;
    if (total_groups > 0ULL) {
        FixedCompCountCollectKernel<<<1024, 256, 0, stream>>>(
            d_table, cap, min_thresh, d_cands, d_cand_cnt);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&cand_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (cand_cnt > kFixedCompMaxCands) {
            uint32_t hi_cnt = 0u;
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            FixedCompCountCollectKernel<<<1024, 256, 0, stream>>>(
                d_table, cap, min_thresh + 1ULL, d_cands, d_cand_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&hi_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            const uint64_t extra_hi = ((sent_val >= min_thresh + 1ULL) ? 1ULL : 0ULL) +
                                      ((total_null >= min_thresh + 1ULL) ? 1ULL : 0ULL);
            if (hi_cnt + extra_hi >= window && hi_cnt <= kFixedCompMaxCands) cand_cnt = hi_cnt;
            else return 1;
        }
    }

    std::vector<FixedCountRow> rows;
    rows.reserve(static_cast<size_t>(cand_cnt) + 2u);
    if (cand_cnt > 0u) {
        rows.resize(cand_cnt);
        if (hipMemcpyAsync(rows.data(), d_cands,
                           static_cast<size_t>(cand_cnt) * sizeof(FixedCountRow),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
    }
    if (sent_val > 0ULL) {
        rows.push_back({static_cast<int64_t>(kFixedCompEmptyMask), sent_val, 0, 0});
    }
    if (total_null > 0ULL) rows.push_back({0, total_null, 1, 0});
    return emit_sorted_rows(rows);
}

int FixedCompPointSelectI64(const std::shared_ptr<GpuColEntry> &entry, int64_t eq_val,
                            uint32_t max_rows, uint32_t *out_row_ids, uint32_t *out_count) {
    if (!out_count || (max_rows > 0u && !out_row_ids) || !entry) return -1;
    *out_count = 0u;
    if (entry->layout != COL_FIXED_COMP || !entry->fixed_comp) return 1;
    const GpuFixedCompCol &c = *entry->fixed_comp;
    if (c.total_rows == 0ULL || c.total_rows > (1ULL << 30)) return (c.total_rows == 0ULL) ? 0 : -1;

    // Global ZoneMap pruning
    if (c.has_minmax && (eq_val < c.min_val || eq_val > c.max_val)) {
        *out_count = 0u;
        return 0;
    }

    std::vector<uint32_t> host_rids;
    std::vector<ReduceWorkItem> rle_items;
    std::vector<ReduceWorkItem> uncomp_items;
    std::vector<uint32_t> bp_segs;
    std::vector<uint32_t> bp_prefix;
    uint32_t total_bp_groups = 0u;

    for (uint32_t s = 0u; s < c.num_segs; ++s) {
        const FixedCompSegDesc &seg = c.h_segs[s];
        if (seg.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TQEX_VALID_ALL_NULL) {
            continue;
        }
        // Per-segment ZoneMap pruning
        if (seg.has_minmax != 0u && (eq_val < seg.min_val || eq_val > seg.max_val)) {
            continue;
        }
        if (seg.encoding == TQEX_FIXED_SEG_CONST_VAL) {
            if (seg.const_val != eq_val) continue;
            if (seg.valid_kind == TQEX_VALID_ALL_VALID) {
                if (host_rids.size() + seg.row_count > max_rows) return 1;
                const uint32_t base = static_cast<uint32_t>(seg.row_start);
                for (uint32_t j = 0u; j < seg.row_count; ++j) host_rids.push_back(base + j);
            } else {
                constexpr uint32_t kRowChunk = 65536u;
                for (uint32_t off = 0u; off < seg.row_count; off += kRowChunk) {
                    uncomp_items.push_back(
                        {s, off, std::min<uint32_t>(seg.row_count, off + kRowChunk)});
                }
            }
            continue;
        }
        if (seg.encoding == TQEX_FIXED_SEG_RLE) {
            constexpr uint32_t kRleChunk = 4096u;
            for (uint32_t off = 0u; off < seg.entry_count; off += kRleChunk) {
                rle_items.push_back(
                    {s, off, std::min<uint32_t>(seg.entry_count, off + kRleChunk)});
            }
        } else if (seg.encoding == TQEX_FIXED_SEG_BITPACKING) {
            bp_segs.push_back(s);
            bp_prefix.push_back(total_bp_groups);
            total_bp_groups += seg.entry_count;
        } else {
            constexpr uint32_t kRowChunk = 65536u;
            for (uint32_t off = 0u; off < seg.row_count; off += kRowChunk) {
                uncomp_items.push_back(
                    {s, off, std::min<uint32_t>(seg.row_count, off + kRowChunk)});
            }
        }
    }

    if (rle_items.empty() && bp_segs.empty() && uncomp_items.empty()) {
        const uint32_t total = static_cast<uint32_t>(host_rids.size());
        if (total > max_rows) return 1;
        if (total > 0u) {
            std::memcpy(out_row_ids, host_rids.data(), static_cast<size_t>(total) * sizeof(uint32_t));
            std::sort(out_row_ids, out_row_ids + total);
        }
        *out_count = total;
        return 0;
    }

    const uint32_t gpu_cap = (max_rows > host_rids.size())
                                 ? static_cast<uint32_t>(max_rows - host_rids.size())
                                 : 0u;
    const size_t work_bytes = Align256(rle_items.size() * sizeof(ReduceWorkItem)) +
                              Align256(uncomp_items.size() * sizeof(ReduceWorkItem)) +
                              2u * Align256(bp_segs.size() * sizeof(uint32_t));
    const size_t need = work_bytes +
                        Align256(static_cast<size_t>(std::max<uint32_t>(gpu_cap, 1u)) *
                                 sizeof(uint32_t)) +
                        2048u;

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_out_rids = ba.Alloc<uint32_t>(std::max<uint32_t>(gpu_cap, 1u));
    uint32_t *d_out_cnt = ba.Alloc<uint32_t>(1u);
    ReduceWorkItem *d_rle_items =
        rle_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(rle_items.size());
    ReduceWorkItem *d_uncomp_items =
        uncomp_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(uncomp_items.size());
    uint32_t *d_bp_segs = bp_segs.empty() ? nullptr : ba.Alloc<uint32_t>(bp_segs.size());
    uint32_t *d_bp_pref = bp_prefix.empty() ? nullptr : ba.Alloc<uint32_t>(bp_prefix.size());

    if (hipMemsetAsync(d_out_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;

    if (!rle_items.empty()) {
        if (hipMemcpyAsync(d_rle_items, rle_items.data(),
                           rle_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
        const uint32_t g = std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()), 2048u);
        FixedCompPointSelectRleKernel<<<g, 256, 0, stream>>>(
            c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
            static_cast<uint32_t>(rle_items.size()), eq_val, gpu_cap, d_out_rids, d_out_cnt);
    }
    if (!bp_segs.empty()) {
        if (hipMemcpyAsync(d_bp_segs, bp_segs.data(), bp_segs.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_bp_pref, bp_prefix.data(), bp_prefix.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        const uint32_t g = std::min<uint32_t>(total_bp_groups, 4096u);
        FixedCompPointSelectBpKernel<<<g, 256, 0, stream>>>(
            c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
            static_cast<uint32_t>(bp_segs.size()), total_bp_groups, eq_val, gpu_cap, d_out_rids,
            d_out_cnt);
    }
    if (!uncomp_items.empty()) {
        if (hipMemcpyAsync(d_uncomp_items, uncomp_items.data(),
                           uncomp_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
        const uint32_t g = std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()), 2048u);
        FixedCompPointSelectUncompKernel<<<g, 256, 0, stream>>>(
            c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
            static_cast<uint32_t>(uncomp_items.size()), eq_val, gpu_cap, d_out_rids, d_out_cnt);
    }

    uint32_t *h_cnt = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_cnt, d_out_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    const uint32_t gpu_cnt = *h_cnt;
    const uint64_t total64 = static_cast<uint64_t>(host_rids.size()) + static_cast<uint64_t>(gpu_cnt);
    if (total64 > static_cast<uint64_t>(max_rows)) return 1;
    const uint32_t total = static_cast<uint32_t>(total64);
    if (total == 0u) {
        *out_count = 0u;
        return 0;
    }

    if (!host_rids.empty()) {
        std::memcpy(out_row_ids, host_rids.data(), host_rids.size() * sizeof(uint32_t));
    }
    if (gpu_cnt > 0u) {
        if (hipMemcpyAsync(out_row_ids + host_rids.size(), d_out_rids,
                           static_cast<size_t>(gpu_cnt) * sizeof(uint32_t), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
    }
    std::sort(out_row_ids, out_row_ids + total);
    *out_count = total;
    return 0;
}

int FixedCompGroupedDistinctRLE(const std::shared_ptr<GpuColEntry> &ek,
                                const std::shared_ptr<GpuColEntry> &ed,
                                const std::shared_ptr<GpuColEntry> &es,
                                const std::shared_ptr<GpuColEntry> &ea,
                                int32_t order_by_count_star, unsigned window,
                                ResIntDistinctRow *out, unsigned *written) {
    if (!out || !written || !window || !ek || !ed) return -1;
    *written = 0u;
    if (ek->layout != COL_FIXED_COMP || !ek->fixed_comp ||
        ed->layout != COL_FIXED_COMP || !ed->fixed_comp) {
        return 1;
    }
    const GpuFixedCompCol &ck = *ek->fixed_comp;
    const GpuFixedCompCol &cd = *ed->fixed_comp;
    const uint64_t row_count = ck.total_rows;
    if (row_count == 0ULL || cd.total_rows != row_count || row_count >= 0xFFFFFFFEULL) return 1;
    // Delegate to Tier-B cached flat engine (512/256-slot LDS combiner + LLC-budgeted SmallBatch
    // inline distinct with subgroup adjacent-lane dedup) unless the distinct column has both high
    // non-null RLE coverage (>= 50%) AND long average run lengths (>= 16 rows/run). Short RLE runs
    // are collapsed at full coalesced DRAM bandwidth by Tier-B without scalar RLE cursor chasing.
    if (cd.rle_row_fraction < 0.50f) return 1;
    {
        uint64_t rle_runs = 0ULL;
        uint64_t rle_rows = 0ULL;
        for (uint32_t s = 0u; s < cd.num_segs; ++s) {
            const FixedCompSegDesc &ds = cd.h_segs[s];
            if (IsSegNonNullRleOrConst(ds)) {
                rle_rows += ds.row_count;
                rle_runs += (ds.encoding == TQEX_FIXED_SEG_RLE)
                                ? static_cast<uint64_t>(std::max<uint32_t>(1u, ds.entry_count))
                                : 1ULL;
            }
        }
        if (rle_runs == 0ULL || rle_rows < rle_runs * 16ULL) return 1;
    }

    const GpuFixedCompCol *cs_comp = nullptr;
    const GpuFixedCol *cs_flat = nullptr;
    if (es) {
        if (es->layout == COL_FIXED_COMP && es->fixed_comp) {
            cs_comp = es->fixed_comp.get();
            if (cs_comp->total_rows != row_count) return 1;
        } else if (es->layout == COL_FIXED && es->fixed) {
            cs_flat = es->fixed.get();
            if (cs_flat->rows != row_count) return 1;
        } else {
            return 1;
        }
    }
    const GpuFixedCompCol *ca_comp = nullptr;
    const GpuFixedCol *ca_flat = nullptr;
    if (ea) {
        if (ea->layout == COL_FIXED_COMP && ea->fixed_comp) {
            ca_comp = ea->fixed_comp.get();
            if (ca_comp->total_rows != row_count) return 1;
        } else if (ea->layout == COL_FIXED && ea->fixed) {
            ca_flat = ea->fixed.get();
            if (ca_flat->rows != row_count) return 1;
        } else {
            return 1;
        }
    }
    const bool has_sum = (cs_comp != nullptr || cs_flat != nullptr);
    const bool has_avg = (ca_comp != nullptr || ca_flat != nullptr);

    // Determine dense key span (also handles all-NULL key column cleanly!)
    bool key_all_null = true;
    for (uint32_t s = 0u; s < ck.num_segs; ++s) {
        if (ck.h_segs[s].encoding != TQEX_FIXED_SEG_CONST_ALL_NULL &&
            ck.h_segs[s].valid_kind != TQEX_VALID_ALL_NULL) {
            key_all_null = false;
            break;
        }
    }
    int64_t min_key = 0LL;
    uint32_t span = 0u;
    if (!key_all_null) {
        if (!ck.has_minmax || ck.max_val < ck.min_val) return 1;
        const uint64_t udiff =
            static_cast<uint64_t>(ck.max_val) - static_cast<uint64_t>(ck.min_val);
        if (udiff >= 262144ULL) return 1;
        min_key = ck.min_val;
        span = static_cast<uint32_t>(udiff + 1ULL);
    }
    const uint32_t S = span + 1u; // slot `span` reserved for SQL NULL key
    if (window > kFixedCompInlineMaxBatch && order_by_count_star != 0) return 1;

    // -------------------------------------------------------------------------
    // Build per-segment merged intervals for (ck, cd) in O(num_segs_k + num_segs_d)
    // -------------------------------------------------------------------------
    std::vector<MergedDistInterval> intervals;
    std::vector<BothRleChunkTask> both_rle_chunks;
    std::vector<KeyPackedWorkTask> key_packed_tasks;
    std::vector<std::pair<uint64_t, uint64_t>> fallback_ranges;
    {
        uint32_t ik = 0u, id = 0u;
        uint64_t pos = 0ULL;
        while (pos < row_count && ik < ck.num_segs && id < cd.num_segs) {
            const FixedCompSegDesc &ks = ck.h_segs[ik];
            const FixedCompSegDesc &ds = cd.h_segs[id];
            const uint64_t ke = ks.row_start + ks.row_count;
            const uint64_t de = ds.row_start + ds.row_count;
            const uint64_t nxt = std::min<uint64_t>(ke, de);
            if (nxt > pos) {
                const bool d_all_null = (ds.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
                                         ds.valid_kind == TQEX_VALID_ALL_NULL);
                if (!d_all_null) {
                    const bool d_rle_nn = IsSegNonNullRleOrConst(ds);
                    const bool k_rle_nn = IsSegNonNullRleOrConst(ks);
                    if (k_rle_nn && d_rle_nn) {
                        // Break into <= 8192-row chunks for parallel GPU 2-pointer run merge.
                        constexpr uint64_t kRleMergeChunk = 8192ULL;
                        for (uint64_t r0 = pos; r0 < nxt; r0 += kRleMergeChunk) {
                            const uint64_t r1 = std::min<uint64_t>(nxt, r0 + kRleMergeChunk);
                            both_rle_chunks.push_back({r0, r1, ik, id});
                        }
                    } else if (d_rle_nn) {
                        const uint32_t iv_idx = static_cast<uint32_t>(intervals.size());
                        intervals.push_back(
                            {pos, nxt, ik, id, IV_KEY_PACKED_DIST_RLE_NONNULL, {}});
                        if (ks.encoding == TQEX_FIXED_SEG_BITPACKING) {
                            const uint32_t g0 =
                                static_cast<uint32_t>((pos - ks.row_start) / kBpGroupSize);
                            const uint32_t g1 =
                                static_cast<uint32_t>((nxt - 1ULL - ks.row_start) / kBpGroupSize) +
                                1u;
                            constexpr uint32_t kGroupsPerTask = 4u;
                            for (uint32_t g = g0; g < g1; g += kGroupsPerTask) {
                                key_packed_tasks.push_back(
                                    {iv_idx, g, std::min<uint32_t>(g1, g + kGroupsPerTask), 0u});
                            }
                        } else {
                            const uint32_t loc0 = static_cast<uint32_t>(pos - ks.row_start);
                            const uint32_t loc1 = static_cast<uint32_t>(nxt - ks.row_start);
                            constexpr uint32_t kRowsPerTask = 8192u;
                            for (uint32_t lr = loc0; lr < loc1; lr += kRowsPerTask) {
                                key_packed_tasks.push_back(
                                    {iv_idx, lr, std::min<uint32_t>(loc1, lr + kRowsPerTask), 0u});
                            }
                        }
                    } else {
                        // Nullable RLE or BitPacking/Uncompressed distinct segment -> exact row-wise!
                        if (!fallback_ranges.empty() && fallback_ranges.back().second == pos) {
                            fallback_ranges.back().second = nxt;
                        } else {
                            fallback_ranges.push_back({pos, nxt});
                        }
                    }
                }
                pos = nxt;
            }
            if (ke <= pos) ++ik;
            if (de <= pos) ++id;
        }
    }

    // -------------------------------------------------------------------------
    // Build Step 1 worklists for group counts + optional SUM / AVG
    // -------------------------------------------------------------------------
    std::vector<ReduceWorkItem> s1_rle_items;
    std::vector<ReduceWorkItem> s1_uncomp_items;
    std::vector<uint32_t> s1_bp_segs;
    std::vector<uint32_t> s1_bp_prefix;
    uint32_t s1_total_bp_groups = 0u;
    std::vector<std::pair<uint32_t, uint64_t>> s1_host_adds;

    std::vector<MergedStatsRleInterval> s1_merged_rle;
    std::vector<std::pair<uint64_t, uint64_t>> s1_tile_ranges;

    if (!has_sum && !has_avg) {
        for (uint32_t s = 0u; s < ck.num_segs; ++s) {
            const FixedCompSegDesc &seg = ck.h_segs[s];
            if (seg.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
                seg.valid_kind == TQEX_VALID_ALL_NULL) {
                s1_host_adds.push_back({span, static_cast<uint64_t>(seg.row_count)});
            } else if (seg.encoding == TQEX_FIXED_SEG_CONST_VAL &&
                       seg.valid_kind == TQEX_VALID_ALL_VALID) {
                const uint32_t slot = static_cast<uint32_t>(
                    static_cast<uint64_t>(seg.const_val) - static_cast<uint64_t>(min_key));
                s1_host_adds.push_back({slot, static_cast<uint64_t>(seg.row_count)});
            } else if (seg.encoding == TQEX_FIXED_SEG_RLE) {
                constexpr uint32_t kRleChunk = 4096u;
                for (uint32_t off = 0u; off < seg.entry_count; off += kRleChunk) {
                    s1_rle_items.push_back(
                        {s, off, std::min<uint32_t>(seg.entry_count, off + kRleChunk)});
                }
            } else if (seg.encoding == TQEX_FIXED_SEG_BITPACKING) {
                s1_bp_segs.push_back(s);
                s1_bp_prefix.push_back(s1_total_bp_groups);
                s1_total_bp_groups += seg.entry_count;
            } else {
                constexpr uint32_t kRowChunk = 65536u;
                for (uint32_t off = 0u; off < seg.row_count; off += kRowChunk) {
                    s1_uncomp_items.push_back(
                        {s, off, std::min<uint32_t>(seg.row_count, off + kRowChunk)});
                }
            }
        }
    } else if ((!has_sum || cs_comp != nullptr) && (!has_avg || ca_comp != nullptr)) {
        // Multi-column compressed Step 1: split into pure non-null RLE/CONST intervals vs tile intervals
        uint32_t ik = 0u, is_i = 0u, ia_i = 0u;
        uint64_t pos = 0ULL;
        while (pos < row_count && ik < ck.num_segs) {
            const FixedCompSegDesc &ks = ck.h_segs[ik];
            uint64_t nxt = ks.row_start + ks.row_count;
            bool all_rle_nn = IsSegNonNullRleOrConst(ks);
            if (cs_comp) {
                const FixedCompSegDesc &ss = cs_comp->h_segs[is_i];
                nxt = std::min<uint64_t>(nxt, ss.row_start + ss.row_count);
                all_rle_nn = all_rle_nn && IsSegNonNullRleOrConst(ss);
            }
            if (ca_comp) {
                const FixedCompSegDesc &as = ca_comp->h_segs[ia_i];
                nxt = std::min<uint64_t>(nxt, as.row_start + as.row_count);
                all_rle_nn = all_rle_nn && IsSegNonNullRleOrConst(as);
            }
            if (nxt > pos) {
                if (all_rle_nn) {
                    constexpr uint64_t kStatsChunk = 16384ULL;
                    for (uint64_t r0 = pos; r0 < nxt; r0 += kStatsChunk) {
                        const uint64_t r1 = std::min<uint64_t>(nxt, r0 + kStatsChunk);
                        s1_merged_rle.push_back({r0, r1, ik, is_i, ia_i, 0u});
                    }
                } else {
                    if (!s1_tile_ranges.empty() && s1_tile_ranges.back().second == pos) {
                        s1_tile_ranges.back().second = nxt;
                    } else {
                        s1_tile_ranges.push_back({pos, nxt});
                    }
                }
                pos = nxt;
            }
            if (ks.row_start + ks.row_count <= pos) ++ik;
            if (cs_comp && is_i < cs_comp->num_segs &&
                cs_comp->h_segs[is_i].row_start + cs_comp->h_segs[is_i].row_count <= pos) {
                ++is_i;
            }
            if (ca_comp && ia_i < ca_comp->num_segs &&
                ca_comp->h_segs[ia_i].row_start + ca_comp->h_segs[ia_i].row_count <= pos) {
                ++ia_i;
            }
        }
    } else {
        // Mixed COL_FIXED_COMP + COL_FIXED for sum/avg: stream in 1M-row tiles
        s1_tile_ranges.push_back({0ULL, row_count});
    }

    // -------------------------------------------------------------------------
    // Allocate reusable scratch arena buffers under ExecSlotLease (HEAVY lane)
    // -------------------------------------------------------------------------
    const uint8_t kw_tile = FixedCompAutoNarrowWidth(ck);
    const uint8_t dw_tile = FixedCompAutoNarrowWidth(cd);
    const uint8_t sw_tile = cs_comp ? FixedCompAutoNarrowWidth(*cs_comp) : (cs_flat ? cs_flat->width : 8u);
    const uint8_t aw_tile = ca_comp ? FixedCompAutoNarrowWidth(*ca_comp) : (ca_flat ? ca_flat->width : 8u);
    const bool sum_has_valid = (cs_comp && cs_comp->has_null) || (cs_flat && cs_flat->d_valid != nullptr);
    const bool avg_has_valid = (ca_comp && ca_comp->has_null) || (ca_flat && ca_flat->d_valid != nullptr);

    const bool need_tile_buf = (!s1_tile_ranges.empty() || !fallback_ranges.empty());
    const uint32_t tile_cap = need_tile_buf
                                  ? static_cast<uint32_t>(
                                        std::min<uint64_t>(row_count, kFixedCompTileRows))
                                  : 0u;

    uint32_t max_cap = 4096u;
    const uint64_t cap_goal = std::min<uint64_t>(row_count * 2ULL, 1ULL << 26);
    while (max_cap < cap_goal) max_cap <<= 1u;
    const uint64_t max_sub_cap_total = std::min<uint64_t>(
        std::max<uint64_t>(row_count * 2ULL,
                           std::max<uint64_t>(65536ULL, static_cast<uint64_t>(max_cap) / 2ULL)),
        kFixedCompMaxSubCapTotal);
    const uint32_t gather_cap = std::min<uint32_t>(S, std::max<uint32_t>(window, 256u));

    size_t need = Align256(static_cast<size_t>(S) * sizeof(uint64_t)) +               // d_rows
                  Align256(static_cast<size_t>(S) * sizeof(int16_t)) +                // d_slot_to_w
                  Align256(static_cast<size_t>(kFixedCompInlineMaxBatch) * sizeof(uint32_t)) * 3u +
                  Align256(static_cast<size_t>(kFixedCompInlineMaxBatch) * sizeof(uint64_t)) +
                  Align256(static_cast<size_t>(gather_cap) * sizeof(uint32_t)) +
                  Align256(static_cast<size_t>(gather_cap) * sizeof(ResIntDistinctRow)) +
                  Align256(both_rle_chunks.size() * sizeof(BothRleChunkTask)) +
                  Align256(intervals.size() * sizeof(MergedDistInterval)) +
                  Align256(key_packed_tasks.size() * sizeof(KeyPackedWorkTask)) +
                  Align256(s1_rle_items.size() * sizeof(ReduceWorkItem)) +
                  Align256(s1_uncomp_items.size() * sizeof(ReduceWorkItem)) +
                  2u * Align256(s1_bp_segs.size() * sizeof(uint32_t)) +
                  Align256(s1_merged_rle.size() * sizeof(MergedStatsRleInterval)) +
                  Align256(static_cast<size_t>(max_sub_cap_total) * sizeof(uint64_t)) + 8192u;
    if (has_sum) need += (sum_has_valid ? 3u : 2u) * Align256(static_cast<size_t>(S) * sizeof(uint64_t));
    if (has_avg) need += (avg_has_valid ? 3u : 2u) * Align256(static_cast<size_t>(S) * sizeof(uint64_t));
    if (need_tile_buf) {
        need += Align256(static_cast<size_t>(tile_cap) * kw_tile);
        if (ck.has_null) need += Align256(static_cast<size_t>(tile_cap));
        if (!fallback_ranges.empty()) {
            need += Align256(static_cast<size_t>(tile_cap) * dw_tile);
            if (cd.has_null) need += Align256(static_cast<size_t>(tile_cap));
        }
        if (cs_comp && !s1_tile_ranges.empty()) {
            need += Align256(static_cast<size_t>(tile_cap) * sw_tile);
            if (cs_comp->has_null) need += Align256(static_cast<size_t>(tile_cap));
        }
        if (ca_comp && !s1_tile_ranges.empty()) {
            need += Align256(static_cast<size_t>(tile_cap) * aw_tile);
            if (ca_comp->has_null) need += Align256(static_cast<size_t>(tile_cap));
        }
    }

    const size_t need_hmeta =
        Align256(static_cast<size_t>(S) * sizeof(uint64_t)) +
        Align256(static_cast<size_t>(S) * sizeof(int16_t)) +
        Align256(static_cast<size_t>(kFixedCompInlineMaxBatch) * sizeof(uint32_t)) * 3u +
        Align256(static_cast<size_t>(kFixedCompInlineMaxBatch) * sizeof(uint64_t)) + 4096u;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, need);
    if (!sc || !sc.Ensure(need, need_hmeta)) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint64_t *d_rows = ba.Alloc<uint64_t>(S);
    int64_t *d_sum_hi = has_sum ? ba.Alloc<int64_t>(S) : nullptr;
    int64_t *d_sum_lo = has_sum ? ba.Alloc<int64_t>(S) : nullptr;
    uint64_t *d_sum_n = (has_sum && sum_has_valid) ? ba.Alloc<uint64_t>(S) : nullptr;
    int64_t *d_avg_hi = has_avg ? ba.Alloc<int64_t>(S) : nullptr;
    int64_t *d_avg_lo = has_avg ? ba.Alloc<int64_t>(S) : nullptr;
    uint64_t *d_avg_n = (has_avg && avg_has_valid) ? ba.Alloc<uint64_t>(S) : nullptr;
    int16_t *d_slot_to_w = ba.Alloc<int16_t>(S);
    uint32_t *d_sub_off = ba.Alloc<uint32_t>(kFixedCompInlineMaxBatch);
    uint32_t *d_sub_cap = ba.Alloc<uint32_t>(kFixedCompInlineMaxBatch);
    uint64_t *d_w_dist = ba.Alloc<uint64_t>(kFixedCompInlineMaxBatch);
    uint32_t *d_zero_seen = ba.Alloc<uint32_t>(kFixedCompInlineMaxBatch);
    uint32_t *d_top_slots = ba.Alloc<uint32_t>(gather_cap);
    ResIntDistinctRow *d_top_out = ba.Alloc<ResIntDistinctRow>(gather_cap);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
    BothRleChunkTask *d_both_rle =
        both_rle_chunks.empty() ? nullptr : ba.Alloc<BothRleChunkTask>(both_rle_chunks.size());
    MergedDistInterval *d_intervals =
        intervals.empty() ? nullptr : ba.Alloc<MergedDistInterval>(intervals.size());
    KeyPackedWorkTask *d_kp_tasks =
        key_packed_tasks.empty() ? nullptr : ba.Alloc<KeyPackedWorkTask>(key_packed_tasks.size());
    ReduceWorkItem *d_s1_rle =
        s1_rle_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(s1_rle_items.size());
    ReduceWorkItem *d_s1_uncomp =
        s1_uncomp_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(s1_uncomp_items.size());
    uint32_t *d_s1_bp_segs = s1_bp_segs.empty() ? nullptr : ba.Alloc<uint32_t>(s1_bp_segs.size());
    uint32_t *d_s1_bp_pref =
        s1_bp_prefix.empty() ? nullptr : ba.Alloc<uint32_t>(s1_bp_prefix.size());
    MergedStatsRleInterval *d_s1_mrle =
        s1_merged_rle.empty() ? nullptr : ba.Alloc<MergedStatsRleInterval>(s1_merged_rle.size());

    void *d_tile_k = need_tile_buf ? ba.Alloc<uint8_t>(static_cast<size_t>(tile_cap) * kw_tile) : nullptr;
    uint8_t *d_tile_kv = (need_tile_buf && ck.has_null) ? ba.Alloc<uint8_t>(tile_cap) : nullptr;
    void *d_tile_d = (!fallback_ranges.empty())
                         ? ba.Alloc<uint8_t>(static_cast<size_t>(tile_cap) * dw_tile)
                         : nullptr;
    uint8_t *d_tile_dv = (!fallback_ranges.empty() && cd.has_null) ? ba.Alloc<uint8_t>(tile_cap) : nullptr;
    void *d_tile_s = (cs_comp && !s1_tile_ranges.empty())
                         ? ba.Alloc<uint8_t>(static_cast<size_t>(tile_cap) * sw_tile)
                         : nullptr;
    uint8_t *d_tile_sv =
        (cs_comp && !s1_tile_ranges.empty() && cs_comp->has_null) ? ba.Alloc<uint8_t>(tile_cap) : nullptr;
    void *d_tile_a = (ca_comp && !s1_tile_ranges.empty())
                         ? ba.Alloc<uint8_t>(static_cast<size_t>(tile_cap) * aw_tile)
                         : nullptr;
    uint8_t *d_tile_av =
        (ca_comp && !s1_tile_ranges.empty() && ca_comp->has_null) ? ba.Alloc<uint8_t>(tile_cap) : nullptr;
    uint64_t *d_val_sets = ba.Alloc<uint64_t>(max_sub_cap_total);

    if (!d_rows || !d_slot_to_w || !d_sub_off || !d_sub_cap || !d_w_dist || !d_zero_seen ||
        !d_top_slots || !d_top_out || !d_retry || !d_val_sets) {
        return -1;
    }

    const uint64_t *d_sum_n_eff = has_sum ? (d_sum_n ? d_sum_n : d_rows) : nullptr;
    const uint64_t *d_avg_n_eff = has_avg ? (d_avg_n ? d_avg_n : d_rows) : nullptr;

    // Zero Step 1 accumulators
    if (hipMemsetAsync(d_rows, 0, static_cast<size_t>(S) * sizeof(uint64_t), stream) != hipSuccess)
        return -1;
    if (has_sum) {
        if (hipMemsetAsync(d_sum_hi, 0, static_cast<size_t>(S) * sizeof(int64_t), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_sum_lo, 0, static_cast<size_t>(S) * sizeof(int64_t), stream) !=
                hipSuccess ||
            (d_sum_n && hipMemsetAsync(d_sum_n, 0, static_cast<size_t>(S) * sizeof(uint64_t),
                                       stream) != hipSuccess)) {
            return -1;
        }
    }
    if (has_avg) {
        if (hipMemsetAsync(d_avg_hi, 0, static_cast<size_t>(S) * sizeof(int64_t), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_avg_lo, 0, static_cast<size_t>(S) * sizeof(int64_t), stream) !=
                hipSuccess ||
            (d_avg_n && hipMemsetAsync(d_avg_n, 0, static_cast<size_t>(S) * sizeof(uint64_t),
                                       stream) != hipSuccess)) {
            return -1;
        }
    }

    // Execute Step 1: dense group row counts (+ optional SUM/AVG)
    if (!has_sum && !has_avg) {
        if (!s1_rle_items.empty()) {
            if (hipMemcpyAsync(d_s1_rle, s1_rle_items.data(),
                               s1_rle_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
            const uint32_t g = std::min<uint32_t>(static_cast<uint32_t>(s1_rle_items.size()), 2048u);
            FixedCompCountRleKernel<0><<<g, 256, 0, stream>>>(
                ck.d_segs, ck.d_payload, ck.d_valid_bits, ck.d_rle_prefix, d_s1_rle,
                static_cast<uint32_t>(s1_rle_items.size()), min_key, 0, 0LL, d_rows, nullptr, 0u,
                nullptr, 0u, 0u, d_rows + span, nullptr);
        }
        if (!s1_bp_segs.empty()) {
            if (hipMemcpyAsync(d_s1_bp_segs, s1_bp_segs.data(), s1_bp_segs.size() * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(d_s1_bp_pref, s1_bp_prefix.data(),
                               s1_bp_prefix.size() * sizeof(uint32_t), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
            const uint32_t g = std::min<uint32_t>(s1_total_bp_groups, 4096u);
            FixedCompCountBpKernel<0><<<g, 256, 0, stream>>>(
                ck.d_segs, ck.d_payload, ck.d_valid_bits, d_s1_bp_segs, d_s1_bp_pref,
                static_cast<uint32_t>(s1_bp_segs.size()), s1_total_bp_groups, min_key, 0, 0LL,
                d_rows, nullptr, 0u, nullptr, 0u, 0u, d_rows + span, nullptr);
        }
        if (!s1_uncomp_items.empty()) {
            if (hipMemcpyAsync(d_s1_uncomp, s1_uncomp_items.data(),
                               s1_uncomp_items.size() * sizeof(ReduceWorkItem),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const uint32_t g =
                std::min<uint32_t>(static_cast<uint32_t>(s1_uncomp_items.size()), 2048u);
            FixedCompCountUncompKernel<0><<<g, 256, 0, stream>>>(
                ck.d_segs, ck.d_payload, ck.d_valid_bits, d_s1_uncomp,
                static_cast<uint32_t>(s1_uncomp_items.size()), min_key, 0, 0LL, d_rows, nullptr, 0u,
                nullptr, 0u, 0u, d_rows + span, nullptr);
        }
    } else {
        if (!s1_merged_rle.empty()) {
            if (hipMemcpyAsync(d_s1_mrle, s1_merged_rle.data(),
                               s1_merged_rle.size() * sizeof(MergedStatsRleInterval),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const uint32_t nch = static_cast<uint32_t>(s1_merged_rle.size());
            const uint32_t g = std::min<uint32_t>((nch + 255u) / 256u, 2048u);
            const FixedCompSegDesc *s_segs = cs_comp ? cs_comp->d_segs : nullptr;
            const uint8_t *s_pay = cs_comp ? cs_comp->d_payload : nullptr;
            const uint32_t *s_pref = cs_comp ? cs_comp->d_rle_prefix : nullptr;
            const FixedCompSegDesc *a_segs = ca_comp ? ca_comp->d_segs : nullptr;
            const uint8_t *a_pay = ca_comp ? ca_comp->d_payload : nullptr;
            const uint32_t *a_pref = ca_comp ? ca_comp->d_rle_prefix : nullptr;
            if (has_sum && has_avg) {
                MergedRleGroupStatsKernel<true, true><<<g, 256, 0, stream>>>(
                    ck.d_segs, ck.d_payload, ck.d_rle_prefix, min_key, s_segs, s_pay, s_pref,
                    a_segs, a_pay, a_pref, d_s1_mrle, nch, d_rows, d_sum_hi, d_sum_lo, d_sum_n,
                    d_avg_hi, d_avg_lo, d_avg_n);
            } else if (has_sum) {
                MergedRleGroupStatsKernel<true, false><<<g, 256, 0, stream>>>(
                    ck.d_segs, ck.d_payload, ck.d_rle_prefix, min_key, s_segs, s_pay, s_pref,
                    a_segs, a_pay, a_pref, d_s1_mrle, nch, d_rows, d_sum_hi, d_sum_lo, d_sum_n,
                    d_avg_hi, d_avg_lo, d_avg_n);
            } else {
                MergedRleGroupStatsKernel<false, true><<<g, 256, 0, stream>>>(
                    ck.d_segs, ck.d_payload, ck.d_rle_prefix, min_key, s_segs, s_pay, s_pref,
                    a_segs, a_pay, a_pref, d_s1_mrle, nch, d_rows, d_sum_hi, d_sum_lo, d_sum_n,
                    d_avg_hi, d_avg_lo, d_avg_n);
            }
        }
        for (const auto &rng : s1_tile_ranges) {
            for (uint64_t r0 = rng.first; r0 < rng.second; r0 += tile_cap) {
                const uint32_t tn =
                    static_cast<uint32_t>(std::min<uint64_t>(tile_cap, rng.second - r0));
                if (UnpackFixedCompTile(ck, r0, tn, kw_tile, d_tile_k, d_tile_kv, stream) != 0)
                    return -1;
                const void *sd = nullptr;
                const uint8_t *sv = nullptr;
                uint64_t s_off = 0ULL;
                if (cs_comp) {
                    if (UnpackFixedCompTile(*cs_comp, r0, tn, sw_tile, d_tile_s, d_tile_sv,
                                            stream) != 0) {
                        return -1;
                    }
                    sd = d_tile_s;
                    sv = d_tile_sv;
                } else if (cs_flat) {
                    sd = cs_flat->d_data;
                    sv = cs_flat->d_valid;
                    s_off = r0;
                }
                const void *ad = nullptr;
                const uint8_t *av = nullptr;
                uint64_t a_off = 0ULL;
                if (ca_comp) {
                    if (UnpackFixedCompTile(*ca_comp, r0, tn, aw_tile, d_tile_a, d_tile_av,
                                            stream) != 0) {
                        return -1;
                    }
                    ad = d_tile_a;
                    av = d_tile_av;
                } else if (ca_flat) {
                    ad = ca_flat->d_data;
                    av = ca_flat->d_valid;
                    a_off = r0;
                }
                const unsigned tblks =
                    static_cast<unsigned>(std::min<uint32_t>((tn + 255u) / 256u, 1024u));
                if (has_sum && has_avg) {
                    DenseGroupStatsTileKernel<true, true><<<tblks, 256, 0, stream>>>(
                        d_tile_k, kw_tile, d_tile_kv, min_key, span, sd, sw_tile, sv, ad, aw_tile,
                        av, 0ULL, s_off, a_off, tn, d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi,
                        d_avg_lo, d_avg_n);
                } else if (has_sum) {
                    DenseGroupStatsTileKernel<true, false><<<tblks, 256, 0, stream>>>(
                        d_tile_k, kw_tile, d_tile_kv, min_key, span, sd, sw_tile, sv, ad, aw_tile,
                        av, 0ULL, s_off, a_off, tn, d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi,
                        d_avg_lo, d_avg_n);
                } else {
                    DenseGroupStatsTileKernel<false, true><<<tblks, 256, 0, stream>>>(
                        d_tile_k, kw_tile, d_tile_kv, min_key, span, sd, sw_tile, sv, ad, aw_tile,
                        av, 0ULL, s_off, a_off, tn, d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi,
                        d_avg_lo, d_avg_n);
                }
            }
        }
    }

    // Upload Step 2 interval metadata ONCE on the same stream before syncing Step 1!
    if (!both_rle_chunks.empty()) {
        if (hipMemcpyAsync(d_both_rle, both_rle_chunks.data(),
                           both_rle_chunks.size() * sizeof(BothRleChunkTask),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
    }
    if (!intervals.empty()) {
        if (hipMemcpyAsync(d_intervals, intervals.data(),
                           intervals.size() * sizeof(MergedDistInterval), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
    }
    if (!key_packed_tasks.empty()) {
        if (hipMemcpyAsync(d_kp_tasks, key_packed_tasks.data(),
                           key_packed_tasks.size() * sizeof(KeyPackedWorkTask),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
    }

    uint64_t *h_rows = reinterpret_cast<uint64_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_rows, d_rows, static_cast<size_t>(S) * sizeof(uint64_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    // Apply O(1) host-folded CONST segment row counts (only present when !has_sum && !has_avg)
    for (const auto &kv : s1_host_adds) {
        if (kv.first < S) h_rows[kv.first] += kv.second;
    }

    std::vector<uint32_t> active;
    active.reserve(std::min<uint32_t>(S, 16384u));
    for (uint32_t s = 0u; s < S; ++s) {
        if (h_rows[s] > 0ULL) active.push_back(s);
    }
    if (active.empty()) {
        *written = 0u;
        return 0;
    }

    const uint32_t num_active = static_cast<uint32_t>(active.size());
    const unsigned take = std::min<unsigned>(window, num_active);

    auto cmp_rows = [&](uint32_t a, uint32_t b) {
        if (h_rows[a] != h_rows[b]) return h_rows[a] > h_rows[b];
        return a < b;
    };

    const size_t off_slot_map = Align256(static_cast<size_t>(S) * sizeof(uint64_t));
    const size_t off_sub_off = off_slot_map + Align256(static_cast<size_t>(S) * sizeof(int16_t));
    const size_t off_sub_cap =
        off_sub_off + Align256(static_cast<size_t>(kFixedCompInlineMaxBatch) * sizeof(uint32_t));
    const size_t off_w_dist =
        off_sub_cap + Align256(static_cast<size_t>(kFixedCompInlineMaxBatch) * sizeof(uint32_t));
    const size_t off_zero_seen =
        off_w_dist + Align256(static_cast<size_t>(kFixedCompInlineMaxBatch) * sizeof(uint64_t));
    const size_t off_retry =
        off_zero_seen + Align256(static_cast<size_t>(kFixedCompInlineMaxBatch) * sizeof(uint32_t));

    int16_t *h_slot_to_w = reinterpret_cast<int16_t *>(sc.h_meta() + off_slot_map);
    uint32_t *h_sub_off = reinterpret_cast<uint32_t *>(sc.h_meta() + off_sub_off);
    uint32_t *h_sub_cap = reinterpret_cast<uint32_t *>(sc.h_meta() + off_sub_cap);
    uint64_t *h_w_dist = reinterpret_cast<uint64_t *>(sc.h_meta() + off_w_dist);
    uint32_t *h_zero_seen = reinterpret_cast<uint32_t *>(sc.h_meta() + off_zero_seen);
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + off_retry);

    const bool dist_has_work =
        (!both_rle_chunks.empty() || !key_packed_tasks.empty() || !fallback_ranges.empty());

    // Runs per-segment RLE-aware inline distinct across all 3 interval classes for a batch of <=256 groups.
    auto RunInlineDistinctBatch = [&](const std::vector<uint32_t> &batch_slots,
                                      const std::vector<uint32_t> &batch_caps,
                                      uint64_t total_sub_cap,
                                      std::vector<uint64_t> &out_dist) -> int {
        const uint32_t num_w = static_cast<uint32_t>(batch_slots.size());
        if (!dist_has_work) {
            out_dist.assign(num_w, 0ULL);
            return 0;
        }
        std::memset(h_slot_to_w, 0xFF, static_cast<size_t>(S) * sizeof(int16_t));
        uint32_t cur_off = 0u;
        for (uint32_t w = 0u; w < num_w; ++w) {
            h_slot_to_w[batch_slots[w]] = static_cast<int16_t>(w);
            h_sub_off[w] = cur_off;
            h_sub_cap[w] = batch_caps[w];
            cur_off += batch_caps[w];
        }

        if (hipMemcpyAsync(d_slot_to_w, h_slot_to_w, static_cast<size_t>(S) * sizeof(int16_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_sub_off, h_sub_off, static_cast<size_t>(num_w) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_sub_cap, h_sub_cap, static_cast<size_t>(num_w) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_w_dist, 0, static_cast<size_t>(num_w) * sizeof(uint64_t), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_zero_seen, 0, static_cast<size_t>(num_w) * sizeof(uint32_t), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_val_sets, 0, static_cast<size_t>(total_sub_cap) * sizeof(uint64_t),
                           stream) != hipSuccess) {
            return -1;
        }

        // Class 1: Both key & distinct segments are non-null RLE/CONST -> 2-pointer run merge!
        if (!both_rle_chunks.empty()) {
            const uint32_t nch = static_cast<uint32_t>(both_rle_chunks.size());
            const uint32_t g = std::min<uint32_t>((nch + 255u) / 256u, 2048u);
            GroupedDistBothRleKernel<<<g, 256, 0, stream>>>(
                ck.d_segs, ck.d_payload, ck.d_rle_prefix, min_key, cd.d_segs, cd.d_payload,
                cd.d_rle_prefix, d_both_rle, nch, d_slot_to_w, d_sub_off, d_sub_cap, num_w,
                d_val_sets, d_w_dist, d_zero_seen, d_retry);
        }

        // Class 2: Packed/uncompressed/nullable key + non-null RLE/CONST distinct -> SMEM dedup!
        if (!key_packed_tasks.empty()) {
            const uint32_t nt = static_cast<uint32_t>(key_packed_tasks.size());
            const uint32_t g = std::min<uint32_t>(nt, 4096u);
            GroupedDistKeyPackedDistRleKernel<<<g, 256, 0, stream>>>(
                ck.d_segs, ck.d_payload, ck.d_valid_bits, ck.d_rle_prefix, min_key, span, cd.d_segs,
                cd.d_payload, cd.d_rle_prefix, d_intervals, d_kp_tasks, nt, d_slot_to_w, d_sub_off,
                d_sub_cap, num_w, d_val_sets, d_w_dist, d_zero_seen, d_retry);
        }

        // Class 3: Nullable RLE or BitPacking/Uncompressed distinct -> exact row-by-row tile!
        for (const auto &rng : fallback_ranges) {
            for (uint64_t r0 = rng.first; r0 < rng.second; r0 += tile_cap) {
                const uint32_t tn =
                    static_cast<uint32_t>(std::min<uint64_t>(tile_cap, rng.second - r0));
                if (UnpackFixedCompTile(ck, r0, tn, kw_tile, d_tile_k, d_tile_kv, stream) != 0 ||
                    UnpackFixedCompTile(cd, r0, tn, dw_tile, d_tile_d, d_tile_dv, stream) != 0) {
                    return -1;
                }
                const uint32_t tblks = std::min<uint32_t>((tn + 255u) / 256u, 2048u);
                GroupedDistTileRowwiseKernel<<<tblks, 256, 0, stream>>>(
                    d_tile_k, kw_tile, d_tile_kv, min_key, span, d_tile_d, dw_tile, d_tile_dv, tn,
                    d_slot_to_w, d_sub_off, d_sub_cap, num_w, d_val_sets, d_w_dist, d_zero_seen,
                    d_retry);
            }
        }

        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_w_dist, d_w_dist, static_cast<size_t>(num_w) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_zero_seen, d_zero_seen, static_cast<size_t>(num_w) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (*h_retry != 0u) return 1;
        out_dist.resize(num_w);
        for (uint32_t w = 0u; w < num_w; ++w) {
            out_dist[w] = h_w_dist[w] + (h_zero_seen[w] ? 1ULL : 0ULL);
        }
        return 0;
    };

    auto EmitWinners = [&](const std::vector<uint32_t> &win_slots,
                           const std::vector<uint64_t> &win_dists) -> int {
        const uint32_t nwin = static_cast<uint32_t>(win_slots.size());
        if (!has_sum && !has_avg) {
            for (uint32_t i = 0u; i < nwin; ++i) {
                const uint32_t s = win_slots[i];
                ResIntDistinctRow r{};
                if (s == span) {
                    r.key = 0;
                    r.key_is_null = 1;
                } else {
                    r.key = static_cast<int64_t>(static_cast<uint64_t>(min_key) +
                                                 static_cast<uint64_t>(s));
                    r.key_is_null = 0;
                }
                r.rows = h_rows[s];
                r.distinct = win_dists[i];
                out[i] = r;
            }
            *written = nwin;
            return 0;
        }
        uint32_t *h_slots = reinterpret_cast<uint32_t *>(sc.h_meta() + off_slot_map);
        for (uint32_t i = 0u; i < nwin; ++i) h_slots[i] = win_slots[i];
        if (hipMemcpyAsync(d_top_slots, h_slots, static_cast<size_t>(nwin) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        FixedCompIntDistinctGatherKernel<<<(nwin + 255u) / 256u, 256, 0, stream>>>(
            d_top_slots, nwin, min_key, span, d_rows, d_sum_hi, d_sum_lo, d_sum_n_eff, d_avg_hi,
            d_avg_lo, d_avg_n_eff, d_top_out);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(out, d_top_out, static_cast<size_t>(nwin) * sizeof(ResIntDistinctRow),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        for (uint32_t i = 0u; i < nwin; ++i) out[i].distinct = win_dists[i];
        *written = nwin;
        return 0;
    };

    const uint64_t l2_batch_slots = std::min<uint64_t>(
        max_sub_cap_total,
        std::max<uint64_t>(4ULL << 20, (GetDeviceL2BytesFixedComp() * 7ULL) / (8ULL * sizeof(uint64_t))));

    // Case A: ORDER BY COUNT(*) DESC
    if (order_by_count_star != 0) {
        std::partial_sort(active.begin(), active.begin() + take, active.end(), cmp_rows);
        std::vector<uint32_t> cand_slots(active.begin(), active.begin() + take);
        std::vector<uint64_t> win_dists(cand_slots.size(), 0ULL);

        auto solve_range = [&](size_t s0, size_t s1, CompSubCapMode mode,
                               uint64_t cap_budget) -> int {
            size_t p = s0;
            while (p < s1) {
                std::vector<uint32_t> bs;
                std::vector<uint32_t> bc;
                uint64_t bsum = 0ULL;
                const size_t bp0 = p;
                while (p < s1 && bs.size() < kFixedCompInlineMaxBatch) {
                    const uint32_t c = CalcCompInlineSubCap(h_rows[cand_slots[p]], mode);
                    if (c > max_sub_cap_total) return 1;
                    if (!bs.empty() && bsum + c > cap_budget) break;
                    bs.push_back(cand_slots[p]);
                    bc.push_back(c);
                    bsum += c;
                    ++p;
                }
                if (bs.empty()) return 1;
                std::vector<uint64_t> bd;
                const int rc = RunInlineDistinctBatch(bs, bc, bsum, bd);
                if (rc != 0) return rc;
                for (size_t j = 0u; j < bs.size(); ++j) win_dists[bp0 + j] = bd[j];
            }
            return 0;
        };

        int rc = solve_range(0u, cand_slots.size(), CompSubCapMode::kOptimistic, l2_batch_slots);
        if (rc < 0) return -1;
        if (rc > 0) {
            rc = solve_range(0u, cand_slots.size(), CompSubCapMode::kTight, max_sub_cap_total);
            if (rc < 0) return -1;
        }
        if (rc > 0) {
            rc = solve_range(0u, cand_slots.size(), CompSubCapMode::kSafe, max_sub_cap_total);
            if (rc != 0) return rc;
        }
        return EmitWinners(cand_slots, win_dists);
    }

    // Case B: ORDER BY COUNT(DISTINCT x) DESC (exact iterative upper-bound L2 batching)
    constexpr int kMaxRounds = 8;
    const uint32_t max_examine =
        std::min<uint32_t>(num_active, static_cast<uint32_t>(kMaxRounds) * kFixedCompInlineMaxBatch + 1u);
    std::partial_sort(active.begin(), active.begin() + max_examine, active.end(), cmp_rows);

    struct ComputedGroup {
        uint32_t slot;
        uint64_t distinct;
    };
    auto cmp_comp = [](const ComputedGroup &a, const ComputedGroup &b) {
        if (a.distinct != b.distinct) return a.distinct > b.distinct;
        return a.slot < b.slot;
    };

    std::vector<ComputedGroup> computed;
    computed.reserve(max_examine);
    uint32_t next_idx = 0u;
    uint64_t d_cut = 0ULL;
    bool solved = false;

    for (int round = 0; round < kMaxRounds; ++round) {
        if (computed.size() >= take && (next_idx >= num_active || h_rows[active[next_idx]] < d_cut)) {
            solved = true;
            break;
        }
        if (next_idx >= num_active) {
            solved = true;
            break;
        }

        auto pack_batch = [&](CompSubCapMode mode, uint64_t budget_slots,
                              std::vector<uint32_t> &bs, std::vector<uint32_t> &bc,
                              uint64_t &bsum) {
            bs.clear();
            bc.clear();
            bsum = 0ULL;
            uint32_t idx = next_idx;
            while (idx < num_active && bs.size() < kFixedCompInlineMaxBatch) {
                const uint32_t s = active[idx];
                const uint64_t r = h_rows[s];
                if (computed.size() >= take && r < d_cut) break;
                const uint32_t c = CalcCompInlineSubCap(r, mode);
                if (c > max_sub_cap_total) break;
                if (!bs.empty() && bsum + c > budget_slots) break;
                bs.push_back(s);
                bc.push_back(c);
                bsum += c;
                ++idx;
            }
        };

        std::vector<uint32_t> b_slots, b_caps;
        uint64_t b_sum = 0ULL;
        std::vector<uint64_t> b_dist;
        pack_batch(CompSubCapMode::kOptimistic, l2_batch_slots, b_slots, b_caps, b_sum);
        if (b_slots.empty()) return 1;
        int rc = RunInlineDistinctBatch(b_slots, b_caps, b_sum, b_dist);
        if (rc < 0) return -1;
        if (rc != 0) {
            pack_batch(CompSubCapMode::kTight, max_sub_cap_total, b_slots, b_caps, b_sum);
            if (b_slots.empty()) return 1;
            rc = RunInlineDistinctBatch(b_slots, b_caps, b_sum, b_dist);
            if (rc < 0) return -1;
            if (rc != 0) {
                pack_batch(CompSubCapMode::kSafe, max_sub_cap_total, b_slots, b_caps, b_sum);
                if (b_slots.empty()) return 1;
                rc = RunInlineDistinctBatch(b_slots, b_caps, b_sum, b_dist);
                if (rc != 0) return rc;
            }
        }
        next_idx += static_cast<uint32_t>(b_slots.size());
        for (size_t i = 0u; i < b_slots.size(); ++i) {
            computed.push_back({b_slots[i], b_dist[i]});
        }
        if (computed.size() >= take) {
            std::nth_element(computed.begin(), computed.begin() + (take - 1u), computed.end(),
                             cmp_comp);
            d_cut = computed[take - 1u].distinct;
        }
    }

    if (!solved && computed.size() >= take &&
        (next_idx >= num_active || h_rows[active[next_idx]] < d_cut)) {
        solved = true;
    }
    if (!solved) return 1;

    std::partial_sort(computed.begin(), computed.begin() + take, computed.end(), cmp_comp);
    std::vector<uint32_t> win_slots(take);
    std::vector<uint64_t> win_dists(take);
    for (unsigned i = 0u; i < take; ++i) {
        win_slots[i] = computed[i].slot;
        win_dists[i] = computed[i].distinct;
    }
    return EmitWinners(win_slots, win_dists);
}

} // namespace tqex_gpu_store_internal

namespace tqex_gpu_store_internal {
namespace {
__global__ void WarmupFixedCompNoopKernel() {}
} // namespace
void WarmupFixedCompModule(hipStream_t stream) {
    WarmupFixedCompNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tqex_gpu_store_internal
