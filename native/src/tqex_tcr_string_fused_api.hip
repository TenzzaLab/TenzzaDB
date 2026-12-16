// SPDX-License-Identifier: Apache-2.0
// Coarse-grained reusable TileLang-backed fused string TCR GPU operators:
//   1. tqex_tl_string_distinct_v1 : exact streaming COUNT(DISTINCT varchar)
//   2. tqex_tl_string_key_agg_v1  : fused [host-extract|identity] + AVG(len) + COUNT(*)
//                                   + lock-free MIN(str) + HAVING + Top-N
// Zero LibTorch dependency; compiles identically for NVIDIA CUDA and AMD ROCm HIP.
#include "tqex_tcr_fused_c_api.h"
#include "tqex_tl_tcr_generated.hpp"
#include "tqex_fast_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {
using namespace tqex_tcr_fused;
using U64 = unsigned long long;

__device__ __forceinline__ bool VolatileBytesEq(const uint8_t *a, const volatile uint8_t *b,
                                                uint32_t len) {
    for (uint32_t i = 0; i < len; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

__device__ __forceinline__ int VolatileBytesCmp(const uint8_t *a, uint32_t la,
                                                const volatile uint8_t *b, uint32_t lb) {
    const uint32_t common = la < lb ? la : lb;
    for (uint32_t i = 0; i < common; ++i) {
        const uint8_t x = a[i];
        const uint8_t y = b[i];
        if (x != y) return int(x) - int(y);
    }
    return (la > lb) - (la < lb);
}

// Coherent 8-byte word equality for 8-byte-aligned volatile GPU pool strings (CUDA & AMD ROCm safe).
__device__ __forceinline__ bool VolatileWordBytesEq(const uint8_t *a, const volatile uint8_t *b,
                                                    uint32_t len) {
    uint32_t i = 0;
    const auto *vb = reinterpret_cast<const volatile uint64_t *>(b);
    for (; i + 8u <= len; i += 8u) {
        uint64_t wa;
        __builtin_memcpy(&wa, a + i, 8);
        if (wa != vb[i >> 3]) return false;
    }
    for (; i < len; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

// ============================================================================
// 0. Portable GPU Prefix Sum (<= 65,536 rows) & Shared FSST Slot Helpers
// ============================================================================
__global__ void BlockScanU32Kernel(const uint32_t *__restrict__ lens,
                                   uint32_t *__restrict__ ends,
                                   uint32_t *__restrict__ blk_sums,
                                   uint32_t rows) {
    __shared__ uint32_t s[256];
    const uint32_t tx = threadIdx.x;
    const uint32_t i = blockIdx.x * 256u + tx;
    const uint32_t v = (i < rows) ? lens[i] : 0u;
    s[tx] = v;
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint32_t add = (tx >= off) ? s[tx - off] : 0u;
        __syncthreads();
        s[tx] += add;
        __syncthreads();
    }
    if (i < rows) ends[i] = s[tx] - v;
    if (tx == 255u) blk_sums[blockIdx.x] = s[255u];
}

__global__ void FinishScanU32Kernel(uint32_t *__restrict__ ends,
                                    const uint32_t *__restrict__ blk_sums,
                                    uint32_t rows, uint32_t num_blocks) {
    __shared__ uint32_t b[256];
    const uint32_t tx = threadIdx.x;
    const uint32_t bv = (tx < num_blocks) ? blk_sums[tx] : 0u;
    b[tx] = bv;
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint32_t add = (tx >= off) ? b[tx - off] : 0u;
        __syncthreads();
        b[tx] += add;
        __syncthreads();
    }
    const uint32_t blk_off = b[blockIdx.x] - blk_sums[blockIdx.x];
    const uint32_t i = blockIdx.x * 256u + tx;
    if (i < rows) ends[i] += blk_off;
    if (i == rows - 1u) ends[rows] = b[num_blocks - 1u];
}

struct FsstView {
    uint8_t *cbytes = nullptr;
    uint32_t *coffs = nullptr;
    uint32_t *clens = nullptr;
    uint32_t *weights = nullptr;
    uint64_t *sym_table = nullptr;
    uint8_t *sym_len = nullptr;
    uint32_t *blk_seg = nullptr;
    uint32_t *blk_rstart = nullptr;
    uint32_t *blk_rend = nullptr;
};

static size_t FsstSlotAlignedBytes() {
    auto a64 = [](size_t x) { return (x + 63u) & ~size_t(63u); };
    return a64(kFsstMaxCBytes) +
           3u * a64(kFsstMaxRows * sizeof(uint32_t)) +
           a64(kFsstMaxSegs * 256u * sizeof(uint64_t)) +
           a64(kFsstMaxSegs * 256u) +
           3u * a64(kFsstMaxBlocks * sizeof(uint32_t));
}

static FsstView CarveFsstView(uint8_t *base) {
    auto a64 = [](size_t x) { return (x + 63u) & ~size_t(63u); };
    FsstView v{};
    v.cbytes = base; base += a64(kFsstMaxCBytes);
    v.coffs = reinterpret_cast<uint32_t *>(base); base += a64(kFsstMaxRows * sizeof(uint32_t));
    v.clens = reinterpret_cast<uint32_t *>(base); base += a64(kFsstMaxRows * sizeof(uint32_t));
    v.weights = reinterpret_cast<uint32_t *>(base); base += a64(kFsstMaxRows * sizeof(uint32_t));
    v.sym_table = reinterpret_cast<uint64_t *>(base); base += a64(kFsstMaxSegs * 256u * sizeof(uint64_t));
    v.sym_len = base; base += a64(kFsstMaxSegs * 256u);
    v.blk_seg = reinterpret_cast<uint32_t *>(base); base += a64(kFsstMaxBlocks * sizeof(uint32_t));
    v.blk_rstart = reinterpret_cast<uint32_t *>(base); base += a64(kFsstMaxBlocks * sizeof(uint32_t));
    v.blk_rend = reinterpret_cast<uint32_t *>(base);
    return v;
}

static void ExportFsstBatchSlot(const FsstView &v, FsstBatchSlot *out) {
    out->cbytes = v.cbytes;
    out->coffs = v.coffs;
    out->clens = v.clens;
    out->weights = v.weights;
    out->sym_table = v.sym_table;
    out->sym_len = v.sym_len;
    out->blk_seg = v.blk_seg;
    out->blk_rstart = v.blk_rstart;
    out->blk_rend = v.blk_rend;
}

static int CopyFsstSlotH2D(const FsstView &h, const FsstView &d, unsigned rows, unsigned cbyte_len,
                           unsigned num_segs, unsigned num_blocks, bool copy_weights,
                           hipStream_t stream) {
    if (cbyte_len > 0 &&
        hipMemcpyAsync(d.cbytes, h.cbytes, cbyte_len, hipMemcpyHostToDevice, stream) != hipSuccess)
        return -1;
    if (hipMemcpyAsync(d.coffs, h.coffs, size_t(rows) * sizeof(uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d.clens, h.clens, size_t(rows) * sizeof(uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
        (copy_weights &&
         hipMemcpyAsync(d.weights, h.weights, size_t(rows) * sizeof(uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess) ||
        hipMemcpyAsync(d.sym_table, h.sym_table, size_t(num_segs) * 256u * sizeof(uint64_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d.sym_len, h.sym_len, size_t(num_segs) * 256u, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d.blk_seg, h.blk_seg, size_t(num_blocks) * sizeof(uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d.blk_rstart, h.blk_rstart, size_t(num_blocks) * sizeof(uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d.blk_rend, h.blk_rend, size_t(num_blocks) * sizeof(uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess)
        return -1;
    return 0;
}

// Launch TileLang FSST length measure -> portable GPU prefix-sum -> TileLang FSST batch decode.
static int LaunchFsstDecodeToVram(const FsstView &d, uint32_t *d_lens, uint32_t *d_blk_sums,
                                  uint32_t *d_out_ends, uint8_t *d_out_bytes,
                                  unsigned rows, unsigned cbyte_len, unsigned num_segs,
                                  unsigned num_blocks, hipStream_t stream) {
    tcr_fused_fsst_strlen_batch_kernel<<<num_blocks, 256, kSmem_tcr_fused_fsst_strlen_batch, stream>>>(
        d.blk_rend, d.blk_rstart, d.blk_seg, d.cbytes, d.clens, d.coffs,
        d_lens, d.sym_len,
        static_cast<int>(num_blocks), static_cast<int>(cbyte_len),
        static_cast<int>(rows), static_cast<int>(num_segs));
    const unsigned scan_blocks = (rows + 255u) / 256u;
    BlockScanU32Kernel<<<scan_blocks, 256, 0, stream>>>(d_lens, d_out_ends, d_blk_sums, rows);
    FinishScanU32Kernel<<<scan_blocks, 256, 0, stream>>>(d_out_ends, d_blk_sums, rows, scan_blocks);
    tcr_fused_fsst_decode_batch_kernel<<<num_blocks, 256, kSmem_tcr_fused_fsst_decode_batch, stream>>>(
        d.blk_rend, d.blk_rstart, d.blk_seg, d.cbytes, d.clens, d.coffs,
        d_out_bytes, d_out_ends, d.sym_len, d.sym_table,
        static_cast<int>(num_blocks), static_cast<int>(cbyte_len),
        static_cast<int>(rows), static_cast<int>(kFsstMaxDecodedBytes),
        static_cast<int>(num_segs));
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// ============================================================================
// 1. Exact Streaming GPU String Distinct (TileLang hash + exact GPU arena set)
// ============================================================================
struct StrDistinctSlot {
    uint32_t state; // 0=empty, 1=claiming, 2=ready, 3=abandoned(retry)
    uint32_t off;
    uint32_t len;
    uint32_t _pad;
    uint64_t hash64;
};
static_assert(sizeof(StrDistinctSlot) == 24);

struct StrDistinctWorker {
    hipStream_t stream = nullptr;
    hipEvent_t ev[kSlotsPerWorker]{};
    uint8_t *h_bytes[kSlotsPerWorker]{};
    uint32_t *h_ends[kSlotsPerWorker]{};
    uint8_t *d_bytes[kSlotsPerWorker]{};
    uint32_t *d_ends[kSlotsPerWorker]{};
    uint64_t *d_hashes[kSlotsPerWorker]{};
    uint8_t *d_dec_bytes[kSlotsPerWorker]{};
    uint32_t *d_lens[kSlotsPerWorker]{};
    uint32_t *d_blk_sums[kSlotsPerWorker]{};
    bool pending[kSlotsPerWorker]{};
};

struct StrDistinctState {
    tqex_fast_pool::Lease lease;
    unsigned workers = 0;
    uint32_t cap = 0;
    uint32_t arena_cap = 0;
    StrDistinctSlot *d_table = nullptr;
    uint8_t *d_arena = nullptr;
    uint32_t *d_arena_pos = nullptr;
    uint64_t *d_count = nullptr;
    uint32_t *d_retry = nullptr;
    StrDistinctWorker w[kMaxWorkers];

    ~StrDistinctState() {
        lease.Release();
        for (void *p : {static_cast<void *>(d_table), static_cast<void *>(d_arena),
                        static_cast<void *>(d_arena_pos), static_cast<void *>(d_count),
                        static_cast<void *>(d_retry)}) {
            if (p) (void)hipFree(p);
        }
    }
};

__global__ void StrDistinctInsertKernel(
    const uint8_t *__restrict__ bytes, const uint32_t *__restrict__ ends,
    const uint64_t *__restrict__ hashes, uint32_t n,
    StrDistinctSlot *__restrict__ table, uint32_t table_mask,
    uint8_t *__restrict__ arena, uint32_t arena_cap, uint32_t *__restrict__ arena_pos,
    uint64_t *__restrict__ out_count, uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t b0 = ends[i];
    const uint32_t b1 = ends[i + 1];
    const uint32_t len = b1 - b0;
    const uint64_t h = hashes[i];
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & table_mask;
    const volatile uint8_t *v_arena = arena;

    uint32_t probe = 0;
    bool done = false;
    while (!done && probe < 256u) {
        const uint32_t slot_idx = (base + probe) & table_mask;
        auto &slot = table[slot_idx];
        const uint32_t st = __hip_atomic_load(&slot.state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (st == 2u) {
            if (slot.hash64 == h && slot.len == len &&
                VolatileBytesEq(bytes + b0, v_arena + slot.off, len)) {
                done = true;
            } else {
                ++probe;
            }
        } else if (st == 3u) {
            done = true;
        } else if (st == 0u) {
            if (atomicCAS(&slot.state, 0u, 1u) == 0u) {
                uint32_t pos = 0;
                if (len > 0) {
                    pos = atomicAdd(arena_pos, len);
                    if (pos > arena_cap || len > arena_cap - pos) {
                        atomicExch(retry, 1u);
                        __threadfence();
                        atomicExch(&slot.state, 3u);
                        done = true;
                        break;
                    }
                    for (uint32_t k = 0; k < len; ++k) arena[pos + k] = bytes[b0 + k];
                }
                slot.hash64 = h;
                slot.off = pos;
                slot.len = len;
                __threadfence();
                atomicExch(&slot.state, 2u);
                atomicAdd(reinterpret_cast<U64 *>(out_count), 1ULL);
                done = true;
            }
        }
        // st == 1u: peer warp is finishing publish; retry same slot next iteration (wave64-safe).
    }
    if (!done) atomicExch(retry, 1u);
}

void *StrDistinctCreate(unsigned workers, uint64_t row_bound, uint64_t budget_bytes) {
    int dev = -1;
    if (!workers || workers > kMaxWorkers || hipGetDevice(&dev) != hipSuccess || dev != 0)
        return nullptr;

    uint32_t cap = 4096u;
    const uint64_t max_cap = (row_bound >= (1ull << 25)) ? (1ull << 24) : (1ull << 22);
    const uint64_t target = std::min<uint64_t>(std::max<uint64_t>(4096ull, row_bound), max_cap);
    while (cap < target && cap < max_cap) cap *= 2u;
    const uint32_t arena_cap = (row_bound >= (1ull << 25)) ? (512u << 20) : (128u << 20);

    const uint64_t need_vram = uint64_t(cap) * sizeof(StrDistinctSlot) + arena_cap + (64ull << 20);
    if (budget_bytes < need_vram) return nullptr;

    std::unique_ptr<StrDistinctState> st(new (std::nothrow) StrDistinctState);
    if (!st) return nullptr;
    st->workers = workers;
    st->cap = cap;
    st->arena_cap = arena_cap;

    auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
    const size_t b_bytes = align64(std::max<size_t>(kStrDistinctMaxBytes, FsstSlotAlignedBytes()));
    const size_t b_ends = align64((kStrDistinctMaxRows + 1u) * sizeof(uint32_t));
    const size_t b_hash = align64(kStrDistinctMaxRows * sizeof(uint64_t));
    const size_t b_dec = align64(kFsstMaxDecodedBytes);
    const size_t b_lens = align64(kFsstMaxRows * sizeof(uint32_t));
    const size_t b_bsum = align64(kFsstMaxBlocks * sizeof(uint32_t));
    const size_t total_pinned = size_t(workers) * kSlotsPerWorker * (b_bytes + b_ends);
    const size_t total_device =
        size_t(workers) * kSlotsPerWorker * (b_bytes + b_ends + b_hash + b_dec + b_lens + b_bsum);

    st->lease = tqex_fast_pool::Acquire(workers, total_pinned, total_device);
    if (!st->lease.valid) return nullptr;

    if (hipMalloc(&st->d_table, uint64_t(cap) * sizeof(StrDistinctSlot)) != hipSuccess ||
        hipMalloc(&st->d_arena, arena_cap) != hipSuccess ||
        hipMalloc(&st->d_arena_pos, sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_count, sizeof(uint64_t)) != hipSuccess ||
        hipMalloc(&st->d_retry, sizeof(uint32_t)) != hipSuccess)
        return nullptr;

    auto init_st = hipStreamPerThread;
    if (hipMemsetAsync(st->d_table, 0, uint64_t(cap) * sizeof(StrDistinctSlot), init_st) != hipSuccess ||
        hipMemsetAsync(st->d_arena_pos, 0, sizeof(uint32_t), init_st) != hipSuccess ||
        hipMemsetAsync(st->d_count, 0, sizeof(uint64_t), init_st) != hipSuccess ||
        hipMemsetAsync(st->d_retry, 0, sizeof(uint32_t), init_st) != hipSuccess ||
        hipStreamSynchronize(init_st) != hipSuccess)
        return nullptr;

    uint8_t *hp = st->lease.pinned;
    uint8_t *dp = st->lease.device;
    for (unsigned i = 0; i < workers; ++i) {
        auto &wk = st->w[i];
        wk.stream = st->lease.streams[i];
        for (unsigned s = 0; s < kSlotsPerWorker; ++s) {
            wk.ev[s] = st->lease.events[i][s];
            wk.h_bytes[s] = hp; hp += b_bytes;
            wk.h_ends[s] = reinterpret_cast<uint32_t *>(hp); hp += b_ends;
            wk.d_bytes[s] = dp; dp += b_bytes;
            wk.d_ends[s] = reinterpret_cast<uint32_t *>(dp); dp += b_ends;
            wk.d_hashes[s] = reinterpret_cast<uint64_t *>(dp); dp += b_hash;
            wk.d_dec_bytes[s] = dp; dp += b_dec;
            wk.d_lens[s] = reinterpret_cast<uint32_t *>(dp); dp += b_lens;
            wk.d_blk_sums[s] = reinterpret_cast<uint32_t *>(dp); dp += b_bsum;
        }
    }
    return st.release();
}

int StrDistinctAcquireSlot(void *raw, unsigned worker, unsigned slot, StringDistinctSlot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<StrDistinctState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.ev[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    out->bytes = wk.h_bytes[slot];
    out->ends = wk.h_ends[slot];
    return 0;
}

int StrDistinctAcquireFsstSlot(void *raw, unsigned worker, unsigned slot, FsstBatchSlot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<StrDistinctState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.ev[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    ExportFsstBatchSlot(CarveFsstView(wk.h_bytes[slot]), out);
    return 0;
}

int StrDistinctSubmitSlot(void *raw, unsigned worker, unsigned slot, unsigned rows, unsigned byte_len) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kStrDistinctMaxRows ||
        byte_len > kStrDistinctMaxBytes)
        return -1;
    auto &st = *static_cast<StrDistinctState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    if (byte_len > 0) {
        if (hipMemcpyAsync(wk.d_bytes[slot], wk.h_bytes[slot], byte_len,
                           hipMemcpyHostToDevice, wk.stream) != hipSuccess)
            return -1;
    }
    if (hipMemcpyAsync(wk.d_ends[slot], wk.h_ends[slot], size_t(rows + 1u) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess)
        return -1;

    const unsigned blocks = (rows + 255u) / 256u;
    tcr_fused_string_hash_batch_kernel<<<blocks, 256, 0, wk.stream>>>(
        wk.d_bytes[slot], wk.d_ends[slot], wk.d_hashes[slot],
        static_cast<int>(byte_len), static_cast<int>(rows));
    StrDistinctInsertKernel<<<blocks, 256, 0, wk.stream>>>(
        wk.d_bytes[slot], wk.d_ends[slot], wk.d_hashes[slot], rows,
        st.d_table, st.cap - 1u, st.d_arena, st.arena_cap, st.d_arena_pos,
        st.d_count, st.d_retry);
    if (hipGetLastError() != hipSuccess || hipEventRecord(wk.ev[slot], wk.stream) != hipSuccess)
        return -1;
    wk.pending[slot] = true;
    return 0;
}

int StrDistinctSubmitFsstSlot(void *raw, unsigned worker, unsigned slot, unsigned rows,
                              unsigned cbyte_len, unsigned num_segs, unsigned num_blocks) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kFsstMaxRows ||
        cbyte_len > kFsstMaxCBytes || !num_segs || num_segs > kFsstMaxSegs ||
        !num_blocks || num_blocks > kFsstMaxBlocks)
        return -1;
    auto &st = *static_cast<StrDistinctState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    const auto hv = CarveFsstView(wk.h_bytes[slot]);
    const auto dv = CarveFsstView(wk.d_bytes[slot]);
    if (CopyFsstSlotH2D(hv, dv, rows, cbyte_len, num_segs, num_blocks, false, wk.stream) != 0 ||
        LaunchFsstDecodeToVram(dv, wk.d_lens[slot], wk.d_blk_sums[slot], wk.d_ends[slot],
                               wk.d_dec_bytes[slot], rows, cbyte_len, num_segs, num_blocks,
                               wk.stream) != 0)
        return -1;

    const unsigned blocks = (rows + 255u) / 256u;
    tcr_fused_string_hash_batch_kernel<<<blocks, 256, 0, wk.stream>>>(
        wk.d_dec_bytes[slot], wk.d_ends[slot], wk.d_hashes[slot],
        static_cast<int>(kFsstMaxDecodedBytes), static_cast<int>(rows));
    StrDistinctInsertKernel<<<blocks, 256, 0, wk.stream>>>(
        wk.d_dec_bytes[slot], wk.d_ends[slot], wk.d_hashes[slot], rows,
        st.d_table, st.cap - 1u, st.d_arena, st.arena_cap, st.d_arena_pos,
        st.d_count, st.d_retry);
    if (hipGetLastError() != hipSuccess || hipEventRecord(wk.ev[slot], wk.stream) != hipSuccess)
        return -1;
    wk.pending[slot] = true;
    return 0;
}

int StrDistinctFinish(void *raw, uint64_t *distinct_count) {
    if (!raw || !distinct_count) return -1;
    auto &st = *static_cast<StrDistinctState *>(raw);
    for (unsigned i = 0; i < st.workers; ++i) {
        if (hipStreamSynchronize(st.w[i].stream) != hipSuccess) return -1;
        st.w[i].pending[0] = st.w[i].pending[1] = false;
    }
    uint32_t retry = 0;
    uint64_t count = 0;
    if (hipMemcpy(&retry, st.d_retry, sizeof(retry), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(&count, st.d_count, sizeof(count), hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    if (retry) return 1;
    *distinct_count = count;
    return 0;
}

void StrDistinctDestroy(void *raw) { delete static_cast<StrDistinctState *>(raw); }

// ============================================================================
// 2. Fused String Transform + Length + Grouped Hash-Agg + Lock-Free MIN + HAVING
// ============================================================================
constexpr uint64_t kUnsetMinDesc = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint32_t kStrAggMaxCandidates = 4096u;

struct StrKeyAggSlotDev {
    uint32_t state;   // 0=empty, 1=claiming, 2=ready, 3=abandoned
    uint32_t key_off;
    uint32_t key_len;
    uint32_t _pad;
    uint64_t hash64;
    uint64_t count;
    uint64_t len_sum;
    uint64_t min_pfx;  // big-endian first 8 bytes of current MIN string (monotonic decreasing!)
    uint64_t min_desc; // (uint64_t(min_off) << 32) | uint64_t(min_len), kUnsetMinDesc if unset
};

struct StrKeyAggCandidate {
    uint32_t key_off;
    uint32_t key_len;
    uint64_t count;
    uint64_t len_sum;
    uint32_t min_off;
    uint32_t min_len;
    uint32_t has_min;
    uint32_t _pad;
};

struct StrKeyAggWorker {
    hipStream_t stream = nullptr;
    hipEvent_t ev[kSlotsPerWorker]{};
    uint8_t *h_bytes[kSlotsPerWorker]{};
    uint32_t *h_ends[kSlotsPerWorker]{};
    uint32_t *h_weights[kSlotsPerWorker]{};
    uint8_t *d_bytes[kSlotsPerWorker]{};
    uint32_t *d_ends[kSlotsPerWorker]{};
    uint32_t *d_weights[kSlotsPerWorker]{};
    uint32_t *d_kbeg[kSlotsPerWorker]{};
    uint32_t *d_kend[kSlotsPerWorker]{};
    uint64_t *d_khash[kSlotsPerWorker]{};
    uint32_t *d_len[kSlotsPerWorker]{};
    uint64_t *d_mpfx[kSlotsPerWorker]{};
    uint8_t *d_dec_bytes[kSlotsPerWorker]{};
    uint32_t *d_fsst_lens[kSlotsPerWorker]{};
    uint32_t *d_blk_sums[kSlotsPerWorker]{};
    bool pending[kSlotsPerWorker]{};
};

struct StrKeyAggState {
    tqex_fast_pool::Lease lease;
    unsigned workers = 0;
    int32_t do_host_extract = 0;
    int32_t byte_length = 1;
    int32_t compute_min = 0;
    uint32_t cap = 0;
    uint32_t key_arena_cap = 0;
    uint32_t min_arena_cap = 0;

    StrKeyAggSlotDev *d_table = nullptr;
    uint8_t *d_key_arena = nullptr;
    uint32_t *d_key_pos = nullptr;
    uint8_t *d_min_arena = nullptr;
    uint32_t *d_min_pos = nullptr;
    uint32_t *d_retry = nullptr;
    StrKeyAggCandidate *d_cands = nullptr;
    uint32_t *d_cand_cnt = nullptr;
    StrKeyAggWorker w[kMaxWorkers];

    ~StrKeyAggState() {
        lease.Release();
        for (void *p : {static_cast<void *>(d_table), static_cast<void *>(d_key_arena),
                        static_cast<void *>(d_key_pos), static_cast<void *>(d_min_arena),
                        static_cast<void *>(d_min_pos), static_cast<void *>(d_retry),
                        static_cast<void *>(d_cands), static_cast<void *>(d_cand_cnt)}) {
            if (p) (void)hipFree(p);
        }
    }
};

__global__ void InitStrKeyAggTable(StrKeyAggSlotDev *table, uint32_t cap) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cap) {
        table[i].state = 0u;
        table[i].key_off = 0u;
        table[i].key_len = 0u;
        table[i].hash64 = 0ULL;
        table[i].count = 0ULL;
        table[i].len_sum = 0ULL;
        table[i].min_pfx = 0xFFFFFFFFFFFFFFFFULL;
        table[i].min_desc = kUnsetMinDesc;
    }
}

template <bool ComputeMin>
__global__ void StrKeyAggInsertKernel(
    const uint8_t *__restrict__ bytes, const uint32_t *__restrict__ ends,
    const uint32_t *__restrict__ weights,
    const uint32_t *__restrict__ kbeg, const uint32_t *__restrict__ kend,
    const uint64_t *__restrict__ khash, const uint32_t *__restrict__ rlen,
    const uint64_t *__restrict__ mpfx, uint32_t n,
    StrKeyAggSlotDev *__restrict__ table, uint32_t table_mask,
    uint8_t *__restrict__ key_arena, uint32_t key_arena_cap, uint32_t *__restrict__ key_pos,
    uint8_t *__restrict__ min_arena, uint32_t min_arena_cap, uint32_t *__restrict__ min_pos,
    uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t k0 = kbeg[i];
    const uint32_t k1 = kend[i];
    const uint32_t klen = k1 - k0;
    const uint64_t h = khash[i];
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & table_mask;
    const volatile uint8_t *v_karena = key_arena;

    uint32_t probe = 0;
    uint32_t slot_idx = 0;
    bool found = false;
    while (!found && probe < 1024u) {
        slot_idx = (base + probe) & table_mask;
        auto &slot = table[slot_idx];
        const uint32_t st = __hip_atomic_load(&slot.state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (st == 2u) {
            if (slot.hash64 == h && slot.key_len == klen &&
                VolatileBytesEq(bytes + k0, v_karena + slot.key_off, klen)) {
                found = true;
            } else {
                ++probe;
            }
        } else if (st == 3u) {
            return;
        } else if (st == 0u) {
            if (atomicCAS(&slot.state, 0u, 1u) == 0u) {
                uint32_t pos = 0;
                if (klen > 0) {
                    pos = atomicAdd(key_pos, klen);
                    if (pos > key_arena_cap || klen > key_arena_cap - pos) {
                        atomicOr(retry, 1u);
                        __threadfence();
                        atomicExch(&slot.state, 3u);
                        return;
                    }
                    for (uint32_t c = 0; c < klen; ++c) key_arena[pos + c] = bytes[k0 + c];
                }
                slot.hash64 = h;
                slot.key_off = pos;
                slot.key_len = klen;
                __threadfence();
                atomicExch(&slot.state, 2u);
                found = true;
            }
        }
    }
    if (!found) {
        atomicOr(retry, 2u);
        return;
    }

    auto &slot = table[slot_idx];
    const uint64_t wt = weights[i];
    atomicAdd(reinterpret_cast<U64 *>(&slot.count), static_cast<U64>(wt));
    atomicAdd(reinterpret_cast<U64 *>(&slot.len_sum),
              static_cast<U64>(static_cast<uint64_t>(rlen[i]) * wt));

    if constexpr (ComputeMin) {
        const uint64_t row_pfx = mpfx[i];
        const uint64_t cur_pfx =
            __hip_atomic_load(&slot.min_pfx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (row_pfx > cur_pfx) return;
        const uint64_t prev_pfx =
            atomicMin(reinterpret_cast<U64 *>(&slot.min_pfx), static_cast<U64>(row_pfx));
        if (row_pfx > prev_pfx) return;

        const uint32_t b0 = ends[i];
        const uint32_t b1 = ends[i + 1];
        const uint32_t olen = b1 - b0;
        const volatile uint8_t *v_marena = min_arena;

        uint64_t cur_desc =
            __hip_atomic_load(&slot.min_desc, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        uint64_t my_desc = kUnsetMinDesc;
        while (true) {
            if (cur_desc != kUnsetMinDesc) {
                const uint32_t coff = static_cast<uint32_t>(cur_desc >> 32);
                const uint32_t clen = static_cast<uint32_t>(cur_desc & 0xFFFFFFFFULL);
                if (VolatileBytesCmp(bytes + b0, olen, v_marena + coff, clen) >= 0) {
                    return;
                }
            }
            if (my_desc == kUnsetMinDesc) {
                uint32_t mpos = 0;
                if (olen > 0) {
                    mpos = atomicAdd(min_pos, olen);
                    if (mpos > min_arena_cap || olen > min_arena_cap - mpos) {
                        atomicOr(retry, 4u);
                        return;
                    }
                    for (uint32_t c = 0; c < olen; ++c) min_arena[mpos + c] = bytes[b0 + c];
                }
                __threadfence();
                my_desc = (static_cast<uint64_t>(mpos) << 32) | static_cast<uint64_t>(olen);
            }
            const uint64_t observed = atomicCAS(reinterpret_cast<U64 *>(&slot.min_desc),
                                                static_cast<U64>(cur_desc), static_cast<U64>(my_desc));
            if (observed == cur_desc) {
                return;
            }
            cur_desc = observed;
        }
    }
}

__global__ void CollectStrKeyAggKernel(
    const StrKeyAggSlotDev *__restrict__ table, uint32_t cap, uint64_t min_count_exclusive,
    StrKeyAggCandidate *__restrict__ out, uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < cap;
         i += blockDim.x * gridDim.x) {
        if (table[i].state != 2u || table[i].count <= min_count_exclusive) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kStrAggMaxCandidates) {
            StrKeyAggCandidate c{};
            c.key_off = table[i].key_off;
            c.key_len = table[i].key_len;
            c.count = table[i].count;
            c.len_sum = table[i].len_sum;
            const uint64_t md = table[i].min_desc;
            if (md != kUnsetMinDesc) {
                c.min_off = static_cast<uint32_t>(md >> 32);
                c.min_len = static_cast<uint32_t>(md & 0xFFFFFFFFULL);
                c.has_min = 1u;
            }
            out[pos] = c;
        }
    }
}

void *StrKeyAggCreate(unsigned workers, uint64_t row_bound, uint64_t budget_bytes,
                      int32_t do_host_extract, int32_t byte_length, int32_t compute_min) {
    if (do_host_extract != 0) return nullptr;
    int dev = -1;
    if (!workers || workers > kMaxWorkers || hipGetDevice(&dev) != hipSuccess || dev != 0)
        return nullptr;

    const uint32_t cap = (row_bound >= 25000000ULL && budget_bytes >= (2ULL << 30))
                             ? (1u << 23)
                             : ((row_bound >= 2000000ULL) ? (1u << 21) : (1u << 19));
    const uint32_t key_arena_cap =
        (row_bound >= 25000000ULL)
            ? ((budget_bytes >= (6ULL << 30)) ? (512u << 20) : (256u << 20))
            : ((row_bound >= 2000000ULL) ? (64u << 20) : (16u << 20));
    const uint32_t min_arena_cap =
        compute_min
            ? ((row_bound >= 25000000ULL)
                   ? ((budget_bytes >= (6ULL << 30))
                          ? (1280u << 20)
                          : ((budget_bytes >= (3ULL << 30)) ? (768u << 20) : (384u << 20)))
                   : ((row_bound >= 2000000ULL) ? (256u << 20) : (32u << 20)))
            : 64u;

    const uint64_t need_vram = uint64_t(cap) * sizeof(StrKeyAggSlotDev) + key_arena_cap + min_arena_cap + (96ull << 20);
    if (budget_bytes < need_vram) return nullptr;

    std::unique_ptr<StrKeyAggState> st(new (std::nothrow) StrKeyAggState);
    if (!st) return nullptr;
    st->workers = workers;
    st->do_host_extract = do_host_extract;
    st->byte_length = byte_length;
    st->compute_min = compute_min;
    st->cap = cap;
    st->key_arena_cap = key_arena_cap;
    st->min_arena_cap = min_arena_cap;

    auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
    const size_t b_bytes = align64(std::max<size_t>(kStrAggMaxBytes, FsstSlotAlignedBytes()));
    const size_t b_ends = align64((kStrAggMaxRows + 1u) * sizeof(uint32_t));
    const size_t b_wt = align64(kStrAggMaxRows * sizeof(uint32_t));
    const size_t b_u32 = align64(kStrAggMaxRows * sizeof(uint32_t));
    const size_t b_u64 = align64(kStrAggMaxRows * sizeof(uint64_t));
    const size_t b_dec = align64(kFsstMaxDecodedBytes);
    const size_t b_flens = align64(kFsstMaxRows * sizeof(uint32_t));
    const size_t b_bsum = align64(kFsstMaxBlocks * sizeof(uint32_t));
    const size_t total_pinned = size_t(workers) * kSlotsPerWorker * (b_bytes + b_ends + b_wt);
    const size_t total_device =
        size_t(workers) * kSlotsPerWorker *
        (b_bytes + b_ends + b_wt + 3u * b_u32 + 2u * b_u64 + b_dec + b_flens + b_bsum);

    st->lease = tqex_fast_pool::Acquire(workers, total_pinned, total_device);
    if (!st->lease.valid) return nullptr;

    if (hipMalloc(&st->d_table, uint64_t(cap) * sizeof(StrKeyAggSlotDev)) != hipSuccess ||
        hipMalloc(&st->d_key_arena, key_arena_cap) != hipSuccess ||
        hipMalloc(&st->d_key_pos, sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_min_arena, min_arena_cap) != hipSuccess ||
        hipMalloc(&st->d_min_pos, sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_retry, sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_cands, kStrAggMaxCandidates * sizeof(StrKeyAggCandidate)) != hipSuccess ||
        hipMalloc(&st->d_cand_cnt, sizeof(uint32_t)) != hipSuccess)
        return nullptr;

    auto init_st = hipStreamPerThread;
    InitStrKeyAggTable<<<(cap + 255u) / 256u, 256, 0, init_st>>>(st->d_table, cap);
    if (hipGetLastError() != hipSuccess ||
        hipMemsetAsync(st->d_key_pos, 0, sizeof(uint32_t), init_st) != hipSuccess ||
        hipMemsetAsync(st->d_min_pos, 0, sizeof(uint32_t), init_st) != hipSuccess ||
        hipMemsetAsync(st->d_retry, 0, sizeof(uint32_t), init_st) != hipSuccess ||
        hipMemsetAsync(st->d_cand_cnt, 0, sizeof(uint32_t), init_st) != hipSuccess ||
        hipStreamSynchronize(init_st) != hipSuccess)
        return nullptr;

    uint8_t *hp = st->lease.pinned;
    uint8_t *dp = st->lease.device;
    for (unsigned i = 0; i < workers; ++i) {
        auto &wk = st->w[i];
        wk.stream = st->lease.streams[i];
        for (unsigned s = 0; s < kSlotsPerWorker; ++s) {
            wk.ev[s] = st->lease.events[i][s];
            wk.h_bytes[s] = hp; hp += b_bytes;
            wk.h_ends[s] = reinterpret_cast<uint32_t *>(hp); hp += b_ends;
            wk.h_weights[s] = reinterpret_cast<uint32_t *>(hp); hp += b_wt;
            wk.d_bytes[s] = dp; dp += b_bytes;
            wk.d_ends[s] = reinterpret_cast<uint32_t *>(dp); dp += b_ends;
            wk.d_weights[s] = reinterpret_cast<uint32_t *>(dp); dp += b_wt;
            wk.d_kbeg[s] = reinterpret_cast<uint32_t *>(dp); dp += b_u32;
            wk.d_kend[s] = reinterpret_cast<uint32_t *>(dp); dp += b_u32;
            wk.d_len[s] = reinterpret_cast<uint32_t *>(dp); dp += b_u32;
            wk.d_khash[s] = reinterpret_cast<uint64_t *>(dp); dp += b_u64;
            wk.d_mpfx[s] = reinterpret_cast<uint64_t *>(dp); dp += b_u64;
            wk.d_dec_bytes[s] = dp; dp += b_dec;
            wk.d_fsst_lens[s] = reinterpret_cast<uint32_t *>(dp); dp += b_flens;
            wk.d_blk_sums[s] = reinterpret_cast<uint32_t *>(dp); dp += b_bsum;
        }
    }
    return st.release();
}

int StrKeyAggAcquireSlot(void *raw, unsigned worker, unsigned slot, StringKeyAggSlot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<StrKeyAggState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.ev[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    out->bytes = wk.h_bytes[slot];
    out->ends = wk.h_ends[slot];
    out->weights = wk.h_weights[slot];
    return 0;
}

int StrKeyAggAcquireFsstSlot(void *raw, unsigned worker, unsigned slot, FsstBatchSlot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<StrKeyAggState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.ev[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    ExportFsstBatchSlot(CarveFsstView(wk.h_bytes[slot]), out);
    return 0;
}

int StrKeyAggSubmitSlot(void *raw, unsigned worker, unsigned slot, unsigned rows, unsigned byte_len) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kStrAggMaxRows ||
        byte_len > kStrAggMaxBytes)
        return -1;
    auto &st = *static_cast<StrKeyAggState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    if (byte_len > 0) {
        if (hipMemcpyAsync(wk.d_bytes[slot], wk.h_bytes[slot], byte_len,
                           hipMemcpyHostToDevice, wk.stream) != hipSuccess)
            return -1;
    }
    if (hipMemcpyAsync(wk.d_ends[slot], wk.h_ends[slot], size_t(rows + 1u) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess ||
        hipMemcpyAsync(wk.d_weights[slot], wk.h_weights[slot], size_t(rows) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess)
        return -1;

    const unsigned blocks = (rows + 255u) / 256u;
    tcr_fused_extract_host_and_len_kernel<<<blocks, 256, 0, wk.stream>>>(
        wk.d_bytes[slot], nullptr, wk.d_ends[slot],
        wk.d_kbeg[slot], wk.d_kend[slot], wk.d_khash[slot], wk.d_len[slot], wk.d_mpfx[slot],
        static_cast<int>(byte_len), st.byte_length, 0, static_cast<int>(rows));
    if (st.compute_min) {
        StrKeyAggInsertKernel<true><<<blocks, 256, 0, wk.stream>>>(
            wk.d_bytes[slot], wk.d_ends[slot], wk.d_weights[slot],
            wk.d_kbeg[slot], wk.d_kend[slot], wk.d_khash[slot], wk.d_len[slot], wk.d_mpfx[slot],
            rows, st.d_table, st.cap - 1u,
            st.d_key_arena, st.key_arena_cap, st.d_key_pos,
            st.d_min_arena, st.min_arena_cap, st.d_min_pos, st.d_retry);
    } else {
        StrKeyAggInsertKernel<false><<<blocks, 256, 0, wk.stream>>>(
            wk.d_bytes[slot], wk.d_ends[slot], wk.d_weights[slot],
            wk.d_kbeg[slot], wk.d_kend[slot], wk.d_khash[slot], wk.d_len[slot], wk.d_mpfx[slot],
            rows, st.d_table, st.cap - 1u,
            st.d_key_arena, st.key_arena_cap, st.d_key_pos,
            st.d_min_arena, st.min_arena_cap, st.d_min_pos, st.d_retry);
    }
    if (hipGetLastError() != hipSuccess || hipEventRecord(wk.ev[slot], wk.stream) != hipSuccess)
        return -1;
    wk.pending[slot] = true;
    return 0;
}

int StrKeyAggSubmitFsstSlot(void *raw, unsigned worker, unsigned slot, unsigned rows,
                            unsigned cbyte_len, unsigned num_segs, unsigned num_blocks) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kFsstMaxRows ||
        cbyte_len > kFsstMaxCBytes || !num_segs || num_segs > kFsstMaxSegs ||
        !num_blocks || num_blocks > kFsstMaxBlocks)
        return -1;
    auto &st = *static_cast<StrKeyAggState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    const auto hv = CarveFsstView(wk.h_bytes[slot]);
    const auto dv = CarveFsstView(wk.d_bytes[slot]);
    if (CopyFsstSlotH2D(hv, dv, rows, cbyte_len, num_segs, num_blocks, true, wk.stream) != 0 ||
        LaunchFsstDecodeToVram(dv, wk.d_fsst_lens[slot], wk.d_blk_sums[slot], wk.d_ends[slot],
                               wk.d_dec_bytes[slot], rows, cbyte_len, num_segs, num_blocks,
                               wk.stream) != 0)
        return -1;

    const unsigned blocks = (rows + 255u) / 256u;
    tcr_fused_extract_host_and_len_kernel<<<blocks, 256, 0, wk.stream>>>(
        wk.d_dec_bytes[slot], nullptr, wk.d_ends[slot],
        wk.d_kbeg[slot], wk.d_kend[slot], wk.d_khash[slot], wk.d_len[slot], wk.d_mpfx[slot],
        static_cast<int>(kFsstMaxDecodedBytes), st.byte_length, 0,
        static_cast<int>(rows));
    if (st.compute_min) {
        StrKeyAggInsertKernel<true><<<blocks, 256, 0, wk.stream>>>(
            wk.d_dec_bytes[slot], wk.d_ends[slot], dv.weights,
            wk.d_kbeg[slot], wk.d_kend[slot], wk.d_khash[slot], wk.d_len[slot], wk.d_mpfx[slot],
            rows, st.d_table, st.cap - 1u,
            st.d_key_arena, st.key_arena_cap, st.d_key_pos,
            st.d_min_arena, st.min_arena_cap, st.d_min_pos, st.d_retry);
    } else {
        StrKeyAggInsertKernel<false><<<blocks, 256, 0, wk.stream>>>(
            wk.d_dec_bytes[slot], wk.d_ends[slot], dv.weights,
            wk.d_kbeg[slot], wk.d_kend[slot], wk.d_khash[slot], wk.d_len[slot], wk.d_mpfx[slot],
            rows, st.d_table, st.cap - 1u,
            st.d_key_arena, st.key_arena_cap, st.d_key_pos,
            st.d_min_arena, st.min_arena_cap, st.d_min_pos, st.d_retry);
    }
    if (hipGetLastError() != hipSuccess || hipEventRecord(wk.ev[slot], wk.stream) != hipSuccess)
        return -1;
    wk.pending[slot] = true;
    return 0;
}

int StrKeyAggFinish(void *raw, uint64_t min_count_exclusive, int32_t descending, unsigned window,
                    StringKeyAggEmitFn emit, void *user_ctx) {
    if (!raw || !emit || !window) return -1;
    auto &st = *static_cast<StrKeyAggState *>(raw);
    for (unsigned i = 0; i < st.workers; ++i) {
        if (hipStreamSynchronize(st.w[i].stream) != hipSuccess) return -1;
        st.w[i].pending[0] = st.w[i].pending[1] = false;
    }
    uint32_t retry = 0;
    if (hipMemcpy(&retry, st.d_retry, sizeof(retry), hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    if (std::getenv("TQEX_LENGTH_AVG_TRACE")) {
        uint32_t kp = 0, mp = 0;
        (void)hipMemcpy(&kp, st.d_key_pos, sizeof(kp), hipMemcpyDeviceToHost);
        (void)hipMemcpy(&mp, st.d_min_pos, sizeof(mp), hipMemcpyDeviceToHost);
        std::fprintf(stderr, "StrKeyAggFinish retry=%u cap=%u key_pos=%u/%u min_pos=%u/%u\n",
                     retry, st.cap, kp, st.key_arena_cap, mp, st.min_arena_cap);
    }
    if (retry) return 1;

    auto stream = hipStreamPerThread;
    CollectStrKeyAggKernel<<<512, 256, 0, stream>>>(
        st.d_table, st.cap, min_count_exclusive, st.d_cands, st.d_cand_cnt);
    if (hipGetLastError() != hipSuccess) return -1;

    uint32_t cand_cnt = 0;
    if (hipMemcpyAsync(&cand_cnt, st.d_cand_cnt, sizeof(cand_cnt), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (cand_cnt > kStrAggMaxCandidates) return 1;
    if (cand_cnt == 0) return 0;

    std::vector<StrKeyAggCandidate> cands(cand_cnt);
    if (hipMemcpy(cands.data(), st.d_cands, cand_cnt * sizeof(StrKeyAggCandidate),
                  hipMemcpyDeviceToHost) != hipSuccess)
        return -1;

    // Fetch exact key strings for surviving candidates (typically ~15..200 rows!).
    struct HostRow {
        std::vector<uint8_t> key;
        std::vector<uint8_t> min_val;
        uint64_t count = 0;
        uint64_t len_sum = 0;
        bool has_min = false;
    };
    std::vector<HostRow> rows(cand_cnt);
    for (uint32_t i = 0; i < cand_cnt; ++i) {
        rows[i].count = cands[i].count;
        rows[i].len_sum = cands[i].len_sum;
        rows[i].has_min = cands[i].has_min != 0;
        if (cands[i].key_len > 0) {
            rows[i].key.resize(cands[i].key_len);
            if (hipMemcpyAsync(rows[i].key.data(), st.d_key_arena + cands[i].key_off,
                               cands[i].key_len, hipMemcpyDeviceToHost, stream) != hipSuccess)
                return -1;
        }
        if (st.compute_min && cands[i].has_min && cands[i].min_len > 0) {
            rows[i].min_val.resize(cands[i].min_len);
            if (hipMemcpyAsync(rows[i].min_val.data(), st.d_min_arena + cands[i].min_off,
                               cands[i].min_len, hipMemcpyDeviceToHost, stream) != hipSuccess)
                return -1;
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return -1;

    std::sort(rows.begin(), rows.end(), [&](const HostRow &a, const HostRow &b) {
        const double avg_a = double(a.len_sum) / double(a.count);
        const double avg_b = double(b.len_sum) / double(b.count);
        if (avg_a != avg_b) return descending ? (avg_a > avg_b) : (avg_a < avg_b);
        return a.key < b.key;
    });

    const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
    for (unsigned i = 0; i < take; ++i) {
        const auto &r = rows[i];
        const int rc = emit(user_ctx,
                            r.key.empty() ? nullptr : r.key.data(),
                            static_cast<uint32_t>(r.key.size()),
                            r.count, r.len_sum,
                            r.min_val.empty() ? nullptr : r.min_val.data(),
                            static_cast<uint32_t>(r.min_val.size()),
                            r.has_min ? 0 : 1);
        if (rc != 0) return -1;
    }
    return 0;
}

void StrKeyAggDestroy(void *raw) { delete static_cast<StrKeyAggState *>(raw); }

// ============================================================================
// 3. TileLang Shared-Memory Horspool Substring Filter
// ============================================================================
static void PrepareHorspoolPattern(const uint8_t *lit, unsigned len,
                                   uint8_t pat[64], uint8_t shift[16]) {
    std::memset(pat, 0, 64);
    for (unsigned i = 0; i < 16; ++i) shift[i] = static_cast<uint8_t>(len);
    for (unsigned i = 0; i < len; ++i) {
        pat[i] = lit[i];
        if (i + 1u < len) shift[lit[i] & 15u] = static_cast<uint8_t>(len - i - 1u);
    }
}

struct StrContainsWorker {
    hipStream_t stream = nullptr;
    hipEvent_t ev[kSlotsPerWorker]{};
    uint8_t *h_bytes[kSlotsPerWorker]{};
    uint32_t *h_ends[kSlotsPerWorker]{};
    uint32_t *h_weights[kSlotsPerWorker]{};
    uint8_t *h_valid[kSlotsPerWorker]{};
    uint8_t *h_flags[kSlotsPerWorker]{};
    int32_t *h_match_cnt[kSlotsPerWorker]{};
    uint8_t *d_bytes[kSlotsPerWorker]{};
    uint32_t *d_ends[kSlotsPerWorker]{};
    uint32_t *d_weights[kSlotsPerWorker]{};
    uint8_t *d_valid[kSlotsPerWorker]{};
    uint8_t *d_flags[kSlotsPerWorker]{};
    int32_t *d_match_cnt[kSlotsPerWorker]{};
    bool pending[kSlotsPerWorker]{};
};

struct StrContainsState {
    tqex_fast_pool::Lease lease;
    unsigned workers = 0;
    unsigned lit_len = 0;
    int32_t negate = 0;
    int32_t count_only = 0;
    uint8_t *d_pat = nullptr;
    uint8_t *d_shift = nullptr;
    int64_t *d_total_count = nullptr;
    StrContainsWorker w[kMaxWorkers];

    ~StrContainsState() { lease.Release(); }
};

void *StrContainsCreate(unsigned workers, const uint8_t *literal, unsigned lit_len,
                        int32_t negate, int32_t count_only) {
    int dev = -1;
    if (!workers || workers > kMaxWorkers || !literal || !lit_len ||
        lit_len > kStrContainsMaxLiteral || hipGetDevice(&dev) != hipSuccess || dev != 0)
        return nullptr;

    std::unique_ptr<StrContainsState> st(new (std::nothrow) StrContainsState);
    if (!st) return nullptr;
    st->workers = workers;
    st->lit_len = lit_len;
    st->negate = negate ? 1 : 0;
    st->count_only = count_only ? 1 : 0;

    auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
    const size_t b_bytes = align64(kStrContainsMaxBytes);
    const size_t b_ends = align64((kStrContainsMaxRows + 1u) * sizeof(uint32_t));
    const size_t b_wt = count_only ? align64(kStrContainsMaxRows * sizeof(uint32_t)) : 0u;
    const size_t b_val = count_only ? 0u : align64(kStrContainsMaxRows);
    const size_t b_flg = count_only ? 0u : align64(kStrContainsMaxRows);
    const size_t b_mc = count_only ? 0u : 64u;
    const size_t b_meta = 256u; // d_pat(64) + d_shift(64) + d_total_count(64)

    const size_t per_slot = b_bytes + b_ends + b_wt + b_val + b_flg + b_mc;
    const size_t total_pinned = b_meta + size_t(workers) * kSlotsPerWorker * per_slot;
    const size_t total_device = b_meta + size_t(workers) * kSlotsPerWorker * per_slot;

    st->lease = tqex_fast_pool::Acquire(workers, total_pinned, total_device);
    if (!st->lease.valid) return nullptr;

    uint8_t *hp = st->lease.pinned;
    uint8_t *dp = st->lease.device;

    uint8_t *h_pat = hp;
    uint8_t *h_shift = hp + 64u;
    PrepareHorspoolPattern(literal, lit_len, h_pat, h_shift);
    std::memset(hp + 128u, 0, 64u);

    st->d_pat = dp;
    st->d_shift = dp + 64u;
    st->d_total_count = reinterpret_cast<int64_t *>(dp + 128u);
    auto init_st = hipStreamPerThread;
    if (hipMemcpyAsync(dp, hp, 192u, hipMemcpyHostToDevice, init_st) != hipSuccess ||
        hipStreamSynchronize(init_st) != hipSuccess)
        return nullptr;

    hp += b_meta;
    dp += b_meta;
    for (unsigned i = 0; i < workers; ++i) {
        auto &wk = st->w[i];
        wk.stream = st->lease.streams[i];
        for (unsigned s = 0; s < kSlotsPerWorker; ++s) {
            wk.ev[s] = st->lease.events[i][s];
            wk.h_bytes[s] = hp; hp += b_bytes;
            wk.h_ends[s] = reinterpret_cast<uint32_t *>(hp); hp += b_ends;
            wk.d_bytes[s] = dp; dp += b_bytes;
            wk.d_ends[s] = reinterpret_cast<uint32_t *>(dp); dp += b_ends;
            if (count_only) {
                wk.h_weights[s] = reinterpret_cast<uint32_t *>(hp); hp += b_wt;
                wk.d_weights[s] = reinterpret_cast<uint32_t *>(dp); dp += b_wt;
            } else {
                wk.h_valid[s] = hp; hp += b_val;
                wk.h_flags[s] = hp; hp += b_flg;
                wk.h_match_cnt[s] = reinterpret_cast<int32_t *>(hp); hp += b_mc;
                wk.d_valid[s] = dp; dp += b_val;
                wk.d_flags[s] = dp; dp += b_flg;
                wk.d_match_cnt[s] = reinterpret_cast<int32_t *>(dp); dp += b_mc;
            }
        }
    }
    return st.release();
}

int StrContainsAcquireSlot(void *raw, unsigned worker, unsigned slot, StringContainsSlot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<StrContainsState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.ev[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    out->bytes = wk.h_bytes[slot];
    out->ends = wk.h_ends[slot];
    out->weights = wk.h_weights[slot];
    out->valid = wk.h_valid[slot];
    out->flags = wk.h_flags[slot];
    return 0;
}

int StrContainsAcquireFsstSlot(void *raw, unsigned worker, unsigned slot, FsstBatchSlot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<StrContainsState *>(raw);
    if (worker >= st.workers || !st.count_only) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.ev[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    ExportFsstBatchSlot(CarveFsstView(wk.h_bytes[slot]), out);
    return 0;
}

int StrContainsSubmitFsstSlot(void *raw, unsigned worker, unsigned slot, unsigned rows,
                              unsigned cbyte_len, unsigned num_segs, unsigned num_blocks) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kFsstMaxRows ||
        cbyte_len > kFsstMaxCBytes || !num_segs || num_segs > kFsstMaxSegs ||
        !num_blocks || num_blocks > kFsstMaxBlocks)
        return -1;
    auto &st = *static_cast<StrContainsState *>(raw);
    if (worker >= st.workers || !st.count_only) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    const auto hv = CarveFsstView(wk.h_bytes[slot]);
    const auto dv = CarveFsstView(wk.d_bytes[slot]);
    if (CopyFsstSlotH2D(hv, dv, rows, cbyte_len, num_segs, num_blocks, true, wk.stream) != 0)
        return -1;

    tcr_fused_fsst_contains_count_kernel<<<num_blocks, 256, kSmem_tcr_fused_fsst_contains_count, wk.stream>>>(
        dv.blk_rend, dv.blk_rstart, dv.blk_seg, dv.cbytes, dv.clens, dv.coffs,
        st.d_total_count, st.d_pat, st.d_shift, dv.sym_len, dv.sym_table, dv.weights,
        static_cast<int>(num_blocks), static_cast<int>(cbyte_len), static_cast<int>(rows),
        st.negate, static_cast<int>(st.lit_len), static_cast<int>(num_segs));
    if (hipGetLastError() != hipSuccess || hipEventRecord(wk.ev[slot], wk.stream) != hipSuccess)
        return -1;
    wk.pending[slot] = true;
    return 0;
}

int StrContainsSubmitSlot(void *raw, unsigned worker, unsigned slot, unsigned rows,
                          unsigned byte_len, int32_t has_valid) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kStrContainsMaxRows ||
        byte_len > kStrContainsMaxBytes)
        return -1;
    auto &st = *static_cast<StrContainsState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    if (byte_len > 0) {
        if (hipMemcpyAsync(wk.d_bytes[slot], wk.h_bytes[slot], byte_len,
                           hipMemcpyHostToDevice, wk.stream) != hipSuccess)
            return -1;
    }
    if (hipMemcpyAsync(wk.d_ends[slot], wk.h_ends[slot], size_t(rows + 1u) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess)
        return -1;

    const unsigned blocks = (rows + 255u) / 256u;
    if (st.count_only) {
        if (hipMemcpyAsync(wk.d_weights[slot], wk.h_weights[slot], size_t(rows) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, wk.stream) != hipSuccess)
            return -1;
        tcr_fused_contains_count_kernel<<<blocks, 256, kSmem_tcr_fused_contains_count, wk.stream>>>(
            wk.d_bytes[slot], wk.d_ends[slot], st.d_total_count,
            st.d_pat, st.d_shift, wk.d_weights[slot],
            static_cast<int>(byte_len), static_cast<int>(rows), st.negate,
            static_cast<int>(st.lit_len));
    } else {
        if (has_valid) {
            if (hipMemcpyAsync(wk.d_valid[slot], wk.h_valid[slot], rows,
                               hipMemcpyHostToDevice, wk.stream) != hipSuccess)
                return -1;
        }
        if (hipMemsetAsync(wk.d_match_cnt[slot], 0, sizeof(int32_t), wk.stream) != hipSuccess)
            return -1;
        tcr_fused_contains_mask_kernel<<<blocks, 256, kSmem_tcr_fused_contains_mask, wk.stream>>>(
            wk.d_bytes[slot], wk.d_ends[slot], wk.d_flags[slot], wk.d_match_cnt[slot],
            st.d_pat, st.d_shift, wk.d_valid[slot],
            static_cast<int>(byte_len), has_valid ? 1 : 0, static_cast<int>(rows),
            st.negate, static_cast<int>(st.lit_len));
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(wk.h_flags[slot], wk.d_flags[slot], rows,
                           hipMemcpyDeviceToHost, wk.stream) != hipSuccess ||
            hipMemcpyAsync(wk.h_match_cnt[slot], wk.d_match_cnt[slot], sizeof(int32_t),
                           hipMemcpyDeviceToHost, wk.stream) != hipSuccess)
            return -1;
    }
    if (hipGetLastError() != hipSuccess || hipEventRecord(wk.ev[slot], wk.stream) != hipSuccess)
        return -1;
    wk.pending[slot] = true;
    return 0;
}

int StrContainsWaitSlot(void *raw, unsigned worker, unsigned slot, uint32_t *match_count_out) {
    if (!raw || slot >= kSlotsPerWorker || !match_count_out) return -1;
    auto &st = *static_cast<StrContainsState *>(raw);
    if (worker >= st.workers || st.count_only) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.ev[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    *match_count_out = static_cast<uint32_t>(*wk.h_match_cnt[slot]);
    return 0;
}

int StrContainsFinishCount(void *raw, uint64_t *total_count_out) {
    if (!raw || !total_count_out) return -1;
    auto &st = *static_cast<StrContainsState *>(raw);
    if (!st.count_only) return -1;
    for (unsigned i = 0; i < st.workers; ++i) {
        if (hipStreamSynchronize(st.w[i].stream) != hipSuccess) return -1;
        st.w[i].pending[0] = st.w[i].pending[1] = false;
    }
    int64_t total = 0;
    if (hipMemcpy(&total, st.d_total_count, sizeof(total), hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    *total_count_out = static_cast<uint64_t>(total);
    return 0;
}

void StrContainsDestroy(void *raw) { delete static_cast<StrContainsState *>(raw); }

// ============================================================================
// 4. General GPU Small-Group Filtered Aggregator (<= 65,536 surviving rows)
//    100% Lock-Free, Zero-Spin, Wave32/Wave64 Deadlock-Free!
// ============================================================================
struct DevSmallText {
    const uint8_t *bytes;
    const uint32_t *ends;
    const uint8_t *valid;
};

struct SmallGrpDev {
    uint64_t count;
    uint64_t distinct_count;
    uint32_t first_row;
    uint32_t min0_owner; // 1-based row index, 0 if unset
    uint32_t min1_owner; // 1-based row index, 0 if unset
    uint32_t _pad;
};

__device__ __forceinline__ bool SmallTextEq(const DevSmallText &col, uint32_t r1, uint32_t r2) {
    const bool v1 = !col.valid || col.valid[r1] != 0;
    const bool v2 = !col.valid || col.valid[r2] != 0;
    if (v1 != v2) return false;
    if (!v1) return true;
    const uint32_t a0 = col.ends[r1], a1 = col.ends[r1 + 1u];
    const uint32_t b0 = col.ends[r2], b1 = col.ends[r2 + 1u];
    const uint32_t n = a1 - a0;
    if (n != b1 - b0) return false;
    for (uint32_t i = 0; i < n; ++i) {
        if (col.bytes[a0 + i] != col.bytes[b0 + i]) return false;
    }
    return true;
}

__device__ __forceinline__ bool SmallTextLess(const DevSmallText &col, uint32_t r1, uint32_t r2) {
    const uint32_t a0 = col.ends[r1], a1 = col.ends[r1 + 1u];
    const uint32_t b0 = col.ends[r2], b1 = col.ends[r2 + 1u];
    const uint32_t na = a1 - a0, nb = b1 - b0;
    const uint32_t n = na < nb ? na : nb;
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t ca = col.bytes[a0 + i];
        const uint8_t cb = col.bytes[b0 + i];
        if (ca != cb) return ca < cb;
    }
    return na < nb;
}

__device__ __forceinline__ void UpdateSmallMin(const DevSmallText &col, uint32_t row,
                                               uint32_t *min_owner) {
    if (col.valid && !col.valid[row]) return;
    uint32_t old = atomicCAS(min_owner, 0u, row + 1u);
    while (old && SmallTextLess(col, row, old - 1u)) {
        const uint32_t prev = atomicCAS(min_owner, old, row + 1u);
        if (prev == old) break;
        old = prev;
    }
}

__global__ void InitSmallGroupsKernel(uint32_t *owners, SmallGrpDev *groups, uint32_t cap) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cap) {
        owners[i] = 0u;
        groups[i].count = 0ULL;
        groups[i].distinct_count = 0ULL;
        groups[i].first_row = UINT32_MAX;
        groups[i].min0_owner = 0u;
        groups[i].min1_owner = 0u;
    }
}

__global__ void SmallGroupedInsertKernel(
    DevSmallText key, const uint8_t *keep, int32_t num_min, DevSmallText min0, DevSmallText min1,
    uint32_t rows, uint32_t mask, uint32_t *owners, SmallGrpDev *groups, uint32_t *row_group) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    if (keep && !keep[r]) {
        row_group[r] = UINT32_MAX;
        return;
    }
    uint64_t h = 0x3E8346939E3779B9ULL;
    if (!key.valid || key.valid[r]) {
        h = HashBytes64(key.bytes, key.ends[r], key.ends[r + 1u]);
    }
    uint32_t s = static_cast<uint32_t>(h ^ (h >> 32)) & mask;
    for (;;) {
        const uint32_t owner = atomicCAS(owners + s, 0u, r + 1u);
        if (!owner || SmallTextEq(key, r, owner - 1u)) break;
        s = (s + 1u) & mask;
    }
    row_group[r] = s;
    auto &g = groups[s];
    atomicAdd(reinterpret_cast<U64 *>(&g.count), 1ULL);
    atomicMin(&g.first_row, r);
    if (num_min >= 1) UpdateSmallMin(min0, r, &g.min0_owner);
    if (num_min >= 2) UpdateSmallMin(min1, r, &g.min1_owner);
}

__global__ void SmallGroupedDistinctI64Kernel(
    const uint32_t *row_group, const int64_t *vals, const uint8_t *valid,
    uint32_t rows, uint32_t dmask, uint32_t *dist_owners, SmallGrpDev *groups) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const uint32_t grp = row_group[r];
    if (grp == UINT32_MAX || (valid && !valid[r])) return;
    const int64_t v = vals[r];
    uint32_t s = MixPairHash1(v, static_cast<int64_t>(grp), 3u) & dmask;
    for (;;) {
        const uint32_t old = atomicCAS(dist_owners + s, 0u, r + 1u);
        if (!old) {
            atomicAdd(reinterpret_cast<U64 *>(&groups[grp].distinct_count), 1ULL);
            return;
        }
        const uint32_t o = old - 1u;
        if (row_group[o] == grp && vals[o] == v) return;
        s = (s + 1u) & dmask;
    }
}

__global__ void CollectSmallGroupsKernel(
    const uint32_t *owners, const SmallGrpDev *groups, uint32_t cap,
    SmallGroupedAggRow *out, uint32_t *out_cnt) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cap) return;
    const uint32_t own = owners[i];
    if (!own) return;
    const auto &g = groups[i];
    if (!g.count) return;
    const uint32_t pos = atomicAdd(out_cnt, 1u);
    SmallGroupedAggRow row{};
    row.key_row = own - 1u;
    row.min0_row = g.min0_owner ? (g.min0_owner - 1u) : UINT32_MAX;
    row.min1_row = g.min1_owner ? (g.min1_owner - 1u) : UINT32_MAX;
    row.first_row = g.first_row;
    row.count = g.count;
    row.distinct_count = g.distinct_count;
    out[pos] = row;
}

int SmallGroupedAggRun(const SmallGroupedAggInput *in, unsigned window,
                       SmallGroupedAggRow *out, unsigned *written) {
    if (!in || !out || !written) return -1;
    *written = 0;
    if (!in->rows || !window) return 0;
    if (in->rows > kSmallGroupedMaxRows) return 1;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) return 1;

    const uint32_t rows = in->rows;
    auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
    auto col_bytes = [&](const SmallTextCol &c) -> size_t {
        return align64(c.nbytes) + align64(size_t(rows + 1u) * sizeof(uint32_t)) +
               (c.valid ? align64(rows) : 0u);
    };

    const bool use_min0_sep = in->num_min_cols >= 1 && !(in->has_filter && in->min0_aliases_filter);
    const bool use_min1 = in->num_min_cols >= 2;
    if (in->has_filter && (!in->filter_literal || !in->filter_lit_len ||
                           in->filter_lit_len > kStrContainsMaxLiteral))
        return -1;

    size_t upload_bytes = 0;
    upload_bytes += col_bytes(in->key);
    if (in->has_filter) {
        upload_bytes += col_bytes(in->filter_col) + 128u; // pat + shift
    }
    if (use_min0_sep) upload_bytes += col_bytes(in->min0);
    if (use_min1) upload_bytes += col_bytes(in->min1);
    if (in->has_distinct_i64) {
        upload_bytes += align64(size_t(rows) * sizeof(int64_t));
        if (in->distinct_valid) upload_bytes += align64(rows);
    }

    uint32_t cap = 64u;
    while (cap < rows * 2u) cap <<= 1;
    const uint32_t dcap = in->has_distinct_i64 ? cap : 0u;

    size_t work_bytes = 0;
    work_bytes += align64(rows) + 64u; // d_keep + d_keep_cnt
    work_bytes += align64(size_t(cap) * sizeof(uint32_t));
    work_bytes += align64(size_t(cap) * sizeof(SmallGrpDev));
    work_bytes += align64(size_t(rows) * sizeof(uint32_t));
    work_bytes += align64(size_t(rows) * sizeof(SmallGroupedAggRow)) + 64u;
    if (dcap) work_bytes += align64(size_t(dcap) * sizeof(uint32_t));

    const size_t need_pinned = std::max(upload_bytes, align64(size_t(rows) * sizeof(SmallGroupedAggRow)) + 64u);
    const size_t need_device = upload_bytes + work_bytes;

    auto lease = tqex_fast_pool::Acquire(1, need_pinned, need_device);
    if (!lease.valid) return 1;
    hipStream_t stream = lease.streams[0];

    // Pack all inputs sequentially into single pinned buffer for 1 single async H2D memcpy!
    uint8_t *h_cur = lease.pinned;
    uint8_t *d_base = lease.device;
    auto pack_col = [&](const SmallTextCol &c, DevSmallText &dev_out) {
        const size_t off_b = size_t(h_cur - lease.pinned);
        if (c.nbytes) std::memcpy(h_cur, c.bytes, c.nbytes);
        dev_out.bytes = d_base + off_b;
        h_cur += align64(c.nbytes);

        const size_t off_e = size_t(h_cur - lease.pinned);
        std::memcpy(h_cur, c.ends, size_t(rows + 1u) * sizeof(uint32_t));
        dev_out.ends = reinterpret_cast<const uint32_t *>(d_base + off_e);
        h_cur += align64(size_t(rows + 1u) * sizeof(uint32_t));

        if (c.valid) {
            const size_t off_v = size_t(h_cur - lease.pinned);
            std::memcpy(h_cur, c.valid, rows);
            dev_out.valid = d_base + off_v;
            h_cur += align64(rows);
        } else {
            dev_out.valid = nullptr;
        }
    };

    DevSmallText d_key{}, d_flt{}, d_min0{}, d_min1{};
    uint8_t *d_pat = nullptr, *d_shift = nullptr;
    const int64_t *d_dist_vals = nullptr;
    const uint8_t *d_dist_valid = nullptr;

    pack_col(in->key, d_key);
    if (in->has_filter) {
        pack_col(in->filter_col, d_flt);
        const size_t off_p = size_t(h_cur - lease.pinned);
        PrepareHorspoolPattern(in->filter_literal, in->filter_lit_len, h_cur, h_cur + 64u);
        d_pat = d_base + off_p;
        d_shift = d_base + off_p + 64u;
        h_cur += 128u;
    }
    if (use_min0_sep) {
        pack_col(in->min0, d_min0);
    } else if (in->num_min_cols >= 1) {
        d_min0 = d_flt;
    }
    if (use_min1) {
        pack_col(in->min1, d_min1);
    }
    if (in->has_distinct_i64) {
        const size_t off_dv = size_t(h_cur - lease.pinned);
        std::memcpy(h_cur, in->distinct_vals, size_t(rows) * sizeof(int64_t));
        d_dist_vals = reinterpret_cast<const int64_t *>(d_base + off_dv);
        h_cur += align64(size_t(rows) * sizeof(int64_t));
        if (in->distinct_valid) {
            const size_t off_vv = size_t(h_cur - lease.pinned);
            std::memcpy(h_cur, in->distinct_valid, rows);
            d_dist_valid = d_base + off_vv;
            h_cur += align64(rows);
        }
    }

    if (hipMemcpyAsync(d_base, lease.pinned, upload_bytes, hipMemcpyHostToDevice, stream) != hipSuccess)
        return -1;

    uint8_t *d_work = d_base + upload_bytes;
    uint8_t *d_keep = d_work; d_work += align64(rows);
    int32_t *d_keep_cnt = reinterpret_cast<int32_t *>(d_work); d_work += 64u;
    uint32_t *d_owners = reinterpret_cast<uint32_t *>(d_work); d_work += align64(size_t(cap) * sizeof(uint32_t));
    SmallGrpDev *d_groups = reinterpret_cast<SmallGrpDev *>(d_work); d_work += align64(size_t(cap) * sizeof(SmallGrpDev));
    uint32_t *d_row_group = reinterpret_cast<uint32_t *>(d_work); d_work += align64(size_t(rows) * sizeof(uint32_t));
    SmallGroupedAggRow *d_out = reinterpret_cast<SmallGroupedAggRow *>(d_work);
    d_work += align64(size_t(rows) * sizeof(SmallGroupedAggRow));
    uint32_t *d_out_cnt = reinterpret_cast<uint32_t *>(d_work); d_work += 64u;
    uint32_t *d_dist_owners = dcap ? reinterpret_cast<uint32_t *>(d_work) : nullptr;

    const unsigned row_blocks = (rows + 255u) / 256u;
    const unsigned cap_blocks = (cap + 255u) / 256u;

    if (in->has_filter) {
        if (hipMemsetAsync(d_keep_cnt, 0, sizeof(int32_t), stream) != hipSuccess) return -1;
        tcr_fused_contains_mask_kernel<<<row_blocks, 256, kSmem_tcr_fused_contains_mask, stream>>>(
            const_cast<uint8_t *>(d_flt.bytes), const_cast<uint32_t *>(d_flt.ends),
            d_keep, d_keep_cnt, d_pat, d_shift,
            const_cast<uint8_t *>(d_flt.valid ? d_flt.valid : d_keep),
            static_cast<int>(in->filter_col.nbytes), d_flt.valid ? 1 : 0,
            static_cast<int>(rows), in->filter_negate ? 1 : 0,
            static_cast<int>(in->filter_lit_len));
        if (hipGetLastError() != hipSuccess) return -1;
    }

    InitSmallGroupsKernel<<<cap_blocks, 256, 0, stream>>>(d_owners, d_groups, cap);
    if (hipMemsetAsync(d_out_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    SmallGroupedInsertKernel<<<row_blocks, 256, 0, stream>>>(
        d_key, in->has_filter ? d_keep : nullptr, in->num_min_cols, d_min0, d_min1,
        rows, cap - 1u, d_owners, d_groups, d_row_group);
    if (in->has_distinct_i64) {
        if (hipMemsetAsync(d_dist_owners, 0, size_t(dcap) * sizeof(uint32_t), stream) != hipSuccess)
            return -1;
        SmallGroupedDistinctI64Kernel<<<row_blocks, 256, 0, stream>>>(
            d_row_group, d_dist_vals, d_dist_valid, rows, dcap - 1u, d_dist_owners, d_groups);
    }
    CollectSmallGroupsKernel<<<cap_blocks, 256, 0, stream>>>(d_owners, d_groups, cap, d_out, d_out_cnt);
    if (hipGetLastError() != hipSuccess) return -1;

    uint32_t active = 0;
    if (hipMemcpyAsync(&active, d_out_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (!active) return 0;

    std::vector<SmallGroupedAggRow> host_rows(active);
    if (hipMemcpyAsync(host_rows.data(), d_out, size_t(active) * sizeof(SmallGroupedAggRow),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    const unsigned take = std::min<unsigned>(window, active);
    std::partial_sort(host_rows.begin(), host_rows.begin() + take, host_rows.end(),
                      [](const SmallGroupedAggRow &a, const SmallGroupedAggRow &b) {
                          if (a.count != b.count) return a.count > b.count;
                          return a.first_row < b.first_row;
                      });
    std::memcpy(out, host_rows.data(), size_t(take) * sizeof(SmallGroupedAggRow));
    *written = take;
    return 0;
}

// ============================================================================
// 5. Exact Weighted String Group-By Count Top-N (general GROUP BY varchar ORDER BY COUNT(*) DESC LIMIT K)
//    100% Lock-Free, Zero-Spin, Wave32/Wave64 Deadlock-Free!
//    Supports BOTH weighted uncompressed slots (Dict) AND GPU FSST batch slots!
// ============================================================================
constexpr uint32_t kStrCountMaxCands = 16384u;

struct StrCountSlotDev {
    uint64_t off_len; // 0 = empty; else (uint64_t(len) << 33) | (off + 1ULL)
    uint64_t count;
};
static_assert(sizeof(StrCountSlotDev) == 16);

struct StrCountCand {
    uint64_t off_len;
    uint64_t count;
};

struct StrCountWorker {
    hipStream_t stream = nullptr;
    hipEvent_t ev[kSlotsPerWorker]{};
    uint8_t *h_bytes[kSlotsPerWorker]{};
    uint32_t *h_ends[kSlotsPerWorker]{};
    uint32_t *h_weights[kSlotsPerWorker]{};
    uint8_t *d_bytes[kSlotsPerWorker]{};
    uint32_t *d_ends[kSlotsPerWorker]{};
    uint32_t *d_weights[kSlotsPerWorker]{};
    uint64_t *d_hashes[kSlotsPerWorker]{};
    uint8_t *d_dec_bytes[kSlotsPerWorker]{};
    uint32_t *d_lens[kSlotsPerWorker]{};
    uint32_t *d_blk_sums[kSlotsPerWorker]{};
    bool pending[kSlotsPerWorker]{};
};

struct StrCountTopNState {
    tqex_fast_pool::Lease lease;
    unsigned workers = 0;
    uint32_t cap = 0;
    uint64_t pool_cap = 0;
    std::atomic<uint64_t> null_count{0};

    StrCountSlotDev *d_table = nullptr;
    uint8_t *d_pool = nullptr;
    uint64_t *d_pool_pos = nullptr;
    uint32_t *d_retry = nullptr;
    uint32_t *d_hist = nullptr;
    StrCountCand *d_cands = nullptr;
    uint32_t *d_cand_cnt = nullptr;
    StrCountWorker w[kMaxWorkers];

    ~StrCountTopNState() {
        lease.Release();
        for (void *p : {static_cast<void *>(d_table), static_cast<void *>(d_pool),
                        static_cast<void *>(d_pool_pos), static_cast<void *>(d_retry),
                        static_cast<void *>(d_hist), static_cast<void *>(d_cands),
                        static_cast<void *>(d_cand_cnt)}) {
            if (p) (void)hipFree(p);
        }
    }
};

__global__ void StrCountInsertKernel(
    const uint8_t *__restrict__ bytes, const uint32_t *__restrict__ ends,
    const uint32_t *__restrict__ weights, const uint64_t *__restrict__ hashes,
    uint32_t n, StrCountSlotDev *__restrict__ table, uint32_t table_mask,
    uint8_t *__restrict__ pool, uint64_t pool_cap, uint64_t *__restrict__ pool_pos,
    uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t b0 = ends[i];
    const uint32_t b1 = ends[i + 1u];
    const uint32_t len = b1 - b0;
    const uint64_t wt = weights ? static_cast<uint64_t>(weights[i]) : 1ULL;
    const uint64_t h = hashes[i];
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & table_mask;
    const uint8_t *src = bytes + b0;
    const volatile uint8_t *v_pool = pool;

    uint64_t cand_ol = 0ULL;
    for (uint32_t probe = 0; probe < 1024u; ++probe) {
        const uint32_t s = (base + probe) & table_mask;
        auto &slot = table[s];
        uint64_t cur = __hip_atomic_load(&slot.off_len, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (!cur) {
            if (!cand_ol) {
                uint64_t off = 0ULL;
                if (len > 0u) {
                    const uint64_t alloc_len = (static_cast<uint64_t>(len) + 7ULL) & ~7ULL;
                    off = atomicAdd(reinterpret_cast<U64 *>(pool_pos), static_cast<U64>(alloc_len));
                    if (off > pool_cap || alloc_len > pool_cap - off) {
                        atomicOr(retry, 1u);
                        return;
                    }
                    uint8_t *dst = pool + off;
                    uint32_t k = 0;
                    for (; k + 8u <= len; k += 8u) {
                        uint64_t w;
                        __builtin_memcpy(&w, src + k, 8);
                        __builtin_memcpy(dst + k, &w, 8);
                    }
                    for (; k < len; ++k) dst[k] = src[k];
                    __threadfence();
                }
                cand_ol = (static_cast<uint64_t>(len) << 33) | (off + 1ULL);
            }
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&slot.off_len),
                                            0ULL, static_cast<U64>(cand_ol));
            if (prev == 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(&slot.count), static_cast<U64>(wt));
                return;
            }
            cur = prev;
        }
        const uint32_t slen = static_cast<uint32_t>(cur >> 33);
        if (slen == len) {
            const uint64_t soff = (cur & 0x1FFFFFFFFULL) - 1ULL;
            if (len == 0u || VolatileWordBytesEq(src, v_pool + soff, len)) {
                atomicAdd(reinterpret_cast<U64 *>(&slot.count), static_cast<U64>(wt));
                return;
            }
        }
    }
    atomicOr(retry, 2u);
}

__global__ void StrCountHistKernel(const StrCountSlotDev *__restrict__ table, uint32_t cap,
                                   uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < cap; i += blockDim.x * gridDim.x) {
        const uint64_t c = table[i].count;
        if (c > 0ULL) {
            const uint32_t bin = 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
            atomicAdd(sh + bin, 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x]) atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
}

__global__ void StrCountCollectKernel(const StrCountSlotDev *__restrict__ table, uint32_t cap,
                                      uint64_t min_count, StrCountCand *__restrict__ out,
                                      uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < cap; i += blockDim.x * gridDim.x) {
        const uint64_t c = table[i].count;
        if (c >= min_count && table[i].off_len != 0ULL) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kStrCountMaxCands) {
                out[pos] = {table[i].off_len, c};
            }
        }
    }
}

void *StrCountTopNCreate(unsigned workers, uint64_t row_bound, uint64_t budget_bytes) {
    int dev = -1;
    if (!workers || workers > kMaxWorkers || hipGetDevice(&dev) != hipSuccess || dev != 0)
        return nullptr;

    uint32_t cap = (1u << 20);
    uint64_t pool_cap = (128ULL << 20);
    if (row_bound >= 25000000ULL) {
        cap = (budget_bytes >= (5ULL << 30)) ? (1u << 25) : (1u << 24);
        pool_cap = (budget_bytes >= (6ULL << 30))
                       ? (4864ULL << 20)
                       : ((budget_bytes >= (3ULL << 30)) ? (2048ULL << 20) : (1024ULL << 20));
    } else if (row_bound >= 2000000ULL) {
        cap = (1u << 23);
        pool_cap = (budget_bytes >= (2ULL << 30)) ? (1024ULL << 20) : (512ULL << 20);
    }

    const uint64_t table_bytes = uint64_t(cap) * sizeof(StrCountSlotDev);
    const uint64_t stage_bytes = uint64_t(workers) * (24ULL << 20);
    if (budget_bytes < table_bytes + pool_cap + stage_bytes) return nullptr;

    std::unique_ptr<StrCountTopNState> st(new (std::nothrow) StrCountTopNState);
    if (!st) return nullptr;
    st->workers = workers;
    st->cap = cap;
    st->pool_cap = pool_cap;

    auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
    const size_t b_bytes = align64(std::max<size_t>(kStrCountMaxBytes, FsstSlotAlignedBytes()));
    const size_t b_ends = align64((kStrCountMaxRows + 1u) * sizeof(uint32_t));
    const size_t b_wt = align64(kStrCountMaxRows * sizeof(uint32_t));
    const size_t b_hash = align64(kStrCountMaxRows * sizeof(uint64_t));
    const size_t b_dec = align64(kFsstMaxDecodedBytes);
    const size_t b_lens = align64(kFsstMaxRows * sizeof(uint32_t));
    const size_t b_bsum = align64(kFsstMaxBlocks * sizeof(uint32_t));

    const size_t total_pinned = size_t(workers) * kSlotsPerWorker * (b_bytes + b_ends + b_wt);
    const size_t total_device =
        size_t(workers) * kSlotsPerWorker * (b_bytes + b_ends + b_wt + b_hash + b_dec + b_lens + b_bsum);

    st->lease = tqex_fast_pool::Acquire(workers, total_pinned, total_device);
    if (!st->lease.valid) return nullptr;

    if (hipMalloc(&st->d_table, table_bytes) != hipSuccess ||
        hipMalloc(&st->d_pool, pool_cap) != hipSuccess ||
        hipMalloc(&st->d_pool_pos, sizeof(uint64_t)) != hipSuccess ||
        hipMalloc(&st->d_retry, sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_hist, 64u * sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_cands, kStrCountMaxCands * sizeof(StrCountCand)) != hipSuccess ||
        hipMalloc(&st->d_cand_cnt, sizeof(uint32_t)) != hipSuccess)
        return nullptr;

    auto init_st = hipStreamPerThread;
    if (hipMemsetAsync(st->d_table, 0, table_bytes, init_st) != hipSuccess ||
        hipMemsetAsync(st->d_pool_pos, 0, sizeof(uint64_t), init_st) != hipSuccess ||
        hipMemsetAsync(st->d_retry, 0, sizeof(uint32_t), init_st) != hipSuccess ||
        hipMemsetAsync(st->d_hist, 0, 64u * sizeof(uint32_t), init_st) != hipSuccess ||
        hipMemsetAsync(st->d_cand_cnt, 0, sizeof(uint32_t), init_st) != hipSuccess ||
        hipStreamSynchronize(init_st) != hipSuccess)
        return nullptr;

    uint8_t *hp = st->lease.pinned;
    uint8_t *dp = st->lease.device;
    for (unsigned i = 0; i < workers; ++i) {
        auto &wk = st->w[i];
        wk.stream = st->lease.streams[i];
        for (unsigned s = 0; s < kSlotsPerWorker; ++s) {
            wk.ev[s] = st->lease.events[i][s];
            wk.h_bytes[s] = hp; hp += b_bytes;
            wk.h_ends[s] = reinterpret_cast<uint32_t *>(hp); hp += b_ends;
            wk.h_weights[s] = reinterpret_cast<uint32_t *>(hp); hp += b_wt;
            wk.d_bytes[s] = dp; dp += b_bytes;
            wk.d_ends[s] = reinterpret_cast<uint32_t *>(dp); dp += b_ends;
            wk.d_weights[s] = reinterpret_cast<uint32_t *>(dp); dp += b_wt;
            wk.d_hashes[s] = reinterpret_cast<uint64_t *>(dp); dp += b_hash;
            wk.d_dec_bytes[s] = dp; dp += b_dec;
            wk.d_lens[s] = reinterpret_cast<uint32_t *>(dp); dp += b_lens;
            wk.d_blk_sums[s] = reinterpret_cast<uint32_t *>(dp); dp += b_bsum;
        }
    }
    return st.release();
}

int StrCountTopNAcquireSlot(void *raw, unsigned worker, unsigned slot, StringCountSlot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<StrCountTopNState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.ev[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    out->bytes = wk.h_bytes[slot];
    out->ends = wk.h_ends[slot];
    out->weights = wk.h_weights[slot];
    return 0;
}

int StrCountTopNAcquireFsstSlot(void *raw, unsigned worker, unsigned slot, FsstBatchSlot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<StrCountTopNState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.ev[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    ExportFsstBatchSlot(CarveFsstView(wk.h_bytes[slot]), out);
    return 0;
}

int StrCountTopNSubmitSlot(void *raw, unsigned worker, unsigned slot, unsigned rows,
                           unsigned byte_len) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kStrCountMaxRows ||
        byte_len > kStrCountMaxBytes)
        return -1;
    auto &st = *static_cast<StrCountTopNState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    if (byte_len > 0 &&
        hipMemcpyAsync(wk.d_bytes[slot], wk.h_bytes[slot], byte_len,
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess)
        return -1;
    if (hipMemcpyAsync(wk.d_ends[slot], wk.h_ends[slot], size_t(rows + 1u) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess ||
        hipMemcpyAsync(wk.d_weights[slot], wk.h_weights[slot], size_t(rows) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess)
        return -1;

    const unsigned blocks = (rows + 255u) / 256u;
    tcr_fused_string_hash_batch_kernel<<<blocks, 256, 0, wk.stream>>>(
        wk.d_bytes[slot], wk.d_ends[slot], wk.d_hashes[slot],
        static_cast<int>(byte_len), static_cast<int>(rows));
    StrCountInsertKernel<<<blocks, 256, 0, wk.stream>>>(
        wk.d_bytes[slot], wk.d_ends[slot], wk.d_weights[slot], wk.d_hashes[slot], rows,
        st.d_table, st.cap - 1u, st.d_pool, st.pool_cap, st.d_pool_pos, st.d_retry);
    if (hipGetLastError() != hipSuccess || hipEventRecord(wk.ev[slot], wk.stream) != hipSuccess)
        return -1;
    wk.pending[slot] = true;
    return 0;
}

int StrCountTopNSubmitFsstSlot(void *raw, unsigned worker, unsigned slot, unsigned rows,
                               unsigned cbyte_len, unsigned num_segs, unsigned num_blocks) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kFsstMaxRows ||
        cbyte_len > kFsstMaxCBytes || !num_segs || num_segs > kFsstMaxSegs ||
        !num_blocks || num_blocks > kFsstMaxBlocks)
        return -1;
    auto &st = *static_cast<StrCountTopNState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    const auto hv = CarveFsstView(wk.h_bytes[slot]);
    const auto dv = CarveFsstView(wk.d_bytes[slot]);
    if (CopyFsstSlotH2D(hv, dv, rows, cbyte_len, num_segs, num_blocks, false, wk.stream) != 0 ||
        LaunchFsstDecodeToVram(dv, wk.d_lens[slot], wk.d_blk_sums[slot], wk.d_ends[slot],
                               wk.d_dec_bytes[slot], rows, cbyte_len, num_segs, num_blocks,
                               wk.stream) != 0)
        return -1;

    const unsigned blocks = (rows + 255u) / 256u;
    tcr_fused_string_hash_batch_kernel<<<blocks, 256, 0, wk.stream>>>(
        wk.d_dec_bytes[slot], wk.d_ends[slot], wk.d_hashes[slot],
        static_cast<int>(kFsstMaxDecodedBytes), static_cast<int>(rows));
    StrCountInsertKernel<<<blocks, 256, 0, wk.stream>>>(
        wk.d_dec_bytes[slot], wk.d_ends[slot], nullptr, wk.d_hashes[slot], rows,
        st.d_table, st.cap - 1u, st.d_pool, st.pool_cap, st.d_pool_pos, st.d_retry);
    if (hipGetLastError() != hipSuccess || hipEventRecord(wk.ev[slot], wk.stream) != hipSuccess)
        return -1;
    wk.pending[slot] = true;
    return 0;
}

int StrCountTopNAddNullCount(void *raw, uint64_t null_rows) {
    if (!raw) return -1;
    static_cast<StrCountTopNState *>(raw)->null_count.fetch_add(null_rows, std::memory_order_relaxed);
    return 0;
}

int StrCountTopNFinish(void *raw, unsigned window, StringCountEmitFn emit, void *user_ctx) {
    if (!raw || !emit || !window) return -1;
    auto &st = *static_cast<StrCountTopNState *>(raw);
    for (unsigned i = 0; i < st.workers; ++i) {
        if (hipStreamSynchronize(st.w[i].stream) != hipSuccess) return -1;
        st.w[i].pending[0] = st.w[i].pending[1] = false;
    }
    uint32_t retry = 0;
    if (hipMemcpy(&retry, st.d_retry, sizeof(retry), hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    if (std::getenv("TQEX_COMPACT_COUNT_TRACE")) {
        uint64_t pp = 0;
        (void)hipMemcpy(&pp, st.d_pool_pos, sizeof(pp), hipMemcpyDeviceToHost);
        std::fprintf(stderr, "StrCountTopNFinish retry=%u cap=%u pool=%llu/%llu\n",
                     retry, st.cap, static_cast<unsigned long long>(pp),
                     static_cast<unsigned long long>(st.pool_cap));
    }
    if (retry) return 1;

    auto stream = hipStreamPerThread;
    StrCountHistKernel<<<1024, 256, 0, stream>>>(st.d_table, st.cap, st.d_hist);
    uint32_t h_hist[64]{};
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, st.d_hist, sizeof(h_hist), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    uint64_t total_groups = 0;
    uint64_t min_thresh = 1ULL;
    for (int b = 63; b >= 0; --b) {
        total_groups += h_hist[b];
        if (total_groups >= window) {
            min_thresh = (b == 0) ? 1ULL : (1ULL << b);
            break;
        }
    }

    uint32_t cand_cnt = 0;
    if (total_groups > 0) {
        StrCountCollectKernel<<<1024, 256, 0, stream>>>(
            st.d_table, st.cap, min_thresh, st.d_cands, st.d_cand_cnt);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&cand_cnt, st.d_cand_cnt, sizeof(cand_cnt), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        if (cand_cnt > kStrCountMaxCands) {
            // Massive tie at min_thresh: try strictly above min_thresh first; if still > cap, retry.
            uint32_t hi_cnt = 0;
            if (hipMemsetAsync(st.d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            StrCountCollectKernel<<<1024, 256, 0, stream>>>(
                st.d_table, st.cap, min_thresh + 1ULL, st.d_cands, st.d_cand_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&hi_cnt, st.d_cand_cnt, sizeof(hi_cnt), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            if (hi_cnt >= window && hi_cnt <= kStrCountMaxCands) {
                cand_cnt = hi_cnt;
            } else {
                return 1;
            }
        }
    }

    struct HostRow {
        std::vector<uint8_t> key;
        uint64_t count = 0;
        bool is_null = false;
    };
    std::vector<HostRow> rows;
    rows.reserve(cand_cnt + 1u);

    if (cand_cnt > 0) {
        std::vector<StrCountCand> cands(cand_cnt);
        if (hipMemcpy(cands.data(), st.d_cands, cand_cnt * sizeof(StrCountCand),
                      hipMemcpyDeviceToHost) != hipSuccess)
            return -1;
        std::sort(cands.begin(), cands.end(), [](const StrCountCand &a, const StrCountCand &b) {
            return a.count > b.count;
        });
        // Fetch exact bytes for top window + any ties at boundary.
        const uint64_t cutoff = (cand_cnt > window) ? cands[window - 1u].count : 0ULL;
        uint32_t fetch_n = 0;
        while (fetch_n < cand_cnt && (fetch_n < window || cands[fetch_n].count == cutoff)) {
            ++fetch_n;
        }
        rows.resize(fetch_n);
        for (uint32_t i = 0; i < fetch_n; ++i) {
            const uint32_t len = static_cast<uint32_t>(cands[i].off_len >> 33);
            const uint64_t off = (cands[i].off_len & 0x1FFFFFFFFULL) - 1ULL;
            rows[i].count = cands[i].count;
            if (len > 0) {
                rows[i].key.resize(len);
                if (hipMemcpyAsync(rows[i].key.data(), st.d_pool + off, len,
                                   hipMemcpyDeviceToHost, stream) != hipSuccess)
                    return -1;
            }
        }
        if (hipStreamSynchronize(stream) != hipSuccess) return -1;
    }

    const uint64_t nulls = st.null_count.load(std::memory_order_relaxed);
    if (nulls > 0) {
        HostRow nr;
        nr.count = nulls;
        nr.is_null = true;
        rows.push_back(std::move(nr));
    }

    std::sort(rows.begin(), rows.end(), [](const HostRow &a, const HostRow &b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.is_null != b.is_null) return !a.is_null;
        return a.key < b.key;
    });

    const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
    for (unsigned i = 0; i < take; ++i) {
        const auto &r = rows[i];
        if (emit(user_ctx, r.key.empty() ? nullptr : r.key.data(),
                 static_cast<uint32_t>(r.key.size()), r.is_null ? 1 : 0, r.count) != 0)
            return -1;
    }
    return 0;
}

void StrCountTopNDestroy(void *raw) { delete static_cast<StrCountTopNState *>(raw); }

} // namespace

extern "C" const tqex_tcr_fused::StringDistinctAPI *tqex_tl_string_distinct_v1() {
    static const tqex_tcr_fused::StringDistinctAPI api{
        StrDistinctCreate, StrDistinctAcquireSlot, StrDistinctSubmitSlot,
        StrDistinctAcquireFsstSlot, StrDistinctSubmitFsstSlot,
        StrDistinctFinish, StrDistinctDestroy};
    return &api;
}

extern "C" const tqex_tcr_fused::StringKeyAggAPI *tqex_tl_string_key_agg_v1() {
    static const tqex_tcr_fused::StringKeyAggAPI api{
        StrKeyAggCreate, StrKeyAggAcquireSlot, StrKeyAggSubmitSlot,
        StrKeyAggAcquireFsstSlot, StrKeyAggSubmitFsstSlot,
        StrKeyAggFinish, StrKeyAggDestroy};
    return &api;
}

extern "C" const tqex_tcr_fused::StringContainsAPI *tqex_tl_string_contains_v1() {
    static const tqex_tcr_fused::StringContainsAPI api{
        StrContainsCreate, StrContainsAcquireSlot, StrContainsSubmitSlot,
        StrContainsAcquireFsstSlot, StrContainsSubmitFsstSlot,
        StrContainsWaitSlot, StrContainsFinishCount, StrContainsDestroy};
    return &api;
}

extern "C" const tqex_tcr_fused::SmallGroupedAggAPI *tqex_tl_small_grouped_agg_v1() {
    static const tqex_tcr_fused::SmallGroupedAggAPI api{SmallGroupedAggRun};
    return &api;
}

extern "C" const tqex_tcr_fused::StringCountTopNAPI *tqex_tl_string_count_topn_v1() {
    static const tqex_tcr_fused::StringCountTopNAPI api{
        StrCountTopNCreate, StrCountTopNAcquireSlot, StrCountTopNSubmitSlot,
        StrCountTopNAcquireFsstSlot, StrCountTopNSubmitFsstSlot,
        StrCountTopNAddNullCount, StrCountTopNFinish, StrCountTopNDestroy};
    return &api;
}

namespace tqex_gpu_store_internal {
namespace {
__global__ void WarmupTcrStringFusedApiNoopKernel() {}
} // namespace
void WarmupTcrStringFusedApiModule(hipStream_t stream) {
    WarmupTcrStringFusedApiNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tqex_gpu_store_internal
