// SPDX-License-Identifier: Apache-2.0
// Host + device orchestration for coarse-grained TileLang-backed fused TCR GPU operators.
// Zero LibTorch dependency; compiles identically for NVIDIA CUDA and AMD ROCm HIP.
#include "tqex_tcr_fused_c_api.h"
#include "tqex_tl_tcr_generated.hpp"
#include "tqex_fast_pool.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <memory>
#include <vector>

namespace {
using namespace tqex_tcr_fused;
using U64 = unsigned long long;

constexpr unsigned kReduceBlocks = 256;
constexpr unsigned kReduceThreads = 256;

// ============================================================================
// 1. Pinned Double-Buffered Async Fixed-Width Scan-Reduce (TileLang kernels)
// ============================================================================
struct FixedReduceWorker {
    hipStream_t stream = nullptr;
    hipEvent_t events[kSlotsPerWorker]{};
    void *h_col0[kSlotsPerWorker]{};
    void *h_col1[kSlotsPerWorker]{};
    uint8_t *h_valid[kSlotsPerWorker]{};
    void *d_col0[kSlotsPerWorker]{};
    void *d_col1[kSlotsPerWorker]{};
    uint8_t *d_valid[kSlotsPerWorker]{};
    bool pending[kSlotsPerWorker]{};
    int64_t *d_out = nullptr;     // 6 x int64
    int32_t *d_minmax = nullptr;  // 2 x int32
};

struct FixedReduceState {
    tqex_fast_pool::Lease lease;
    int32_t mode = 0;
    unsigned workers = 0;
    int32_t pred_op = 0;
    int32_t cmp_val = 0;
    size_t col0_elem_bytes = 2;
    size_t col1_elem_bytes = 0;
    FixedReduceWorker w[kMaxWorkers];

    ~FixedReduceState() { lease.Release(); }
};

void *FixedCreate(int32_t mode, unsigned workers, int32_t pred_op, int32_t cmp_val) {
    int dev = -1;
    if (!workers || workers > kMaxWorkers || hipGetDevice(&dev) != hipSuccess || dev != 0)
        return nullptr;
    if (mode < FIXED_FILTER_COUNT_I16 || mode > FIXED_REDUCE_2COL_I64_128)
        return nullptr;

    std::unique_ptr<FixedReduceState> st(new (std::nothrow) FixedReduceState);
    if (!st) return nullptr;
    st->mode = mode;
    st->workers = workers;
    st->pred_op = pred_op;
    st->cmp_val = cmp_val;

    switch (mode) {
    case FIXED_FILTER_COUNT_I16:
    case FIXED_REDUCE_1COL_I16:
        st->col0_elem_bytes = sizeof(int16_t);
        st->col1_elem_bytes = 0;
        break;
    case FIXED_REDUCE_2COL_I16:
        st->col0_elem_bytes = sizeof(int16_t);
        st->col1_elem_bytes = sizeof(int16_t);
        break;
    case FIXED_REDUCE_1COL_I64_128:
        st->col0_elem_bytes = sizeof(int64_t);
        st->col1_elem_bytes = 0;
        break;
    case FIXED_MINMAX_I32:
        st->col0_elem_bytes = sizeof(int32_t);
        st->col1_elem_bytes = 0;
        break;
    case FIXED_REDUCE_2COL_I64_128:
        st->col0_elem_bytes = sizeof(int64_t);
        st->col1_elem_bytes = sizeof(int64_t);
        break;
    default:
        return nullptr;
    }

    auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
    const size_t slot_bytes = align64(st->col0_elem_bytes * kPacketRows) +
                              align64(st->col1_elem_bytes * kPacketRows) + align64(kPacketRows);
    const size_t total_pinned = size_t(workers) * kSlotsPerWorker * slot_bytes;
    const size_t total_device = total_pinned + size_t(workers) * 256u;
    st->lease = tqex_fast_pool::Acquire(workers, total_pinned, total_device);
    if (!st->lease.valid) return nullptr;

    uint8_t *hp = st->lease.pinned;
    uint8_t *dp = st->lease.device;
    const int32_t init_minmax[2] = {INT32_MAX, INT32_MIN};
    for (unsigned i = 0; i < workers; ++i) {
        auto &wk = st->w[i];
        wk.stream = st->lease.streams[i];
        wk.d_out = reinterpret_cast<int64_t *>(dp);
        dp += 64;
        wk.d_minmax = reinterpret_cast<int32_t *>(dp);
        dp += 64;
        if (hipMemsetAsync(wk.d_out, 0, 6 * sizeof(int64_t), wk.stream) != hipSuccess)
            return nullptr;
        if (mode == FIXED_MINMAX_I32) {
            if (hipMemcpyAsync(wk.d_minmax, init_minmax, sizeof(init_minmax),
                               hipMemcpyHostToDevice, wk.stream) != hipSuccess)
                return nullptr;
        }
        for (unsigned s = 0; s < kSlotsPerWorker; ++s) {
            wk.events[s] = st->lease.events[i][s];
            const size_t b0 = align64(st->col0_elem_bytes * kPacketRows);
            const size_t b1 = align64(st->col1_elem_bytes * kPacketRows);
            const size_t bv = align64(kPacketRows);
            wk.h_col0[s] = hp; hp += b0;
            wk.d_col0[s] = dp; dp += b0;
            if (b1 > 0) {
                wk.h_col1[s] = hp; hp += b1;
                wk.d_col1[s] = dp; dp += b1;
            }
            wk.h_valid[s] = hp; hp += bv;
            wk.d_valid[s] = dp; dp += bv;
        }
    }
    return st.release();
}

int FixedAcquireSlot(void *raw, unsigned worker, unsigned slot, FixedReduceSlot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<FixedReduceState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.events[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    out->col0 = wk.h_col0[slot];
    out->col1 = wk.h_col1[slot];
    out->valid = wk.h_valid[slot];
    return 0;
}

int FixedSubmitSlot(void *raw, unsigned worker, unsigned slot, unsigned rows, int32_t has_valid) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kPacketRows) return -1;
    auto &st = *static_cast<FixedReduceState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    if (hipMemcpyAsync(wk.d_col0[slot], wk.h_col0[slot], st.col0_elem_bytes * rows,
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess)
        return -1;
    if (st.col1_elem_bytes > 0) {
        if (hipMemcpyAsync(wk.d_col1[slot], wk.h_col1[slot], st.col1_elem_bytes * rows,
                           hipMemcpyHostToDevice, wk.stream) != hipSuccess)
            return -1;
    }
    if (has_valid) {
        if (hipMemcpyAsync(wk.d_valid[slot], wk.h_valid[slot], rows,
                           hipMemcpyHostToDevice, wk.stream) != hipSuccess)
            return -1;
    }

    const int n = static_cast<int>(rows);
    switch (st.mode) {
    case FIXED_FILTER_COUNT_I16:
        tcr_fused_filter_count_i16_kernel<<<kReduceBlocks, kReduceThreads,
                                            kSmem_tcr_fused_filter_count_i16, wk.stream>>>(
            wk.d_out, wk.d_valid[slot], static_cast<short *>(wk.d_col0[slot]),
            st.cmp_val, has_valid, n, st.pred_op);
        break;
    case FIXED_REDUCE_1COL_I16:
        tcr_fused_reduce_1col_i16_kernel<<<kReduceBlocks, kReduceThreads,
                                           kSmem_tcr_fused_reduce_1col_i16, wk.stream>>>(
            wk.d_out, wk.d_valid[slot], static_cast<short *>(wk.d_col0[slot]), has_valid, n);
        break;
    case FIXED_REDUCE_2COL_I16:
        tcr_fused_reduce_2col_i16_kernel<<<kReduceBlocks, kReduceThreads,
                                           kSmem_tcr_fused_reduce_2col_i16, wk.stream>>>(
            static_cast<short *>(wk.d_col0[slot]), static_cast<short *>(wk.d_col1[slot]),
            wk.d_out, wk.d_valid[slot], has_valid, n);
        break;
    case FIXED_REDUCE_1COL_I64_128:
        tcr_fused_reduce_1col_i64_exact128_kernel<<<kReduceBlocks, kReduceThreads,
                                                    kSmem_tcr_fused_reduce_1col_i64_exact128,
                                                    wk.stream>>>(
            wk.d_out, wk.d_valid[slot], static_cast<int64_t *>(wk.d_col0[slot]), has_valid, n);
        break;
    case FIXED_MINMAX_I32:
        tcr_fused_minmax_i32_kernel<<<kReduceBlocks, kReduceThreads,
                                      kSmem_tcr_fused_minmax_i32, wk.stream>>>(
            wk.d_out, wk.d_minmax, wk.d_valid[slot], static_cast<int *>(wk.d_col0[slot]),
            has_valid, n);
        break;
    case FIXED_REDUCE_2COL_I64_128:
        tcr_fused_reduce_2col_i64_exact128_kernel<<<kReduceBlocks, kReduceThreads,
                                                    kSmem_tcr_fused_reduce_2col_i64_exact128,
                                                    wk.stream>>>(
            static_cast<int64_t *>(wk.d_col0[slot]), static_cast<int64_t *>(wk.d_col1[slot]),
            wk.d_out, wk.d_valid[slot], has_valid, n);
        break;
    default:
        return -1;
    }

    if (hipGetLastError() != hipSuccess) return -1;
    if (hipEventRecord(wk.events[slot], wk.stream) != hipSuccess) return -1;
    wk.pending[slot] = true;
    return 0;
}

int FixedFinish(void *raw, FixedReduceResult *out) {
    if (!raw || !out) return -1;
    auto &st = *static_cast<FixedReduceState *>(raw);
    std::memset(out, 0, sizeof(*out));
    out->min_i32 = INT32_MAX;
    out->max_i32 = INT32_MIN;

    for (unsigned i = 0; i < st.workers; ++i) {
        auto &wk = st.w[i];
        int64_t buf[6]{};
        if (hipMemcpyAsync(buf, wk.d_out, sizeof(buf), hipMemcpyDeviceToHost, wk.stream) != hipSuccess)
            return -1;
        int32_t mm[2]{INT32_MAX, INT32_MIN};
        if (st.mode == FIXED_MINMAX_I32) {
            if (hipMemcpyAsync(mm, wk.d_minmax, sizeof(mm), hipMemcpyDeviceToHost, wk.stream) != hipSuccess)
                return -1;
        }
        if (hipStreamSynchronize(wk.stream) != hipSuccess) return -1;
        wk.pending[0] = wk.pending[1] = false;

        switch (st.mode) {
        case FIXED_FILTER_COUNT_I16:
            out->sum0_lo += buf[0];
            out->count0 += buf[0];
            break;
        case FIXED_REDUCE_1COL_I16:
            out->sum0_lo += buf[0];
            out->count0 += buf[1];
            break;
        case FIXED_REDUCE_2COL_I16:
            out->sum0_lo += buf[0];
            out->count0 += buf[1];
            out->sum1 += buf[2];
            out->count1 += buf[3];
            break;
        case FIXED_REDUCE_1COL_I64_128:
            out->sum0_hi += buf[0];
            out->sum0_lo += buf[1];
            out->count0 += buf[2];
            break;
        case FIXED_MINMAX_I32:
            if (buf[0] > 0) {
                if (mm[0] < out->min_i32) out->min_i32 = mm[0];
                if (mm[1] > out->max_i32) out->max_i32 = mm[1];
                out->count0 += buf[0];
            }
            break;
        case FIXED_REDUCE_2COL_I64_128:
            out->sum0_hi += buf[0];
            out->sum0_lo += buf[1];
            out->count0 += buf[2];
            out->sum1_hi += buf[3];
            out->sum1 += buf[4];
            out->count1 += buf[5];
            break;
        }
    }
    return 0;
}

void FixedDestroy(void *raw) { delete static_cast<FixedReduceState *>(raw); }

// ============================================================================
// 2. Pinned Double-Buffered Async Exact INT64 Distinct (TileLang kernel)
// ============================================================================
struct DistinctWorker {
    hipStream_t stream = nullptr;
    hipEvent_t events[kSlotsPerWorker]{};
    int64_t *h_vals[kSlotsPerWorker]{};
    uint8_t *h_valid[kSlotsPerWorker]{};
    int64_t *d_vals[kSlotsPerWorker]{};
    uint8_t *d_valid[kSlotsPerWorker]{};
    bool pending[kSlotsPerWorker]{};
};

struct DistinctI64State {
    tqex_fast_pool::Lease lease;
    unsigned workers = 0;
    uint32_t cap = 0;
    uint64_t *d_table = nullptr;
    uint64_t *d_count = nullptr; // [0]=nonzero unique count, [1]=has_zero
    uint32_t *d_retry = nullptr;
    DistinctWorker w[kMaxWorkers];

    ~DistinctI64State() {
        lease.Release();
        if (d_table) (void)hipFree(d_table);
        if (d_count) (void)hipFree(d_count);
        if (d_retry) (void)hipFree(d_retry);
    }
};

void *DistinctCreate(unsigned workers, uint64_t row_bound, uint64_t budget_bytes) {
    int dev = -1;
    if (!workers || workers > kMaxWorkers || hipGetDevice(&dev) != hipSuccess || dev != 0)
        return nullptr;
    uint32_t cap = 2048;
    const uint64_t max_cap = (budget_bytes >= (2ull << 30)) ? (1ull << 27) : (1ull << 26);
    const uint64_t target = std::min<uint64_t>(std::max<uint64_t>(2048, row_bound * 2), max_cap);
    while (cap < target && cap < max_cap) cap *= 2;

    const uint64_t staging_bytes = uint64_t(workers) * kSlotsPerWorker * kPacketRows * 9ull;
    const uint64_t needed = uint64_t(cap) * sizeof(uint64_t) + staging_bytes + 64;
    if (budget_bytes < needed) return nullptr;

    std::unique_ptr<DistinctI64State> st(new (std::nothrow) DistinctI64State);
    if (!st) return nullptr;
    st->workers = workers;
    st->cap = cap;

    if (hipMalloc(&st->d_table, uint64_t(cap) * sizeof(uint64_t)) != hipSuccess ||
        hipMalloc(&st->d_count, 2 * sizeof(uint64_t)) != hipSuccess ||
        hipMalloc(&st->d_retry, sizeof(uint32_t)) != hipSuccess ||
        hipMemset(st->d_table, 0, uint64_t(cap) * sizeof(uint64_t)) != hipSuccess ||
        hipMemset(st->d_count, 0, 2 * sizeof(uint64_t)) != hipSuccess ||
        hipMemset(st->d_retry, 0, sizeof(uint32_t)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess)
        return nullptr;

    const size_t vals_b = sizeof(int64_t) * kPacketRows;
    const size_t valid_b = kPacketRows;
    const size_t per_slot = vals_b + valid_b;
    const size_t total_stage = size_t(workers) * kSlotsPerWorker * per_slot;
    st->lease = tqex_fast_pool::Acquire(workers, total_stage, total_stage);
    if (!st->lease.valid) return nullptr;

    uint8_t *hp = st->lease.pinned;
    uint8_t *dp = st->lease.device;
    for (unsigned i = 0; i < workers; ++i) {
        auto &wk = st->w[i];
        wk.stream = st->lease.streams[i];
        for (unsigned s = 0; s < kSlotsPerWorker; ++s) {
            wk.events[s] = st->lease.events[i][s];
            wk.h_vals[s] = reinterpret_cast<int64_t *>(hp); hp += vals_b;
            wk.h_valid[s] = hp; hp += valid_b;
            wk.d_vals[s] = reinterpret_cast<int64_t *>(dp); dp += vals_b;
            wk.d_valid[s] = dp; dp += valid_b;
        }
    }
    return st.release();
}

int DistinctAcquireSlot(void *raw, unsigned worker, unsigned slot, DistinctI64Slot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<DistinctI64State *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.events[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    out->values = wk.h_vals[slot];
    out->valid = wk.h_valid[slot];
    return 0;
}

int DistinctSubmitSlot(void *raw, unsigned worker, unsigned slot, unsigned rows, int32_t has_valid) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kPacketRows) return -1;
    auto &st = *static_cast<DistinctI64State *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    if (hipMemcpyAsync(wk.d_vals[slot], wk.h_vals[slot], sizeof(int64_t) * rows,
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess)
        return -1;
    if (has_valid) {
        if (hipMemcpyAsync(wk.d_valid[slot], wk.h_valid[slot], rows,
                           hipMemcpyHostToDevice, wk.stream) != hipSuccess)
            return -1;
    }
    const unsigned blocks = (rows + 255u) / 256u;
    tcr_fused_distinct_insert_i64_kernel<<<blocks, 256, 0, wk.stream>>>(
        st.d_count, st.d_retry, st.d_table, wk.d_valid[slot], wk.d_vals[slot],
        static_cast<int>(st.cap), st.cap - 1u, has_valid, static_cast<int>(rows));
    if (hipGetLastError() != hipSuccess) return -1;
    if (hipEventRecord(wk.events[slot], wk.stream) != hipSuccess) return -1;
    wk.pending[slot] = true;
    return 0;
}

int DistinctFinish(void *raw, uint64_t *distinct_count) {
    if (!raw || !distinct_count) return -1;
    auto &st = *static_cast<DistinctI64State *>(raw);
    for (unsigned i = 0; i < st.workers; ++i) {
        if (hipStreamSynchronize(st.w[i].stream) != hipSuccess) return -1;
        st.w[i].pending[0] = st.w[i].pending[1] = false;
    }
    uint32_t retry = 0;
    uint64_t counts[2]{};
    if (hipMemcpy(&retry, st.d_retry, sizeof(retry), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(counts, st.d_count, sizeof(counts), hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    if (retry) return 1;
    *distinct_count = counts[0] + counts[1];
    return 0;
}

void DistinctDestroy(void *raw) { delete static_cast<DistinctI64State *>(raw); }

// ============================================================================
// 3. 2-Stage Exact Heavy-Hitter Grouped Pair Agg (TileLang Bloom + Inline Hash)
// ============================================================================
constexpr uint32_t kBloomBuckets = 1u << 29;       // 536M 2-bit buckets
constexpr uint32_t kBloomWords = kBloomBuckets >> 4; // 33.5M uint32 words = 128 MB each
constexpr uint32_t kHeavyTableSlots = 1u << 23;    // 8,388,608 slots (256 MB)
constexpr unsigned kHistBins = 2048;
constexpr unsigned kCollectMax = 4096;

struct HeavySlot {
    uint32_t rep;     // 1-based row index into SoA arrays (0 = empty)
    uint32_t count;
    U64 sum;
    U64 avg_sum;
    uint32_t sum_n;
    uint32_t avg_n;
};
static_assert(sizeof(HeavySlot) == 32);

struct PairHeavyWorker {
    hipStream_t stream = nullptr;
    hipEvent_t events[kSlotsPerWorker]{};
    int64_t *h_k0[kSlotsPerWorker]{};
    int64_t *h_k1[kSlotsPerWorker]{};
    int64_t *h_sum[kSlotsPerWorker]{};
    int64_t *h_avg[kSlotsPerWorker]{};
    uint8_t *h_valid[kSlotsPerWorker]{};
    bool pending[kSlotsPerWorker]{};
};

struct PairHeavyState {
    tqex_fast_pool::Lease lease;
    unsigned workers = 0;
    uint64_t max_rows = 0;
    bool track_nulls = false;
    bool use_bloom = false;
    std::atomic<uint64_t> row_count{0};
    std::atomic<bool> saw_null{false};

    // Contiguous VRAM SoA row storage
    int64_t *d_k0 = nullptr;
    int64_t *d_k1 = nullptr;
    int64_t *d_sum = nullptr;
    int64_t *d_avg = nullptr;
    uint8_t *d_valid = nullptr;
    uint8_t *d_dummy_valid = nullptr;

    // 2-hash 2-bit lock-free Bloom filter (for large tables > 8M rows)
    uint32_t *d_bloom_a = nullptr;
    uint32_t *d_bloom_b = nullptr;

    // Compact exact inline hash table + singleton fallback
    uint32_t table_slots = 0;
    HeavySlot *d_table = nullptr;
    uint32_t *d_failed = nullptr;
    uint32_t *d_singletons = nullptr;
    uint32_t *d_singleton_cnt = nullptr;
    uint32_t *d_hist = nullptr;
    uint32_t *d_collected_cnt = nullptr;
    PairHeavyRow *d_collected = nullptr;

    PairHeavyWorker w[kMaxWorkers];

    ~PairHeavyState() {
        lease.Release();
        for (void *p : {static_cast<void *>(d_k0), static_cast<void *>(d_k1),
                        static_cast<void *>(d_sum), static_cast<void *>(d_avg),
                        static_cast<void *>(d_valid), static_cast<void *>(d_dummy_valid),
                        static_cast<void *>(d_bloom_a), static_cast<void *>(d_bloom_b),
                        static_cast<void *>(d_table), static_cast<void *>(d_failed),
                        static_cast<void *>(d_singletons), static_cast<void *>(d_singleton_cnt),
                        static_cast<void *>(d_hist), static_cast<void *>(d_collected_cnt),
                        static_cast<void *>(d_collected)}) {
            if (p) (void)hipFree(p);
        }
    }
};

template <bool UseBloom>
__global__ void PairHeavyInsertKernel(
    const int64_t *__restrict__ k0, const int64_t *__restrict__ k1,
    const int64_t *__restrict__ vsum, const int64_t *__restrict__ vavg,
    const uint8_t *__restrict__ valid, uint32_t n,
    const uint32_t *__restrict__ bloom_a, const uint32_t *__restrict__ bloom_b,
    HeavySlot *__restrict__ table, uint32_t table_mask,
    uint32_t *__restrict__ singletons, uint32_t *__restrict__ singleton_cnt,
    uint32_t *__restrict__ failed) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t v = valid ? valid[i] : 15u;
    const uint32_t kv = v & 3u;
    const int64_t a = k0[i];
    const int64_t b = k1[i];
    const uint32_t h1 = MixPairHash1(a, b, kv);
    if constexpr (UseBloom) {
        const uint32_t b1 = h1 & (kBloomBuckets - 1u);
        const uint32_t bit1 = 1u << (((b1 & 15u) << 1) + 1u);
        if ((bloom_a[b1 >> 4] & bit1) == 0u) {
            if (*singleton_cnt < kPairHeavyMaxWindow) {
                const uint32_t pos = atomicAdd(singleton_cnt, 1u);
                if (pos < kPairHeavyMaxWindow) singletons[pos] = i;
            }
            return;
        }
        const uint32_t h2 = MixPairHash2(a, b, kv);
        const uint32_t b2 = h2 & (kBloomBuckets - 1u);
        const uint32_t bit2 = 1u << (((b2 & 15u) << 1) + 1u);
        if ((bloom_b[b2 >> 4] & bit2) == 0u) {
            if (*singleton_cnt < kPairHeavyMaxWindow) {
                const uint32_t pos = atomicAdd(singleton_cnt, 1u);
                if (pos < kPairHeavyMaxWindow) singletons[pos] = i;
            }
            return;
        }
    }

    uint32_t slot = h1 & table_mask;
    for (uint32_t probe = 0; probe < 256; ++probe, slot = (slot + 1u) & table_mask) {
        const uint32_t prior = atomicCAS(&table[slot].rep, 0u, i + 1u);
        if (prior != 0u) {
            const uint32_t r = prior - 1u;
            const uint32_t okv = valid ? (valid[r] & 3u) : 3u;
            if (okv != kv || ((kv & 1u) && k0[r] != a) || ((kv & 2u) && k1[r] != b))
                continue;
        }
        atomicAdd(&table[slot].count, 1u);
        if (v & 4u) {
            atomicAdd(&table[slot].sum, static_cast<U64>(static_cast<int64_t>(vsum[i])));
            atomicAdd(&table[slot].sum_n, 1u);
        }
        if (v & 8u) {
            atomicAdd(&table[slot].avg_sum, static_cast<U64>(static_cast<int64_t>(vavg[i])));
            atomicAdd(&table[slot].avg_n, 1u);
        }
        return;
    }
    atomicExch(failed, 1u);
}

__global__ void PairHeavyHistKernel(const HeavySlot *__restrict__ table, uint32_t slots,
                                    uint32_t *__restrict__ hist) {
    __shared__ uint32_t local[kHistBins];
    for (uint32_t i = threadIdx.x; i < kHistBins; i += blockDim.x) local[i] = 0;
    __syncthreads();
    uint32_t ones = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < slots;
         i += blockDim.x * gridDim.x) {
        const uint32_t c = table[i].count;
        if (c == 1u) ++ones;
        else if (c > 1u) atomicAdd(local + (c < kHistBins ? c : kHistBins - 1u), 1u);
    }
    if (ones) atomicAdd(local + 1u, ones);
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < kHistBins; i += blockDim.x) {
        if (local[i]) atomicAdd(hist + i, local[i]);
    }
}

__global__ void PairHeavyCollectKernel(
    const HeavySlot *__restrict__ table, uint32_t slots,
    const int64_t *__restrict__ k0, const int64_t *__restrict__ k1,
    const uint8_t *__restrict__ valid, uint32_t min_count, uint32_t max_count,
    uint32_t max_out, PairHeavyRow *__restrict__ out, uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < slots;
         i += blockDim.x * gridDim.x) {
        const uint32_t c = table[i].count;
        if (c < min_count || c > max_count) continue;
        if (*out_cnt >= max_out) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < max_out) {
            const uint32_t r = table[i].rep - 1u;
            const uint8_t kv = valid ? (valid[r] & 3u) : 3u;
            PairHeavyRow row{};
            row.k0 = (kv & 1u) ? k0[r] : 0;
            row.k1 = (kv & 2u) ? k1[r] : 0;
            row.key_valid = kv;
            row.count = c;
            row.sum = static_cast<int64_t>(table[i].sum);
            row.sum_count = table[i].sum_n;
            row.avg_sum = static_cast<int64_t>(table[i].avg_sum);
            row.avg_count = table[i].avg_n;
            out[pos] = row;
        }
    }
}

__global__ void PairHeavyExportSingletonsKernel(
    const uint32_t *__restrict__ singletons, uint32_t count,
    const int64_t *__restrict__ k0, const int64_t *__restrict__ k1,
    const int64_t *__restrict__ vsum, const int64_t *__restrict__ vavg,
    const uint8_t *__restrict__ valid, PairHeavyRow *__restrict__ out) {
    const uint32_t i = threadIdx.x;
    if (i >= count) return;
    const uint32_t r = singletons[i];
    const uint8_t v = valid ? valid[r] : 15u;
    PairHeavyRow row{};
    row.k0 = (v & 1u) ? k0[r] : 0;
    row.k1 = (v & 2u) ? k1[r] : 0;
    row.key_valid = v & 3u;
    row.count = 1;
    row.sum = (v & 4u) ? static_cast<int64_t>(vsum[r]) : 0;
    row.sum_count = (v & 4u) ? 1u : 0u;
    row.avg_sum = (v & 8u) ? static_cast<int64_t>(vavg[r]) : 0;
    row.avg_count = (v & 8u) ? 1u : 0u;
    out[i] = row;
}

void *PairHeavyCreate(unsigned workers, uint64_t max_rows, uint64_t budget_bytes,
                      int32_t track_nulls) {
    int dev = -1;
    if (!workers || workers > kMaxWorkers || !max_rows || max_rows > (1ull << 27) ||
        hipGetDevice(&dev) != hipSuccess || dev != 0)
        return nullptr;

    const bool use_bloom = max_rows > (1ull << 23);
    uint32_t table_slots = use_bloom ? ((budget_bytes >= (4ull << 30)) ? (1u << 24) : kHeavyTableSlots) : 2048u;
    if (!use_bloom) {
        while (table_slots < max_rows * 2 && table_slots < (1u << 24)) table_slots *= 2;
    }

    const uint64_t soa_bytes = max_rows * (32ull + (track_nulls ? 1ull : 0ull));
    const uint64_t bloom_bytes = use_bloom ? (2ull * kBloomWords * sizeof(uint32_t)) : 0ull;
    const uint64_t table_bytes = uint64_t(table_slots) * sizeof(HeavySlot);
    const uint64_t total_need = soa_bytes + bloom_bytes + table_bytes + (64ull << 20);
    if (budget_bytes < total_need) return nullptr;

    std::unique_ptr<PairHeavyState> st(new (std::nothrow) PairHeavyState);
    if (!st) return nullptr;
    st->workers = workers;
    st->max_rows = max_rows;
    st->track_nulls = track_nulls != 0;
    st->use_bloom = use_bloom;
    st->table_slots = table_slots;

    if (hipMalloc(&st->d_k0, max_rows * sizeof(int64_t)) != hipSuccess ||
        hipMalloc(&st->d_k1, max_rows * sizeof(int64_t)) != hipSuccess ||
        hipMalloc(&st->d_sum, max_rows * sizeof(int64_t)) != hipSuccess ||
        hipMalloc(&st->d_avg, max_rows * sizeof(int64_t)) != hipSuccess ||
        hipMalloc(&st->d_dummy_valid, 64) != hipSuccess ||
        hipMalloc(&st->d_table, table_bytes) != hipSuccess ||
        hipMalloc(&st->d_failed, sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_singletons, kPairHeavyMaxWindow * sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_singleton_cnt, sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_hist, kHistBins * sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_collected_cnt, sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&st->d_collected, kCollectMax * sizeof(PairHeavyRow)) != hipSuccess)
        return nullptr;

    if (st->track_nulls) {
        if (hipMalloc(&st->d_valid, max_rows) != hipSuccess) return nullptr;
    }

    auto init_stream = hipStreamPerThread;
    if (use_bloom) {
        if (hipMalloc(&st->d_bloom_a, kBloomWords * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&st->d_bloom_b, kBloomWords * sizeof(uint32_t)) != hipSuccess ||
            hipMemsetAsync(st->d_bloom_a, 0, kBloomWords * sizeof(uint32_t), init_stream) != hipSuccess ||
            hipMemsetAsync(st->d_bloom_b, 0, kBloomWords * sizeof(uint32_t), init_stream) != hipSuccess)
            return nullptr;
    }
    if (hipMemsetAsync(st->d_table, 0, table_bytes, init_stream) != hipSuccess ||
        hipMemsetAsync(st->d_failed, 0, sizeof(uint32_t), init_stream) != hipSuccess ||
        hipMemsetAsync(st->d_singleton_cnt, 0, sizeof(uint32_t), init_stream) != hipSuccess ||
        hipMemsetAsync(st->d_hist, 0, kHistBins * sizeof(uint32_t), init_stream) != hipSuccess ||
        hipMemsetAsync(st->d_collected_cnt, 0, sizeof(uint32_t), init_stream) != hipSuccess)
        return nullptr;

    const size_t col_b = kPairHeavyPacketRows * sizeof(int64_t);
    const size_t val_b = kPairHeavyPacketRows;
    const size_t total_pinned = size_t(workers) * kSlotsPerWorker * (4u * col_b + val_b);
    st->lease = tqex_fast_pool::Acquire(workers, total_pinned, 0);
    if (!st->lease.valid) return nullptr;

    uint8_t *hp = st->lease.pinned;
    for (unsigned i = 0; i < workers; ++i) {
        auto &wk = st->w[i];
        wk.stream = st->lease.streams[i];
        for (unsigned s = 0; s < kSlotsPerWorker; ++s) {
            wk.events[s] = st->lease.events[i][s];
            wk.h_k0[s] = reinterpret_cast<int64_t *>(hp); hp += col_b;
            wk.h_k1[s] = reinterpret_cast<int64_t *>(hp); hp += col_b;
            wk.h_sum[s] = reinterpret_cast<int64_t *>(hp); hp += col_b;
            wk.h_avg[s] = reinterpret_cast<int64_t *>(hp); hp += col_b;
            wk.h_valid[s] = hp; hp += val_b;
        }
    }
    if (hipStreamSynchronize(init_stream) != hipSuccess) return nullptr;
    return st.release();
}

int PairHeavyAcquireSlot(void *raw, unsigned worker, unsigned slot, PairHeavySlot *out) {
    if (!raw || !out || slot >= kSlotsPerWorker) return -1;
    auto &st = *static_cast<PairHeavyState *>(raw);
    if (worker >= st.workers) return -1;
    auto &wk = st.w[worker];
    if (wk.pending[slot]) {
        if (hipEventSynchronize(wk.events[slot]) != hipSuccess) return -1;
        wk.pending[slot] = false;
    }
    out->k0 = wk.h_k0[slot];
    out->k1 = wk.h_k1[slot];
    out->v_sum = wk.h_sum[slot];
    out->v_avg = wk.h_avg[slot];
    out->valid = wk.h_valid[slot];
    return 0;
}

int PairHeavySubmitSlot(void *raw, unsigned worker, unsigned slot, unsigned rows,
                        int32_t has_valid) {
    if (!raw || slot >= kSlotsPerWorker || !rows || rows > kPairHeavyPacketRows) return -1;
    auto &st = *static_cast<PairHeavyState *>(raw);
    if (worker >= st.workers) return -1;
    if (has_valid && !st.track_nulls) return 1; // retry with null tracking
    if (has_valid) st.saw_null.store(true, std::memory_order_relaxed);
    const uint64_t start = st.row_count.fetch_add(rows);
    if (start > st.max_rows - rows) return 1;

    auto &wk = st.w[worker];
    if (wk.pending[slot]) return -1;

    if (hipMemcpyAsync(st.d_k0 + start, wk.h_k0[slot], sizeof(int64_t) * rows,
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess ||
        hipMemcpyAsync(st.d_k1 + start, wk.h_k1[slot], sizeof(int64_t) * rows,
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess ||
        hipMemcpyAsync(st.d_sum + start, wk.h_sum[slot], sizeof(int64_t) * rows,
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess ||
        hipMemcpyAsync(st.d_avg + start, wk.h_avg[slot], sizeof(int64_t) * rows,
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess)
        return -1;
    if (st.track_nulls) {
        if (has_valid) {
            if (hipMemcpyAsync(st.d_valid + start, wk.h_valid[slot], rows,
                               hipMemcpyHostToDevice, wk.stream) != hipSuccess)
                return -1;
        } else {
            if (hipMemsetAsync(st.d_valid + start, 15, rows, wk.stream) != hipSuccess)
                return -1;
        }
    }

    if (st.use_bloom) {
        const unsigned blocks = (rows + 255u) / 256u;
        tcr_fused_bloom2_mark_pair_kernel<<<blocks, 256, 0, wk.stream>>>(
            st.d_bloom_a, st.d_bloom_b, st.d_k0 + start, st.d_k1 + start,
            st.track_nulls ? (st.d_valid + start) : st.d_dummy_valid,
            kBloomBuckets - 1u, has_valid, static_cast<int>(rows),
            static_cast<int>(kBloomWords));
        if (hipGetLastError() != hipSuccess) return -1;
    }

    if (hipEventRecord(wk.events[slot], wk.stream) != hipSuccess) return -1;
    wk.pending[slot] = true;
    return 0;
}

int PairHeavyFinish(void *raw, unsigned window, PairHeavyRow *out, unsigned *written) {
    if (!raw || !out || !written || !window || window > kPairHeavyMaxWindow) return -1;
    auto &st = *static_cast<PairHeavyState *>(raw);
    *written = 0;
    for (unsigned i = 0; i < st.workers; ++i) {
        if (hipStreamSynchronize(st.w[i].stream) != hipSuccess) return -1;
        st.w[i].pending[0] = st.w[i].pending[1] = false;
    }
    const uint64_t total_rows = st.row_count.load();
    if (!total_rows) return 0;

    auto stream = hipStreamPerThread;
    const uint32_t n = static_cast<uint32_t>(total_rows);
    const uint8_t *valid_ptr = (st.track_nulls && st.saw_null.load()) ? st.d_valid : nullptr;
    const unsigned blocks = (n + 255u) / 256u;
    if (st.use_bloom) {
        PairHeavyInsertKernel<true><<<blocks, 256, 0, stream>>>(
            st.d_k0, st.d_k1, st.d_sum, st.d_avg, valid_ptr, n,
            st.d_bloom_a, st.d_bloom_b, st.d_table, st.table_slots - 1u,
            st.d_singletons, st.d_singleton_cnt, st.d_failed);
    } else {
        PairHeavyInsertKernel<false><<<blocks, 256, 0, stream>>>(
            st.d_k0, st.d_k1, st.d_sum, st.d_avg, valid_ptr, n,
            nullptr, nullptr, st.d_table, st.table_slots - 1u,
            st.d_singletons, st.d_singleton_cnt, st.d_failed);
    }
    if (hipGetLastError() != hipSuccess) return -1;

    uint32_t failed = 0;
    if (hipMemcpyAsync(&failed, st.d_failed, sizeof(failed), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (failed) return 1;

    PairHeavyHistKernel<<<512, 256, 0, stream>>>(st.d_table, st.table_slots, st.d_hist);
    if (hipGetLastError() != hipSuccess) return -1;
    uint32_t hist[kHistBins]{};
    if (hipMemcpyAsync(hist, st.d_hist, sizeof(hist), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    // Find highest threshold where cumulative count >= window (stopping at 2 first so
    // we distinguish count>=2 groups cleanly from singleton padding if needed).
    uint32_t cum = 0;
    uint32_t cutoff = kHistBins - 1;
    for (; cutoff > 1 && cum + hist[cutoff] < window; --cutoff) cum += hist[cutoff];

    auto collect_range = [&](uint32_t lo, uint32_t hi, uint32_t cap_out,
                             std::vector<PairHeavyRow> &dst) -> int {
        if (!cap_out) return 0;
        const uint32_t lim = std::min(cap_out, kCollectMax);
        if (hipMemsetAsync(st.d_collected_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
            return -1;
        PairHeavyCollectKernel<<<512, 256, 0, stream>>>(
            st.d_table, st.table_slots, st.d_k0, st.d_k1, valid_ptr, lo, hi, lim,
            st.d_collected, st.d_collected_cnt);
        if (hipGetLastError() != hipSuccess) return -1;
        uint32_t collected = 0;
        if (hipMemcpyAsync(&collected, st.d_collected_cnt, sizeof(collected),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        const uint32_t take = std::min(collected, lim);
        if (take > 0) {
            const size_t base = dst.size();
            dst.resize(base + take);
            if (hipMemcpyAsync(dst.data() + base, st.d_collected, take * sizeof(PairHeavyRow),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
        }
        return 0;
    };

    std::vector<PairHeavyRow> rows;
    if (cutoff == kHistBins - 1 && hist[cutoff] >= window) {
        // Top overflow bin (>= 2047) alone has >= window rows: collect all up to kCollectMax
        if (hist[cutoff] > kCollectMax) return 1;
        if (collect_range(cutoff, UINT32_MAX, kCollectMax, rows)) return -1;
    } else if (cum + hist[cutoff] >= window) {
        // Guaranteed cum < window rows strictly above cutoff!
        if (cum > 0) {
            if (collect_range(cutoff + 1u, UINT32_MAX, kCollectMax, rows)) return -1;
        }
        if (rows.size() < window) {
            const uint32_t need = static_cast<uint32_t>(window - rows.size());
            if (collect_range(cutoff, cutoff, need, rows)) return -1;
        }
    } else {
        // Fewer than `window` rows have count >= 2: collect all count >= 2 first
        if (cum + hist[cutoff] > 0) {
            if (collect_range(2u, UINT32_MAX, kCollectMax, rows)) return -1;
        }
        // Fill remaining slots from count == 1 rows
        if (rows.size() < window && st.use_bloom) {
            uint32_t scnt = 0;
            if (hipMemcpyAsync(&scnt, st.d_singleton_cnt, sizeof(scnt),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            const uint32_t take_s =
                std::min<uint32_t>(scnt, static_cast<uint32_t>(window - rows.size()));
            if (take_s > 0) {
                PairHeavyExportSingletonsKernel<<<1, kPairHeavyMaxWindow, 0, stream>>>(
                    st.d_singletons, take_s, st.d_k0, st.d_k1, st.d_sum, st.d_avg,
                    valid_ptr, st.d_collected);
                if (hipGetLastError() != hipSuccess) return -1;
                const size_t base = rows.size();
                rows.resize(base + take_s);
                if (hipMemcpyAsync(rows.data() + base, st.d_collected,
                                   take_s * sizeof(PairHeavyRow),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;
            }
        }
        if (rows.size() < window && hist[1] > 0) {
            const uint32_t need = static_cast<uint32_t>(window - rows.size());
            if (collect_range(1u, 1u, need, rows)) return -1;
        }
    }

    std::sort(rows.begin(), rows.end(), [](const PairHeavyRow &a, const PairHeavyRow &b) {
        return a.count > b.count;
    });
    const unsigned emit_n = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
    for (unsigned i = 0; i < emit_n; ++i) out[i] = rows[i];
    *written = emit_n;
    return 0;
}

void PairHeavyDestroy(void *raw) { delete static_cast<PairHeavyState *>(raw); }

} // namespace

extern "C" const tqex_tcr_fused::FixedReduceAPI *tqex_tl_fixed_reduce_v1() {
    static const tqex_tcr_fused::FixedReduceAPI api{
        FixedCreate, FixedAcquireSlot, FixedSubmitSlot, FixedFinish, FixedDestroy};
    return &api;
}

extern "C" const tqex_tcr_fused::DistinctI64API *tqex_tl_distinct_i64_v1() {
    static const tqex_tcr_fused::DistinctI64API api{
        DistinctCreate, DistinctAcquireSlot, DistinctSubmitSlot, DistinctFinish, DistinctDestroy};
    return &api;
}

extern "C" const tqex_tcr_fused::PairHeavyAPI *tqex_tl_pair_heavy_v1() {
    static const tqex_tcr_fused::PairHeavyAPI api{
        PairHeavyCreate, PairHeavyAcquireSlot, PairHeavySubmitSlot, PairHeavyFinish, PairHeavyDestroy};
    return &api;
}

namespace tqex_gpu_store_internal {
namespace {
__global__ void WarmupTcrFusedApiNoopKernel() {}
} // namespace
void WarmupTcrFusedApiModule(hipStream_t stream) {
    WarmupTcrFusedApiNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tqex_gpu_store_internal
