// SPDX-License-Identifier: Apache-2.0
#include "tqex_numeric_count_api.hpp"
#include "tqex_gpu_compat.hpp"
#include "tqex_fast_pool.hpp"
#include <atomic>
#include <cstring>
#include <memory>
namespace {
using namespace tqex_numeric_count;
using U = unsigned long long;
constexpr unsigned bins = 2048;
constexpr unsigned kSlots = 2;

struct WorkerBuf {
    hipStream_t stream = nullptr;
    hipEvent_t ev[kSlots]{};
    U *h_in[kSlots]{};
    uint8_t *h_val[kSlots]{};
    U *d_in[kSlots]{};
    uint8_t *d_val[kSlots]{};
    bool pending[kSlots]{};
    unsigned next_slot = 0;
};

struct State {
    tqex_fast_pool::Lease lease;
    std::atomic<uint64_t> rows{0};
    unsigned bound = 0;
    unsigned size = 0, w = 0;
    U *keys = nullptr;
    unsigned *counts = nullptr, *hist = nullptr, *retry = nullptr, *num = nullptr;
    NCRow *picked = nullptr, *sorted = nullptr;
    WorkerBuf workers[8];
    ~State() {
        lease.Release();
        for (void *p : {(void *)keys, (void *)counts, (void *)hist,
                        (void *)retry, (void *)num, (void *)picked, (void *)sorted})
            if (p)
                (void)hipFree(p);
    }
};

template <class T> bool alloc(T *&p, size_t n) {
    return hipMalloc((void **)&p, sizeof(T) * n) == hipSuccess;
}

__global__ void add(const U *input, const uint8_t *v, unsigned rows, U *keys, unsigned *counts,
                    unsigned size, unsigned *retry) {
    unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows)
        return;
    const U k = input[r];
    if (v && !v[r]) {
        atomicAdd(counts + size + 1, 1u);
        return;
    }
    if (!k) {
        atomicAdd(counts + size, 1u);
        return;
    }
    U h = (k ^ (k >> 33)) * 0xff51afd7ed558ccdULL;
    unsigned base = unsigned(h ^ (h >> 33));
    const unsigned mask = size - 1u;
    for (unsigned i = 0; i < 512u; ++i) {
        const unsigned slot = (base + i) & mask;
        const U cur = keys[slot];
        if (cur == k) {
            atomicAdd(counts + slot, 1u);
            return;
        }
        if (cur == 0ULL) {
            U old = atomicCAS(keys + slot, 0ULL, k);
            if (!old || old == k) {
                atomicAdd(counts + slot, 1u);
                return;
            }
        }
    }
    atomicExch(retry, 1u);
}

__global__ void histogram(const unsigned *counts, unsigned n, unsigned *hist) {
    __shared__ unsigned h[bins];
    for (unsigned i = threadIdx.x; i < bins; i += blockDim.x)
        h[i] = 0;
    __syncthreads();
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        auto c = counts[i];
        if (c)
            atomicAdd(h + min(c, bins - 1), 1u);
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < bins; i += blockDim.x)
        if (h[i])
            atomicAdd(hist + i, h[i]);
}

__global__ void collect(const unsigned *counts, const U *keys, unsigned size, unsigned min_count,
                        NCRow *out, unsigned *num) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < size + 2;
         i += blockDim.x * gridDim.x) {
        auto c = counts[i];
        if (c >= min_count) {
            auto j = atomicAdd(num, 1u);
            if (j < NCWindow)
                out[j] = {i < size ? int64_t(keys[i]) : 0, c, i == size + 1};
        }
    }
}

__global__ void rank_rows(const NCRow *in, unsigned n, NCRow *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto a = in[i];
    unsigned rank = 0;
    for (unsigned j = 0; j < n; ++j) {
        auto b = in[j];
        rank += b.count > a.count ||
                (b.count == a.count &&
                 (b.null_key < a.null_key || (b.null_key == a.null_key && b.key < a.key)));
    }
    out[rank] = a;
}

void *nc_create(unsigned size, unsigned w, unsigned bound) {
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device != 0)
        return nullptr;
    if (!size || (size & (size - 1)) || size > (1u << 25) || !w || w > 8 || bound > MaxRows)
        return nullptr;
    std::unique_ptr<State> s(new (std::nothrow) State);
    if (!s)
        return nullptr;
    s->size = size;
    s->w = w;
    s->bound = bound;
    if (!alloc(s->keys, size) || !alloc(s->counts, size + 2) || !alloc(s->hist, bins) ||
        !alloc(s->num, 1) || !alloc(s->retry, 1) || !alloc(s->picked, NCWindow) ||
        !alloc(s->sorted, NCWindow))
        return nullptr;

    const size_t key_b = sizeof(U) * NCRows;
    const size_t val_b = NCRows;
    const size_t total_stage = size_t(w) * kSlots * (key_b + val_b);
    s->lease = tqex_fast_pool::Acquire(w, total_stage, total_stage);
    if (!s->lease.valid) return nullptr;

    uint8_t *hp = s->lease.pinned;
    uint8_t *dp = s->lease.device;
    for (unsigned i = 0; i < w; ++i) {
        auto &wk = s->workers[i];
        wk.stream = s->lease.streams[i];
        for (unsigned sl = 0; sl < kSlots; ++sl) {
            wk.ev[sl] = s->lease.events[i][sl];
            wk.h_in[sl] = reinterpret_cast<U *>(hp); hp += key_b;
            wk.h_val[sl] = hp; hp += val_b;
            wk.d_in[sl] = reinterpret_cast<U *>(dp); dp += key_b;
            wk.d_val[sl] = dp; dp += val_b;
        }
    }

    auto init_st = hipStreamPerThread;
    if (hipMemsetAsync(s->keys, 0, 8ull * size, init_st) != hipSuccess ||
        hipMemsetAsync(s->counts, 0, 4ull * (size + 2), init_st) != hipSuccess ||
        hipMemsetAsync(s->hist, 0, 4 * bins, init_st) != hipSuccess ||
        hipMemsetAsync(s->retry, 0, 4, init_st) != hipSuccess ||
        hipMemsetAsync(s->num, 0, 4, init_st) != hipSuccess ||
        hipStreamSynchronize(init_st) != hipSuccess)
        return nullptr;
    return s.release();
}

int nc_push(void *ctx, unsigned w, const int64_t *keys, const uint8_t *v, unsigned n) {
    if (!ctx || !keys)
        return -1;
    auto &s = *(State *)ctx;
    if (!n || n > NCRows || w >= s.w)
        return -1;
    if (s.rows.fetch_add(n) + n > s.bound)
        return 1;
    auto &wk = s.workers[w];
    const unsigned sl = wk.next_slot;
    wk.next_slot ^= 1u;
    if (wk.pending[sl]) {
        if (hipEventSynchronize(wk.ev[sl]) != hipSuccess) return -1;
        wk.pending[sl] = false;
    }
    std::memcpy(wk.h_in[sl], keys, 8ull * n);
    if (v) std::memcpy(wk.h_val[sl], v, n);

    if (hipMemcpyAsync(wk.d_in[sl], wk.h_in[sl], 8ull * n, hipMemcpyHostToDevice, wk.stream) != hipSuccess ||
        (v && hipMemcpyAsync(wk.d_val[sl], wk.h_val[sl], n, hipMemcpyHostToDevice, wk.stream) != hipSuccess))
        return -1;
    add<<<(n + 255) / 256, 256, 0, wk.stream>>>(wk.d_in[sl], v ? wk.d_val[sl] : nullptr, n,
                                                s.keys, s.counts, s.size, s.retry);
    if (hipGetLastError() != hipSuccess || hipEventRecord(wk.ev[sl], wk.stream) != hipSuccess)
        return -1;
    wk.pending[sl] = true;
    return 0;
}

int nc_finish(void *ctx, unsigned k, NCRow *host, unsigned *n) {
    if (!ctx || !host || !n)
        return -1;
    auto &s = *(State *)ctx;
    for (unsigned i = 0; i < s.w; ++i) {
        if (hipStreamSynchronize(s.workers[i].stream) != hipSuccess) return -1;
        s.workers[i].pending[0] = s.workers[i].pending[1] = false;
    }
    unsigned bad = 0;
    if (!k || k > NCWindow)
        return -1;
    if (hipMemcpy(&bad, s.retry, 4, hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    if (bad)
        return 1;
    histogram<<<512, 256>>>(s.counts, s.size + 2, s.hist);
    unsigned h[bins];
    if (hipGetLastError() != hipSuccess ||
        hipMemcpy(h, s.hist, sizeof(h), hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    unsigned accum = 0, t = bins - 1;
    for (; t > 0; --t) {
        accum += h[t];
        if (accum >= k || t == 1)
            break;
    }
    if (accum > NCWindow)
        return 1;
    *n = min(k, accum);
    if (!*n)
        return 0;
    collect<<<512, 256>>>(s.counts, s.keys, s.size, t, s.picked, s.num);
    if (hipGetLastError() != hipSuccess)
        return -1;
    rank_rows<<<(accum + 127) / 128, 128>>>(s.picked, accum, s.sorted);
    return hipGetLastError() == hipSuccess && hipMemcpy(host, s.sorted, *n * sizeof(NCRow),
                                                        hipMemcpyDeviceToHost) == hipSuccess
               ? 0
               : -1;
}

void nc_destroy(void *ctx) { delete (State *)ctx; }
} // namespace

extern "C" const tqex_numeric_count::API *tqex_rocm_numeric_count_v1() {
    static const tqex_numeric_count::API api = {nc_create, nc_push, nc_finish, nc_destroy};
    return &api;
}
