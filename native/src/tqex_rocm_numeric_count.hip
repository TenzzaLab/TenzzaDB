// SPDX-License-Identifier: Apache-2.0
#include "tqex_numeric_count_api.hpp"
#include <atomic>
#include <hip/hip_runtime.h>
#include <memory>
namespace {
using namespace tqex_numeric_count;
using U = unsigned long long;
constexpr unsigned bins = 2048;
struct State {
    std::atomic<uint64_t> rows{0};
    unsigned bound = 0;
    unsigned size = 0, w = 0;
    U *keys = nullptr, *input = nullptr;
    uint8_t *valid = nullptr;
    unsigned *counts = nullptr, *hist = nullptr, *retry = nullptr, *num = nullptr;
    NCRow *picked = nullptr, *sorted = nullptr;
    ~State() {
        for (void *p : {(void *)keys, (void *)counts, (void *)input, (void *)valid, (void *)hist,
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
    for (unsigned i = 0; i < 512; ++i) {
        auto slot = (base + i) & (size - 1);
        U old = atomicCAS(keys + slot, 0ULL, k);
        if (!old || old == k) {
            atomicAdd(counts + slot, 1u);
            return;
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
    if (!alloc(s->keys, size) || !alloc(s->counts, size + 2) || !alloc(s->input, w * NCRows) ||
        !alloc(s->valid, w * NCRows) || !alloc(s->hist, bins) || !alloc(s->num, 1) ||
        !alloc(s->retry, 1) || !alloc(s->picked, NCWindow) || !alloc(s->sorted, NCWindow))
        return nullptr;
    if (hipMemset(s->keys, 0, 8ull * size) != hipSuccess ||
        hipMemset(s->counts, 0, 4ull * (size + 2)) != hipSuccess ||
        hipMemset(s->hist, 0, 4 * bins) != hipSuccess || hipMemset(s->retry, 0, 4) != hipSuccess ||
        hipMemset(s->num, 0, 4) != hipSuccess || hipDeviceSynchronize() != hipSuccess)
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
    auto *d = s.input + w * NCRows;
    auto *dv = s.valid + w * NCRows;
    auto stream = hipStreamPerThread;
    if (hipMemcpyAsync(d, keys, 8ull * n, hipMemcpyHostToDevice, stream) != hipSuccess ||
        (v && hipMemcpyAsync(dv, v, n, hipMemcpyHostToDevice, stream) != hipSuccess)) {
        (void)hipStreamSynchronize(stream);
        return -1;
    }
    add<<<(n + 255) / 256, 256, 0, stream>>>(d, v ? dv : nullptr, n, s.keys, s.counts, s.size,
                                             s.retry);
    auto launch = hipGetLastError();
    auto sync = hipStreamSynchronize(stream);
    return launch == hipSuccess && sync == hipSuccess ? 0 : -1;
}
int nc_finish(void *ctx, unsigned k, NCRow *host, unsigned *n) {
    if (!ctx || !host || !n)
        return -1;
    auto &s = *(State *)ctx;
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
void nc_destroy(void *ctx) {
    delete (State *)ctx;
}
} // namespace
extern "C" const tqex_numeric_count::API *tqex_rocm_numeric_count_v1() {
    static const tqex_numeric_count::API api = {nc_create, nc_push, nc_finish, nc_destroy};
    return &api;
}
