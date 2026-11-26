// SPDX-License-Identifier: Apache-2.0
#include "tqex_integer_distinct_kernels.hpp"
#include <atomic>
#include <memory>
namespace {
using namespace integer_distinct;
using tqex_int_distinct::Batch;
struct State {
    Table t{};
    unsigned w = 0, bound = 0;
    std::atomic<uint64_t> seen{0};
    uint8_t *pack = nullptr;
    unsigned *a = nullptr, *b = nullptr;
    ~State() {
        for (void *p : {static_cast<void *>(t.groups), (void *)t.owners, (void *)t.values,
                        (void *)t.retry, (void *)pack, (void *)a, (void *)b})
            if (p)
                (void)hipFree(p);
    }
};
template <class T> bool alloc(T *&p, size_t n) {
    return hipMalloc((void **)&p, n * sizeof(T)) == hipSuccess;
}
void *create(unsigned w, unsigned bound, uint64_t budget) {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev || !w || w > 8 || bound > (1u << 27))
        return nullptr;
    unsigned np = 1024;
    while (np < bound && np < (1u << 26))
        np *= 2;
    unsigned ng = 1024;
    while (ng < bound && ng < (1u << 17))
        ng *= 2;
    uint64_t pack_bytes = uint64_t(w) * Batch * 17;
    if (budget < 12ull * np + (sizeof(Group) + 8ull) * ng + pack_bytes + 4)
        return nullptr;
    std::unique_ptr<State> s(new (std::nothrow) State);
    if (!s)
        return nullptr;
    auto &t = s->t;
    t.ng = ng;
    t.np = np;
    s->w = w;
    s->bound = bound;
    if (!alloc(t.groups, ng) || !alloc(t.owners, np) || !alloc(t.values, np) ||
        !alloc(t.retry, 1) || !alloc(s->pack, pack_bytes) || !alloc(s->a, ng) || !alloc(s->b, ng))
        return nullptr;
    if (hipMemset(t.groups, 0, ng * sizeof(Group)) != hipSuccess ||
        hipMemset(t.owners, 0, 4ull * np) != hipSuccess ||
        hipMemset(t.values, 0, 8ull * np) != hipSuccess || hipMemset(t.retry, 0, 4) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess)
        return nullptr;
    return s.release();
}
int push(void *ctx, unsigned w, unsigned n, const int32_t *k, const int64_t *v, const int16_t *sum,
         const int16_t *avg, const uint8_t *mask, bool count) {
    auto &s = *(State *)ctx;
    if (w >= s.w || !n || n > Batch || !k || !v)
        return -1;
    if (s.seen.fetch_add(n) + n > s.bound)
        return 1;
    uint8_t *base = s.pack + uint64_t(w) * 17 * Batch;
    auto stream = hipStreamPerThread;
    Packet p{(int32_t *)base,
             (int64_t *)(base + 4 * Batch),
             sum ? (int16_t *)(base + 12 * Batch) : nullptr,
             avg ? (int16_t *)(base + 14 * Batch) : nullptr,
             mask ? base + 16 * Batch : nullptr,
             n};
    bool ok = true;
    auto put = [&](const void *d, const void *h, size_t bytes) {
        if (h && ok)
            ok = hipMemcpyAsync(const_cast<void *>(d), h, bytes, hipMemcpyHostToDevice, stream) ==
                 hipSuccess;
    };
    put(p.keys, k, 4ull * n);
    put(p.values, v, 8ull * n);
    put(p.sum, sum, 2ull * n);
    put(p.avg, avg, 2ull * n);
    put(p.valid, mask, n);
    if (ok) {
        if (sum || avg || count)
            Update<true><<<(n + 255) / 256, 256, 0, stream>>>(s.t, p);
        else
            Update<false><<<(n + 255) / 256, 256, 0, stream>>>(s.t, p);
        ok = hipGetLastError() == hipSuccess;
    }
    auto synced = hipStreamSynchronize(stream);
    return ok && synced == hipSuccess ? 0 : -1;
}
__device__ bool before(const Group *g, unsigned i, unsigned j, bool count) {
    if (i == UINT32_MAX)
        return false;
    if (j == UINT32_MAX)
        return true;
    auto a = count ? g[i].rows : g[i].distinct, b = count ? g[j].rows : g[j].distinct;
    return a != b ? a > b : g[i].key < g[j].key;
}
__global__ void top(const Group *g, const unsigned *in, unsigned n, unsigned k, bool count,
                    unsigned *out) {
    __shared__ unsigned ids[256];
    unsigned lane = threadIdx.x, i = blockIdx.x * 256 + lane;
    ids[lane] = i >= n ? UINT32_MAX : in ? in[i] : g[i].key ? i : UINT32_MAX;
    __syncthreads();
    for (unsigned span = 2; span <= 256; span *= 2)
        for (unsigned step = span / 2; step; step /= 2) {
            unsigned peer = lane ^ step;
            if (lane < peer) {
                auto x = ids[lane], y = ids[peer];
                if ((lane & span) ? before(g, x, y, count) : before(g, y, x, count)) {
                    ids[lane] = y;
                    ids[peer] = x;
                }
            }
            __syncthreads();
        }
    if (lane < k)
        out[blockIdx.x * k + lane] = ids[lane];
}
__global__ void gather(const Group *g, const unsigned *ids, Group *out, unsigned k) {
    unsigned i = threadIdx.x;
    if (i < k)
        out[i] = ids[i] == UINT32_MAX ? Group{} : g[ids[i]];
}
int finish(void *ctx, unsigned k, bool count, Group *out, unsigned *written) {
    auto &s = *(State *)ctx;
    if (!k || k > 64 || !out || !written)
        return -1;
    unsigned retry = 0;
    if (hipMemcpy(&retry, s.t.retry, 4, hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    if (retry)
        return 1;
    unsigned n = s.t.ng, *in = nullptr, *dst = s.a;
    for (;;) {
        auto blocks = (n + 255) / 256;
        top<<<blocks, 256>>>(s.t.groups, in, n, k, count, dst);
        if (hipGetLastError() != hipSuccess)
            return -1;
        in = dst;
        dst = dst == s.a ? s.b : s.a;
        if (blocks == 1)
            break;
        n = blocks * k;
    }
    auto tmp = reinterpret_cast<Group *>(s.pack);
    gather<<<1, 64>>>(s.t.groups, in, tmp, k);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpy(out, tmp, k * sizeof(Group), hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    unsigned i = 0;
    while (i < k && out[i].key)
        ++i;
    *written = i;
    return 0;
}
void destroy(void *s) {
    delete (State *)s;
}
} // namespace
extern "C" __attribute__((visibility("default"))) const tqex_int_distinct::API *
tqex_rocm_int_distinct_v1() {
    static const tqex_int_distinct::API api{create, push, finish, destroy};
    return &api;
}
