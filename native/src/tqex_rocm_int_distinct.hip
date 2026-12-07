// SPDX-License-Identifier: Apache-2.0
#include "tqex_integer_distinct_kernels.hpp"
#include "tqex_fast_pool.hpp"
#include <atomic>
#include <cstring>
#include <memory>
namespace {
using namespace integer_distinct;
using tqex_int_distinct::Batch;

constexpr unsigned kDistinctSlots = 2;
constexpr size_t kRowPackBytes = 33; // 8(k) + 8(v) + 8(sum) + 8(avg) + 1(valid)

struct WorkerBuf {
    hipStream_t stream = nullptr;
    hipEvent_t ev[kDistinctSlots]{};
    uint8_t *h_pack[kDistinctSlots]{};
    uint8_t *d_pack[kDistinctSlots]{};
    bool pending[kDistinctSlots]{};
    unsigned next_slot = 0;
};

struct State {
    tqex_fast_pool::Lease lease;
    Table t{};
    unsigned w = 0, bound = 0;
    std::atomic<uint64_t> seen{0};
    unsigned *a = nullptr, *b = nullptr;
    Group *d_out = nullptr;
    WorkerBuf workers[8];

    ~State() {
        lease.Release();
        for (void *p : {static_cast<void *>(t.groups), static_cast<void *>(t.owners),
                        static_cast<void *>(t.values), static_cast<void *>(t.retry),
                        static_cast<void *>(a), static_cast<void *>(b),
                        static_cast<void *>(d_out)})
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
    const uint64_t pack_bytes = uint64_t(w) * kDistinctSlots * Batch * kRowPackBytes;
    const unsigned total_g = ng + 2;
    if (budget < 12ull * np + (sizeof(Group) + 8ull) * total_g + pack_bytes + 64 * sizeof(Group) + 4)
        return nullptr;
    std::unique_ptr<State> s(new (std::nothrow) State);
    if (!s)
        return nullptr;
    auto &t = s->t;
    t.ng = ng;
    t.np = np;
    s->w = w;
    s->bound = bound;
    if (!alloc(t.groups, total_g) || !alloc(t.owners, np) || !alloc(t.values, np) ||
        !alloc(t.retry, 1) || !alloc(s->a, total_g) || !alloc(s->b, total_g) || !alloc(s->d_out, 64))
        return nullptr;

    auto init_st = hipStreamPerThread;
    InitGroups<<<(total_g + 255) / 256, 256, 0, init_st>>>(t.groups, total_g);
    if (hipGetLastError() != hipSuccess ||
        hipMemsetAsync(t.owners, 0, 4ull * np, init_st) != hipSuccess ||
        hipMemsetAsync(t.values, 0, 8ull * np, init_st) != hipSuccess ||
        hipMemsetAsync(t.retry, 0, 4, init_st) != hipSuccess)
        return nullptr;

    const size_t slot_b = Batch * kRowPackBytes;
    const size_t total_stage = size_t(w) * kDistinctSlots * slot_b;
    s->lease = tqex_fast_pool::Acquire(w, total_stage, total_stage);
    if (!s->lease.valid) return nullptr;

    uint8_t *hp = s->lease.pinned;
    uint8_t *dp = s->lease.device;
    for (unsigned i = 0; i < w; ++i) {
        auto &wk = s->workers[i];
        wk.stream = s->lease.streams[i];
        for (unsigned sl = 0; sl < kDistinctSlots; ++sl) {
            wk.ev[sl] = s->lease.events[i][sl];
            wk.h_pack[sl] = hp; hp += slot_b;
            wk.d_pack[sl] = dp; dp += slot_b;
        }
    }
    if (hipStreamSynchronize(init_st) != hipSuccess)
        return nullptr;
    return s.release();
}

int push(void *ctx, unsigned w, unsigned n, const int64_t *k, const int64_t *v, const int64_t *sum,
         const int64_t *avg, const uint8_t *mask, bool count) {
    auto &s = *(State *)ctx;
    if (w >= s.w || !n || n > Batch || !k || !v)
        return -1;
    if (s.seen.fetch_add(n) + n > s.bound)
        return 1;
    auto &wk = s.workers[w];
    const unsigned sl = wk.next_slot;
    wk.next_slot ^= 1u;
    if (wk.pending[sl]) {
        if (hipEventSynchronize(wk.ev[sl]) != hipSuccess)
            return -1;
        wk.pending[sl] = false;
    }

    uint8_t *hb = wk.h_pack[sl];
    uint8_t *db = wk.d_pack[sl];
    std::memcpy(hb, k, 8ull * n);
    std::memcpy(hb + 8ull * Batch, v, 8ull * n);
    if (sum) std::memcpy(hb + 16ull * Batch, sum, 8ull * n);
    if (avg) std::memcpy(hb + 24ull * Batch, avg, 8ull * n);
    if (mask) std::memcpy(hb + 32ull * Batch, mask, n);

    Packet p{reinterpret_cast<int64_t *>(db),
             reinterpret_cast<int64_t *>(db + 8ull * Batch),
             sum ? reinterpret_cast<int64_t *>(db + 16ull * Batch) : nullptr,
             avg ? reinterpret_cast<int64_t *>(db + 24ull * Batch) : nullptr,
             mask ? (db + 32ull * Batch) : nullptr,
             n};

    bool ok = hipMemcpyAsync(db, hb, 8ull * n, hipMemcpyHostToDevice, wk.stream) == hipSuccess &&
              hipMemcpyAsync(db + 8ull * Batch, hb + 8ull * Batch, 8ull * n, hipMemcpyHostToDevice,
                             wk.stream) == hipSuccess;
    if (ok && sum)
        ok = hipMemcpyAsync(db + 16ull * Batch, hb + 16ull * Batch, 8ull * n, hipMemcpyHostToDevice,
                            wk.stream) == hipSuccess;
    if (ok && avg)
        ok = hipMemcpyAsync(db + 24ull * Batch, hb + 24ull * Batch, 8ull * n, hipMemcpyHostToDevice,
                            wk.stream) == hipSuccess;
    if (ok && mask)
        ok = hipMemcpyAsync(db + 32ull * Batch, hb + 32ull * Batch, n, hipMemcpyHostToDevice,
                            wk.stream) == hipSuccess;
    if (ok) {
        if (sum || avg || count)
            Update<true><<<(n + 255) / 256, 256, 0, wk.stream>>>(s.t, p);
        else
            Update<false><<<(n + 255) / 256, 256, 0, wk.stream>>>(s.t, p);
        ok = hipGetLastError() == hipSuccess && hipEventRecord(wk.ev[sl], wk.stream) == hipSuccess;
    }
    if (!ok) return -1;
    wk.pending[sl] = true;
    return 0;
}

__device__ bool before(const Group *g, unsigned i, unsigned j, bool count) {
    if (i == UINT32_MAX)
        return false;
    if (j == UINT32_MAX)
        return true;
    auto a = count ? g[i].rows : g[i].distinct, b = count ? g[j].rows : g[j].distinct;
    if (a != b) return a > b;
    const bool an = (g[i].occupied & 2u) != 0u;
    const bool bn = (g[j].occupied & 2u) != 0u;
    if (an != bn) return !an;
    return g[i].key < g[j].key;
}

__global__ void top(const Group *g, const unsigned *in, unsigned n, unsigned k, bool count,
                    unsigned *out) {
    __shared__ unsigned ids[256];
    unsigned lane = threadIdx.x, i = blockIdx.x * 256 + lane;
    ids[lane] = i >= n ? UINT32_MAX : in ? in[i] : (g[i].occupied & 1u) ? i : UINT32_MAX;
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
    for (unsigned i = 0; i < s.w; ++i) {
        if (hipStreamSynchronize(s.workers[i].stream) != hipSuccess)
            return -1;
        s.workers[i].pending[0] = s.workers[i].pending[1] = false;
    }
    unsigned retry = 0;
    if (hipMemcpy(&retry, s.t.retry, 4, hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    if (retry)
        return 1;
    unsigned n = s.t.ng + 2, *in = nullptr, *dst = s.a;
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
    gather<<<1, 64>>>(s.t.groups, in, s.d_out, k);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpy(out, s.d_out, k * sizeof(Group), hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    unsigned i = 0;
    while (i < k && (out[i].occupied & 1u))
        ++i;
    *written = i;
    return 0;
}

void destroy(void *s) { delete (State *)s; }
} // namespace

extern "C" __attribute__((visibility("default"))) const tqex_int_distinct::API *
tqex_rocm_int_distinct_v1() {
    static const tqex_int_distinct::API api{create, push, finish, destroy};
    return &api;
}
