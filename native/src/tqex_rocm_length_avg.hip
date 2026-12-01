// SPDX-License-Identifier: Apache-2.0
#include "tqex_length_avg_api.hpp"
#include <hip/hip_runtime.h>
#include <memory>
namespace {
using namespace tqex_length_avg;
using U = unsigned long long;
struct State {
    unsigned slots = 0, workers = 0;
    FLRow *table = nullptr, *picked = nullptr, *sorted = nullptr;
    unsigned *count = nullptr, *retry = nullptr;
    FLEntry *entries = nullptr;
    uint8_t *bytes = nullptr;
    ~State() {
        for (void *p : {(void *)table, (void *)picked, (void *)sorted, (void *)count, (void *)retry,
                        (void *)entries, (void *)bytes})
            if (p)
                (void)hipFree(p);
    }
};
template <class T> bool alloc(T *&p, size_t n) {
    return hipMalloc((void **)&p, sizeof(T) * n) == hipSuccess;
}
template <bool byte_length>
__global__ void add(const FLEntry *entries, unsigned rows, const uint8_t *bytes,
                    unsigned byte_count, FLRow *table, unsigned mask, unsigned *retry) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows)
        return;
    auto e = entries[r];
    const unsigned last = e.end & 0x7fffffff;
    unsigned len = last;
    if constexpr (!byte_length) {
        const unsigned first = r ? entries[r - 1].end & 0x7fffffff : 0;
        if (last < first || last > byte_count || (r + 1 == rows && last != byte_count)) {
            atomicOr(retry, 2u);
            return;
        }
        if (first == last)
            return;
        len = 0;
        for (unsigned i = first; i < last; ++i)
            len += (bytes[i] & 0xc0) != 0x80;
    } else if (len == 0) {
        return;
    }
    const U key = e.end >> 31 ? (1ULL << 32) + 1 : U(e.key) + 1;
    unsigned h = e.key ^ (e.key >> 16);
    h *= 0x7feb352d;
    h ^= h >> 15;
    for (unsigned i = 0; i < 256; ++i) {
        auto &s = table[(h + i) & mask];
        U old = atomicCAS(&s.key, 0ULL, key);
        if (!old || old == key) {
            atomicAdd(&s.sum, U(len));
            atomicAdd(&s.count, 1ULL);
            return;
        }
    }
    atomicOr(retry, 1u);
}
__global__ void collect(const FLRow *table, unsigned slots, U min_count, FLRow *out,
                        unsigned *count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < slots && table[i].key && table[i].count >= min_count) {
        unsigned at = atomicAdd(count, 1u);
        if (at < FLWindow)
            out[at] = table[i];
    }
}
__global__ void rank_rows(const FLRow *in, unsigned n, bool desc, FLRow *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const double x = double(in[i].sum) / double(in[i].count);
    unsigned rank = 0;
    for (unsigned j = 0; j < n; ++j) {
        double y = double(in[j].sum) / double(in[j].count);
        rank += (desc ? y > x : y < x) || (y == x && in[j].key < in[i].key);
    }
    out[rank] = in[i];
}
template <bool byte_length>
void *fl_create(unsigned slots, unsigned w) {
    if (!slots || (slots & (slots - 1)) || slots > (1u << 20) || !w || w > 8)
        return nullptr;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device != 0)
        return nullptr;
    std::unique_ptr<State> s(new (std::nothrow) State);
    if (!s)
        return nullptr;
    s->slots = slots;
    s->workers = w;
    if (!alloc(s->table, slots) || !alloc(s->picked, FLWindow) || !alloc(s->sorted, FLWindow) ||
        !alloc(s->count, 1) || !alloc(s->retry, 1) || !alloc(s->entries, w * FLRows) ||
        (!byte_length && !alloc(s->bytes, w * FLBytes)))
        return nullptr;
    if (hipMemset(s->table, 0, sizeof(FLRow) * slots) != hipSuccess ||
        hipMemset(s->count, 0, 4) != hipSuccess || hipMemset(s->retry, 0, 4) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess)
        return nullptr;
    return s.release();
}
template <bool byte_length>
int fl_push(void *ctx, unsigned w, const FLEntry *p, unsigned n, const uint8_t *b, unsigned nb) {
    if (!ctx || !p || (byte_length ? nb != 0 : (nb && !b)))
        return -1;
    auto &s = *(State *)ctx;
    if (!n || w >= s.workers || n > FLRows || nb > FLBytes)
        return -1;
    auto d = s.entries + w * FLRows;
    auto db = byte_length ? nullptr : s.bytes + w * FLBytes;
    auto st = hipStreamPerThread;
    if (hipMemcpyAsync(d, p, n * sizeof(*p), hipMemcpyHostToDevice, st) != hipSuccess ||
        (nb && hipMemcpyAsync(db, b, nb, hipMemcpyHostToDevice, st) != hipSuccess)) {
        (void)hipStreamSynchronize(st);
        return -1;
    }
    add<byte_length><<<(n + 255) / 256, 256, 0, st>>>(d, n, db, nb, s.table, s.slots - 1, s.retry);
    return hipStreamSynchronize(st) == hipSuccess ? 0 : -1;
}
int fl_finish(void *ctx, U min_count, bool desc, FLRow *host, unsigned *n) {
    if (!ctx || !host || !n)
        return -1;
    auto &s = *(State *)ctx;
    unsigned overflow = 0;
    if (hipMemcpy(&overflow, s.retry, 4, hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    if (overflow)
        return (overflow & 2u) ? -1 : 1;
    collect<<<(s.slots + 255) / 256, 256>>>(s.table, s.slots, min_count, s.picked, s.count);
    if (hipMemcpy(n, s.count, 4, hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    if (*n > FLWindow)
        return 1;
    if (!*n)
        return 0;
    rank_rows<<<(*n + 127) / 128, 128>>>(s.picked, *n, desc, s.sorted);
    return hipMemcpy(host, s.sorted, *n * sizeof(FLRow), hipMemcpyDeviceToHost) == hipSuccess ? 0
                                                                                              : -1;
}
void fl_destroy(void *ctx) {
    delete (State *)ctx;
}
} // namespace
extern "C" const tqex_length_avg::API *tqex_rocm_length_avg_v1() {
    static const tqex_length_avg::API api = {fl_create<false>, fl_push<false>, fl_finish, fl_destroy};
    return &api;
}
extern "C" const tqex_length_avg::API *tqex_rocm_byte_length_avg_v1() {
    static const tqex_length_avg::API api = {fl_create<true>, fl_push<true>, fl_finish, fl_destroy};
    return &api;
}
