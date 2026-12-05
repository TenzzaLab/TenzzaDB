// SPDX-License-Identifier: Apache-2.0
#include "tqex_length_avg_api.hpp"
#include "tqex_gpu_compat.hpp"
#include "tqex_fast_pool.hpp"
#include <cstring>
#include <memory>
namespace {
using namespace tqex_length_avg;
using U = unsigned long long;
constexpr U kEmptyKey = 0x8000000000000000ULL;
constexpr unsigned kSlots = 2;

struct WorkerBuf {
    hipStream_t stream = nullptr;
    hipEvent_t ev[kSlots]{};
    FLEntry *h_entries[kSlots]{};
    FLEntry *d_entries[kSlots]{};
    uint8_t *h_bytes[kSlots]{};
    uint8_t *d_bytes[kSlots]{};
    bool pending[kSlots]{};
    unsigned next_slot = 0;
};

struct State {
    tqex_fast_pool::Lease lease;
    unsigned slots = 0, workers = 0;
    FLRow *table = nullptr, *picked = nullptr, *sorted = nullptr;
    unsigned *count = nullptr, *retry = nullptr;
    WorkerBuf w[8];

    ~State() {
        lease.Release();
        for (void *p : {(void *)table, (void *)picked, (void *)sorted, (void *)count, (void *)retry})
            if (p)
                (void)hipFree(p);
    }
};

template <class T> bool alloc(T *&p, size_t n) {
    return hipMalloc((void **)&p, sizeof(T) * n) == hipSuccess;
}

__global__ void init_table(FLRow *table, unsigned total) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        table[i] = FLRow{};
        table[i].key = static_cast<int64_t>(kEmptyKey);
    }
}

__device__ inline unsigned mix64(U x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return static_cast<unsigned>(x ^ (x >> 31));
}

template <bool byte_length>
__global__ void add(const FLEntry *entries, unsigned rows, const uint8_t *bytes,
                    unsigned byte_count, FLRow *table, unsigned slots, unsigned *retry) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows)
        return;
    const auto e = entries[r];
    const unsigned last = e.end & 0x7fffffffu;
    unsigned len = last;
    if constexpr (!byte_length) {
        const unsigned first = r ? entries[r - 1].end & 0x7fffffffu : 0u;
        if (last < first || last > byte_count || (r + 1 == rows && last != byte_count)) {
            atomicOr(retry, 2u);
            return;
        }
        if (first == last)
            return;
        len = 0;
        for (unsigned i = first; i < last; ++i)
            len += (bytes[i] & 0xc0u) != 0x80u;
    } else if (len == 0) {
        return;
    }

    unsigned slot = 0;
    if (e.end >> 31) {
        slot = slots + 1u;
        atomicOr(&table[slot].occupied, 3u);
    } else {
        const U uk = static_cast<U>(e.key);
        if (uk == kEmptyKey) {
            slot = slots;
            atomicOr(&table[slot].occupied, 1u);
        } else {
            const unsigned mask = slots - 1u;
            unsigned h = mix64(uk) & mask;
            bool found = false;
            for (unsigned i = 0; i < 256u; ++i) {
                slot = (h + i) & mask;
                const U cur = static_cast<U>(table[slot].key);
                if (cur == uk) {
                    found = true;
                    break;
                }
                if (cur == kEmptyKey) {
                    U old = atomicCAS(reinterpret_cast<U *>(&table[slot].key), kEmptyKey, uk);
                    if (old == kEmptyKey) {
                        atomicOr(&table[slot].occupied, 1u);
                        found = true;
                        break;
                    }
                    if (old == uk) {
                        found = true;
                        break;
                    }
                }
            }
            if (!found) {
                atomicOr(retry, 1u);
                return;
            }
        }
    }
    atomicAdd(&table[slot].sum, U(len));
    atomicAdd(&table[slot].count, 1ULL);
}

__global__ void collect(const FLRow *table, unsigned total, U min_count, FLRow *out,
                        unsigned *count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total && (table[i].occupied & 1u) && table[i].count >= min_count) {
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
    const bool in_null = (in[i].occupied & 2u) != 0u;
    unsigned rank = 0;
    for (unsigned j = 0; j < n; ++j) {
        if (j == i) continue;
        const double y = double(in[j].sum) / double(in[j].count);
        const bool j_null = (in[j].occupied & 2u) != 0u;
        bool j_before = false;
        if (y != x) {
            j_before = desc ? (y > x) : (y < x);
        } else if (j_null != in_null) {
            j_before = !j_null;
        } else {
            j_before = in[j].key < in[i].key;
        }
        rank += j_before ? 1u : 0u;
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
    const unsigned total = slots + 2u;
    if (!alloc(s->table, total) || !alloc(s->picked, FLWindow) || !alloc(s->sorted, FLWindow) ||
        !alloc(s->count, 1) || !alloc(s->retry, 1))
        return nullptr;

    auto init_st = hipStreamPerThread;
    init_table<<<(total + 255) / 256, 256, 0, init_st>>>(s->table, total);
    if (hipGetLastError() != hipSuccess ||
        hipMemsetAsync(s->count, 0, 4, init_st) != hipSuccess ||
        hipMemsetAsync(s->retry, 0, 4, init_st) != hipSuccess)
        return nullptr;

    const size_t ent_b = sizeof(FLEntry) * FLRows;
    const size_t byt_b = byte_length ? 0 : FLBytes;
    const size_t total_stage = size_t(w) * kSlots * (ent_b + byt_b);
    s->lease = tqex_fast_pool::Acquire(w, total_stage, total_stage);
    if (!s->lease.valid) return nullptr;

    uint8_t *hp = s->lease.pinned;
    uint8_t *dp = s->lease.device;
    for (unsigned i = 0; i < w; ++i) {
        auto &wk = s->w[i];
        wk.stream = s->lease.streams[i];
        for (unsigned sl = 0; sl < kSlots; ++sl) {
            wk.ev[sl] = s->lease.events[i][sl];
            wk.h_entries[sl] = reinterpret_cast<FLEntry *>(hp); hp += ent_b;
            wk.d_entries[sl] = reinterpret_cast<FLEntry *>(dp); dp += ent_b;
            if (!byte_length) {
                wk.h_bytes[sl] = hp; hp += byt_b;
                wk.d_bytes[sl] = dp; dp += byt_b;
            }
        }
    }
    if (hipStreamSynchronize(init_st) != hipSuccess)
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
    auto &wk = s.w[w];
    const unsigned sl = wk.next_slot;
    wk.next_slot ^= 1u;
    if (wk.pending[sl]) {
        if (hipEventSynchronize(wk.ev[sl]) != hipSuccess)
            return -1;
        wk.pending[sl] = false;
    }

    std::memcpy(wk.h_entries[sl], p, n * sizeof(FLEntry));
    if (nb) std::memcpy(wk.h_bytes[sl], b, nb);

    if (hipMemcpyAsync(wk.d_entries[sl], wk.h_entries[sl], n * sizeof(FLEntry),
                       hipMemcpyHostToDevice, wk.stream) != hipSuccess ||
        (nb && hipMemcpyAsync(wk.d_bytes[sl], wk.h_bytes[sl], nb,
                              hipMemcpyHostToDevice, wk.stream) != hipSuccess))
        return -1;

    add<byte_length><<<(n + 255) / 256, 256, 0, wk.stream>>>(
        wk.d_entries[sl], n, byte_length ? nullptr : wk.d_bytes[sl], nb,
        s.table, s.slots, s.retry);
    if (hipGetLastError() != hipSuccess || hipEventRecord(wk.ev[sl], wk.stream) != hipSuccess)
        return -1;
    wk.pending[sl] = true;
    return 0;
}

int fl_finish(void *ctx, U min_count, bool desc, FLRow *host, unsigned *n) {
    if (!ctx || !host || !n)
        return -1;
    auto &s = *(State *)ctx;
    for (unsigned i = 0; i < s.workers; ++i) {
        if (hipStreamSynchronize(s.w[i].stream) != hipSuccess)
            return -1;
        s.w[i].pending[0] = s.w[i].pending[1] = false;
    }
    unsigned overflow = 0;
    if (hipMemcpy(&overflow, s.retry, 4, hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    if (overflow)
        return (overflow & 2u) ? -1 : 1;
    const unsigned total = s.slots + 2u;
    collect<<<(total + 255) / 256, 256>>>(s.table, total, min_count, s.picked, s.count);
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

void fl_destroy(void *ctx) { delete (State *)ctx; }
} // namespace

extern "C" const tqex_length_avg::API *tqex_rocm_length_avg_v1() {
    static const tqex_length_avg::API api = {fl_create<false>, fl_push<false>, fl_finish, fl_destroy};
    return &api;
}
extern "C" const tqex_length_avg::API *tqex_rocm_byte_length_avg_v1() {
    static const tqex_length_avg::API api = {fl_create<true>, fl_push<true>, fl_finish, fl_destroy};
    return &api;
}
