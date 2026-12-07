// SPDX-License-Identifier: Apache-2.0
#include "tqex_compact_count_c_api.h"
#include "tqex_compact_case_key.hpp"
#include "literal_skip.hpp"
#include "runtime/rocm_async_contains.hpp"
#include "tqex_fast_pool.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include "tqex_gpu_compat.hpp"
#include <memory>
#include <mutex>
#ifndef TQEX_FAST_HIP_ONLY
#ifdef TQEX_GPU_BACKEND_ROCM
#include <rocprim/device/device_merge_sort.hpp>
#else
#include <cub/device/device_merge_sort.cuh>
#endif
#endif
#include <stdexcept>
#include <vector>

namespace {
using U = unsigned long long;
struct Slot {
    U key, count, first_inv;
};
struct Slice {
    const unsigned char *p;
    unsigned n;
};
// Normalize each immutable packet entry once before any worker can publish a
// reference to it. Keep the eight-byte field width so all offsets remain valid.
__global__ void normalize_minutes(uint8_t *bytes, const uint32_t *ends, unsigned entries) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entries) return;
    auto *key = bytes + ends[i];
    int64_t ts;
    __builtin_memcpy(&ts, key + 9, sizeof(ts));
    const bool valid = (key[0] & 4) && ts != INT64_MAX && ts != -INT64_MAX;
    const auto micros = ts % 3600000000LL;
    const int64_t value = valid ? (micros + (micros < 0 ? 3600000000LL : 0)) / 60000000 : 0;
    if (!valid) key[0] &= ~4u;
    __builtin_memcpy(key + 9, &value, sizeof(value));
}
__global__ void normalize_case_keys(uint8_t *bytes, const uint32_t *ends, unsigned entries) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < entries) tqex_compact_case::normalize(bytes + ends[i], ends[i + 1] - ends[i]);
}
template<bool Case> __device__ Slice load(const tqex_compact_packet &p, unsigned c) {
    if (c == UINT32_MAX)
        return {nullptr, UINT32_MAX};
    const auto *key = p.bytes + p.ends[c];
    return {key, Case ? tqex_compact_case::read<uint32_t>(key) : p.ends[c + 1] - p.ends[c]};
}
__device__ unsigned hash(Slice s) {
    if (s.n == UINT32_MAX)
        return 0x3e834693U;
    unsigned h = 2166136261u;
    for (unsigned i = 0; i < s.n; i++)
        h = (h ^ s.p[i]) * 16777619u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    return h ^ (h >> 15);
}
__device__ bool same(Slice a, Slice b) {
    if (a.n != b.n)
        return false;
    if (a.n == UINT32_MAX)
        return true;
    for (unsigned i = 0; i < a.n; ++i)
        if (a.p[i] != b.p[i])
            return false;
    return true;
}
// Compact filtered text is compared byte-for-byte after hashing. Read exact
// eight-byte words to reduce the hash dependency chain on long keys.
__device__ unsigned hash_words(Slice s) {
    if (s.n == UINT32_MAX) return 0x3e834693U;
    U h = 0xcbf29ce484222325ULL ^ s.n;
    unsigned i = 0;
    for (; s.n - i >= sizeof(U); i += sizeof(U)) {
        U word;
        __builtin_memcpy(&word, s.p + i, sizeof(word));
        h = (h ^ word) * 0x100000001b3ULL;
    }
    for (; i < s.n; ++i) h = (h ^ s.p[i]) * 0x100000001b3ULL;
    h ^= h >> 32;
    h *= 0xd6e8feb86659fd93ULL;
    return unsigned(h ^ (h >> 32));
}

__device__ bool same_words(Slice a, Slice b) {
    if (a.n != b.n) return false;
    if (a.n == UINT32_MAX) return true;
    unsigned i = 0;
    for (; a.n - i >= sizeof(U); i += sizeof(U)) {
        U left, right;
        __builtin_memcpy(&left, a.p + i, sizeof(left));
        __builtin_memcpy(&right, b.p + i, sizeof(right));
        if (left != right) return false;
    }
    for (; i < a.n; ++i) {
        if (a.p[i] != b.p[i]) return false;
    }
    return true;
}

template<bool Case, bool WordHash> __global__ void update(const tqex_compact_packet *pack, unsigned b,
                                                           Slot *t, unsigned mask) {
    unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    auto &p = pack[b];
    if (r >= p.rows)
        return;
    unsigned c = p.codes[r];
    U token = (U(b + 1) << 32) | c;
    auto s = load<Case>(p, c);
    unsigned slot = (WordHash ? hash_words(s) : hash(s)) & mask;
    for (;; slot = (slot + 1) & mask) {
        U old = atomicCAS(&t[slot].key, 0ULL, token);
        if (old && token != old) {
            const auto other = load<Case>(pack[(old >> 32) - 1], unsigned(old));
            if (!(WordHash ? same_words(s, other) : same(s, other))) continue;
        }
        atomicAdd(&t[slot].count, 1ULL);
        atomicMax(&t[slot].first_inv, ~U(p.positions[r]));
        return;
    }
}
constexpr unsigned bins = 2048;
// Large-input variant: publish a reference to immutable key bytes only after
// copying them. Losing insertions may consume space; no key is approximated.
// In wide pools, a token stores a halfword offset plus one. Its upper half
// still stores the exact byte length, including the sentinel for SQL NULL.
__host__ __device__ constexpr U owned_token(unsigned len, U off, unsigned shift) {
    return (U(len) << 32) | ((off >> shift) + 1);
}
__host__ __device__ constexpr U owned_offset(U token, unsigned shift) {
    return U(unsigned(token) - 1) << shift;
}
static_assert(owned_offset(owned_token(3, (1ULL << 32) - 2, 1), 1) == (1ULL << 32) - 2);
static_assert(owned_offset(owned_token(3, 1ULL << 32, 1), 1) == (1ULL << 32));
static_assert((owned_token(3, 1ULL << 32, 1) >> 32) == 3);
template<bool Case> __global__ void update_owned(tqex_compact_packet p, Slot *table, unsigned mask, unsigned char *pool,
                             U cap, U *used, unsigned *overflow) {
    unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= p.rows)
        return;
    auto key = load<Case>(p, p.codes[r]);
    unsigned slot = hash_words(key) & mask;
    const unsigned shift = cap > UINT32_MAX;
    U candidate = 0;
    for (unsigned step = 0; step < 512; ++step, slot = (slot + 1) & mask) {
        U old = __hip_atomic_load(&table[slot].key, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (!old) {
            if (!candidate) {
                U off = 0;
                if (key.n && key.n != UINT32_MAX) {
                    U at = atomicAdd(used, (U(key.n) + shift) & ~U(shift));
                    if (at + key.n > cap) {
                        atomicExch(overflow, 1u);
                        return;
                    }
                    off = at;
                    unsigned i = 0;
                    for (; key.n - i >= sizeof(U); i += sizeof(U)) {
                        U w;
                        __builtin_memcpy(&w, key.p + i, sizeof(U));
                        __builtin_memcpy(pool + off + i, &w, sizeof(U));
                    }
                    for (; i < key.n; ++i)
                        pool[off + i] = key.p[i];
                }
                candidate = owned_token(key.n, off, shift);
            }
            if (__hip_atomic_compare_exchange_strong(&table[slot].key, &old, candidate,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE,
                                                     __HIP_MEMORY_SCOPE_AGENT))
                old = candidate;
        }
        if (old == candidate || same_words(key, {pool + owned_offset(old, shift), unsigned(old >> 32)})) {
            atomicAdd(&table[slot].count, 1ULL);
            atomicMax(&table[slot].first_inv, ~U(p.positions[r]));
            return;
        }
    }
    atomicExch(overflow, 1u);
}
__global__ void histogram(Slot *t, unsigned size, unsigned *hist) {
    __shared__ unsigned h[bins];
    for (unsigned i = threadIdx.x; i < bins; i += blockDim.x)
        h[i] = 0;
    __syncthreads();
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
         i += gridDim.x * blockDim.x) {
        U n = t[i].count;
        if (n)
            atomicAdd(h + (n < bins ? n : bins - 1), 1u);
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < bins; i += blockDim.x)
        if (h[i])
            atomicAdd(hist + i, h[i]);
}
// Each occupied input slot is one exact (nullable integer, group bytes) pair.
// Group tokens borrow immutable suffixes from the same byte pool. Bias counts
// by one per occupied group so an all-NULL group survives histogram ranking.
__global__ void reduce_distinct(const Slot *pairs, unsigned size, const uint8_t *pool,
                                Slot *groups, unsigned mask, unsigned *overflow) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size || !pairs[i].key) return;
    const U pair = pairs[i].key;
    const auto off = owned_offset(pair, 0);
    const auto len = unsigned(pair >> 32) - 9;
    Slice group{pool + off + 9, len};
    U token = owned_token(len, off + 9, 0);
    unsigned slot = hash(group) & mask;
    for (unsigned step = 0; step < 512; ++step, slot = (slot + 1) & mask) {
        const U old = atomicCAS(&groups[slot].key, 0ULL, token);
        if (!old || same(group, {pool + owned_offset(old, 0), unsigned(old >> 32)})) {
            atomicAdd(&groups[slot].count, U(!old) + U(pool[off] != 0));
            atomicMax(&groups[slot].first_inv, pairs[i].first_inv);
            return;
        }
    }
    atomicExch(overflow, 1u);
}
__global__ void collect(Slot *t, unsigned size, unsigned threshold, tqex_compact_winner *out,
                        unsigned *cursor) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
         i += gridDim.x * blockDim.x) {
        auto n = t[i].count;
        if (n >= threshold)
            out[atomicAdd(cursor, 1u)] = {t[i].key, n, ~t[i].first_inv};
    }
}
struct Before {
    __device__ __host__ bool operator()(tqex_compact_winner a, tqex_compact_winner b) const {
        return a.count > b.count || (a.count == b.count && a.first < b.first);
    }
};
struct Limit : std::runtime_error {
    using std::runtime_error::runtime_error;
};
#ifdef TQEX_FAST_HIP_ONLY
// Real records have positive counts. Zero-filled padding compares after all winners.
static unsigned padded_count(unsigned n) {
    if (n > 65536) throw Limit("fast rank capacity");
    unsigned cap = 1;
    while (cap < n) cap <<= 1;
    return cap;
}
template<class T, class Less>
__global__ void sort_tiles(T *data, unsigned n, Less less) {
    __shared__ T tile[256];
    unsigned i = threadIdx.x, gid = blockIdx.x * blockDim.x + i;
    tile[i] = data[gid];
    __syncthreads();
    for (unsigned k = 2; k <= blockDim.x; k <<= 1) {
        for (unsigned j = k >> 1; j; j >>= 1) {
            unsigned peer = i ^ j;
            if (peer > i) {
                auto a = tile[i], b = tile[peer];
                if ((gid & k) ? less(a,b) : less(b,a)) { tile[i]=b; tile[peer]=a; }
            }
            __syncthreads();
        }
    }
    data[gid] = tile[i];
}
template<class T, class Less>
__global__ void merge_pass(T *data, unsigned n, unsigned k, unsigned j, Less less) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, peer = i ^ j;
    if (i >= n || peer <= i) return;
    auto a = data[i], b = data[peer];
    if ((i & k) ? less(a,b) : less(b,a)) { data[i]=b; data[peer]=a; }
}
#endif
static void ok(hipError_t e) {
    if (e == hipErrorOutOfMemory)
        throw Limit(hipGetErrorString(e));
    if (e != hipSuccess)
        throw std::runtime_error(hipGetErrorString(e));
}
#ifdef TQEX_FAST_HIP_ONLY
template<class T, class Less> static void rank_power_of_two(T *data, unsigned n, Less less) {
    unsigned width = std::min(256u,n);
    sort_tiles<<<n/width,width>>>(data,n,less);
    ok(hipGetLastError());
    for (unsigned k=2*width; k<=n; k<<=1) for (unsigned j=k/2; j; j>>=1) {
        merge_pass<<<n/width,width>>>(data,n,k,j,less);
        ok(hipGetLastError());
    }
}
#endif
struct Arena {
    std::mutex mutex;
    std::vector<void *> p;
    size_t total = 0, cap = 0;
    template <class T> T *alloc(size_t n) {
        std::lock_guard<std::mutex> l(mutex);
        size_t bytes = std::max<size_t>(1, n * sizeof(T));
        if (bytes > cap - total)
            throw Limit("compact GPU budget exceeded");
        p.push_back(nullptr);
        ok(hipMalloc(&p.back(), bytes));
        total += bytes;
        return (T *)p.back();
    }
    ~Arena() {
        for (void *d : p)
            (void)hipFree(d);
    }
};
namespace streaming {
constexpr unsigned maxparts = 4096;
struct Worker {
    // push uses TqexFastPool double-buffered async slots when available; falls back to sync stream.
    hipStream_t stream = hipStreamPerThread;
    hipEvent_t ev[2]{};
    uint8_t *h_slot[2]{};
    uint8_t *d_slot[2]{};
    bool pending[2]{};
    unsigned next_slot = 0;
    bool using_pool = false;
    uint8_t *slab = nullptr;
    size_t remaining = 0;
    uint32_t *codes = nullptr;
    int64_t *ids = nullptr;
    unsigned cap = 0;
};
struct Session {
    static constexpr size_t distinct_staging_bytes = 2u << 20;
    // IMPORTANT: Arena is declared BEFORE lease so C++ destroys lease FIRST
    // (synchronizing all async pool streams before Arena frees s.t and s.pool).
    Arena a;
    tqex_fast_pool::Lease lease;
    size_t pool_slot_bytes = 0;
    Worker workers[8];
    tqex_compact_packet hp[maxparts]{};
    tqex_compact_packet *dp = nullptr;
    Slot *t = nullptr;
    unsigned size = 1, bound = 0, nworkers = 0;
    std::atomic<unsigned> parts{0}, rows{0};
    unsigned char *pool = nullptr;
    U pool_cap = 0;
    unsigned *overflow = nullptr;
    U *used = nullptr;
    uint8_t *distinct_staging = nullptr;
};
template<unsigned MaxSlots = (1u << 24), bool Distinct = false> int create(unsigned bound, unsigned workers, uint64_t budget, void **out, char *err) {
    try {
        *out = nullptr;
        int device = -1;
        ok(hipGetDevice(&device));
        if (device != 0)
            return TQEX_COMPACT_RETRY;
        if (bound > (1u << 27) || workers > 8 || !workers)
            throw std::runtime_error("invalid stream admission");
        std::unique_ptr<Session> s(new Session);
        s->bound = bound;
        s->nworkers = workers;
        s->a.cap = std::min<uint64_t>(budget, 3ULL << 30);
        if (Distinct || bound > (1u << 24)) {
            s->size = 1u << 24;
            s->pool_cap = std::min<uint64_t>(s->a.cap / 2, 1ULL << 30);
            if (Distinct) {
                s->size = 1;
                while (s->size < MaxSlots && s->size < 2ULL * bound) s->size *= 2;
                s->pool_cap = std::min<uint64_t>(s->pool_cap, std::max<uint64_t>(4096, 64ULL * bound));
            }
            // Grow slots with the input bound; reserve at least 1 GiB for
            // packets and ranking at each larger tier. Arena enforces the total.
            // Minute keys can approach one distinct key per input row.
            // Permit the next power of two at the largest tier to keep probes bounded.
            const uint64_t slot_bound =
                MaxSlots > (1u << 26) && bound > (1u << 26) ? MaxSlots : bound;
            for (uint64_t tier = 1ULL << 25; tier <= slot_bound &&
                 tier <= MaxSlots && budget >= tier * 64; tier *= 2) {
                const uint64_t slots = tier;
                const uint64_t cap = std::min<uint64_t>(budget, 8ULL << 30);
                const uint64_t reserve = slots * sizeof(Slot) + (1ULL << 30);
                // The largest minute table can trade pool capacity for slots.
                const uint64_t min_pool = tier == (1ULL << 27) ? (1ULL << 30) : s->pool_cap;
                if (reserve + min_pool >= cap)
                    break;
                s->a.cap = cap;
                s->size = unsigned(slots);
                s->pool_cap = std::min<uint64_t>(tier * 96, cap - reserve);
            }
            s->pool = s->a.alloc<unsigned char>(s->pool_cap);
            s->used = s->a.alloc<U>(1);
            s->overflow = s->a.alloc<unsigned>(workers);
            ok(hipMemset(s->used, 0, sizeof(U)));
            ok(hipMemset(s->overflow, 0, workers * sizeof(unsigned)));
        } else
            while (s->size < bound + bound / 2 + 1)
                s->size *= 2;
        s->t = s->a.alloc<Slot>(s->size);
        s->dp = s->a.alloc<tqex_compact_packet>(maxparts);
        if (Distinct)
            s->distinct_staging = s->a.alloc<uint8_t>(workers * Session::distinct_staging_bytes);
        ok(hipMemset(s->t, 0, sizeof(Slot) * s->size));
        if (s->pool) {
            const size_t per_slot =
                (std::min<size_t>(6u << 20, tqex_fast_pool::kDefaultPinnedBytes / (size_t(workers) * 2u))) &
                ~size_t(4095u);
            if (per_slot >= (1u << 20)) {
                const size_t total_stage = size_t(workers) * 2u * per_slot;
                s->lease = tqex_fast_pool::Acquire(workers, total_stage, total_stage);
                if (s->lease.valid && s->lease.from_pool) {
                    s->pool_slot_bytes = per_slot;
                    uint8_t *hp = s->lease.pinned;
                    uint8_t *dp = s->lease.device;
                    for (unsigned i = 0; i < workers; ++i) {
                        auto &wk = s->workers[i];
                        wk.stream = s->lease.streams[i];
                        wk.using_pool = true;
                        for (unsigned sl = 0; sl < 2u; ++sl) {
                            wk.ev[sl] = s->lease.events[i][sl];
                            wk.h_slot[sl] = hp; hp += per_slot;
                            wk.d_slot[sl] = dp; dp += per_slot;
                        }
                    }
                } else if (s->lease.valid) {
                    s->lease.Release();
                }
            }
        }
        ok(hipDeviceSynchronize());
        *out = s.release();
        return TQEX_COMPACT_OK;
    } catch (const Limit &) {
        return TQEX_COMPACT_RETRY;
    } catch (const std::bad_alloc &) {
        return TQEX_COMPACT_RETRY;
    } catch (const std::exception &e) {
        snprintf(err, 256, "%s", e.what());
        return TQEX_COMPACT_ERROR;
    }
}
template<bool Minute = false, bool Case = false, bool Distinct = false, bool WordHash = false>
int push(void *opaque, unsigned w, const tqex_compact_packet *src, char *err) {
    try {
        auto &s = *static_cast<Session *>(opaque);
        auto &p = *src;
        if (w >= s.nworkers || !p.rows)
            throw std::runtime_error("invalid stream batch");
        if (Distinct) {
            if (!p.bytes || !p.ends || !p.codes || !p.positions || !p.entries || p.ends[0] || p.ends[p.entries] != p.nbytes)
                throw std::runtime_error("invalid distinct packet");
            for (unsigned i = 0; i < p.entries; ++i)
                if (p.ends[i+1] > p.nbytes || p.ends[i+1] < p.ends[i] || p.ends[i+1]-p.ends[i] < 9)
                    throw std::runtime_error("invalid distinct pair width");
            for (unsigned i = 0; i < p.rows; ++i)
                if (p.codes[i] >= p.entries) throw std::runtime_error("invalid distinct pair code");
        }
        if (Case) {
            if (!p.bytes || !p.ends || !p.codes || !p.entries || p.ends[0] || p.ends[p.entries] != p.nbytes)
                throw std::runtime_error("invalid conditional packet");
            for (unsigned i = 0; i < p.entries; ++i) {
                const auto a = p.ends[i], b = p.ends[i+1];
                if (b < a || b > p.nbytes || !tqex_compact_case::valid_layout(p.bytes + a, b - a))
                    throw std::runtime_error("invalid conditional key extent");
            }
            for (unsigned i = 0; i < p.rows; ++i)
                if (p.codes[i] >= p.entries) throw std::runtime_error("invalid conditional key code");
        }
        if (Minute) {
            if (!p.bytes || !p.ends || !p.entries || p.ends[0] || p.ends[p.entries] != p.nbytes)
                throw std::runtime_error("invalid minute packet");
            for (unsigned i = 0; i < p.entries; ++i)
                if (p.ends[i+1] < p.ends[i] || p.ends[i+1]-p.ends[i] < 17)
                    throw std::runtime_error("invalid minute key width");
        }
        auto b = s.parts.fetch_add(1);
        if ((!s.pool && b >= maxparts) || p.rows > s.bound ||
            s.rows.fetch_add(p.rows) > s.bound - p.rows)
            return TQEX_COMPACT_RETRY;
        auto &wk = s.workers[w];
        size_t aligned = (size_t(p.nbytes) + 7) & ~size_t(7),
               n = (aligned + 4ull * (p.entries + 1) + 7) & ~size_t(7);
        const auto ids_offset = (n + 4ull * p.rows + 7) & ~size_t(7);
        const auto total_pkt = ids_offset + 8ull * p.rows;
        if (s.pool && wk.using_pool && total_pkt <= s.pool_slot_bytes) {
            const unsigned sl = wk.next_slot;
            wk.next_slot ^= 1u;
            if (wk.pending[sl]) {
                ok(hipEventSynchronize(wk.ev[sl]));
                wk.pending[sl] = false;
            }
            uint8_t *hb = wk.h_slot[sl];
            if (p.nbytes) std::memcpy(hb, p.bytes, p.nbytes);
            std::memcpy(hb + aligned, p.ends, 4ull * (p.entries + 1));
            std::memcpy(hb + n, p.codes, 4ull * p.rows);
            std::memcpy(hb + ids_offset, p.positions, 8ull * p.rows);

            uint8_t *db = wk.d_slot[sl];
            ok(hipMemcpyAsync(db, hb, total_pkt, hipMemcpyHostToDevice, wk.stream));
            auto *d_ends = reinterpret_cast<uint32_t *>(db + aligned);
            auto *d_codes = reinterpret_cast<uint32_t *>(db + n);
            auto *d_ids = reinterpret_cast<int64_t *>(db + ids_offset);
            if (Case) {
                normalize_case_keys<<<(p.entries + 255) / 256, 256, 0, wk.stream>>>(db, d_ends, p.entries);
                ok(hipGetLastError());
            }
            if (Minute) {
                normalize_minutes<<<(p.entries + 255) / 256, 256, 0, wk.stream>>>(db, d_ends, p.entries);
                ok(hipGetLastError());
            }
            tqex_compact_packet current = {db, d_ends, d_codes, d_ids, p.nbytes, p.entries, p.rows};
            update_owned<Case><<<(p.rows + 255) / 256, 256, 0, wk.stream>>>(
                current, s.t, s.size - 1, s.pool, s.pool_cap, s.used, s.overflow + w);
            ok(hipGetLastError());
            ok(hipEventRecord(wk.ev[sl], wk.stream));
            wk.pending[sl] = true;
            return TQEX_COMPACT_OK;
        }
        uint8_t *bytes;
        uint32_t *codes;
        int64_t *ids;
        if (Distinct && ids_offset + 8ull * p.rows <= Session::distinct_staging_bytes) {
            // Each synchronous push has exclusive use of its worker slice.
            bytes = s.distinct_staging + w * Session::distinct_staging_bytes;
            codes = reinterpret_cast<uint32_t *>(bytes + n);
            ids = reinterpret_cast<int64_t *>(bytes + ids_offset);
        } else {
            if (n > wk.remaining) {
                size_t slab = std::max<size_t>(n, 8u << 20);
                wk.slab = s.a.alloc<uint8_t>(slab);
                wk.remaining = slab;
            }
            bytes = wk.slab;
            if (!s.pool) {
                wk.slab += n;
                wk.remaining -= n;
            }
            if (p.rows > wk.cap) {
                wk.cap = std::max(p.rows, 32768u);
                wk.codes = s.a.alloc<uint32_t>(wk.cap);
                wk.ids = s.a.alloc<int64_t>(wk.cap);
            }
            codes = wk.codes;
            ids = wk.ids;
        }
        auto ends = reinterpret_cast<uint32_t *>(bytes + aligned);
        tqex_compact_packet current = {bytes, ends, codes, ids, p.nbytes, p.entries, p.rows};
        auto send = [&](auto dst, auto src, size_t n) {
            if (n)
                ok(hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, wk.stream));
        };
        send(bytes, p.bytes, p.nbytes);
        send(ends, p.ends, 4ull * (p.entries + 1));
        if (Case) {
            normalize_case_keys<<<(p.entries+255)/256,256,0,wk.stream>>>(bytes, ends, p.entries);
            ok(hipGetLastError());
        }
        if (Minute) {
            normalize_minutes<<<(p.entries+255)/256,256,0,wk.stream>>>(bytes, ends, p.entries);
            ok(hipGetLastError());
        }
        send(codes, p.codes, 4ull * p.rows);
        send(ids, p.positions, 8ull * p.rows);
        unsigned overflow = 0;
        if (s.pool) {
            update_owned<Case><<<(p.rows + 255) / 256, 256, 0, wk.stream>>>(
                current, s.t, s.size - 1, s.pool, s.pool_cap, s.used, s.overflow + w);
            ok(hipGetLastError());
            ok(hipMemcpyAsync(&overflow, s.overflow + w, sizeof(overflow), hipMemcpyDeviceToHost,
                              wk.stream));
        } else {
            s.hp[b] = current;
            send(s.dp + b, s.hp + b, sizeof(current));
            update<Case, WordHash><<<(p.rows + 255) / 256, 256, 0, wk.stream>>>(s.dp, b, s.t, s.size - 1);
        }
        ok(hipGetLastError());
        ok(hipStreamSynchronize(wk.stream));
        return overflow ? TQEX_COMPACT_RETRY : TQEX_COMPACT_OK;
    } catch (const std::exception &e) {
        if (w < 8 && static_cast<Session *>(opaque)->workers[w].stream) {
            auto sync = hipStreamSynchronize(static_cast<Session *>(opaque)->workers[w].stream);
            if (sync != hipSuccess) {
                snprintf(err, 256, "%s", hipGetErrorString(sync));
                return TQEX_COMPACT_ERROR;
            }
        }
        if (dynamic_cast<const Limit *>(&e) || dynamic_cast<const std::bad_alloc *>(&e))
            return TQEX_COMPACT_RETRY;
        snprintf(err, 256, "%s", e.what());
        return TQEX_COMPACT_ERROR;
    }
}
template<bool Case, bool Distinct = false> int finish_window(void *opaque, unsigned k, unsigned skip, tqex_compact_emit emit, void *ctx, char *err) {
    try {
        auto &s = *static_cast<Session *>(opaque);
        auto &a = s.a;
        for (unsigned i = 0; i < s.nworkers; ++i) {
            if (s.workers[i].using_pool) {
                ok(hipStreamSynchronize(s.workers[i].stream));
                s.workers[i].pending[0] = s.workers[i].pending[1] = false;
            }
        }
        if (s.pool) {
            unsigned ov[8]{};
            ok(hipMemcpy(ov, s.overflow, s.nworkers * sizeof(unsigned), hipMemcpyDeviceToHost));
            for (unsigned i = 0; i < s.nworkers; ++i) {
                if (ov[i]) return TQEX_COMPACT_RETRY;
            }
        }
        auto size = s.size;
        auto table = s.t;
        if (!s.rows.load() || !k)
            return 0;
        if (Distinct) {
            size = 1;
            while (size < s.size && size < 2ULL * s.rows.load()) size *= 2;
            table = a.alloc<Slot>(size);
            ok(hipMemset(table, 0, sizeof(Slot)*size));
            reduce_distinct<<<(s.size+255)/256,256>>>(s.t, s.size, s.pool, table, size-1, s.overflow);
            ok(hipGetLastError());
            unsigned overflow;
            ok(hipMemcpy(&overflow, s.overflow, sizeof(overflow), hipMemcpyDeviceToHost));
            if (overflow) return TQEX_COMPACT_RETRY;
        }
        auto hist = a.alloc<unsigned>(bins);
        ok(hipMemset(hist, 0, bins * 4));
        histogram<<<std::min(512u, (size + 255) / 256), 256>>>(table, size, hist);
        ok(hipGetLastError());
        unsigned hh[bins];
        ok(hipMemcpy(hh, hist, sizeof(hh), hipMemcpyDeviceToHost));
        unsigned threshold = bins - 1, n = 0;
        for (;; --threshold) {
            n += hh[threshold];
            if (n >= k || threshold == 1)
                break;
        }
#ifdef TQEX_FAST_HIP_ONLY
        const unsigned capacity = padded_count(n);
        auto c = a.alloc<tqex_compact_winner>(capacity), sorted = c;
        if (capacity > n) ok(hipMemset(c+n,0,(capacity-n)*sizeof(*c)));
#else
        auto c = a.alloc<tqex_compact_winner>(n);
        auto sorted = a.alloc<tqex_compact_winner>(n);
#endif
        auto cursor = a.alloc<unsigned>(1);
        ok(hipMemset(cursor, 0, 4));
        collect<<<std::min(512u, (size + 255) / 256), 256>>>(table, size, threshold, c, cursor);
        ok(hipGetLastError());
#ifdef TQEX_FAST_HIP_ONLY
        rank_power_of_two(c,capacity,Before{});
#else
#ifdef TQEX_GPU_BACKEND_ROCM
        size_t sz = 0;
        ok(rocprim::merge_sort(nullptr, sz, c, sorted, n, Before{}));
        auto tmp = a.alloc<uint8_t>(sz);
        ok(rocprim::merge_sort(tmp, sz, c, sorted, n, Before{}));
#else
        size_t sz = 0;
        ok(cub::DeviceMergeSort::StableSortKeysCopy(nullptr, sz, c, sorted, n, Before{}));
        auto tmp = a.alloc<uint8_t>(sz);
        ok(cub::DeviceMergeSort::StableSortKeysCopy(tmp, sz, c, sorted, n, Before{}));
#endif
#endif
        const unsigned end = std::min(k, n);
        if (skip >= end) return TQEX_COMPACT_OK;
        std::vector<tqex_compact_winner> winners(end - skip);
        ok(hipMemcpy(winners.data(), sorted + skip, winners.size() * sizeof(tqex_compact_winner),
                     hipMemcpyDeviceToHost));
        std::vector<uint8_t> bytes;
        // Match the grouped executor's 64 MiB selected VARCHAR output budget.
        size_t remaining = 64ULL << 20;
        for (unsigned i = 0; i < winners.size(); ++i) {
            auto v = winners[i];
            if (Distinct) --v.count;
            if (s.pool) {
                unsigned len = v.token >> 32;
                U off = owned_offset(v.token, s.pool_cap > UINT32_MAX);
                if (len != UINT32_MAX) {
                    if (len > remaining || off > s.pool_cap || len > s.pool_cap - off)
                        return TQEX_COMPACT_RETRY;
                    remaining -= len;
                    bytes.resize(len);
                    if (len)
                        ok(hipMemcpy(bytes.data(), s.pool + off, len, hipMemcpyDeviceToHost));
                }
                if (emit(ctx, i, &v, len == UINT32_MAX ? nullptr : bytes.data(), len))
                    throw std::runtime_error("result callback failed");
                continue;
            }
            auto b = (v.token >> 32) - 1;
            unsigned code = v.token;
            if (b >= s.parts.load())
                throw std::runtime_error("invalid batch");
            auto &p = s.hp[b];
            if (code == UINT32_MAX) {
                if (emit(ctx, i, &v, nullptr, UINT32_MAX))
                    throw std::runtime_error("result callback failed");
                continue;
            }
            if (code >= p.entries)
                throw std::runtime_error("invalid code");
            unsigned ends[2];
            ok(hipMemcpy(ends, p.ends + code, sizeof(ends), hipMemcpyDeviceToHost));
            if (ends[1] > p.nbytes || ends[0] > ends[1])
                throw std::runtime_error("invalid offsets");
            size_t length = ends[1] - ends[0];
            if (Case) {
                uint32_t logical;
                ok(hipMemcpy(&logical, p.bytes + ends[0], sizeof(logical), hipMemcpyDeviceToHost));
                if (logical < tqex_compact_case::header || logical > length)
                    throw std::runtime_error("invalid conditional key result");
                length = logical;
            }
            if (length > remaining)
                return TQEX_COMPACT_RETRY;
            remaining -= length;
            bytes.resize(length);
            if (bytes.size())
                ok(hipMemcpy(bytes.data(), p.bytes + ends[0], bytes.size(), hipMemcpyDeviceToHost));
            if (emit(ctx, i, &v, bytes.data(), bytes.size()))
                throw std::runtime_error("result callback failed");
        }
        return 0;
    } catch (const Limit &) {
        return TQEX_COMPACT_RETRY;
    } catch (const std::bad_alloc &) {
        return TQEX_COMPACT_RETRY;
    } catch (const std::exception &e) {
        snprintf(err, 256, "%s", e.what());
        return -1;
    }
}
template<bool Case = false, bool Distinct = false> int finish(void *opaque, unsigned k, tqex_compact_emit emit, void *ctx, char *err) {
    return finish_window<Case, Distinct>(opaque, k, 0, emit, ctx, err);
}
void destroy(void *opaque) {
    delete static_cast<Session *>(opaque);
}
int create_v1(unsigned bound, unsigned workers, uint64_t budget, void **out, char *err) {
    if (bound > (1u << 24)) {
        *out = nullptr;
        snprintf(err, 256, "invalid v1 compact count row bound");
        return TQEX_COMPACT_ERROR;
    }
    return create(bound, workers, budget, out, err);
}
} // namespace streaming
} // namespace
extern "C" int tqex_rocm_compact_count_window_v1(void *opaque, unsigned k, unsigned skip, int conditional,
                                                tqex_compact_emit emit, void *ctx, char *err) {
    return conditional ? streaming::finish_window<true>(opaque, k, skip, emit, ctx, err)
                       : streaming::finish_window<false>(opaque, k, skip, emit, ctx, err);
}
extern "C" const tqex_compact_count_api *tqex_rocm_compact_text_count_v1() {
    static const tqex_compact_count_api api = {
        streaming::create_v1, streaming::push<false, false, false, true>,
        streaming::finish<false>, streaming::destroy};
    return &api;
}
extern "C" const tqex_compact_count_api *tqex_rocm_compact_count_v1() {
    static const tqex_compact_count_api api = {streaming::create_v1, streaming::push,
                                               streaming::finish, streaming::destroy};
    return &api;
}
extern "C" const tqex_compact_count_api *tqex_rocm_compact_count_v2() {
    static const tqex_compact_count_api api = {streaming::create<(1u << 26)>, streaming::push,
                                               streaming::finish, streaming::destroy};
    return &api;
}
extern "C" const tqex_compact_count_api *tqex_rocm_compact_distinct_v1() {
    static const tqex_compact_count_api api = {streaming::create<(1u<<24), true>, streaming::push<false,false,true>,
                                               streaming::finish<false,true>, streaming::destroy};
    return &api;
}

namespace {
__device__ Slice small_slice(tqex_small_text col, unsigned row) {
    if (col.valid && !col.valid[row]) return {nullptr, UINT32_MAX};
    return {col.bytes + col.ends[row], unsigned(col.ends[row+1] - col.ends[row])};
}
__device__ bool small_less(Slice a, Slice b) {
    for (unsigned j = 0; j < a.n && j < b.n; ++j)
        if (a.p[j] != b.p[j]) return a.p[j] < b.p[j];
    return a.n < b.n;
}
__global__ void small_min_count(tqex_small_text keys, tqex_small_text vals, unsigned n,
                                unsigned mask, unsigned *owners, tqex_small_group *groups) {
    const unsigned row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= n) return;
    const auto key = small_slice(keys, row);
    unsigned s = hash(key) & mask;
    for (;;) {
        const unsigned owner = atomicCAS(owners+s, 0u, row+1);
        if (!owner || same(key, small_slice(keys, owner-1))) break;
        s = (s+1) & mask;
    }
    auto &g = groups[s];
    atomicAdd(&g.count, 1u);
    atomicMax(&g.first, ~row);
    const auto val = small_slice(vals, row);
    if (val.n == UINT32_MAX) return;
    unsigned old = atomicCAS(&g.minimum, 0u, row+1);
    while (old && small_less(val, small_slice(vals, old-1))) {
        const unsigned previous = atomicCAS(&g.minimum, old, row+1);
        if (previous == old) break;
        old = previous;
    }
}
struct SmallBefore {
    __host__ __device__ bool operator()(tqex_small_group a, tqex_small_group b) const {
        return a.count != b.count ? a.count > b.count : a.first > b.first;
    }
};
}

extern "C" int tqex_rocm_small_text_min_count_v1(tqex_small_text keys, tqex_small_text vals,
    unsigned rows, unsigned limit, tqex_small_group *out, unsigned *written, char *err) {
    try {
        if (!written || !out || !err) return TQEX_COMPACT_ERROR;
        *written = 0;
        int device = -1;
        ok(hipGetDevice(&device));
        if (device != 0 || !rows || rows > 8192 || limit > 1024) return TQEX_COMPACT_RETRY;
        Arena a;
        a.cap = 32u << 20;
        auto upload = [&](tqex_small_text h) {
            if (!h.ends || (h.nbytes && !h.bytes) || h.ends[0] || h.ends[rows] != h.nbytes ||
                !std::is_sorted(h.ends, h.ends+rows+1)) throw std::invalid_argument("invalid text offsets");
            auto ends = a.alloc<int64_t>(rows+1);
            auto bytes = a.alloc<uint8_t>(h.nbytes);
            ok(hipMemcpy(ends, h.ends, 8ull*(rows+1), hipMemcpyHostToDevice));
            if (h.nbytes) ok(hipMemcpy(bytes,h.bytes,h.nbytes,hipMemcpyHostToDevice));
            uint8_t *valid = nullptr;
            if (h.valid) {
                valid = a.alloc<uint8_t>(rows);
                ok(hipMemcpy(valid,h.valid,rows,hipMemcpyHostToDevice));
            }
            return tqex_small_text{ends,bytes,valid,h.nbytes};
        };
        auto k = upload(keys), v = upload(vals);
        unsigned capacity = 2;
        while (capacity < 2*rows) capacity *= 2;
        auto owners = a.alloc<unsigned>(capacity);
        auto groups = a.alloc<tqex_small_group>(capacity);
#ifdef TQEX_FAST_HIP_ONLY
        auto sorted = groups;
#else
        auto sorted = a.alloc<tqex_small_group>(capacity);
#endif
        ok(hipMemset(owners,0,sizeof(unsigned)*capacity));
        ok(hipMemset(groups,0,sizeof(*groups)*capacity));
        small_min_count<<<(rows+255)/256,256>>>(k,v,rows,capacity-1,owners,groups);
        ok(hipGetLastError());
#ifdef TQEX_FAST_HIP_ONLY
        rank_power_of_two(groups,capacity,SmallBefore{});
#else
#ifdef TQEX_GPU_BACKEND_ROCM
        size_t size = 0;
        ok(rocprim::merge_sort(nullptr,size,groups,sorted,capacity,SmallBefore{}));
        auto tmp = a.alloc<uint8_t>(size);
        ok(rocprim::merge_sort(tmp,size,groups,sorted,capacity,SmallBefore{}));
#else
        size_t size = 0;
        ok(cub::DeviceMergeSort::StableSortKeysCopy(nullptr,size,groups,sorted,capacity,SmallBefore{}));
        auto tmp = a.alloc<uint8_t>(size);
        ok(cub::DeviceMergeSort::StableSortKeysCopy(tmp,size,groups,sorted,capacity,SmallBefore{}));
#endif
#endif
        const unsigned n = std::min(rows,limit);
        ok(hipMemcpy(out,sorted,n*sizeof(*out),hipMemcpyDeviceToHost));
        while (*written < n && out[*written].count) {
            auto &winner = out[(*written)++];
            winner.first = (~winner.first)+1;
        }
        return TQEX_COMPACT_OK;
    } catch (const Limit &) { return TQEX_COMPACT_RETRY; }
    catch (const std::exception &e) { snprintf(err,256,"%s",e.what()); return TQEX_COMPACT_ERROR; }
}
namespace {
constexpr unsigned contains_rows = 65536, contains_bytes = 8u << 20, contains_literal = 64;
struct ContainsWorker {
    Arena arena;
    uint8_t *bytes, *flags, *valid;
    int64_t *ends;
    ContainsWorker() {
        arena.cap = 10u << 20;
        bytes = arena.alloc<uint8_t>(contains_bytes);
        flags = arena.alloc<uint8_t>(contains_rows);
        valid = arena.alloc<uint8_t>(contains_rows);
        ends = arena.alloc<int64_t>(contains_rows + 1);
    }
};

template<class Input> __global__ void literal_contains(Input input, unsigned rows, tqex_literal::Pattern pattern,
                                 uint8_t *match) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    match[r] = 0;
    if (input.valid && !input.valid[r]) return;
    const auto begin = input.ends[r], end = input.ends[r + 1];
    if (end > begin) match[r] = tqex_literal::Contains(pattern, input.bytes + begin, static_cast<unsigned>(end - begin));
}

int contains_match(void **opaque, tqex_small_text input, unsigned rows, const uint8_t *needle,
                   unsigned length, uint8_t *match, char *error) {
    auto stream = hipStreamPerThread;
    try {
        if (!rows || rows > contains_rows || input.nbytes > contains_bytes || !length || length > contains_literal)
            return TQEX_COMPACT_RETRY;
        if (!opaque || !input.ends || !needle || !match || (input.nbytes && !input.bytes) ||
            input.ends[0] || input.ends[rows] != input.nbytes || !std::is_sorted(input.ends, input.ends + rows + 1))
            throw std::invalid_argument("invalid contains packet");
        ok(hipSetDevice(0));
        if (!*opaque) *opaque = new ContainsWorker;
        auto &w = *static_cast<ContainsWorker *>(*opaque);
        auto send = [&](void *out, const void *in, size_t size) {
            if (size) ok(hipMemcpyAsync(out, in, size, hipMemcpyHostToDevice, stream));
        };
        send(w.bytes, input.bytes, input.nbytes);
        send(w.ends, input.ends, sizeof(int64_t) * (rows + 1));
        if (input.valid) send(w.valid, input.valid, rows);
        const auto pattern = tqex_literal::Prepare(needle, length);
        tqex_small_text device_input{w.ends, w.bytes, input.valid ? w.valid : nullptr, input.nbytes};
        literal_contains<<<(rows + 255) / 256, 256, 0, stream>>>(device_input, rows, pattern, w.flags);
        ok(hipGetLastError());
        ok(hipMemcpyAsync(match, w.flags, rows, hipMemcpyDeviceToHost, stream));
        ok(hipStreamSynchronize(stream));
        return TQEX_COMPACT_OK;
    } catch (const std::exception &e) {
        if (hipStreamSynchronize(stream) == hipSuccess && dynamic_cast<const Limit *>(&e)) return TQEX_COMPACT_RETRY;
        std::snprintf(error, 256, "%s", e.what());
        return TQEX_COMPACT_ERROR;
    }
}

void contains_destroy(void *worker) { delete static_cast<ContainsWorker *>(worker); }
}

extern "C" const tqex_text_contains_api *tqex_rocm_text_contains_v1() {
    static const tqex_text_contains_api api{contains_match, contains_destroy};
    return &api;
}

extern "C" const tqex_async_contains_api *tqex_rocm_async_contains_v1() {
    return tqex_async_contains::GetApi();
}

extern "C" const tqex_compact_count_api *tqex_rocm_compact_minute_count_v1() {
    static const tqex_compact_count_api api = {streaming::create<(1u << 27)>, streaming::push<true>,
                                               streaming::finish, streaming::destroy};
    return &api;
}
extern "C" const tqex_compact_count_api *tqex_rocm_compact_case_count_v1() {
    static const tqex_compact_count_api api = {streaming::create, streaming::push<false, true>,
                                               streaming::finish<true>, streaming::destroy};
    return &api;
}
