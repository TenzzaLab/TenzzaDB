// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_int_distinct_api.hpp"
#include <cstdint>
#include <hip/hip_runtime.h>

namespace integer_distinct {
using U64 = unsigned long long;
using tqex_int_distinct::Group;
struct Table {
    Group *groups;
    unsigned *owners;
    U64 *values;
    unsigned *retry;
    unsigned ng, np; // power-of-two capacities
};
struct Packet {
    const int32_t *keys;
    const int64_t *values;
    const int16_t *sum, *avg;
    const uint8_t *valid; // optional: bits 0..3 for key, distinct, sum, avg
    unsigned n;
};
__device__ inline U64 Mix(U64 x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
template <bool Extras> __global__ void Update(Table t, Packet p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n)
        return;
    unsigned valid = p.valid ? p.valid[i] : 15;
    U64 key = (valid & 1) ? U64(uint32_t(p.keys[i])) + 1 : 0x100000001ULL;
    unsigned g = Mix(key) & (t.ng - 1);
    for (unsigned j = 0;; ++j, g = (g + 1) & (t.ng - 1)) {
        if (j == t.ng || j == 256) {
            atomicExch(t.retry, 1u);
            return;
        }
        U64 old = atomicCAS(&t.groups[g].key, 0ULL, key);
        if (!old || old == key)
            break;
    }
    Group &out = t.groups[g];
    if constexpr (Extras) {
        atomicAdd(&out.rows, 1u);
        if (p.sum && (valid & 4)) {
            atomicAdd(&out.sum, U64(int64_t(p.sum[i])));
            atomicAdd(&out.sum_n, 1u);
        }
        if (p.avg && (valid & 8)) {
            atomicAdd(&out.avg_sum, U64(int64_t(p.avg[i])));
            atomicAdd(&out.avg_n, 1u);
        }
    }
    if (!(valid & 2))
        return;
    U64 v = U64(p.values[i]);
    if (!v) {
        if (!atomicExch(&out.has_zero, 1u))
            atomicAdd(&out.distinct, 1u);
        return;
    }
    unsigned h = Mix(v ^ Mix(key)) & (t.np - 1);
    for (unsigned j = 0; j < t.np && j < 256; ++j, h = (h + 1) & (t.np - 1)) {
        // Both claims are monotonic. A thread may fill a slot claimed by another
        // lane for the same group; only the winner of the value CAS counts it.
        unsigned owner = atomicCAS(t.owners + h, 0u, g + 1);
        if (owner && owner != g + 1)
            continue;
        U64 prev = atomicCAS(t.values + h, 0ULL, v);
        if (!prev)
            atomicAdd(&out.distinct, 1u);
        if (!prev || prev == v)
            return;
    }
    atomicExch(t.retry, 1u);
}
} // namespace integer_distinct
