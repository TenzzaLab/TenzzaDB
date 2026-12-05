// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_int_distinct_api.hpp"
#include <cstdint>
#include "tqex_gpu_compat.hpp"

namespace integer_distinct {
using U64 = unsigned long long;
using tqex_int_distinct::Group;
constexpr U64 kEmptyKey = 0x8000000000000000ULL; // INT64_MIN (handled in dedicated slot ng)

struct Table {
    Group *groups;   // size ng + 2: [0..ng-1]=open-addr, [ng]=INT64_MIN, [ng+1]=NULL
    unsigned *owners;
    U64 *values;
    unsigned *retry;
    unsigned ng, np; // power-of-two capacities
};

struct Packet {
    const int64_t *keys;
    const int64_t *values;
    const int64_t *sum, *avg;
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

static __global__ void InitGroups(Group *groups, unsigned total_slots) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_slots) {
        groups[i] = Group{};
        groups[i].key = static_cast<int64_t>(kEmptyKey);
    }
}

template <bool Extras> __global__ void Update(Table t, Packet p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n)
        return;
    unsigned valid = p.valid ? p.valid[i] : 15u;
    unsigned g = 0;
    U64 key_hash_seed = 0;
    if (!(valid & 1u)) {
        g = t.ng + 1u;
        atomicOr(&t.groups[g].occupied, 3u); // occupied | is_null
        key_hash_seed = 0xD6E8FEB86659FD93ULL;
    } else {
        const U64 uk = static_cast<U64>(p.keys[i]);
        key_hash_seed = Mix(uk ^ 0x9E3779B97F4A7C15ULL);
        if (uk == kEmptyKey) {
            g = t.ng;
            atomicOr(&t.groups[g].occupied, 1u);
        } else {
            g = static_cast<unsigned>(key_hash_seed) & (t.ng - 1u);
            for (unsigned j = 0;; ++j, g = (g + 1u) & (t.ng - 1u)) {
                if (j == t.ng || j == 256u) {
                    atomicExch(t.retry, 1u);
                    return;
                }
                const U64 cur = static_cast<U64>(t.groups[g].key);
                if (cur == uk)
                    break;
                if (cur == kEmptyKey) {
                    U64 old = atomicCAS(reinterpret_cast<U64 *>(&t.groups[g].key), kEmptyKey, uk);
                    if (old == kEmptyKey) {
                        atomicOr(&t.groups[g].occupied, 1u);
                        break;
                    }
                    if (old == uk)
                        break;
                }
            }
        }
    }
    Group &out = t.groups[g];
    if constexpr (Extras) {
        atomicAdd(&out.rows, 1u);
        if (p.sum && (valid & 4u)) {
            atomicAdd(&out.sum, static_cast<U64>(p.sum[i]));
            atomicAdd(&out.sum_n, 1u);
        }
        if (p.avg && (valid & 8u)) {
            atomicAdd(&out.avg_sum, static_cast<U64>(p.avg[i]));
            atomicAdd(&out.avg_n, 1u);
        }
    }
    if (!(valid & 2u))
        return;
    U64 v = static_cast<U64>(p.values[i]);
    if (!v) {
        if (!atomicExch(&out.has_zero, 1u))
            atomicAdd(&out.distinct, 1u);
        return;
    }
    const unsigned owner_tag = g + 1u;
    unsigned h = static_cast<unsigned>(Mix(v ^ key_hash_seed)) & (t.np - 1u);
    for (unsigned j = 0; j < t.np && j < 256u; ++j, h = (h + 1u) & (t.np - 1u)) {
        const unsigned cur_owner = t.owners[h];
        if (cur_owner == owner_tag && t.values[h] == v)
            return;
        if (cur_owner != 0u && cur_owner != owner_tag)
            continue;
        unsigned owner = cur_owner ? cur_owner : atomicCAS(t.owners + h, 0u, owner_tag);
        if (owner && owner != owner_tag)
            continue;
        const U64 cur_val = t.values[h];
        if (cur_val == v)
            return;
        if (cur_val == 0ULL) {
            U64 prev = atomicCAS(t.values + h, 0ULL, v);
            if (!prev)
                atomicAdd(&out.distinct, 1u);
            if (!prev || prev == v)
                return;
        }
    }
    atomicExch(t.retry, 1u);
}
} // namespace integer_distinct
