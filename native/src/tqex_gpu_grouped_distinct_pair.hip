// SPDX-License-Identifier: Apache-2.0
// Resident GPU TCR Operators: Fixed Grouped Distinct + Pair Heavy-Hitter Aggregation
// for general SQL grouped distinct and two-key heavy-hitter aggregate queries.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero spin-waits, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

namespace tqex_gpu_store_internal {

namespace {

constexpr uint32_t kPairMaxCands = 16384u;
constexpr uint32_t kInlineMaxBatch = 256u;
constexpr uint64_t kInlineMaxSubCapPerGroup = 1ULL << 24;
constexpr uint64_t kInlineMaxSubCapTotal = 1ULL << 26;

static_assert(static_cast<int16_t>(0xFFFFu) == static_cast<int16_t>(-1),
              "Two's complement int16_t required for 0xFF memset to -1");

// ============================================================================
// 1. Resident Fixed Grouped Distinct + Optional SUM/AVG
// ============================================================================

template <bool HasSum, bool HasAvg>
__global__ void ResDenseGroupStatsKernel(
    const void *__restrict__ key_data, uint8_t key_w, const uint8_t *__restrict__ key_valid,
    int64_t min_key, uint32_t span,
    const void *__restrict__ sum_data, uint8_t sum_w, const uint8_t *__restrict__ sum_valid,
    const void *__restrict__ avg_data, uint8_t avg_w, const uint8_t *__restrict__ avg_valid,
    uint64_t n,
    uint64_t *__restrict__ d_rows,
    int64_t *__restrict__ d_sum_hi, int64_t *__restrict__ d_sum_lo, uint64_t *__restrict__ d_sum_n,
    int64_t *__restrict__ d_avg_hi, int64_t *__restrict__ d_avg_lo, uint64_t *__restrict__ d_avg_n) {
    // Contiguous-per-block coalesced range (256-aligned chunk) with 1-slot register combiner
    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (n + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= n) return;
    const uint64_t blk_end = (blk_start + chunk < n) ? (blk_start + chunk) : n;

    uint32_t cur_slot = 0xFFFFFFFFu;
    uint64_t acc_rows = 0ULL;
    int64_t acc_sum_hi = 0LL, acc_sum_lo = 0LL;
    uint64_t acc_sum_n = 0ULL;
    int64_t acc_avg_hi = 0LL, acc_avg_lo = 0LL;
    uint64_t acc_avg_n = 0ULL;

    for (uint64_t i = blk_start + threadIdx.x; i < blk_end; i += 256ULL) {
        const uint32_t slot = (!key_valid || key_valid[i] != 0u)
                                  ? static_cast<uint32_t>(
                                        static_cast<uint64_t>(ReadFixedValDev(key_data, key_w, i)) -
                                        static_cast<uint64_t>(min_key))
                                  : span;
        if (slot != cur_slot) {
            if (cur_slot != 0xFFFFFFFFu) {
                atomicAdd(reinterpret_cast<U64 *>(d_rows + cur_slot), static_cast<U64>(acc_rows));
                if constexpr (HasSum) {
                    if (acc_sum_hi != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(d_sum_hi + cur_slot),
                                  static_cast<U64>(acc_sum_hi));
                    }
                    if (acc_sum_lo != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(d_sum_lo + cur_slot),
                                  static_cast<U64>(acc_sum_lo));
                    }
                    if (d_sum_n && acc_sum_n != 0ULL) {
                        atomicAdd(reinterpret_cast<U64 *>(d_sum_n + cur_slot),
                                  static_cast<U64>(acc_sum_n));
                    }
                }
                if constexpr (HasAvg) {
                    if (acc_avg_hi != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(d_avg_hi + cur_slot),
                                  static_cast<U64>(acc_avg_hi));
                    }
                    if (acc_avg_lo != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(d_avg_lo + cur_slot),
                                  static_cast<U64>(acc_avg_lo));
                    }
                    if (d_avg_n && acc_avg_n != 0ULL) {
                        atomicAdd(reinterpret_cast<U64 *>(d_avg_n + cur_slot),
                                  static_cast<U64>(acc_avg_n));
                    }
                }
            }
            cur_slot = slot;
            acc_rows = 0ULL;
            acc_sum_hi = 0LL;
            acc_sum_lo = 0LL;
            acc_sum_n = 0ULL;
            acc_avg_hi = 0LL;
            acc_avg_lo = 0LL;
            acc_avg_n = 0ULL;
        }
        ++acc_rows;
        if constexpr (HasSum) {
            if (!sum_valid || sum_valid[i] != 0u) {
                const int64_t sv = ReadFixedValDev(sum_data, sum_w, i);
                const int64_t lo = sv & 0xFFFFFFFFLL;
                acc_sum_hi += (sv - lo) >> 32;
                acc_sum_lo += lo;
                if (d_sum_n) ++acc_sum_n;
            }
        }
        if constexpr (HasAvg) {
            if (!avg_valid || avg_valid[i] != 0u) {
                const int64_t av = ReadFixedValDev(avg_data, avg_w, i);
                const int64_t lo = av & 0xFFFFFFFFLL;
                acc_avg_hi += (av - lo) >> 32;
                acc_avg_lo += lo;
                if (d_avg_n) ++acc_avg_n;
            }
        }
    }

    if (cur_slot != 0xFFFFFFFFu) {
        atomicAdd(reinterpret_cast<U64 *>(d_rows + cur_slot), static_cast<U64>(acc_rows));
        if constexpr (HasSum) {
            if (acc_sum_hi != 0LL) {
                atomicAdd(reinterpret_cast<U64 *>(d_sum_hi + cur_slot),
                          static_cast<U64>(acc_sum_hi));
            }
            if (acc_sum_lo != 0LL) {
                atomicAdd(reinterpret_cast<U64 *>(d_sum_lo + cur_slot),
                          static_cast<U64>(acc_sum_lo));
            }
            if (d_sum_n && acc_sum_n != 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(d_sum_n + cur_slot),
                          static_cast<U64>(acc_sum_n));
            }
        }
        if constexpr (HasAvg) {
            if (acc_avg_hi != 0LL) {
                atomicAdd(reinterpret_cast<U64 *>(d_avg_hi + cur_slot),
                          static_cast<U64>(acc_avg_hi));
            }
            if (acc_avg_lo != 0LL) {
                atomicAdd(reinterpret_cast<U64 *>(d_avg_lo + cur_slot),
                          static_cast<U64>(acc_avg_lo));
            }
            if (d_avg_n && acc_avg_n != 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(d_avg_n + cur_slot),
                          static_cast<U64>(acc_avg_n));
            }
        }
    }
}

// Inline-value per-group open-addressing distinct counter (ZERO owner_row chases, 1 DRAM access/probe).
// Portable NVIDIA CUDA + AMD ROCm HIP: blockDim.x == 256, num_w <= 256, spin-free single 64-bit CAS.
__global__ void ResTopGroupsInlineDistinctKernel(
    const void *__restrict__ key_data, uint8_t key_w, const uint8_t *__restrict__ key_valid,
    int64_t min_key, uint32_t span,
    const void *__restrict__ dist_data, uint8_t dist_w, const uint8_t *__restrict__ dist_valid,
    const int16_t *__restrict__ d_slot_to_w,
    const uint32_t *__restrict__ d_sub_off,
    const uint32_t *__restrict__ d_sub_cap,
    uint32_t num_w,
    uint64_t n,
    uint64_t *__restrict__ d_val_sets,
    uint64_t *__restrict__ d_w_dist,
    uint32_t *__restrict__ d_zero_seen,
    uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t sh_off[kInlineMaxBatch];
    __shared__ uint32_t sh_cap[kInlineMaxBatch];
    __shared__ uint32_t sh_dist[kInlineMaxBatch];
    __shared__ uint32_t sh_zero[kInlineMaxBatch];

    if (threadIdx.x < num_w) {
        sh_off[threadIdx.x] = d_sub_off[threadIdx.x];
        sh_cap[threadIdx.x] = d_sub_cap[threadIdx.x];
        sh_dist[threadIdx.x] = 0u;
        sh_zero[threadIdx.x] = 0u;
    }
    __syncthreads();

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (n + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= n) return;
    const uint64_t blk_end = (blk_start + chunk < n) ? (blk_start + chunk) : n;

    uint32_t last_wu = 0xFFFFFFFFu;
    uint64_t last_uv = 0ULL;

    for (uint64_t i = blk_start + threadIdx.x; i < blk_end; i += 256ULL) {
        const uint32_t slot = (!key_valid || key_valid[i] != 0u)
                                  ? static_cast<uint32_t>(
                                        static_cast<uint64_t>(ReadFixedValDev(key_data, key_w, i)) -
                                        static_cast<uint64_t>(min_key))
                                  : span;
        const int16_t w = d_slot_to_w[slot];
        if (w < 0) continue;

        if (dist_valid && dist_valid[i] == 0u) continue;
        const uint64_t uv = static_cast<uint64_t>(ReadFixedValDev(dist_data, dist_w, i));
        const uint32_t wu = static_cast<uint32_t>(w);

        if (wu == last_wu && uv == last_uv) continue;
        last_wu = wu;
        last_uv = uv;

        if (uv == 0ULL) {
            if (sh_zero[wu] == 0u) {
                atomicOr(sh_zero + wu, 1u);
            }
            continue;
        }

        const uint32_t cap = sh_cap[wu];
        uint64_t *__restrict__ set_ptr = d_val_sets + static_cast<size_t>(sh_off[wu]);
        uint32_t pos = static_cast<uint32_t>(
            (static_cast<uint64_t>(MixU64To32(uv)) * static_cast<uint64_t>(cap)) >> 32);
        const uint32_t max_probes = (cap < 1024u) ? cap : 1024u;

        bool done = false;
        for (uint32_t p = 0u; p < max_probes; ++p) {
            // Slots transition 0 -> uv once and never change: L1-cached read is safe;
            // atomicCAS handles stale 0 coherently at L2.
            const uint64_t cur = set_ptr[pos];
            if (cur == uv) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(set_ptr + pos),
                              static_cast<U64>(0ULL), static_cast<U64>(uv)));
                if (prev == 0ULL) {
                    atomicAdd(sh_dist + wu, 1u);
                    done = true;
                    break;
                }
                if (prev == uv) {
                    done = true;
                    break;
                }
            }
            if (++pos == cap) pos = 0u;
        }
        if (!done) {
            atomicOr(d_retry, 1u);
        }
    }

    __syncthreads();
    if (threadIdx.x < num_w) {
        if (sh_dist[threadIdx.x] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_w_dist + threadIdx.x),
                      static_cast<U64>(sh_dist[threadIdx.x]));
        }
        if (sh_zero[threadIdx.x] != 0u) {
            atomicOr(d_zero_seen + threadIdx.x, 1u);
        }
    }
}

// General fallback: spin-free zero-copy (group_slot, distinct_val) deduplication using resident columns.
template <bool UseTopMask>
__global__ void ResFixedGroupDistInsertKernel(
    const void *__restrict__ key_data, uint8_t key_w, const uint8_t *__restrict__ key_valid,
    int64_t min_key, uint32_t span,
    const void *__restrict__ dist_data, uint8_t dist_w, const uint8_t *__restrict__ dist_valid,
    const uint32_t *__restrict__ in_top_bits,
    uint64_t n,
    uint32_t *__restrict__ d_owners, uint32_t mask,
    uint64_t *__restrict__ d_dist,
    uint32_t *__restrict__ d_retry) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
        const uint32_t slot = (!key_valid || key_valid[i] != 0u)
                                  ? static_cast<uint32_t>(
                                        static_cast<uint64_t>(ReadFixedValDev(key_data, key_w, i)) -
                                        static_cast<uint64_t>(min_key))
                                  : span;
        if constexpr (UseTopMask) {
            if ((in_top_bits[slot >> 5] & (1u << (slot & 31u))) == 0u) continue;
        }
        if (dist_valid && dist_valid[i] == 0u) continue;
        const int64_t dv = ReadFixedValDev(dist_data, dist_w, i);
        const uint32_t base = MixPairHash1(static_cast<int64_t>(slot), dv, 3u) & mask;

        bool done = false;
        for (uint32_t p = 0u; p < 512u; ++p) {
            const uint32_t s = (base + p) & mask;
            uint32_t cur =
                __hip_atomic_load(d_owners + s, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0u) {
                const uint32_t prev =
                    atomicCAS(d_owners + s, 0u, static_cast<uint32_t>(i + 1ULL));
                if (prev == 0u) {
                    atomicAdd(reinterpret_cast<U64 *>(d_dist + slot), 1ULL);
                    done = true;
                    break;
                }
                cur = prev;
            }
            const uint32_t o = cur - 1u;
            const uint32_t oslot =
                (!key_valid || key_valid[o] != 0u)
                    ? static_cast<uint32_t>(
                          static_cast<uint64_t>(ReadFixedValDev(key_data, key_w, o)) -
                          static_cast<uint64_t>(min_key))
                    : span;
            if (oslot == slot && ReadFixedValDev(dist_data, dist_w, o) == dv) {
                done = true;
                break;
            }
        }
        if (!done) {
            atomicOr(d_retry, 1u);
        }
    }
}

__global__ void ResIntDistinctGatherKernel(
    const uint32_t *__restrict__ slots, uint32_t num_slots,
    int64_t min_key, uint32_t span,
    const uint64_t *__restrict__ d_rows, const uint64_t *__restrict__ d_dist,
    const int64_t *__restrict__ d_sum_hi, const int64_t *__restrict__ d_sum_lo,
    const uint64_t *__restrict__ d_sum_n,
    const int64_t *__restrict__ d_avg_hi, const int64_t *__restrict__ d_avg_lo,
    const uint64_t *__restrict__ d_avg_n,
    ResIntDistinctRow *__restrict__ out) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= num_slots) return;
    const uint32_t s = slots[i];
    ResIntDistinctRow r{};
    if (s == span) {
        r.key = 0;
        r.key_is_null = 1;
    } else {
        r.key = static_cast<int64_t>(static_cast<uint64_t>(min_key) + static_cast<uint64_t>(s));
        r.key_is_null = 0;
    }
    r.rows = d_rows[s];
    r.distinct = d_dist ? d_dist[s] : 0ULL;
    if (d_sum_n) {
        r.sum_hi = d_sum_hi[s];
        r.sum_lo = d_sum_lo[s];
        r.sum_n = d_sum_n[s];
    }
    if (d_avg_n) {
        r.avg_sum_hi = d_avg_hi[s];
        r.avg_sum_lo = d_avg_lo[s];
        r.avg_n = d_avg_n[s];
    }
    out[i] = r;
}

// ============================================================================
// 2. Resident 2-Stage Bloom + Spin-Free Pair Heavy-Hitter Aggregation
// ============================================================================

enum PairDomainMode : int32_t {
    DOM_ALL = 0,
    DOM_SPARSE_IDS = 1,
    DOM_DENSE_DICT_CODES = 2,
    DOM_DENSE_ROW_LEN = 3,
};

struct ResPairSlot {
    uint64_t owner_and_tag; // low 32 = owner_row + 1 (0 = empty), high 32 = 32-bit hash tag
    uint64_t count;
    int64_t sum_hi;
    int64_t sum_lo;
    uint64_t sum_n;
    int64_t avg_hi;
    int64_t avg_lo;
    uint64_t avg_n;
};
static_assert(sizeof(ResPairSlot) == 64u, "ResPairSlot must be 64 bytes");

template <int DomMode>
__device__ __forceinline__ bool ResolvePairDomainRow(
    uint64_t t,
    const uint32_t *__restrict__ ne_row_ids,
    const uint32_t *__restrict__ dict_codes,
    const uint16_t *__restrict__ row_len,
    uint32_t &rid_out) {
    if constexpr (DomMode == DOM_ALL) {
        rid_out = static_cast<uint32_t>(t);
        return true;
    } else if constexpr (DomMode == DOM_SPARSE_IDS) {
        rid_out = ne_row_ids[t];
        return true;
    } else if constexpr (DomMode == DOM_DENSE_DICT_CODES) {
        const uint32_t code = dict_codes[t];
        if (code == 0u || code == 0xFFFFFFFFu) return false;
        rid_out = static_cast<uint32_t>(t);
        return true;
    } else {
        const uint16_t rl = row_len[t];
        if (rl == 0u || rl == 0xFFFFu) return false;
        rid_out = static_cast<uint32_t>(t);
        return true;
    }
}

// Independent Level-2 pair hash functions for Cascaded L2-Resident Blocked Bloom
__device__ __forceinline__ uint32_t MixPairHash3(int64_t k0, int64_t k1, uint32_t kv) {
    uint64_t x = (static_cast<uint64_t>(k0) ^ 0xA0761D6478BD642FULL) * 0xE7037ED1A0B428DBULL;
    uint64_t y = (static_cast<uint64_t>(k1) ^ 0x8EBC6AF09C88C6E3ULL ^
                  (static_cast<uint64_t>(kv & 3u) << 40)) * 0x589965CC75374CC3ULL;
    x ^= (x >> 31) ^ y;
    x *= 0x94D049BB133111EBULL;
    return static_cast<uint32_t>(x ^ (x >> 32));
}

__device__ __forceinline__ uint32_t MixPairHash4(int64_t k0, int64_t k1, uint32_t kv) {
    uint64_t x = (static_cast<uint64_t>(k1) ^ 0x2545F4914F6CDD1DULL) * 0xBF58476D1CE4E5B9ULL;
    uint64_t y = (static_cast<uint64_t>(k0) ^ 0x369DEA0F31A53F85ULL ^
                  (static_cast<uint64_t>(kv & 3u) << 45)) * 0xD6E8FEB86659FD93ULL;
    x ^= (x >> 29) ^ (y >> 17) ^ y;
    x *= 0xCFEE444D8B59A89BULL;
    return static_cast<uint32_t>(x ^ (x >> 31));
}

// Blocked 64-bit 2-stage Bloom helper: maps (k0, k1, kv) to 1 single 64-bit word.
// Level 1 uses (MixPairHash1, MixPairHash2) with k=2 distinct bits;
// Level 2 uses independent (MixPairHash3, MixPairHash4) with k=3 distinct bits.
template <int Level>
__device__ __forceinline__ void CalcPairBloomSlot(int64_t k0, int64_t k1, uint32_t kv,
                                                  uint32_t bloom_word_mask,
                                                  uint32_t &word_idx, uint64_t &bit_mask,
                                                  uint32_t &h1_out, uint32_t &h2_out) {
    const uint32_t h1 = (Level == 1) ? MixPairHash1(k0, k1, kv) : MixPairHash3(k0, k1, kv);
    const uint32_t h2 = (Level == 1) ? MixPairHash2(k0, k1, kv) : MixPairHash4(k0, k1, kv);
    word_idx = h1 & bloom_word_mask;
    if constexpr (Level == 1) {
        const uint32_t b1 = h2 & 63u;
        uint32_t d = (h2 >> 6) & 63u;
        if (d == 0u) d = 1u;
        const uint32_t b2 = (b1 + d) & 63u;
        bit_mask = (1ULL << b1) | (1ULL << b2);
    } else {
        // d1 in [1..16], d2 in [1..32] => d1 + d2 in [2..48] < 64 => 3 guaranteed distinct bits
        const uint32_t b1 = h2 & 63u;
        const uint32_t d1 = ((h2 >> 6) & 15u) + 1u;
        const uint32_t d2 = ((h2 >> 10) & 31u) + 1u;
        const uint32_t b2 = (b1 + d1) & 63u;
        const uint32_t b3 = (b2 + d2) & 63u;
        bit_mask = (1ULL << b1) | (1ULL << b2) | (1ULL << b3);
    }
    h1_out = h1;
    h2_out = h2;
}

template <int DomMode, int Level>
__global__ void ResPairBloomMarkKernel(
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    const uint32_t *__restrict__ ne_row_ids,
    const uint32_t *__restrict__ dict_codes,
    const uint16_t *__restrict__ row_len,
    uint64_t dom_len,
    uint64_t *__restrict__ bloom_a, uint64_t *__restrict__ bloom_b,
    uint32_t bloom_word_mask) {
    for (uint64_t t = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x; t < dom_len;
         t += static_cast<uint64_t>(gridDim.x) * 256ULL) {
        uint32_t rid = 0u;
        if (!ResolvePairDomainRow<DomMode>(t, ne_row_ids, dict_codes, row_len, rid)) continue;

        const uint32_t kv = (k0_valid ? (k0_valid[rid] ? 1u : 0u) : 1u) |
                            (k1_valid ? (k1_valid[rid] ? 2u : 0u) : 2u);
        const int64_t k0 = (kv & 1u) ? ReadFixedValDev(k0_data, k0_w, rid) : 0LL;
        const int64_t k1 = (kv & 2u) ? ReadFixedValDev(k1_data, k1_w, rid) : 0LL;

        uint32_t widx = 0u, h1 = 0u, h2 = 0u;
        uint64_t mask = 0ULL;
        CalcPairBloomSlot<Level>(k0, k1, kv, bloom_word_mask, widx, mask, h1, h2);

        const uint64_t cur_a = bloom_a[widx];
        if ((cur_a & mask) == mask) {
            if ((bloom_b[widx] & mask) != mask) {
                atomicOr(reinterpret_cast<U64 *>(bloom_b + widx), static_cast<U64>(mask));
            }
        } else {
            const uint64_t prev_a = static_cast<uint64_t>(
                atomicOr(reinterpret_cast<U64 *>(bloom_a + widx), static_cast<U64>(mask)));
            const uint64_t dup = prev_a & mask;
            if (dup != 0ULL && (bloom_b[widx] & dup) != dup) {
                atomicOr(reinterpret_cast<U64 *>(bloom_b + widx), static_cast<U64>(dup));
            }
        }
    }
}

// Stage 2A (Cascaded L2 Bloom): compact Level-1 surviving row IDs with SMEM-coalesced block writes,
// and capture up to `window` guaranteed exact count==1 rows from !in_bloom_b1 for free!
template <int DomMode>
__global__ void ResPairCascadeCompactKernel(
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    const void *__restrict__ sum_data, uint8_t sum_w, const uint8_t *__restrict__ sum_valid,
    const void *__restrict__ avg_data, uint8_t avg_w, const uint8_t *__restrict__ avg_valid,
    const uint32_t *__restrict__ ne_row_ids,
    const uint32_t *__restrict__ dict_codes,
    const uint16_t *__restrict__ row_len,
    uint64_t dom_len,
    const uint64_t *__restrict__ bloom_b1, uint32_t bloom_word_mask,
    uint32_t window,
    uint32_t *__restrict__ out_surv_rids, uint32_t *__restrict__ d_surv_cnt,
    ResPairAggRow *__restrict__ out_l1_ones, uint32_t *__restrict__ d_l1_ones_cnt) {
    __shared__ uint32_t s_buf[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;
    __shared__ uint32_t s_need_ones;

    const uint32_t tx = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t base_t = static_cast<uint64_t>(blockIdx.x) * 256ULL; base_t < dom_len;
         base_t += stride) {
        if (tx == 0u) {
            s_cnt = 0u;
            s_need_ones =
                (__hip_atomic_load(d_l1_ones_cnt, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) <
                 window)
                    ? 1u
                    : 0u;
        }
        __syncthreads();

        const uint64_t t = base_t + tx;
        uint32_t rid = 0u;
        if (t < dom_len && ResolvePairDomainRow<DomMode>(t, ne_row_ids, dict_codes, row_len, rid)) {
            const uint32_t kv = (k0_valid ? (k0_valid[rid] ? 1u : 0u) : 1u) |
                                (k1_valid ? (k1_valid[rid] ? 2u : 0u) : 2u);
            const int64_t k0 = (kv & 1u) ? ReadFixedValDev(k0_data, k0_w, rid) : 0LL;
            const int64_t k1 = (kv & 2u) ? ReadFixedValDev(k1_data, k1_w, rid) : 0LL;

            uint32_t widx = 0u, h1 = 0u, h2 = 0u;
            uint64_t mask = 0ULL;
            CalcPairBloomSlot<1>(k0, k1, kv, bloom_word_mask, widx, mask, h1, h2);
            if ((bloom_b1[widx] & mask) == mask) {
                const uint32_t lp = atomicAdd(&s_cnt, 1u);
                s_buf[lp] = rid;
            } else if (s_need_ones != 0u) {
                const uint32_t pos = atomicAdd(d_l1_ones_cnt, 1u);
                if (pos < window) {
                    ResPairAggRow r{};
                    r.key0 = k0;
                    r.key1 = k1;
                    r.count = 1ULL;
                    if (sum_data && (!sum_valid || sum_valid[rid] != 0u)) {
                        const int64_t sv = ReadFixedValDev(sum_data, sum_w, rid);
                        const int64_t lo = sv & 0xFFFFFFFFLL;
                        r.sum_hi = (sv - lo) >> 32;
                        r.sum_lo = lo;
                        r.sum_n = 1ULL;
                    }
                    if (avg_data && (!avg_valid || avg_valid[rid] != 0u)) {
                        const int64_t av = ReadFixedValDev(avg_data, avg_w, rid);
                        const int64_t lo = av & 0xFFFFFFFFLL;
                        r.avg_sum_hi = (av - lo) >> 32;
                        r.avg_sum_lo = lo;
                        r.avg_n = 1ULL;
                    }
                    r.key_valid_mask = static_cast<uint8_t>(kv);
                    out_l1_ones[pos] = r;
                }
            }
        }

        __syncthreads();
        const uint32_t cnt = s_cnt;
        if (cnt > 0u) {
            if (tx == 0u) {
                s_base = atomicAdd(d_surv_cnt, cnt);
            }
            __syncthreads();
            if (tx < cnt) {
                out_surv_rids[s_base + tx] = s_buf[tx];
            }
        }
        __syncthreads();
    }
}

template <int DomMode, bool UseBloom, int Level>
__global__ void ResPairHeavyInsertKernel(
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    const void *__restrict__ sum_data, uint8_t sum_w, const uint8_t *__restrict__ sum_valid,
    const void *__restrict__ avg_data, uint8_t avg_w, const uint8_t *__restrict__ avg_valid,
    const uint32_t *__restrict__ ne_row_ids,
    const uint32_t *__restrict__ dict_codes,
    const uint16_t *__restrict__ row_len,
    uint64_t dom_len,
    const uint64_t *__restrict__ bloom_b, uint32_t bloom_word_mask,
    ResPairSlot *__restrict__ table, uint32_t table_mask,
    uint32_t *__restrict__ d_retry) {
    for (uint64_t t = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x; t < dom_len;
         t += static_cast<uint64_t>(gridDim.x) * 256ULL) {
        uint32_t rid = 0u;
        if (!ResolvePairDomainRow<DomMode>(t, ne_row_ids, dict_codes, row_len, rid)) continue;

        const uint32_t kv = (k0_valid ? (k0_valid[rid] ? 1u : 0u) : 1u) |
                            (k1_valid ? (k1_valid[rid] ? 2u : 0u) : 2u);
        const int64_t k0 = (kv & 1u) ? ReadFixedValDev(k0_data, k0_w, rid) : 0LL;
        const int64_t k1 = (kv & 2u) ? ReadFixedValDev(k1_data, k1_w, rid) : 0LL;

        uint32_t base = 0u;
        uint32_t tag = 0u;
        if constexpr (UseBloom) {
            uint32_t widx = 0u, h1 = 0u, h2 = 0u;
            uint64_t mask = 0ULL;
            CalcPairBloomSlot<Level>(k0, k1, kv, bloom_word_mask, widx, mask, h1, h2);
            if ((bloom_b[widx] & mask) != mask) continue;
            // Decorrelate hash table bucket from Bloom bucket h1
            base = (h1 ^ (h2 * 0x9E3779B1u)) & table_mask;
            tag = h2;
        } else {
            const uint32_t h1 = MixPairHash1(k0, k1, kv);
            base = h1 & table_mask;
            tag = MixPairHash2(k0, k1, kv);
        }

        const uint64_t want =
            (static_cast<uint64_t>(tag) << 32) | static_cast<uint64_t>(rid + 1u);

        bool done = false;
        for (uint32_t p = 0u; p < 512u; ++p) {
            const uint32_t s = (base + p) & table_mask;
            // owner_and_tag transitions 0 -> want once: L1-cached read + coherent CAS on 0
            uint64_t cur = table[s].owner_and_tag;
            bool matched = false;
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(&table[s].owner_and_tag),
                              static_cast<U64>(0ULL), static_cast<U64>(want)));
                if (prev == 0ULL) {
                    matched = true;
                } else {
                    cur = prev;
                }
            }
            if (!matched) {
                // Reject non-matching 32-bit hash tags without DRAM chases into key columns
                if (static_cast<uint32_t>(cur >> 32) != tag) continue;
                const uint32_t o = static_cast<uint32_t>(cur) - 1u;
                const uint32_t okv = (k0_valid ? (k0_valid[o] ? 1u : 0u) : 1u) |
                                     (k1_valid ? (k1_valid[o] ? 2u : 0u) : 2u);
                if (okv == kv &&
                    (!(kv & 1u) || ReadFixedValDev(k0_data, k0_w, o) == k0) &&
                    (!(kv & 2u) || ReadFixedValDev(k1_data, k1_w, o) == k1)) {
                    matched = true;
                }
            }
            if (matched) {
                atomicAdd(reinterpret_cast<U64 *>(&table[s].count), static_cast<U64>(1ULL));
                if (sum_data && (!sum_valid || sum_valid[rid] != 0u)) {
                    const int64_t sv = ReadFixedValDev(sum_data, sum_w, rid);
                    const int64_t lo = sv & 0xFFFFFFFFLL;
                    const int64_t hi = (sv - lo) >> 32;
                    if (hi != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(&table[s].sum_hi),
                                  static_cast<U64>(hi));
                    }
                    if (lo != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(&table[s].sum_lo),
                                  static_cast<U64>(lo));
                    }
                    if (sum_valid) {
                        atomicAdd(reinterpret_cast<U64 *>(&table[s].sum_n),
                                  static_cast<U64>(1ULL));
                    }
                }
                if (avg_data && (!avg_valid || avg_valid[rid] != 0u)) {
                    const int64_t av = ReadFixedValDev(avg_data, avg_w, rid);
                    const int64_t lo = av & 0xFFFFFFFFLL;
                    const int64_t hi = (av - lo) >> 32;
                    if (hi != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(&table[s].avg_hi),
                                  static_cast<U64>(hi));
                    }
                    if (lo != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(&table[s].avg_lo),
                                  static_cast<U64>(lo));
                    }
                    if (avg_valid) {
                        atomicAdd(reinterpret_cast<U64 *>(&table[s].avg_n),
                                  static_cast<U64>(1ULL));
                    }
                }
                done = true;
                break;
            }
        }
        if (!done) {
            atomicOr(d_retry, 1u);
        }
    }
}

__device__ __forceinline__ ResPairAggRow BuildPairAggRowFromSlot(
    const ResPairSlot &slot, uint64_t c, uint32_t o,
    const void *k0_data, uint8_t k0_w, const uint8_t *k0_valid,
    const void *k1_data, uint8_t k1_w, const uint8_t *k1_valid,
    bool sum_use_count, bool avg_use_count) {
    const uint8_t kv = static_cast<uint8_t>(
        (k0_valid ? (k0_valid[o] ? 1u : 0u) : 1u) |
        (k1_valid ? (k1_valid[o] ? 2u : 0u) : 2u));
    ResPairAggRow r{};
    r.key0 = (kv & 1u) ? ReadFixedValDev(k0_data, k0_w, o) : 0LL;
    r.key1 = (kv & 2u) ? ReadFixedValDev(k1_data, k1_w, o) : 0LL;
    r.count = c;
    r.sum_hi = slot.sum_hi;
    r.sum_lo = slot.sum_lo;
    r.sum_n = sum_use_count ? c : slot.sum_n;
    r.avg_sum_hi = slot.avg_hi;
    r.avg_sum_lo = slot.avg_lo;
    r.avg_n = avg_use_count ? c : slot.avg_n;
    r.key_valid_mask = kv;
    return r;
}

// Single-pass exact log2 histogram + speculative collection of up to kPairMaxCands groups.
// Eliminates a redundant 512 MiB full-table scan when total_ge_min <= kPairMaxCands.
__global__ void ResPairHistAndSpecCollectKernel(
    const ResPairSlot *__restrict__ table, uint32_t cap,
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    bool sum_use_count, bool avg_use_count,
    uint64_t min_valid_cnt,
    uint32_t *__restrict__ hist,
    ResPairAggRow *__restrict__ out_cands,
    uint32_t *__restrict__ out_cand_cnt) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();

    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c >= min_valid_cnt) {
            const uint64_t ot = table[i].owner_and_tag;
            if (ot != 0ULL) {
                const uint32_t bin =
                    63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
                atomicAdd(sh + bin, 1u);
                if (__hip_atomic_load(out_cand_cnt, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) <
                    kPairMaxCands) {
                    const uint32_t pos = atomicAdd(out_cand_cnt, 1u);
                    if (pos < kPairMaxCands) {
                        const uint32_t o = static_cast<uint32_t>(ot) - 1u;
                        out_cands[pos] = BuildPairAggRowFromSlot(
                            table[i], c, o, k0_data, k0_w, k0_valid, k1_data, k1_w, k1_valid,
                            sum_use_count, avg_use_count);
                    }
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x]) {
        atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
    }
}

__global__ void ResPairCountGeKernel(const ResPairSlot *__restrict__ table, uint32_t cap,
                                     uint64_t min_cnt, uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t s[256];
    uint32_t acc = 0u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (table[i].count >= min_cnt && table[i].owner_and_tag != 0ULL) ++acc;
    }
    s[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0u && s[0]) atomicAdd(out_cnt, s[0]);
}

__global__ void ResPairCollectKernel(
    const ResPairSlot *__restrict__ table, uint32_t cap,
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    bool sum_use_count, bool avg_use_count,
    uint64_t min_cnt, ResPairAggRow *__restrict__ out, uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c >= min_cnt && table[i].owner_and_tag != 0ULL) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kPairMaxCands) {
                const uint32_t o = static_cast<uint32_t>(table[i].owner_and_tag) - 1u;
                out[pos] = BuildPairAggRowFromSlot(
                    table[i], c, o, k0_data, k0_w, k0_valid, k1_data, k1_w, k1_valid,
                    sum_use_count, avg_use_count);
            }
        }
    }
}

// Collect up to `need_ones` exact count==1 groups from rows where !in_bloomB.
// By BloomB invariant, every !in_bloomB row is mathematically guaranteed to have global count==1
// and is strictly disjoint from all groups in d_htable.
template <int DomMode, int Level>
__global__ void ResPairCollectCountOneKernel(
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    const void *__restrict__ sum_data, uint8_t sum_w, const uint8_t *__restrict__ sum_valid,
    const void *__restrict__ avg_data, uint8_t avg_w, const uint8_t *__restrict__ avg_valid,
    const uint32_t *__restrict__ ne_row_ids,
    const uint32_t *__restrict__ dict_codes,
    const uint16_t *__restrict__ row_len,
    uint64_t dom_len,
    const uint64_t *__restrict__ bloom_b, uint32_t bloom_word_mask,
    uint32_t need_ones,
    ResPairAggRow *__restrict__ out_ones,
    uint32_t *__restrict__ d_ones_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t t = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x; t < dom_len;
         t += stride) {
        if (__hip_atomic_load(d_ones_cnt, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >=
            need_ones) {
            return;
        }
        uint32_t rid = 0u;
        if (!ResolvePairDomainRow<DomMode>(t, ne_row_ids, dict_codes, row_len, rid)) continue;

        const uint32_t kv = (k0_valid ? (k0_valid[rid] ? 1u : 0u) : 1u) |
                            (k1_valid ? (k1_valid[rid] ? 2u : 0u) : 2u);
        const int64_t k0 = (kv & 1u) ? ReadFixedValDev(k0_data, k0_w, rid) : 0LL;
        const int64_t k1 = (kv & 2u) ? ReadFixedValDev(k1_data, k1_w, rid) : 0LL;

        uint32_t widx = 0u, h1 = 0u, h2 = 0u;
        uint64_t mask = 0ULL;
        CalcPairBloomSlot<Level>(k0, k1, kv, bloom_word_mask, widx, mask, h1, h2);
        if ((bloom_b[widx] & mask) == mask) continue;

        const uint32_t pos = atomicAdd(d_ones_cnt, 1u);
        if (pos >= need_ones) return;

        ResPairAggRow r{};
        r.key0 = k0;
        r.key1 = k1;
        r.count = 1ULL;
        if (sum_data && (!sum_valid || sum_valid[rid] != 0u)) {
            const int64_t sv = ReadFixedValDev(sum_data, sum_w, rid);
            const int64_t lo = sv & 0xFFFFFFFFLL;
            r.sum_hi = (sv - lo) >> 32;
            r.sum_lo = lo;
            r.sum_n = 1ULL;
        }
        if (avg_data && (!avg_valid || avg_valid[rid] != 0u)) {
            const int64_t av = ReadFixedValDev(avg_data, avg_w, rid);
            const int64_t lo = av & 0xFFFFFFFFLL;
            r.avg_sum_hi = (av - lo) >> 32;
            r.avg_sum_lo = lo;
            r.avg_n = 1ULL;
        }
        r.key_valid_mask = static_cast<uint8_t>(kv);
        out_ones[pos] = r;
    }
}

// Completeness helper: collect up to `need_ones` exact count==1 groups from d_htable
// (handles BloomB false-positive singletons or non-Bloom tables with > kPairMaxCands count==1 groups).
__global__ void ResPairCollectTableCountOneKernel(
    const ResPairSlot *__restrict__ table, uint32_t cap,
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    bool sum_use_count, bool avg_use_count,
    uint32_t need_ones,
    ResPairAggRow *__restrict__ out_ones,
    uint32_t *__restrict__ d_ones_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (__hip_atomic_load(d_ones_cnt, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >=
            need_ones) {
            return;
        }
        if (table[i].count == 1ULL && table[i].owner_and_tag != 0ULL) {
            const uint32_t pos = atomicAdd(d_ones_cnt, 1u);
            if (pos >= need_ones) return;
            const uint32_t o = static_cast<uint32_t>(table[i].owner_and_tag) - 1u;
            out_ones[pos] = BuildPairAggRowFromSlot(
                table[i], 1ULL, o, k0_data, k0_w, k0_valid, k1_data, k1_w, k1_valid,
                sum_use_count, avg_use_count);
        }
    }
}

template <int Level>
void LaunchPairBloomMark(int dom_mode, unsigned blks, hipStream_t stream,
                         const GpuFixedCol &c0, const GpuFixedCol &c1,
                         const uint32_t *d_ne_ids, const uint32_t *d_codes,
                         const uint16_t *d_rlen, uint64_t dom_len,
                         uint64_t *d_bloom_a, uint64_t *d_bloom_b, uint32_t bloom_word_mask) {
    switch (dom_mode) {
    case DOM_ALL:
        ResPairBloomMarkKernel<DOM_ALL, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_bloom_a, d_bloom_b, bloom_word_mask);
        break;
    case DOM_SPARSE_IDS:
        ResPairBloomMarkKernel<DOM_SPARSE_IDS, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_bloom_a, d_bloom_b, bloom_word_mask);
        break;
    case DOM_DENSE_DICT_CODES:
        ResPairBloomMarkKernel<DOM_DENSE_DICT_CODES, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_bloom_a, d_bloom_b, bloom_word_mask);
        break;
    default:
        ResPairBloomMarkKernel<DOM_DENSE_ROW_LEN, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_bloom_a, d_bloom_b, bloom_word_mask);
        break;
    }
}

void LaunchPairCascadeCompact(int dom_mode, unsigned blks, hipStream_t stream,
                              const GpuFixedCol &c0, const GpuFixedCol &c1,
                              const GpuFixedCol *csum, const GpuFixedCol *cavg,
                              const uint32_t *d_ne_ids, const uint32_t *d_codes,
                              const uint16_t *d_rlen, uint64_t dom_len,
                              const uint64_t *d_bloom_b1, uint32_t bloom_word_mask,
                              uint32_t window,
                              uint32_t *d_surv_rids, uint32_t *d_surv_cnt,
                              ResPairAggRow *d_l1_ones, uint32_t *d_l1_ones_cnt) {
    const void *sd = csum ? csum->d_data : nullptr;
    const uint8_t sw = csum ? csum->width : 8u;
    const uint8_t *sv = csum ? csum->d_valid : nullptr;
    const void *ad = cavg ? cavg->d_data : nullptr;
    const uint8_t aw = cavg ? cavg->width : 8u;
    const uint8_t *av = cavg ? cavg->d_valid : nullptr;

    switch (dom_mode) {
    case DOM_ALL:
        ResPairCascadeCompactKernel<DOM_ALL><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b1, bloom_word_mask, window, d_surv_rids, d_surv_cnt,
            d_l1_ones, d_l1_ones_cnt);
        break;
    case DOM_SPARSE_IDS:
        ResPairCascadeCompactKernel<DOM_SPARSE_IDS><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b1, bloom_word_mask, window, d_surv_rids, d_surv_cnt,
            d_l1_ones, d_l1_ones_cnt);
        break;
    case DOM_DENSE_DICT_CODES:
        ResPairCascadeCompactKernel<DOM_DENSE_DICT_CODES><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b1, bloom_word_mask, window, d_surv_rids, d_surv_cnt,
            d_l1_ones, d_l1_ones_cnt);
        break;
    default:
        ResPairCascadeCompactKernel<DOM_DENSE_ROW_LEN><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b1, bloom_word_mask, window, d_surv_rids, d_surv_cnt,
            d_l1_ones, d_l1_ones_cnt);
        break;
    }
}

template <bool UseBloom, int Level>
void LaunchPairHeavyInsertTyped(int dom_mode, unsigned blks, hipStream_t stream,
                                const GpuFixedCol &c0, const GpuFixedCol &c1,
                                const GpuFixedCol *csum, const GpuFixedCol *cavg,
                                const uint32_t *d_ne_ids, const uint32_t *d_codes,
                                const uint16_t *d_rlen, uint64_t dom_len,
                                const uint64_t *d_bloom_b, uint32_t bloom_word_mask,
                                ResPairSlot *d_htable, uint32_t table_mask,
                                uint32_t *d_retry) {
    const void *sd = csum ? csum->d_data : nullptr;
    const uint8_t sw = csum ? csum->width : 8u;
    const uint8_t *sv = csum ? csum->d_valid : nullptr;
    const void *ad = cavg ? cavg->d_data : nullptr;
    const uint8_t aw = cavg ? cavg->width : 8u;
    const uint8_t *av = cavg ? cavg->d_valid : nullptr;

    switch (dom_mode) {
    case DOM_ALL:
        ResPairHeavyInsertKernel<DOM_ALL, UseBloom, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b, bloom_word_mask, d_htable, table_mask, d_retry);
        break;
    case DOM_SPARSE_IDS:
        ResPairHeavyInsertKernel<DOM_SPARSE_IDS, UseBloom, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b, bloom_word_mask, d_htable, table_mask, d_retry);
        break;
    case DOM_DENSE_DICT_CODES:
        ResPairHeavyInsertKernel<DOM_DENSE_DICT_CODES, UseBloom, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b, bloom_word_mask, d_htable, table_mask, d_retry);
        break;
    default:
        ResPairHeavyInsertKernel<DOM_DENSE_ROW_LEN, UseBloom, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b, bloom_word_mask, d_htable, table_mask, d_retry);
        break;
    }
}

template <int Level>
void LaunchPairCollectCountOne(int dom_mode, unsigned blks, hipStream_t stream,
                               const GpuFixedCol &c0, const GpuFixedCol &c1,
                               const GpuFixedCol *csum, const GpuFixedCol *cavg,
                               const uint32_t *d_ne_ids, const uint32_t *d_codes,
                               const uint16_t *d_rlen, uint64_t dom_len,
                               const uint64_t *d_bloom_b, uint32_t bloom_word_mask,
                               uint32_t need_ones, ResPairAggRow *d_out_ones,
                               uint32_t *d_ones_cnt) {
    const void *sd = csum ? csum->d_data : nullptr;
    const uint8_t sw = csum ? csum->width : 8u;
    const uint8_t *sv = csum ? csum->d_valid : nullptr;
    const void *ad = cavg ? cavg->d_data : nullptr;
    const uint8_t aw = cavg ? cavg->width : 8u;
    const uint8_t *av = cavg ? cavg->d_valid : nullptr;

    switch (dom_mode) {
    case DOM_ALL:
        ResPairCollectCountOneKernel<DOM_ALL, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b, bloom_word_mask, need_ones, d_out_ones, d_ones_cnt);
        break;
    case DOM_SPARSE_IDS:
        ResPairCollectCountOneKernel<DOM_SPARSE_IDS, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b, bloom_word_mask, need_ones, d_out_ones, d_ones_cnt);
        break;
    case DOM_DENSE_DICT_CODES:
        ResPairCollectCountOneKernel<DOM_DENSE_DICT_CODES, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b, bloom_word_mask, need_ones, d_out_ones, d_ones_cnt);
        break;
    default:
        ResPairCollectCountOneKernel<DOM_DENSE_ROW_LEN, Level><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sd, sw, sv, ad, aw, av, d_ne_ids, d_codes, d_rlen, dom_len,
            d_bloom_b, bloom_word_mask, need_ones, d_out_ones, d_ones_cnt);
        break;
    }
}

inline size_t GetDeviceL2Bytes() {
    static const size_t kCached = []() -> size_t {
        int dev = 0;
        int l2 = 0;
        if (hipGetDevice(&dev) == hipSuccess &&
            hipDeviceGetAttribute(&l2, hipDeviceAttributeL2CacheSize, dev) == hipSuccess &&
            l2 >= (4 << 20)) {
            return static_cast<size_t>(l2);
        }
        return 48ULL << 20;
    }();
    return kCached;
}

enum class SubCapMode : int32_t {
    kOptimistic = 0, // compact L2-friendly (~group_rows/4 for large groups); auto-retries if dense
    kTight = 1,      // 1.5x group_rows
    kSafe = 2,       // 2.0x group_rows
};

inline uint32_t CalcInlineSubCap(uint64_t group_rows, SubCapMode mode) {
    uint64_t mult = 0ULL;
    if (mode == SubCapMode::kOptimistic) {
        mult = (group_rows <= 8192ULL) ? (group_rows * 2ULL)
                                       : std::max<uint64_t>(16384ULL, (group_rows + 3ULL) / 4ULL);
    } else if (mode == SubCapMode::kTight) {
        mult = (group_rows * 3ULL + 1ULL) / 2ULL;
    } else {
        mult = group_rows * 2ULL;
    }
    const uint64_t clamped =
        std::min<uint64_t>(std::max<uint64_t>(mult, 64ULL), kInlineMaxSubCapPerGroup);
    return static_cast<uint32_t>((clamped + 63ULL) & ~63ULL);
}

} // namespace

struct PairVNativeTile {
    uint32_t seg_idx;
    uint32_t row_off;
    uint32_t count;
};

__global__ void PairVNativeCompactNonEmptyKernel(VNativeColView view,
                                                 const PairVNativeTile *__restrict__ tiles,
                                                 uint32_t num_tiles,
                                                 uint32_t *__restrict__ out_rids,
                                                 uint32_t max_rids,
                                                 uint32_t *__restrict__ out_cnt,
                                                 uint32_t *__restrict__ out_ovf) {
    __shared__ uint32_t s_rids[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const PairVNativeTile tile = tiles[t];
        const uint64_t seg_rstart = view.d_segs[tile.seg_idx].row_start;
        for (uint32_t chunk = 0u; chunk < tile.count; chunk += 256u) {
            if (threadIdx.x == 0u) s_cnt = 0u;
            __syncthreads();

            const uint32_t loc = chunk + threadIdx.x;
            if (loc < tile.count) {
                const uint32_t r_in_seg = tile.row_off + loc;
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const VarcharNativeRowSpan sp =
                    ReadVNativeSegRowDev(view, tile.seg_idx, r_in_seg, sym, slen);
                if (!sp.is_null && sp.len > 0u) {
                    const uint32_t pos = atomicAdd(&s_cnt, 1u);
                    s_rids[pos] = static_cast<uint32_t>(seg_rstart + r_in_seg);
                }
            }
            __syncthreads();

            const uint32_t n = s_cnt;
            if (n > 0u) {
                if (threadIdx.x == 0u) {
                    s_base = atomicAdd(out_cnt, n);
                }
                __syncthreads();
                if (threadIdx.x < n) {
                    const uint32_t dst = s_base + threadIdx.x;
                    if (dst < max_rids) {
                        out_rids[dst] = s_rids[threadIdx.x];
                    } else {
                        atomicExch(out_ovf, 1u);
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void PairVNativeFillRowLenKernel(VNativeColView view,
                                            const PairVNativeTile *__restrict__ tiles,
                                            uint32_t num_tiles,
                                            uint16_t *__restrict__ out_rlen) {
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const PairVNativeTile tile = tiles[t];
        const uint64_t seg_rstart = view.d_segs[tile.seg_idx].row_start;
        for (uint32_t loc = threadIdx.x; loc < tile.count; loc += 256u) {
            const uint32_t r_in_seg = tile.row_off + loc;
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp =
                ReadVNativeSegRowDev(view, tile.seg_idx, r_in_seg, sym, slen);
            out_rlen[seg_rstart + r_in_seg] = (!sp.is_null && sp.len > 0u) ? 1u : 0u;
        }
    }
}

// ============================================================================
// Public Entry Points (declared in tqex_gpu_column_store_internal.hpp)
// ============================================================================

int ResFixedGroupedDistinctI64(uint64_t table_hash, uint64_t row_count,
                               uint32_t key_col_idx, uint32_t distinct_col_idx,
                               uint32_t sum_col_idx, uint32_t avg_col_idx,
                               int32_t order_by_count_star, unsigned window,
                               ResIntDistinctRow *out, unsigned *written) {
    if (!out || !written || !window || !row_count) return -1;
    *written = 0;
    if (row_count >= 0xFFFFFFFEULL) return 1;

    const ColKey kkey{table_hash, row_count, key_col_idx, 0};
    const ColKey dkey{table_hash, row_count, distinct_col_idx, 0};
    auto ek = Store().Find(kkey);
    auto ed = Store().Find(dkey);
    if (!ek || !ed) return 1;

    std::shared_ptr<GpuColEntry> es, ea;
    ColKey skey{table_hash, row_count, sum_col_idx, 0};
    ColKey akey{table_hash, row_count, avg_col_idx, 0};
    if (sum_col_idx != kNoCol) {
        es = Store().Find(skey);
        if (!es) return 1;
    }
    if (avg_col_idx != kNoCol) {
        ea = Store().Find(akey);
        if (!ea) return 1;
    }

    // Tier A: Per-segment RLE-aware grouped distinct when key & distinct cols are COL_FIXED_COMP.
    if (ek->layout == COL_FIXED_COMP && ek->fixed_comp &&
        ed->layout == COL_FIXED_COMP && ed->fixed_comp) {
        const int rle_rc = FixedCompGroupedDistinctRLE(ek, ed, es, ea, order_by_count_star, window,
                                                       out, written);
        if (rle_rc <= 0) return rle_rc;
    }

    // Tier B: Resolve COL_FIXED or lazily GPU-unpacked COL_FIXED_COMP views (pinned across sync).
    auto fk = ResolveFixedColView(kkey, ek, nullptr);
    auto fd = ResolveFixedColView(dkey, ed, nullptr);
    if (!fk || !fd) return 1;
    std::shared_ptr<GpuFixedCol> fs, fa;
    if (sum_col_idx != kNoCol) {
        fs = ResolveFixedColView(skey, es, nullptr);
        if (!fs) return 1;
    }
    if (avg_col_idx != kNoCol) {
        fa = ResolveFixedColView(akey, ea, nullptr);
        if (!fa) return 1;
    }

    const auto &ck = *fk;
    const auto &cd = *fd;
    const GpuFixedCol *cs = fs.get();
    const GpuFixedCol *ca = fa.get();

    // Unsigned range difference to avoid signed int64 overflow UB
    const uint64_t udiff = (ck.max_val >= ck.min_val)
                               ? (static_cast<uint64_t>(ck.max_val) -
                                  static_cast<uint64_t>(ck.min_val))
                               : UINT64_MAX;
    if (ck.max_val < ck.min_val || udiff >= 262144ULL) return 1;
    const uint32_t span = static_cast<uint32_t>(udiff + 1ULL);
    const uint32_t S = span + 1u; // slot `span` reserved for NULL group key

    uint32_t max_cap = 4096u;
    const uint64_t cap_goal = std::min<uint64_t>(row_count * 2ULL, 1ULL << 26);
    while (max_cap < cap_goal) max_cap <<= 1u;

    const uint64_t max_sub_cap_total = std::min<uint64_t>(
        std::max<uint64_t>(row_count * 2ULL,
                           std::max<uint64_t>(65536ULL, static_cast<uint64_t>(max_cap) / 2ULL)),
        kInlineMaxSubCapTotal);

    const uint32_t in_top_words = (S + 31u) / 32u;
    const uint32_t slot_map_elems = std::max<uint32_t>(S, in_top_words * 2u);
    const uint32_t gather_cap = std::min<uint32_t>(S, std::max<uint32_t>(window, 256u));
    const bool sum_has_valid = (cs && cs->d_valid != nullptr);
    const bool avg_has_valid = (ca && ca->d_valid != nullptr);

    size_t need = 2u * Align256(size_t(S) * sizeof(uint64_t)) + // d_rows, d_dist
                  Align256(size_t(max_sub_cap_total) * sizeof(uint64_t)) + // d_val_sets / d_owners
                  Align256(size_t(slot_map_elems) * sizeof(int16_t)) +     // d_slot_to_w / d_in_top_bits
                  Align256(size_t(kInlineMaxBatch) * sizeof(uint32_t)) * 3u + // d_sub_off, d_sub_cap, d_zero_seen
                  Align256(size_t(kInlineMaxBatch) * sizeof(uint64_t)) +      // d_w_dist
                  Align256(size_t(gather_cap) * sizeof(uint32_t)) +
                  Align256(size_t(gather_cap) * sizeof(ResIntDistinctRow)) +
                  4096u;
    if (cs) need += (sum_has_valid ? 3u : 2u) * Align256(size_t(S) * sizeof(uint64_t));
    if (ca) need += (avg_has_valid ? 3u : 2u) * Align256(size_t(S) * sizeof(uint64_t));

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream;

    BumpAlloc ba(sc.d_base, sc.d_cap);
    uint64_t *d_rows = ba.Alloc<uint64_t>(S);
    uint64_t *d_dist = ba.Alloc<uint64_t>(S);
    int64_t *d_sum_hi = cs ? ba.Alloc<int64_t>(S) : nullptr;
    int64_t *d_sum_lo = cs ? ba.Alloc<int64_t>(S) : nullptr;
    uint64_t *d_sum_n = sum_has_valid ? ba.Alloc<uint64_t>(S) : nullptr;
    int64_t *d_avg_hi = ca ? ba.Alloc<int64_t>(S) : nullptr;
    int64_t *d_avg_lo = ca ? ba.Alloc<int64_t>(S) : nullptr;
    uint64_t *d_avg_n = avg_has_valid ? ba.Alloc<uint64_t>(S) : nullptr;
    int16_t *d_slot_to_w = ba.Alloc<int16_t>(slot_map_elems);
    uint32_t *d_sub_off = ba.Alloc<uint32_t>(kInlineMaxBatch);
    uint32_t *d_sub_cap = ba.Alloc<uint32_t>(kInlineMaxBatch);
    uint64_t *d_w_dist = ba.Alloc<uint64_t>(kInlineMaxBatch);
    uint32_t *d_zero_seen = ba.Alloc<uint32_t>(kInlineMaxBatch);
    uint32_t *d_top_slots = ba.Alloc<uint32_t>(gather_cap);
    ResIntDistinctRow *d_top_out = ba.Alloc<ResIntDistinctRow>(gather_cap);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1);
    uint64_t *d_val_sets = ba.Alloc<uint64_t>(max_sub_cap_total);
    if (!d_rows || !d_dist || !d_slot_to_w || !d_sub_off || !d_sub_cap || !d_w_dist ||
        !d_zero_seen || !d_top_slots || !d_top_out || !d_retry || !d_val_sets ||
        (cs && (!d_sum_hi || !d_sum_lo || (sum_has_valid && !d_sum_n))) ||
        (ca && (!d_avg_hi || !d_avg_lo || (avg_has_valid && !d_avg_n))))
        return -1;

    uint32_t *d_in_top_bits = reinterpret_cast<uint32_t *>(d_slot_to_w);
    uint32_t *d_owners = reinterpret_cast<uint32_t *>(d_val_sets);
    const uint64_t *d_sum_n_eff = cs ? (d_sum_n ? d_sum_n : d_rows) : nullptr;
    const uint64_t *d_avg_n_eff = ca ? (d_avg_n ? d_avg_n : d_rows) : nullptr;

    // Zero only Step 1 dense group stats arrays (skip d_dist unless general fallback is needed)
    if (hipMemsetAsync(d_rows, 0, size_t(S) * sizeof(uint64_t), stream) != hipSuccess)
        return -1;
    if (cs) {
        if (hipMemsetAsync(d_sum_hi, 0, size_t(S) * sizeof(int64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_sum_lo, 0, size_t(S) * sizeof(int64_t), stream) != hipSuccess ||
            (d_sum_n &&
             hipMemsetAsync(d_sum_n, 0, size_t(S) * sizeof(uint64_t), stream) != hipSuccess))
            return -1;
    }
    if (ca) {
        if (hipMemsetAsync(d_avg_hi, 0, size_t(S) * sizeof(int64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_avg_lo, 0, size_t(S) * sizeof(int64_t), stream) != hipSuccess ||
            (d_avg_n &&
             hipMemsetAsync(d_avg_n, 0, size_t(S) * sizeof(uint64_t), stream) != hipSuccess))
            return -1;
    }

    // Step 1: Coalesced dense group stats with 1-slot register run-length combiner (~0.5-0.8ms)
    const unsigned stats_blks =
        static_cast<unsigned>(std::min<uint64_t>((row_count + 255ULL) / 256ULL, 1024ULL));
    const void *sd = cs ? cs->d_data : nullptr;
    const uint8_t sw = cs ? cs->width : 8u;
    const uint8_t *sv = cs ? cs->d_valid : nullptr;
    const void *ad = ca ? ca->d_data : nullptr;
    const uint8_t aw = ca ? ca->width : 8u;
    const uint8_t *av = ca ? ca->d_valid : nullptr;

    if (cs && ca) {
        ResDenseGroupStatsKernel<true, true><<<stats_blks, 256, 0, stream>>>(
            ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
            sd, sw, sv, ad, aw, av, row_count,
            d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
    } else if (cs) {
        ResDenseGroupStatsKernel<true, false><<<stats_blks, 256, 0, stream>>>(
            ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
            sd, sw, sv, ad, aw, av, row_count,
            d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
    } else if (ca) {
        ResDenseGroupStatsKernel<false, true><<<stats_blks, 256, 0, stream>>>(
            ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
            sd, sw, sv, ad, aw, av, row_count,
            d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
    } else {
        ResDenseGroupStatsKernel<false, false><<<stats_blks, 256, 0, stream>>>(
            ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
            sd, sw, sv, ad, aw, av, row_count,
            d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
    }

    // Copy d_rows to pinned sc.h_meta[0 .. S*8) (<= 2.0 MiB)
    uint64_t *h_rows = reinterpret_cast<uint64_t *>(sc.h_meta);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_rows, d_rows, size_t(S) * sizeof(uint64_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    std::vector<uint32_t> active;
    active.reserve(std::min<uint32_t>(S, 16384u));
    for (uint32_t s = 0; s < S; ++s) {
        if (h_rows[s] > 0ULL) active.push_back(s);
    }
    if (active.empty()) {
        *written = 0;
        return 0;
    }

    const uint32_t num_active = static_cast<uint32_t>(active.size());
    const unsigned take = std::min<unsigned>(window, num_active);

    // Slot order `a < b` matches `(is_null ASC, key ASC)` because slot `span` is NULL
    auto cmp_rows = [&](uint32_t a, uint32_t b) {
        if (h_rows[a] != h_rows[b]) return h_rows[a] > h_rows[b];
        return a < b;
    };

    // Pinned host staging layout AFTER h_rows in sc.h_meta (total <= 2.65 MiB << 8 MiB)
    const size_t off_slot_map = Align256(size_t(S) * sizeof(uint64_t));
    const size_t off_sub_off = off_slot_map + Align256(size_t(slot_map_elems) * sizeof(int16_t));
    const size_t off_sub_cap = off_sub_off + Align256(size_t(kInlineMaxBatch) * sizeof(uint32_t));
    const size_t off_w_dist = off_sub_cap + Align256(size_t(kInlineMaxBatch) * sizeof(uint32_t));
    const size_t off_zero_seen = off_w_dist + Align256(size_t(kInlineMaxBatch) * sizeof(uint64_t));
    const size_t off_retry = off_zero_seen + Align256(size_t(kInlineMaxBatch) * sizeof(uint32_t));

    int16_t *h_slot_to_w = reinterpret_cast<int16_t *>(sc.h_meta + off_slot_map);
    uint32_t *h_sub_off = reinterpret_cast<uint32_t *>(sc.h_meta + off_sub_off);
    uint32_t *h_sub_cap = reinterpret_cast<uint32_t *>(sc.h_meta + off_sub_cap);
    uint64_t *h_w_dist = reinterpret_cast<uint64_t *>(sc.h_meta + off_w_dist);
    uint32_t *h_zero_seen = reinterpret_cast<uint32_t *>(sc.h_meta + off_zero_seen);
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta + off_retry);

    const unsigned inline_blks =
        static_cast<unsigned>(std::min<uint64_t>((row_count + 255ULL) / 256ULL, 4096ULL));

    // Returns 0 on success, 1 on probe retry (caller falls back cleanly), -1 on hip error
    auto RunInlineDistinctBatch = [&](const std::vector<uint32_t> &batch_slots,
                                      const std::vector<uint32_t> &batch_caps,
                                      uint64_t total_sub_cap,
                                      std::vector<uint64_t> &out_dist) -> int {
        const uint32_t num_w = static_cast<uint32_t>(batch_slots.size());
        std::memset(h_slot_to_w, 0xFF, size_t(S) * sizeof(int16_t));
        uint32_t cur_off = 0u;
        for (uint32_t w = 0u; w < num_w; ++w) {
            h_slot_to_w[batch_slots[w]] = static_cast<int16_t>(w);
            h_sub_off[w] = cur_off;
            h_sub_cap[w] = batch_caps[w];
            cur_off += batch_caps[w];
        }

        if (hipMemcpyAsync(d_slot_to_w, h_slot_to_w, size_t(S) * sizeof(int16_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_sub_off, h_sub_off, size_t(num_w) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_sub_cap, h_sub_cap, size_t(num_w) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_w_dist, 0, size_t(num_w) * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_zero_seen, 0, size_t(num_w) * sizeof(uint32_t), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_val_sets, 0, size_t(total_sub_cap) * sizeof(uint64_t), stream) !=
                hipSuccess)
            return -1;

        ResTopGroupsInlineDistinctKernel<<<inline_blks, 256, 0, stream>>>(
            ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
            cd.d_data, cd.width, cd.d_valid,
            d_slot_to_w, d_sub_off, d_sub_cap, num_w, row_count,
            d_val_sets, d_w_dist, d_zero_seen, d_retry);

        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_w_dist, d_w_dist, size_t(num_w) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_zero_seen, d_zero_seen, size_t(num_w) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;

        if (*h_retry != 0u) return 1;
        out_dist.resize(num_w);
        for (uint32_t w = 0u; w < num_w; ++w) {
            out_dist[w] = h_w_dist[w] + (h_zero_seen[w] ? 1ULL : 0ULL);
        }
        return 0;
    };

    // Emit final ordered top-`take` slots given their exact host-computed distinct counts
    auto EmitInlineWinners = [&](const std::vector<uint32_t> &win_slots,
                                 const std::vector<uint64_t> &win_dists) -> int {
        const uint32_t nwin = static_cast<uint32_t>(win_slots.size());
        if (!cs && !ca) {
            for (uint32_t i = 0u; i < nwin; ++i) {
                const uint32_t s = win_slots[i];
                ResIntDistinctRow r{};
                if (s == span) {
                    r.key = 0;
                    r.key_is_null = 1;
                } else {
                    r.key = static_cast<int64_t>(static_cast<uint64_t>(ck.min_val) +
                                                 static_cast<uint64_t>(s));
                    r.key_is_null = 0;
                }
                r.rows = h_rows[s];
                r.distinct = win_dists[i];
                out[i] = r;
            }
            *written = nwin;
            return 0;
        }

        uint32_t *h_slots = reinterpret_cast<uint32_t *>(sc.h_meta + off_slot_map);
        for (uint32_t i = 0u; i < nwin; ++i) h_slots[i] = win_slots[i];
        if (hipMemcpyAsync(d_top_slots, h_slots, size_t(nwin) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess)
            return -1;

        ResIntDistinctGatherKernel<<<(nwin + 255u) / 256u, 256, 0, stream>>>(
            d_top_slots, nwin, ck.min_val, span,
            d_rows, nullptr, d_sum_hi, d_sum_lo, d_sum_n_eff, d_avg_hi, d_avg_lo, d_avg_n_eff,
            d_top_out);

        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(out, d_top_out, size_t(nwin) * sizeof(ResIntDistinctRow),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;

        for (uint32_t i = 0u; i < nwin; ++i) {
            out[i].distinct = win_dists[i];
        }
        *written = nwin;
        return 0;
    };

    const unsigned dist_blks =
        static_cast<unsigned>(std::min<uint64_t>((row_count + 255ULL) / 256ULL, 1ULL << 20));
    const uint64_t l2_batch_slots = std::min<uint64_t>(
        max_sub_cap_total,
        std::max<uint64_t>(4ULL << 20, (GetDeviceL2Bytes() * 7ULL) / (8ULL * sizeof(uint64_t))));

    // =========================================================================
    // Case A: ORDER BY COUNT(*) DESC
    // =========================================================================
    if (order_by_count_star != 0) {
        std::partial_sort(active.begin(), active.begin() + take, active.end(), cmp_rows);

        // Exact deterministic top-`take` winners ordered by `(rows DESC, is_null ASC, key ASC)`.
        // Slot order `a < b` is identical to `(is_null ASC, key ASC)` because slot `span` is NULL.
        std::vector<uint32_t> cand_slots(active.begin(), active.begin() + take);

        // Fast L2-resident inline-value sub-table path when |W| <= 256
        if (cand_slots.size() <= kInlineMaxBatch) {
            bool inline_ok = true;
            std::vector<uint64_t> win_dists(cand_slots.size(), 0ULL);

            size_t pos = 0u;
            while (pos < cand_slots.size() && inline_ok) {
                std::vector<uint32_t> b_slots;
                std::vector<uint32_t> b_caps;
                uint64_t b_sum = 0ULL;
                const size_t start_pos = pos;
                while (pos < cand_slots.size()) {
                    const uint32_t c =
                        CalcInlineSubCap(h_rows[cand_slots[pos]], SubCapMode::kOptimistic);
                    if (c > max_sub_cap_total) {
                        inline_ok = false;
                        break;
                    }
                    if (!b_slots.empty() && b_sum + c > l2_batch_slots) break;
                    b_slots.push_back(cand_slots[pos]);
                    b_caps.push_back(c);
                    b_sum += c;
                    ++pos;
                }
                if (!inline_ok || b_slots.empty()) {
                    inline_ok = false;
                    break;
                }
                std::vector<uint64_t> b_dists;
                int rc = RunInlineDistinctBatch(b_slots, b_caps, b_sum, b_dists);
                if (rc < 0) return -1;
                if (rc == 0) {
                    for (size_t j = 0; j < b_slots.size(); ++j) {
                        win_dists[start_pos + j] = b_dists[j];
                    }
                    continue;
                }

                // Optimistic sub-table overflowed (high-uniqueness data): retry [start_pos..pos) with kTight
                size_t rpos = start_pos;
                while (rpos < pos && inline_ok) {
                    std::vector<uint32_t> t_slots;
                    std::vector<uint32_t> t_caps;
                    uint64_t t_sum = 0ULL;
                    const size_t t_start = rpos;
                    while (rpos < pos) {
                        const uint32_t c =
                            CalcInlineSubCap(h_rows[cand_slots[rpos]], SubCapMode::kTight);
                        if (c > max_sub_cap_total) {
                            inline_ok = false;
                            break;
                        }
                        if (!t_slots.empty() && t_sum + c > max_sub_cap_total) break;
                        t_slots.push_back(cand_slots[rpos]);
                        t_caps.push_back(c);
                        t_sum += c;
                        ++rpos;
                    }
                    if (!inline_ok || t_slots.empty()) {
                        inline_ok = false;
                        break;
                    }
                    std::vector<uint64_t> t_dists;
                    rc = RunInlineDistinctBatch(t_slots, t_caps, t_sum, t_dists);
                    if (rc < 0) return -1;
                    if (rc != 0) {
                        inline_ok = false;
                        break;
                    }
                    for (size_t j = 0; j < t_slots.size(); ++j) {
                        win_dists[t_start + j] = t_dists[j];
                    }
                }
            }

            if (inline_ok) {
                return EmitInlineWinners(cand_slots, win_dists);
            }
        }

        // General fallback for Case A (|W| > 256 or sub-table retry)
        uint64_t cand_total_rows = 0ULL;
        for (uint32_t s : cand_slots) cand_total_rows += h_rows[s];

        const size_t mask_bytes = size_t(in_top_words) * sizeof(uint32_t);
        const size_t off_fb_slots = off_slot_map + Align256(mask_bytes);
        const size_t off_fb_retry = off_fb_slots + Align256(cand_slots.size() * sizeof(uint32_t));
        uint32_t *h_in_top = reinterpret_cast<uint32_t *>(sc.h_meta + off_slot_map);
        uint32_t *h_fb_slots = reinterpret_cast<uint32_t *>(sc.h_meta + off_fb_slots);
        uint32_t *h_fb_retry = reinterpret_cast<uint32_t *>(sc.h_meta + off_fb_retry);

        std::memset(h_in_top, 0, mask_bytes);
        for (size_t i = 0; i < cand_slots.size(); ++i) {
            const uint32_t s = cand_slots[i];
            h_in_top[s >> 5] |= (1u << (s & 31u));
            h_fb_slots[i] = s;
        }

        uint32_t cap = 4096u;
        const uint64_t phase2_goal =
            std::min<uint64_t>(cand_total_rows * 2ULL, static_cast<uint64_t>(max_cap));
        while (cap < phase2_goal) cap <<= 1u;

        if (hipMemsetAsync(d_dist, 0, size_t(S) * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemcpyAsync(d_in_top_bits, h_in_top, mask_bytes, hipMemcpyHostToDevice, stream) !=
                hipSuccess ||
            hipMemcpyAsync(d_top_slots, h_fb_slots, cand_slots.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_owners, 0, size_t(cap) * sizeof(uint32_t), stream) != hipSuccess)
            return -1;

        ResFixedGroupDistInsertKernel<true><<<dist_blks, 256, 0, stream>>>(
            ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
            cd.d_data, cd.width, cd.d_valid, d_in_top_bits, row_count,
            d_owners, cap - 1u, d_dist, d_retry);

        const uint32_t ncand = static_cast<uint32_t>(cand_slots.size());
        ResIntDistinctGatherKernel<<<(ncand + 255u) / 256u, 256, 0, stream>>>(
            d_top_slots, ncand, ck.min_val, span,
            d_rows, d_dist, d_sum_hi, d_sum_lo, d_sum_n_eff, d_avg_hi, d_avg_lo, d_avg_n_eff,
            d_top_out);

        std::vector<ResIntDistinctRow> rows(ncand);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_fb_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipMemcpyAsync(rows.data(), d_top_out, ncand * sizeof(ResIntDistinctRow),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        if (*h_fb_retry != 0u) return 1;

        std::sort(rows.begin(), rows.end(),
                  [](const ResIntDistinctRow &a, const ResIntDistinctRow &b) {
                      if (a.rows != b.rows) return a.rows > b.rows;
                      if (a.key_is_null != b.key_is_null) return a.key_is_null < b.key_is_null;
                      return a.key < b.key;
                  });
        const unsigned emit_n = std::min<unsigned>(window, ncand);
        std::memcpy(out, rows.data(), emit_n * sizeof(ResIntDistinctRow));
        *written = emit_n;
        return 0;
    }

    // =========================================================================
    // Case B: ORDER BY COUNT(DISTINCT x) DESC
    // Exact iterative upper-bound L2-resident batching using rows[g] >= distinct[g]
    // =========================================================================
    {
        const uint32_t target_B = kInlineMaxBatch;
        constexpr int kMaxRounds = 8;
        const uint32_t max_examine =
            std::min<uint32_t>(num_active, static_cast<uint32_t>(kMaxRounds) * target_B + 1u);
        std::partial_sort(active.begin(), active.begin() + max_examine, active.end(), cmp_rows);

        struct ComputedGroup {
            uint32_t slot;
            uint64_t distinct;
        };
        auto cmp_comp = [](const ComputedGroup &a, const ComputedGroup &b) {
            if (a.distinct != b.distinct) return a.distinct > b.distinct;
            return a.slot < b.slot;
        };

        std::vector<ComputedGroup> computed;
        computed.reserve(max_examine);
        uint32_t next_idx = 0u;
        uint64_t d_cut = 0ULL;
        bool solved = false;
        bool retry_failed = false;

        for (int round = 0; round < kMaxRounds; ++round) {
            if (computed.size() >= take) {
                if (next_idx >= num_active || h_rows[active[next_idx]] < d_cut) {
                    solved = true;
                    break;
                }
            }
            if (next_idx >= num_active) {
                solved = true;
                break;
            }

            // Pack highest-rows uncomputed groups (with rows >= d_cut) up to L2 cache budget.
            auto pack_batch = [&](SubCapMode mode, uint64_t budget_slots,
                                  std::vector<uint32_t> &b_slots,
                                  std::vector<uint32_t> &b_caps, uint64_t &b_sum,
                                  bool &truncated_by_budget) {
                b_slots.clear();
                b_caps.clear();
                b_sum = 0ULL;
                truncated_by_budget = false;
                uint32_t idx = next_idx;
                while (idx < num_active && b_slots.size() < target_B) {
                    const uint32_t s = active[idx];
                    const uint64_t r = h_rows[s];
                    if (computed.size() >= take && r < d_cut) break;
                    const uint32_t c = CalcInlineSubCap(r, mode);
                    if (c > max_sub_cap_total) {
                        truncated_by_budget = true;
                        break;
                    }
                    if (!b_slots.empty() && b_sum + c > budget_slots) {
                        truncated_by_budget = true;
                        break;
                    }
                    b_slots.push_back(s);
                    b_caps.push_back(c);
                    b_sum += c;
                    ++idx;
                }
            };

            std::vector<uint32_t> batch_slots;
            std::vector<uint32_t> batch_caps;
            batch_slots.reserve(target_B);
            batch_caps.reserve(target_B);
            uint64_t batch_cap_sum = 0ULL;
            bool truncated = false;
            std::vector<uint64_t> batch_dist;

            pack_batch(SubCapMode::kOptimistic, l2_batch_slots, batch_slots, batch_caps,
                       batch_cap_sum, truncated);
            if (batch_slots.empty()) {
                retry_failed = true;
                break;
            }
            int rc = RunInlineDistinctBatch(batch_slots, batch_caps, batch_cap_sum, batch_dist);
            if (rc < 0) return -1;
            if (rc != 0) {
                // Optimistic sub-table overflowed (high-uniqueness column): retry from next_idx with kTight
                pack_batch(SubCapMode::kTight, max_sub_cap_total, batch_slots, batch_caps,
                           batch_cap_sum, truncated);
                if (batch_slots.empty()) {
                    retry_failed = true;
                    break;
                }
                rc = RunInlineDistinctBatch(batch_slots, batch_caps, batch_cap_sum, batch_dist);
                if (rc < 0) return -1;
                if (rc != 0) {
                    retry_failed = true;
                    break;
                }
            }
            next_idx += static_cast<uint32_t>(batch_slots.size());

            for (size_t i = 0; i < batch_slots.size(); ++i) {
                computed.push_back({batch_slots[i], batch_dist[i]});
            }

            if (computed.size() >= take) {
                std::nth_element(computed.begin(), computed.begin() + (take - 1u), computed.end(),
                                 cmp_comp);
                d_cut = computed[take - 1u].distinct;
            }
        }

        if (!retry_failed && !solved && computed.size() >= take) {
            if (next_idx >= num_active || h_rows[active[next_idx]] < d_cut) {
                solved = true;
            }
        }

        if (solved) {
            std::partial_sort(computed.begin(), computed.begin() + take, computed.end(), cmp_comp);
            std::vector<uint32_t> win_slots(take);
            std::vector<uint64_t> win_dists(take);
            for (unsigned i = 0u; i < take; ++i) {
                win_slots[i] = computed[i].slot;
                win_dists[i] = computed[i].distinct;
            }
            return EmitInlineWinners(win_slots, win_dists);
        }
    }

    // General fallback for Case B (unresolved after 4 rounds or sub-table retry)
    if (hipMemsetAsync(d_dist, 0, size_t(S) * sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_owners, 0, size_t(max_cap) * sizeof(uint32_t), stream) != hipSuccess)
        return -1;

    ResFixedGroupDistInsertKernel<false><<<dist_blks, 256, 0, stream>>>(
        ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
        cd.d_data, cd.width, cd.d_valid, nullptr, row_count,
        d_owners, max_cap - 1u, d_dist, d_retry);

    const size_t off_dist = Align256(size_t(S) * sizeof(uint64_t));
    const size_t off_fb_retry = off_dist + Align256(size_t(S) * sizeof(uint64_t));
    uint64_t *h_dist = reinterpret_cast<uint64_t *>(sc.h_meta + off_dist);
    uint32_t *h_fb_retry = reinterpret_cast<uint32_t *>(sc.h_meta + off_fb_retry);

    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_dist, d_dist, size_t(S) * sizeof(uint64_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipMemcpyAsync(h_fb_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (*h_fb_retry != 0u) return 1;

    std::partial_sort(active.begin(), active.begin() + take, active.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (h_dist[a] != h_dist[b]) return h_dist[a] > h_dist[b];
                          return a < b;
                      });

    if (!cs && !ca) {
        for (unsigned i = 0; i < take; ++i) {
            const uint32_t s = active[i];
            ResIntDistinctRow r{};
            if (s == span) {
                r.key = 0;
                r.key_is_null = 1;
            } else {
                r.key = static_cast<int64_t>(static_cast<uint64_t>(ck.min_val) +
                                             static_cast<uint64_t>(s));
                r.key_is_null = 0;
            }
            r.rows = h_rows[s];
            r.distinct = h_dist[s];
            out[i] = r;
        }
        *written = take;
        return 0;
    }

    uint32_t *h_slots = reinterpret_cast<uint32_t *>(sc.h_meta);
    for (unsigned i = 0; i < take; ++i) h_slots[i] = active[i];
    if (hipMemcpyAsync(d_top_slots, h_slots, size_t(take) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess)
        return -1;
    ResIntDistinctGatherKernel<<<(take + 255u) / 256u, 256, 0, stream>>>(
        d_top_slots, take, ck.min_val, span,
        d_rows, d_dist, d_sum_hi, d_sum_lo, d_sum_n_eff, d_avg_hi, d_avg_lo, d_avg_n_eff,
        d_top_out);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(out, d_top_out, size_t(take) * sizeof(ResIntDistinctRow),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    *written = take;
    return 0;
}

int ResPairHeavyAgg(uint64_t table_hash, uint64_t row_count,
                    uint32_t key0_col_idx, uint32_t key1_col_idx,
                    uint32_t sum_col_idx, uint32_t avg_col_idx,
                    uint32_t filter_str_col_idx, unsigned window,
                    ResPairAggRow *out, unsigned *written) {
    if (!out || !written || !window || !row_count) return -1;
    *written = 0;
    if (row_count >= 0xFFFFFFFEULL || window > kPairMaxCands) return 1;

    const ColKey k0key{table_hash, row_count, key0_col_idx, 0};
    const ColKey k1key{table_hash, row_count, key1_col_idx, 0};
    auto e0 = Store().Find(k0key);
    auto e1 = Store().Find(k1key);
    auto f0 = ResolveFixedColView(k0key, e0, nullptr);
    auto f1 = ResolveFixedColView(k1key, e1, nullptr);
    if (!f0 || !f1) return 1;

    std::shared_ptr<GpuColEntry> es, ea, ef;
    std::shared_ptr<GpuFixedCol> fs, fa;
    if (sum_col_idx != kNoCol) {
        const ColKey skey{table_hash, row_count, sum_col_idx, 0};
        es = Store().Find(skey);
        fs = ResolveFixedColView(skey, es, nullptr);
        if (!fs) return 1;
    }
    if (avg_col_idx != kNoCol) {
        const ColKey akey{table_hash, row_count, avg_col_idx, 0};
        ea = Store().Find(akey);
        fa = ResolveFixedColView(akey, ea, nullptr);
        if (!fa) return 1;
    }

    int dom_mode = DOM_ALL;
    uint64_t dom_len = row_count;
    uint64_t ne_est = row_count;
    const uint32_t *d_ne_ids = nullptr;
    const uint32_t *d_codes = nullptr;
    const uint16_t *d_rlen = nullptr;
    bool use_vnative_filter = false;
    bool vnative_sparse = false;
    uint32_t vnative_sparse_cap = 0u;
    std::vector<PairVNativeTile> vnative_tiles;

    if (filter_str_col_idx != kNoCol) {
        ef = Store().Find({table_hash, row_count, filter_str_col_idx, 0});
        if (!ef) return 1;
        if (ef->layout == COL_VARCHAR_NATIVE_COMP && ef->vnative) {
            const auto &vn = *ef->vnative;
            ne_est = (vn.total_rows >= vn.empty_rows + vn.null_rows)
                         ? (vn.total_rows - vn.empty_rows - vn.null_rows)
                         : row_count;
            if (ne_est == 0ULL) return 0;
            use_vnative_filter = true;
            for (uint32_t s = 0u; s < vn.num_segs; ++s) {
                const uint32_t rc_s = vn.h_segs[s].row_count;
                for (uint32_t off = 0u; off < rc_s; off += 4096u) {
                    const uint32_t cnt = std::min<uint32_t>(4096u, rc_s - off);
                    vnative_tiles.push_back({s, off, cnt});
                }
            }
            if (ne_est <= row_count / 2ULL) {
                vnative_sparse = true;
                vnative_sparse_cap = static_cast<uint32_t>(
                    std::min<uint64_t>(row_count, ne_est + 4096ULL));
                dom_mode = DOM_SPARSE_IDS;
                dom_len = ne_est;
            } else {
                vnative_sparse = false;
                dom_mode = DOM_DENSE_ROW_LEN;
                dom_len = row_count;
            }
        } else if (ef->layout == COL_VARCHAR_DICT && ef->vdict) {
            const auto &cd = *ef->vdict;
            ne_est = (cd.total_rows >= cd.empty_rows + cd.null_rows)
                         ? (cd.total_rows - cd.empty_rows - cd.null_rows)
                         : row_count;
            if (ne_est == 0ULL) return 0;
            if (cd.d_ne_row_ids != nullptr) {
                if (cd.ne_rows == 0u) return 0;
                dom_mode = DOM_SPARSE_IDS;
                dom_len = cd.ne_rows;
                ne_est = cd.ne_rows;
                d_ne_ids = cd.d_ne_row_ids;
            } else if (cd.d_row_codes != nullptr) {
                dom_mode = DOM_DENSE_DICT_CODES;
                dom_len = row_count;
                d_codes = cd.d_row_codes;
            } else {
                return 1;
            }
        } else if (ef->layout == COL_VARCHAR_FLAT && ef->vflat) {
            const auto &cf = *ef->vflat;
            if (cf.ne_rows == 0u) return 0;
            ne_est = cf.ne_rows;
            if (cf.d_ne_row_ids != nullptr) {
                dom_mode = DOM_SPARSE_IDS;
                dom_len = cf.ne_rows;
                d_ne_ids = cf.d_ne_row_ids;
            } else if (cf.d_row_len != nullptr) {
                dom_mode = DOM_DENSE_ROW_LEN;
                dom_len = row_count;
                d_rlen = cf.d_row_len;
            } else {
                return 1;
            }
        } else if (ef->layout == COL_VARCHAR_COMP && ef->vcomp) {
            const auto &cc = *ef->vcomp;
            ne_est = (cc.total_rows >= cc.empty_rows + cc.null_rows)
                         ? (cc.total_rows - cc.empty_rows - cc.null_rows)
                         : row_count;
            if (ne_est == 0ULL) return 0;
            if (cc.d_row_len != nullptr) {
                dom_mode = DOM_DENSE_ROW_LEN;
                dom_len = row_count;
                d_rlen = cc.d_row_len;
            } else {
                return 1;
            }
        } else {
            return 1;
        }
    }

    if (dom_len == 0ULL) return 0;

    const auto &c0 = *f0;
    const auto &c1 = *f1;
    const GpuFixedCol *csum = fs.get();
    const GpuFixedCol *cavg = fa.get();
    const bool sum_use_count = (csum != nullptr && csum->d_valid == nullptr);
    const bool avg_use_count = (cavg != nullptr && cavg->d_valid == nullptr);

    // - <= 2M surviving rows: direct insert into Spin-Free HeavyTable (no Bloom pass).
    // - 2M..30M surviving rows: single-level 8 MiB Blocked 64-bit Bloom (16 MiB total).
    // - >= 30M surviving rows: Cascaded 2-Level L2-Resident Blocked 64-bit Bloom:
    //     L1 (32 MiB A + 32 MiB B, k=2) -> SMEM-coalesced compact (~27.6M rows) + free count==1 capture
    //     -> L2 (32 MiB A + 32 MiB B, k=3 independent hashes -> ~515K rows) -> 256 MiB HeavyTable!
    const bool use_bloom = (ne_est > (1ULL << 21));
    const bool use_cascade = (ne_est >= 30000000ULL);
    uint32_t bloom_u64s = 0u;
    uint32_t hcap = 4096u;
    if (use_bloom) {
        bloom_u64s = use_cascade ? (1u << 22) : (1u << 20);
        hcap = 1u << 22;
    } else {
        const uint64_t goal = std::min<uint64_t>(ne_est * 2ULL, 1ULL << 22);
        while (hcap < goal) hcap <<= 1u;
    }

    const size_t vn_filter_bytes =
        use_vnative_filter
            ? (Align256(vnative_tiles.size() * sizeof(PairVNativeTile)) +
               Align256(vnative_sparse
                            ? (size_t(vnative_sparse_cap) * sizeof(uint32_t))
                            : (size_t(row_count) * sizeof(uint16_t))) +
               512u)
            : 0u;
    const size_t bloom_bytes = use_bloom ? (size_t(bloom_u64s) * sizeof(uint64_t)) : 0u;
    const size_t htable_bytes = size_t(hcap) * sizeof(ResPairSlot);
    const uint64_t surv_alloc_len =
        (use_vnative_filter && vnative_sparse) ? static_cast<uint64_t>(vnative_sparse_cap) : dom_len;
    const size_t surv_bytes = use_cascade ? (size_t(surv_alloc_len) * sizeof(uint32_t)) : 0u;
    const size_t l1_ones_bytes = use_cascade ? (size_t(window) * sizeof(ResPairAggRow)) : 0u;
    // Stage 1 / Stage 2B write bloom_a (aliased into d_htable storage, always >= bloom_bytes) + bloom_b.
    constexpr uint32_t kMetaWords = 72u; // [0..63]=hist, [64]=cand_cnt, [65]=ones_cnt, [66]=retry, [67]=surv_cnt, [68]=l1_ones_cnt
    const size_t need = vn_filter_bytes + Align256(bloom_bytes) + Align256(htable_bytes) +
                        Align256(surv_bytes) + Align256(l1_ones_bytes) +
                        Align256(size_t(kPairMaxCands) * sizeof(ResPairAggRow)) + 8192u;

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream;

    BumpAlloc ba(sc.d_base, sc.d_cap);
    if (use_vnative_filter) {
        PairVNativeTile *d_vn_tiles =
            vnative_tiles.empty() ? nullptr : ba.Alloc<PairVNativeTile>(vnative_tiles.size());
        uint32_t *d_vn_cnt = ba.Alloc<uint32_t>(2u);
        uint32_t *d_vn_rids = vnative_sparse ? ba.Alloc<uint32_t>(vnative_sparse_cap) : nullptr;
        uint16_t *d_vn_rlen = !vnative_sparse ? ba.Alloc<uint16_t>(row_count) : nullptr;
        if (!d_vn_cnt || (!vnative_tiles.empty() && !d_vn_tiles) ||
            (vnative_sparse && !d_vn_rids) || (!vnative_sparse && !d_vn_rlen)) {
            return -1;
        }
        if (!vnative_tiles.empty()) {
            if (hipMemcpyAsync(d_vn_tiles, vnative_tiles.data(),
                               vnative_tiles.size() * sizeof(PairVNativeTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const unsigned vblks =
                std::min<unsigned>(4096u, static_cast<unsigned>(vnative_tiles.size()));
            const VNativeColView vview = MakeVNativeColView(*ef->vnative);
            if (vnative_sparse) {
                if (hipMemsetAsync(d_vn_cnt, 0, 2u * sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                PairVNativeCompactNonEmptyKernel<<<vblks, 256, 0, stream>>>(
                    vview, d_vn_tiles, static_cast<uint32_t>(vnative_tiles.size()),
                    d_vn_rids, vnative_sparse_cap, d_vn_cnt, d_vn_cnt + 1);
                uint32_t *h_vc = reinterpret_cast<uint32_t *>(sc.h_meta);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_vc, d_vn_cnt, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (h_vc[1] != 0u) return 1;
                dom_len = static_cast<uint64_t>(h_vc[0]);
                if (dom_len == 0ULL) return 0;
                d_ne_ids = d_vn_rids;
            } else {
                PairVNativeFillRowLenKernel<<<vblks, 256, 0, stream>>>(
                    vview, d_vn_tiles, static_cast<uint32_t>(vnative_tiles.size()), d_vn_rlen);
                if (hipGetLastError() != hipSuccess) return -1;
                d_rlen = d_vn_rlen;
            }
        }
    }
    uint64_t *d_bloom_b = use_bloom ? ba.Alloc<uint64_t>(bloom_u64s) : nullptr;
    ResPairSlot *d_htable = ba.Alloc<ResPairSlot>(hcap);
    uint32_t *d_surv_rids = use_cascade ? ba.Alloc<uint32_t>(surv_alloc_len) : nullptr;
    ResPairAggRow *d_l1_ones = use_cascade ? ba.Alloc<ResPairAggRow>(window) : nullptr;
    ResPairAggRow *d_cands = ba.Alloc<ResPairAggRow>(kPairMaxCands);
    uint32_t *d_meta = ba.Alloc<uint32_t>(kMetaWords);
    if (!d_htable || !d_cands || !d_meta || (use_bloom && !d_bloom_b) ||
        (use_cascade && (!d_surv_rids || !d_l1_ones)))
        return -1;

    uint32_t *d_hist = d_meta;
    uint32_t *d_cand_cnt = d_meta + 64u;
    uint32_t *d_ones_cnt = d_meta + 65u;
    uint32_t *d_retry = d_meta + 66u;
    uint32_t *d_surv_cnt = d_meta + 67u;
    uint32_t *d_l1_ones_cnt = d_meta + 68u;

    const unsigned dom_blks =
        static_cast<unsigned>(std::min<uint64_t>((dom_len + 255ULL) / 256ULL, 1ULL << 20));
    const uint32_t bloom_word_mask = use_bloom ? (bloom_u64s - 1u) : 0u;
    uint32_t surv_cnt = 0u;
    uint32_t l1_ones_got = 0u;

    if (use_cascade) {
        uint64_t *d_bloom_a = reinterpret_cast<uint64_t *>(d_htable);
        // Stage 1: L1 Blocked Bloom Mark (32 MiB A + 32 MiB B)
        if (hipMemsetAsync(d_bloom_a, 0, bloom_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_bloom_b, 0, bloom_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_surv_cnt, 0, 2u * sizeof(uint32_t), stream) != hipSuccess)
            return -1;
        LaunchPairBloomMark<1>(dom_mode, dom_blks, stream, c0, c1,
                               d_ne_ids, d_codes, d_rlen, dom_len,
                               d_bloom_a, d_bloom_b, bloom_word_mask);
        // Stage 2A: Compact L1 survivors + capture exact count==1 rows from !in_bloom_b1 for free
        const unsigned compact_blks =
            static_cast<unsigned>(std::min<uint64_t>((dom_len + 255ULL) / 256ULL, 4096ULL));
        LaunchPairCascadeCompact(dom_mode, compact_blks, stream, c0, c1, csum, cavg,
                                 d_ne_ids, d_codes, d_rlen, dom_len,
                                 d_bloom_b, bloom_word_mask, window,
                                 d_surv_rids, d_surv_cnt, d_l1_ones, d_l1_ones_cnt);
        uint32_t *h_pair_cnts = reinterpret_cast<uint32_t *>(sc.h_meta);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_pair_cnts, d_surv_cnt, 2u * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        surv_cnt = h_pair_cnts[0];
        l1_ones_got = std::min<uint32_t>(h_pair_cnts[1], window);
        if (surv_cnt == 0u) {
            if (l1_ones_got == 0u) {
                *written = 0;
                return 0;
            }
            ResPairAggRow *h_ones = reinterpret_cast<ResPairAggRow *>(sc.h_meta);
            if (hipMemcpyAsync(h_ones, d_l1_ones, size_t(l1_ones_got) * sizeof(ResPairAggRow),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            std::sort(h_ones, h_ones + l1_ones_got,
                      [](const ResPairAggRow &a, const ResPairAggRow &b) {
                          const bool a0n = (a.key_valid_mask & 1u) == 0u;
                          const bool b0n = (b.key_valid_mask & 1u) == 0u;
                          if (a0n != b0n) return a0n < b0n;
                          if (!a0n && a.key0 != b.key0) return a.key0 < b.key0;
                          const bool a1n = (a.key_valid_mask & 2u) == 0u;
                          const bool b1n = (b.key_valid_mask & 2u) == 0u;
                          if (a1n != b1n) return a1n < b1n;
                          return (!a1n) ? (a.key1 < b.key1) : false;
                      });
            const unsigned take_n = std::min<unsigned>(window, l1_ones_got);
            std::memcpy(out, h_ones, size_t(take_n) * sizeof(ResPairAggRow));
            *written = take_n;
            return 0;
        }
        // Stage 2B: L2 Independent Blocked Bloom Mark (k=3 bits, 32 MiB A + 32 MiB B) on surv_cnt rows
        const unsigned surv_blks =
            static_cast<unsigned>(std::min<uint64_t>((uint64_t(surv_cnt) + 255ULL) / 256ULL, 1ULL << 20));
        if (hipMemsetAsync(d_bloom_a, 0, bloom_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_bloom_b, 0, bloom_bytes, stream) != hipSuccess)
            return -1;
        LaunchPairBloomMark<2>(DOM_SPARSE_IDS, surv_blks, stream, c0, c1,
                               d_surv_rids, nullptr, nullptr, surv_cnt,
                               d_bloom_a, d_bloom_b, bloom_word_mask);
        if (hipGetLastError() != hipSuccess) return -1;

        // Stage 3: Zero heavy-hitter table & insert L2 survivors (~515K rows into 4M slots)
        if (hipMemsetAsync(d_htable, 0, htable_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_meta, 0, size_t(kMetaWords) * sizeof(uint32_t), stream) != hipSuccess)
            return -1;
        LaunchPairHeavyInsertTyped<true, 2>(DOM_SPARSE_IDS, surv_blks, stream, c0, c1, csum, cavg,
                                            d_surv_rids, nullptr, nullptr, surv_cnt,
                                            d_bloom_b, bloom_word_mask, d_htable, hcap - 1u,
                                            d_retry);
        if (hipGetLastError() != hipSuccess) return -1;
    } else if (use_bloom) {
        uint64_t *d_bloom_a = reinterpret_cast<uint64_t *>(d_htable);
        if (hipMemsetAsync(d_bloom_a, 0, bloom_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_bloom_b, 0, bloom_bytes, stream) != hipSuccess)
            return -1;
        LaunchPairBloomMark<1>(dom_mode, dom_blks, stream, c0, c1,
                               d_ne_ids, d_codes, d_rlen, dom_len,
                               d_bloom_a, d_bloom_b, bloom_word_mask);
        if (hipGetLastError() != hipSuccess) return -1;

        if (hipMemsetAsync(d_htable, 0, htable_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_meta, 0, size_t(kMetaWords) * sizeof(uint32_t), stream) != hipSuccess)
            return -1;
        LaunchPairHeavyInsertTyped<true, 1>(dom_mode, dom_blks, stream, c0, c1, csum, cavg,
                                            d_ne_ids, d_codes, d_rlen, dom_len,
                                            d_bloom_b, bloom_word_mask, d_htable, hcap - 1u,
                                            d_retry);
        if (hipGetLastError() != hipSuccess) return -1;
    } else {
        if (hipMemsetAsync(d_htable, 0, htable_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_meta, 0, size_t(kMetaWords) * sizeof(uint32_t), stream) != hipSuccess)
            return -1;
        LaunchPairHeavyInsertTyped<false, 1>(dom_mode, dom_blks, stream, c0, c1, csum, cavg,
                                             d_ne_ids, d_codes, d_rlen, dom_len,
                                             nullptr, 0u, d_htable, hcap - 1u, d_retry);
        if (hipGetLastError() != hipSuccess) return -1;
    }

    const unsigned scan_blks =
        static_cast<unsigned>(std::min<uint32_t>((hcap + 255u) / 256u, 1024u));
    const uint64_t min_valid_cnt = use_bloom ? 2ULL : 1ULL;
    ResPairHistAndSpecCollectKernel<<<scan_blks, 256, 0, stream>>>(
        d_htable, hcap, c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
        sum_use_count, avg_use_count, min_valid_cnt, d_hist, d_cands, d_cand_cnt);

    uint32_t *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_meta, d_meta, size_t(kMetaWords) * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    uint32_t hist_local[64];
    std::memcpy(hist_local, h_meta, sizeof(hist_local));
    const uint32_t spec_cnt = h_meta[64];
    const uint32_t retry_val = h_meta[66];
    if (retry_val != 0u) return 1;

    const int min_bin = use_bloom ? 1 : 0;
    uint64_t total_ge_min = 0ULL;
    int cutoff_bin = -1;
    uint64_t est_at_cutoff = 0ULL;
    for (int b = 63; b >= min_bin; --b) {
        total_ge_min += hist_local[b];
        if (cutoff_bin < 0 && total_ge_min >= window) {
            cutoff_bin = b;
            est_at_cutoff = total_ge_min;
        }
    }

    uint32_t *h_scalar = reinterpret_cast<uint32_t *>(sc.h_meta);
    uint32_t cand_cnt = 0u;

    if (use_bloom && total_ge_min < window) {
        // Exact completion when groups_ge2 == 0 or groups_ge2 < window:
        // All groups with count >= 2 are ALREADY in d_cands[0 .. n_ge2 - 1] from speculative pass!
        // Remaining (window - n_ge2) groups have exact count == 1:
        //   1) !in_bloomB rows (guaranteed disjoint from d_htable & global count == 1)
        //   2) d_htable count == 1 rows (BloomB false positives), only if !in_bloomB had < need_ones
        const uint32_t n_ge2 = static_cast<uint32_t>(total_ge_min);
        if (n_ge2 > 0u && spec_cnt != n_ge2) {
            // Defensive re-collect of count >= 2 if ever needed
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            ResPairCollectKernel<<<scan_blks, 256, 0, stream>>>(
                d_htable, hcap, c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
                sum_use_count, avg_use_count, 2ULL, d_cands, d_cand_cnt);
            if (hipGetLastError() != hipSuccess) return -1;
        }

        const uint32_t need_ones = window - n_ge2;
        uint32_t got_ones = 0u;

        if (use_cascade && l1_ones_got > 0u) {
            const uint32_t take_l1 = std::min<uint32_t>(l1_ones_got, need_ones);
            if (hipMemcpyAsync(d_cands + n_ge2, d_l1_ones,
                               size_t(take_l1) * sizeof(ResPairAggRow),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess)
                return -1;
            got_ones += take_l1;
        }

        if (got_ones < need_ones) {
            const uint32_t rem_b = need_ones - got_ones;
            const unsigned ones_blks = use_cascade
                                           ? std::max<unsigned>(1u, std::min<unsigned>((surv_cnt + 255u) / 256u, 32u))
                                           : std::max<unsigned>(1u, std::min<unsigned>(dom_blks, 32u));
            if (use_cascade) {
                LaunchPairCollectCountOne<2>(DOM_SPARSE_IDS, ones_blks, stream, c0, c1, csum, cavg,
                                             d_surv_rids, nullptr, nullptr, surv_cnt,
                                             d_bloom_b, bloom_word_mask, rem_b,
                                             d_cands + n_ge2 + got_ones, d_ones_cnt);
            } else {
                LaunchPairCollectCountOne<1>(dom_mode, ones_blks, stream, c0, c1, csum, cavg,
                                             d_ne_ids, d_codes, d_rlen, dom_len,
                                             d_bloom_b, bloom_word_mask, rem_b,
                                             d_cands + n_ge2 + got_ones, d_ones_cnt);
            }
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_scalar, d_ones_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            got_ones += std::min<uint32_t>(*h_scalar, rem_b);
        }

        if (got_ones < need_ones) {
            const uint32_t rem_ones = need_ones - got_ones;
            if (hipMemsetAsync(d_ones_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            ResPairCollectTableCountOneKernel<<<scan_blks, 256, 0, stream>>>(
                d_htable, hcap, c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
                sum_use_count, avg_use_count, rem_ones, d_cands + n_ge2 + got_ones, d_ones_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_scalar, d_ones_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            got_ones += std::min<uint32_t>(*h_scalar, rem_ones);
        }
        cand_cnt = n_ge2 + got_ones;
    } else if (total_ge_min == 0ULL) {
        *written = 0;
        return 0;
    } else if (total_ge_min <= kPairMaxCands && spec_cnt == static_cast<uint32_t>(total_ge_min)) {
        // Speculative pass already collected ALL valid groups into d_cands!
        cand_cnt = spec_cnt;
    } else if (!use_bloom && cutoff_bin == 0) {
        // Non-Bloom table with > kPairMaxCands groups and fewer than `window` groups having count>=2
        uint64_t g_ge2 = 0ULL;
        for (int b = 63; b >= 1; --b) g_ge2 += hist_local[b];
        const uint32_t n_ge2 = static_cast<uint32_t>(g_ge2);
        if (n_ge2 >= window) return 1;

        if (n_ge2 > 0u) {
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            ResPairCollectKernel<<<scan_blks, 256, 0, stream>>>(
                d_htable, hcap, c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
                sum_use_count, avg_use_count, 2ULL, d_cands, d_cand_cnt);
            if (hipGetLastError() != hipSuccess) return -1;
        }
        const uint32_t need_ones = window - n_ge2;
        ResPairCollectTableCountOneKernel<<<scan_blks, 256, 0, stream>>>(
            d_htable, hcap, c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sum_use_count, avg_use_count, need_ones, d_cands + n_ge2, d_ones_cnt);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_scalar, d_ones_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        const uint32_t got_ones = std::min<uint32_t>(*h_scalar, need_ones);
        cand_cnt = n_ge2 + got_ones;
    } else {
        // Many groups (> kPairMaxCands): collect above exact cutoff threshold (binary search if bin > 16K)
        uint64_t min_thresh = (cutoff_bin >= min_bin) ? (1ULL << cutoff_bin) : min_valid_cnt;
        uint64_t collect_thresh = min_thresh;

        if (est_at_cutoff > kPairMaxCands) {
            uint64_t lo = min_thresh;
            uint64_t hi = (cutoff_bin >= 0 && cutoff_bin < 63)
                              ? ((1ULL << (cutoff_bin + 1)) - 1ULL)
                              : UINT64_MAX;
            uint64_t best_t = lo;
            uint32_t best_cnt = static_cast<uint32_t>(
                std::min<uint64_t>(est_at_cutoff, UINT32_MAX));
            for (int iter = 0; iter < 32 && lo < hi; ++iter) {
                const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1);
                if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
                    return -1;
                ResPairCountGeKernel<<<scan_blks, 256, 0, stream>>>(d_htable, hcap, mid,
                                                                    d_cand_cnt);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_scalar, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;
                if (*h_scalar >= window) {
                    lo = mid;
                    best_t = mid;
                    best_cnt = *h_scalar;
                    if (best_cnt <= kPairMaxCands) break;
                } else {
                    hi = mid - 1ULL;
                }
            }
            if (best_cnt > kPairMaxCands || best_cnt < window) return 1;
            collect_thresh = best_t;
        }

        if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
        ResPairCollectKernel<<<scan_blks, 256, 0, stream>>>(
            d_htable, hcap, c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sum_use_count, avg_use_count, collect_thresh, d_cands, d_cand_cnt);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_scalar, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        cand_cnt = *h_scalar;
        if (cand_cnt > kPairMaxCands) return 1;
    }

    if (cand_cnt == 0u) {
        *written = 0;
        return 0;
    }

    // D2H candidates into pinned sc.h_meta (<= 16384 * 80B = 1.31 MiB <= 8 MiB)
    ResPairAggRow *h_cands = reinterpret_cast<ResPairAggRow *>(sc.h_meta);
    if (hipMemcpyAsync(h_cands, d_cands, size_t(cand_cnt) * sizeof(ResPairAggRow),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    const unsigned take = std::min<unsigned>(window, cand_cnt);
    std::partial_sort(
        h_cands, h_cands + take, h_cands + cand_cnt,
        [](const ResPairAggRow &a, const ResPairAggRow &b) {
            if (a.count != b.count) return a.count > b.count;
            const bool a0 = (a.key_valid_mask & 1u) != 0u;
            const bool b0 = (b.key_valid_mask & 1u) != 0u;
            if (a0 != b0) return a0;
            if (a0 && a.key0 != b.key0) return a.key0 < b.key0;
            const bool a1 = (a.key_valid_mask & 2u) != 0u;
            const bool b1 = (b.key_valid_mask & 2u) != 0u;
            if (a1 != b1) return a1;
            if (a1 && a.key1 != b.key1) return a.key1 < b.key1;
            return false;
        });

    std::memcpy(out, h_cands, size_t(take) * sizeof(ResPairAggRow));
    *written = take;
    return 0;
}

} // namespace tqex_gpu_store_internal
