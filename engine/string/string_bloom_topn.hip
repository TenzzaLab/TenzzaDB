// SPDX-License-Identifier: Apache-2.0
// String Engine S5: Cascaded 2-level L2 Blocked Bloom heavy-hitter filter +
// lock-free 64-bit open-addressing hash verification + exact (count DESC, lex ASC)
// sorting + late LIMIT+OFFSET RowID materialization.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
// Backed by ScratchArenaPool with zero external framework dependency.

#include "tenzza_string_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_expr_api.h"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace tenzza::string::s5 {

// Placed in named namespace (outside anonymous namespace) for portable CUB / rocPRIM
// template instantiation without internal-linkage warnings.
struct TopKGroupKey {
    uint64_t count;
    uint64_t prefix64;
    uint32_t rid;
    uint32_t off;
    uint32_t len;
    uint32_t pad;
};

struct TopKGroupLess {
    const uint8_t *bytes;

    __host__ __device__ inline bool operator()(const TopKGroupKey &a,
                                               const TopKGroupKey &b) const {
        if (a.count != b.count) return a.count > b.count;
        if (a.prefix64 != b.prefix64) return a.prefix64 < b.prefix64;
        // Equal Prefix64 with min(len) < 8 guarantees identical prefix on min(len) bytes.
        if (a.len < 8u || b.len < 8u) {
            if (a.len != b.len) return a.len < b.len;
            return a.rid < b.rid;
        }
        const uint32_t min_len = (a.len < b.len) ? a.len : b.len;
        const uint8_t *pa = bytes + a.off;
        const uint8_t *pb = bytes + b.off;
        for (uint32_t k = 8u; k < min_len; ++k) {
            if (pa[k] != pb[k]) return pa[k] < pb[k];
        }
        if (a.len != b.len) return a.len < b.len;
        return a.rid < b.rid;
    }
};

namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr size_t kTempSlackBytes = 65536u;
constexpr uint64_t kMaxHashCacheRows = 2000000ULL;
constexpr uint64_t kMaxPackedRowCount = 0xFFFFFFFEULL;
constexpr uint64_t kMaxHashTableCap = 1ULL << 31;
constexpr uint64_t kRadix = 257ULL;
constexpr uint32_t kRadixBytes = 7u;

// 64-byte L2 cache-line aligned 2-bit Blocked Bloom filter block (256 bit positions):
// seen_once tracks first sighting; seen_twice tracks >= 2 sightings (zero false negatives).
struct alignas(64) L2BloomBlock {
    uint32_t seen_once[8];
    uint32_t seen_twice[8];
};
static_assert(sizeof(L2BloomBlock) == 64u, "L2BloomBlock must fit one 64-byte L2 cache line");

// Lock-free open-addressing hash slot: packed == 0ULL means empty; otherwise
// (uint64_t(hash_fp32) << 32) | uint64_t(owner_row_id + 1u).
struct StringHashSlot {
    uint64_t packed;
    uint64_t count;
};
static_assert(sizeof(StringHashSlot) == 16u, "StringHashSlot must be 16 bytes");

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddOverflow(size_t a, size_t b, size_t *out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return true;
    *out = a + b;
    return false;
}

inline bool AlignRegionBytes(uint64_t count, size_t elem_size, size_t *out) {
    if (count > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
    size_t raw = 0u;
    if (MulOverflow(static_cast<size_t>(count), elem_size, &raw)) return false;
    if (raw > std::numeric_limits<size_t>::max() - kScratchAlign) return false;
    *out = AlignUp(raw == 0u ? kScratchAlign : raw);
    return true;
}

inline uint64_t NextPow2U64(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    v |= v >> 32u;
    return v + 1ULL;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0u) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1u) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_STRING_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_STRING_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_STRING_ERR_INVALID_ARG;
    return TENZZA_STRING_OK;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return false;
        return !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) (void)hipEventDestroy(ev);
    }
};

// ---------------------------------------------------------------------------
// Device Helpers: Span Resolution, 64-bit String Hash, L2 Blocked Bloom, Keys
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool RowIsActive(const uint64_t *valid_bits,
                                            const uint64_t *filter_bits,
                                            uint64_t row) {
    return tenzza::runtime::prim::BitmaskRowValid(valid_bits, row) &&
           tenzza::runtime::prim::BitmaskRowValid(filter_bits, row);
}

__device__ __forceinline__ bool ResolveRowSpan(const uint32_t *offsets,
                                               const uint32_t *lengths,
                                               uint64_t byte_count,
                                               const uint8_t *bytes,
                                               uint64_t row,
                                               uint32_t &off_out,
                                               uint32_t &len_out) {
    const uint32_t off = offsets[row];
    uint32_t len = 0u;
    if (lengths != nullptr) {
        len = lengths[row];
    } else {
        const uint32_t end_off = offsets[row + 1u];
        if (end_off < off) return false;
        len = end_off - off;
    }
    if (len > 0u) {
        if (bytes == nullptr) return false;
        if (byte_count > 0u &&
            static_cast<uint64_t>(off) + static_cast<uint64_t>(len) > byte_count) {
            return false;
        }
    }
    off_out = off;
    len_out = len;
    return true;
}

__device__ __forceinline__ uint64_t Mix64(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31u;
    return x;
}

__device__ __forceinline__ uint64_t HashString64(const uint8_t *bytes, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xD6E8FEB86659FD93ULL);
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        const uint64_t v = static_cast<uint64_t>(bytes[i]) |
                           (static_cast<uint64_t>(bytes[i + 1u]) << 8u) |
                           (static_cast<uint64_t>(bytes[i + 2u]) << 16u) |
                           (static_cast<uint64_t>(bytes[i + 3u]) << 24u) |
                           (static_cast<uint64_t>(bytes[i + 4u]) << 32u) |
                           (static_cast<uint64_t>(bytes[i + 5u]) << 40u) |
                           (static_cast<uint64_t>(bytes[i + 6u]) << 48u) |
                           (static_cast<uint64_t>(bytes[i + 7u]) << 56u);
        h ^= Mix64(v ^ 0xA0761D6478BD642FULL);
        h = (h << 27u) | (h >> 37u);
        h = h * 0x9E3779B185EBCA87ULL + 0x517CC1B727220A95ULL;
    }
    if (i < len) {
        uint64_t tail = 0ULL;
        for (uint32_t k = 0u; i + k < len; ++k) {
            tail |= static_cast<uint64_t>(bytes[i + k]) << (k << 3u);
        }
        h ^= Mix64(tail ^ (static_cast<uint64_t>(len - i) << 56u));
    }
    return Mix64(h);
}

// Computes block index and 3 guaranteed pairwise-distinct bit positions in [0..255].
__device__ __forceinline__ void BloomAddress(uint64_t h,
                                             uint32_t block_mask,
                                             uint32_t &blk_idx,
                                             uint32_t &b0,
                                             uint32_t &b1,
                                             uint32_t &b2) {
    blk_idx = static_cast<uint32_t>(h) & block_mask;
    const uint64_t h2 = h >> 24u;
    b0 = static_cast<uint32_t>(h2) & 255u;
    b1 = (b0 + 1u + (static_cast<uint32_t>(h2 >> 8u) % 85u)) & 255u;
    b2 = (b1 + 1u + (static_cast<uint32_t>(h2 >> 16u) % 85u)) & 255u;
}

__device__ __forceinline__ void BloomMarkBit(L2BloomBlock &blk, uint32_t bit_pos) {
    const uint32_t w = bit_pos >> 5u;
    const uint32_t m = 1u << (bit_pos & 31u);
    // Read-before-write eliminates L2 atomic contention on hot heavy-hitter strings.
    if ((__hip_atomic_load(&blk.seen_twice[w], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & m) !=
        0u) {
        return;
    }
    const uint32_t prev = atomicOr(&blk.seen_once[w], m);
    if ((prev & m) != 0u) {
        atomicOr(&blk.seen_twice[w], m);
    }
}

__device__ __forceinline__ bool BloomTestSeenTwice(const L2BloomBlock &blk,
                                                   uint32_t b0,
                                                   uint32_t b1,
                                                   uint32_t b2) {
    return ((blk.seen_twice[b0 >> 5u] & (1u << (b0 & 31u))) != 0u) &&
           ((blk.seen_twice[b1 >> 5u] & (1u << (b1 & 31u))) != 0u) &&
           ((blk.seen_twice[b2 >> 5u] & (1u << (b2 & 31u))) != 0u);
}

__device__ __forceinline__ bool RowStringEquals(const uint8_t *bytes,
                                                const uint32_t *offsets,
                                                const uint32_t *lengths,
                                                uint32_t off_a,
                                                uint32_t len_a,
                                                uint32_t row_b) {
    const uint32_t off_b = offsets[row_b];
    const uint32_t len_b = (lengths != nullptr) ? lengths[row_b] : (offsets[row_b + 1u] - off_b);
    if (len_a != len_b) return false;
    if (len_a == 0u || off_a == off_b) return true;
    const uint8_t *pa = bytes + off_a;
    const uint8_t *pb = bytes + off_b;
    for (uint32_t k = 0u; k < len_a; ++k) {
        if (pa[k] != pb[k]) return false;
    }
    return true;
}

__device__ __forceinline__ uint64_t EncodeRadix257(const uint8_t *bytes, uint32_t len) {
    uint64_t key = 0ULL;
#pragma unroll
    for (uint32_t k = 0u; k < kRadixBytes; ++k) {
        const uint64_t digit = (k < len) ? (static_cast<uint64_t>(bytes[k]) + 1ULL) : 0ULL;
        key = key * kRadix + digit;
    }
    return key;
}

__device__ __forceinline__ uint64_t EncodePrefix64(const uint8_t *bytes, uint32_t len) {
    uint64_t pfx = 0ULL;
    const uint32_t n = (len < 8u) ? len : 8u;
    for (uint32_t k = 0u; k < n; ++k) {
        pfx |= static_cast<uint64_t>(bytes[k]) << (56u - (k << 3u));
    }
    return pfx;
}

// ---------------------------------------------------------------------------
// GPU Kernels (100% wave32/wave64 safe, zero warp-size assumptions)
// ---------------------------------------------------------------------------

__global__ void BloomBuildKernel(const uint8_t *__restrict__ bytes,
                                 const uint32_t *__restrict__ offsets,
                                 const uint32_t *__restrict__ lengths,
                                 const uint64_t *__restrict__ valid_bits,
                                 const uint64_t *__restrict__ filter_bits,
                                 uint64_t row_count,
                                 uint64_t byte_count,
                                 L2BloomBlock *__restrict__ d_bloom,
                                 uint32_t block_mask,
                                 uint64_t *__restrict__ d_hashes_or_null,
                                 uint64_t *__restrict__ d_ctrl) {
    // d_ctrl[0] = active_rows, d_ctrl[1] = oob_flag
    __shared__ uint64_t s_active[kBlockThreads];
    __shared__ uint32_t s_oob;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_oob = 0u;
    __syncthreads();

    uint64_t local_active = 0ULL;
    uint32_t local_oob = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
         row < row_count; row += stride) {
        if (!RowIsActive(valid_bits, filter_bits, row)) continue;
        uint32_t off = 0u, len = 0u;
        if (!ResolveRowSpan(offsets, lengths, byte_count, bytes, row, off, len)) {
            local_oob = 1u;
            continue;
        }
        ++local_active;
        const uint8_t *ptr = (len > 0u) ? (bytes + off) : nullptr;
        const uint64_t h = HashString64(ptr, len);
        if (d_hashes_or_null != nullptr) d_hashes_or_null[row] = h;
        uint32_t blk_idx = 0u, b0 = 0u, b1 = 0u, b2 = 0u;
        BloomAddress(h, block_mask, blk_idx, b0, b1, b2);
        L2BloomBlock &blk = d_bloom[blk_idx];
        BloomMarkBit(blk, b0);
        BloomMarkBit(blk, b1);
        BloomMarkBit(blk, b2);
    }

    s_active[tid] = local_active;
    if (local_oob != 0u) atomicOr(&s_oob, 1u);
    __syncthreads();
    for (uint32_t off = kBlockThreads >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) s_active[tid] += s_active[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_active[0] > 0ULL) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&d_ctrl[0]),
                      static_cast<unsigned long long>(s_active[0]));
        }
        if (s_oob != 0u) {
            atomicOr(reinterpret_cast<unsigned long long *>(&d_ctrl[1]), 1ULL);
        }
    }
}

template <bool UseBloomFilter>
__global__ void HashTableInsertKernel(const uint8_t *__restrict__ bytes,
                                      const uint32_t *__restrict__ offsets,
                                      const uint32_t *__restrict__ lengths,
                                      const uint64_t *__restrict__ valid_bits,
                                      const uint64_t *__restrict__ filter_bits,
                                      uint64_t row_count,
                                      const L2BloomBlock *__restrict__ d_bloom,
                                      uint32_t block_mask,
                                      const uint64_t *__restrict__ d_hashes_or_null,
                                      StringHashSlot *__restrict__ table,
                                      uint32_t ht_mask,
                                      uint32_t max_probe,
                                      uint64_t *__restrict__ d_overflow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        if (!RowIsActive(valid_bits, filter_bits, row)) continue;

        uint64_t h = 0ULL;
        uint32_t off = 0u, len = 0u;
        bool span_loaded = false;
        if (d_hashes_or_null != nullptr) {
            h = d_hashes_or_null[row];
        } else {
            off = offsets[row];
            len = (lengths != nullptr) ? lengths[row] : (offsets[row + 1u] - off);
            span_loaded = true;
            const uint8_t *ptr = (len > 0u) ? (bytes + off) : nullptr;
            h = HashString64(ptr, len);
        }

        if constexpr (UseBloomFilter) {
            uint32_t blk_idx = 0u, b0 = 0u, b1 = 0u, b2 = 0u;
            BloomAddress(h, block_mask, blk_idx, b0, b1, b2);
            if (!BloomTestSeenTwice(d_bloom[blk_idx], b0, b1, b2)) continue;
        }

        if (!span_loaded) {
            off = offsets[row];
            len = (lengths != nullptr) ? lengths[row] : (offsets[row + 1u] - off);
        }

        const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32u)) & ht_mask;
        const uint32_t fp32 = static_cast<uint32_t>(h >> 32u);
        const uint64_t my_packed =
            (static_cast<uint64_t>(fp32) << 32u) | static_cast<uint64_t>(static_cast<uint32_t>(row) + 1u);

        bool inserted = false;
        for (uint32_t p = 0u; p < max_probe; ++p) {
            const uint32_t s = (base + p) & ht_mask;
            uint64_t cur =
                __hip_atomic_load(&table[s].packed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<unsigned long long *>(&table[s].packed), 0ULL,
                              static_cast<unsigned long long>(my_packed)));
                if (prev == 0ULL) {
                    atomicAdd(reinterpret_cast<unsigned long long *>(&table[s].count), 1ULL);
                    inserted = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == fp32) {
                const uint32_t owner_row = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                // Mandatory exact byte-for-byte equality verification prevents hash collision merges.
                if (RowStringEquals(bytes, offsets, lengths, off, len, owner_row)) {
                    atomicAdd(reinterpret_cast<unsigned long long *>(&table[s].count), 1ULL);
                    inserted = true;
                    break;
                }
            }
        }
        if (!inserted) {
            atomicOr(reinterpret_cast<unsigned long long *>(d_overflow), 1ULL);
        }
    }
}

__global__ void CountHashSlotsKernel(const StringHashSlot *__restrict__ table,
                                     uint64_t ht_cap,
                                     uint64_t *__restrict__ d_occ_heavy) {
    // d_occ_heavy[0] = total occupied (count >= 1), d_occ_heavy[1] = heavy hitters (count >= 2)
    __shared__ uint64_t s_occ[kBlockThreads];
    __shared__ uint64_t s_heavy[kBlockThreads];
    const uint32_t tid = threadIdx.x;

    uint64_t loc_occ = 0ULL;
    uint64_t loc_heavy = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < ht_cap;
         i += stride) {
        if (table[i].packed != 0ULL) {
            const uint64_t c = table[i].count;
            if (c >= 1ULL) ++loc_occ;
            if (c >= 2ULL) ++loc_heavy;
        }
    }

    s_occ[tid] = loc_occ;
    s_heavy[tid] = loc_heavy;
    __syncthreads();
    for (uint32_t off = kBlockThreads >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_occ[tid] += s_occ[tid + off];
            s_heavy[tid] += s_heavy[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_occ[0] > 0ULL) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&d_occ_heavy[0]),
                      static_cast<unsigned long long>(s_occ[0]));
        }
        if (s_heavy[0] > 0ULL) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&d_occ_heavy[1]),
                      static_cast<unsigned long long>(s_heavy[0]));
        }
    }
}

__global__ void CompactHashSlotsKernel(const StringHashSlot *__restrict__ table,
                                       uint64_t ht_cap,
                                       uint64_t min_count,
                                       uint64_t *__restrict__ out_counts,
                                       uint32_t *__restrict__ out_rids,
                                       uint32_t *__restrict__ d_out_pos) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t block_i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; block_i < ht_cap;
         block_i += block_stride) {
        const uint64_t idx = block_i + tid;
        uint64_t cnt = 0ULL;
        uint32_t rid = 0u;
        uint32_t take = 0u;
        if (idx < ht_cap) {
            const uint64_t packed = table[idx].packed;
            if (packed != 0ULL) {
                cnt = table[idx].count;
                if (cnt >= min_count) {
                    rid = static_cast<uint32_t>(packed & 0xFFFFFFFFULL) - 1u;
                    take = 1u;
                }
            }
        }
        s_scan[tid] = take;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t v = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += v;
            __syncthreads();
        }
        if (tid == kBlockThreads - 1u) {
            const uint32_t total = s_scan[tid];
            s_base = (total > 0u) ? atomicAdd(d_out_pos, total) : 0u;
        }
        __syncthreads();
        if (take != 0u) {
            const uint32_t pos = s_base + s_scan[tid] - 1u;
            out_counts[pos] = cnt;
            out_rids[pos] = rid;
        }
        __syncthreads();
    }
}

__global__ void FindDescCutoffBandKernel(const uint64_t *__restrict__ sorted_desc,
                                         uint64_t n,
                                         uint64_t k_idx,
                                         uint64_t *__restrict__ out_bounds) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const uint64_t cutoff = sorted_desc[k_idx];
    uint64_t lo = 0ULL, hi = k_idx + 1ULL;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (sorted_desc[mid] > cutoff) lo = mid + 1ULL;
        else hi = mid;
    }
    const uint64_t above_cnt = lo;
    lo = k_idx + 1ULL;
    hi = n;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (sorted_desc[mid] >= cutoff) lo = mid + 1ULL;
        else hi = mid;
    }
    out_bounds[0] = above_cnt;
    out_bounds[1] = lo;
}

__global__ void ComputeBandRadix257Kernel(const uint8_t *__restrict__ bytes,
                                          const uint32_t *__restrict__ offsets,
                                          const uint32_t *__restrict__ lengths,
                                          const uint32_t *__restrict__ band_rids,
                                          uint64_t band_size,
                                          uint64_t *__restrict__ out_b257) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < band_size; i += stride) {
        const uint32_t rid = band_rids[i];
        const uint32_t off = offsets[rid];
        const uint32_t len = (lengths != nullptr) ? lengths[rid] : (offsets[rid + 1u] - off);
        const uint8_t *ptr = (len > 0u) ? (bytes + off) : nullptr;
        out_b257[i] = EncodeRadix257(ptr, len);
    }
}

__global__ void FindAscCutoffEndKernel(const uint64_t *__restrict__ sorted_asc,
                                       uint64_t n,
                                       uint64_t k_idx,
                                       uint64_t *__restrict__ out_end) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const uint64_t cutoff = sorted_asc[k_idx];
    uint64_t lo = k_idx + 1ULL, hi = n;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (sorted_asc[mid] <= cutoff) lo = mid + 1ULL;
        else hi = mid;
    }
    *out_end = lo;
}

__global__ void PackTopKGroupKeysKernel(const uint8_t *__restrict__ bytes,
                                        const uint32_t *__restrict__ offsets,
                                        const uint32_t *__restrict__ lengths,
                                        const uint64_t *__restrict__ counts,
                                        const uint32_t *__restrict__ rids,
                                        uint64_t n,
                                        TopKGroupKey *__restrict__ out_keys,
                                        uint32_t *__restrict__ out_vals) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const uint32_t rid = rids[i];
        const uint32_t off = offsets[rid];
        const uint32_t len = (lengths != nullptr) ? lengths[rid] : (offsets[rid + 1u] - off);
        const uint8_t *ptr = (len > 0u) ? (bytes + off) : nullptr;
        TopKGroupKey key{};
        key.count = counts[i];
        key.prefix64 = EncodePrefix64(ptr, len);
        key.rid = rid;
        key.off = off;
        key.len = len;
        key.pad = 0u;
        out_keys[i] = key;
        out_vals[i] = static_cast<uint32_t>(i);
    }
}

__global__ void UnpackTopKWinnersKernel(const TopKGroupKey *__restrict__ sorted_keys,
                                        uint64_t count,
                                        uint32_t *__restrict__ out_rids,
                                        uint64_t *__restrict__ out_counts) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        out_rids[i] = sorted_keys[i].rid;
        out_counts[i] = sorted_keys[i].count;
    }
}

// ---------------------------------------------------------------------------
// Host Scratch Layout Helpers
// ---------------------------------------------------------------------------

struct StageLayout {
    size_t prefix_bytes = 0u;
    size_t ht_bytes = 0u;
    size_t ws_a_bytes = 0u;
    size_t ws_b_bytes = 0u;
    size_t total_bytes = 0u;
};

inline bool ComputeStageLayout(size_t prefix_bytes,
                               uint64_t ht_cap,
                               uint64_t active_rows,
                               uint64_t effective_target_k,
                               const uint8_t *bytes_ptr,
                               StageLayout &out) {
    const uint64_t max_d = std::min<uint64_t>(ht_cap, active_rows);
    size_t ht_bytes = 0u;
    size_t u64_d = 0u;
    size_t u32_d = 0u;
    if (!AlignRegionBytes(ht_cap, sizeof(StringHashSlot), &ht_bytes) ||
        !AlignRegionBytes(max_d, sizeof(uint64_t), &u64_d) ||
        !AlignRegionBytes(max_d, sizeof(uint32_t), &u32_d)) {
        return false;
    }

    size_t radix_desc_temp = 0u;
    size_t radix_asc_temp = 0u;
    if (max_d >= 2ULL) {
        if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                nullptr, radix_desc_temp, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<size_t>(max_d), true, nullptr)) ||
            HipFail(tenzza::runtime::prim::RadixSortPairs(
                nullptr, radix_asc_temp, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<size_t>(max_d), false, nullptr))) {
            return false;
        }
    }
    const size_t rdesc_alloc = AlignUp(radix_desc_temp + kTempSlackBytes);
    const size_t rasc_alloc = AlignUp(radix_asc_temp + kTempSlackBytes);

    size_t ws_a_insert = 0u;
    size_t ws_a_sort = 0u;
    if (AddOverflow(prefix_bytes - kScratchAlign, ht_bytes, &ws_a_insert) ||
        AddOverflow(u64_d, u32_d, &ws_a_sort) ||
        AddOverflow(ws_a_sort, rdesc_alloc, &ws_a_sort)) {
        return false;
    }
    const size_t ws_a_bytes = std::max(ws_a_insert, ws_a_sort);

    size_t ws_b_compact = 0u;
    size_t ws_b_b257 = 0u;
    if (AddOverflow(u64_d, u32_d, &ws_b_compact) ||
        AddOverflow(u64_d, u64_d, &ws_b_b257) ||
        AddOverflow(ws_b_b257, u32_d, &ws_b_b257) ||
        AddOverflow(ws_b_b257, rasc_alloc, &ws_b_b257)) {
        return false;
    }

    const uint64_t merge_est_n =
        (max_d <= 262144ULL) ? max_d
                             : std::min<uint64_t>(max_d, std::max<uint64_t>(4096ULL, effective_target_k * 4ULL));
    size_t merge_temp = 0u;
    if (merge_est_n >= 2ULL) {
        if (HipFail(tenzza::runtime::prim::MergeSortPairs(
                nullptr, merge_temp, static_cast<TopKGroupKey *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<size_t>(merge_est_n),
                TopKGroupLess{bytes_ptr}, nullptr))) {
            return false;
        }
    }
    size_t mk_bytes = 0u;
    size_t mv_bytes = 0u;
    size_t ws_b_merge = 0u;
    if (!AlignRegionBytes(merge_est_n, sizeof(TopKGroupKey), &mk_bytes) ||
        !AlignRegionBytes(merge_est_n, sizeof(uint32_t), &mv_bytes) ||
        AddOverflow(mk_bytes, mv_bytes, &ws_b_merge) ||
        AddOverflow(ws_b_merge, AlignUp(merge_temp + kTempSlackBytes), &ws_b_merge)) {
        return false;
    }

    const size_t ws_b_bytes = std::max({ws_b_compact, ws_b_b257, ws_b_merge});
    size_t total = 0u;
    if (AddOverflow(kScratchAlign, ws_a_bytes, &total) || AddOverflow(total, ws_b_bytes, &total)) {
        return false;
    }
    out.prefix_bytes = prefix_bytes;
    out.ht_bytes = ht_bytes;
    out.ws_a_bytes = ws_a_bytes;
    out.ws_b_bytes = ws_b_bytes;
    out.total_bytes = total;
    return true;
}

} // namespace
} // namespace tenzza::string::s5

extern "C" int32_t tenzza_string_bloom_topk(const TenzzaColumnView *str_col,
                                             const uint64_t *d_filter_bitmask_or_null,
                                             uint8_t collation_is_non_binary,
                                             TenzzaStringBloomTopKResult *result_inout,
                                             int32_t device_id) {
    using namespace tenzza::string::s5;
    if (collation_is_non_binary != 0u) return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    if (!str_col || !result_inout) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        const int32_t dev_rc_td = ValidateDevice(device_id);
        if (dev_rc_td != TENZZA_STRING_OK) return dev_rc_td;
        TenzzaColumnView flat_v{};
        flat_v.dtype = TENZZA_DTYPE_VARCHAR;
        flat_v.storage_kind = TENZZA_STORAGE_FLAT;
        bool owned = false;
        if (str_col->row_count > 0ULL) {
            const int32_t mrc = tenzza_dict_materialize_flat(str_col, &flat_v, device_id);
            if (mrc != TENZZA_EXPR_OK) {
                return (mrc == TENZZA_EXPR_ERR_DEVICE_ALLOC) ? TENZZA_STRING_ERR_DEVICE_ALLOC
                                                             : TENZZA_STRING_ERR_INVALID_ARG;
            }
            owned = true;
        }
        const int32_t rc = tenzza_string_bloom_topk(
            &flat_v, d_filter_bitmask_or_null, collation_is_non_binary, result_inout, device_id);
        if (owned) {
            if (flat_v.d_data) (void)tenzza_device_free(flat_v.d_data, device_id);
            if (flat_v.d_offs) (void)tenzza_device_free(flat_v.d_offs, device_id);
            if (flat_v.d_lens) (void)tenzza_device_free(flat_v.d_lens, device_id);
            if (flat_v.d_valid_bits) (void)tenzza_device_free(flat_v.d_valid_bits, device_id);
        }
        return rc;
    }
    if (str_col->storage_kind != TENZZA_STORAGE_FLAT) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_STRING_OK) return dev_rc;

    result_inout->out_count = 0u;
    if (result_inout->limit_k == 0u) return TENZZA_STRING_OK;
    if (result_inout->capacity > 0u &&
        (!result_inout->h_winner_row_ids || !result_inout->h_winner_counts)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    const uint64_t row_count = str_col->row_count;
    if (row_count == 0u) return TENZZA_STRING_OK;
    if (row_count > kMaxPackedRowCount) return TENZZA_STRING_ERR_INVALID_ARG;
    if (!str_col->d_offs) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col->byte_count > 0u && !str_col->d_data) return TENZZA_STRING_ERR_INVALID_ARG;

    const uint64_t offset_m = static_cast<uint64_t>(result_inout->offset_m);
    const uint64_t limit_k = static_cast<uint64_t>(result_inout->limit_k);
    if (offset_m >= row_count) return TENZZA_STRING_OK;

    const auto *bytes = static_cast<const uint8_t *>(str_col->d_data);
    const uint32_t *offsets = str_col->d_offs;
    const uint32_t *lengths = str_col->d_lens;
    const uint64_t *valid_bits = str_col->d_valid_bits;
    const uint64_t byte_count = str_col->byte_count;

    // Level 1 L2-resident Blocked Bloom sizing: 64-byte cache-line blocks, capped at 4 MiB.
    const uint64_t raw_blocks = (row_count + 15ULL) / 16ULL;
    const uint32_t bloom_blocks = static_cast<uint32_t>(
        NextPow2U64(std::min<uint64_t>(std::max<uint64_t>(raw_blocks, 64ULL), 65536ULL)));
    const uint32_t bloom_mask = bloom_blocks - 1u;
    const size_t bloom_bytes = AlignUp(static_cast<size_t>(bloom_blocks) * sizeof(L2BloomBlock));
    const bool want_hash_cache = (row_count <= kMaxHashCacheRows);
    const size_t hash_bytes =
        want_hash_cache ? AlignUp(static_cast<size_t>(row_count) * sizeof(uint64_t)) : 0u;

    uint64_t effective_target_k = std::min<uint64_t>(offset_m + limit_k, row_count);
    const uint64_t max_row_ht =
        NextPow2U64(std::max<uint64_t>(64ULL, row_count * 2ULL));
    if (max_row_ht > kMaxHashTableCap) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    uint64_t init_ht_cap =
        NextPow2U64(std::max<uint64_t>(4096ULL, effective_target_k * 16ULL));
    if (init_ht_cap > max_row_ht) init_ht_cap = max_row_ht;

    StageLayout init_layout{};
    const size_t bloom_prefix = kScratchAlign + bloom_bytes + hash_bytes;
    if (!ComputeStageLayout(bloom_prefix, init_ht_cap, row_count, effective_target_k, bytes,
                            init_layout)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(init_layout.total_bytes),
                                                   init_layout.total_bytes, device_id);
    if (!sc || !sc.Ensure(init_layout.total_bytes, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    auto *h_ctrl = reinterpret_cast<uint64_t *>(sc.h_meta());

    auto run_bloom_build = [&](bool cache_hashes, uint64_t &active_out) -> int32_t {
        auto *d_ctrl = reinterpret_cast<uint64_t *>(sc.d_base());
        auto *d_bloom = reinterpret_cast<L2BloomBlock *>(sc.d_base() + kScratchAlign);
        uint64_t *d_hashes =
            cache_hashes ? reinterpret_cast<uint64_t *>(sc.d_base() + kScratchAlign + bloom_bytes)
                         : nullptr;
        if (HipFail(hipMemsetAsync(d_ctrl, 0, sizeof(uint64_t) * 4u, stream)) ||
            HipFail(hipMemsetAsync(d_bloom, 0, bloom_bytes, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        BloomBuildKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
            bytes, offsets, lengths, valid_bits, d_filter_bitmask_or_null, row_count, byte_count,
            d_bloom, bloom_mask, d_hashes, d_ctrl);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (HipFail(hipMemcpyAsync(h_ctrl, d_ctrl, sizeof(uint64_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (h_ctrl[1] != 0ULL) return TENZZA_STRING_ERR_INVALID_ARG;
        active_out = h_ctrl[0];
        return TENZZA_STRING_OK;
    };

    uint64_t active_rows = 0ULL;
    const int32_t bloom_rc = run_bloom_build(want_hash_cache, active_rows);
    if (bloom_rc != TENZZA_STRING_OK) return bloom_rc;
    if (active_rows == 0ULL || active_rows <= offset_m) return TENZZA_STRING_OK;

    effective_target_k = std::min<uint64_t>(offset_m + limit_k, active_rows);
    const uint64_t max_exact_ht =
        NextPow2U64(std::max<uint64_t>(64ULL, active_rows * 2ULL));
    if (max_exact_ht > kMaxHashTableCap) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    bool hashes_valid = want_hash_cache;
    StageLayout active_layout{};
    uint64_t final_ht_cap = 0ULL;

    auto run_hash_table = [&](bool use_bloom, uint64_t start_cap, uint64_t &occ_out,
                              uint64_t &heavy_out) -> int32_t {
        uint64_t ht_cap = std::min<uint64_t>(start_cap, max_exact_ht);
        for (;;) {
            size_t prefix = use_bloom ? (kScratchAlign + bloom_bytes + (hashes_valid ? hash_bytes : 0u))
                                      : (hashes_valid ? (kScratchAlign + bloom_bytes + hash_bytes)
                                                      : kScratchAlign);
            StageLayout lay{};
            if (!ComputeStageLayout(prefix, ht_cap, active_rows, effective_target_k, bytes, lay)) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }
            if (lay.total_bytes > sc.d_cap()) {
                if (!use_bloom && hashes_valid) {
                    hashes_valid = false;
                    prefix = kScratchAlign;
                    if (!ComputeStageLayout(prefix, ht_cap, active_rows, effective_target_k, bytes,
                                            lay)) {
                        return TENZZA_STRING_ERR_DEVICE_ALLOC;
                    }
                }
                if (lay.total_bytes > sc.d_cap()) {
                    if (!sc.Ensure(lay.total_bytes, kScratchAlign, device_id)) {
                        return TENZZA_STRING_ERR_DEVICE_ALLOC;
                    }
                    h_ctrl = reinterpret_cast<uint64_t *>(sc.h_meta());
                    if (use_bloom) {
                        uint64_t rebuilt_active = 0ULL;
                        const int32_t rb_rc = run_bloom_build(hashes_valid, rebuilt_active);
                        if (rb_rc != TENZZA_STRING_OK) return rb_rc;
                    } else {
                        hashes_valid = false;
                    }
                }
            }

            auto *d_ctrl = reinterpret_cast<uint64_t *>(sc.d_base());
            const auto *d_bloom =
                use_bloom ? reinterpret_cast<const L2BloomBlock *>(sc.d_base() + kScratchAlign)
                          : nullptr;
            const uint64_t *d_hashes =
                hashes_valid
                    ? reinterpret_cast<const uint64_t *>(sc.d_base() + kScratchAlign + bloom_bytes)
                    : nullptr;
            auto *d_table = reinterpret_cast<StringHashSlot *>(sc.d_base() + lay.prefix_bytes);
            const size_t clear_bytes = static_cast<size_t>(ht_cap) * sizeof(StringHashSlot);
            if (HipFail(hipMemsetAsync(d_ctrl + 2, 0, sizeof(uint64_t) * 2u, stream)) ||
                HipFail(hipMemsetAsync(d_table, 0, clear_bytes, stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }

            const uint32_t ht_mask = static_cast<uint32_t>(ht_cap - 1ULL);
            const uint32_t max_probe =
                (ht_cap >= max_exact_ht)
                    ? static_cast<uint32_t>(ht_cap)
                    : static_cast<uint32_t>(std::min<uint64_t>(ht_cap, 512ULL));
            if (use_bloom) {
                HashTableInsertKernel<true><<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                    bytes, offsets, lengths, valid_bits, d_filter_bitmask_or_null, row_count,
                    d_bloom, bloom_mask, d_hashes, d_table, ht_mask, max_probe, d_ctrl + 2);
            } else {
                HashTableInsertKernel<false><<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                    bytes, offsets, lengths, valid_bits, d_filter_bitmask_or_null, row_count,
                    nullptr, 0u, d_hashes, d_table, ht_mask, max_probe, d_ctrl + 2);
            }
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            if (HipFail(hipMemcpyAsync(h_ctrl + 2, d_ctrl + 2, sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            if (h_ctrl[2] != 0ULL) {
                if (ht_cap >= max_exact_ht) return TENZZA_STRING_ERR_DEVICE_ALLOC;
                ht_cap = std::min<uint64_t>(ht_cap * 2ULL, max_exact_ht);
                continue;
            }

            if (HipFail(hipMemsetAsync(d_ctrl + 2, 0, sizeof(uint64_t) * 2u, stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            CountHashSlotsKernel<<<GridBlocksFor(ht_cap), kBlockThreads, 0, stream>>>(
                d_table, ht_cap, d_ctrl + 2);
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            if (HipFail(hipMemcpyAsync(h_ctrl + 2, d_ctrl + 2, sizeof(uint64_t) * 2u,
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            occ_out = h_ctrl[2];
            heavy_out = h_ctrl[3];
            active_layout = lay;
            final_ht_cap = ht_cap;
            return TENZZA_STRING_OK;
        }
    };

    // Pass 2: Level 2 exact hash verification over Level 1 Bloom-admitted heavy hitters.
    uint64_t occ_cnt = 0ULL;
    uint64_t heavy_cnt = 0ULL;
    int32_t ht_rc = run_hash_table(true, init_ht_cap, occ_cnt, heavy_cnt);
    if (ht_rc != TENZZA_STRING_OK) return ht_rc;

    uint64_t min_compact_count = 2ULL;
    uint64_t group_count = heavy_cnt;

    // Guaranteed exact fallback whenever heavy-hitter count (count >= 2) < offset_m + limit_k:
    // re-aggregates ALL active rows so singletons are ranked with 100% exactness.
    if (heavy_cnt < effective_target_k) {
        ht_rc = run_hash_table(false, max_exact_ht, occ_cnt, heavy_cnt);
        if (ht_rc != TENZZA_STRING_OK) return ht_rc;
        min_compact_count = 1ULL;
        group_count = occ_cnt;
    }

    if (group_count == 0ULL || group_count <= offset_m) return TENZZA_STRING_OK;
    const uint64_t actual_out = std::min<uint64_t>(limit_k, group_count - offset_m);
    if (actual_out > static_cast<uint64_t>(result_inout->capacity)) {
        result_inout->out_count = static_cast<uint32_t>(actual_out);
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    if (!result_inout->h_winner_row_ids || !result_inout->h_winner_counts) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    // Compact surviving Level 2 hash slots into Workspace B (non-overlapping with Workspace A).
    auto *d_ctrl = reinterpret_cast<uint64_t *>(sc.d_base());
    const auto *d_table =
        reinterpret_cast<const StringHashSlot *>(sc.d_base() + active_layout.prefix_bytes);
    size_t keep_off = kScratchAlign + active_layout.ws_a_bytes;
    size_t u64_d_bytes = 0u;
    size_t u32_d_bytes = 0u;
    if (!AlignRegionBytes(group_count, sizeof(uint64_t), &u64_d_bytes) ||
        !AlignRegionBytes(group_count, sizeof(uint32_t), &u32_d_bytes)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    auto *d_counts_in = reinterpret_cast<uint64_t *>(sc.d_base() + keep_off);
    auto *d_rids_in = reinterpret_cast<uint32_t *>(sc.d_base() + keep_off + u64_d_bytes);

    if (HipFail(hipMemsetAsync(d_ctrl, 0, sizeof(uint32_t), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    CompactHashSlotsKernel<<<GridBlocksFor(final_ht_cap), kBlockThreads, 0, stream>>>(
        d_table, final_ht_cap, min_compact_count, d_counts_in, d_rids_in,
        reinterpret_cast<uint32_t *>(d_ctrl));
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    // Trivial single-group fast path (offset_m == 0, actual_out == 1).
    if (group_count == 1ULL) {
        if (HipFail(hipMemcpyAsync(result_inout->h_winner_row_ids, d_rids_in, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(result_inout->h_winner_counts, d_counts_in, sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        result_inout->out_count = 1u;
        return TENZZA_STRING_OK;
    }

    // Phase 3a: RadixSortPairs descending by exact count into Workspace A.
    auto *d_counts_out = reinterpret_cast<uint64_t *>(sc.d_base() + kScratchAlign);
    auto *d_rids_out = reinterpret_cast<uint32_t *>(sc.d_base() + kScratchAlign + u64_d_bytes);
    void *d_radix_temp = sc.d_base() + kScratchAlign + u64_d_bytes + u32_d_bytes;
    size_t radix_temp_need = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(nullptr, radix_temp_need, d_counts_in, d_counts_out,
                                              d_rids_in, d_rids_out,
                                              static_cast<size_t>(group_count), true, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const size_t ws_a_avail = active_layout.ws_a_bytes - (u64_d_bytes + u32_d_bytes);
    if (radix_temp_need > ws_a_avail) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    size_t exec_rtemp = ws_a_avail;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(d_radix_temp, exec_rtemp, d_counts_in, d_counts_out,
                                              d_rids_in, d_rids_out,
                                              static_cast<size_t>(group_count), true, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    // Phase 3b: Locate cutoff count tie-band [above_cnt, band_end) on GPU.
    const uint64_t need_top = std::min<uint64_t>(group_count, effective_target_k);
    FindDescCutoffBandKernel<<<1, 1, 0, stream>>>(d_counts_out, group_count, need_top - 1ULL,
                                                  d_ctrl);
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    if (HipFail(hipMemcpyAsync(h_ctrl, d_ctrl, sizeof(uint64_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint64_t above_cnt = h_ctrl[0];
    const uint64_t band_end = h_ctrl[1];
    const uint64_t band_size = band_end - above_cnt;
    const uint64_t need_from_band = need_top - above_cnt;
    uint64_t total_keep = band_end;

    // Phase 3c: Exact Base-257 radix pruning inside large cutoff tie-bands (Workspace B).
    if (band_size > need_from_band && band_size > 128ULL) {
        size_t b_u64 = 0u, b_u32 = 0u, b_rtemp = 0u;
        if (AlignRegionBytes(band_size, sizeof(uint64_t), &b_u64) &&
            AlignRegionBytes(band_size, sizeof(uint32_t), &b_u32) &&
            !HipFail(tenzza::runtime::prim::RadixSortPairs(
                nullptr, b_rtemp, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<size_t>(band_size), false,
                stream))) {
            const size_t b_temp_alloc = AlignUp(std::max<size_t>(kScratchAlign, b_rtemp));
            size_t b_need = 0u;
            if (!AddOverflow(b_u64, b_u64, &b_need) && !AddOverflow(b_need, b_u32, &b_need) &&
                !AddOverflow(b_need, b_temp_alloc, &b_need) &&
                b_need <= (sc.d_cap() - keep_off)) {
                auto *d_b257_in = reinterpret_cast<uint64_t *>(sc.d_base() + keep_off);
                auto *d_b257_out = reinterpret_cast<uint64_t *>(sc.d_base() + keep_off + b_u64);
                auto *d_band_rids_out =
                    reinterpret_cast<uint32_t *>(sc.d_base() + keep_off + b_u64 * 2u);
                void *d_b257_temp = sc.d_base() + keep_off + b_u64 * 2u + b_u32;

                ComputeBandRadix257Kernel<<<GridBlocksFor(band_size), kBlockThreads, 0, stream>>>(
                    bytes, offsets, lengths, d_rids_out + above_cnt, band_size, d_b257_in);
                if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

                size_t exec_btemp = b_temp_alloc;
                if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                        d_b257_temp, exec_btemp, d_b257_in, d_b257_out, d_rids_out + above_cnt,
                        d_band_rids_out, static_cast<size_t>(band_size), false, stream))) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
                FindAscCutoffEndKernel<<<1, 1, 0, stream>>>(d_b257_out, band_size,
                                                            need_from_band - 1ULL, d_ctrl);
                if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                if (HipFail(hipMemcpyAsync(h_ctrl, d_ctrl, sizeof(uint64_t), hipMemcpyDeviceToHost,
                                           stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
                const uint64_t band_keep = h_ctrl[0];
                if (HipFail(hipMemcpyAsync(d_rids_out + above_cnt, d_band_rids_out,
                                           static_cast<size_t>(band_keep) * sizeof(uint32_t),
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
                total_keep = above_cnt + band_keep;
            }
        }
    }

    // Phase 3d: Exact (count DESC, unsigned-byte lex ASC) MergeSortPairs on surviving candidates.
    size_t mk_bytes = 0u;
    size_t mv_bytes = 0u;
    size_t merge_temp = 0u;
    if (!AlignRegionBytes(total_keep, sizeof(TopKGroupKey), &mk_bytes) ||
        !AlignRegionBytes(total_keep, sizeof(uint32_t), &mv_bytes)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    if (total_keep >= 2ULL &&
        HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, merge_temp,
                                              static_cast<TopKGroupKey *>(nullptr),
                                              static_cast<uint32_t *>(nullptr),
                                              static_cast<size_t>(total_keep),
                                              TopKGroupLess{bytes}, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const size_t merge_temp_alloc = AlignUp(std::max<size_t>(kScratchAlign, merge_temp));
    size_t merge_need = 0u;
    if (AddOverflow(mk_bytes, mv_bytes, &merge_need) ||
        AddOverflow(merge_need, merge_temp_alloc, &merge_need)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    // Rare adversarial overflow guard (massive tie on identical count AND 7-byte prefix).
    if (keep_off + merge_need > sc.d_cap()) {
        std::vector<uint64_t> tmp_counts(static_cast<size_t>(total_keep));
        std::vector<uint32_t> tmp_rids(static_cast<size_t>(total_keep));
        if (HipFail(hipMemcpyAsync(tmp_counts.data(), d_counts_out,
                                   static_cast<size_t>(total_keep) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(tmp_rids.data(), d_rids_out,
                                   static_cast<size_t>(total_keep) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        size_t keep_u64 = 0u, keep_u32 = 0u, grow_need = 0u;
        if (!AlignRegionBytes(total_keep, sizeof(uint64_t), &keep_u64) ||
            !AlignRegionBytes(total_keep, sizeof(uint32_t), &keep_u32) ||
            AddOverflow(kScratchAlign, keep_u64, &keep_off) ||
            AddOverflow(keep_off, keep_u32, &keep_off) ||
            AddOverflow(keep_off, merge_need, &grow_need)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        if (!sc.Ensure(grow_need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        d_counts_out = reinterpret_cast<uint64_t *>(sc.d_base() + kScratchAlign);
        d_rids_out = reinterpret_cast<uint32_t *>(sc.d_base() + kScratchAlign + keep_u64);
        if (tenzza::runtime::StageH2DAsync(d_counts_out, tmp_counts.data(),
                                           static_cast<size_t>(total_keep) * sizeof(uint64_t),
                                           device_id, stream) != TENZZA_PRIM_OK ||
            tenzza::runtime::StageH2DAsync(d_rids_out, tmp_rids.data(),
                                           static_cast<size_t>(total_keep) * sizeof(uint32_t),
                                           device_id, stream) != TENZZA_PRIM_OK) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    auto *d_merge_keys = reinterpret_cast<TopKGroupKey *>(sc.d_base() + keep_off);
    auto *d_merge_vals = reinterpret_cast<uint32_t *>(sc.d_base() + keep_off + mk_bytes);
    void *d_merge_temp = sc.d_base() + keep_off + mk_bytes + mv_bytes;

    PackTopKGroupKeysKernel<<<GridBlocksFor(total_keep), kBlockThreads, 0, stream>>>(
        bytes, offsets, lengths, d_counts_out, d_rids_out, total_keep, d_merge_keys, d_merge_vals);
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    if (total_keep >= 2ULL) {
        size_t exec_mtemp = merge_temp_alloc;
        if (HipFail(tenzza::runtime::prim::MergeSortPairs(d_merge_temp, exec_mtemp, d_merge_keys,
                                                  d_merge_vals, static_cast<size_t>(total_keep),
                                                  TopKGroupLess{bytes}, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    // Phase 3e: Late LIMIT + OFFSET RowID materialization into caller host buffers.
    size_t out_u64_bytes = 0u;
    if (!AlignRegionBytes(actual_out, sizeof(uint64_t), &out_u64_bytes)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    auto *d_win_counts = reinterpret_cast<uint64_t *>(sc.d_base() + kScratchAlign);
    auto *d_win_rids = reinterpret_cast<uint32_t *>(sc.d_base() + kScratchAlign + out_u64_bytes);
    UnpackTopKWinnersKernel<<<GridBlocksFor(actual_out), kBlockThreads, 0, stream>>>(
        d_merge_keys + offset_m, actual_out, d_win_rids, d_win_counts);
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    if (HipFail(hipMemcpyAsync(result_inout->h_winner_row_ids, d_win_rids,
                               static_cast<size_t>(actual_out) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(result_inout->h_winner_counts, d_win_counts,
                               static_cast<size_t>(actual_out) * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    result_inout->out_count = static_cast<uint32_t>(actual_out);
    return TENZZA_STRING_OK;
}
