// SPDX-License-Identifier: Apache-2.0
// Resident GPU TCR Operators: Fixed Grouped Distinct + Pair Heavy-Hitter Aggregation
// for general SQL grouped distinct and two-key heavy-hitter aggregate queries.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero spin-waits, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

namespace tqex_gpu_store_internal {

namespace {

// Portable device topology, LLC budget, and wave32/wave64 subgroup primitives (CUDA + ROCm)
inline uint32_t GetGpuCuCount() {
    static const uint32_t cached = []() -> uint32_t {
        int dev = 0, cus = 0;
        (void)hipGetDevice(&dev);
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
            cus > 0) {
            return static_cast<uint32_t>(cus);
        }
#else
        if (hipDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev) == hipSuccess &&
            cus > 0) {
            return static_cast<uint32_t>(cus);
        }
#endif
        return 64u;
    }();
    return cached;
}

inline size_t GetPerPartitionL2Bytes() {
    static const size_t cached = []() -> size_t {
        int dev = 0, l2 = 0;
        (void)hipGetDevice(&dev);
        if (hipDeviceGetAttribute(&l2, hipDeviceAttributeL2CacheSize, dev) == hipSuccess &&
            l2 >= (1 << 20)) {
            return static_cast<size_t>(l2);
        }
        return 4ULL << 20;
    }();
    return cached;
}

inline size_t GetLastLevelCacheBudgetBytes() {
    static const size_t cached = []() -> size_t {
        const size_t l2 = GetPerPartitionL2Bytes();
        const size_t cu_est = static_cast<size_t>(GetGpuCuCount()) * (512ULL << 10);
        return std::min<size_t>(160ULL << 20, std::max<size_t>(l2, cu_est));
    }();
    return cached;
}

inline uint32_t PersistentGridBlocks(uint64_t n, uint32_t waves_per_cu = 8u) {
    if (n == 0u) return 1u;
    const uint64_t need = (n + 255ULL) / 256ULL;
    const uint64_t cap = std::max<uint64_t>(
        1ULL, static_cast<uint64_t>(GetGpuCuCount()) * static_cast<uint64_t>(waves_per_cu));
    return static_cast<uint32_t>(need < cap ? need : cap);
}

#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
using TqexSubgroupMask = unsigned long long;
__device__ __forceinline__ unsigned TqexLaneId() {
    return threadIdx.x & static_cast<unsigned>(warpSize - 1);
}
__device__ __forceinline__ TqexSubgroupMask TqexSubgroupBallot(bool pred) {
    return static_cast<TqexSubgroupMask>(__ballot(pred));
}
__device__ __forceinline__ unsigned TqexSubgroupPopc(TqexSubgroupMask m) {
    return static_cast<unsigned>(__popcll(m));
}
__device__ __forceinline__ TqexSubgroupMask TqexSubgroupLaneLtMask(unsigned lane) {
    return (lane >= 64u) ? ~0ULL : ((1ULL << lane) - 1ULL);
}
template <class T>
__device__ __forceinline__ T TqexSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up(val, delta);
}
template <class T>
__device__ __forceinline__ T TqexSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down(val, delta);
}
template <class T>
__device__ __forceinline__ T TqexAtomicLoadRelaxedAgent(const T *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
using TqexSubgroupMask = unsigned int;
__device__ __forceinline__ unsigned TqexLaneId() {
    return threadIdx.x & 31u;
}
__device__ __forceinline__ TqexSubgroupMask TqexSubgroupBallot(bool pred) {
    return __ballot_sync(0xFFFFFFFFu, pred);
}
__device__ __forceinline__ unsigned TqexSubgroupPopc(TqexSubgroupMask m) {
    return static_cast<unsigned>(__popc(m));
}
__device__ __forceinline__ TqexSubgroupMask TqexSubgroupLaneLtMask(unsigned lane) {
    return (1u << lane) - 1u;
}
template <class T>
__device__ __forceinline__ T TqexSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T TqexSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T TqexAtomicLoadRelaxedAgent(const T *ptr) {
    cuda::atomic_ref<const T, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_relaxed);
}
#endif

__device__ __forceinline__ unsigned TqexBlockExclusiveScanBool256(bool pred, unsigned *out_total) {
    __shared__ unsigned s_wave_totals[8];
    const unsigned tx = threadIdx.x;
    const unsigned ws = static_cast<unsigned>(warpSize);
    const unsigned lane = tx & (ws - 1u);
    const unsigned wid = tx / ws;
    const unsigned nwaves = 256u / ws;
    const TqexSubgroupMask mask = TqexSubgroupBallot(pred);
    const unsigned in_wave = TqexSubgroupPopc(mask & TqexSubgroupLaneLtMask(lane));
    if (lane == 0u) {
        s_wave_totals[wid] = TqexSubgroupPopc(mask);
    }
    __syncthreads();
    unsigned wave_base = 0u;
    unsigned total = 0u;
    #pragma unroll
    for (unsigned w = 0u; w < 8u; ++w) {
        if (w < nwaves) {
            const unsigned c = s_wave_totals[w];
            if (w < wid) wave_base += c;
            total += c;
        }
    }
    if (out_total) *out_total = total;
    __syncthreads();
    return wave_base + in_wave;
}

__device__ __forceinline__ unsigned TqexBlockReduceSum256(unsigned val) {
    __shared__ unsigned s_wave_sums[8];
    const unsigned tx = threadIdx.x;
    const unsigned ws = static_cast<unsigned>(warpSize);
    const unsigned lane = tx & (ws - 1u);
    const unsigned wid = tx / ws;
    const unsigned nwaves = 256u / ws;
    for (unsigned off = ws >> 1; off > 0u; off >>= 1) {
        val += TqexSubgroupShflDown(val, off);
    }
    if (lane == 0u) s_wave_sums[wid] = val;
    __syncthreads();
    unsigned total = 0u;
    if (tx == 0u) {
        for (unsigned w = 0u; w < nwaves; ++w) total += s_wave_sums[w];
    }
    __syncthreads();
    return total;
}

constexpr uint32_t kPairMaxCands = 16384u;
constexpr uint32_t kInlineMaxBatch = 256u;
constexpr uint32_t kInlineSmallBatchMax = 16u;
constexpr uint64_t kInlineMaxSubCapPerGroup = 1ULL << 25;
constexpr uint64_t kInlineMaxSubCapTotal = 1ULL << 26;
constexpr uint32_t kPairPartCoarse = 256u;
constexpr uint32_t kPairPartSubPerCoarse = 32u;
constexpr uint32_t kPairPartTotalSub = kPairPartCoarse * kPairPartSubPerCoarse; // 8192

static_assert(static_cast<int16_t>(0xFFFFu) == static_cast<int16_t>(-1),
              "Two's complement int16_t required for 0xFF memset to -1");

// ============================================================================
// 1. Resident Fixed Grouped Distinct + Optional SUM/AVG
// ============================================================================

struct InlineBatchIn {
    uint32_t sub_off[kInlineMaxBatch];
    uint32_t sub_cap[kInlineMaxBatch];
    uint32_t target_slots[kInlineSmallBatchMax];
};

struct InlineBatchOut {
    uint64_t w_dist[kInlineMaxBatch];
    uint32_t zero_seen[kInlineMaxBatch];
    uint32_t w_retry[kInlineMaxBatch];
};
static_assert(sizeof(InlineBatchOut) == 4096u, "InlineBatchOut layout must be 4 KiB");

template <bool HasSum, bool HasAvg, bool NarrowSum, bool NarrowAvg>
__launch_bounds__(256)
__global__ void ResDenseGroupStatsKernel(
    const void *__restrict__ key_data, uint8_t key_w, const uint8_t *__restrict__ key_valid,
    int64_t min_key, uint32_t span,
    const void *__restrict__ sum_data, uint8_t sum_w, const uint8_t *__restrict__ sum_valid,
    const void *__restrict__ avg_data, uint8_t avg_w, const uint8_t *__restrict__ avg_valid,
    uint64_t n,
    uint64_t *__restrict__ d_rows,
    int64_t *__restrict__ d_sum_hi, int64_t *__restrict__ d_sum_lo, uint64_t *__restrict__ d_sum_n,
    int64_t *__restrict__ d_avg_hi, int64_t *__restrict__ d_avg_lo, uint64_t *__restrict__ d_avg_n) {
    // Contiguous-per-block coalesced range (256-aligned chunk)
    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (n + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= n) return;
    const uint64_t blk_end = (blk_start + chunk < n) ? (blk_start + chunk) : n;

    // 1024-entry LDS hot-slot combiner when count-only (8 KiB); 512-entry when narrow SUM/AVG (<=16 KiB);
    // 256-entry when wide 128-bit SUM/AVG active.
    constexpr uint32_t kCap =
        (!HasSum && !HasAvg)
            ? 1024u
            : (((!HasSum || NarrowSum) && (!HasAvg || NarrowAvg)) ? 512u : 256u);
    constexpr uint32_t kMask = kCap - 1u;
    constexpr uint32_t kShift = (kCap == 1024u) ? 22u : ((kCap == 512u) ? 23u : 24u);
    constexpr uint32_t kSumCap = HasSum ? kCap : 1u;
    constexpr uint32_t kSumHiCap = (HasSum && !NarrowSum) ? kCap : 1u;
    constexpr uint32_t kAvgCap = HasAvg ? kCap : 1u;
    constexpr uint32_t kAvgHiCap = (HasAvg && !NarrowAvg) ? kCap : 1u;

    __shared__ uint32_t s_slot[kCap];
    __shared__ uint32_t s_rows[kCap];
    __shared__ int64_t s_sum_lo[kSumCap];
    __shared__ int64_t s_sum_hi[kSumHiCap];
    __shared__ uint32_t s_sum_n[kSumCap];
    __shared__ int64_t s_avg_lo[kAvgCap];
    __shared__ int64_t s_avg_hi[kAvgHiCap];
    __shared__ uint32_t s_avg_n[kAvgCap];

    const bool direct_map = (span < kCap);

    #pragma unroll
    for (uint32_t j = threadIdx.x; j < kCap; j += 256u) {
        if (!direct_map) s_slot[j] = 0xFFFFFFFFu;
        s_rows[j] = 0u;
        if constexpr (HasSum) {
            s_sum_lo[j] = 0LL;
            if constexpr (!NarrowSum) s_sum_hi[j] = 0LL;
            s_sum_n[j] = 0u;
        }
        if constexpr (HasAvg) {
            s_avg_lo[j] = 0LL;
            if constexpr (!NarrowAvg) s_avg_hi[j] = 0LL;
            s_avg_n[j] = 0u;
        }
    }
    __syncthreads();

    uint32_t cur_slot = 0xFFFFFFFFu;
    uint32_t acc_rows = 0u;
    int64_t acc_sum_hi = 0LL, acc_sum_lo = 0LL;
    uint32_t acc_sum_n = 0u;
    int64_t acc_avg_hi = 0LL, acc_avg_lo = 0LL;
    uint32_t acc_avg_n = 0u;

    auto flush_cur = [&]() {
        if (cur_slot == 0xFFFFFFFFu) return;
        uint32_t idx = 0xFFFFFFFFu;
        if (direct_map) {
            idx = cur_slot;
        } else {
            const uint32_t base = ((cur_slot ^ (cur_slot >> 11)) * 0x9E3779B1u) >> kShift;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t pos = (base + p) & kMask;
                const uint32_t cur = *static_cast<const volatile uint32_t *>(s_slot + pos);
                if (cur == cur_slot) {
                    idx = pos;
                    break;
                }
                if (cur == 0xFFFFFFFFu) {
                    const uint32_t prev = atomicCAS(s_slot + pos, 0xFFFFFFFFu, cur_slot);
                    if (prev == 0xFFFFFFFFu || prev == cur_slot) {
                        idx = pos;
                        break;
                    }
                }
            }
        }

        if (idx != 0xFFFFFFFFu) {
            atomicAdd(s_rows + idx, acc_rows);
            if constexpr (HasSum) {
                if constexpr (NarrowSum) {
                    if (acc_sum_lo != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(s_sum_lo + idx),
                                  static_cast<U64>(acc_sum_lo));
                    }
                } else {
                    if (acc_sum_hi != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(s_sum_hi + idx),
                                  static_cast<U64>(acc_sum_hi));
                    }
                    if (acc_sum_lo != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(s_sum_lo + idx),
                                  static_cast<U64>(acc_sum_lo));
                    }
                }
                if (d_sum_n && acc_sum_n != 0u) {
                    atomicAdd(s_sum_n + idx, acc_sum_n);
                }
            }
            if constexpr (HasAvg) {
                if constexpr (NarrowAvg) {
                    if (acc_avg_lo != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(s_avg_lo + idx),
                                  static_cast<U64>(acc_avg_lo));
                    }
                } else {
                    if (acc_avg_hi != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(s_avg_hi + idx),
                                  static_cast<U64>(acc_avg_hi));
                    }
                    if (acc_avg_lo != 0LL) {
                        atomicAdd(reinterpret_cast<U64 *>(s_avg_lo + idx),
                                  static_cast<U64>(acc_avg_lo));
                    }
                }
                if (d_avg_n && acc_avg_n != 0u) {
                    atomicAdd(s_avg_n + idx, acc_avg_n);
                }
            }
        } else {
            // 4-probe LDS miss: fall back cleanly to global atomics
            atomicAdd(reinterpret_cast<U64 *>(d_rows + cur_slot), static_cast<U64>(acc_rows));
            if constexpr (HasSum) {
                const int64_t lo = acc_sum_lo & 0xFFFFFFFFLL;
                const int64_t hi =
                    NarrowSum ? ((acc_sum_lo - lo) >> 32) : (acc_sum_hi + ((acc_sum_lo - lo) >> 32));
                if (hi != 0LL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_sum_hi + cur_slot), static_cast<U64>(hi));
                }
                if (lo != 0LL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_sum_lo + cur_slot), static_cast<U64>(lo));
                }
                if (d_sum_n && acc_sum_n != 0u) {
                    atomicAdd(reinterpret_cast<U64 *>(d_sum_n + cur_slot),
                              static_cast<U64>(acc_sum_n));
                }
            }
            if constexpr (HasAvg) {
                const int64_t lo = acc_avg_lo & 0xFFFFFFFFLL;
                const int64_t hi =
                    NarrowAvg ? ((acc_avg_lo - lo) >> 32) : (acc_avg_hi + ((acc_avg_lo - lo) >> 32));
                if (hi != 0LL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_avg_hi + cur_slot), static_cast<U64>(hi));
                }
                if (lo != 0LL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_avg_lo + cur_slot), static_cast<U64>(lo));
                }
                if (d_avg_n && acc_avg_n != 0u) {
                    atomicAdd(reinterpret_cast<U64 *>(d_avg_n + cur_slot),
                              static_cast<U64>(acc_avg_n));
                }
            }
        }
    };

    for (uint64_t i = blk_start + threadIdx.x; i < blk_end; i += 256ULL) {
        const uint32_t slot = (!key_valid || key_valid[i] != 0u)
                                  ? static_cast<uint32_t>(
                                        static_cast<uint64_t>(ReadFixedValDev(key_data, key_w, i)) -
                                        static_cast<uint64_t>(min_key))
                                  : span;
        if (slot != cur_slot) {
            flush_cur();
            cur_slot = slot;
            acc_rows = 0u;
            acc_sum_hi = 0LL;
            acc_sum_lo = 0LL;
            acc_sum_n = 0u;
            acc_avg_hi = 0LL;
            acc_avg_lo = 0LL;
            acc_avg_n = 0u;
        }
        ++acc_rows;
        if constexpr (HasSum) {
            if (!sum_valid || sum_valid[i] != 0u) {
                const int64_t sv = ReadFixedValDev(sum_data, sum_w, i);
                if constexpr (NarrowSum) {
                    acc_sum_lo += sv;
                } else {
                    const int64_t lo = sv & 0xFFFFFFFFLL;
                    acc_sum_hi += (sv - lo) >> 32;
                    acc_sum_lo += lo;
                }
                if (d_sum_n) ++acc_sum_n;
            }
        }
        if constexpr (HasAvg) {
            if (!avg_valid || avg_valid[i] != 0u) {
                const int64_t av = ReadFixedValDev(avg_data, avg_w, i);
                if constexpr (NarrowAvg) {
                    acc_avg_lo += av;
                } else {
                    const int64_t lo = av & 0xFFFFFFFFLL;
                    acc_avg_hi += (av - lo) >> 32;
                    acc_avg_lo += lo;
                }
                if (d_avg_n) ++acc_avg_n;
            }
        }
    }
    flush_cur();

    __syncthreads();

    // Flush LDS hot slots ONCE per block to global memory (split 128-bit SUM/AVG cleanly)
    #pragma unroll
    for (uint32_t j = threadIdx.x; j < kCap; j += 256u) {
        const uint32_t rc = s_rows[j];
        if (rc == 0u) continue;
        const uint32_t sl = direct_map ? j : s_slot[j];
        atomicAdd(reinterpret_cast<U64 *>(d_rows + sl), static_cast<U64>(rc));
        if constexpr (HasSum) {
            const int64_t lo_raw = s_sum_lo[j];
            const int64_t lo = lo_raw & 0xFFFFFFFFLL;
            const int64_t hi = NarrowSum ? ((lo_raw - lo) >> 32)
                                         : (s_sum_hi[j] + ((lo_raw - lo) >> 32));
            if (hi != 0LL) {
                atomicAdd(reinterpret_cast<U64 *>(d_sum_hi + sl), static_cast<U64>(hi));
            }
            if (lo != 0LL) {
                atomicAdd(reinterpret_cast<U64 *>(d_sum_lo + sl), static_cast<U64>(lo));
            }
            if (d_sum_n && s_sum_n[j] != 0u) {
                atomicAdd(reinterpret_cast<U64 *>(d_sum_n + sl), static_cast<U64>(s_sum_n[j]));
            }
        }
        if constexpr (HasAvg) {
            const int64_t lo_raw = s_avg_lo[j];
            const int64_t lo = lo_raw & 0xFFFFFFFFLL;
            const int64_t hi = NarrowAvg ? ((lo_raw - lo) >> 32)
                                         : (s_avg_hi[j] + ((lo_raw - lo) >> 32));
            if (hi != 0LL) {
                atomicAdd(reinterpret_cast<U64 *>(d_avg_hi + sl), static_cast<U64>(hi));
            }
            if (lo != 0LL) {
                atomicAdd(reinterpret_cast<U64 *>(d_avg_lo + sl), static_cast<U64>(lo));
            }
            if (d_avg_n && s_avg_n[j] != 0u) {
                atomicAdd(reinterpret_cast<U64 *>(d_avg_n + sl), static_cast<U64>(s_avg_n[j]));
            }
        }
    }
}

// Inline-value per-group open-addressing distinct counter (ZERO owner_row chases, 1 DRAM access/probe).
// Portable NVIDIA CUDA + AMD ROCm HIP: blockDim.x == 256, num_w <= 256, spin-free single 64-bit CAS.
// SmallBatch specializes num_w <= 16 by caching target slots in LDS (zero 512 KB d_slot_to_w lookups).
template <bool SmallBatch>
__launch_bounds__(256)
__global__ void ResTopGroupsInlineDistinctKernel(
    const void *__restrict__ key_data, uint8_t key_w, const uint8_t *__restrict__ key_valid,
    int64_t min_key, uint32_t span,
    const void *__restrict__ dist_data, uint8_t dist_w, const uint8_t *__restrict__ dist_valid,
    const int16_t *__restrict__ d_slot_to_w,
    const InlineBatchIn *__restrict__ d_in,
    uint32_t num_w,
    uint64_t n,
    uint64_t *__restrict__ d_val_sets,
    InlineBatchOut *__restrict__ d_out) {
    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (n + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= n) return;
    const uint64_t blk_end = (blk_start + chunk < n) ? (blk_start + chunk) : n;

    __shared__ uint32_t sh_off[kInlineMaxBatch];
    __shared__ uint32_t sh_cap[kInlineMaxBatch];
    __shared__ uint32_t sh_dist[kInlineMaxBatch];
    __shared__ uint32_t sh_zero[kInlineMaxBatch];
    __shared__ uint32_t sh_retry[kInlineMaxBatch];
    __shared__ uint32_t sh_target_slot[SmallBatch ? kInlineSmallBatchMax : 1u];
    __shared__ uint64_t s_seen[16u * 64u]; // 8 KiB race-free LDS dedup cache for top 16 groups

    if (threadIdx.x < num_w) {
        sh_off[threadIdx.x] = d_in->sub_off[threadIdx.x];
        sh_cap[threadIdx.x] = d_in->sub_cap[threadIdx.x];
        sh_dist[threadIdx.x] = 0u;
        sh_zero[threadIdx.x] = 0u;
        sh_retry[threadIdx.x] = TqexAtomicLoadRelaxedAgent(d_out->w_retry + threadIdx.x);
        if constexpr (SmallBatch) {
            sh_target_slot[threadIdx.x] = d_in->target_slots[threadIdx.x];
        }
    }
    #pragma unroll
    for (uint32_t k = threadIdx.x; k < 16u * 64u; k += 256u) {
        s_seen[k] = 0ULL;
    }
    __syncthreads();

    uint32_t last_wu0 = 0xFFFFFFFFu, last_wu1 = 0xFFFFFFFFu;
    uint64_t last_uv0 = 0ULL, last_uv1 = 0ULL;
    uint32_t acc_wu = 0xFFFFFFFFu;
    uint32_t acc_cnt = 0u;

    // Align loop iterations to 256 so every subgroup stays 100% convergent for TqexSubgroupShflUp
    const uint64_t blk_span = blk_end - blk_start;
    const uint64_t aligned_span = (blk_span + 255ULL) & ~255ULL;
    const uint32_t lane = TqexLaneId();

    for (uint64_t off = threadIdx.x; off < aligned_span; off += 256ULL) {
        const uint64_t i = blk_start + off;
        uint32_t wu = 0xFFFFFFFFu;
        uint64_t uv = 0ULL;

        if (i < blk_end) {
            const uint32_t slot =
                (!key_valid || key_valid[i] != 0u)
                    ? static_cast<uint32_t>(
                          static_cast<uint64_t>(ReadFixedValDev(key_data, key_w, i)) -
                          static_cast<uint64_t>(min_key))
                    : span;
            int32_t w = -1;
            if constexpr (SmallBatch) {
                for (uint32_t j = 0u; j < num_w; ++j) {
                    if (slot == sh_target_slot[j]) {
                        w = static_cast<int32_t>(j);
                        break;
                    }
                }
            } else {
                w = static_cast<int32_t>(d_slot_to_w[slot]);
            }
            if (w >= 0) {
                const uint32_t cand_wu = static_cast<uint32_t>(w);
                if (*static_cast<const volatile uint32_t *>(sh_retry + cand_wu) == 0u &&
                    (!dist_valid || dist_valid[i] != 0u)) {
                    wu = cand_wu;
                    uv = static_cast<uint64_t>(ReadFixedValDev(dist_data, dist_w, i));
                }
            }
        }

        // Convergent adjacent-lane dedup across wave64/warp32
        const uint32_t prev_wu = TqexSubgroupShflUp(wu, 1u);
        const uint64_t prev_uv = TqexSubgroupShflUp(uv, 1u);
        if (wu == 0xFFFFFFFFu) continue;
        if (lane > 0u && prev_wu == wu && prev_uv == uv) continue;

        if ((wu == last_wu0 && uv == last_uv0) || (wu == last_wu1 && uv == last_uv1)) continue;
        last_wu1 = last_wu0;
        last_uv1 = last_uv0;
        last_wu0 = wu;
        last_uv0 = uv;

        if (uv == 0ULL) {
            if (*static_cast<const volatile uint32_t *>(sh_zero + wu) == 0u) {
                atomicOr(sh_zero + wu, 1u);
            }
            continue;
        }

        const uint32_t h = MixU64To32(uv);
        if (wu < 16u) {
            const uint64_t prev_s = static_cast<uint64_t>(
                atomicExch(reinterpret_cast<U64 *>(&s_seen[(wu << 6u) | (h & 63u)]),
                           static_cast<U64>(uv)));
            if (prev_s == uv) continue;
        }

        const uint32_t cap = sh_cap[wu];
        uint64_t *__restrict__ set_ptr = d_val_sets + static_cast<size_t>(sh_off[wu]);
        uint32_t pos = static_cast<uint32_t>(
            (static_cast<uint64_t>(h) * static_cast<uint64_t>(cap)) >> 32);
        const uint32_t max_probes = (cap < 512u) ? cap : 512u;

        bool done = false;
        for (uint32_t p = 0u; p < max_probes; ++p) {
            // Relaxed agent-scope load eliminates stale vL1D zero reads without buffer_inv stall.
            const uint64_t cur = TqexAtomicLoadRelaxedAgent(set_ptr + pos);
            if (cur == uv) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(set_ptr + pos),
                              static_cast<U64>(0ULL), static_cast<U64>(uv)));
                if (prev == 0ULL) {
                    if (wu == acc_wu) {
                        ++acc_cnt;
                    } else {
                        if (acc_wu != 0xFFFFFFFFu) {
                            atomicAdd(sh_dist + acc_wu, acc_cnt);
                        }
                        acc_wu = wu;
                        acc_cnt = 1u;
                    }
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
            if (atomicExch(sh_retry + wu, 1u) == 0u) {
                atomicOr(d_out->w_retry + wu, 1u);
            }
        }
    }

    if (acc_wu != 0xFFFFFFFFu) {
        atomicAdd(sh_dist + acc_wu, acc_cnt);
    }

    __syncthreads();
    if (threadIdx.x < num_w) {
        if (sh_dist[threadIdx.x] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_out->w_dist + threadIdx.x),
                      static_cast<U64>(sh_dist[threadIdx.x]));
        }
        if (sh_zero[threadIdx.x] != 0u) {
            atomicOr(d_out->zero_seen + threadIdx.x, 1u);
        }
    }
}

// General fallback: spin-free zero-copy (group_slot, distinct_val) deduplication using resident columns.
template <bool UseTopMask>
__launch_bounds__(256)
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
            // Columns are immutable: relaxed agent load avoids unnecessary acquire fence.
            uint32_t cur = TqexAtomicLoadRelaxedAgent(d_owners + s);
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

__launch_bounds__(256)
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
// 2. Resident Pair Heavy-Hitter Aggregation
//    (2-Level Hash-Partitioned Pure-LDS Dedup + Cascaded Bloom Fallback)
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

// High-avalanche 64-bit pair hash for 2-level hash partitioning (p1 = bits 56..63, fp32 = bits 0..31).
__device__ __forceinline__ uint64_t HashPair64(int64_t k0, int64_t k1, uint32_t kv) {
    uint64_t a = static_cast<uint64_t>(k0) ^ 0x9E3779B97F4A7C15ULL;
    uint64_t b = static_cast<uint64_t>(k1) ^ 0xBF58476D1CE4E5B9ULL ^
                 (static_cast<uint64_t>(kv & 3u) * 0x94D049BB133111EBULL);
    a ^= a >> 30;
    a *= 0xBF58476D1CE4E5B9ULL;
    b ^= b >> 27;
    b *= 0x94D049BB133111EBULL;
    uint64_t h = a ^ ((b << 31) | (b >> 33));
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

// Pass 1A: 256-bucket coarse histogram with 4-way replicated SMEM (4 KiB) to minimize LDS conflicts.
template <int DomMode>
__launch_bounds__(256)
__global__ void ResPairPartHist256Kernel(
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    const uint32_t *__restrict__ ne_row_ids,
    const uint32_t *__restrict__ dict_codes,
    const uint16_t *__restrict__ row_len,
    uint64_t dom_len,
    uint32_t *__restrict__ d_blk_cnt) {
    __shared__ uint32_t s_cnt[4][kPairPartCoarse]; // 4 KiB SMEM
    const uint32_t tx = threadIdx.x;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        s_cnt[k][tx] = 0u;
    }
    __syncthreads();

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (dom_len + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    const uint64_t blk_end = (blk_start < dom_len)
                                 ? ((blk_start + chunk < dom_len) ? (blk_start + chunk) : dom_len)
                                 : blk_start;

    const uint32_t bank = tx >> 6;
    for (uint64_t t = blk_start + tx; t < blk_end; t += 256ULL) {
        uint32_t rid = 0u;
        if (!ResolvePairDomainRow<DomMode>(t, ne_row_ids, dict_codes, row_len, rid)) continue;
        const uint32_t kv = (k0_valid ? (k0_valid[rid] ? 1u : 0u) : 1u) |
                            (k1_valid ? (k1_valid[rid] ? 2u : 0u) : 2u);
        const int64_t k0 = (kv & 1u) ? ReadFixedValDev(k0_data, k0_w, rid) : 0LL;
        const int64_t k1 = (kv & 2u) ? ReadFixedValDev(k1_data, k1_w, rid) : 0LL;
        const uint64_t h = HashPair64(k0, k1, kv);
        const uint32_t p1 = static_cast<uint32_t>(h >> 56);
        atomicAdd(&s_cnt[bank][p1], 1u);
    }
    __syncthreads();

    const uint32_t tot = s_cnt[0][tx] + s_cnt[1][tx] + s_cnt[2][tx] + s_cnt[3][tx];
    d_blk_cnt[static_cast<size_t>(blockIdx.x) * kPairPartCoarse + tx] = tot;
}

// Single-block exact exclusive prefix sums over d_blk_cnt[num_blks * 256] -> d_blk_off & d_part_off[257].
__launch_bounds__(256)
__global__ void ResPairPartPrefix256Kernel(
    const uint32_t *__restrict__ d_blk_cnt,
    uint32_t num_blks,
    uint32_t *__restrict__ d_blk_off,
    uint32_t *__restrict__ d_part_off) {
    __shared__ uint32_t s_part_tot[kPairPartCoarse];
    __shared__ uint32_t s_part_off[kPairPartCoarse + 1u];
    const uint32_t p1 = threadIdx.x;

    uint32_t tot = 0u;
    for (uint32_t b = 0u; b < num_blks; ++b) {
        const size_t idx = static_cast<size_t>(b) * kPairPartCoarse + p1;
        const uint32_t c = d_blk_cnt[idx];
        d_blk_off[idx] = tot;
        tot += c;
    }
    s_part_tot[p1] = tot;
    __syncthreads();

    if (p1 == 0u) {
        uint32_t acc = 0u;
        for (uint32_t j = 0u; j < kPairPartCoarse; ++j) {
            s_part_off[j] = acc;
            acc += s_part_tot[j];
        }
        s_part_off[kPairPartCoarse] = acc;
    }
    __syncthreads();

    const uint32_t base = s_part_off[p1];
    d_part_off[p1] = base;
    if (p1 == 0u) {
        d_part_off[kPairPartCoarse] = s_part_off[kPairPartCoarse];
    }
    for (uint32_t b = 0u; b < num_blks; ++b) {
        d_blk_off[static_cast<size_t>(b) * kPairPartCoarse + p1] += base;
    }
}

// Pass 1B: Atomic-free global scatter of packed (fp32 << 32 | rid) into 256 coarse partitions.
template <int DomMode>
__launch_bounds__(256)
__global__ void ResPairPartScatter256Kernel(
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    const uint32_t *__restrict__ ne_row_ids,
    const uint32_t *__restrict__ dict_codes,
    const uint16_t *__restrict__ row_len,
    uint64_t dom_len,
    const uint32_t *__restrict__ d_blk_off,
    uint64_t *__restrict__ d_bufA) {
    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (dom_len + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= dom_len) return;
    const uint64_t blk_end = (blk_start + chunk < dom_len) ? (blk_start + chunk) : dom_len;

    __shared__ uint32_t s_off[kPairPartCoarse];
    const uint32_t tx = threadIdx.x;
    s_off[tx] = d_blk_off[static_cast<size_t>(blockIdx.x) * kPairPartCoarse + tx];
    __syncthreads();

    for (uint64_t t = blk_start + tx; t < blk_end; t += 256ULL) {
        uint32_t rid = 0u;
        if (!ResolvePairDomainRow<DomMode>(t, ne_row_ids, dict_codes, row_len, rid)) continue;
        const uint32_t kv = (k0_valid ? (k0_valid[rid] ? 1u : 0u) : 1u) |
                            (k1_valid ? (k1_valid[rid] ? 2u : 0u) : 2u);
        const int64_t k0 = (kv & 1u) ? ReadFixedValDev(k0_data, k0_w, rid) : 0LL;
        const int64_t k1 = (kv & 2u) ? ReadFixedValDev(k1_data, k1_w, rid) : 0LL;
        const uint64_t h = HashPair64(k0, k1, kv);
        const uint32_t p1 = static_cast<uint32_t>(h >> 56);
        // Ensure non-zero fp32 so 0u is a strictly disjoint empty sentinel in Pass 3 LDS table.
        uint32_t fp32 = static_cast<uint32_t>(h);
        if (fp32 == 0u) fp32 = 1u;
        const uint64_t packed = (static_cast<uint64_t>(fp32) << 32) | static_cast<uint64_t>(rid);
        const uint32_t dst = atomicAdd(s_off + p1, 1u);
        d_bufA[dst] = packed;
    }
}

// Pass 2: 256 blocks (1 block per coarse partition p1) subdivide each partition into 16 sub-partitions
// using top 4 bits of fp32 (entry >> 60) -> 4096 total sub-partitions in d_bufB.
__launch_bounds__(256)
__global__ void ResPairSubScatter16Kernel(
    const uint64_t *__restrict__ d_bufA,
    const uint32_t *__restrict__ d_part_off,
    uint64_t *__restrict__ d_bufB,
    uint32_t *__restrict__ d_sub_off,
    uint32_t *__restrict__ d_sub_cnt) {
    const uint32_t p1 = blockIdx.x;
    const uint32_t tx = threadIdx.x;
    const uint32_t part_start = d_part_off[p1];
    const uint32_t part_end = d_part_off[p1 + 1u];
    const uint32_t part_len = part_end - part_start;

    // +1 padding breaks the 32-word (128B) bank-conflict stride across wave64 halves.
    __shared__ uint32_t s_cnt[8][kPairPartSubPerCoarse + 1u];
    __shared__ uint32_t s_tot[kPairPartSubPerCoarse];
    __shared__ uint32_t s_off[kPairPartSubPerCoarse];

    s_cnt[tx >> 5][tx & 31u] = 0u;
    __syncthreads();

    const uint32_t bank = tx >> 5;
    for (uint32_t i = tx; i < part_len; i += 256u) {
        const uint64_t entry = d_bufA[part_start + i];
        const uint32_t p2 = static_cast<uint32_t>(entry >> 59);
        atomicAdd(&s_cnt[bank][p2], 1u);
    }
    __syncthreads();

    if (tx < kPairPartSubPerCoarse) {
        uint32_t sum = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            sum += s_cnt[k][tx];
        }
        s_tot[tx] = sum;
    }
    __syncthreads();

    if (tx == 0u) {
        uint32_t acc = part_start;
        for (uint32_t j = 0u; j < kPairPartSubPerCoarse; ++j) {
            s_off[j] = acc;
            d_sub_off[p1 * kPairPartSubPerCoarse + j] = acc;
            d_sub_cnt[p1 * kPairPartSubPerCoarse + j] = s_tot[j];
            acc += s_tot[j];
        }
    }
    __syncthreads();

    if (part_len == 0u) return;

    for (uint32_t i = tx; i < part_len; i += 256u) {
        const uint64_t entry = d_bufA[part_start + i];
        const uint32_t p2 = static_cast<uint32_t>(entry >> 59);
        const uint32_t dst = atomicAdd(s_off + p2, 1u);
        d_bufB[dst] = entry;
    }
}

constexpr uint32_t kPairPartLdsBloomWords = 2032u; // 2032*8 = 16256 B; keeps Pass 3 LDS <= 32 KiB (2 blocks/CU)

__device__ __forceinline__ void CalcLdsBloomSlot(uint32_t fp32, uint32_t &widx, uint64_t &bmask) {
    uint32_t m = fp32 * 0x9E3779B1u;
    m ^= m >> 16;
    m *= 0x85EBCA6Bu;
    m ^= m >> 13;
    widx = static_cast<uint32_t>(
        (static_cast<uint64_t>(m) * static_cast<uint64_t>(kPairPartLdsBloomWords)) >> 32);
    const uint32_t b1 = m & 63u;
    uint32_t d = (m >> 6) & 63u;
    if (d == 0u) d = 1u;
    const uint32_t b2 = (b1 + d) & 63u;
    bmask = (1ULL << b1) | (1ULL << b2);
}

// Pass 3: 4096 blocks (1 block per sub-partition q) perform pure-LDS 2-bit Blocked Bloom +
// pure-LDS exact fp32 hash-table dedup, emitting only count>=2 candidates to d_surv_rids and
// capturing up to `window` mathematically guaranteed count==1 rids into d_ones_rids.
__launch_bounds__(256)
__global__ void ResPairSubPartDedupKernel(
    const uint64_t *__restrict__ d_bufB,
    const uint32_t *__restrict__ d_sub_off,
    const uint32_t *__restrict__ d_sub_cnt,
    uint32_t window,
    uint32_t *__restrict__ d_surv_rids,
    uint32_t *__restrict__ d_surv_cnt,
    uint32_t *__restrict__ d_ones_rids,
    uint32_t *__restrict__ d_ones_cnt) {
    const uint32_t q = blockIdx.x;
    const uint32_t M_q = d_sub_cnt[q];
    if (M_q == 0u) return;
    const uint32_t sub_off = d_sub_off[q];
    const uint32_t tx = threadIdx.x;

    // <= 32 KiB total LDS (enables 2 concurrent blocks/CU on 64 KiB LDS GPUs):
    //   Sub-pass 3a Mark:   sh0.bloom_a[2032] + sh1.bloom_b[2032]
    //   Sub-pass 3a Filter: sh0.cand_pack[2032] + sh1.bloom_b[2032] (read-only)
    //   Sub-pass 3b Dedup:  sh0.cand_pack[2032] (read-only) + sh1.htab{fp[2048], cnt[2048]}
    union Half0 {
        uint64_t bloom_a[kPairPartLdsBloomWords];
        uint64_t cand_pack[kPairPartLdsBloomWords];
    };
    union Half1 {
        uint64_t bloom_b[kPairPartLdsBloomWords];
        struct {
            uint32_t fp[2048];
            uint32_t cnt[2048];
        } htab;
    };
    __shared__ Half0 sh0;
    __shared__ Half1 sh1;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_need_ones;
    __shared__ uint32_t s_overflow;
    __shared__ uint32_t s_emit_base;
    // Per-block LDS singleton buffer (136B; total LDS = 32664B <= 32 KiB -> 2 blocks/CU).
    // Eliminates the 8192-block global atomicAdd(d_ones_cnt, 1u) storm across XCDs!
    constexpr uint32_t kLocOnesCap = 32u;
    __shared__ uint32_t s_ones_rids[kLocOnesCap];
    __shared__ uint32_t s_loc_ones;
    __shared__ uint32_t s_ones_base;

    // Skew-safe escape hatch: emit entire heavy sub-partition directly to d_surv_rids.
    if (M_q > 65536u) {
        if (tx == 0u) {
            s_emit_base = atomicAdd(d_surv_cnt, M_q);
        }
        __syncthreads();
        const uint32_t base = s_emit_base;
        for (uint32_t i = tx; i < M_q; i += 256u) {
            d_surv_rids[base + i] = static_cast<uint32_t>(d_bufB[sub_off + i]);
        }
        return;
    }

    const bool use_loc_ones = (window <= kLocOnesCap);
    const uint32_t loc_ones_cap = use_loc_ones ? window : kLocOnesCap;

    #pragma unroll
    for (uint32_t j = tx; j < kPairPartLdsBloomWords; j += 256u) {
        sh0.bloom_a[j] = 0ULL;
        sh1.bloom_b[j] = 0ULL;
    }
    if (tx == 0u) {
        s_cand_cnt = 0u;
        s_overflow = 0u;
        s_loc_ones = 0u;
        s_need_ones = (TqexAtomicLoadRelaxedAgent(d_ones_cnt) < window) ? 1u : 0u;
    }
    __syncthreads();

    auto flush_loc_ones = [&]() {
        if (!use_loc_ones) return;
        const uint32_t raw = s_loc_ones;
        if (raw == 0u) return;
        const uint32_t n = (raw < loc_ones_cap) ? raw : loc_ones_cap;
        __syncthreads();
        if (tx == 0u) {
            if (TqexAtomicLoadRelaxedAgent(d_ones_cnt) < window) {
                s_ones_base = atomicAdd(d_ones_cnt, n);
            } else {
                s_ones_base = window;
            }
            s_loc_ones = 0u;
            if (s_ones_base >= window || n >= window - s_ones_base) {
                s_need_ones = 0u;
            }
        }
        __syncthreads();
        const uint32_t ob = s_ones_base;
        if (tx < n && ob < window && tx < window - ob) {
            d_ones_rids[ob + tx] = s_ones_rids[tx];
        }
        __syncthreads();
    };

    // Sub-pass 3a (Mark): 2-bit Blocked Bloom in LDS (k=2 bits per fp32)
    for (uint32_t i = tx; i < M_q; i += 256u) {
        const uint64_t entry = d_bufB[sub_off + i];
        const uint32_t fp32 = static_cast<uint32_t>(entry >> 32);
        uint32_t widx = 0u;
        uint64_t bmask = 0ULL;
        CalcLdsBloomSlot(fp32, widx, bmask);

        const uint64_t prev_a = static_cast<uint64_t>(
            atomicOr(reinterpret_cast<U64 *>(sh0.bloom_a + widx), static_cast<U64>(bmask)));
        const uint64_t dup = prev_a & bmask;
        if (dup != 0ULL) {
            atomicOr(reinterpret_cast<U64 *>(sh1.bloom_b + widx), static_cast<U64>(dup));
        }
    }
    __syncthreads();

    // Sub-pass 3a (Filter): sh0.bloom_a is dead -> compact in_B into sh0.cand_pack.
    // Any !in_B entry is mathematically guaranteed singleton (count == 1).
    for (uint32_t i = tx; i < M_q; i += 256u) {
        const uint64_t entry = d_bufB[sub_off + i];
        const uint32_t fp32 = static_cast<uint32_t>(entry >> 32);
        uint32_t widx = 0u;
        uint64_t bmask = 0ULL;
        CalcLdsBloomSlot(fp32, widx, bmask);

        if ((sh1.bloom_b[widx] & bmask) == bmask) {
            const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
            if (pos < kPairPartLdsBloomWords) {
                sh0.cand_pack[pos] = entry;
            }
        } else if (*static_cast<const volatile uint32_t *>(&s_need_ones) != 0u) {
            if (use_loc_ones) {
                const uint32_t lp = atomicAdd(&s_loc_ones, 1u);
                if (lp < loc_ones_cap) {
                    s_ones_rids[lp] = static_cast<uint32_t>(entry);
                } else {
                    s_need_ones = 0u;
                }
            } else {
                const uint32_t opos = atomicAdd(d_ones_cnt, 1u);
                if (opos < window) {
                    d_ones_rids[opos] = static_cast<uint32_t>(entry);
                } else {
                    s_need_ones = 0u;
                }
            }
        }
    }
    __syncthreads();
    flush_loc_ones();

    const uint32_t cand_cnt = s_cand_cnt;
    if (cand_cnt == 0u) return;

    // Dense heavy-hitter partition (> kPairPartLdsBloomWords in_B entries): emit all in_B cleanly.
    if (cand_cnt > kPairPartLdsBloomWords) {
        const uint32_t aligned_M = (M_q + 255u) & ~255u;
        for (uint32_t base_i = 0u; base_i < aligned_M; base_i += 256u) {
            const uint32_t i = base_i + tx;
            bool keep = false;
            uint32_t rid = 0u;
            if (i < M_q) {
                const uint64_t entry = d_bufB[sub_off + i];
                const uint32_t fp32 = static_cast<uint32_t>(entry >> 32);
                uint32_t widx = 0u;
                uint64_t bmask = 0ULL;
                CalcLdsBloomSlot(fp32, widx, bmask);
                if ((sh1.bloom_b[widx] & bmask) == bmask) {
                    keep = true;
                    rid = static_cast<uint32_t>(entry);
                }
            }
            unsigned tile_tot = 0u;
            const unsigned rank = TqexBlockExclusiveScanBool256(keep, &tile_tot);
            if (tile_tot > 0u) {
                if (tx == 0u) {
                    s_emit_base = atomicAdd(d_surv_cnt, tile_tot);
                }
                __syncthreads();
                if (keep) {
                    d_surv_rids[s_emit_base + rank] = rid;
                }
            }
            __syncthreads();
        }
        return;
    }

    // Sub-pass 3b: Pure-LDS exact fp32 deduplication over sh0.cand_pack[0..cand_cnt) (ZERO HBM reads).
    #pragma unroll
    for (uint32_t j = tx; j < 2048u; j += 256u) {
        sh1.htab.fp[j] = 0u;
        sh1.htab.cnt[j] = 0u;
    }
    __syncthreads();

    for (uint32_t i = tx; i < cand_cnt; i += 256u) {
        const uint32_t fp32 = static_cast<uint32_t>(sh0.cand_pack[i] >> 32);
        const uint32_t base = ((fp32 * 0x9E3779B1u) >> 21) & 2047u;
        bool placed = false;
        for (uint32_t p = 0u; p < 64u; ++p) {
            const uint32_t pos = (base + p) & 2047u;
            const uint32_t cur = *static_cast<const volatile uint32_t *>(sh1.htab.fp + pos);
            if (cur == fp32) {
                atomicAdd(sh1.htab.cnt + pos, 1u);
                placed = true;
                break;
            }
            if (cur == 0u) {
                const uint32_t prev = atomicCAS(sh1.htab.fp + pos, 0u, fp32);
                if (prev == 0u || prev == fp32) {
                    atomicAdd(sh1.htab.cnt + pos, 1u);
                    placed = true;
                    break;
                }
            }
        }
        if (!placed) {
            s_overflow = 1u;
        }
    }
    __syncthreads();

    if (s_overflow != 0u) {
        if (tx == 0u) {
            s_emit_base = atomicAdd(d_surv_cnt, cand_cnt);
        }
        __syncthreads();
        const uint32_t base = s_emit_base;
        for (uint32_t i = tx; i < cand_cnt; i += 256u) {
            d_surv_rids[base + i] = static_cast<uint32_t>(sh0.cand_pack[i]);
        }
        return;
    }

    // Exact pass (!s_overflow): emit ONLY entries with cnt >= 2; cnt == 1 entries are exact singletons.
    const uint32_t aligned_C = (cand_cnt + 255u) & ~255u;
    for (uint32_t base_i = 0u; base_i < aligned_C; base_i += 256u) {
        const uint32_t i = base_i + tx;
        bool keep = false;
        uint32_t rid = 0u;
        if (i < cand_cnt) {
            const uint64_t entry = sh0.cand_pack[i];
            const uint32_t fp32 = static_cast<uint32_t>(entry >> 32);
            rid = static_cast<uint32_t>(entry);
            const uint32_t base = ((fp32 * 0x9E3779B1u) >> 21) & 2047u;
            uint32_t c = 0u;
            for (uint32_t p = 0u; p < 64u; ++p) {
                const uint32_t pos = (base + p) & 2047u;
                if (sh1.htab.fp[pos] == fp32) {
                    c = sh1.htab.cnt[pos];
                    break;
                }
            }
            if (c >= 2u) {
                keep = true;
            } else if (*static_cast<const volatile uint32_t *>(&s_need_ones) != 0u) {
                if (use_loc_ones) {
                    const uint32_t lp = atomicAdd(&s_loc_ones, 1u);
                    if (lp < loc_ones_cap) {
                        s_ones_rids[lp] = rid;
                    } else {
                        s_need_ones = 0u;
                    }
                } else {
                    const uint32_t opos = atomicAdd(d_ones_cnt, 1u);
                    if (opos < window) {
                        d_ones_rids[opos] = rid;
                    } else {
                        s_need_ones = 0u;
                    }
                }
            }
        }
        unsigned tile_tot = 0u;
        const unsigned rank = TqexBlockExclusiveScanBool256(keep, &tile_tot);
        if (tile_tot > 0u) {
            if (tx == 0u) {
                s_emit_base = atomicAdd(d_surv_cnt, tile_tot);
            }
            __syncthreads();
            if (keep) {
                d_surv_rids[s_emit_base + rank] = rid;
            }
        }
        __syncthreads();
    }
    flush_loc_ones();
}

// Materialize guaranteed count==1 rids into ResPairAggRow (only launched when groups_ge2 < window).
__launch_bounds__(256)
__global__ void ResPairMaterializeOneRidsKernel(
    const uint32_t *__restrict__ rids, uint32_t count,
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    const void *__restrict__ sum_data, uint8_t sum_w, const uint8_t *__restrict__ sum_valid,
    const void *__restrict__ avg_data, uint8_t avg_w, const uint8_t *__restrict__ avg_valid,
    ResPairAggRow *__restrict__ out) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= count) return;
    const uint32_t rid = rids[i];
    const uint32_t kv = (k0_valid ? (k0_valid[rid] ? 1u : 0u) : 1u) |
                        (k1_valid ? (k1_valid[rid] ? 2u : 0u) : 2u);
    ResPairAggRow r{};
    r.key0 = (kv & 1u) ? ReadFixedValDev(k0_data, k0_w, rid) : 0LL;
    r.key1 = (kv & 2u) ? ReadFixedValDev(k1_data, k1_w, rid) : 0LL;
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
    out[i] = r;
}

// Independent Level-2 pair hash functions for Cascaded L2-Resident Blocked Bloom fallback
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
__launch_bounds__(256)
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

// Stage 2A (Cascaded L2 Bloom fallback): compact Level-1 surviving row IDs using subgroup scan,
// and capture up to `window` guaranteed exact count==1 rows from !in_bloom_b1.
template <int DomMode>
__launch_bounds__(256)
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
    __shared__ uint32_t s_base;
    __shared__ uint32_t s_need_ones;

    const uint32_t tx = threadIdx.x;
    if (tx == 0u) {
        s_need_ones = (*static_cast<const volatile uint32_t *>(d_l1_ones_cnt) < window) ? 1u : 0u;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t base_t = static_cast<uint64_t>(blockIdx.x) * 256ULL; base_t < dom_len;
         base_t += stride) {
        if (tx == 0u && s_need_ones != 0u &&
            TqexAtomicLoadRelaxedAgent(d_l1_ones_cnt) >= window) {
            s_need_ones = 0u;
        }
        __syncthreads();

        const uint64_t t = base_t + tx;
        uint32_t rid = 0u;
        bool keep = false;
        if (t < dom_len && ResolvePairDomainRow<DomMode>(t, ne_row_ids, dict_codes, row_len, rid)) {
            const uint32_t kv = (k0_valid ? (k0_valid[rid] ? 1u : 0u) : 1u) |
                                (k1_valid ? (k1_valid[rid] ? 2u : 0u) : 2u);
            const int64_t k0 = (kv & 1u) ? ReadFixedValDev(k0_data, k0_w, rid) : 0LL;
            const int64_t k1 = (kv & 2u) ? ReadFixedValDev(k1_data, k1_w, rid) : 0LL;

            uint32_t widx = 0u, h1 = 0u, h2 = 0u;
            uint64_t mask = 0ULL;
            CalcPairBloomSlot<1>(k0, k1, kv, bloom_word_mask, widx, mask, h1, h2);
            if ((bloom_b1[widx] & mask) == mask) {
                keep = true;
            } else if (*static_cast<const volatile uint32_t *>(&s_need_ones) != 0u) {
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
                } else {
                    s_need_ones = 0u;
                }
            }
        }

        unsigned cnt = 0u;
        const unsigned rank = TqexBlockExclusiveScanBool256(keep, &cnt);
        if (cnt > 0u) {
            if (tx == 0u) {
                s_base = atomicAdd(d_surv_cnt, cnt);
            }
            __syncthreads();
            if (keep) {
                out_surv_rids[s_base + rank] = rid;
            }
        }
        __syncthreads();
    }
}

template <int DomMode, bool UseBloom, int Level>
__launch_bounds__(256)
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
__launch_bounds__(256)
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
    __shared__ uint32_t s_spec_full;
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    if (threadIdx.x == 0u) {
        s_spec_full =
            (*static_cast<const volatile uint32_t *>(out_cand_cnt) >= kPairMaxCands) ? 1u : 0u;
    }
    __syncthreads();

    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c >= min_valid_cnt) {
            const uint64_t ot = table[i].owner_and_tag;
            if (ot != 0ULL) {
                const uint32_t bin =
                    63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
                atomicAdd(sh + bin, 1u);
                if (*static_cast<const volatile uint32_t *>(&s_spec_full) == 0u) {
                    const uint32_t pos = atomicAdd(out_cand_cnt, 1u);
                    if (pos < kPairMaxCands) {
                        const uint32_t o = static_cast<uint32_t>(ot) - 1u;
                        out_cands[pos] = BuildPairAggRowFromSlot(
                            table[i], c, o, k0_data, k0_w, k0_valid, k1_data, k1_w, k1_valid,
                            sum_use_count, avg_use_count);
                    } else {
                        s_spec_full = 1u;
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

__launch_bounds__(256)
__global__ void ResPairCountGeKernel(const ResPairSlot *__restrict__ table, uint32_t cap,
                                     uint64_t min_cnt, uint32_t *__restrict__ out_cnt) {
    uint32_t acc = 0u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (table[i].count >= min_cnt && table[i].owner_and_tag != 0ULL) ++acc;
    }
    const unsigned blk_sum = TqexBlockReduceSum256(acc);
    if (threadIdx.x == 0u && blk_sum != 0u) {
        atomicAdd(out_cnt, blk_sum);
    }
}

__launch_bounds__(256)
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
template <int DomMode, int Level>
__launch_bounds__(256)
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
        if (*static_cast<const volatile uint32_t *>(d_ones_cnt) >= need_ones) {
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

// Completeness helper: collect up to `need_ones` exact count==1 groups from d_htable.
__launch_bounds__(256)
__global__ void ResPairCollectTableCountOneKernel(
    const ResPairSlot *__restrict__ table, uint32_t cap,
    const void *__restrict__ k0_data, uint8_t k0_w, const uint8_t *__restrict__ k0_valid,
    const void *__restrict__ k1_data, uint8_t k1_w, const uint8_t *__restrict__ k1_valid,
    bool sum_use_count, bool avg_use_count,
    uint32_t need_ones,
    ResPairAggRow *__restrict__ out_ones,
    uint32_t *__restrict__ d_ones_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (*static_cast<const volatile uint32_t *>(d_ones_cnt) >= need_ones) {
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

void LaunchPairPartHist256(int dom_mode, unsigned blks, hipStream_t stream,
                           const GpuFixedCol &c0, const GpuFixedCol &c1,
                           const uint32_t *d_ne_ids, const uint32_t *d_codes,
                           const uint16_t *d_rlen, uint64_t dom_len,
                           uint32_t *d_blk_cnt) {
    switch (dom_mode) {
    case DOM_ALL:
        ResPairPartHist256Kernel<DOM_ALL><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_blk_cnt);
        break;
    case DOM_SPARSE_IDS:
        ResPairPartHist256Kernel<DOM_SPARSE_IDS><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_blk_cnt);
        break;
    case DOM_DENSE_DICT_CODES:
        ResPairPartHist256Kernel<DOM_DENSE_DICT_CODES><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_blk_cnt);
        break;
    default:
        ResPairPartHist256Kernel<DOM_DENSE_ROW_LEN><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_blk_cnt);
        break;
    }
}

void LaunchPairPartScatter256(int dom_mode, unsigned blks, hipStream_t stream,
                              const GpuFixedCol &c0, const GpuFixedCol &c1,
                              const uint32_t *d_ne_ids, const uint32_t *d_codes,
                              const uint16_t *d_rlen, uint64_t dom_len,
                              const uint32_t *d_blk_off, uint64_t *d_bufA) {
    switch (dom_mode) {
    case DOM_ALL:
        ResPairPartScatter256Kernel<DOM_ALL><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_blk_off, d_bufA);
        break;
    case DOM_SPARSE_IDS:
        ResPairPartScatter256Kernel<DOM_SPARSE_IDS><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_blk_off, d_bufA);
        break;
    case DOM_DENSE_DICT_CODES:
        ResPairPartScatter256Kernel<DOM_DENSE_DICT_CODES><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_blk_off, d_bufA);
        break;
    default:
        ResPairPartScatter256Kernel<DOM_DENSE_ROW_LEN><<<blks, 256, 0, stream>>>(
            c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            d_ne_ids, d_codes, d_rlen, dom_len, d_blk_off, d_bufA);
        break;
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

enum class SubCapMode : int32_t {
    kOptimistic = 0, // LLC-friendly ~0.45x group_rows; per-group auto-retry on dense groups
    kTight = 1,      // 1.5x group_rows
    kSafe = 2,       // 2.0x group_rows
};

inline uint32_t CalcInlineSubCap(uint64_t group_rows, SubCapMode mode) {
    uint64_t mult = 0ULL;
    if (mode == SubCapMode::kOptimistic) {
        mult = (group_rows <= 8192ULL)
                   ? (group_rows * 2ULL)
                   : std::max<uint64_t>(16384ULL, (group_rows * 9ULL + 19ULL) / 20ULL);
    } else if (mode == SubCapMode::kTight) {
        mult = (group_rows * 3ULL + 1ULL) / 2ULL;
    } else {
        mult = group_rows * 2ULL;
    }
    const uint64_t clamped =
        std::min<uint64_t>(std::max<uint64_t>(mult, 64ULL), kInlineMaxSubCapPerGroup);
    return static_cast<uint32_t>((clamped + 63ULL) & ~63ULL);
}

inline void LaunchDenseGroupStats(
    unsigned blks, hipStream_t stream,
    const GpuFixedCol &ck, uint32_t span,
    const GpuFixedCol *cs, const GpuFixedCol *ca,
    bool narrow_sum, bool narrow_avg,
    uint64_t row_count,
    uint64_t *d_rows,
    int64_t *d_sum_hi, int64_t *d_sum_lo, uint64_t *d_sum_n,
    int64_t *d_avg_hi, int64_t *d_avg_lo, uint64_t *d_avg_n) {
    const void *sd = cs ? cs->d_data : nullptr;
    const uint8_t sw = cs ? cs->width : 8u;
    const uint8_t *sv = cs ? cs->d_valid : nullptr;
    const void *ad = ca ? ca->d_data : nullptr;
    const uint8_t aw = ca ? ca->width : 8u;
    const uint8_t *av = ca ? ca->d_valid : nullptr;

    if (cs && ca) {
        if (narrow_sum && narrow_avg) {
            ResDenseGroupStatsKernel<true, true, true, true><<<blks, 256, 0, stream>>>(
                ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
                sd, sw, sv, ad, aw, av, row_count,
                d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
        } else if (narrow_sum) {
            ResDenseGroupStatsKernel<true, true, true, false><<<blks, 256, 0, stream>>>(
                ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
                sd, sw, sv, ad, aw, av, row_count,
                d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
        } else if (narrow_avg) {
            ResDenseGroupStatsKernel<true, true, false, true><<<blks, 256, 0, stream>>>(
                ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
                sd, sw, sv, ad, aw, av, row_count,
                d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
        } else {
            ResDenseGroupStatsKernel<true, true, false, false><<<blks, 256, 0, stream>>>(
                ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
                sd, sw, sv, ad, aw, av, row_count,
                d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
        }
    } else if (cs) {
        if (narrow_sum) {
            ResDenseGroupStatsKernel<true, false, true, false><<<blks, 256, 0, stream>>>(
                ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
                sd, sw, sv, ad, aw, av, row_count,
                d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
        } else {
            ResDenseGroupStatsKernel<true, false, false, false><<<blks, 256, 0, stream>>>(
                ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
                sd, sw, sv, ad, aw, av, row_count,
                d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
        }
    } else if (ca) {
        if (narrow_avg) {
            ResDenseGroupStatsKernel<false, true, false, true><<<blks, 256, 0, stream>>>(
                ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
                sd, sw, sv, ad, aw, av, row_count,
                d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
        } else {
            ResDenseGroupStatsKernel<false, true, false, false><<<blks, 256, 0, stream>>>(
                ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
                sd, sw, sv, ad, aw, av, row_count,
                d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
        }
    } else {
        ResDenseGroupStatsKernel<false, false, false, false><<<blks, 256, 0, stream>>>(
            ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
            sd, sw, sv, ad, aw, av, row_count,
            d_rows, d_sum_hi, d_sum_lo, d_sum_n, d_avg_hi, d_avg_lo, d_avg_n);
    }
}

inline bool PairRowOrderLess(const ResPairAggRow &a, const ResPairAggRow &b) {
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
}

} // namespace

struct PairVNativeTile {
    uint32_t seg_idx;
    uint32_t row_off;
    uint32_t count;
};

__launch_bounds__(256)
__global__ void PairVNativeCompactNonEmptyKernel(VNativeColView view,
                                                 const PairVNativeTile *__restrict__ tiles,
                                                 uint32_t num_tiles,
                                                 const uint16_t *__restrict__ d_dict_entry_len,
                                                 uint32_t *__restrict__ out_rids,
                                                 uint32_t max_rids,
                                                 uint32_t *__restrict__ out_cnt,
                                                 uint32_t *__restrict__ out_ovf) {
    constexpr uint32_t kBufCap = 1024u;
    __shared__ uint32_t s_rids[kBufCap];
    __shared__ uint32_t s_buf_cnt;
    __shared__ uint32_t s_gbase;

    const uint32_t tx = threadIdx.x;
    if (tx == 0u) s_buf_cnt = 0u;
    __syncthreads();

    auto flush_sbuf = [&]() {
        const uint32_t n = s_buf_cnt;
        if (n == 0u) return;
        __syncthreads();
        if (tx == 0u) {
            s_gbase = atomicAdd(out_cnt, n);
            if (s_gbase > max_rids || n > max_rids - s_gbase) {
                atomicExch(out_ovf, 1u);
            }
            s_buf_cnt = 0u;
        }
        __syncthreads();
        const uint32_t base = s_gbase;
        for (uint32_t k = tx; k < n; k += 256u) {
            if (base <= max_rids && k < max_rids - base) {
                out_rids[base + k] = s_rids[k];
            }
        }
        __syncthreads();
    };

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const PairVNativeTile tile = tiles[t];
        const VarcharNativeSegDesc seg = view.d_segs[tile.seg_idx];
        const uint64_t seg_rstart = seg.row_start;
        const bool is_ld = (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT);
        const uint8_t *seg_packed = is_ld ? (view.d_packed + seg.packed_off) : nullptr;
        const uint16_t *seg_dlen =
            (is_ld && d_dict_entry_len) ? (d_dict_entry_len + seg.weights_off) : nullptr;
        const uint32_t *seg_idx_buf = is_ld ? (view.d_idx + seg.idx_off) : nullptr;
        const uint64_t *vwords = (is_ld && seg.valid_kind == TQEX_VALID_BITMASK &&
                                  view.d_valid_bits)
                                     ? (view.d_valid_bits + (seg.valid_off >> 3u))
                                     : nullptr;

        for (uint32_t chunk = 0u; chunk < tile.count; chunk += 256u) {
            const uint32_t loc = chunk + tx;
            bool keep = false;
            uint32_t rid = 0u;
            if (loc < tile.count) {
                const uint32_t r_in_seg = tile.row_off + loc;
                rid = static_cast<uint32_t>(seg_rstart + r_in_seg);
                if (is_ld) {
                    if (ValidityBitIsValid(seg.valid_kind, vwords, r_in_seg)) {
                        const uint32_t code =
                            UnpackBitpackedU32(seg_packed, r_in_seg, seg.bit_width);
                        if (code > 0u && code < seg.num_entries && code != seg.empty_code) {
                            if (seg_dlen) {
                                const uint16_t enc_len = seg_dlen[code];
                                keep = (enc_len != 0u && enc_len != 0xFFFFu);
                            } else {
                                const uint32_t end_off = seg_idx_buf[code];
                                const uint32_t start_off = seg_idx_buf[code - 1u];
                                keep = (end_off > start_off && end_off <= seg.bytes_len);
                            }
                        }
                    }
                } else {
                    const uint64_t *sym = nullptr;
                    const uint8_t *slen = nullptr;
                    const VarcharNativeRowSpan sp =
                        ReadVNativeSegRowDev(view, tile.seg_idx, r_in_seg, sym, slen);
                    keep = (!sp.is_null && sp.len > 0u);
                }
            }

            unsigned tile_tot = 0u;
            const unsigned rank = TqexBlockExclusiveScanBool256(keep, &tile_tot);
            if (tile_tot > 0u) {
                if (s_buf_cnt + tile_tot > kBufCap) {
                    flush_sbuf();
                }
                const uint32_t cur_off = s_buf_cnt;
                if (keep) {
                    s_rids[cur_off + rank] = rid;
                }
                __syncthreads();
                if (tx == 0u) {
                    s_buf_cnt = cur_off + tile_tot;
                }
                __syncthreads();
            }
        }
    }
    flush_sbuf();
}

__launch_bounds__(256)
__global__ void PairVNativeFillRowLenKernel(VNativeColView view,
                                            const PairVNativeTile *__restrict__ tiles,
                                            uint32_t num_tiles,
                                            const uint16_t *__restrict__ d_dict_entry_len,
                                            uint16_t *__restrict__ out_rlen) {
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const PairVNativeTile tile = tiles[t];
        const VarcharNativeSegDesc seg = view.d_segs[tile.seg_idx];
        const uint64_t seg_rstart = seg.row_start;
        const bool is_ld = (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT);
        const uint8_t *seg_packed = is_ld ? (view.d_packed + seg.packed_off) : nullptr;
        const uint16_t *seg_dlen =
            (is_ld && d_dict_entry_len) ? (d_dict_entry_len + seg.weights_off) : nullptr;
        const uint32_t *seg_idx_buf = is_ld ? (view.d_idx + seg.idx_off) : nullptr;
        const uint64_t *vwords = (is_ld && seg.valid_kind == TQEX_VALID_BITMASK &&
                                  view.d_valid_bits)
                                     ? (view.d_valid_bits + (seg.valid_off >> 3u))
                                     : nullptr;

        for (uint32_t loc = threadIdx.x; loc < tile.count; loc += 256u) {
            const uint32_t r_in_seg = tile.row_off + loc;
            bool ne = false;
            if (is_ld) {
                if (ValidityBitIsValid(seg.valid_kind, vwords, r_in_seg)) {
                    const uint32_t code = UnpackBitpackedU32(seg_packed, r_in_seg, seg.bit_width);
                    if (code > 0u && code < seg.num_entries && code != seg.empty_code) {
                        if (seg_dlen) {
                            const uint16_t enc_len = seg_dlen[code];
                            ne = (enc_len != 0u && enc_len != 0xFFFFu);
                        } else {
                            const uint32_t end_off = seg_idx_buf[code];
                            const uint32_t start_off = seg_idx_buf[code - 1u];
                            ne = (end_off > start_off && end_off <= seg.bytes_len);
                        }
                    }
                }
            } else {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const VarcharNativeRowSpan sp =
                    ReadVNativeSegRowDev(view, tile.seg_idx, r_in_seg, sym, slen);
                ne = (!sp.is_null && sp.len > 0u);
            }
            out_rlen[seg_rstart + r_in_seg] = ne ? 1u : 0u;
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
    const uint32_t slot_map_elems = std::max<uint32_t>(S, std::max<uint32_t>(in_top_words * 2u, 32u));
    const uint32_t gather_cap = std::min<uint32_t>(S, std::max<uint32_t>(window, 256u));
    const bool sum_has_valid = (cs && cs->d_valid != nullptr);
    const bool avg_has_valid = (ca && ca->d_valid != nullptr);

    size_t need = 2u * Align256(size_t(S) * sizeof(uint64_t)) + // d_rows, d_dist
                  Align256(size_t(max_sub_cap_total) * sizeof(uint64_t)) + // d_val_sets / d_owners
                  Align256(size_t(slot_map_elems) * sizeof(int16_t)) +     // d_slot_to_w / d_in_top_bits
                  Align256(sizeof(InlineBatchIn)) +
                  Align256(sizeof(InlineBatchOut)) +
                  Align256(size_t(gather_cap) * sizeof(uint32_t)) +
                  Align256(size_t(gather_cap) * sizeof(ResIntDistinctRow)) +
                  4096u;
    if (cs) need += (sum_has_valid ? 3u : 2u) * Align256(size_t(S) * sizeof(uint64_t));
    if (ca) need += (avg_has_valid ? 3u : 2u) * Align256(size_t(S) * sizeof(uint64_t));

    const size_t need_hmeta = std::max<size_t>(
        2u * Align256(size_t(S) * sizeof(uint64_t)) + 4096u,
        Align256(size_t(S) * sizeof(uint64_t)) +
            Align256(size_t(slot_map_elems) * sizeof(int16_t)) +
            Align256(sizeof(InlineBatchIn)) + Align256(sizeof(InlineBatchOut)) + 4096u);
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, need);
    if (!sc || !sc.Ensure(need, need_hmeta)) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint64_t *d_rows = ba.Alloc<uint64_t>(S);
    uint64_t *d_dist = ba.Alloc<uint64_t>(S);
    int64_t *d_sum_hi = cs ? ba.Alloc<int64_t>(S) : nullptr;
    int64_t *d_sum_lo = cs ? ba.Alloc<int64_t>(S) : nullptr;
    uint64_t *d_sum_n = sum_has_valid ? ba.Alloc<uint64_t>(S) : nullptr;
    int64_t *d_avg_hi = ca ? ba.Alloc<int64_t>(S) : nullptr;
    int64_t *d_avg_lo = ca ? ba.Alloc<int64_t>(S) : nullptr;
    uint64_t *d_avg_n = avg_has_valid ? ba.Alloc<uint64_t>(S) : nullptr;
    int16_t *d_slot_to_w = ba.Alloc<int16_t>(slot_map_elems);
    InlineBatchIn *d_inline_in = ba.Alloc<InlineBatchIn>(1);
    InlineBatchOut *d_inline_out = ba.Alloc<InlineBatchOut>(1);
    uint32_t *d_top_slots = ba.Alloc<uint32_t>(gather_cap);
    ResIntDistinctRow *d_top_out = ba.Alloc<ResIntDistinctRow>(gather_cap);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1);
    uint64_t *d_val_sets = ba.Alloc<uint64_t>(max_sub_cap_total);
    if (!d_rows || !d_dist || !d_slot_to_w || !d_inline_in || !d_inline_out ||
        !d_top_slots || !d_top_out || !d_retry || !d_val_sets ||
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

    // Step 1: Coalesced dense group stats with per-block LDS hot-slot combiner
    const unsigned stats_blks = PersistentGridBlocks(row_count, 4u);
    const uint64_t blk_chunk_est =
        (((row_count + uint64_t(stats_blks) - 1ULL) / uint64_t(stats_blks)) + 255ULL) & ~255ULL;
    const bool narrow_sum = (cs && cs->width <= 4u && blk_chunk_est < (1ULL << 31));
    const bool narrow_avg = (ca && ca->width <= 4u && blk_chunk_est < (1ULL << 31));

    LaunchDenseGroupStats(stats_blks, stream, ck, span, cs, ca, narrow_sum, narrow_avg,
                          row_count, d_rows, d_sum_hi, d_sum_lo, d_sum_n,
                          d_avg_hi, d_avg_lo, d_avg_n);

    // Copy d_rows to pinned sc.h_meta()[0 .. S*8) (<= 2.0 MiB)
    uint64_t *h_rows = reinterpret_cast<uint64_t *>(sc.h_meta());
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

    // Pinned host staging layout AFTER h_rows in sc.h_meta() (total <= 2.6 MiB << 8 MiB)
    const size_t off_slot_map = Align256(size_t(S) * sizeof(uint64_t));
    const size_t off_inline_in = off_slot_map + Align256(size_t(slot_map_elems) * sizeof(int16_t));
    const size_t off_inline_out = off_inline_in + Align256(sizeof(InlineBatchIn));

    int16_t *h_slot_to_w = reinterpret_cast<int16_t *>(sc.h_meta() + off_slot_map);
    InlineBatchIn *h_inline_in = reinterpret_cast<InlineBatchIn *>(sc.h_meta() + off_inline_in);
    InlineBatchOut *h_inline_out = reinterpret_cast<InlineBatchOut *>(sc.h_meta() + off_inline_out);

    const unsigned inline_blks = PersistentGridBlocks(row_count, 8u);

    // Runs one inline distinct batch. Populates out_dist[w] for every non-overflowing w,
    // and appends overflowing batch-local indices w into out_failed_w. Returns 0 on success, -1 on hip error.
    auto RunInlineDistinctBatch = [&](const std::vector<uint32_t> &batch_slots,
                                      const std::vector<uint32_t> &batch_caps,
                                      uint64_t total_sub_cap,
                                      std::vector<uint64_t> &out_dist,
                                      std::vector<uint32_t> &out_failed_w) -> int {
        const uint32_t num_w = static_cast<uint32_t>(batch_slots.size());
        const bool small_batch = (num_w <= kInlineSmallBatchMax);

        uint32_t cur_off = 0u;
        if (small_batch) {
            for (uint32_t w = 0u; w < num_w; ++w) {
                h_inline_in->target_slots[w] = batch_slots[w];
                h_inline_in->sub_off[w] = cur_off;
                h_inline_in->sub_cap[w] = batch_caps[w];
                cur_off += batch_caps[w];
            }
        } else {
            std::memset(h_slot_to_w, 0xFF, size_t(S) * sizeof(int16_t));
            for (uint32_t w = 0u; w < num_w; ++w) {
                h_slot_to_w[batch_slots[w]] = static_cast<int16_t>(w);
                h_inline_in->sub_off[w] = cur_off;
                h_inline_in->sub_cap[w] = batch_caps[w];
                cur_off += batch_caps[w];
            }
            if (hipMemcpyAsync(d_slot_to_w, h_slot_to_w, size_t(S) * sizeof(int16_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess)
                return -1;
        }

        if (hipMemcpyAsync(d_inline_in, h_inline_in, sizeof(InlineBatchIn),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_inline_out, 0, sizeof(InlineBatchOut), stream) != hipSuccess ||
            hipMemsetAsync(d_val_sets, 0, size_t(total_sub_cap) * sizeof(uint64_t), stream) !=
                hipSuccess)
            return -1;

        if (small_batch) {
            ResTopGroupsInlineDistinctKernel<true><<<inline_blks, 256, 0, stream>>>(
                ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
                cd.d_data, cd.width, cd.d_valid,
                nullptr, d_inline_in, num_w, row_count,
                d_val_sets, d_inline_out);
        } else {
            ResTopGroupsInlineDistinctKernel<false><<<inline_blks, 256, 0, stream>>>(
                ck.d_data, ck.width, ck.d_valid, ck.min_val, span,
                cd.d_data, cd.width, cd.d_valid,
                d_slot_to_w, d_inline_in, num_w, row_count,
                d_val_sets, d_inline_out);
        }

        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_inline_out, d_inline_out, sizeof(InlineBatchOut),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;

        out_dist.resize(num_w);
        out_failed_w.clear();
        for (uint32_t w = 0u; w < num_w; ++w) {
            if (h_inline_out->w_retry[w] != 0u) {
                out_failed_w.push_back(w);
            } else {
                out_dist[w] =
                    h_inline_out->w_dist[w] + (h_inline_out->zero_seen[w] ? 1ULL : 0ULL);
            }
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

        uint32_t *h_slots = reinterpret_cast<uint32_t *>(sc.h_meta() + off_slot_map);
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

    const unsigned dist_blks = PersistentGridBlocks(row_count, 8u);
    const uint64_t l2_batch_slots = std::min<uint64_t>(
        max_sub_cap_total,
        std::max<uint64_t>(4ULL << 20,
                           (GetLastLevelCacheBudgetBytes() * 7ULL) / (8ULL * sizeof(uint64_t))));

    // =========================================================================
    // Case A: ORDER BY COUNT(*) DESC
    // =========================================================================
    if (order_by_count_star != 0) {
        std::partial_sort(active.begin(), active.begin() + take, active.end(), cmp_rows);

        // Exact deterministic top-`take` winners ordered by `(rows DESC, is_null ASC, key ASC)`.
        std::vector<uint32_t> cand_slots(active.begin(), active.begin() + take);

        // Fast LLC-resident inline-value sub-table path when |W| <= 256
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
                std::vector<uint32_t> failed_w;
                int rc = RunInlineDistinctBatch(b_slots, b_caps, b_sum, b_dists, failed_w);
                if (rc < 0) return -1;

                // Keep every non-overflowing group's exact count immediately.
                std::vector<uint8_t> is_failed(b_slots.size(), 0u);
                for (uint32_t fw : failed_w) is_failed[fw] = 1u;
                for (size_t j = 0; j < b_slots.size(); ++j) {
                    if (!is_failed[j]) {
                        win_dists[start_pos + j] = b_dists[j];
                    }
                }
                if (failed_w.empty()) continue;

                // Retry ONLY the overflowing w's with kTight!
                size_t fpos = 0u;
                while (fpos < failed_w.size() && inline_ok) {
                    std::vector<uint32_t> t_slots;
                    std::vector<uint32_t> t_caps;
                    std::vector<size_t> t_dest;
                    uint64_t t_sum = 0ULL;
                    while (fpos < failed_w.size()) {
                        const uint32_t fw = failed_w[fpos];
                        const uint32_t s = b_slots[fw];
                        const uint32_t c = CalcInlineSubCap(h_rows[s], SubCapMode::kTight);
                        if (c > max_sub_cap_total) {
                            inline_ok = false;
                            break;
                        }
                        if (!t_slots.empty() && t_sum + c > max_sub_cap_total) break;
                        t_slots.push_back(s);
                        t_caps.push_back(c);
                        t_dest.push_back(start_pos + fw);
                        t_sum += c;
                        ++fpos;
                    }
                    if (!inline_ok || t_slots.empty()) {
                        inline_ok = false;
                        break;
                    }
                    std::vector<uint64_t> t_dists;
                    std::vector<uint32_t> t_failed;
                    rc = RunInlineDistinctBatch(t_slots, t_caps, t_sum, t_dists, t_failed);
                    if (rc < 0) return -1;
                    if (!t_failed.empty()) {
                        inline_ok = false;
                        break;
                    }
                    for (size_t j = 0; j < t_slots.size(); ++j) {
                        win_dists[t_dest[j]] = t_dists[j];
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
        uint32_t *h_in_top = reinterpret_cast<uint32_t *>(sc.h_meta() + off_slot_map);
        uint32_t *h_fb_slots = reinterpret_cast<uint32_t *>(sc.h_meta() + off_fb_slots);
        uint32_t *h_fb_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + off_fb_retry);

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
    // Exact iterative upper-bound LLC-resident batching using rows[g] >= distinct[g]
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

        auto refresh_dcut = [&]() {
            if (computed.size() >= take) {
                std::nth_element(computed.begin(), computed.begin() + (take - 1u), computed.end(),
                                 cmp_comp);
                d_cut = computed[take - 1u].distinct;
            }
        };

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

            std::vector<uint32_t> batch_slots;
            std::vector<uint32_t> batch_caps;
            batch_slots.reserve(target_B);
            batch_caps.reserve(target_B);
            uint64_t batch_cap_sum = 0ULL;
            uint32_t idx = next_idx;
            while (idx < num_active && batch_slots.size() < target_B) {
                const uint32_t s = active[idx];
                const uint64_t r = h_rows[s];
                if (computed.size() >= take && r < d_cut) break;
                const uint32_t c = CalcInlineSubCap(r, SubCapMode::kOptimistic);
                if (c > max_sub_cap_total) break;
                if (!batch_slots.empty() && batch_cap_sum + c > l2_batch_slots) break;
                batch_slots.push_back(s);
                batch_caps.push_back(c);
                batch_cap_sum += c;
                ++idx;
            }
            if (batch_slots.empty()) {
                retry_failed = true;
                break;
            }

            std::vector<uint64_t> batch_dist;
            std::vector<uint32_t> failed_w;
            int rc = RunInlineDistinctBatch(batch_slots, batch_caps, batch_cap_sum, batch_dist,
                                            failed_w);
            if (rc < 0) return -1;

            // Immediately accept all non-overflowing groups from this batch.
            std::vector<uint8_t> is_failed(batch_slots.size(), 0u);
            for (uint32_t fw : failed_w) is_failed[fw] = 1u;
            for (size_t i = 0; i < batch_slots.size(); ++i) {
                if (!is_failed[i]) {
                    computed.push_back({batch_slots[i], batch_dist[i]});
                }
            }
            refresh_dcut();

            // Retry ONLY overflowing groups whose upper bound rows[s] >= d_cut with kTight.
            if (!failed_w.empty()) {
                std::vector<uint32_t> need_retry_slots;
                need_retry_slots.reserve(failed_w.size());
                for (uint32_t fw : failed_w) {
                    const uint32_t s = batch_slots[fw];
                    if (computed.size() >= take && h_rows[s] < d_cut) continue;
                    need_retry_slots.push_back(s);
                }

                size_t rpos = 0u;
                while (rpos < need_retry_slots.size() && !retry_failed) {
                    std::vector<uint32_t> t_slots;
                    std::vector<uint32_t> t_caps;
                    uint64_t t_sum = 0ULL;
                    while (rpos < need_retry_slots.size()) {
                        const uint32_t s = need_retry_slots[rpos];
                        if (computed.size() >= take && h_rows[s] < d_cut) {
                            ++rpos;
                            continue;
                        }
                        const uint32_t c = CalcInlineSubCap(h_rows[s], SubCapMode::kTight);
                        if (c > max_sub_cap_total) {
                            retry_failed = true;
                            break;
                        }
                        if (!t_slots.empty() && t_sum + c > max_sub_cap_total) break;
                        t_slots.push_back(s);
                        t_caps.push_back(c);
                        t_sum += c;
                        ++rpos;
                    }
                    if (retry_failed) break;
                    if (t_slots.empty()) continue;

                    std::vector<uint64_t> t_dists;
                    std::vector<uint32_t> t_failed;
                    rc = RunInlineDistinctBatch(t_slots, t_caps, t_sum, t_dists, t_failed);
                    if (rc < 0) return -1;
                    if (!t_failed.empty()) {
                        retry_failed = true;
                        break;
                    }
                    for (size_t j = 0; j < t_slots.size(); ++j) {
                        computed.push_back({t_slots[j], t_dists[j]});
                    }
                    refresh_dcut();
                }
            }
            if (retry_failed) break;

            next_idx += static_cast<uint32_t>(batch_slots.size());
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

    // General fallback for Case B (unresolved after kMaxRounds or sub-table retry)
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
    uint64_t *h_dist = reinterpret_cast<uint64_t *>(sc.h_meta() + off_dist);
    uint32_t *h_fb_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + off_fb_retry);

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

    uint32_t *h_slots = reinterpret_cast<uint32_t *>(sc.h_meta());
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
    std::shared_ptr<GpuVarcharHashIndex> vn_hidx_keep;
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

    // - <= 2M surviving rows: direct insert into Spin-Free HeavyTable.
    // - 2M..30M surviving rows: single-level 8 MiB Blocked 64-bit Bloom + HeavyTable.
    // - >= 30M surviving rows: Exact 2-Level Hash-Partitioned Pure-LDS Deduplication (256 -> 4096)
    //   into dynamically-sized HeavyTable, with automatic Cascaded Bloom fallback if VRAM is tight.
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
    constexpr uint32_t kMetaWords = 72u; // [0..63]=hist, [64]=cand_cnt, [65]=ones_cnt, [66]=retry, [67]=surv_cnt, [68]=l1_ones_cnt
    const size_t bloom_bytes = use_bloom ? (size_t(bloom_u64s) * sizeof(uint64_t)) : 0u;
    const size_t htable_bytes = size_t(hcap) * sizeof(ResPairSlot);
    const uint64_t surv_alloc_len =
        (use_vnative_filter && vnative_sparse) ? static_cast<uint64_t>(vnative_sparse_cap) : dom_len;
    const size_t surv_bytes = use_cascade ? (size_t(surv_alloc_len) * sizeof(uint32_t)) : 0u;
    const size_t l1_ones_bytes = use_cascade ? (size_t(window) * sizeof(ResPairAggRow)) : 0u;
    const size_t cascade_need = vn_filter_bytes + Align256(bloom_bytes) + Align256(htable_bytes) +
                                Align256(surv_bytes) + Align256(l1_ones_bytes) +
                                Align256(size_t(kPairMaxCands) * sizeof(ResPairAggRow)) + 8192u;

    const uint32_t part_blks = std::min<uint32_t>(std::max<uint32_t>(GetGpuCuCount(), 1u), 1024u);
    const size_t bufA_bytes = use_cascade ? Align256(size_t(surv_alloc_len) * sizeof(uint64_t)) : 0u;
    const size_t min_part_htable_bytes = Align256(size_t(1u << 22) * sizeof(ResPairSlot));
    const size_t bufB_bytes = use_cascade ? std::max<size_t>(bufA_bytes, min_part_htable_bytes) : 0u;
    const size_t part_need =
        vn_filter_bytes + bufA_bytes + bufB_bytes +
        Align256(size_t(part_blks) * kPairPartCoarse * sizeof(uint32_t)) * 2u +
        Align256(size_t(kPairPartCoarse + 1u) * sizeof(uint32_t)) +
        Align256(size_t(kPairPartTotalSub) * sizeof(uint32_t)) * 2u +
        Align256(size_t(window) * sizeof(uint32_t)) +
        Align256(size_t(kPairMaxCands) * sizeof(ResPairAggRow)) +
        Align256(size_t(kMetaWords) * sizeof(uint32_t)) + 8192u;

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 0u);
    if (!sc) return 1;

    bool use_partition = false;
    if (use_cascade) {
        size_t free_b = 0, total_b = 0;
        bool vram_ok = true;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
            if (part_need > sc.d_cap() && (part_need + (256ULL << 20)) > free_b) {
                vram_ok = false;
            }
        }
        if (vram_ok && sc.Ensure(part_need)) {
            use_partition = true;
        }
    }
    if (!use_partition) {
        if (!sc.Ensure(cascade_need)) return 1;
    }
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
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
            vn_hidx_keep = Store().GetLazyHashIndex(ef);
            const uint16_t *d_vn_dict_len =
                (vn_hidx_keep && (vn_hidx_keep->flags & kVarcharHashFlagLen) &&
                 vn_hidx_keep->d_dict_entry_len)
                    ? vn_hidx_keep->d_dict_entry_len
                    : nullptr;
            if (vnative_sparse) {
                if (hipMemsetAsync(d_vn_cnt, 0, 2u * sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                PairVNativeCompactNonEmptyKernel<<<vblks, 256, 0, stream>>>(
                    vview, d_vn_tiles, static_cast<uint32_t>(vnative_tiles.size()), d_vn_dict_len,
                    d_vn_rids, vnative_sparse_cap, d_vn_cnt, d_vn_cnt + 1);
                uint32_t *h_vc = reinterpret_cast<uint32_t *>(sc.h_meta());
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
                    vview, d_vn_tiles, static_cast<uint32_t>(vnative_tiles.size()), d_vn_dict_len,
                    d_vn_rlen);
                if (hipGetLastError() != hipSuccess) return -1;
                d_rlen = d_vn_rlen;
            }
        }
    }

    uint64_t *d_bloom_b = nullptr;
    ResPairSlot *d_htable = nullptr;
    uint32_t *d_surv_rids = nullptr;
    ResPairAggRow *d_l1_ones = nullptr;
    uint32_t *d_part_ones_rids = nullptr;
    ResPairAggRow *d_cands = nullptr;
    uint32_t *d_meta = nullptr;

    uint64_t *d_bufA = nullptr;
    uint64_t *d_bufB = nullptr;
    uint32_t *d_blk_cnt = nullptr;
    uint32_t *d_blk_off = nullptr;
    uint32_t *d_part_off = nullptr;
    uint32_t *d_sub_off = nullptr;
    uint32_t *d_sub_cnt = nullptr;

    if (use_partition) {
        d_bufA = ba.Alloc<uint64_t>(surv_alloc_len);
        d_bufB = ba.Alloc<uint64_t>(bufB_bytes / sizeof(uint64_t));
        d_blk_cnt = ba.Alloc<uint32_t>(size_t(part_blks) * kPairPartCoarse);
        d_blk_off = ba.Alloc<uint32_t>(size_t(part_blks) * kPairPartCoarse);
        d_part_off = ba.Alloc<uint32_t>(kPairPartCoarse + 1u);
        d_sub_off = ba.Alloc<uint32_t>(kPairPartTotalSub);
        d_sub_cnt = ba.Alloc<uint32_t>(kPairPartTotalSub);
        d_part_ones_rids = ba.Alloc<uint32_t>(window);
        d_cands = ba.Alloc<ResPairAggRow>(kPairMaxCands);
        d_meta = ba.Alloc<uint32_t>(kMetaWords);
        if (!d_bufA || !d_bufB || !d_blk_cnt || !d_blk_off || !d_part_off || !d_sub_off ||
            !d_sub_cnt || !d_part_ones_rids || !d_cands || !d_meta)
            return -1;
        // Reuse dead buffers across non-overlapping stages:
        //   d_bufA is dead after Pass 2 -> aliases d_surv_rids in Pass 3 / Stage 4.
        //   d_bufB is dead after Pass 3 -> aliases d_htable in Stage 4.
        d_surv_rids = reinterpret_cast<uint32_t *>(d_bufA);
        d_htable = reinterpret_cast<ResPairSlot *>(d_bufB);
    } else {
        d_bloom_b = use_bloom ? ba.Alloc<uint64_t>(bloom_u64s) : nullptr;
        d_htable = ba.Alloc<ResPairSlot>(hcap);
        d_surv_rids = use_cascade ? ba.Alloc<uint32_t>(surv_alloc_len) : nullptr;
        d_l1_ones = use_cascade ? ba.Alloc<ResPairAggRow>(window) : nullptr;
        d_cands = ba.Alloc<ResPairAggRow>(kPairMaxCands);
        d_meta = ba.Alloc<uint32_t>(kMetaWords);
        if (!d_htable || !d_cands || !d_meta || (use_bloom && !d_bloom_b) ||
            (use_cascade && (!d_surv_rids || !d_l1_ones)))
            return -1;
    }

    uint32_t *d_hist = d_meta;
    uint32_t *d_cand_cnt = d_meta + 64u;
    uint32_t *d_ones_cnt = d_meta + 65u;
    uint32_t *d_retry = d_meta + 66u;
    uint32_t *d_surv_cnt = d_meta + 67u;
    uint32_t *d_l1_ones_cnt = d_meta + 68u;

    const unsigned dom_blks = PersistentGridBlocks(dom_len, 8u);
    const uint32_t bloom_word_mask = (use_bloom && !use_partition) ? (bloom_u64s - 1u) : 0u;
    uint32_t surv_cnt = 0u;
    uint32_t l1_ones_got = 0u;

    const void *sd = csum ? csum->d_data : nullptr;
    const uint8_t sw = csum ? csum->width : 8u;
    const uint8_t *sv = csum ? csum->d_valid : nullptr;
    const void *ad = cavg ? cavg->d_data : nullptr;
    const uint8_t aw = cavg ? cavg->width : 8u;
    const uint8_t *av = cavg ? cavg->d_valid : nullptr;

    const uint32_t alloc_hcap = hcap;
    if (use_partition) {
        LaunchPairPartHist256(dom_mode, part_blks, stream, c0, c1,
                              d_ne_ids, d_codes, d_rlen, dom_len, d_blk_cnt);
        // Exact exclusive prefix sums -> d_blk_off & d_part_off[257]
        ResPairPartPrefix256Kernel<<<1, 256, 0, stream>>>(d_blk_cnt, part_blks, d_blk_off,
                                                          d_part_off);
        // Pass 1B: Atomic-free scatter into 256 coarse partitions in d_bufA
        LaunchPairPartScatter256(dom_mode, part_blks, stream, c0, c1,
                                 d_ne_ids, d_codes, d_rlen, dom_len, d_blk_off, d_bufA);
        // Pass 2: 256 blocks subdivide into 4096 sub-partitions in d_bufB
        ResPairSubScatter16Kernel<<<kPairPartCoarse, 256, 0, stream>>>(
            d_bufA, d_part_off, d_bufB, d_sub_off, d_sub_cnt);

        // Pass 3: 4096 blocks pure-LDS 2-bit Blocked Bloom + exact fp32 dedup -> d_surv_rids + d_part_ones_rids
        if (hipMemsetAsync(d_surv_cnt, 0, 2u * sizeof(uint32_t), stream) != hipSuccess) return -1;
        ResPairSubPartDedupKernel<<<kPairPartTotalSub, 256, 0, stream>>>(
            d_bufB, d_sub_off, d_sub_cnt, window,
            d_surv_rids, d_surv_cnt, d_part_ones_rids, d_l1_ones_cnt);

        uint32_t *h_pair_cnts = reinterpret_cast<uint32_t *>(sc.h_meta());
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
            ResPairMaterializeOneRidsKernel<<<(l1_ones_got + 255u) / 256u, 256, 0, stream>>>(
                d_part_ones_rids, l1_ones_got,
                c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
                sd, sw, sv, ad, aw, av, d_cands);
            ResPairAggRow *h_ones = reinterpret_cast<ResPairAggRow *>(sc.h_meta());
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_ones, d_cands, size_t(l1_ones_got) * sizeof(ResPairAggRow),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            std::sort(h_ones, h_ones + l1_ones_got, PairRowOrderLess);
            const unsigned take_n = std::min<unsigned>(window, l1_ones_got);
            std::memcpy(out, h_ones, size_t(take_n) * sizeof(ResPairAggRow));
            *written = take_n;
            return 0;
        }

        // Dynamic hash table sizing: next_pow2(max(4096, surv_cnt * 2)), bounded by bufB_bytes.
        uint32_t max_hcap = 1u << 22;
        while ((size_t(max_hcap) << 1) * sizeof(ResPairSlot) <= bufB_bytes &&
               max_hcap < (1u << 24)) {
            max_hcap <<= 1u;
        }
        uint32_t dyn_hcap = 4096u;
        const uint64_t dyn_goal =
            std::min<uint64_t>(uint64_t(surv_cnt) * 2ULL, static_cast<uint64_t>(max_hcap));
        while (dyn_hcap < dyn_goal) dyn_hcap <<= 1u;
        hcap = dyn_hcap;

        const size_t dyn_htable_bytes = size_t(hcap) * sizeof(ResPairSlot);
        if (hipMemsetAsync(d_htable, 0, dyn_htable_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_meta, 0, size_t(kMetaWords) * sizeof(uint32_t), stream) != hipSuccess)
            return -1;

        const unsigned surv_blks = PersistentGridBlocks(surv_cnt, 8u);
        LaunchPairHeavyInsertTyped<false, 1>(DOM_SPARSE_IDS, surv_blks, stream, c0, c1, csum, cavg,
                                             d_surv_rids, nullptr, nullptr, surv_cnt,
                                             nullptr, 0u, d_htable, hcap - 1u, d_retry);
        if (hipGetLastError() != hipSuccess) return -1;
    } else if (use_cascade) {
        uint64_t *d_bloom_a = reinterpret_cast<uint64_t *>(d_htable);
        // Stage 1: L1 Blocked Bloom Mark (32 MiB A + 32 MiB B)
        if (hipMemsetAsync(d_bloom_a, 0, bloom_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_bloom_b, 0, bloom_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_surv_cnt, 0, 2u * sizeof(uint32_t), stream) != hipSuccess)
            return -1;
        LaunchPairBloomMark<1>(dom_mode, dom_blks, stream, c0, c1,
                               d_ne_ids, d_codes, d_rlen, dom_len,
                               d_bloom_a, d_bloom_b, bloom_word_mask);
        // Stage 2A: Compact L1 survivors + capture exact count==1 rows from !in_bloom_b1
        const unsigned compact_blks = PersistentGridBlocks(dom_len, 8u);
        LaunchPairCascadeCompact(dom_mode, compact_blks, stream, c0, c1, csum, cavg,
                                 d_ne_ids, d_codes, d_rlen, dom_len,
                                 d_bloom_b, bloom_word_mask, window,
                                 d_surv_rids, d_surv_cnt, d_l1_ones, d_l1_ones_cnt);
        uint32_t *h_pair_cnts = reinterpret_cast<uint32_t *>(sc.h_meta());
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
            ResPairAggRow *h_ones = reinterpret_cast<ResPairAggRow *>(sc.h_meta());
            if (hipMemcpyAsync(h_ones, d_l1_ones, size_t(l1_ones_got) * sizeof(ResPairAggRow),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            std::sort(h_ones, h_ones + l1_ones_got, PairRowOrderLess);
            const unsigned take_n = std::min<unsigned>(window, l1_ones_got);
            std::memcpy(out, h_ones, size_t(take_n) * sizeof(ResPairAggRow));
            *written = take_n;
            return 0;
        }
        // Stage 2B: L2 Independent Blocked Bloom Mark (k=3 bits) on surv_cnt rows
        const unsigned surv_blks = PersistentGridBlocks(surv_cnt, 8u);
        if (hipMemsetAsync(d_bloom_a, 0, bloom_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_bloom_b, 0, bloom_bytes, stream) != hipSuccess)
            return -1;
        LaunchPairBloomMark<2>(DOM_SPARSE_IDS, surv_blks, stream, c0, c1,
                               d_surv_rids, nullptr, nullptr, surv_cnt,
                               d_bloom_a, d_bloom_b, bloom_word_mask);
        if (hipGetLastError() != hipSuccess) return -1;

        // Stage 3: Zero heavy-hitter table & insert L2 survivors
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

        if (hipMemsetAsync(d_htable, 0, size_t(hcap) * sizeof(ResPairSlot), stream) != hipSuccess ||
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

    unsigned scan_blks = PersistentGridBlocks(hcap, 4u);
    const bool filtered_singletons = (use_bloom || use_partition);
    const uint64_t min_valid_cnt = filtered_singletons ? 2ULL : 1ULL;
    ResPairHistAndSpecCollectKernel<<<scan_blks, 256, 0, stream>>>(
        d_htable, hcap, c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
        sum_use_count, avg_use_count, min_valid_cnt, d_hist, d_cands, d_cand_cnt);

    uint32_t *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_meta, d_meta, size_t(kMetaWords) * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    uint32_t hist_local[64];
    std::memcpy(hist_local, h_meta, sizeof(hist_local));
    uint32_t spec_cnt = h_meta[64];
    uint32_t retry_val = h_meta[66];
    if (retry_val != 0u && use_bloom && !use_cascade && !use_partition && hcap < alloc_hcap) {
        hcap = alloc_hcap;
        if (hipMemsetAsync(d_htable, 0, size_t(hcap) * sizeof(ResPairSlot), stream) != hipSuccess ||
            hipMemsetAsync(d_meta, 0, size_t(kMetaWords) * sizeof(uint32_t), stream) != hipSuccess)
            return -1;
        LaunchPairHeavyInsertTyped<true, 1>(dom_mode, dom_blks, stream, c0, c1, csum, cavg,
                                            d_ne_ids, d_codes, d_rlen, dom_len,
                                            d_bloom_b, bloom_word_mask, d_htable, hcap - 1u,
                                            d_retry);
        scan_blks = PersistentGridBlocks(hcap, 4u);
        ResPairHistAndSpecCollectKernel<<<scan_blks, 256, 0, stream>>>(
            d_htable, hcap, c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
            sum_use_count, avg_use_count, min_valid_cnt, d_hist, d_cands, d_cand_cnt);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_meta, d_meta, size_t(kMetaWords) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        std::memcpy(hist_local, h_meta, sizeof(hist_local));
        spec_cnt = h_meta[64];
        retry_val = h_meta[66];
    }
    if (retry_val != 0u) return 1;

    const int min_bin = filtered_singletons ? 1 : 0;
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

    uint32_t *h_scalar = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t cand_cnt = 0u;

    if (filtered_singletons && total_ge_min < window) {
        // Exact completion when groups_ge2 < window:
        // All count >= 2 groups are already in d_cands[0 .. n_ge2 - 1]; fill remaining with exact count == 1.
        const uint32_t n_ge2 = static_cast<uint32_t>(total_ge_min);
        if (n_ge2 > 0u && spec_cnt != n_ge2) {
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            ResPairCollectKernel<<<scan_blks, 256, 0, stream>>>(
                d_htable, hcap, c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
                sum_use_count, avg_use_count, 2ULL, d_cands, d_cand_cnt);
            if (hipGetLastError() != hipSuccess) return -1;
        }

        const uint32_t need_ones = window - n_ge2;
        uint32_t got_ones = 0u;

        if (use_partition) {
            if (l1_ones_got > 0u) {
                const uint32_t take_p = std::min<uint32_t>(l1_ones_got, need_ones);
                ResPairMaterializeOneRidsKernel<<<(take_p + 255u) / 256u, 256, 0, stream>>>(
                    d_part_ones_rids, take_p,
                    c0.d_data, c0.width, c0.d_valid, c1.d_data, c1.width, c1.d_valid,
                    sd, sw, sv, ad, aw, av, d_cands + n_ge2);
                if (hipGetLastError() != hipSuccess) return -1;
                got_ones += take_p;
            }
        } else {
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
                const unsigned ones_blks =
                    use_cascade
                        ? std::max<unsigned>(1u, std::min<unsigned>((surv_cnt + 255u) / 256u, 32u))
                        : std::max<unsigned>(1u, std::min<unsigned>(dom_blks, 32u));
                if (use_cascade) {
                    LaunchPairCollectCountOne<2>(DOM_SPARSE_IDS, ones_blks, stream, c0, c1, csum,
                                                 cavg, d_surv_rids, nullptr, nullptr, surv_cnt,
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
        cand_cnt = spec_cnt;
    } else if (!filtered_singletons && cutoff_bin == 0) {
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

    // D2H candidates into pinned sc.h_meta() (<= 16384 * 80B = 1.31 MiB <= 8 MiB)
    ResPairAggRow *h_cands = reinterpret_cast<ResPairAggRow *>(sc.h_meta());
    if (hipMemcpyAsync(h_cands, d_cands, size_t(cand_cnt) * sizeof(ResPairAggRow),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    const unsigned take = std::min<unsigned>(window, cand_cnt);
    std::partial_sort(h_cands, h_cands + take, h_cands + cand_cnt, PairRowOrderLess);

    std::memcpy(out, h_cands, size_t(take) * sizeof(ResPairAggRow));
    *written = take;
    return 0;
}

} // namespace tqex_gpu_store_internal

namespace tqex_gpu_store_internal {
namespace {
__global__ void WarmupGroupedDistinctPairNoopKernel() {}
} // namespace
void WarmupGroupedDistinctPairModule(hipStream_t stream) {
    WarmupGroupedDistinctPairNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tqex_gpu_store_internal
