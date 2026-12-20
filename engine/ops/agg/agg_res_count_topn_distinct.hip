// SPDX-License-Identifier: Apache-2.0
// Resident GPU fixed-column COUNT(DISTINCT i64) and Group-By COUNT Top-N fast paths
// with C ABI exports tenzza_agg_res_fixed_count_topn and tenzza_agg_res_distinct_i64.

#include "storage/column_store_internal.hpp"
#include "tenzza_agg_api.h"

namespace tenzza::storage::internal {

// ============================================================================
// 10. Relocated Resident Fixed-Column Fast Paths (Distinct & Count Top-N)
// ============================================================================
namespace {
// ============================================================================
// 5. Resident Exact INT Distinct (general COUNT(DISTINCT int64))
// ============================================================================
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ unsigned CsLaneId() {
    return threadIdx.x & static_cast<unsigned>(warpSize - 1);
}
template <class T>
__device__ __forceinline__ T CsSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up(val, delta);
}
template <class T>
__device__ __forceinline__ T CsSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down(val, delta);
}
template <class T>
__device__ __forceinline__ T CsAtomicLoadRelaxed(const T *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
__device__ __forceinline__ unsigned CsLaneId() { return threadIdx.x & 31u; }
template <class T>
__device__ __forceinline__ T CsSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T CsSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T CsAtomicLoadRelaxed(const T *ptr) {
    cuda::atomic_ref<const T, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_relaxed);
}
#endif

__device__ __forceinline__ unsigned CsBlockReduceSum256(unsigned val) {
    __shared__ unsigned s_wave_sums[8];
    const unsigned tx = threadIdx.x;
    const unsigned ws = static_cast<unsigned>(warpSize);
    const unsigned lane = tx & (ws - 1u);
    const unsigned wid = tx / ws;
    const unsigned nwaves = 256u / ws;
    for (unsigned off = ws >> 1; off > 0u; off >>= 1) {
        val += CsSubgroupShflDown(val, off);
    }
    if (lane == 0u) s_wave_sums[wid] = val;
    __syncthreads();
    unsigned total = 0u;
    if (tx == 0u) {
        for (unsigned w = 0u; w < nwaves; ++w) total += s_wave_sums[w];
    }
    return total;
}

static unsigned CsGpuCuCount() {
    static const unsigned kCached = []() -> unsigned {
        int dev = 0, cus = 0;
        (void)hipGetDevice(&dev);
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
            cus > 0) {
            return static_cast<unsigned>(cus);
        }
#else
        if (hipDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev) == hipSuccess &&
            cus > 0) {
            return static_cast<unsigned>(cus);
        }
#endif
        return 64u;
    }();
    return kCached;
}

static unsigned CsPersistentGridBlocks(uint64_t n, unsigned waves_per_cu = 8u) {
    const uint64_t need = (n + 255ULL) / 256ULL;
    const uint64_t cap = std::max<uint64_t>(
        1ULL, static_cast<uint64_t>(CsGpuCuCount()) * static_cast<uint64_t>(waves_per_cu));
    return static_cast<unsigned>(need < cap ? need : cap);
}

template <class T>
__global__ __launch_bounds__(256) void ResDistinctIntKernel(
    const T *__restrict__ vals, const uint8_t *__restrict__ valid,
    uint64_t n, uint64_t *__restrict__ table, uint32_t mask,
    uint64_t *__restrict__ out_cnt, uint32_t *__restrict__ retry) {
    __shared__ uint32_t s_zero;
    __shared__ uint32_t s_abort;
    const uint32_t tx = threadIdx.x;
    const unsigned lane = CsLaneId();
    if (tx == 0u) {
        s_zero = 0u;
        s_abort = 0u;
    }
    __syncthreads();

    const uint64_t total_chunks = (n + 255ULL) / 256ULL;
    const uint64_t chunks_per_blk =
        (total_chunks + uint64_t(gridDim.x) - 1ULL) / uint64_t(gridDim.x);
    const uint64_t c_start = uint64_t(blockIdx.x) * chunks_per_blk;
    const uint64_t c_end =
        (c_start < total_chunks)
            ? ((c_start + chunks_per_blk < total_chunks) ? (c_start + chunks_per_blk) : total_chunks)
            : c_start;

    uint32_t local_new = 0u;
    uint32_t local_zero = 0u;
    bool has_last = false;
    uint64_t last_v = 0ULL;

    for (uint64_t c = c_start; c < c_end; ++c) {
        if (((c - c_start) & 31ULL) == 0ULL && c > c_start) {
            __syncthreads();
            if (tx == 0u) s_abort = CsAtomicLoadRelaxed(retry);
            __syncthreads();
            if (s_abort != 0u) break;
        }

        const uint64_t i = c * 256ULL + uint64_t(tx);
        const bool is_valid = (i < n) && (!valid || valid[i] != 0u);
        const U64 v = is_valid ? static_cast<U64>(static_cast<int64_t>(vals[i])) : 0ULL;

        // Portable wave32/wave64 adjacent-lane dedup across all active subgroup lanes
        const U64 prev_v = CsSubgroupShflUp(v, 1u);
        const uint32_t prev_ok = CsSubgroupShflUp(is_valid ? 1u : 0u, 1u);

        if (!is_valid) continue;
        const bool dup_lane = (lane > 0u) && (prev_ok != 0u) && (prev_v == v);
        const bool dup_self = has_last && (static_cast<uint64_t>(v) == last_v);
        has_last = true;
        last_v = static_cast<uint64_t>(v);
        if (dup_lane || dup_self) continue;

        if (v == 0ULL) {
            local_zero = 1u;
            continue;
        }

        const uint32_t base = MixU64To32(static_cast<uint64_t>(v));
        bool done = false;
        for (uint32_t p = 0u; p < 256u; ++p) {
            const uint32_t s = (base + p) & mask;
            const uint64_t cur = CsAtomicLoadRelaxed(table + s);
            if (cur == static_cast<uint64_t>(v)) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t old = atomicCAS(reinterpret_cast<U64 *>(table + s), 0ULL, v);
                if (old == 0ULL) {
                    ++local_new;
                    done = true;
                    break;
                }
                if (old == static_cast<uint64_t>(v)) {
                    done = true;
                    break;
                }
            }
        }
        if (!done) {
            atomicExch(retry, 1u);
        }
    }

    if (local_zero != 0u) atomicOr(&s_zero, 1u);
    const unsigned blk_new = CsBlockReduceSum256(local_new);
    if (tx == 0u) {
        if (blk_new > 0u) {
            atomicAdd(reinterpret_cast<U64 *>(out_cnt), static_cast<U64>(blk_new));
        }
        if (s_zero != 0u) {
            atomicCAS(reinterpret_cast<U64 *>(out_cnt + 1), 0ULL, 1ULL);
        }
    }
}

int ResDistinctI64(uint64_t table_hash, uint64_t row_count,
                          uint32_t col_idx, uint64_t *distinct_out) {
    if (!distinct_out || !row_count) return -1;
    auto e = Store().Find({table_hash, row_count, col_idx, 0});
    if (!e) return 1;
    if (e->layout == TENZZA_COL_FIXED_COMP && e->fixed_comp) {
        return FixedCompDistinctI64(e, distinct_out);
    }
    if (e->layout != TENZZA_COL_FIXED || !e->fixed) return 1;
    auto &c = *e->fixed;

    const uint32_t max_init_cap =
        (c.width == 1) ? 4096u : ((c.width == 2) ? (1u << 17) : (1u << 25));
    uint32_t cap = 4096u;
    while (static_cast<uint64_t>(cap) < row_count * 2ULL && cap < max_init_cap) cap <<= 1u;

    const size_t init_need = Align256(size_t(cap) * sizeof(uint64_t)) + 4096u;
    const auto lane = (init_need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
                          ? tenzza::runtime::arena_pool::ExecLane::FAST
                          : tenzza::runtime::arena_pool::ExecLane::HEAVY;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(lane, init_need);
    if (!sc) return 1;
    const uint8_t *d_valid = c.has_null ? c.d_valid : nullptr;
    const unsigned blocks = CsPersistentGridBlocks(row_count, 8u);

    for (int attempt = 0; attempt < 3; ++attempt) {
        const size_t need = Align256(size_t(cap) * sizeof(uint64_t)) + 4096u;
        if (!sc.Ensure(need)) return 1;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint64_t *d_table = ba.Alloc<uint64_t>(cap);
        uint64_t *d_cnt = ba.Alloc<uint64_t>(2);
        uint32_t *d_retry = ba.Alloc<uint32_t>(1);

        hipStream_t stream = sc.stream();
        if (hipMemsetAsync(d_table, 0, size_t(cap) * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_cnt, 0, 2 * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess)
            return -1;

        if (c.width == 8) {
            ResDistinctIntKernel<int64_t><<<blocks, 256, 0, stream>>>(
                static_cast<const int64_t *>(c.d_data), d_valid, row_count,
                d_table, cap - 1u, d_cnt, d_retry);
        } else if (c.width == 4) {
            ResDistinctIntKernel<int32_t><<<blocks, 256, 0, stream>>>(
                static_cast<const int32_t *>(c.d_data), d_valid, row_count,
                d_table, cap - 1u, d_cnt, d_retry);
        } else if (c.width == 2) {
            ResDistinctIntKernel<int16_t><<<blocks, 256, 0, stream>>>(
                static_cast<const int16_t *>(c.d_data), d_valid, row_count,
                d_table, cap - 1u, d_cnt, d_retry);
        } else {
            ResDistinctIntKernel<int8_t><<<blocks, 256, 0, stream>>>(
                static_cast<const int8_t *>(c.d_data), d_valid, row_count,
                d_table, cap - 1u, d_cnt, d_retry);
        }

        uint64_t *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
        uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt, d_cnt, 2 * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        if (*h_retry == 0u) {
            *distinct_out = h_cnt[0] + h_cnt[1];
            return 0;
        }
        if (cap >= (1u << 27)) return 1;
        cap <<= 1u;
    }
    return 1;
}

// ============================================================================
// 8. Resident Fixed Key Group-By COUNT Top-N
// ============================================================================
struct ResFixedCountSlot {
    uint64_t key_enc; // 0 = empty; else key ^ kEmptyMask
    uint64_t count;
};
constexpr uint64_t kFixedEmptyMask = 0x5A5A5A5A5A5A5A5AULL;
constexpr uint32_t kFixedMaxCands = 16384u;

template <class T>
__global__ void ResDenseFixedCountKernel(const T *__restrict__ vals, const uint8_t *__restrict__ valid,
                                         uint64_t n, int64_t min_key, int32_t has_ne, int64_t ne_val,
                                         uint64_t *__restrict__ counts, uint64_t *__restrict__ null_cnt) {
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        if (valid && !valid[i]) {
            if (!has_ne) atomicAdd(reinterpret_cast<U64 *>(null_cnt), 1ULL);
            continue;
        }
        const int64_t v = static_cast<int64_t>(vals[i]);
        if (has_ne && v == ne_val) continue;
        atomicAdd(reinterpret_cast<U64 *>(counts + static_cast<uint32_t>(v - min_key)), 1ULL);
    }
}

template <class T>
__global__ void ResHashFixedCountKernel(const T *__restrict__ vals, const uint8_t *__restrict__ valid,
                                        uint64_t n, int32_t has_ne, int64_t ne_val,
                                        ResFixedCountSlot *__restrict__ table, uint32_t mask,
                                        uint64_t *__restrict__ null_cnt, uint32_t *__restrict__ retry) {
    const uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x;
    if (i >= n) return;
    if (valid && !valid[i]) {
        if (!has_ne) atomicAdd(reinterpret_cast<U64 *>(null_cnt), 1ULL);
        return;
    }
    const int64_t v = static_cast<int64_t>(vals[i]);
    if (has_ne && v == ne_val) return;
    const uint64_t enc = static_cast<uint64_t>(v) ^ kFixedEmptyMask;
    if (enc == 0ULL) {
        // Reserve extra slot at table[mask + 1] for exact key == kFixedEmptyMask!
        atomicAdd(reinterpret_cast<U64 *>(&table[mask + 1u].count), 1ULL);
        return;
    }
    uint32_t base = MixU64To32(static_cast<uint64_t>(v));
    for (uint32_t p = 0; p < 512u; ++p) {
        const uint32_t s = (base + p) & mask;
        uint64_t cur = table[s].key_enc;
        if (cur == enc) {
            atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
            return;
        }
        if (cur == 0ULL) {
            const uint64_t old = atomicCAS(reinterpret_cast<U64 *>(&table[s].key_enc), 0ULL, static_cast<U64>(enc));
            if (old == 0ULL || old == enc) {
                atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                return;
            }
        }
    }
    atomicExch(retry, 1u);
}

__global__ void ResFixedCountHistKernel(const ResFixedCountSlot *__restrict__ table, uint32_t cap,
                                        uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c > 0ULL) {
            const uint32_t bin = 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
            atomicAdd(sh + bin, 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x]) atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
}

constexpr uint32_t kFixedSketchBits = 23u;
constexpr uint32_t kFixedSketchSize = 1u << kFixedSketchBits; // 8,388,608 buckets = 32 MiB (L2-resident!)
constexpr uint32_t kFixedSketchMask = kFixedSketchSize - 1u;

// Pass 1 (heavy-hitter sketch): L2-resident 32 MiB upper-bound frequency sketch with 256-entry SMEM hot-bucket combiner.
template <class T>
__global__ void ResFixedSketchKernel(const T *__restrict__ vals, const uint8_t *__restrict__ valid,
                                     uint64_t n, int32_t has_ne, int64_t ne_val,
                                     uint32_t *__restrict__ sketch, uint32_t sketch_mask,
                                     uint64_t *__restrict__ null_cnt) {
    __shared__ uint32_t s_bkt[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_null[256];
    const uint32_t tx = threadIdx.x;
    s_bkt[tx] = 0xFFFFFFFFu;
    s_cnt[tx] = 0u;
    uint32_t lnull = 0u;
    __syncthreads();

    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + tx; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        if (valid && !valid[i]) {
            if (!has_ne) ++lnull;
            continue;
        }
        const int64_t v = static_cast<int64_t>(vals[i]);
        if (has_ne && v == ne_val) continue;
        const uint32_t b = MixU64To32(static_cast<uint64_t>(v)) & sketch_mask;
        const uint32_t slot = b & 255u;
        uint32_t cur = *static_cast<const volatile uint32_t *>(&s_bkt[slot]);
        if (cur == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_bkt[slot], 0xFFFFFFFFu, b);
            cur = (old == 0xFFFFFFFFu) ? b : old;
        }
        if (cur == b) {
            atomicAdd(&s_cnt[slot], 1u);
        } else {
            atomicAdd(sketch + b, 1u);
        }
    }

    __syncthreads();
    const uint32_t fb = s_bkt[tx];
    if (fb != 0xFFFFFFFFu && s_cnt[tx] > 0u) {
        atomicAdd(sketch + fb, s_cnt[tx]);
    }
    if (valid && !has_ne) {
        s_null[tx] = lnull;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) s_null[tx] += s_null[tx + off];
            __syncthreads();
        }
        if (tx == 0u && s_null[0] > 0u) {
            atomicAdd(reinterpret_cast<U64 *>(null_cnt), static_cast<U64>(s_null[0]));
        }
    }
}

__global__ void ResSketchHistKernel(const uint32_t *__restrict__ sketch, uint32_t sketch_size,
                                    uint32_t *__restrict__ bin_cnt,
                                    uint64_t *__restrict__ bin_rows) {
    __shared__ uint32_t s_cnt[32];
    __shared__ uint64_t s_rows[32];
    const uint32_t tx = threadIdx.x;
    if (tx < 32u) {
        s_cnt[tx] = 0u;
        s_rows[tx] = 0ULL;
    }
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + tx; i < sketch_size; i += gridDim.x * 256u) {
        const uint32_t c = sketch[i];
        if (c > 0u) {
            const uint32_t bin = 31u - static_cast<uint32_t>(__clz(static_cast<int>(c)));
            atomicAdd(s_cnt + bin, 1u);
            atomicAdd(reinterpret_cast<U64 *>(s_rows + bin), static_cast<U64>(c));
        }
    }
    __syncthreads();
    if (tx < 32u && s_cnt[tx] > 0u) {
        atomicAdd(bin_cnt + tx, s_cnt[tx]);
        atomicAdd(reinterpret_cast<U64 *>(bin_rows + tx), static_cast<U64>(s_rows[tx]));
    }
}

// Pass 2 (heavy-hitter exact): L2-filtered exact heavy-hitter hash insert with 256-entry SMEM slot combiner.
template <class T>
__global__ void ResFixedSketchInsertKernel(const T *__restrict__ vals,
                                           const uint8_t *__restrict__ valid,
                                           uint64_t n, int32_t has_ne, int64_t ne_val,
                                           const uint32_t *__restrict__ sketch,
                                           uint32_t sketch_mask, uint32_t thresh,
                                           ResFixedCountSlot *__restrict__ table,
                                           uint32_t table_mask,
                                           uint32_t *__restrict__ retry) {
    __shared__ uint32_t s_slot[256];
    __shared__ uint64_t s_cnt[256];
    const uint32_t tx = threadIdx.x;
    s_slot[tx] = 0xFFFFFFFFu;
    s_cnt[tx] = 0ULL;
    __syncthreads();

    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + tx; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        if (valid && !valid[i]) continue;
        const int64_t v = static_cast<int64_t>(vals[i]);
        if (has_ne && v == ne_val) continue;
        const uint32_t bkt = MixU64To32(static_cast<uint64_t>(v)) & sketch_mask;
        if (sketch[bkt] < thresh) continue;

        const uint64_t enc = static_cast<uint64_t>(v) ^ kFixedEmptyMask;
        if (enc == 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&table[table_mask + 1u].count), static_cast<U64>(1ULL));
            continue;
        }
        // Decorrelate hash table probe base from sketch bucket bits
        const uint32_t base =
            MixU64To32(static_cast<uint64_t>(v) ^ 0x9E3779B97F4A7C15ULL) & table_mask;
        uint32_t slot_idx = 0u;
        bool found = false;
        for (uint32_t p = 0u; p < 512u; ++p) {
            slot_idx = (base + p) & table_mask;
            const uint64_t cur = table[slot_idx].key_enc;
            if (cur == enc) {
                found = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t old = atomicCAS(
                    reinterpret_cast<U64 *>(&table[slot_idx].key_enc),
                    static_cast<U64>(0ULL), static_cast<U64>(enc));
                if (old == 0ULL || old == enc) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            atomicExch(retry, 1u);
            continue;
        }

        const uint32_t sm = slot_idx & 255u;
        uint32_t cur_s = *static_cast<const volatile uint32_t *>(&s_slot[sm]);
        if (cur_s == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_slot[sm], 0xFFFFFFFFu, slot_idx);
            cur_s = (old == 0xFFFFFFFFu) ? slot_idx : old;
        }
        if (cur_s == slot_idx) {
            atomicAdd(reinterpret_cast<U64 *>(&s_cnt[sm]), static_cast<U64>(1ULL));
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&table[slot_idx].count), static_cast<U64>(1ULL));
        }
    }

    __syncthreads();
    const uint32_t fs = s_slot[tx];
    if (fs != 0xFFFFFFFFu && s_cnt[tx] > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(&table[fs].count), static_cast<U64>(s_cnt[tx]));
    }
}

__global__ void ResFixedCountCollectKernel(const ResFixedCountSlot *__restrict__ table, uint32_t cap,
                                           uint64_t min_cnt, FixedCountRow *__restrict__ out,
                                           uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c >= min_cnt && table[i].key_enc != 0ULL) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kFixedMaxCands) {
                out[pos] = {static_cast<int64_t>(table[i].key_enc ^ kFixedEmptyMask), c, 0, 0};
            }
        }
    }
}

int ResFixedCountTopN(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                             int32_t has_filter_ne, int64_t filter_ne_val,
                             unsigned window, FixedCountRow *out, unsigned *written) {
    if (!out || !written || !window || !row_count) return -1;
    *written = 0;
    auto e = Store().Find({table_hash, row_count, col_idx, 0});
    if (!e) return 1;
    if (e->layout == TENZZA_COL_FIXED_COMP && e->fixed_comp) {
        return FixedCompCountTopN(e, has_filter_ne, filter_ne_val, window, out, written);
    }
    if (e->layout != TENZZA_COL_FIXED || !e->fixed) return 1;
    auto &c = *e->fixed;

    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u);
    if (!sc) return -1;
    hipStream_t stream = sc.stream();

    // Fast Path A: int8_t shared-memory 256-bin TileLang histogram for narrow integer keys.
    if (c.width == 1 && !c.has_null &&
        (!has_filter_ne || (filter_ne_val >= -128 && filter_ne_val <= 127))) {
        if (!sc.Ensure(4096u)) return -1;
        stream = sc.stream();
        uint64_t *d_hist = reinterpret_cast<uint64_t *>(sc.d_base());
        uint8_t *dummy_v = sc.d_base() + 2304u;
        if (hipMemsetAsync(d_hist, 0, 256u * sizeof(uint64_t), stream) != hipSuccess) return -1;
        tl_res_dense_count_i8_kernel<<<512, 256, kSmem_tl_res_dense_count_i8, stream>>>(
            d_hist, dummy_v, static_cast<signed char *>(c.d_data),
            static_cast<int>(filter_ne_val), has_filter_ne ? 1 : 0, 0, static_cast<int>(row_count));
        uint64_t *h_hist = reinterpret_cast<uint64_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_hist, d_hist, 256u * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        std::vector<FixedCountRow> rows;
        for (int b = 0; b < 256; ++b) {
            if (h_hist[b] > 0) rows.push_back({static_cast<int64_t>(b - 128), h_hist[b], 0, 0});
        }
        std::sort(rows.begin(), rows.end(), [](const FixedCountRow &a, const FixedCountRow &b) {
            if (a.count != b.count) return a.count > b.count;
            return a.key < b.key;
        });
        const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
        std::memcpy(out, rows.data(), take * sizeof(FixedCountRow));
        *written = take;
        return 0;
    }

    // Fast Path B: Bounded-span direct dense array (<= 262,144 bins, fits in GPU L2!)
    // Use unsigned arithmetic to avoid signed int64_t overflow UB on full-range int64 columns.
    const uint64_t udiff = (c.max_val >= c.min_val)
                               ? (static_cast<uint64_t>(c.max_val) - static_cast<uint64_t>(c.min_val))
                               : UINT64_MAX;
    const uint64_t span = (c.max_val >= c.min_val && udiff < 262144ULL) ? (udiff + 1ULL) : 0ULL;
    if (span > 0 && span <= 262144ULL) {
        const size_t need = Align256(size_t(span) * sizeof(uint64_t)) + 4096u;
        if (!sc.Ensure(need)) return 1;
        stream = sc.stream();
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint64_t *d_cnts = ba.Alloc<uint64_t>(span);
        uint64_t *d_null = ba.Alloc<uint64_t>(1);
        if (hipMemsetAsync(d_cnts, 0, size_t(span) * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_null, 0, sizeof(uint64_t), stream) != hipSuccess)
            return -1;
        if (c.width == 1) {
            ResDenseFixedCountKernel<int8_t><<<512, 256, 0, stream>>>(
                static_cast<const int8_t *>(c.d_data), c.d_valid, row_count, c.min_val,
                has_filter_ne, filter_ne_val, d_cnts, d_null);
        } else if (c.width == 2) {
            ResDenseFixedCountKernel<int16_t><<<512, 256, 0, stream>>>(
                static_cast<const int16_t *>(c.d_data), c.d_valid, row_count, c.min_val,
                has_filter_ne, filter_ne_val, d_cnts, d_null);
        } else if (c.width == 4) {
            ResDenseFixedCountKernel<int32_t><<<512, 256, 0, stream>>>(
                static_cast<const int32_t *>(c.d_data), c.d_valid, row_count, c.min_val,
                has_filter_ne, filter_ne_val, d_cnts, d_null);
        } else {
            ResDenseFixedCountKernel<int64_t><<<512, 256, 0, stream>>>(
                static_cast<const int64_t *>(c.d_data), c.d_valid, row_count, c.min_val,
                has_filter_ne, filter_ne_val, d_cnts, d_null);
        }
        std::vector<uint64_t> h_cnts(span);
        uint64_t h_null = 0;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnts.data(), d_cnts, size_t(span) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(&h_null, d_null, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        std::vector<FixedCountRow> rows;
        for (uint64_t i = 0; i < span; ++i) {
            if (h_cnts[i] > 0) rows.push_back({c.min_val + static_cast<int64_t>(i), h_cnts[i], 0, 0});
        }
        if (h_null > 0) rows.push_back({0, h_null, 1, 0});
        std::sort(rows.begin(), rows.end(), [](const FixedCountRow &a, const FixedCountRow &b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.is_null != b.is_null) return !a.is_null;
            return a.key < b.key;
        });
        const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
        std::memcpy(out, rows.data(), take * sizeof(FixedCountRow));
        *written = take;
        return 0;
    }

    // Fast Path C0: Exact L2-Resident 32 MiB Upper-Bound Frequency Sketch Heavy-Hitter Filter.
    // Since sketch[b(v)] >= f(v) for every key v, any threshold T guarantees 100% exactness (including
    // tie-breaking!) whenever >= window exact groups survive with count >= T and zero probe overflow.
    if (row_count >= 20000000ULL && row_count < (1ULL << 31) && window <= 64u) {
        const size_t sketch_need =
            Align256(size_t(kFixedSketchSize) * sizeof(uint32_t)) +
            Align256(size_t((1u << 21) + 1u) * sizeof(ResFixedCountSlot)) +
            Align256(kFixedMaxCands * sizeof(FixedCountRow)) + 8192u;
        if (sc.Ensure(sketch_need)) {
            stream = sc.stream();
            BumpAlloc sba(sc.d_base(), sc.d_cap());
            uint32_t *d_sketch = sba.Alloc<uint32_t>(kFixedSketchSize);
            ResFixedCountSlot *d_stable = sba.Alloc<ResFixedCountSlot>((1u << 21) + 1u);
            FixedCountRow *d_scands = sba.Alloc<FixedCountRow>(kFixedMaxCands);
            uint32_t *d_bin_cnt = sba.Alloc<uint32_t>(32u);
            uint64_t *d_bin_rows = sba.Alloc<uint64_t>(32u);
            uint32_t *d_shist = sba.Alloc<uint32_t>(64u);
            uint32_t *d_scand_cnt = sba.Alloc<uint32_t>(1u);
            uint64_t *d_snull = sba.Alloc<uint64_t>(1u);
            uint32_t *d_sretry = sba.Alloc<uint32_t>(1u);

            if (hipMemsetAsync(d_sketch, 0, size_t(kFixedSketchSize) * sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_bin_cnt, 0, 32u * sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_bin_rows, 0, 32u * sizeof(uint64_t), stream) != hipSuccess ||
                hipMemsetAsync(d_snull, 0, sizeof(uint64_t), stream) != hipSuccess)
                return -1;

            if (c.width == 4) {
                ResFixedSketchKernel<int32_t><<<1024, 256, 0, stream>>>(
                    static_cast<const int32_t *>(c.d_data), c.d_valid, row_count,
                    has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, d_snull);
            } else if (c.width == 8) {
                ResFixedSketchKernel<int64_t><<<1024, 256, 0, stream>>>(
                    static_cast<const int64_t *>(c.d_data), c.d_valid, row_count,
                    has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, d_snull);
            } else if (c.width == 2) {
                ResFixedSketchKernel<int16_t><<<1024, 256, 0, stream>>>(
                    static_cast<const int16_t *>(c.d_data), c.d_valid, row_count,
                    has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, d_snull);
            } else {
                ResFixedSketchKernel<int8_t><<<1024, 256, 0, stream>>>(
                    static_cast<const int8_t *>(c.d_data), c.d_valid, row_count,
                    has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, d_snull);
            }
            ResSketchHistKernel<<<1024, 256, 0, stream>>>(
                d_sketch, kFixedSketchSize, d_bin_cnt, d_bin_rows);

            uint32_t *h_bin_cnt = reinterpret_cast<uint32_t *>(sc.h_meta());
            uint64_t *h_bin_rows = reinterpret_cast<uint64_t *>(sc.h_meta() + 256u);
            uint64_t *h_snull = reinterpret_cast<uint64_t *>(sc.h_meta() + 512u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_bin_cnt, d_bin_cnt, 32u * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_bin_rows, d_bin_rows, 32u * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_snull, d_snull, sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;

            const uint64_t null_val = *h_snull;
            const uint64_t target_buckets = std::max<uint64_t>(uint64_t(window) * 4ULL, 64ULL);
            const uint64_t min_mega_buckets = std::max<uint64_t>(uint64_t(window) * 2ULL, 24ULL);
            uint64_t cum_buckets = 0ULL;
            uint64_t cum_rows = 0ULL;
            int sketch_T_bit = -1;
            uint64_t sel_buckets = 0ULL;
            for (int b = 31; b >= 2; --b) {
                cum_buckets += h_bin_cnt[b];
                cum_rows += h_bin_rows[b];
                if (cum_rows > 20000000ULL || cum_buckets > 524288ULL) break;
                if (cum_buckets >= target_buckets && cum_rows <= 4000000ULL) {
                    sketch_T_bit = b;
                    sel_buckets = cum_buckets;
                    break;
                }
                if (cum_rows > 4000000ULL && b >= 8 && cum_buckets >= min_mega_buckets) {
                    sketch_T_bit = b;
                    sel_buckets = cum_buckets;
                    break;
                }
            }

            if (sketch_T_bit >= 2) {
                const uint32_t sketch_T = 1u << sketch_T_bit;
                const uint32_t hcap = (sel_buckets <= 65536ULL) ? (1u << 20) : (1u << 21);
                if (hipMemsetAsync(d_stable, 0, size_t(hcap + 1u) * sizeof(ResFixedCountSlot),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_shist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_scand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_sretry, 0, sizeof(uint32_t), stream) != hipSuccess)
                    return -1;

                if (c.width == 4) {
                    ResFixedSketchInsertKernel<int32_t><<<1024, 256, 0, stream>>>(
                        static_cast<const int32_t *>(c.d_data), c.d_valid, row_count,
                        has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, sketch_T,
                        d_stable, hcap - 1u, d_sretry);
                } else if (c.width == 8) {
                    ResFixedSketchInsertKernel<int64_t><<<1024, 256, 0, stream>>>(
                        static_cast<const int64_t *>(c.d_data), c.d_valid, row_count,
                        has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, sketch_T,
                        d_stable, hcap - 1u, d_sretry);
                } else if (c.width == 2) {
                    ResFixedSketchInsertKernel<int16_t><<<1024, 256, 0, stream>>>(
                        static_cast<const int16_t *>(c.d_data), c.d_valid, row_count,
                        has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, sketch_T,
                        d_stable, hcap - 1u, d_sretry);
                } else {
                    ResFixedSketchInsertKernel<int8_t><<<1024, 256, 0, stream>>>(
                        static_cast<const int8_t *>(c.d_data), c.d_valid, row_count,
                        has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, sketch_T,
                        d_stable, hcap - 1u, d_sretry);
                }
                ResFixedCountHistKernel<<<1024, 256, 0, stream>>>(d_stable, hcap, d_shist);

                uint32_t *h_shist = reinterpret_cast<uint32_t *>(sc.h_meta());
                uint32_t *h_sretry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
                uint64_t *h_ssent = reinterpret_cast<uint64_t *>(sc.h_meta() + 576u);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_shist, d_shist, 64u * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_sretry, d_sretry, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_ssent, &d_stable[hcap].count, sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;

                const uint32_t retry_val = *h_sretry;
                const uint64_t sent_val = *h_ssent;
                if (retry_val == 0u) {
                    const uint64_t sketch_T64 = static_cast<uint64_t>(sketch_T);
                    uint64_t valid_ge_T = ((sent_val >= sketch_T64) ? 1ULL : 0ULL) +
                                          ((null_val >= sketch_T64) ? 1ULL : 0ULL);
                    for (int b = 63; b >= sketch_T_bit; --b) {
                        valid_ge_T += h_shist[b];
                    }
                    if (valid_ge_T >= window) {
                        uint64_t cum_g = 0ULL;
                        uint64_t min_thresh = sketch_T64;
                        for (int b = 63; b >= sketch_T_bit; --b) {
                            cum_g += h_shist[b];
                            const uint64_t lo_b = 1ULL << b;
                            const uint64_t extra = ((sent_val >= lo_b) ? 1ULL : 0ULL) +
                                                   ((null_val >= lo_b) ? 1ULL : 0ULL);
                            if (cum_g + extra >= window) {
                                min_thresh = lo_b;
                                break;
                            }
                        }

                        uint32_t cand_cnt = 0u;
                        bool sketch_ok = true;
                        uint32_t *h_cc = reinterpret_cast<uint32_t *>(sc.h_meta() + 640u);
                        ResFixedCountCollectKernel<<<1024, 256, 0, stream>>>(
                            d_stable, hcap, min_thresh, d_scands, d_scand_cnt);
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_cc, d_scand_cnt, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess)
                            return -1;
                        cand_cnt = *h_cc;
                        if (cand_cnt > kFixedMaxCands) {
                            if (hipMemsetAsync(d_scand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
                                return -1;
                            ResFixedCountCollectKernel<<<1024, 256, 0, stream>>>(
                                d_stable, hcap, min_thresh + 1ULL, d_scands, d_scand_cnt);
                            if (hipGetLastError() != hipSuccess ||
                                hipMemcpyAsync(h_cc, d_scand_cnt, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipStreamSynchronize(stream) != hipSuccess)
                                return -1;
                            const uint32_t hi_cnt = *h_cc;
                            const uint64_t extra_hi =
                                ((sent_val >= min_thresh + 1ULL) ? 1ULL : 0ULL) +
                                ((null_val >= min_thresh + 1ULL) ? 1ULL : 0ULL);
                            if (hi_cnt + extra_hi >= window && hi_cnt <= kFixedMaxCands) {
                                cand_cnt = hi_cnt;
                            } else {
                                sketch_ok = false;
                            }
                        }

                        if (sketch_ok) {
                            FixedCountRow *h_cands =
                                reinterpret_cast<FixedCountRow *>(sc.h_meta() + 1024u);
                            if (cand_cnt > 0u) {
                                if (hipMemcpyAsync(h_cands, d_scands,
                                                   size_t(cand_cnt) * sizeof(FixedCountRow),
                                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                    hipStreamSynchronize(stream) != hipSuccess)
                                    return -1;
                            }
                            std::vector<FixedCountRow> rows;
                            rows.reserve(size_t(cand_cnt) + 2u);
                            if (cand_cnt > 0u) {
                                rows.assign(h_cands, h_cands + cand_cnt);
                            }
                            if (sent_val > 0ULL) {
                                rows.push_back({static_cast<int64_t>(kFixedEmptyMask), sent_val, 0, 0});
                            }
                            if (null_val > 0ULL) {
                                rows.push_back({0, null_val, 1, 0});
                            }
                            std::sort(rows.begin(), rows.end(),
                                      [](const FixedCountRow &a, const FixedCountRow &b) {
                                          if (a.count != b.count) return a.count > b.count;
                                          if (a.is_null != b.is_null) return !a.is_null;
                                          return a.key < b.key;
                                      });
                            if (rows.size() >= window && rows[window - 1u].count >= sketch_T64) {
                                std::memcpy(out, rows.data(), size_t(window) * sizeof(FixedCountRow));
                                *written = window;
                                return 0;
                            }
                        }
                    }
                }
            }
        }
    }

    // Fast Path C: High-cardinality open-addressed lock-free GPU hash table fallback.
    uint32_t cap = (row_count >= (1ULL << 25)) ? (1u << 25) : (1u << 23);
    const size_t need = Align256(size_t(cap + 1u) * sizeof(ResFixedCountSlot)) +
                        Align256(kFixedMaxCands * sizeof(FixedCountRow)) + 8192u;
    if (!sc.Ensure(need)) return 1;
    stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    ResFixedCountSlot *d_table = ba.Alloc<ResFixedCountSlot>(cap + 1u);
    FixedCountRow *d_cands = ba.Alloc<FixedCountRow>(kFixedMaxCands);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1);
    uint64_t *d_null = ba.Alloc<uint64_t>(1);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1);

    if (hipMemsetAsync(d_table, 0, size_t(cap + 1u) * sizeof(ResFixedCountSlot), stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_null, 0, sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess)
        return -1;

    const unsigned blks = static_cast<unsigned>((row_count + 255ULL) / 256ULL);
    if (c.width == 4) {
        ResHashFixedCountKernel<int32_t><<<blks, 256, 0, stream>>>(
            static_cast<const int32_t *>(c.d_data), c.d_valid, row_count,
            has_filter_ne, filter_ne_val, d_table, cap - 1u, d_null, d_retry);
    } else if (c.width == 8) {
        ResHashFixedCountKernel<int64_t><<<blks, 256, 0, stream>>>(
            static_cast<const int64_t *>(c.d_data), c.d_valid, row_count,
            has_filter_ne, filter_ne_val, d_table, cap - 1u, d_null, d_retry);
    } else if (c.width == 2) {
        ResHashFixedCountKernel<int16_t><<<blks, 256, 0, stream>>>(
            static_cast<const int16_t *>(c.d_data), c.d_valid, row_count,
            has_filter_ne, filter_ne_val, d_table, cap - 1u, d_null, d_retry);
    } else {
        ResHashFixedCountKernel<int8_t><<<blks, 256, 0, stream>>>(
            static_cast<const int8_t *>(c.d_data), c.d_valid, row_count,
            has_filter_ne, filter_ne_val, d_table, cap - 1u, d_null, d_retry);
    }

    ResFixedCountHistKernel<<<1024, 256, 0, stream>>>(d_table, cap, d_hist);
    uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
    uint64_t *h_null = reinterpret_cast<uint64_t *>(sc.h_meta() + 576u);
    uint64_t *h_sent = reinterpret_cast<uint64_t *>(sc.h_meta() + 640u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_null, d_null, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_sent, &d_table[cap].count, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (*h_retry) return 1;

    uint64_t total_groups = 0, min_thresh = 1ULL;
    for (int b = 63; b >= 0; --b) {
        total_groups += h_hist[b];
        if (total_groups >= window) {
            min_thresh = (b == 0) ? 1ULL : (1ULL << b);
            break;
        }
    }

    uint32_t cand_cnt = 0;
    auto *h_cnt_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 704u);
    if (total_groups > 0) {
        ResFixedCountCollectKernel<<<1024, 256, 0, stream>>>(
            d_table, cap, min_thresh, d_cands, d_cand_cnt);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt_pin, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        cand_cnt = *h_cnt_pin;
        if (cand_cnt > kFixedMaxCands) {
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            ResFixedCountCollectKernel<<<1024, 256, 0, stream>>>(
                d_table, cap, min_thresh + 1ULL, d_cands, d_cand_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_cnt_pin, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            const uint32_t hi_cnt = *h_cnt_pin;
            if (hi_cnt >= window && hi_cnt <= kFixedMaxCands) cand_cnt = hi_cnt;
            else return 1;
        }
    }

    std::vector<FixedCountRow> rows(cand_cnt);
    if (cand_cnt > 0) {
        const size_t cbytes = static_cast<size_t>(cand_cnt) * sizeof(FixedCountRow);
        if (sc.h_meta_cap() >= 1024u + cbytes) {
            uint8_t *pin_dst = sc.h_meta() + 1024u;
            if (hipMemcpyAsync(pin_dst, d_cands, cbytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            std::memcpy(rows.data(), pin_dst, cbytes);
        } else if (hipMemcpyAsync(rows.data(), d_cands, cbytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                   hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
    }
    if (*h_sent > 0) rows.push_back({static_cast<int64_t>(kFixedEmptyMask), *h_sent, 0, 0});
    if (*h_null > 0) rows.push_back({0, *h_null, 1, 0});

    std::sort(rows.begin(), rows.end(), [](const FixedCountRow &a, const FixedCountRow &b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.is_null != b.is_null) return !a.is_null;
        return a.key < b.key;
    });
    const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
    std::memcpy(out, rows.data(), take * sizeof(FixedCountRow));
    *written = take;
    return 0;
}

} // namespace

} // namespace tenzza::storage::internal

extern "C" int32_t tenzza_agg_res_fixed_count_topn(
    uint64_t table_hash, uint64_t row_count,
    uint32_t col_idx, int32_t has_filter_ne, int64_t filter_ne_val,
    uint32_t window, TenzzaFixedCountRow *out, uint32_t *written) {
    return tenzza::storage::internal::ResFixedCountTopN(
        table_hash, row_count, col_idx, has_filter_ne, filter_ne_val, window, out, written);
}

extern "C" int32_t tenzza_agg_res_distinct_i64(
    uint64_t table_hash, uint64_t row_count,
    uint32_t col_idx, uint64_t *distinct_out) {
    return tenzza::storage::internal::ResDistinctI64(table_hash, row_count, col_idx, distinct_out);
}
