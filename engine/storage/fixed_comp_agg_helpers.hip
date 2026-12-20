// SPDX-License-Identifier: Apache-2.0
// Tier A direct compressed fixed-width COUNT(DISTINCT int64) and GROUP BY COUNT(*) Top-N
// helpers (FixedCompDistinctI64 / FixedCompCountTopN).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/fixed_comp_internal.hpp"

namespace tenzza::storage::internal {
namespace {
using namespace fixed_comp_detail;

constexpr uint32_t kFixedCompMaxCands = 16384u;
constexpr uint64_t kFixedCompEmptyMask = 0x5A5A5A5A5A5A5A5AULL;
constexpr uint32_t kFixedCompSketchBits = 23u;
constexpr uint32_t kFixedCompSketchSize = 1u << kFixedCompSketchBits; // 32 MiB L2-resident sketch
constexpr uint32_t kFixedCompSketchMask = kFixedCompSketchSize - 1u;

#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ unsigned FcLaneId() {
    return threadIdx.x & static_cast<unsigned>(warpSize - 1);
}
template <class T>
__device__ __forceinline__ T FcSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up(val, delta);
}
template <class T>
__device__ __forceinline__ T FcSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down(val, delta);
}
template <class T>
__device__ __forceinline__ T FcAtomicLoadRelaxed(const T *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
__device__ __forceinline__ unsigned FcLaneId() { return threadIdx.x & 31u; }
template <class T>
__device__ __forceinline__ T FcSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T FcSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T FcAtomicLoadRelaxed(const T *ptr) {
    cuda::atomic_ref<const T, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_relaxed);
}
#endif

__device__ __forceinline__ unsigned FcBlockReduceSum256(unsigned val) {
    __shared__ unsigned s_wave_sums[8];
    const unsigned tx = threadIdx.x;
    const unsigned ws = static_cast<unsigned>(warpSize);
    const unsigned lane = tx & (ws - 1u);
    const unsigned wid = tx / ws;
    const unsigned nwaves = 256u / ws;
    for (unsigned off = ws >> 1; off > 0u; off >>= 1) {
        val += FcSubgroupShflDown(val, off);
    }
    if (lane == 0u) s_wave_sums[wid] = val;
    __syncthreads();
    unsigned total = 0u;
    if (tx == 0u) {
        for (unsigned w = 0u; w < nwaves; ++w) total += s_wave_sums[w];
    }
    return total;
}

__device__ __forceinline__ uint32_t CountValidRangeDev(const FixedCompSegDesc &seg,
                                                       const uint64_t *__restrict__ d_valid_bits,
                                                       uint32_t start_row, uint32_t count) {
    if (count == 0u || seg.valid_kind == TENZZA_VALID_ALL_NULL) return 0u;
    if (seg.valid_kind == TENZZA_VALID_ALL_VALID) return count;
    const uint64_t *words = d_valid_bits + (seg.valid_off >> 3);
    const uint32_t end_row = start_row + count;
    const uint32_t w0 = start_row >> 6;
    const uint32_t w1 = (end_row - 1u) >> 6;
    const uint32_t b0 = start_row & 63u;
    const uint32_t b1 = (end_row - 1u) & 63u;
    const uint64_t mask0 = (~0ULL) << b0;
    const uint64_t mask1 = (b1 == 63u) ? (~0ULL) : ((1ULL << (b1 + 1u)) - 1ULL);
    if (w0 == w1) {
        return static_cast<uint32_t>(__popcll(words[w0] & mask0 & mask1));
    }
    uint32_t total = static_cast<uint32_t>(__popcll(words[w0] & mask0));
    for (uint32_t w = w0 + 1u; w < w1; ++w) {
        total += static_cast<uint32_t>(__popcll(words[w]));
    }
    total += static_cast<uint32_t>(__popcll(words[w1] & mask1));
    return total;
}

__device__ __forceinline__ bool HasAnyValidInRangeDev(const FixedCompSegDesc &seg,
                                                      const uint64_t *__restrict__ d_valid_bits,
                                                      uint32_t start_row, uint32_t count) {
    if (count == 0u || seg.valid_kind == TENZZA_VALID_ALL_NULL) return false;
    if (seg.valid_kind == TENZZA_VALID_ALL_VALID) return true;
    const uint64_t *words = d_valid_bits + (seg.valid_off >> 3);
    const uint32_t end_row = start_row + count;
    const uint32_t w0 = start_row >> 6;
    const uint32_t w1 = (end_row - 1u) >> 6;
    const uint32_t b0 = start_row & 63u;
    const uint32_t b1 = (end_row - 1u) & 63u;
    const uint64_t mask0 = (~0ULL) << b0;
    const uint64_t mask1 = (b1 == 63u) ? (~0ULL) : ((1ULL << (b1 + 1u)) - 1ULL);
    if (w0 == w1) {
        return (words[w0] & mask0 & mask1) != 0ULL;
    }
    if ((words[w0] & mask0) != 0ULL) return true;
    for (uint32_t w = w0 + 1u; w < w1; ++w) {
        if (words[w] != 0ULL) return true;
    }
    return (words[w1] & mask1) != 0ULL;
}

// Finds run index k in [0, entry_count - 1] such that prefix[k] <= local_row < prefix[k + 1].

struct ReduceWorkItem {
    uint32_t seg_idx;
    uint32_t start; // RLE entry start, BP group start, or row start
    uint32_t end;   // RLE entry end, BP group end, or row end
};
// ============================================================================
// 5. Tier A Direct Compressed COUNT(DISTINCT int64) (FixedCompDistinctI64)
// ============================================================================

__device__ __forceinline__ void DistinctInsertHashDev(uint64_t uv,
                                                      uint64_t *__restrict__ d_table,
                                                      uint32_t mask,
                                                      uint32_t &local_new,
                                                      uint32_t &local_zero,
                                                      uint32_t *__restrict__ d_retry) {
    if (uv == 0ULL) {
        local_zero = 1u;
        return;
    }
    const uint32_t base = MixU64To32(uv);
    for (uint32_t p = 0u; p < 512u; ++p) {
        const uint32_t s = (base + p) & mask;
        const uint64_t cur = FcAtomicLoadRelaxed(d_table + s);
        if (cur == uv) return;
        if (cur == 0ULL) {
            const uint64_t prev = static_cast<uint64_t>(
                atomicCAS(reinterpret_cast<U64 *>(d_table + s), static_cast<U64>(0ULL),
                          static_cast<U64>(uv)));
            if (prev == 0ULL) {
                ++local_new;
                return;
            }
            if (prev == uv) return;
        }
    }
    atomicOr(d_retry, 1u);
}

__device__ __forceinline__ void DistinctMarkBitDev(int64_t v, int64_t min_val,
                                                   uint32_t *__restrict__ d_bits) {
    const uint32_t idx =
        static_cast<uint32_t>(static_cast<uint64_t>(v) - static_cast<uint64_t>(min_val));
    const uint32_t w = idx >> 5;
    const uint32_t b = 1u << (idx & 31u);
    if ((FcAtomicLoadRelaxed(d_bits + w) & b) == 0u) {
        atomicOr(d_bits + w, b);
    }
}

template <bool UseBitset>
__launch_bounds__(256)
__global__ void FixedCompDistinctRleKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                           const uint8_t *__restrict__ d_payload,
                                           const uint64_t *__restrict__ d_valid_bits,
                                           const uint32_t *__restrict__ d_rle_prefix,
                                           const ReduceWorkItem *__restrict__ items,
                                           uint32_t num_items,
                                           int64_t min_val, uint32_t *__restrict__ d_bits,
                                           uint64_t *__restrict__ d_table, uint32_t mask,
                                           uint64_t *__restrict__ d_cnt,
                                           uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_zero;
    __shared__ uint32_t s_abort;
    const uint32_t tx = threadIdx.x;
    const unsigned lane = FcLaneId();
    if (tx == 0u) {
        s_zero = 0u;
        s_abort = 0u;
    }
    __syncthreads();

    uint32_t local_new = 0u;
    uint32_t local_zero = 0u;
    bool has_last = false;
    uint64_t last_uv = 0ULL;

    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        if constexpr (!UseBitset) {
            if (wi != blockIdx.x) {
                __syncthreads();
                if (tx == 0u) s_abort = FcAtomicLoadRelaxed(d_retry);
                __syncthreads();
                if (s_abort != 0u) break;
            }
        }
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool nonnull = (seg.seg_has_null == 0u && seg.valid_kind == TENZZA_VALID_ALL_VALID);

        for (uint32_t k_base = it.start; k_base < it.end; k_base += 256u) {
            const uint32_t k = k_base + tx;
            bool ok = (k < it.end);
            int64_t v = 0LL;
            if (ok) {
                const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u));
                if (rl == 0u || (!nonnull && !HasAnyValidInRangeDev(seg, d_valid_bits, prefix[k], rl))) {
                    ok = false;
                } else {
                    v = ExtendFixedRaw(
                        ReadAlignedRawU(vals_ptr + static_cast<size_t>(k) * w, w), w, sgn);
                }
            }
            const U64 uv = ok ? static_cast<U64>(v) : 0ULL;
            const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
            const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
            if (!ok) continue;
            const bool dup_lane = (lane > 0u) && (prev_ok != 0u) && (prev_uv == uv);
            const bool dup_self = has_last && (static_cast<uint64_t>(uv) == last_uv);
            has_last = true;
            last_uv = static_cast<uint64_t>(uv);
            if (dup_lane || dup_self) continue;

            if constexpr (UseBitset) {
                DistinctMarkBitDev(v, min_val, d_bits);
            } else {
                DistinctInsertHashDev(static_cast<uint64_t>(uv), d_table, mask, local_new,
                                      local_zero, d_retry);
            }
        }
    }

    if constexpr (!UseBitset) {
        if (local_zero != 0u) atomicOr(&s_zero, 1u);
        const unsigned blk_new = FcBlockReduceSum256(local_new);
        if (tx == 0u) {
            if (blk_new > 0u) {
                atomicAdd(reinterpret_cast<U64 *>(d_cnt), static_cast<U64>(blk_new));
            }
            if (s_zero != 0u) {
                atomicCAS(reinterpret_cast<U64 *>(d_cnt + 1), static_cast<U64>(0ULL),
                          static_cast<U64>(1ULL));
            }
        }
    }
}

template <bool UseBitset>
__launch_bounds__(256)
__global__ void FixedCompDistinctBpKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                          const uint8_t *__restrict__ d_payload,
                                          const uint64_t *__restrict__ d_valid_bits,
                                          const uint32_t *__restrict__ d_bp_segs,
                                          const uint32_t *__restrict__ d_bp_prefix,
                                          uint32_t num_bp_segs, uint32_t total_groups,
                                          int64_t min_val, uint32_t *__restrict__ d_bits,
                                          uint64_t *__restrict__ d_table, uint32_t mask,
                                          uint64_t *__restrict__ d_cnt,
                                          uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_bp[512];
    __shared__ uint64_t s_scan[256];
    __shared__ uint32_t s_zero;
    __shared__ uint32_t s_abort;
    const uint32_t tx = threadIdx.x;
    const unsigned lane = FcLaneId();
    if (tx == 0u) {
        s_zero = 0u;
        s_abort = 0u;
    }
    __syncthreads();

    uint32_t local_new = 0u;
    uint32_t local_zero = 0u;
    bool has_last = false;
    int64_t last_v = 0LL;

    auto emit = [&](int64_t v) {
        if (has_last && v == last_v) return;
        has_last = true;
        last_v = v;
        if constexpr (UseBitset) {
            DistinctMarkBitDev(v, min_val, d_bits);
        } else {
            DistinctInsertHashDev(static_cast<uint64_t>(v), d_table, mask, local_new, local_zero,
                                  d_retry);
        }
    };

    for (uint32_t gid = blockIdx.x; gid < total_groups; gid += gridDim.x) {
        if constexpr (!UseBitset) {
            if (gid != blockIdx.x) {
                if (tx == 0u) s_abort = FcAtomicLoadRelaxed(d_retry);
                __syncthreads();
                if (s_abort != 0u) break;
            }
        }
        uint32_t lo = 0u, hi = num_bp_segs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_bp_prefix[mid] <= gid) lo = mid;
            else hi = mid;
        }
        const FixedCompSegDesc seg = d_segs[d_bp_segs[lo]];
        const uint32_t g = gid - d_bp_prefix[lo];
        const uint32_t g_row0 = g * kBpGroupSize;
        const uint32_t g_rows =
            (g_row0 + kBpGroupSize < seg.row_count) ? kBpGroupSize : (seg.row_count - g_row0);
        const uint8_t *seg_base = d_payload + seg.payload_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TENZZA_VALID_BITMASK);

        const BpGroupHeader gh = DecodeBpGroupHeaderDev(seg_base, seg, g);
        if (gh.mode == TENZZA_BP_CONSTANT) {
            if (tx == 0u) {
                if (!has_valid || HasAnyValidInRangeDev(seg, d_valid_bits, g_row0, g_rows)) {
                    emit(ExtendFixedRaw(gh.const_raw, w, sgn));
                }
            }
        } else if (gh.mode == TENZZA_BP_CONSTANT_DELTA) {
            for (uint32_t i_base = 0u; i_base < g_rows; i_base += 256u) {
                const uint32_t i = i_base + tx;
                const bool ok = (i < g_rows) &&
                                (!has_valid || SegRowValidDev(seg, d_valid_bits, g_row0 + i));
                const int64_t v = ok ? ExtendFixedRaw(
                                           gh.const_raw * static_cast<uint64_t>(i) + gh.frame_raw,
                                           w, sgn)
                                     : 0LL;
                const U64 uv = static_cast<U64>(v);
                const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
                const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
                if (ok && !((lane > 0u) && (prev_ok != 0u) && (prev_uv == uv))) {
                    emit(v);
                }
            }
        } else if (gh.mode == TENZZA_BP_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                const uint32_t lr = g_row0 + t0 + tx;
                const bool ok = (tx < t_rows) &&
                                (!has_valid || SegRowValidDev(seg, d_valid_bits, lr));
                const int64_t v =
                    ok ? ExtendFixedRaw(ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw) +
                                            gh.frame_raw,
                                        w, sgn)
                       : 0LL;
                const U64 uv = static_cast<U64>(v);
                const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
                const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
                if (ok && !((lane > 0u) && (prev_ok != 0u) && (prev_uv == uv))) {
                    emit(v);
                }
                __syncthreads();
            }
        } else if (gh.mode == TENZZA_BP_DELTA_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            uint64_t carry = gh.delta_raw;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                uint64_t delta_u = 0ULL;
                if (tx < t_rows) {
                    delta_u = ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw) + gh.frame_raw;
                }
                s_scan[tx] = delta_u;
                BlockInclusiveScanU64(s_scan, tx);
                const uint32_t lr = g_row0 + t0 + tx;
                const bool ok = (tx < t_rows) &&
                                (!has_valid || SegRowValidDev(seg, d_valid_bits, lr));
                const int64_t v = ok ? ExtendFixedRaw(carry + s_scan[tx], w, sgn) : 0LL;
                const U64 uv = static_cast<U64>(v);
                const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
                const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
                if (ok && !((lane > 0u) && (prev_ok != 0u) && (prev_uv == uv))) {
                    emit(v);
                }
                carry += s_scan[255u];
                __syncthreads();
            }
        }
        __syncthreads();
    }

    if constexpr (!UseBitset) {
        if (local_zero != 0u) atomicOr(&s_zero, 1u);
        const unsigned blk_new = FcBlockReduceSum256(local_new);
        if (tx == 0u) {
            if (blk_new > 0u) {
                atomicAdd(reinterpret_cast<U64 *>(d_cnt), static_cast<U64>(blk_new));
            }
            if (s_zero != 0u) {
                atomicCAS(reinterpret_cast<U64 *>(d_cnt + 1), static_cast<U64>(0ULL),
                          static_cast<U64>(1ULL));
            }
        }
    }
}

template <bool UseBitset>
__launch_bounds__(256)
__global__ void FixedCompDistinctUncompKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                              const uint8_t *__restrict__ d_payload,
                                              const uint64_t *__restrict__ d_valid_bits,
                                              const ReduceWorkItem *__restrict__ items,
                                              uint32_t num_items,
                                              int64_t min_val, uint32_t *__restrict__ d_bits,
                                              uint64_t *__restrict__ d_table, uint32_t mask,
                                              uint64_t *__restrict__ d_cnt,
                                              uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_zero;
    __shared__ uint32_t s_abort;
    const uint32_t tx = threadIdx.x;
    const unsigned lane = FcLaneId();
    if (tx == 0u) {
        s_zero = 0u;
        s_abort = 0u;
    }
    __syncthreads();

    uint32_t local_new = 0u;
    uint32_t local_zero = 0u;
    bool has_last = false;
    int64_t last_v = 0LL;

    auto emit = [&](int64_t v) {
        if (has_last && v == last_v) return;
        has_last = true;
        last_v = v;
        if constexpr (UseBitset) {
            DistinctMarkBitDev(v, min_val, d_bits);
        } else {
            DistinctInsertHashDev(static_cast<uint64_t>(v), d_table, mask, local_new, local_zero,
                                  d_retry);
        }
    };

    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        if constexpr (!UseBitset) {
            if (wi != blockIdx.x) {
                __syncthreads();
                if (tx == 0u) s_abort = FcAtomicLoadRelaxed(d_retry);
                __syncthreads();
                if (s_abort != 0u) break;
            }
        }
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
            if (tx == 0u) {
                if (HasAnyValidInRangeDev(seg, d_valid_bits, it.start, it.end - it.start)) {
                    emit(seg.const_val);
                }
            }
            continue;
        }
        const uint8_t *base = d_payload + seg.payload_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TENZZA_VALID_BITMASK);
        for (uint32_t lr_base = it.start; lr_base < it.end; lr_base += 256u) {
            const uint32_t lr = lr_base + tx;
            const bool ok =
                (lr < it.end) && (!has_valid || SegRowValidDev(seg, d_valid_bits, lr));
            const int64_t v =
                ok ? ExtendFixedRaw(ReadAlignedRawU(base + static_cast<size_t>(lr) * w, w), w, sgn)
                   : 0LL;
            const U64 uv = static_cast<U64>(v);
            const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
            const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
            if (ok && !((lane > 0u) && (prev_ok != 0u) && (prev_uv == uv))) {
                emit(v);
            }
        }
    }

    if constexpr (!UseBitset) {
        if (local_zero != 0u) atomicOr(&s_zero, 1u);
        const unsigned blk_new = FcBlockReduceSum256(local_new);
        if (tx == 0u) {
            if (blk_new > 0u) {
                atomicAdd(reinterpret_cast<U64 *>(d_cnt), static_cast<U64>(blk_new));
            }
            if (s_zero != 0u) {
                atomicCAS(reinterpret_cast<U64 *>(d_cnt + 1), static_cast<U64>(0ULL),
                          static_cast<U64>(1ULL));
            }
        }
    }
}

__global__ void FixedCompBitsetPopcountKernel(const uint32_t *__restrict__ bits, uint32_t nw,
                                              uint64_t *__restrict__ out_cnt) {
    __shared__ uint64_t s[256];
    uint64_t acc = 0ULL;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < nw; i += gridDim.x * 256u) {
        acc += static_cast<uint64_t>(__popc(bits[i]));
    }
    const uint32_t tx = threadIdx.x;
    s[tx] = acc;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s[tx] += s[tx + off];
        __syncthreads();
    }
    if (tx == 0u && s[0] != 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(out_cnt), static_cast<U64>(s[0]));
    }
}

// L2-Resident 16-Way Radix-Partitioned Distinct Kernels for high-cardinality compressed columns.
// Eliminates DRAM random-access cache misses when the full distinct hash table exceeds GPU L2.
constexpr uint32_t kDistParts = 16u;
constexpr uint32_t kDistPartShift = 28u;
constexpr uint32_t kDistPartBlks = 256u;

__launch_bounds__(256)
__global__ void FixedCompDistinctPartHistRleKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                                   const uint8_t *__restrict__ d_payload,
                                                   const uint64_t *__restrict__ d_valid_bits,
                                                   const uint32_t *__restrict__ d_rle_prefix,
                                                   const ReduceWorkItem *__restrict__ items,
                                                   uint32_t num_items,
                                                   uint32_t *__restrict__ d_blk_hist,
                                                   uint64_t *__restrict__ d_cnt) {
    __shared__ uint32_t s_hist[kDistParts];
    __shared__ uint32_t s_zero;
    const uint32_t tx = threadIdx.x;
    const unsigned lane = FcLaneId();
    if (tx < kDistParts) s_hist[tx] = 0u;
    if (tx == 0u) s_zero = 0u;
    __syncthreads();

    const uint32_t per_blk = (num_items + kDistPartBlks - 1u) / kDistPartBlks;
    const uint32_t wi_lo = blockIdx.x * per_blk;
    const uint32_t wi_hi = (wi_lo + per_blk < num_items) ? (wi_lo + per_blk) : num_items;

    uint32_t local_zero = 0u;
    bool has_last = false;
    uint64_t last_uv = 0ULL;

    for (uint32_t wi = wi_lo; wi < wi_hi; ++wi) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool nonnull = (seg.seg_has_null == 0u && seg.valid_kind == TENZZA_VALID_ALL_VALID);

        for (uint32_t k_base = it.start; k_base < it.end; k_base += 256u) {
            const uint32_t k = k_base + tx;
            bool ok = (k < it.end);
            int64_t v = 0LL;
            if (ok) {
                const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u));
                if (rl == 0u || (!nonnull && !HasAnyValidInRangeDev(seg, d_valid_bits, prefix[k], rl))) {
                    ok = false;
                } else {
                    v = ExtendFixedRaw(
                        ReadAlignedRawU(vals_ptr + static_cast<size_t>(k) * w, w), w, sgn);
                }
            }
            const U64 uv = ok ? static_cast<U64>(v) : 0ULL;
            const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
            const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
            if (!ok) continue;
            const bool dup_lane = (lane > 0u) && (prev_ok != 0u) && (prev_uv == uv);
            const bool dup_self = has_last && (static_cast<uint64_t>(uv) == last_uv);
            has_last = true;
            last_uv = static_cast<uint64_t>(uv);
            if (dup_lane || dup_self) continue;

            if (uv == 0ULL) {
                local_zero = 1u;
            } else {
                const uint32_t p = MixU64To32(static_cast<uint64_t>(uv)) >> kDistPartShift;
                atomicAdd(s_hist + p, 1u);
            }
        }
    }

    if (local_zero != 0u) atomicOr(&s_zero, 1u);
    __syncthreads();
    if (tx < kDistParts) {
        d_blk_hist[tx * kDistPartBlks + blockIdx.x] = s_hist[tx];
    }
    if (tx == 0u && s_zero != 0u) {
        atomicCAS(reinterpret_cast<U64 *>(d_cnt + 1), static_cast<U64>(0ULL),
                  static_cast<U64>(1ULL));
    }
}

__launch_bounds__(256)
__global__ void FixedCompDistinctPartScanKernel(const uint32_t *__restrict__ d_blk_hist,
                                                uint32_t *__restrict__ d_blk_off,
                                                uint32_t *__restrict__ d_part_off) {
    __shared__ uint32_t s[256];
    const uint32_t tx = threadIdx.x;
    uint32_t running = 0u;
    if (tx == 0u) d_part_off[0] = 0u;
    for (uint32_t p = 0u; p < kDistParts; ++p) {
        const uint32_t v = d_blk_hist[p * kDistPartBlks + tx];
        s[tx] = v;
        __syncthreads();
        for (uint32_t off = 1u; off < 256u; off <<= 1u) {
            const uint32_t add = (tx >= off) ? s[tx - off] : 0u;
            __syncthreads();
            s[tx] += add;
            __syncthreads();
        }
        d_blk_off[p * kDistPartBlks + tx] = running + (s[tx] - v);
        running += s[255u];
        if (tx == 0u) d_part_off[p + 1u] = running;
        __syncthreads();
    }
}

__launch_bounds__(256)
__global__ void FixedCompDistinctPartScatterRleKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                                      const uint8_t *__restrict__ d_payload,
                                                      const uint64_t *__restrict__ d_valid_bits,
                                                      const uint32_t *__restrict__ d_rle_prefix,
                                                      const ReduceWorkItem *__restrict__ items,
                                                      uint32_t num_items,
                                                      const uint32_t *__restrict__ d_blk_off,
                                                      uint64_t *__restrict__ d_part_vals) {
    __shared__ uint32_t s_off[kDistParts];
    const uint32_t tx = threadIdx.x;
    const unsigned lane = FcLaneId();
    if (tx < kDistParts) {
        s_off[tx] = d_blk_off[tx * kDistPartBlks + blockIdx.x];
    }
    __syncthreads();

    const uint32_t per_blk = (num_items + kDistPartBlks - 1u) / kDistPartBlks;
    const uint32_t wi_lo = blockIdx.x * per_blk;
    const uint32_t wi_hi = (wi_lo + per_blk < num_items) ? (wi_lo + per_blk) : num_items;

    bool has_last = false;
    uint64_t last_uv = 0ULL;

    for (uint32_t wi = wi_lo; wi < wi_hi; ++wi) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool nonnull = (seg.seg_has_null == 0u && seg.valid_kind == TENZZA_VALID_ALL_VALID);

        for (uint32_t k_base = it.start; k_base < it.end; k_base += 256u) {
            const uint32_t k = k_base + tx;
            bool ok = (k < it.end);
            int64_t v = 0LL;
            if (ok) {
                const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u));
                if (rl == 0u || (!nonnull && !HasAnyValidInRangeDev(seg, d_valid_bits, prefix[k], rl))) {
                    ok = false;
                } else {
                    v = ExtendFixedRaw(
                        ReadAlignedRawU(vals_ptr + static_cast<size_t>(k) * w, w), w, sgn);
                }
            }
            const U64 uv = ok ? static_cast<U64>(v) : 0ULL;
            const U64 prev_uv = FcSubgroupShflUp(uv, 1u);
            const uint32_t prev_ok = FcSubgroupShflUp(ok ? 1u : 0u, 1u);
            if (!ok) continue;
            const bool dup_lane = (lane > 0u) && (prev_ok != 0u) && (prev_uv == uv);
            const bool dup_self = has_last && (static_cast<uint64_t>(uv) == last_uv);
            has_last = true;
            last_uv = static_cast<uint64_t>(uv);
            if (dup_lane || dup_self || uv == 0ULL) continue;

            const uint32_t p = MixU64To32(static_cast<uint64_t>(uv)) >> kDistPartShift;
            const uint32_t dst = atomicAdd(s_off + p, 1u);
            d_part_vals[dst] = static_cast<uint64_t>(uv);
        }
    }
}

__launch_bounds__(256)
__global__ void ClearU64L2IfNonEmptyKernel(const uint32_t *__restrict__ d_part_off, uint32_t part,
                                           uint64_t *__restrict__ d_ht, uint32_t ht_cap,
                                           const uint32_t *__restrict__ d_retry) {
    if (d_part_off[part] >= d_part_off[part + 1u] || FcAtomicLoadRelaxed(d_retry) != 0u) return;
    uint4 *__restrict__ dst4 = reinterpret_cast<uint4 *>(d_ht);
    const uint32_t n4 = ht_cap >> 1u;
    const uint4 z4{0u, 0u, 0u, 0u};
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < n4; i += gridDim.x * 256u) {
        dst4[i] = z4;
    }
}

__launch_bounds__(256)
__global__ void ProbePartitionL2Kernel(const uint64_t *__restrict__ d_part_vals,
                                       const uint32_t *__restrict__ d_part_off, uint32_t part,
                                       uint64_t *__restrict__ d_ht, uint32_t ht_mask,
                                       uint64_t *__restrict__ d_cnt,
                                       uint32_t *__restrict__ d_retry) {
    const uint32_t p_lo = d_part_off[part];
    const uint32_t p_hi = d_part_off[part + 1u];
    if (p_lo >= p_hi || FcAtomicLoadRelaxed(d_retry) != 0u) return;

    uint32_t local_new = 0u;
    uint32_t local_zero = 0u;
    for (uint32_t i = p_lo + blockIdx.x * 256u + threadIdx.x; i < p_hi; i += gridDim.x * 256u) {
        DistinctInsertHashDev(d_part_vals[i], d_ht, ht_mask, local_new, local_zero, d_retry);
    }
    const unsigned blk_new = FcBlockReduceSum256(local_new);
    if (threadIdx.x == 0u && blk_new > 0u) {
        atomicAdd(reinterpret_cast<U64 *>(d_cnt), static_cast<U64>(blk_new));
    }
}

// ============================================================================
// 6. Tier A Direct Compressed GROUP BY COUNT(*) Top-N (FixedCompCountTopN)
// ============================================================================

struct FixedCompCountSlot {
    uint64_t key_enc; // 0 = empty; else key ^ kFixedCompEmptyMask
    uint64_t count;
};

__device__ __forceinline__ void FixedCompHashAddWeightedDev(
    int64_t v, uint64_t weight, FixedCompCountSlot *__restrict__ table, uint32_t mask,
    uint32_t *__restrict__ retry, uint64_t hash_xor) {
    if (weight == 0ULL) return;
    const uint64_t enc = static_cast<uint64_t>(v) ^ kFixedCompEmptyMask;
    if (enc == 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(&table[mask + 1u].count), static_cast<U64>(weight));
        return;
    }
    const uint32_t base = MixU64To32(static_cast<uint64_t>(v) ^ hash_xor) & mask;
    for (uint32_t p = 0u; p < 512u; ++p) {
        const uint32_t s = (base + p) & mask;
        const uint64_t cur = table[s].key_enc;
        if (cur == enc) {
            atomicAdd(reinterpret_cast<U64 *>(&table[s].count), static_cast<U64>(weight));
            return;
        }
        if (cur == 0ULL) {
            const uint64_t prev = static_cast<uint64_t>(
                atomicCAS(reinterpret_cast<U64 *>(&table[s].key_enc), static_cast<U64>(0ULL),
                          static_cast<U64>(enc)));
            if (prev == 0ULL || prev == enc) {
                atomicAdd(reinterpret_cast<U64 *>(&table[s].count), static_cast<U64>(weight));
                return;
            }
        }
    }
    atomicOr(retry, 1u);
}

// Mode: 0 = dense array, 1 = direct hash table, 2 = L2 sketch pass, 3 = sketch-filtered hash insert
template <int Mode>
__device__ __forceinline__ void CountEmitWeightedDev(
    int64_t v, uint64_t weight, int64_t min_key, int32_t has_ne, int64_t ne_val,
    uint64_t *__restrict__ d_dense, FixedCompCountSlot *__restrict__ d_table, uint32_t table_mask,
    uint32_t *__restrict__ d_sketch, uint32_t sketch_mask, uint32_t sketch_thresh,
    uint32_t *__restrict__ d_retry) {
    if (weight == 0ULL) return;
    if (has_ne && v == ne_val) return;
    if constexpr (Mode == 0) {
        const uint32_t slot =
            static_cast<uint32_t>(static_cast<uint64_t>(v) - static_cast<uint64_t>(min_key));
        atomicAdd(reinterpret_cast<U64 *>(d_dense + slot), static_cast<U64>(weight));
    } else if constexpr (Mode == 1) {
        FixedCompHashAddWeightedDev(v, weight, d_table, table_mask, d_retry, 0ULL);
    } else if constexpr (Mode == 2) {
        const uint32_t b = MixU64To32(static_cast<uint64_t>(v)) & sketch_mask;
        atomicAdd(d_sketch + b, static_cast<uint32_t>(weight));
    } else {
        const uint32_t b = MixU64To32(static_cast<uint64_t>(v)) & sketch_mask;
        if (d_sketch[b] >= sketch_thresh) {
            FixedCompHashAddWeightedDev(v, weight, d_table, table_mask, d_retry,
                                        0x9E3779B97F4A7C15ULL);
        }
    }
}

template <int Mode>
__global__ void FixedCompCountRleKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                        const uint8_t *__restrict__ d_payload,
                                        const uint64_t *__restrict__ d_valid_bits,
                                        const uint32_t *__restrict__ d_rle_prefix,
                                        const ReduceWorkItem *__restrict__ items,
                                        uint32_t num_items,
                                        int64_t min_key, int32_t has_ne, int64_t ne_val,
                                        uint64_t *__restrict__ d_dense,
                                        FixedCompCountSlot *__restrict__ d_table,
                                        uint32_t table_mask,
                                        uint32_t *__restrict__ d_sketch, uint32_t sketch_mask,
                                        uint32_t sketch_thresh,
                                        uint64_t *__restrict__ d_null_cnt,
                                        uint32_t *__restrict__ d_retry) {
    uint64_t local_null = 0ULL;
    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
        const uint8_t *counts_ptr = d_payload + seg.payload_off + seg.aux_off;
        const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool nonnull = (seg.seg_has_null == 0u && seg.valid_kind == TENZZA_VALID_ALL_VALID);

        for (uint32_t k = it.start + threadIdx.x; k < it.end; k += 256u) {
            const uint32_t rl = static_cast<uint32_t>(ReadUnalignedU16(counts_ptr + k * 2u));
            if (rl == 0u) continue;
            const uint32_t vc = nonnull ? rl : CountValidRangeDev(seg, d_valid_bits, prefix[k], rl);
            if (!has_ne && vc < rl) {
                local_null += static_cast<uint64_t>(rl - vc);
            }
            if (vc > 0u) {
                const int64_t v = ExtendFixedRaw(
                    ReadUnalignedRawU(vals_ptr + static_cast<size_t>(k) * w, w), w, sgn);
                CountEmitWeightedDev<Mode>(v, static_cast<uint64_t>(vc), min_key, has_ne, ne_val,
                                           d_dense, d_table, table_mask, d_sketch, sketch_mask,
                                           sketch_thresh, d_retry);
            }
        }
    }
    if (local_null > 0ULL && d_null_cnt) {
        atomicAdd(reinterpret_cast<U64 *>(d_null_cnt), static_cast<U64>(local_null));
    }
}

template <int Mode>
__global__ void FixedCompCountBpKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                       const uint8_t *__restrict__ d_payload,
                                       const uint64_t *__restrict__ d_valid_bits,
                                       const uint32_t *__restrict__ d_bp_segs,
                                       const uint32_t *__restrict__ d_bp_prefix,
                                       uint32_t num_bp_segs, uint32_t total_groups,
                                       int64_t min_key, int32_t has_ne, int64_t ne_val,
                                       uint64_t *__restrict__ d_dense,
                                       FixedCompCountSlot *__restrict__ d_table,
                                       uint32_t table_mask,
                                       uint32_t *__restrict__ d_sketch, uint32_t sketch_mask,
                                       uint32_t sketch_thresh,
                                       uint64_t *__restrict__ d_null_cnt,
                                       uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_bp[512];
    __shared__ uint64_t s_scan[256];
    const uint32_t tx = threadIdx.x;

    bool has_cur = false;
    int64_t cur_v = 0LL;
    uint64_t cur_c = 0ULL;
    uint64_t local_null = 0ULL;

    auto flush_cur = [&]() {
        if (has_cur && cur_c > 0ULL) {
            CountEmitWeightedDev<Mode>(cur_v, cur_c, min_key, has_ne, ne_val, d_dense, d_table,
                                       table_mask, d_sketch, sketch_mask, sketch_thresh, d_retry);
            cur_c = 0ULL;
            has_cur = false;
        }
    };

    auto push_val = [&](int64_t v) {
        if (has_ne && v == ne_val) return;
        if (has_cur && v == cur_v) {
            ++cur_c;
        } else {
            flush_cur();
            has_cur = true;
            cur_v = v;
            cur_c = 1ULL;
        }
    };

    for (uint32_t gid = blockIdx.x; gid < total_groups; gid += gridDim.x) {
        uint32_t lo = 0u, hi = num_bp_segs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_bp_prefix[mid] <= gid) lo = mid;
            else hi = mid;
        }
        const FixedCompSegDesc seg = d_segs[d_bp_segs[lo]];
        const uint32_t g = gid - d_bp_prefix[lo];
        const uint32_t g_row0 = g * kBpGroupSize;
        const uint32_t g_rows =
            (g_row0 + kBpGroupSize < seg.row_count) ? kBpGroupSize : (seg.row_count - g_row0);
        const uint8_t *seg_base = d_payload + seg.payload_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TENZZA_VALID_BITMASK);

        const BpGroupHeader gh = DecodeBpGroupHeaderDev(seg_base, seg, g);
        if (gh.mode == TENZZA_BP_CONSTANT) {
            if (tx == 0u) {
                const uint32_t vc =
                    has_valid ? CountValidRangeDev(seg, d_valid_bits, g_row0, g_rows) : g_rows;
                if (!has_ne && vc < g_rows) {
                    local_null += static_cast<uint64_t>(g_rows - vc);
                }
                if (vc > 0u) {
                    CountEmitWeightedDev<Mode>(ExtendFixedRaw(gh.const_raw, w, sgn),
                                               static_cast<uint64_t>(vc), min_key, has_ne, ne_val,
                                               d_dense, d_table, table_mask, d_sketch, sketch_mask,
                                               sketch_thresh, d_retry);
                }
            }
        } else if (gh.mode == TENZZA_BP_CONSTANT_DELTA) {
            for (uint32_t i = tx; i < g_rows; i += 256u) {
                if (has_valid && !SegRowValidDev(seg, d_valid_bits, g_row0 + i)) {
                    if (!has_ne) ++local_null;
                    continue;
                }
                push_val(
                    ExtendFixedRaw(gh.const_raw * static_cast<uint64_t>(i) + gh.frame_raw, w, sgn));
            }
        } else if (gh.mode == TENZZA_BP_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                if (tx < t_rows) {
                    const uint32_t lr = g_row0 + t0 + tx;
                    if (has_valid && !SegRowValidDev(seg, d_valid_bits, lr)) {
                        if (!has_ne) ++local_null;
                    } else {
                        const uint64_t u = ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                        push_val(ExtendFixedRaw(u + gh.frame_raw, w, sgn));
                    }
                }
                __syncthreads();
            }
        } else if (gh.mode == TENZZA_BP_DELTA_FOR) {
            const uint8_t *packed = seg_base + gh.payload_off;
            const uint32_t bw = gh.bit_width;
            uint64_t carry = gh.delta_raw;
            for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
                const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                LoadBpSliceToSmem(packed, t0 >> 5, (t_rows + 31u) >> 5, bw, s_bp, tx);
                __syncthreads();
                uint64_t delta_u = 0ULL;
                if (tx < t_rows) {
                    delta_u = ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw) + gh.frame_raw;
                }
                s_scan[tx] = delta_u;
                BlockInclusiveScanU64(s_scan, tx);
                if (tx < t_rows) {
                    const uint32_t lr = g_row0 + t0 + tx;
                    if (has_valid && !SegRowValidDev(seg, d_valid_bits, lr)) {
                        if (!has_ne) ++local_null;
                    } else {
                        push_val(ExtendFixedRaw(carry + s_scan[tx], w, sgn));
                    }
                }
                carry += s_scan[255u];
                __syncthreads();
            }
        }
        __syncthreads();
    }

    flush_cur();
    if (local_null > 0ULL && d_null_cnt) {
        atomicAdd(reinterpret_cast<U64 *>(d_null_cnt), static_cast<U64>(local_null));
    }
}

template <int Mode>
__global__ void FixedCompCountUncompKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                           const uint8_t *__restrict__ d_payload,
                                           const uint64_t *__restrict__ d_valid_bits,
                                           const ReduceWorkItem *__restrict__ items,
                                           uint32_t num_items,
                                           int64_t min_key, int32_t has_ne, int64_t ne_val,
                                           uint64_t *__restrict__ d_dense,
                                           FixedCompCountSlot *__restrict__ d_table,
                                           uint32_t table_mask,
                                           uint32_t *__restrict__ d_sketch, uint32_t sketch_mask,
                                           uint32_t sketch_thresh,
                                           uint64_t *__restrict__ d_null_cnt,
                                           uint32_t *__restrict__ d_retry) {
    bool has_cur = false;
    int64_t cur_v = 0LL;
    uint64_t cur_c = 0ULL;
    uint64_t local_null = 0ULL;

    auto flush_cur = [&]() {
        if (has_cur && cur_c > 0ULL) {
            CountEmitWeightedDev<Mode>(cur_v, cur_c, min_key, has_ne, ne_val, d_dense, d_table,
                                       table_mask, d_sketch, sketch_mask, sketch_thresh, d_retry);
            cur_c = 0ULL;
            has_cur = false;
        }
    };

    for (uint32_t wi = blockIdx.x; wi < num_items; wi += gridDim.x) {
        const ReduceWorkItem it = items[wi];
        const FixedCompSegDesc seg = d_segs[it.seg_idx];
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
            if (threadIdx.x == 0u) {
                const uint32_t cnt = it.end - it.start;
                const uint32_t vc = CountValidRangeDev(seg, d_valid_bits, it.start, cnt);
                if (!has_ne && vc < cnt) local_null += static_cast<uint64_t>(cnt - vc);
                if (vc > 0u) {
                    CountEmitWeightedDev<Mode>(seg.const_val, static_cast<uint64_t>(vc), min_key,
                                               has_ne, ne_val, d_dense, d_table, table_mask,
                                               d_sketch, sketch_mask, sketch_thresh, d_retry);
                }
            }
            continue;
        }
        const uint8_t *base = d_payload + seg.payload_off;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        const bool has_valid = (seg.valid_kind == TENZZA_VALID_BITMASK);
        for (uint32_t lr = it.start + threadIdx.x; lr < it.end; lr += 256u) {
            if (has_valid && !SegRowValidDev(seg, d_valid_bits, lr)) {
                if (!has_ne) ++local_null;
                continue;
            }
            const int64_t v =
                ExtendFixedRaw(ReadUnalignedRawU(base + static_cast<size_t>(lr) * w, w), w, sgn);
            if (has_ne && v == ne_val) continue;
            if (has_cur && v == cur_v) {
                ++cur_c;
            } else {
                flush_cur();
                has_cur = true;
                cur_v = v;
                cur_c = 1ULL;
            }
        }
    }

    flush_cur();
    if (local_null > 0ULL && d_null_cnt) {
        atomicAdd(reinterpret_cast<U64 *>(d_null_cnt), static_cast<U64>(local_null));
    }
}

__global__ void FixedCompCountHistKernel(const FixedCompCountSlot *__restrict__ table,
                                         uint32_t cap, uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c > 0ULL && table[i].key_enc != 0ULL) {
            const uint32_t bin = 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
            atomicAdd(sh + bin, 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x] != 0u) {
        atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
    }
}

__global__ void FixedCompSketchHistKernel(const uint32_t *__restrict__ sketch, uint32_t sketch_size,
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

__global__ void FixedCompCountCollectKernel(const FixedCompCountSlot *__restrict__ table,
                                            uint32_t cap, uint64_t min_cnt,
                                            FixedCountRow *__restrict__ out,
                                            uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c >= min_cnt && table[i].key_enc != 0ULL) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kFixedCompMaxCands) {
                out[pos] = {static_cast<int64_t>(table[i].key_enc ^ kFixedCompEmptyMask), c, 0, 0};
            }
        }
    }
}


__global__ void WarmupFixedCompNoopKernel() {}

} // namespace

using namespace fixed_comp_detail;

int FixedCompDistinctI64(const std::shared_ptr<GpuColEntry> &entry, uint64_t *distinct_out) {
    if (!distinct_out || !entry) return -1;
    if (entry->layout != TENZZA_COL_FIXED_COMP || !entry->fixed_comp) return 1;
    const GpuFixedCompCol &c = *entry->fixed_comp;
    if (c.total_rows == 0ULL) {
        *distinct_out = 0ULL;
        return 0;
    }

    std::vector<ReduceWorkItem> rle_items;
    std::vector<ReduceWorkItem> uncomp_items;
    std::vector<uint32_t> bp_segs;
    std::vector<uint32_t> bp_prefix;
    uint32_t total_bp_groups = 0u;
    uint64_t item_upper_bound = 0ULL;

    for (uint32_t s = 0u; s < c.num_segs; ++s) {
        const FixedCompSegDesc &seg = c.h_segs[s];
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            continue;
        }
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
            uncomp_items.push_back({s, 0u, seg.row_count});
            item_upper_bound += 1ULL;
        } else if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
            constexpr uint32_t kRleChunk = 4096u;
            for (uint32_t off = 0u; off < seg.entry_count; off += kRleChunk) {
                rle_items.push_back(
                    {s, off, std::min<uint32_t>(seg.entry_count, off + kRleChunk)});
            }
            item_upper_bound += seg.entry_count;
        } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
            bp_segs.push_back(s);
            bp_prefix.push_back(total_bp_groups);
            total_bp_groups += seg.entry_count;
            item_upper_bound += seg.row_count;
        } else {
            constexpr uint32_t kRowChunk = 65536u;
            for (uint32_t off = 0u; off < seg.row_count; off += kRowChunk) {
                uncomp_items.push_back(
                    {s, off, std::min<uint32_t>(seg.row_count, off + kRowChunk)});
            }
            item_upper_bound += seg.row_count;
        }
    }

    if (rle_items.empty() && bp_segs.empty() && uncomp_items.empty()) {
        *distinct_out = 0ULL;
        return 0;
    }

    const uint64_t udiff = (c.has_minmax && c.max_val >= c.min_val)
                               ? (static_cast<uint64_t>(c.max_val) -
                                  static_cast<uint64_t>(c.min_val))
                               : UINT64_MAX;
    const bool use_bitset = (udiff < (1ULL << 25)); // <= 32M span => <= 4 MiB bitset (zero retries!)
    const uint32_t nw = use_bitset ? static_cast<uint32_t>(((udiff + 1ULL) + 31ULL) / 32ULL) : 0u;

    uint32_t cap = 4096u;
    if (!use_bitset) {
        const uint32_t max_init_cap =
            (c.src_width == 1u) ? 4096u : ((c.src_width == 2u) ? (1u << 17) : (1u << 25));
        const uint64_t goal = std::min<uint64_t>(item_upper_bound * 2ULL,
                                                 static_cast<uint64_t>(max_init_cap));
        while (static_cast<uint64_t>(cap) < goal && cap < max_init_cap) cap <<= 1u;
    }

    const size_t work_bytes = Align256(rle_items.size() * sizeof(ReduceWorkItem)) +
                              Align256(uncomp_items.size() * sizeof(ReduceWorkItem)) +
                              2u * Align256(bp_segs.size() * sizeof(uint32_t));

    const size_t init_state_bytes =
        use_bitset ? Align256(static_cast<size_t>(nw) * sizeof(uint32_t))
                   : Align256(static_cast<size_t>(cap) * sizeof(uint64_t));
    const auto dist_lane =
        (use_bitset && (work_bytes + init_state_bytes + 4096u <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes))
            ? tenzza::runtime::arena_pool::ExecLane::FAST
            : tenzza::runtime::arena_pool::ExecLane::HEAVY;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(dist_lane, 0u);
    if (!sc) return 1;

    // Fast Path P0: L2-Resident 16-Way Radix-Partitioned Distinct for high-cardinality RLE columns.
    // Replaces DRAM-bound random probes into a 256-512 MiB table with sequential scatter + 16
    // L2-resident (8-16 MiB) per-partition hash probes; transparently falls back on retry/budget.
    if (!use_bitset && !rle_items.empty() && bp_segs.empty() && uncomp_items.empty() &&
        item_upper_bound >= 4000000ULL && item_upper_bound <= 48000000ULL) {
        const size_t l2_bytes = GetDeviceL2BytesFixedComp();
        const uint32_t max_l2_cap = (l2_bytes >= (32ULL << 20)) ? (1u << 21) : (1u << 20);
        const uint64_t est_per_part = (item_upper_bound + kDistParts - 1ULL) / kDistParts;
        uint32_t ht_cap = 65536u;
        while (static_cast<uint64_t>(ht_cap) < est_per_part * 2ULL && ht_cap < max_l2_cap) {
            ht_cap <<= 1u;
        }
        const size_t part_need =
            Align256(rle_items.size() * sizeof(ReduceWorkItem)) +
            Align256(static_cast<size_t>(item_upper_bound) * sizeof(uint64_t)) +
            Align256(static_cast<size_t>(ht_cap) * sizeof(uint64_t)) +
            2u * Align256(static_cast<size_t>(kDistParts) * kDistPartBlks * sizeof(uint32_t)) +
            8192u;
        if (sc.Ensure(part_need)) {
            hipStream_t stream = sc.stream();
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            ReduceWorkItem *d_rle_items = ba.Alloc<ReduceWorkItem>(rle_items.size());
            uint64_t *d_part_vals = ba.Alloc<uint64_t>(static_cast<size_t>(item_upper_bound));
            uint64_t *d_ht = ba.Alloc<uint64_t>(ht_cap);
            uint32_t *d_blk_hist = ba.Alloc<uint32_t>(kDistParts * kDistPartBlks);
            uint32_t *d_blk_off = ba.Alloc<uint32_t>(kDistParts * kDistPartBlks);
            uint32_t *d_part_off = ba.Alloc<uint32_t>(kDistParts + 1u);
            uint64_t *d_cnt = ba.Alloc<uint64_t>(2u);
            uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
            if (d_rle_items && d_part_vals && d_ht && d_blk_hist && d_blk_off && d_part_off &&
                d_cnt && d_retry) {
                const size_t rle_bytes = rle_items.size() * sizeof(ReduceWorkItem);
                const void *rle_src = rle_items.data();
                uint8_t *hm_ptr = sc.h_meta();
                const size_t hm_cap = sc.h_meta_cap();
                if (hm_ptr && hm_cap >= 128u && rle_bytes <= hm_cap - 128u) {
                    std::memcpy(hm_ptr + 128u, rle_items.data(), rle_bytes);
                    rle_src = hm_ptr + 128u;
                }
                if (hipMemcpyAsync(d_rle_items, rle_src, rle_bytes, hipMemcpyHostToDevice,
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_cnt, 0, 2u * sizeof(uint64_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                const uint32_t nrle = static_cast<uint32_t>(rle_items.size());
                FixedCompDistinctPartHistRleKernel<<<kDistPartBlks, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items, nrle,
                    d_blk_hist, d_cnt);
                FixedCompDistinctPartScanKernel<<<1, 256, 0, stream>>>(d_blk_hist, d_blk_off,
                                                                       d_part_off);
                FixedCompDistinctPartScatterRleKernel<<<kDistPartBlks, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items, nrle,
                    d_blk_off, d_part_vals);

                const uint32_t pgrid = std::max<uint32_t>(256u, GetGpuCuCountFixedComp() * 4u);
                const uint32_t ht_mask = ht_cap - 1u;
                for (uint32_t p = 0u; p < kDistParts; ++p) {
                    ClearU64L2IfNonEmptyKernel<<<pgrid, 256, 0, stream>>>(
                        d_part_off, p, d_ht, ht_cap, d_retry);
                    ProbePartitionL2Kernel<<<pgrid, 256, 0, stream>>>(
                        d_part_vals, d_part_off, p, d_ht, ht_mask, d_cnt, d_retry);
                }

                uint64_t *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
                uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_cnt, d_cnt, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (*h_retry == 0u) {
                    *distinct_out = h_cnt[0] + h_cnt[1];
                    return 0;
                }
            }
        }
    }

    const int max_attempts = use_bitset ? 1 : 3;

    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        const size_t state_bytes =
            use_bitset ? Align256(static_cast<size_t>(nw) * sizeof(uint32_t))
                       : Align256(static_cast<size_t>(cap) * sizeof(uint64_t));
        const size_t need = work_bytes + state_bytes + 4096u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream();

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_bits = use_bitset ? ba.Alloc<uint32_t>(nw) : nullptr;
        uint64_t *d_table = use_bitset ? nullptr : ba.Alloc<uint64_t>(cap);
        uint64_t *d_cnt = ba.Alloc<uint64_t>(2u);
        uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
        ReduceWorkItem *d_rle_items =
            rle_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(rle_items.size());
        ReduceWorkItem *d_uncomp_items =
            uncomp_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(uncomp_items.size());
        uint32_t *d_bp_segs = bp_segs.empty() ? nullptr : ba.Alloc<uint32_t>(bp_segs.size());
        uint32_t *d_bp_pref = bp_prefix.empty() ? nullptr : ba.Alloc<uint32_t>(bp_prefix.size());

        if (use_bitset) {
            if (hipMemsetAsync(d_bits, 0, static_cast<size_t>(nw) * sizeof(uint32_t), stream) !=
                hipSuccess) {
                return -1;
            }
        } else {
            if (hipMemsetAsync(d_table, 0, static_cast<size_t>(cap) * sizeof(uint64_t), stream) !=
                hipSuccess) {
                return -1;
            }
        }
        if (hipMemsetAsync(d_cnt, 0, 2u * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }

        const uint32_t mask = use_bitset ? 0u : (cap - 1u);

        if (!rle_items.empty()) {
            if (hipMemcpyAsync(d_rle_items, rle_items.data(),
                               rle_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid =
                std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()),
                                   std::max<uint32_t>(256u, GetGpuCuCountFixedComp() * 8u));
            if (use_bitset) {
                FixedCompDistinctRleKernel<true><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                    static_cast<uint32_t>(rle_items.size()), c.min_val, d_bits, d_table, mask,
                    d_cnt, d_retry);
            } else {
                FixedCompDistinctRleKernel<false><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                    static_cast<uint32_t>(rle_items.size()), c.min_val, d_bits, d_table, mask,
                    d_cnt, d_retry);
            }
        }

        if (!bp_segs.empty()) {
            if (hipMemcpyAsync(d_bp_segs, bp_segs.data(), bp_segs.size() * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(d_bp_pref, bp_prefix.data(), bp_prefix.size() * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid = std::min<uint32_t>(total_bp_groups, 4096u);
            if (use_bitset) {
                FixedCompDistinctBpKernel<true><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                    static_cast<uint32_t>(bp_segs.size()), total_bp_groups, c.min_val, d_bits,
                    d_table, mask, d_cnt, d_retry);
            } else {
                FixedCompDistinctBpKernel<false><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                    static_cast<uint32_t>(bp_segs.size()), total_bp_groups, c.min_val, d_bits,
                    d_table, mask, d_cnt, d_retry);
            }
        }

        if (!uncomp_items.empty()) {
            if (hipMemcpyAsync(d_uncomp_items, uncomp_items.data(),
                               uncomp_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid =
                std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()),
                                   std::max<uint32_t>(256u, GetGpuCuCountFixedComp() * 8u));
            if (use_bitset) {
                FixedCompDistinctUncompKernel<true><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                    static_cast<uint32_t>(uncomp_items.size()), c.min_val, d_bits, d_table, mask,
                    d_cnt, d_retry);
            } else {
                FixedCompDistinctUncompKernel<false><<<grid, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                    static_cast<uint32_t>(uncomp_items.size()), c.min_val, d_bits, d_table, mask,
                    d_cnt, d_retry);
            }
        }

        if (use_bitset) {
            const uint32_t pgrid = std::min<uint32_t>((nw + 255u) / 256u, 512u);
            FixedCompBitsetPopcountKernel<<<pgrid, 256, 0, stream>>>(d_bits, nw, d_cnt);
        }

        uint64_t *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
        uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt, d_cnt, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (use_bitset || *h_retry == 0u) {
            *distinct_out = use_bitset ? h_cnt[0] : (h_cnt[0] + h_cnt[1]);
            return 0;
        }
        if (cap >= (1u << 27)) return 1;
        cap <<= 1u;
    }
    return 1;
}

int FixedCompCountTopN(const std::shared_ptr<GpuColEntry> &entry, int32_t has_filter_ne,
                       int64_t filter_ne_val, unsigned window, FixedCountRow *out,
                       unsigned *written) {
    if (!out || !written || !window || !entry) return -1;
    *written = 0u;
    if (entry->layout != TENZZA_COL_FIXED_COMP || !entry->fixed_comp) return 1;
    const GpuFixedCompCol &c = *entry->fixed_comp;
    if (c.total_rows == 0ULL) return 0;

    uint64_t host_null_cnt = 0ULL;
    std::unordered_map<int64_t, uint64_t> host_const_cnts;
    std::vector<ReduceWorkItem> const_val_items;
    std::vector<ReduceWorkItem> rle_items;
    std::vector<ReduceWorkItem> uncomp_items;
    std::vector<uint32_t> bp_segs;
    std::vector<uint32_t> bp_prefix;
    uint32_t total_bp_groups = 0u;

    for (uint32_t s = 0u; s < c.num_segs; ++s) {
        const FixedCompSegDesc &seg = c.h_segs[s];
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            if (!has_filter_ne) host_null_cnt += seg.row_count;
            continue;
        }
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL && seg.valid_kind == TENZZA_VALID_ALL_VALID) {
            if (!has_filter_ne || seg.const_val != filter_ne_val) {
                host_const_cnts[seg.const_val] += seg.row_count;
                const_val_items.push_back({s, 0u, seg.row_count});
            }
            continue;
        }
        if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
            constexpr uint32_t kRleChunk = 4096u;
            for (uint32_t off = 0u; off < seg.entry_count; off += kRleChunk) {
                rle_items.push_back(
                    {s, off, std::min<uint32_t>(seg.entry_count, off + kRleChunk)});
            }
        } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
            bp_segs.push_back(s);
            bp_prefix.push_back(total_bp_groups);
            total_bp_groups += seg.entry_count;
        } else {
            constexpr uint32_t kRowChunk = 65536u;
            for (uint32_t off = 0u; off < seg.row_count; off += kRowChunk) {
                uncomp_items.push_back(
                    {s, off, std::min<uint32_t>(seg.row_count, off + kRowChunk)});
            }
        }
    }

    auto emit_sorted_rows = [&](std::vector<FixedCountRow> &rows) -> int {
        std::sort(rows.begin(), rows.end(), [](const FixedCountRow &a, const FixedCountRow &b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.is_null != b.is_null) return a.is_null < b.is_null;
            return a.key < b.key;
        });
        const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
        if (take > 0u) std::memcpy(out, rows.data(), static_cast<size_t>(take) * sizeof(FixedCountRow));
        *written = take;
        return 0;
    };

    // All segments folded on host in O(num_segs)
    if (rle_items.empty() && bp_segs.empty() && uncomp_items.empty()) {
        std::vector<FixedCountRow> rows;
        rows.reserve(host_const_cnts.size() + 1u);
        for (const auto &kv : host_const_cnts) {
            if (kv.second > 0ULL) rows.push_back({kv.first, kv.second, 0, 0});
        }
        if (host_null_cnt > 0ULL) rows.push_back({0, host_null_cnt, 1, 0});
        return emit_sorted_rows(rows);
    }

    const size_t work_bytes = Align256(rle_items.size() * sizeof(ReduceWorkItem)) +
                              Align256(uncomp_items.size() * sizeof(ReduceWorkItem)) +
                              2u * Align256(bp_segs.size() * sizeof(uint32_t));

    // Path 1: Bounded-span direct dense array (<= 262,144 bins, <= 2 MiB, L2-resident!)
    const uint64_t udiff = (c.has_minmax && c.max_val >= c.min_val)
                               ? (static_cast<uint64_t>(c.max_val) -
                                  static_cast<uint64_t>(c.min_val))
                               : UINT64_MAX;
    const uint64_t span = (c.has_minmax && c.max_val >= c.min_val && udiff < 262144ULL)
                              ? (udiff + 1ULL)
                              : 0ULL;
    const auto cnt_lane = (span > 0ULL && span <= 262144ULL)
                              ? tenzza::runtime::arena_pool::ExecLane::FAST
                              : tenzza::runtime::arena_pool::ExecLane::HEAVY;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(cnt_lane, 0u);
    if (!sc) return 1;

    if (span > 0ULL && span <= 262144ULL) {
        const size_t need = work_bytes + Align256(static_cast<size_t>(span) * sizeof(uint64_t)) + 4096u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream();
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint64_t *d_cnts = ba.Alloc<uint64_t>(span);
        uint64_t *d_null = ba.Alloc<uint64_t>(1u);
        ReduceWorkItem *d_rle_items =
            rle_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(rle_items.size());
        ReduceWorkItem *d_uncomp_items =
            uncomp_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(uncomp_items.size());
        uint32_t *d_bp_segs = bp_segs.empty() ? nullptr : ba.Alloc<uint32_t>(bp_segs.size());
        uint32_t *d_bp_pref = bp_prefix.empty() ? nullptr : ba.Alloc<uint32_t>(bp_prefix.size());

        if (hipMemsetAsync(d_cnts, 0, static_cast<size_t>(span) * sizeof(uint64_t), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_null, 0, sizeof(uint64_t), stream) != hipSuccess) {
            return -1;
        }
        if (!rle_items.empty()) {
            if (hipMemcpyAsync(d_rle_items, rle_items.data(),
                               rle_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid = std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()), 2048u);
            FixedCompCountRleKernel<0><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                static_cast<uint32_t>(rle_items.size()), c.min_val, has_filter_ne, filter_ne_val,
                d_cnts, nullptr, 0u, nullptr, 0u, 0u, d_null, nullptr);
        }
        if (!bp_segs.empty()) {
            if (hipMemcpyAsync(d_bp_segs, bp_segs.data(), bp_segs.size() * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(d_bp_pref, bp_prefix.data(), bp_prefix.size() * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid = std::min<uint32_t>(total_bp_groups, 4096u);
            FixedCompCountBpKernel<0><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                static_cast<uint32_t>(bp_segs.size()), total_bp_groups, c.min_val, has_filter_ne,
                filter_ne_val, d_cnts, nullptr, 0u, nullptr, 0u, 0u, d_null, nullptr);
        }
        if (!uncomp_items.empty()) {
            if (hipMemcpyAsync(d_uncomp_items, uncomp_items.data(),
                               uncomp_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }
            const uint32_t grid =
                std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()), 2048u);
            FixedCompCountUncompKernel<0><<<grid, 256, 0, stream>>>(
                c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                static_cast<uint32_t>(uncomp_items.size()), c.min_val, has_filter_ne, filter_ne_val,
                d_cnts, nullptr, 0u, nullptr, 0u, 0u, d_null, nullptr);
        }

        std::vector<uint64_t> h_cnts(static_cast<size_t>(span));
        uint64_t h_null = 0ULL;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnts.data(), d_cnts, static_cast<size_t>(span) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(&h_null, d_null, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        for (const auto &kv : host_const_cnts) {
            const uint64_t idx =
                static_cast<uint64_t>(kv.first) - static_cast<uint64_t>(c.min_val);
            if (idx < span) h_cnts[static_cast<size_t>(idx)] += kv.second;
        }
        std::vector<FixedCountRow> rows;
        for (uint64_t i = 0ULL; i < span; ++i) {
            if (h_cnts[static_cast<size_t>(i)] > 0ULL) {
                rows.push_back(
                    {static_cast<int64_t>(static_cast<uint64_t>(c.min_val) + i),
                     h_cnts[static_cast<size_t>(i)], 0, 0});
            }
        }
        const uint64_t total_null = host_null_cnt + h_null;
        if (total_null > 0ULL) rows.push_back({0, total_null, 1, 0});
        return emit_sorted_rows(rows);
    }

    // Include any all-valid CONST_VAL segments as O(1) weighted GPU items for Path 2A / Path 2B
    if (!const_val_items.empty()) {
        uncomp_items.insert(uncomp_items.end(), const_val_items.begin(), const_val_items.end());
    }
    const size_t work_bytes_p2 = Align256(rle_items.size() * sizeof(ReduceWorkItem)) +
                                 Align256(uncomp_items.size() * sizeof(ReduceWorkItem)) +
                                 2u * Align256(bp_segs.size() * sizeof(uint32_t));

    // Path 2A: Exact L2-Resident 32 MiB Upper-Bound Weighted Frequency Sketch for large tables
    if (c.total_rows >= 20000000ULL && c.total_rows < (1ULL << 31) && window <= 64u) {
        const size_t sketch_need =
            work_bytes_p2 + Align256(static_cast<size_t>(kFixedCompSketchSize) * sizeof(uint32_t)) +
            Align256(static_cast<size_t>((1u << 21) + 1u) * sizeof(FixedCompCountSlot)) +
            Align256(static_cast<size_t>(kFixedCompMaxCands) * sizeof(FixedCountRow)) + 8192u;
        if (sc.Ensure(sketch_need)) {
            hipStream_t stream = sc.stream();
            BumpAlloc sba(sc.d_base(), sc.d_cap());
            uint32_t *d_sketch = sba.Alloc<uint32_t>(kFixedCompSketchSize);
            FixedCompCountSlot *d_stable = sba.Alloc<FixedCompCountSlot>((1u << 21) + 1u);
            FixedCountRow *d_scands = sba.Alloc<FixedCountRow>(kFixedCompMaxCands);
            uint32_t *d_bin_cnt = sba.Alloc<uint32_t>(32u);
            uint64_t *d_bin_rows = sba.Alloc<uint64_t>(32u);
            uint32_t *d_shist = sba.Alloc<uint32_t>(64u);
            uint32_t *d_scand_cnt = sba.Alloc<uint32_t>(1u);
            uint64_t *d_snull = sba.Alloc<uint64_t>(1u);
            uint32_t *d_sretry = sba.Alloc<uint32_t>(1u);
            ReduceWorkItem *d_rle_items =
                rle_items.empty() ? nullptr : sba.Alloc<ReduceWorkItem>(rle_items.size());
            ReduceWorkItem *d_uncomp_items =
                uncomp_items.empty() ? nullptr : sba.Alloc<ReduceWorkItem>(uncomp_items.size());
            uint32_t *d_bp_segs = bp_segs.empty() ? nullptr : sba.Alloc<uint32_t>(bp_segs.size());
            uint32_t *d_bp_pref =
                bp_prefix.empty() ? nullptr : sba.Alloc<uint32_t>(bp_prefix.size());

            bool upload_ok =
                hipMemsetAsync(d_sketch, 0,
                               static_cast<size_t>(kFixedCompSketchSize) * sizeof(uint32_t),
                               stream) == hipSuccess &&
                hipMemsetAsync(d_bin_cnt, 0, 32u * sizeof(uint32_t), stream) == hipSuccess &&
                hipMemsetAsync(d_bin_rows, 0, 32u * sizeof(uint64_t), stream) == hipSuccess &&
                hipMemsetAsync(d_snull, 0, sizeof(uint64_t), stream) == hipSuccess;
            if (upload_ok && !rle_items.empty()) {
                upload_ok = hipMemcpyAsync(d_rle_items, rle_items.data(),
                                           rle_items.size() * sizeof(ReduceWorkItem),
                                           hipMemcpyHostToDevice, stream) == hipSuccess;
            }
            if (upload_ok && !bp_segs.empty()) {
                upload_ok =
                    hipMemcpyAsync(d_bp_segs, bp_segs.data(), bp_segs.size() * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream) == hipSuccess &&
                    hipMemcpyAsync(d_bp_pref, bp_prefix.data(), bp_prefix.size() * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream) == hipSuccess;
            }
            if (upload_ok && !uncomp_items.empty()) {
                upload_ok = hipMemcpyAsync(d_uncomp_items, uncomp_items.data(),
                                           uncomp_items.size() * sizeof(ReduceWorkItem),
                                           hipMemcpyHostToDevice, stream) == hipSuccess;
            }
            if (!upload_ok) return -1;

            // Pass 1: Build upper-bound weighted frequency sketch
            if (!rle_items.empty()) {
                const uint32_t g = std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()), 2048u);
                FixedCompCountRleKernel<2><<<g, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                    static_cast<uint32_t>(rle_items.size()), 0LL, has_filter_ne, filter_ne_val,
                    nullptr, nullptr, 0u, d_sketch, kFixedCompSketchMask, 0u, d_snull, nullptr);
            }
            if (!bp_segs.empty()) {
                const uint32_t g = std::min<uint32_t>(total_bp_groups, 4096u);
                FixedCompCountBpKernel<2><<<g, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                    static_cast<uint32_t>(bp_segs.size()), total_bp_groups, 0LL, has_filter_ne,
                    filter_ne_val, nullptr, nullptr, 0u, d_sketch, kFixedCompSketchMask, 0u,
                    d_snull, nullptr);
            }
            if (!uncomp_items.empty()) {
                const uint32_t g =
                    std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()), 2048u);
                FixedCompCountUncompKernel<2><<<g, 256, 0, stream>>>(
                    c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                    static_cast<uint32_t>(uncomp_items.size()), 0LL, has_filter_ne, filter_ne_val,
                    nullptr, nullptr, 0u, d_sketch, kFixedCompSketchMask, 0u, d_snull, nullptr);
            }
            FixedCompSketchHistKernel<<<1024, 256, 0, stream>>>(
                d_sketch, kFixedCompSketchSize, d_bin_cnt, d_bin_rows);

            uint32_t *h_bin_cnt = reinterpret_cast<uint32_t *>(sc.h_meta());
            uint64_t *h_bin_rows = reinterpret_cast<uint64_t *>(sc.h_meta() + 256u);
            uint64_t *h_snull = reinterpret_cast<uint64_t *>(sc.h_meta() + 512u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_bin_cnt, d_bin_cnt, 32u * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_bin_rows, d_bin_rows, 32u * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_snull, d_snull, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }

            const uint64_t null_val = host_null_cnt + *h_snull;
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
                if (hipMemsetAsync(d_stable, 0,
                                   static_cast<size_t>(hcap + 1u) * sizeof(FixedCompCountSlot),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_shist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_scand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_sretry, 0, sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                // Pass 2: Exact weighted hash insert for keys with sketch[b] >= sketch_T
                if (!rle_items.empty()) {
                    const uint32_t g =
                        std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()), 2048u);
                    FixedCompCountRleKernel<3><<<g, 256, 0, stream>>>(
                        c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
                        static_cast<uint32_t>(rle_items.size()), 0LL, has_filter_ne, filter_ne_val,
                        nullptr, d_stable, hcap - 1u, d_sketch, kFixedCompSketchMask, sketch_T,
                        nullptr, d_sretry);
                }
                if (!bp_segs.empty()) {
                    const uint32_t g = std::min<uint32_t>(total_bp_groups, 4096u);
                    FixedCompCountBpKernel<3><<<g, 256, 0, stream>>>(
                        c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
                        static_cast<uint32_t>(bp_segs.size()), total_bp_groups, 0LL, has_filter_ne,
                        filter_ne_val, nullptr, d_stable, hcap - 1u, d_sketch, kFixedCompSketchMask,
                        sketch_T, nullptr, d_sretry);
                }
                if (!uncomp_items.empty()) {
                    const uint32_t g =
                        std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()), 2048u);
                    FixedCompCountUncompKernel<3><<<g, 256, 0, stream>>>(
                        c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
                        static_cast<uint32_t>(uncomp_items.size()), 0LL, has_filter_ne,
                        filter_ne_val, nullptr, d_stable, hcap - 1u, d_sketch, kFixedCompSketchMask,
                        sketch_T, nullptr, d_sretry);
                }
                FixedCompCountHistKernel<<<1024, 256, 0, stream>>>(d_stable, hcap, d_shist);

                uint32_t *h_shist = reinterpret_cast<uint32_t *>(sc.h_meta());
                uint32_t *h_sretry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
                uint64_t *h_ssent = reinterpret_cast<uint64_t *>(sc.h_meta() + 576u);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_shist, d_shist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipMemcpyAsync(h_sretry, d_sretry, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipMemcpyAsync(h_ssent, &d_stable[hcap].count, sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (*h_sretry == 0u) {
                    const uint64_t sketch_T64 = static_cast<uint64_t>(sketch_T);
                    const uint64_t sent_val = *h_ssent;
                    uint64_t valid_ge_T = ((sent_val >= sketch_T64) ? 1ULL : 0ULL) +
                                          ((null_val >= sketch_T64) ? 1ULL : 0ULL);
                    for (int b = 63; b >= sketch_T_bit; --b) valid_ge_T += h_shist[b];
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
                        uint32_t *h_cc = reinterpret_cast<uint32_t *>(sc.h_meta() + 640u);
                        FixedCompCountCollectKernel<<<1024, 256, 0, stream>>>(
                            d_stable, hcap, min_thresh, d_scands, d_scand_cnt);
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_cc, d_scand_cnt, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return -1;
                        }
                        uint32_t cand_cnt = *h_cc;
                        bool sketch_ok = true;
                        if (cand_cnt > kFixedCompMaxCands) {
                            if (hipMemsetAsync(d_scand_cnt, 0, sizeof(uint32_t), stream) !=
                                hipSuccess) {
                                return -1;
                            }
                            FixedCompCountCollectKernel<<<1024, 256, 0, stream>>>(
                                d_stable, hcap, min_thresh + 1ULL, d_scands, d_scand_cnt);
                            if (hipGetLastError() != hipSuccess ||
                                hipMemcpyAsync(h_cc, d_scand_cnt, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipStreamSynchronize(stream) != hipSuccess) {
                                return -1;
                            }
                            const uint32_t hi_cnt = *h_cc;
                            const uint64_t extra_hi =
                                ((sent_val >= min_thresh + 1ULL) ? 1ULL : 0ULL) +
                                ((null_val >= min_thresh + 1ULL) ? 1ULL : 0ULL);
                            if (hi_cnt + extra_hi >= window && hi_cnt <= kFixedCompMaxCands) {
                                cand_cnt = hi_cnt;
                            } else {
                                sketch_ok = false;
                            }
                        }
                        if (sketch_ok) {
                            std::vector<FixedCountRow> rows;
                            rows.reserve(static_cast<size_t>(cand_cnt) + 2u);
                            if (cand_cnt > 0u) {
                                rows.resize(cand_cnt);
                                if (hipMemcpyAsync(rows.data(), d_scands,
                                                   static_cast<size_t>(cand_cnt) *
                                                       sizeof(FixedCountRow),
                                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                    hipStreamSynchronize(stream) != hipSuccess) {
                                    return -1;
                                }
                            }
                            if (sent_val > 0ULL) {
                                rows.push_back(
                                    {static_cast<int64_t>(kFixedCompEmptyMask), sent_val, 0, 0});
                            }
                            if (null_val > 0ULL) rows.push_back({0, null_val, 1, 0});
                            std::sort(rows.begin(), rows.end(),
                                      [](const FixedCountRow &a, const FixedCountRow &b) {
                                          if (a.count != b.count) return a.count > b.count;
                                          if (a.is_null != b.is_null) return a.is_null < b.is_null;
                                          return a.key < b.key;
                                      });
                            if (rows.size() >= window && rows[window - 1u].count >= sketch_T64) {
                                std::memcpy(out, rows.data(),
                                            static_cast<size_t>(window) * sizeof(FixedCountRow));
                                *written = window;
                                return 0;
                            }
                        }
                    }
                }
            }
        }
    }

    // Path 2B: Direct open-addressed weighted GPU hash table
    uint32_t cap = (c.total_rows >= (1ULL << 25)) ? (1u << 25) : (1u << 23);
    if (c.total_rows < (1ULL << 20)) {
        cap = 4096u;
        while (cap < c.total_rows * 2ULL && cap < (1u << 21)) cap <<= 1u;
    }
    const size_t need = work_bytes_p2 +
                        Align256(static_cast<size_t>(cap + 1u) * sizeof(FixedCompCountSlot)) +
                        Align256(static_cast<size_t>(kFixedCompMaxCands) * sizeof(FixedCountRow)) +
                        8192u;
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    FixedCompCountSlot *d_table = ba.Alloc<FixedCompCountSlot>(cap + 1u);
    FixedCountRow *d_cands = ba.Alloc<FixedCountRow>(kFixedCompMaxCands);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
    uint64_t *d_null = ba.Alloc<uint64_t>(1u);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
    ReduceWorkItem *d_rle_items =
        rle_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(rle_items.size());
    ReduceWorkItem *d_uncomp_items =
        uncomp_items.empty() ? nullptr : ba.Alloc<ReduceWorkItem>(uncomp_items.size());
    uint32_t *d_bp_segs = bp_segs.empty() ? nullptr : ba.Alloc<uint32_t>(bp_segs.size());
    uint32_t *d_bp_pref = bp_prefix.empty() ? nullptr : ba.Alloc<uint32_t>(bp_prefix.size());

    if (hipMemsetAsync(d_table, 0, static_cast<size_t>(cap + 1u) * sizeof(FixedCompCountSlot),
                       stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_null, 0, sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    if (!rle_items.empty()) {
        if (hipMemcpyAsync(d_rle_items, rle_items.data(),
                           rle_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
        const uint32_t g = std::min<uint32_t>(static_cast<uint32_t>(rle_items.size()), 2048u);
        FixedCompCountRleKernel<1><<<g, 256, 0, stream>>>(
            c.d_segs, c.d_payload, c.d_valid_bits, c.d_rle_prefix, d_rle_items,
            static_cast<uint32_t>(rle_items.size()), 0LL, has_filter_ne, filter_ne_val, nullptr,
            d_table, cap - 1u, nullptr, 0u, 0u, d_null, d_retry);
    }
    if (!bp_segs.empty()) {
        if (hipMemcpyAsync(d_bp_segs, bp_segs.data(), bp_segs.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_bp_pref, bp_prefix.data(), bp_prefix.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        const uint32_t g = std::min<uint32_t>(total_bp_groups, 4096u);
        FixedCompCountBpKernel<1><<<g, 256, 0, stream>>>(
            c.d_segs, c.d_payload, c.d_valid_bits, d_bp_segs, d_bp_pref,
            static_cast<uint32_t>(bp_segs.size()), total_bp_groups, 0LL, has_filter_ne,
            filter_ne_val, nullptr, d_table, cap - 1u, nullptr, 0u, 0u, d_null, d_retry);
    }
    if (!uncomp_items.empty()) {
        if (hipMemcpyAsync(d_uncomp_items, uncomp_items.data(),
                           uncomp_items.size() * sizeof(ReduceWorkItem), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
        const uint32_t g = std::min<uint32_t>(static_cast<uint32_t>(uncomp_items.size()), 2048u);
        FixedCompCountUncompKernel<1><<<g, 256, 0, stream>>>(
            c.d_segs, c.d_payload, c.d_valid_bits, d_uncomp_items,
            static_cast<uint32_t>(uncomp_items.size()), 0LL, has_filter_ne, filter_ne_val, nullptr,
            d_table, cap - 1u, nullptr, 0u, 0u, d_null, d_retry);
    }

    FixedCompCountHistKernel<<<1024, 256, 0, stream>>>(d_table, cap, d_hist);
    uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
    uint64_t *h_null = reinterpret_cast<uint64_t *>(sc.h_meta() + 576u);
    uint64_t *h_sent = reinterpret_cast<uint64_t *>(sc.h_meta() + 640u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_null, d_null, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_sent, &d_table[cap].count, sizeof(uint64_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (*h_retry != 0u) return 1;

    const uint64_t total_null = host_null_cnt + *h_null;
    const uint64_t sent_val = *h_sent;
    uint64_t total_groups = 0ULL;
    uint64_t min_thresh = 1ULL;
    for (int b = 63; b >= 0; --b) {
        total_groups += h_hist[b];
        const uint64_t lo_b = (b == 0) ? 1ULL : (1ULL << b);
        const uint64_t extra =
            ((sent_val >= lo_b) ? 1ULL : 0ULL) + ((total_null >= lo_b) ? 1ULL : 0ULL);
        if (total_groups + extra >= window) {
            min_thresh = lo_b;
            break;
        }
    }

    uint32_t cand_cnt = 0u;
    if (total_groups > 0ULL) {
        FixedCompCountCollectKernel<<<1024, 256, 0, stream>>>(
            d_table, cap, min_thresh, d_cands, d_cand_cnt);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&cand_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (cand_cnt > kFixedCompMaxCands) {
            uint32_t hi_cnt = 0u;
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            FixedCompCountCollectKernel<<<1024, 256, 0, stream>>>(
                d_table, cap, min_thresh + 1ULL, d_cands, d_cand_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&hi_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            const uint64_t extra_hi = ((sent_val >= min_thresh + 1ULL) ? 1ULL : 0ULL) +
                                      ((total_null >= min_thresh + 1ULL) ? 1ULL : 0ULL);
            if (hi_cnt + extra_hi >= window && hi_cnt <= kFixedCompMaxCands) cand_cnt = hi_cnt;
            else return 1;
        }
    }

    std::vector<FixedCountRow> rows;
    rows.reserve(static_cast<size_t>(cand_cnt) + 2u);
    if (cand_cnt > 0u) {
        rows.resize(cand_cnt);
        if (hipMemcpyAsync(rows.data(), d_cands,
                           static_cast<size_t>(cand_cnt) * sizeof(FixedCountRow),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
    }
    if (sent_val > 0ULL) {
        rows.push_back({static_cast<int64_t>(kFixedCompEmptyMask), sent_val, 0, 0});
    }
    if (total_null > 0ULL) rows.push_back({0, total_null, 1, 0});
    return emit_sorted_rows(rows);
}

void WarmupFixedCompModule(hipStream_t stream) {
    WarmupFixedCompNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
    WarmupFixedCompUploadModule(stream);
    WarmupFixedCompTzdbUploadModule(stream);
    WarmupFixedCompUnpackModule(stream);
}

} // namespace tenzza::storage::internal
