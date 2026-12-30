// SPDX-License-Identifier: Apache-2.0
// Native zero-copy Tenzza Primitive 1 (Gather: flat, store-ref fixed/comp/varchar)
// plus span-fill and row-id composition helpers.
// Portable across NVIDIA and AMD ROCm HIP via tenzza::runtime::prim and hip* wrappers.

#include "runtime/primitives_internal.hpp"
#include "runtime/prim_compat.hpp"
#include "storage/column_store_internal.hpp"
#include "storage/fixed_comp_cursor.hpp"
#include "runtime/device_table.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace tenzza::runtime::prim_core {
namespace {

struct RowSpanU32 {
    uint32_t row_start;
    uint32_t out_off;
    uint32_t len;
};

__launch_bounds__(256)
__global__ void FillSpansU32Kernel(const RowSpanU32 *__restrict__ spans, uint32_t num_spans,
                                   uint64_t total_rows, uint32_t *__restrict__ d_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t hint = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total_rows;
         i += stride) {
        const uint32_t idx = static_cast<uint32_t>(i);
        uint32_t sp_i = hint;
        if (sp_i >= num_spans || idx < spans[sp_i].out_off ||
            idx >= spans[sp_i].out_off + spans[sp_i].len) {
            uint32_t lo = 0u;
            uint32_t hi = num_spans;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (spans[mid].out_off <= idx) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            sp_i = lo;
            hint = lo;
        }
        const RowSpanU32 sp = spans[sp_i];
        d_out[i] = sp.row_start + (idx - sp.out_off);
    }
}

__launch_bounds__(256)
__global__ void ComposeRowIdsKernel(const int32_t *__restrict__ base_ids, uint64_t base_n,
                                    const int32_t *__restrict__ gather_ids, uint64_t out_n,
                                    uint8_t allow_null_sentinel, int32_t *__restrict__ out_ids,
                                    uint32_t *__restrict__ d_oob) {
    uint32_t local_oob = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < out_n; row += stride) {
        const int32_t g = gather_ids[row];
        if (allow_null_sentinel != 0u && g < 0) {
            out_ids[row] = -1;
        } else if (g >= 0 && static_cast<uint64_t>(g) < base_n) {
            out_ids[row] =
                (base_ids != nullptr) ? base_ids[static_cast<uint64_t>(g)] : g;
        } else {
            out_ids[row] = -1;
            local_oob = 1u;
        }
    }
    if (local_oob != 0u) atomicOr(d_oob, 1u);
}

// ---------------------------------------------------------------------------
// Primitive 1: Gather (Fixed types + null-free fast path + gather_or_null + VARCHAR)
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ T LdgScalar(const T *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(p);
#else
    return *p;
#endif
}

template <>
__device__ __forceinline__ TenzzaI128 LdgScalar<TenzzaI128>(const TenzzaI128 *p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        const uint4 v = *reinterpret_cast<const uint4 *>(p);
        TenzzaI128 out{};
        out.lo = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32u);
        out.hi = static_cast<int64_t>(static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32u));
        return out;
    }
    return *p;
}

template <typename T>
__device__ __forceinline__ void Store4Coalesced(T *dst, uint64_t base_row, T v0, T v1, T v2, T v3) {
    if constexpr (sizeof(T) == 4u) {
        uint32_t b0, b1, b2, b3;
        std::memcpy(&b0, &v0, 4u);
        std::memcpy(&b1, &v1, 4u);
        std::memcpy(&b2, &v2, 4u);
        std::memcpy(&b3, &v3, 4u);
        *reinterpret_cast<uint4 *>(dst + base_row) = make_uint4(b0, b1, b2, b3);
    } else if constexpr (sizeof(T) == 8u) {
        uint64_t a0, a1, a2, a3;
        std::memcpy(&a0, &v0, 8u);
        std::memcpy(&a1, &v1, 8u);
        std::memcpy(&a2, &v2, 8u);
        std::memcpy(&a3, &v3, 8u);
        auto *p = reinterpret_cast<uint4 *>(dst + base_row);
        p[0] = make_uint4(static_cast<uint32_t>(a0), static_cast<uint32_t>(a0 >> 32u),
                          static_cast<uint32_t>(a1), static_cast<uint32_t>(a1 >> 32u));
        p[1] = make_uint4(static_cast<uint32_t>(a2), static_cast<uint32_t>(a2 >> 32u),
                          static_cast<uint32_t>(a3), static_cast<uint32_t>(a3 >> 32u));
    } else if constexpr (sizeof(T) == 2u) {
        uint16_t a0, a1, a2, a3;
        std::memcpy(&a0, &v0, 2u);
        std::memcpy(&a1, &v1, 2u);
        std::memcpy(&a2, &v2, 2u);
        std::memcpy(&a3, &v3, 2u);
        *reinterpret_cast<uint2 *>(dst + base_row) = make_uint2(
            static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16u),
            static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16u));
    } else if constexpr (sizeof(T) == 1u) {
        uint8_t a0, a1, a2, a3;
        std::memcpy(&a0, &v0, 1u);
        std::memcpy(&a1, &v1, 1u);
        std::memcpy(&a2, &v2, 1u);
        std::memcpy(&a3, &v3, 1u);
        *reinterpret_cast<uint32_t *>(dst + base_row) =
            static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 8u) |
            (static_cast<uint32_t>(a2) << 16u) | (static_cast<uint32_t>(a3) << 24u);
    } else {
        dst[base_row] = v0;
        dst[base_row + 1ULL] = v1;
        dst[base_row + 2ULL] = v2;
        dst[base_row + 3ULL] = v3;
    }
}

// Null-free fast gather for flat fixed-width columns (0 SMEM, 0 barriers, 0 dst_valid writes,
// vectorized int4 index loads & coalesced stores when 16B-aligned).
template <typename T>
__launch_bounds__(256)
__global__ void GatherFixedNullFreeKernel(const T *__restrict__ src_data, uint64_t src_rows,
                                          const int32_t *__restrict__ indices, uint64_t out_count,
                                          T *__restrict__ dst_data, uint32_t *__restrict__ d_oob) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;

    const bool aligned_vec =
        ((reinterpret_cast<uintptr_t>(indices) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_data) & 15u) == 0u);
    const uint64_t vec_quads = aligned_vec ? (out_count >> 2u) : 0ULL;
    const uint64_t vec_end = vec_quads << 2u;

    for (uint64_t q = tid; q < vec_quads; q += stride) {
        const int4 iv = reinterpret_cast<const int4 *>(indices)[q];
        auto fetch = [&](int32_t idx) -> T {
            if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                local_oob = 1u;
                return T{};
            }
            return LdgScalar(src_data + static_cast<uint64_t>(idx));
        };
        const T v0 = fetch(iv.x);
        const T v1 = fetch(iv.y);
        const T v2 = fetch(iv.z);
        const T v3 = fetch(iv.w);
        Store4Coalesced(dst_data, q << 2u, v0, v1, v2, v3);
    }
    for (uint64_t row = vec_end + tid; row < out_count; row += stride) {
        const int32_t idx = indices[row];
        if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
            dst_data[row] = T{};
            local_oob = 1u;
        } else {
            dst_data[row] = LdgScalar(src_data + static_cast<uint64_t>(idx));
        }
    }
    if (local_oob != 0u) atomicOr(d_oob, 1u);
}

template <typename T>
__global__ void GatherFixedKernel(const T *src_data, const uint64_t *src_valid, uint64_t src_rows,
                                  const int32_t *indices, uint64_t out_count,
                                  uint8_t allow_null_sentinel, T *dst_data, uint64_t *dst_valid,
                                  uint32_t *d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < out_count) {
            const int32_t idx = indices[row];
            if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                dst_data[row] = T{};
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else {
                const uint64_t uidx = static_cast<uint64_t>(idx);
                if (tenzza::runtime::prim::BitmaskRowValid(src_valid, uidx)) {
                    dst_data[row] = src_data[uidx];
                    valid_flag = 1u;
                } else {
                    dst_data[row] = T{};
                    local_null = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void GatherVarcharMetaKernel(const uint32_t *src_offsets, const uint32_t *src_lengths,
                                        const uint64_t *src_valid, uint64_t src_rows,
                                        uint64_t src_byte_count, const int32_t *indices,
                                        uint64_t out_count, uint8_t allow_null_sentinel,
                                        uint32_t *d_len_scratch, uint32_t *dst_lengths,
                                        uint64_t *dst_valid, uint32_t *d_flags,
                                        unsigned long long *d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    if (blockIdx.x == 0u && tid == 0u) d_len_scratch[out_count] = 0u;

    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    uint64_t thread_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        uint32_t len = 0u;
        if (row < out_count) {
            const int32_t idx = indices[row];
            if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else {
                const uint64_t uidx = static_cast<uint64_t>(idx);
                if (tenzza::runtime::prim::BitmaskRowValid(src_valid, uidx)) {
                    const uint32_t off = src_offsets[uidx];
                    bool ok_span = true;
                    if (src_lengths != nullptr) {
                        len = src_lengths[uidx];
                    } else {
                        const uint32_t end_off = src_offsets[uidx + 1u];
                        if (end_off < off) ok_span = false;
                        else len = end_off - off;
                    }
                    if (ok_span && src_byte_count > 0u &&
                        static_cast<uint64_t>(off) + static_cast<uint64_t>(len) > src_byte_count) {
                        ok_span = false;
                    }
                    if (!ok_span) {
                        len = 0u;
                        local_oob = 1u;
                    } else {
                        valid_flag = 1u;
                        thread_bytes += static_cast<uint64_t>(len);
                    }
                } else {
                    local_null = 1u;
                }
            }
            d_len_scratch[row] = len;
            if (dst_lengths != nullptr) dst_lengths[row] = len;
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    s_bytes[tid] = thread_bytes;
    __syncthreads();
    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_bytes[tid] += s_bytes[tid + stride];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
// Warp-cooperative coalesced flat byte copy for strings >= 16 bytes.
// Caller MUST invoke with all 32 lanes of each warp converged (warp-uniform loop condition).
__device__ __forceinline__ void WarpCooperativeFlatCopy(const uint8_t *flat_src, uint8_t *flat_dst,
                                                        uint32_t flat_len, bool need_warp_copy) {
    const uint32_t lane_id = threadIdx.x & 31u;
    uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, need_warp_copy);
    while (active_mask != 0u) {
        const int src_lane = __ffs(static_cast<int>(active_mask)) - 1;
        active_mask &= (active_mask - 1u);

        const unsigned long long s_addr = __shfl_sync(
            0xFFFFFFFFu, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(flat_src)),
            src_lane);
        const unsigned long long d_addr = __shfl_sync(
            0xFFFFFFFFu, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(flat_dst)),
            src_lane);
        const uint32_t n = __shfl_sync(0xFFFFFFFFu, flat_len, src_lane);

        const uint8_t *src_p = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(s_addr));
        uint8_t *dst_p = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d_addr));
        for (uint32_t j = lane_id; j < n; j += 32u) {
            dst_p[j] = __ldg(src_p + j);
        }
    }
}
#endif

__global__ void CopyVarcharGatherKernel(const uint8_t *src_chars, const uint32_t *src_offsets,
                                        const int32_t *indices, const uint32_t *dst_offsets,
                                        const uint32_t *dst_lengths, uint64_t out_count,
                                        uint8_t *dst_chars) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * blockDim.x;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + threadIdx.x;
        const uint8_t *flat_src = nullptr;
        uint8_t *flat_dst = nullptr;
        uint32_t flat_len = 0u;
        bool need_warp_copy = false;
        if (row < out_count) {
            const uint32_t len = dst_lengths[row];
            if (len > 0u) {
                const uint8_t *sp = src_chars + src_offsets[static_cast<uint64_t>(indices[row])];
                uint8_t *dp = dst_chars + dst_offsets[row];
                if (len < 16u) {
                    for (uint32_t k = 0u; k < len; ++k) dp[k] = __ldg(sp + k);
                } else {
                    flat_src = sp;
                    flat_dst = dp;
                    flat_len = len;
                    need_warp_copy = true;
                }
            }
        }
        WarpCooperativeFlatCopy(flat_src, flat_dst, flat_len, need_warp_copy);
    }
#else
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < out_count; row += stride) {
        const uint32_t len = dst_lengths[row];
        if (len == 0u) continue;
        const uint8_t *sp = src_chars + src_offsets[static_cast<uint64_t>(indices[row])];
        uint8_t *dp = dst_chars + dst_offsets[row];
        for (uint32_t k = 0u; k < len; ++k) dp[k] = sp[k];
    }
#endif
}

template <typename T>
int32_t DispatchGatherFixed(const TenzzaColumnView *src, const int32_t *d_indices,
                            uint64_t out_count, uint8_t allow_null_sentinel,
                            TenzzaColumnView *dst_out, int32_t device_id) {
    if (!dst_out->d_data || (src->row_count > 0u && !src->d_data)) return TENZZA_PRIM_ERR_INVALID_ARG;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    if (!d_flags) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const bool null_free =
        (src->d_valid_bits == nullptr && dst_out->d_valid_bits == nullptr &&
         allow_null_sentinel == 0u);
    if (null_free) {
        const uint64_t work_items = (out_count >= 1024ULL) ? ((out_count + 3ULL) >> 2u) : out_count;
        GatherFixedNullFreeKernel<T><<<GridBlocksFor(work_items), kBlockThreads, 0, stream>>>(
            static_cast<const T *>(src->d_data), src->row_count, d_indices, out_count,
            static_cast<T *>(dst_out->d_data), d_flags);
    } else {
        GatherFixedKernel<T><<<GridBlocksFor(out_count), kBlockThreads, 0, stream>>>(
            static_cast<const T *>(src->d_data), src->d_valid_bits, src->row_count, d_indices,
            out_count, allow_null_sentinel, static_cast<T *>(dst_out->d_data),
            dst_out->d_valid_bits, d_flags);
    }
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    if (h_flags[0] != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    dst_out->row_count = out_count;
    dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
}

int32_t DispatchGatherVarchar(const TenzzaColumnView *src, const int32_t *d_indices,
                              uint64_t out_count, uint8_t allow_null_sentinel,
                              TenzzaColumnView *dst_out, int32_t device_id) {
    if (!dst_out->d_offs || (src->row_count > 0u && !src->d_offs)) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (src->row_count > 0u && src->byte_count > 0u && !src->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (out_count >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    const size_t scan_count = static_cast<size_t>(out_count) + 1u;
    size_t len_bytes = 0u;
    if (MulOverflow(scan_count, sizeof(uint32_t), &len_bytes)) return TENZZA_PRIM_ERR_OVERFLOW;

    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, temp_bytes,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    size_t need = 0u;
    const size_t temp_alloc = AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    if (AddOverflow(AlignUp(len_bytes), temp_alloc, &need) ||
        AddOverflow(need, kScratchAlign * 2u, &need)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    struct VarcharMetaDev {
        uint32_t flags[2];
        unsigned long long total_bytes;
    };
    static_assert(sizeof(VarcharMetaDev) == 16u, "VarcharMetaDev layout");

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<VarcharMetaDev>(1u);
    uint32_t *d_len = ba.Alloc<uint32_t>(scan_count);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_meta || !d_len || !d_temp) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(VarcharMetaDev), stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(out_count);
    GatherVarcharMetaKernel<<<grid, kBlockThreads, 0, stream>>>(
        src->d_offs, src->d_lens, src->d_valid_bits, src->row_count, src->byte_count, d_indices,
        out_count, allow_null_sentinel, d_len, dst_out->d_lens, dst_out->d_valid_bits,
        d_meta->flags, &d_meta->total_bytes);
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    // Overlap ExclusiveSum with D2H metadata readback so empty-string gathers need only 1 sync.
    size_t exec_temp = temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_len, dst_out->d_offs, scan_count,
                                            stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    auto *h_meta = reinterpret_cast<VarcharMetaDev *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(VarcharMetaDev), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    if (h_meta->flags[0] != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta->total_bytes);
    if (total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    if (total_bytes > 0u) {
        if (!dst_out->d_data || !src->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;
        CopyVarcharGatherKernel<<<grid, kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(src->d_data), src->d_offs, d_indices, dst_out->d_offs,
            d_len, out_count, static_cast<uint8_t *>(dst_out->d_data));
        if (HipFail(hipGetLastError())) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    }

    dst_out->row_count = out_count;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = (h_meta->flags[1] != 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
}

// ---------------------------------------------------------------------------
// Resident GpuColumnStore Zero-Copy Unpack & Late-Materialization Gather
// ---------------------------------------------------------------------------

// Null-free fast gather from resident flat GpuFixedCol (0 SMEM, 0 barriers, vectorized).
template <typename DstT, bool RawBitsMode>
__launch_bounds__(256)
__global__ void GatherFromStoreFixedNullFreeKernel(const void *__restrict__ src_data,
                                                   uint8_t src_width, uint64_t src_rows,
                                                   const int32_t *__restrict__ indices_or_null,
                                                   uint64_t out_count, DstT *__restrict__ dst_data,
                                                   uint32_t *__restrict__ d_oob) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;

    auto read_one = [&](uint64_t uidx) -> DstT {
        if constexpr (RawBitsMode) {
            return LdgScalar(static_cast<const DstT *>(src_data) + uidx);
        } else {
            return static_cast<DstT>(
                tenzza::storage::internal::ReadFixedValDev(src_data, src_width, uidx));
        }
    };

    const bool dst_aligned = ((reinterpret_cast<uintptr_t>(dst_data) & 15u) == 0u);
    if (indices_or_null == nullptr) {
        const uint64_t vec_quads = (dst_aligned && out_count <= src_rows) ? (out_count >> 2u) : 0ULL;
        const uint64_t vec_end = vec_quads << 2u;
        for (uint64_t q = tid; q < vec_quads; q += stride) {
            const uint64_t b = q << 2u;
            Store4Coalesced(dst_data, b, read_one(b), read_one(b + 1ULL), read_one(b + 2ULL),
                            read_one(b + 3ULL));
        }
        for (uint64_t row = vec_end + tid; row < out_count; row += stride) {
            if (row >= src_rows) {
                dst_data[row] = DstT{};
                local_oob = 1u;
            } else {
                dst_data[row] = read_one(row);
            }
        }
    } else {
        const bool idx_aligned = ((reinterpret_cast<uintptr_t>(indices_or_null) & 15u) == 0u);
        const uint64_t vec_quads = (dst_aligned && idx_aligned) ? (out_count >> 2u) : 0ULL;
        const uint64_t vec_end = vec_quads << 2u;
        for (uint64_t q = tid; q < vec_quads; q += stride) {
            const int4 iv = reinterpret_cast<const int4 *>(indices_or_null)[q];
            auto fetch = [&](int32_t idx) -> DstT {
                if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                    local_oob = 1u;
                    return DstT{};
                }
                return read_one(static_cast<uint64_t>(idx));
            };
            Store4Coalesced(dst_data, q << 2u, fetch(iv.x), fetch(iv.y), fetch(iv.z), fetch(iv.w));
        }
        for (uint64_t row = vec_end + tid; row < out_count; row += stride) {
            const int32_t idx = indices_or_null[row];
            if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                dst_data[row] = DstT{};
                local_oob = 1u;
            } else {
                dst_data[row] = read_one(static_cast<uint64_t>(idx));
            }
        }
    }
    if (local_oob != 0u) atomicOr(d_oob, 1u);
}

// Null-free fast gather directly from GpuFixedCompCol using FixedCompSegmentCursor
// (0 SMEM, 0 PackBlockValidBits, 0 __syncthreads(), vectorized 4-wide index loads & stores).
template <typename DstT, bool RawBitsMode>
__launch_bounds__(256)
__global__ void GatherFromFixedCompCursorNullFreeKernel(
    tenzza::storage::internal::FixedCompCursorView fc,
    const int32_t *__restrict__ indices_or_null, uint64_t out_count,
    DstT *__restrict__ dst_data, uint32_t *__restrict__ d_flags) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    tenzza::storage::internal::FixedCompSegmentCursor cursor{};

    auto decode_one = [&](uint64_t uidx) -> DstT {
        if constexpr (RawBitsMode) {
            uint64_t raw = 0ULL;
            if (tenzza::storage::internal::ReadFixedCompRawWithCursor(fc, uidx, &cursor, raw)) {
                return static_cast<DstT>(raw);
            }
            local_null = 1u;
            return DstT{};
        } else {
            int64_t val = 0LL;
            if (tenzza::storage::internal::ReadFixedCompI64WithCursor(fc, uidx, &cursor, val)) {
                return static_cast<DstT>(val);
            }
            local_null = 1u;
            return DstT{};
        }
    };

    const bool dst_aligned = ((reinterpret_cast<uintptr_t>(dst_data) & 15u) == 0u);
    if (indices_or_null == nullptr) {
        const uint64_t vec_quads =
            (dst_aligned && out_count <= fc.total_rows) ? (out_count >> 2u) : 0ULL;
        const uint64_t vec_end = vec_quads << 2u;
        for (uint64_t q = tid; q < vec_quads; q += stride) {
            const uint64_t b = q << 2u;
            Store4Coalesced(dst_data, b, decode_one(b), decode_one(b + 1ULL), decode_one(b + 2ULL),
                            decode_one(b + 3ULL));
        }
        for (uint64_t row = vec_end + tid; row < out_count; row += stride) {
            if (row >= fc.total_rows) {
                dst_data[row] = DstT{};
                local_oob = 1u;
            } else {
                dst_data[row] = decode_one(row);
            }
        }
    } else {
        const bool idx_aligned = ((reinterpret_cast<uintptr_t>(indices_or_null) & 15u) == 0u);
        const uint64_t vec_quads = (dst_aligned && idx_aligned) ? (out_count >> 2u) : 0ULL;
        const uint64_t vec_end = vec_quads << 2u;
        for (uint64_t q = tid; q < vec_quads; q += stride) {
            const int4 iv = reinterpret_cast<const int4 *>(indices_or_null)[q];
            auto fetch = [&](int32_t idx) -> DstT {
                if (idx < 0 || static_cast<uint64_t>(idx) >= fc.total_rows) {
                    local_oob = 1u;
                    return DstT{};
                }
                return decode_one(static_cast<uint64_t>(idx));
            };
            Store4Coalesced(dst_data, q << 2u, fetch(iv.x), fetch(iv.y), fetch(iv.z), fetch(iv.w));
        }
        for (uint64_t row = vec_end + tid; row < out_count; row += stride) {
            const int32_t idx = indices_or_null[row];
            if (idx < 0 || static_cast<uint64_t>(idx) >= fc.total_rows) {
                dst_data[row] = DstT{};
                local_oob = 1u;
            } else {
                dst_data[row] = decode_one(static_cast<uint64_t>(idx));
            }
        }
    }

    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

template <typename DstT, bool RawBitsMode>
__global__ void GatherFromStoreFixedKernel(const void *__restrict__ src_data, uint8_t src_width,
                                           const uint8_t *__restrict__ src_valid_u8,
                                           uint64_t src_rows,
                                           const int32_t *__restrict__ indices_or_null,
                                           uint64_t out_count, uint8_t allow_null_sentinel,
                                           DstT *__restrict__ dst_data,
                                           uint64_t *__restrict__ dst_valid,
                                           uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < out_count) {
            uint64_t uidx = row;
            bool in_bounds = true;
            if (indices_or_null != nullptr) {
                const int32_t idx = indices_or_null[row];
                if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                    in_bounds = false;
                } else {
                    uidx = static_cast<uint64_t>(idx);
                }
            } else if (uidx >= src_rows) {
                in_bounds = false;
            }
            if (!in_bounds) {
                dst_data[row] = DstT{};
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else if (!src_valid_u8 || src_valid_u8[uidx] != 0u) {
                if (RawBitsMode) {
                    dst_data[row] = static_cast<const DstT *>(src_data)[uidx];
                } else {
                    const int64_t v =
                        tenzza::storage::internal::ReadFixedValDev(src_data, src_width, uidx);
                    dst_data[row] = static_cast<DstT>(v);
                }
                valid_flag = 1u;
            } else {
                dst_data[row] = DstT{};
                local_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

// Direct zero-decompress gather from GpuFixedCompCol using shared FixedCompSegmentCursor.
// Supports all FixedComp segment encodings (CONST_ALL_NULL, CONST_VAL, UNCOMPRESSED, RLE,
// BITPACKED), sequential or indexed access, exact output width/raw bits, and allow_null_sentinel.
template <typename DstT, bool RawBitsMode>
__global__ void GatherFromFixedCompCursorKernel(
    tenzza::storage::internal::FixedCompCursorView fc,
    const int32_t *__restrict__ indices_or_null, uint64_t out_count,
    uint8_t allow_null_sentinel, DstT *__restrict__ dst_data,
    uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    tenzza::storage::internal::FixedCompSegmentCursor cursor{};

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < out_count) {
            uint64_t uidx = row;
            bool in_bounds = true;
            if (indices_or_null != nullptr) {
                const int32_t idx = indices_or_null[row];
                if (idx < 0 || static_cast<uint64_t>(idx) >= fc.total_rows) {
                    in_bounds = false;
                } else {
                    uidx = static_cast<uint64_t>(idx);
                }
            } else if (uidx >= fc.total_rows) {
                in_bounds = false;
            }
            if (!in_bounds) {
                dst_data[row] = DstT{};
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else if constexpr (RawBitsMode) {
                uint64_t raw = 0ULL;
                if (tenzza::storage::internal::ReadFixedCompRawWithCursor(
                        fc, uidx, &cursor, raw)) {
                    dst_data[row] = static_cast<DstT>(raw);
                    valid_flag = 1u;
                } else {
                    dst_data[row] = DstT{};
                    local_null = 1u;
                }
            } else {
                int64_t val = 0LL;
                if (tenzza::storage::internal::ReadFixedCompI64WithCursor(
                        fc, uidx, &cursor, val)) {
                    dst_data[row] = static_cast<DstT>(val);
                    valid_flag = 1u;
                } else {
                    dst_data[row] = DstT{};
                    local_null = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

template <typename DstT, bool RawBitsMode>
int32_t DispatchGatherFixedFromStore(const TenzzaColumnView *src, const int32_t *d_indices,
                                     uint64_t out_count, uint8_t allow_null_sentinel,
                                     TenzzaColumnView *dst_out, int32_t device_id) {
    if (device_id != 0 || !dst_out->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint64_t ref_rows = (src->store_table_rows != 0u) ? src->store_table_rows : src->row_count;
    if (d_indices == nullptr && out_count > ref_rows) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;

    TenzzaColKey ck{src->store_table_hash, ref_rows, src->store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(ck);
    if (!entry) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;

    // Zero-decompress FixedCompSegmentCursor gather avoids materializing full-column flat
    // copies in VRAM (zero MRU flat cache). Only huge DELTA_FOR columns (> 64K rows) fall back
    // to ephemeral warp-parallel unpack via ResolveFixedColView.
    bool use_direct_comp = false;
    tenzza::storage::internal::FixedCompCursorView cursor_view{};
    std::shared_ptr<tenzza::storage::internal::GpuFixedCol> flat;
    if (entry->layout == TENZZA_COL_FIXED && entry->fixed) {
        flat = entry->fixed;
    } else if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp) {
        flat = tenzza::storage::internal::Store().GetLazyFlat(entry);
        if (!flat && (!RawBitsMode || entry->fixed_comp->src_width == sizeof(DstT))) {
            const bool allow_delta_for = (out_count <= 65536ULL);
            if (tenzza::storage::internal::TryBuildFixedCompCursorView(
                    entry->fixed_comp, cursor_view, allow_delta_for)) {
                use_direct_comp = true;
            }
        }
        if (!flat && !use_direct_comp) {
            // Resolve BEFORE acquiring ArenaPool slot to obey strict lock ordering.
            flat = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        }
    } else {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    if (!use_direct_comp) {
        if (!flat || !flat->d_data) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (RawBitsMode && flat->width != sizeof(DstT)) return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    if (!d_flags) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const bool null_free_dst =
        (src->d_valid_bits == nullptr && dst_out->d_valid_bits == nullptr &&
         allow_null_sentinel == 0u);
    const uint64_t fast_work = (out_count >= 1024ULL) ? ((out_count + 3ULL) >> 2u) : out_count;
    if (use_direct_comp) {
        if (null_free_dst) {
            GatherFromFixedCompCursorNullFreeKernel<DstT, RawBitsMode>
                <<<GridBlocksFor(fast_work), kBlockThreads, 0, stream>>>(
                    cursor_view, d_indices, out_count, static_cast<DstT *>(dst_out->d_data),
                    d_flags);
        } else {
            GatherFromFixedCompCursorKernel<DstT, RawBitsMode>
                <<<GridBlocksFor(out_count), kBlockThreads, 0, stream>>>(
                    cursor_view, d_indices, out_count, allow_null_sentinel,
                    static_cast<DstT *>(dst_out->d_data), dst_out->d_valid_bits, d_flags);
        }
    } else if (null_free_dst && flat->d_valid == nullptr) {
        GatherFromStoreFixedNullFreeKernel<DstT, RawBitsMode>
            <<<GridBlocksFor(fast_work), kBlockThreads, 0, stream>>>(
                flat->d_data, flat->width, flat->rows, d_indices, out_count,
                static_cast<DstT *>(dst_out->d_data), d_flags);
    } else {
        GatherFromStoreFixedKernel<DstT, RawBitsMode>
            <<<GridBlocksFor(out_count), kBlockThreads, 0, stream>>>(
                flat->d_data, flat->width, flat->d_valid, flat->rows, d_indices, out_count,
                allow_null_sentinel, static_cast<DstT *>(dst_out->d_data), dst_out->d_valid_bits,
                d_flags);
    }
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    if (h_flags[0] != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    dst_out->row_count = out_count;
    dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
}

__global__ void GatherStoreVarcharMetaKernel(tenzza::storage::internal::FlexStrColDev scol,
                                             uint64_t src_rows,
                                             const int32_t *__restrict__ indices_or_null,
                                             uint64_t out_count, uint8_t allow_null_sentinel,
                                             uint32_t *__restrict__ d_len_scratch,
                                             uint32_t *__restrict__ dst_lengths,
                                             uint64_t *__restrict__ dst_valid,
                                             uint32_t *__restrict__ d_flags,
                                             unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    if (d_len_scratch != nullptr && blockIdx.x == 0u && tid == 0u) {
        d_len_scratch[out_count] = 0u;
    }

    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    uint64_t thread_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        uint32_t len = 0u;
        if (row < out_count) {
            uint64_t uidx = row;
            bool in_bounds = true;
            if (indices_or_null != nullptr) {
                const int32_t idx = indices_or_null[row];
                if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                    in_bounds = false;
                } else {
                    uidx = static_cast<uint64_t>(idx);
                }
            } else if (uidx >= src_rows) {
                in_bounds = false;
            }
            if (!in_bounds) {
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const auto sp =
                    tenzza::storage::internal::ReadFlexStrRowDev(scol, uidx, sym, slen);
                if (sp.is_null != 0u) {
                    local_null = 1u;
                } else {
                    len = tenzza::storage::internal::VNativeRowDecodedLenDev(sp, slen);
                    valid_flag = 1u;
                    thread_bytes += static_cast<uint64_t>(len);
                }
            }
            if (d_len_scratch != nullptr) d_len_scratch[row] = len;
            if (dst_lengths != nullptr) dst_lengths[row] = len;
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    s_bytes[tid] = thread_bytes;
    __syncthreads();
    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_bytes[tid] += s_bytes[tid + stride];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void CopyStoreVarcharKernel(tenzza::storage::internal::FlexStrColDev scol,
                                       uint64_t src_rows,
                                       const int32_t *__restrict__ indices_or_null,
                                       const uint32_t *__restrict__ dst_offsets,
                                       const uint32_t *__restrict__ dst_lengths,
                                       uint64_t out_count, uint8_t *__restrict__ dst_chars) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * blockDim.x;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + threadIdx.x;
        const uint8_t *flat_src = nullptr;
        uint8_t *flat_dst = nullptr;
        uint32_t flat_len = 0u;
        bool need_warp_copy = false;
        if (row < out_count) {
            const uint32_t len = dst_lengths[row];
            if (len > 0u) {
                const uint64_t uidx = (indices_or_null != nullptr)
                                          ? static_cast<uint64_t>(indices_or_null[row])
                                          : row;
                if (uidx < src_rows) {
                    const uint64_t *sym = nullptr;
                    const uint8_t *slen = nullptr;
                    const auto sp =
                        tenzza::storage::internal::ReadFlexStrRowDev(scol, uidx, sym, slen);
                    if (sp.is_null == 0u && sp.len > 0u && sp.ptr != nullptr) {
                        const uint32_t dst_off = dst_offsets[row];
                        if (sp.is_fsst != 0u) {
                            (void)tenzza::storage::internal::VNativeRowCopyBytesDev(
                                sp, sym, slen, dst_chars, dst_off);
                        } else if (sp.len < 16u) {
                            uint8_t *dp = dst_chars + dst_off;
                            const uint8_t *src_p = sp.ptr;
                            for (uint32_t j = 0u; j < sp.len; ++j) {
                                dp[j] = __ldg(src_p + j);
                            }
                        } else {
                            flat_src = sp.ptr;
                            flat_dst = dst_chars + dst_off;
                            flat_len = sp.len;
                            need_warp_copy = true;
                        }
                    }
                }
            }
        }
        WarpCooperativeFlatCopy(flat_src, flat_dst, flat_len, need_warp_copy);
    }
#else
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < out_count; row += stride) {
        const uint32_t len = dst_lengths[row];
        if (len == 0u) continue;
        const uint64_t uidx =
            (indices_or_null != nullptr) ? static_cast<uint64_t>(indices_or_null[row]) : row;
        if (uidx >= src_rows) continue;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = tenzza::storage::internal::ReadFlexStrRowDev(scol, uidx, sym, slen);
        (void)tenzza::storage::internal::VNativeRowCopyBytesDev(sp, sym, slen, dst_chars,
                                                              dst_offsets[row]);
    }
#endif
}

int32_t DispatchGatherVarcharFromStore(const TenzzaColumnView *src, const int32_t *d_indices,
                                       uint64_t out_count, uint8_t allow_null_sentinel,
                                       TenzzaColumnView *dst_out, int32_t device_id) {
    if (device_id != 0) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint64_t ref_rows = (src->store_table_rows != 0u) ? src->store_table_rows : src->row_count;
    if (d_indices == nullptr && out_count > ref_rows) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    if (dst_out->d_data != nullptr && dst_out->d_offs == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (out_count >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    TenzzaColKey ck{src->store_table_hash, ref_rows, src->store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(ck);
    if (!entry) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    const auto scol = tenzza::storage::internal::MakeFlexStrColDev(entry.get());
    if (scol.kind == 0) return TENZZA_PRIM_ERR_INVALID_ARG;

    const bool need_offsets = (dst_out->d_offs != nullptr);
    const size_t scan_count = static_cast<size_t>(out_count) + 1u;
    size_t len_bytes = 0u;
    if (need_offsets && MulOverflow(scan_count, sizeof(uint32_t), &len_bytes)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    size_t temp_bytes = 0u;
    if (need_offsets && HipFail(tenzza::runtime::prim::ExclusiveSum(
                            nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
                            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    size_t need = 0u;
    const size_t temp_alloc =
        need_offsets ? AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes) : 0u;
    if (AddOverflow(need_offsets ? AlignUp(len_bytes) : 0u, temp_alloc, &need) ||
        AddOverflow(need, kScratchAlign * 2u, &need)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    struct VarcharMetaDev {
        uint32_t flags[2];
        unsigned long long total_bytes;
    };
    static_assert(sizeof(VarcharMetaDev) == 16u, "VarcharMetaDev layout");

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<VarcharMetaDev>(1u);
    uint32_t *d_len = need_offsets ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    void *d_temp = need_offsets ? ba.AllocBytes(temp_alloc) : nullptr;
    if (!d_meta || (need_offsets && (!d_len || !d_temp))) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(VarcharMetaDev), stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(out_count);
    GatherStoreVarcharMetaKernel<<<grid, kBlockThreads, 0, stream>>>(
        scol, ref_rows, d_indices, out_count, allow_null_sentinel, d_len, dst_out->d_lens,
        dst_out->d_valid_bits, d_meta->flags, &d_meta->total_bytes);
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    // Overlap ExclusiveSum with D2H metadata readback so Mode A probe & empty results need 1 sync.
    if (need_offsets) {
        size_t exec_temp = temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_len, dst_out->d_offs,
                                                scan_count, stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    }

    auto *h_meta = reinterpret_cast<VarcharMetaDev *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(VarcharMetaDev), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    if (h_meta->flags[0] != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta->total_bytes);
    if (total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    // Mode A (probe): dst_out->data == nullptr returns exact byte_count (offsets already synced).
    if (dst_out->d_data == nullptr) {
        dst_out->row_count = out_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = (h_meta->flags[1] != 0u) ? 1u : 0u;
        return TENZZA_PRIM_OK;
    }

    // Mode B (copy): require dst_out->byte_count >= total_bytes; if undersized, report exact
    // required byte_count in dst_out->byte_count and return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS.
    if (total_bytes > dst_out->byte_count) {
        dst_out->row_count = out_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = (h_meta->flags[1] != 0u) ? 1u : 0u;
        return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    }

    if (total_bytes > 0u) {
        CopyStoreVarcharKernel<<<grid, kBlockThreads, 0, stream>>>(
            scol, ref_rows, d_indices, dst_out->d_offs, d_len, out_count,
            static_cast<uint8_t *>(dst_out->d_data));
        if (HipFail(hipGetLastError())) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    }

    dst_out->row_count = out_count;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = (h_meta->flags[1] != 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
}

} // namespace
} // namespace tenzza::runtime::prim_core

// ============================================================================
// Pure-C ABI Exports (ABI Version, Gather, Span Fill & Row-ID Composition)
// ============================================================================

extern "C" uint32_t tenzza_prim_abi_version(void) {
    return TENZZA_PRIMITIVES_ABI_VERSION;
}

extern "C" int32_t tenzza_prim_gather(const TenzzaColumnView *src, const int32_t *d_indices,
                                      uint64_t out_count, uint8_t allow_null_sentinel,
                                      TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    if (!src || !dst_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    const bool src_is_flat = (src->storage_kind == TENZZA_STORAGE_FLAT);
    const bool src_is_store_ref =
        (src->storage_kind == TENZZA_STORAGE_FIXED_COMP_REF ||
         src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    if ((!src_is_flat && !src_is_store_ref) ||
        dst_out->storage_kind != TENZZA_STORAGE_FLAT || src->dtype != dst_out->dtype) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    const auto dtype = static_cast<TenzzaDType>(src->dtype);
    if ((dtype != TENZZA_DTYPE_VARCHAR && tenzza::runtime::table::DTypeByteWidth(dtype) == 0u) ||
        (src_is_store_ref && dtype == TENZZA_DTYPE_I128)) {
        return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    if (out_count == 0u) {
        if (dtype == TENZZA_DTYPE_VARCHAR) {
            if (dst_out->d_offs != nullptr) {
                DefaultStreamFence fence;
                auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u,
                                                               device_id);
                if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
                if (!fence.Wait(sc.stream(), device_id) ||
                    HipFail(hipMemsetAsync(dst_out->d_offs, 0, sizeof(uint32_t), sc.stream()))) {
                    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                }
            }
            dst_out->byte_count = 0u;
        }
        dst_out->row_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }

    if (src_is_store_ref) {
        switch (dtype) {
        case TENZZA_DTYPE_I8:
            return DispatchGatherFixedFromStore<int8_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_I16:
            return DispatchGatherFixedFromStore<int16_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_I32:
            return DispatchGatherFixedFromStore<int32_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_I64:
            return DispatchGatherFixedFromStore<int64_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_U8:
        case TENZZA_DTYPE_BOOL:
            return DispatchGatherFixedFromStore<uint8_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_U16:
            return DispatchGatherFixedFromStore<uint16_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_U32:
            return DispatchGatherFixedFromStore<uint32_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_U64:
            return DispatchGatherFixedFromStore<uint64_t, false>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_F32:
            return DispatchGatherFixedFromStore<uint32_t, true>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_F64:
            return DispatchGatherFixedFromStore<uint64_t, true>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        case TENZZA_DTYPE_VARCHAR:
            return DispatchGatherVarcharFromStore(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
        default:
            return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }
    }

    if (!d_indices) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (src->row_count == 0u && allow_null_sentinel == 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    switch (dtype) {
    case TENZZA_DTYPE_I8: return DispatchGatherFixed<int8_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_I16: return DispatchGatherFixed<int16_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_I32: return DispatchGatherFixed<int32_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_I64: return DispatchGatherFixed<int64_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_I128: return DispatchGatherFixed<TenzzaI128>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: return DispatchGatherFixed<uint8_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_U16: return DispatchGatherFixed<uint16_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_U32: return DispatchGatherFixed<uint32_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_U64: return DispatchGatherFixed<uint64_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_F32: return DispatchGatherFixed<float>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_F64: return DispatchGatherFixed<double>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TENZZA_DTYPE_VARCHAR: return DispatchGatherVarchar(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    default: return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_prim_fill_spans_u32(
    const uint32_t *h_starts, const uint32_t *h_out_offs, const uint32_t *h_lens,
    uint32_t num_spans, uint64_t total_rows, uint32_t *d_out, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (total_rows == 0ULL || num_spans == 0u) return TENZZA_PRIM_OK;
    if (!h_starts || !h_out_offs || !h_lens || !d_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (total_rows > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    const size_t spans_bytes = static_cast<size_t>(num_spans) * sizeof(RowSpanU32);
    const size_t need_dev = AlignUp(spans_bytes);
    const size_t need_host = AlignUp(spans_bytes, 64u);

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    auto *h_stage = reinterpret_cast<RowSpanU32 *>(sc.h_meta());
    for (uint32_t s = 0u; s < num_spans; ++s) {
        h_stage[s] = RowSpanU32{h_starts[s], h_out_offs[s], h_lens[s]};
    }
    auto *d_spans = reinterpret_cast<RowSpanU32 *>(sc.d_base());
    if (HipFail(hipMemcpyAsync(d_spans, h_stage, spans_bytes, hipMemcpyHostToDevice, stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    FillSpansU32Kernel<<<GridBlocksFor(total_rows), kBlockThreads, 0, stream>>>(
        d_spans, num_spans, total_rows, d_out);
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_PRIM_OK;
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_prim_compose_row_ids(
    const int32_t *base_ids, uint64_t base_n, const int32_t *gather_ids, uint64_t out_n,
    uint8_t allow_null_sentinel, int32_t *out_ids, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (out_n == 0ULL) return TENZZA_PRIM_OK;
    if (!gather_ids || !out_ids) return TENZZA_PRIM_ERR_INVALID_ARG;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                   kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    auto *d_oob = reinterpret_cast<uint32_t *>(sc.d_base());
    auto *h_oob = reinterpret_cast<uint32_t *>(sc.h_meta());
    *h_oob = 0u;
    if (HipFail(hipMemsetAsync(d_oob, 0, sizeof(uint32_t), stream))) {
        (void)hipStreamSynchronize(stream);
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    ComposeRowIdsKernel<<<GridBlocksFor(out_n), kBlockThreads, 0, stream>>>(
        base_ids, base_n, gather_ids, out_n, allow_null_sentinel, out_ids, d_oob);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_oob, d_oob, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        (void)hipStreamSynchronize(stream);
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    if (*h_oob != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    return TENZZA_PRIM_OK;
}
