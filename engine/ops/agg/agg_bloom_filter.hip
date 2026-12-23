// SPDX-License-Identifier: Apache-2.0
// Variant A7 Stage 1: 2-Level Blocked Bloom Heavy-Hitter Filter and Singleton Exact Completion.

#include "ops/agg/agg_bloom_device_helpers.hpp"

namespace tenzza::agg {
namespace {

__device__ __forceinline__ void BloomStreamStoreU32(uint32_t *ptr, uint32_t val) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    __stcs(ptr, val);
#else
    *ptr = val;
#endif
}

// Register-hoisted fixed-key column reader for Bloom loops (avoids per-row SMEM descriptor
// reloads across global atomicOr instructions while keeping full generic fallback).
struct BloomFastFixedCol {
    const void *data;
    uint8_t fast_kind; // 1=I64(8B), 2=U64(8B), 3=I32(4B), 4=U32(4B), 5=I64(4B), 6=U64(4B), 7=I64(2B), 8=I64(1B), 0=generic
};

__device__ __forceinline__ BloomFastFixedCol MakeBloomFastFixedCol(const GaggDeviceCol &col) {
    BloomFastFixedCol fc{col.data, 0u};
    if (col.has_nulls != 0u || col.data == nullptr) return fc;
    if (col.fixed_width == 0u || col.fixed_width == 8u) {
        if (col.dtype == TENZZA_DTYPE_I64) fc.fast_kind = 1u;
        else if (col.dtype == TENZZA_DTYPE_U64) fc.fast_kind = 2u;
    }
    if (fc.fast_kind == 0u && (col.fixed_width == 0u || col.fixed_width == 4u)) {
        if (col.dtype == TENZZA_DTYPE_I32) fc.fast_kind = 3u;
        else if (col.dtype == TENZZA_DTYPE_U32) fc.fast_kind = 4u;
        else if (col.dtype == TENZZA_DTYPE_I64 && col.fixed_width == 4u) fc.fast_kind = 5u;
        else if (col.dtype == TENZZA_DTYPE_U64 && col.fixed_width == 4u) fc.fast_kind = 6u;
    }
    if (fc.fast_kind == 0u && col.dtype == TENZZA_DTYPE_I64) {
        if (col.fixed_width == 2u) fc.fast_kind = 7u;
        else if (col.fixed_width == 1u) fc.fast_kind = 8u;
    }
    return fc;
}

__device__ __forceinline__ uint64_t BloomLoadFastKey64(const BloomFastFixedCol &fc,
                                                       const GaggDeviceCol &col, uint32_t r) {
    if (fc.fast_kind == 1u) {
        return StreamLoadU64(static_cast<const uint64_t *>(fc.data) + r) ^ 0x8000000000000000ULL;
    }
    if (fc.fast_kind == 2u) {
        return StreamLoadU64(static_cast<const uint64_t *>(fc.data) + r);
    }
    if (fc.fast_kind == 3u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r) ^
                                     0x80000000u);
    }
    if (fc.fast_kind == 4u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r));
    }
    if (fc.fast_kind == 5u) {
        const uint32_t raw = StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r);
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(raw))) ^
               0x8000000000000000ULL;
    }
    if (fc.fast_kind == 6u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r));
    }
    if (fc.fast_kind == 7u) {
        const uint16_t raw = static_cast<const uint16_t *>(fc.data)[r];
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(raw))) ^
               0x8000000000000000ULL;
    }
    if (fc.fast_kind == 8u) {
        const uint8_t raw = static_cast<const uint8_t *>(fc.data)[r];
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(raw))) ^
               0x8000000000000000ULL;
    }
    return EncodeTotalOrderKey64Fixed(col, r);
}

// Branchless single-word 64-bit blocked Bloom bit-mask generators (zero bit overlap with up to
// 22-bit word index for 32 MiB L1 / 16 MiB L2 = 48 MiB L2-resident footprint):
// - L1 Stage 1: k=3 bits in ONE 64-bit word (optimal near-minimum FP rate at ~2.7 bits/key).
// - L2 (and Stage 2 cascade): 4 partitioned 16-bit sectors in ONE 64-bit word (4 guaranteed
//   distinct bits across [0..63], 0 false negatives for every key appearing >= 2x).
__device__ __forceinline__ void BloomWordAndMaskL1(uint64_t h64, uint32_t word_mask,
                                                   uint32_t &word_idx_out, uint64_t &mask_out) {
    word_idx_out = static_cast<uint32_t>(h64) & word_mask;
    const uint32_t b0 = static_cast<uint32_t>(h64 >> 22u) & 63u;
    const uint32_t b1 = static_cast<uint32_t>(h64 >> 28u) & 63u;
    const uint32_t b2 = static_cast<uint32_t>(h64 >> 34u) & 63u;
    mask_out = (1ULL << b0) | (1ULL << b1) | (1ULL << b2);
}

__device__ __forceinline__ void BloomWordAndMaskL2Part4(uint64_t h64, uint32_t word_mask,
                                                        uint32_t &word_idx_out,
                                                        uint64_t &mask_out) {
    word_idx_out = static_cast<uint32_t>(h64) & word_mask;
    const uint32_t b0 = static_cast<uint32_t>(h64 >> 22u) & 15u;
    const uint32_t b1 = 16u + (static_cast<uint32_t>(h64 >> 26u) & 15u);
    const uint32_t b2 = 32u + (static_cast<uint32_t>(h64 >> 30u) & 15u);
    const uint32_t b3 = 48u + (static_cast<uint32_t>(h64 >> 34u) & 15u);
    mask_out = (1ULL << b0) | (1ULL << b1) | (1ULL << b2) | (1ULL << b3);
}

__device__ __forceinline__ uint64_t BloomLevel2Hash(uint64_t h64) {
    return SplitMix64(h64 ^ 0xD6E8FEB86659FD93ULL);
}

template <int kHashMode, bool kStage2>
__device__ __forceinline__ uint64_t BloomHashFixedRow(const BloomFastFixedCol &fc0,
                                                      const GaggDeviceCol &col0,
                                                      const BloomFastFixedCol &fc1,
                                                      const GaggDeviceCol &col1, uint32_t r) {
    uint64_t h64 = 0ULL;
    if constexpr (kHashMode == 1) {
        h64 = SplitMix64(BloomLoadFastKey64(fc0, col0, r));
    } else if constexpr (kHashMode == 2) {
        const uint64_t hi =
            static_cast<uint64_t>(static_cast<uint32_t>(BloomLoadFastKey64(fc0, col0, r)));
        const uint64_t lo =
            static_cast<uint64_t>(static_cast<uint32_t>(BloomLoadFastKey64(fc1, col1, r)));
        h64 = SplitMix64((hi << 32u) | lo);
    } else {
        const uint64_t k0 = BloomLoadFastKey64(fc0, col0, r);
        const uint64_t k1 = BloomLoadFastKey64(fc1, col1, r);
        h64 = SplitMix64(k0 ^ (k1 * 0x9E3779B97F4A7C15ULL));
    }
    if constexpr (kStage2) {
        h64 = SplitMix64(h64 ^ kBloomStage2Seed);
    }
    return h64;
}

// Single-word 64-bit AtomicOrU64 guarantees ZERO false negatives for every key appearing >= 2x!
// Uses streaming column loads (__ldcs), register-hoisted key pointers, and 2x-unrolled atomic
// MLP for fixed keys while keeping the 32+16 MiB (48 MiB) Bloom buffers comfortably L2-resident.
// kHashMode: 0 = generic cursor hash, 1 = single fixed64, 2 = packed pair32, 3 = 2-key fixed128.
template <int kHashMode, bool kStage2 = false>
__launch_bounds__(256)
__global__ void A7BloomBuild2LevelKernel(const GaggKeySet *__restrict__ d_keys,
                                         const uint64_t *__restrict__ global_filter,
                                         const uint32_t *__restrict__ d_active_rows_or_null,
                                         uint64_t num_rows, uint32_t l1_word_mask,
                                         uint32_t l2_word_mask, uint8_t skip_l2_precheck,
                                         uint64_t *__restrict__ d_bloom1,
                                         uint64_t *__restrict__ d_bloom2) {
    __shared__ std::conditional_t<kHashMode == 0, VNativeSegSmemPod, uint32_t> s_vn1;
    __shared__ const GaggFlexVarcharRef *s_vn1_fref;
    __shared__ std::conditional_t<kHashMode != 0, GaggDeviceCol, uint32_t> s_kcol0;
    __shared__ std::conditional_t<(kHashMode == 2 || kHashMode == 3), GaggDeviceCol, uint32_t>
        s_kcol1;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        if constexpr (kHashMode == 0) {
            InitSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1);
        } else {
            s_vn1_fref = nullptr;
            s_kcol0 = d_keys->cols[0];
            if constexpr (kHashMode == 2 || kHashMode == 3) {
                s_kcol1 = d_keys->cols[1];
            }
        }
    }
    __syncthreads();
    (void)s_vn1;
    (void)s_vn1_fref;
    (void)s_kcol0;
    (void)s_kcol1;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    if constexpr (kHashMode != 0) {
        const BloomFastFixedCol fc0 = MakeBloomFastFixedCol(s_kcol0);
        BloomFastFixedCol fc1{nullptr, 0u};
        const GaggDeviceCol *col1_ptr = &s_kcol0;
        if constexpr (kHashMode == 2 || kHashMode == 3) {
            fc1 = MakeBloomFastFixedCol(s_kcol1);
            col1_ptr = &s_kcol1;
        }
        const GaggDeviceCol &col1_ref = *col1_ptr;
        if (skip_l2_precheck != 0u && global_filter == nullptr &&
            d_active_rows_or_null == nullptr) {
            constexpr uint64_t kStep4 = static_cast<uint64_t>(kBlockThreads) * 4ULL;
            for (uint64_t base = row_begin; base < row_end; base += kStep4) {
                uint64_t h[4];
                uint32_t w1[4];
                uint64_t m1[4];
                bool v[4];
#pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint64_t i = base + static_cast<uint64_t>(u) * kBlockThreads + tid;
                    v[u] = (i < row_end);
                    h[u] = 0ULL;
                    w1[u] = 0u;
                    m1[u] = 0ULL;
                    if (v[u]) {
                        h[u] = BloomHashFixedRow<kHashMode, kStage2>(
                            fc0, s_kcol0, fc1, col1_ref, static_cast<uint32_t>(i));
                        if constexpr (kStage2) {
                            BloomWordAndMaskL2Part4(h[u], l1_word_mask, w1[u], m1[u]);
                        } else {
                            BloomWordAndMaskL1(h[u], l1_word_mask, w1[u], m1[u]);
                        }
                    }
                }
                uint64_t oldv[4] = {0ULL, 0ULL, 0ULL, 0ULL};
#pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    if (v[u]) oldv[u] = AtomicOrU64(&d_bloom1[w1[u]], m1[u]);
                }
#pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    if (v[u] && (oldv[u] & m1[u]) == m1[u]) {
                        uint32_t w2 = 0u;
                        uint64_t m2 = 0ULL;
                        BloomWordAndMaskL2Part4(BloomLevel2Hash(h[u]), l2_word_mask, w2, m2);
                        (void)AtomicOrU64(&d_bloom2[w2], m2);
                    }
                }
            }
            return;
        }
        constexpr uint64_t kStep2 = static_cast<uint64_t>(kBlockThreads) * 2ULL;
        for (uint64_t base = row_begin; base < row_end; base += kStep2) {
            const uint64_t i0 = base + tid;
            const uint64_t i1 = i0 + kBlockThreads;
            bool v0 = (i0 < row_end);
            bool v1 = (i1 < row_end);
            uint32_t r0 = 0u;
            uint32_t r1 = 0u;
            if (v0) {
                r0 = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[i0])
                                           : static_cast<uint32_t>(i0);
                if (global_filter != nullptr && !RowIsValid(global_filter, r0)) v0 = false;
            }
            if (v1) {
                r1 = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[i1])
                                           : static_cast<uint32_t>(i1);
                if (global_filter != nullptr && !RowIsValid(global_filter, r1)) v1 = false;
            }
            uint64_t h0 = 0ULL;
            uint64_t h1 = 0ULL;
            uint32_t w1_0 = 0u;
            uint32_t w1_1 = 0u;
            uint64_t m1_0 = 0ULL;
            uint64_t m1_1 = 0ULL;
            if (v0) {
                h0 = BloomHashFixedRow<kHashMode, kStage2>(fc0, s_kcol0, fc1, col1_ref, r0);
                if constexpr (kStage2) {
                    BloomWordAndMaskL2Part4(h0, l1_word_mask, w1_0, m1_0);
                } else {
                    BloomWordAndMaskL1(h0, l1_word_mask, w1_0, m1_0);
                }
            }
            if (v1) {
                h1 = BloomHashFixedRow<kHashMode, kStage2>(fc0, s_kcol0, fc1, col1_ref, r1);
                if constexpr (kStage2) {
                    BloomWordAndMaskL2Part4(h1, l1_word_mask, w1_1, m1_1);
                } else {
                    BloomWordAndMaskL1(h1, l1_word_mask, w1_1, m1_1);
                }
            }
            if (skip_l2_precheck != 0u) {
                uint64_t old0 = 0ULL;
                uint64_t old1 = 0ULL;
                if (v0) old0 = AtomicOrU64(&d_bloom1[w1_0], m1_0);
                if (v1) old1 = AtomicOrU64(&d_bloom1[w1_1], m1_1);
                if (v0 && (old0 & m1_0) == m1_0) {
                    uint32_t w2 = 0u;
                    uint64_t m2 = 0ULL;
                    BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2, m2);
                    (void)AtomicOrU64(&d_bloom2[w2], m2);
                }
                if (v1 && (old1 & m1_1) == m1_1) {
                    uint32_t w2 = 0u;
                    uint64_t m2 = 0ULL;
                    BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2, m2);
                    (void)AtomicOrU64(&d_bloom2[w2], m2);
                }
            } else {
                if (v0) {
                    bool seen0 = ((d_bloom1[w1_0] & m1_0) == m1_0);
                    if (!seen0) seen0 = ((AtomicOrU64(&d_bloom1[w1_0], m1_0) & m1_0) == m1_0);
                    if (seen0) {
                        uint32_t w2 = 0u;
                        uint64_t m2 = 0ULL;
                        BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2, m2);
                        if ((d_bloom2[w2] & m2) != m2) (void)AtomicOrU64(&d_bloom2[w2], m2);
                    }
                }
                if (v1) {
                    bool seen1 = ((d_bloom1[w1_1] & m1_1) == m1_1);
                    if (!seen1) seen1 = ((AtomicOrU64(&d_bloom1[w1_1], m1_1) & m1_1) == m1_1);
                    if (seen1) {
                        uint32_t w2 = 0u;
                        uint64_t m2 = 0ULL;
                        BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2, m2);
                        if ((d_bloom2[w2] & m2) != m2) (void)AtomicOrU64(&d_bloom2[w2], m2);
                    }
                }
            }
        }
    } else {
        for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
            MaybeReloadSharedVNativeSegPod(s_vn1_fref, d_active_rows_or_null, base, tid, s_vn1);
            const uint64_t i = base + tid;
            if (i >= row_end) continue;
            const uint32_t r = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[i])
                                                     : static_cast<uint32_t>(i);
            if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
            uint64_t h64 = HashRowWithSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1, r);
            if constexpr (kStage2) {
                h64 = SplitMix64(h64 ^ kBloomStage2Seed);
            }
            uint32_t w1 = 0u;
            uint64_t m1 = 0ULL;
            if constexpr (kStage2) {
                BloomWordAndMaskL2Part4(h64, l1_word_mask, w1, m1);
            } else {
                BloomWordAndMaskL1(h64, l1_word_mask, w1, m1);
            }
            bool seen_in_l1 = false;
            if (skip_l2_precheck == 0u && (d_bloom1[w1] & m1) == m1) {
                seen_in_l1 = true;
            } else {
                const uint64_t old = AtomicOrU64(&d_bloom1[w1], m1);
                seen_in_l1 = ((old & m1) == m1);
            }
            if (seen_in_l1) {
                uint32_t w2 = 0u;
                uint64_t m2 = 0ULL;
                BloomWordAndMaskL2Part4(BloomLevel2Hash(h64), l2_word_mask, w2, m2);
                if (skip_l2_precheck != 0u || (d_bloom2[w2] & m2) != m2) {
                    (void)AtomicOrU64(&d_bloom2[w2], m2);
                }
            }
        }
    }
}

template <int kHashMode, bool kStage2 = false>
__launch_bounds__(256)
__global__ void A7BloomFilterCandidatesKernel(const GaggKeySet *__restrict__ d_keys,
                                              const uint64_t *__restrict__ global_filter,
                                              const uint32_t *__restrict__ d_active_rows_or_null,
                                              uint64_t num_rows, uint32_t l2_word_mask,
                                              const uint64_t *__restrict__ d_bloom2,
                                              uint32_t *__restrict__ d_cand_rows,
                                              uint32_t cand_rows_cap,
                                              uint32_t *__restrict__ d_cand_hashes_or_null,
                                              uint32_t hash_cache_cap,
                                              uint32_t *__restrict__ d_cand_cnt) {
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;
    __shared__ std::conditional_t<kHashMode == 0, VNativeSegSmemPod, uint32_t> s_vn1;
    __shared__ const GaggFlexVarcharRef *s_vn1_fref;
    __shared__ std::conditional_t<kHashMode != 0, GaggDeviceCol, uint32_t> s_kcol0;
    __shared__ std::conditional_t<(kHashMode == 2 || kHashMode == 3), GaggDeviceCol, uint32_t>
        s_kcol1;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        if constexpr (kHashMode == 0) {
            InitSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1);
        } else {
            s_vn1_fref = nullptr;
            s_kcol0 = d_keys->cols[0];
            if constexpr (kHashMode == 2 || kHashMode == 3) {
                s_kcol1 = d_keys->cols[1];
            }
        }
    }
    __syncthreads();
    (void)s_tile_cnt;
    (void)s_tile_base;
    (void)s_vn1;
    (void)s_vn1_fref;
    (void)s_kcol0;
    (void)s_kcol1;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    constexpr bool kWarpDirectCompact =
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        (kHashMode != 0);
#else
        false;
#endif
    if constexpr (kWarpDirectCompact) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const BloomFastFixedCol fc0 = MakeBloomFastFixedCol(s_kcol0);
        BloomFastFixedCol fc1{nullptr, 0u};
        const GaggDeviceCol *col1_ptr = &s_kcol0;
        if constexpr (kHashMode == 2 || kHashMode == 3) {
            fc1 = MakeBloomFastFixedCol(s_kcol1);
            col1_ptr = &s_kcol1;
        }
        const GaggDeviceCol &col1_ref = *col1_ptr;
        const uint32_t lane = tid & 31u;
        const uint32_t lane_mask = (1u << lane) - 1u;
        constexpr uint64_t kStep2 = static_cast<uint64_t>(kBlockThreads) * 2ULL;
        // Barrier-free 2x-unrolled warp-ballot compaction with streaming candidate stores.
        for (uint64_t base = row_begin; base < row_end; base += kStep2) {
            const uint64_t idx0 = base + tid;
            const uint64_t idx1 = idx0 + kBlockThreads;
            bool v0 = (idx0 < row_end);
            bool v1 = (idx1 < row_end);
            uint32_t r0 = 0u;
            uint32_t r1 = 0u;
            if (v0) {
                r0 = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[idx0])
                                           : static_cast<uint32_t>(idx0);
                if (global_filter != nullptr && !RowIsValid(global_filter, r0)) v0 = false;
            }
            if (v1) {
                r1 = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[idx1])
                                           : static_cast<uint32_t>(idx1);
                if (global_filter != nullptr && !RowIsValid(global_filter, r1)) v1 = false;
            }
            uint64_t h0 = 0ULL;
            uint64_t h1 = 0ULL;
            uint32_t w2_0 = 0u;
            uint32_t w2_1 = 0u;
            uint64_t m2_0 = 0ULL;
            uint64_t m2_1 = 0ULL;
            if (v0) {
                h0 = BloomHashFixedRow<kHashMode, kStage2>(fc0, s_kcol0, fc1, col1_ref, r0);
                BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2_0, m2_0);
            }
            if (v1) {
                h1 = BloomHashFixedRow<kHashMode, kStage2>(fc0, s_kcol0, fc1, col1_ref, r1);
                BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2_1, m2_1);
            }
            const uint64_t b2_0 = v0 ? ReadOnlyLoadU64(&d_bloom2[w2_0]) : 0ULL;
            const uint64_t b2_1 = v1 ? ReadOnlyLoadU64(&d_bloom2[w2_1]) : 0ULL;
            const bool keep0 = v0 && ((b2_0 & m2_0) == m2_0);
            const bool keep1 = v1 && ((b2_1 & m2_1) == m2_1);

            const uint32_t km0 = __ballot_sync(0xFFFFFFFFu, keep0);
            const uint32_t km1 = __ballot_sync(0xFFFFFFFFu, keep1);
            const uint32_t wc0 = static_cast<uint32_t>(__popc(km0));
            const uint32_t wc1 = static_cast<uint32_t>(__popc(km1));
            const uint32_t wc_tot = wc0 + wc1;
            if (wc_tot != 0u) {
                uint32_t warp_base = 0u;
                if (lane == 0u) {
                    warp_base = atomicAdd(d_cand_cnt, wc_tot);
                }
                warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                if (keep0) {
                    const uint32_t pos =
                        warp_base + static_cast<uint32_t>(__popc(km0 & lane_mask));
                    if (pos < cand_rows_cap) BloomStreamStoreU32(&d_cand_rows[pos], r0);
                    if constexpr (!kStage2) {
                        if (d_cand_hashes_or_null != nullptr && pos < hash_cache_cap) {
                            BloomStreamStoreU32(
                                &d_cand_hashes_or_null[pos],
                                static_cast<uint32_t>(SplitMix64(h0 ^ kBloomStage2Seed)));
                        }
                    }
                }
                if (keep1) {
                    const uint32_t pos =
                        warp_base + wc0 + static_cast<uint32_t>(__popc(km1 & lane_mask));
                    if (pos < cand_rows_cap) BloomStreamStoreU32(&d_cand_rows[pos], r1);
                    if constexpr (!kStage2) {
                        if (d_cand_hashes_or_null != nullptr && pos < hash_cache_cap) {
                            BloomStreamStoreU32(
                                &d_cand_hashes_or_null[pos],
                                static_cast<uint32_t>(SplitMix64(h1 ^ kBloomStage2Seed)));
                        }
                    }
                }
            }
        }
#endif
    } else {
        for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
            if constexpr (kHashMode == 0) {
                MaybeReloadSharedVNativeSegPod(s_vn1_fref, d_active_rows_or_null, base, tid, s_vn1);
            }
            if (tid == 0u) s_tile_cnt = 0u;
            __syncthreads();
            const uint64_t idx = base + tid;
            bool keep = false;
            uint32_t r_keep = 0u;
            uint64_t h_keep = 0ULL;
            uint32_t local_off = 0u;
            if (idx < row_end) {
                const uint32_t r = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[idx])
                                                         : static_cast<uint32_t>(idx);
                if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                    uint64_t h64 = 0ULL;
                    if constexpr (kHashMode == 1) {
                        h64 = SplitMix64(FastStreamEncodeKey64(s_kcol0, r));
                    } else if constexpr (kHashMode == 2) {
                        const uint64_t hi = static_cast<uint64_t>(
                            static_cast<uint32_t>(FastStreamEncodeKey64(s_kcol0, r)));
                        const uint64_t lo = static_cast<uint64_t>(
                            static_cast<uint32_t>(FastStreamEncodeKey64(s_kcol1, r)));
                        h64 = SplitMix64((hi << 32u) | lo);
                    } else if constexpr (kHashMode == 3) {
                        const uint64_t k0 = FastStreamEncodeKey64(s_kcol0, r);
                        const uint64_t k1 = FastStreamEncodeKey64(s_kcol1, r);
                        h64 = SplitMix64(k0 ^ (k1 * 0x9E3779B97F4A7C15ULL));
                    } else {
                        h64 = HashRowWithSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1, r);
                    }
                    if constexpr (kStage2) {
                        h64 = SplitMix64(h64 ^ kBloomStage2Seed);
                    }
                    uint32_t w2 = 0u;
                    uint64_t m2 = 0ULL;
                    BloomWordAndMaskL2Part4(BloomLevel2Hash(h64), l2_word_mask, w2, m2);
                    if ((ReadOnlyLoadU64(&d_bloom2[w2]) & m2) == m2) {
                        keep = true;
                        r_keep = r;
                        h_keep = h64;
                    }
                }
            }
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            {
                const uint32_t keep_mask = __ballot_sync(0xFFFFFFFFu, keep);
                const uint32_t warp_cnt = static_cast<uint32_t>(__popc(keep_mask));
                uint32_t warp_base = 0u;
                if ((tid & 31u) == 0u && warp_cnt != 0u) {
                    warp_base = atomicAdd(&s_tile_cnt, warp_cnt);
                }
                warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                if (keep) {
                    const uint32_t lane_mask = (1u << (tid & 31u)) - 1u;
                    local_off = warp_base + static_cast<uint32_t>(__popc(keep_mask & lane_mask));
                }
            }
#else
            if (keep) {
                local_off = atomicAdd(&s_tile_cnt, 1u);
            }
#endif
            __syncthreads();
            if (tid == 0u && s_tile_cnt != 0u) {
                s_tile_base = atomicAdd(d_cand_cnt, s_tile_cnt);
            }
            __syncthreads();
            const uint32_t tile_base = s_tile_base;
            if (keep) {
                const uint32_t pos = tile_base + local_off;
                if (pos < cand_rows_cap) BloomStreamStoreU32(&d_cand_rows[pos], r_keep);
                if constexpr (!kStage2) {
                    if (d_cand_hashes_or_null != nullptr && pos < hash_cache_cap) {
                        BloomStreamStoreU32(
                            &d_cand_hashes_or_null[pos],
                            static_cast<uint32_t>(SplitMix64(h_keep ^ kBloomStage2Seed)));
                    }
                }
            }
        }
    }
}

// Stage-2 hash-cached Bloom Build/Filter kernels: consume the compact sequential 32-bit Stage-2
// hash cache produced by Stage-1 Filter with ZERO key-column random gathers (0 false negatives).
__launch_bounds__(256)
__global__ void A7BloomBuildHashOnlyKernel(const uint32_t *__restrict__ d_cand_hashes,
                                           uint64_t num_cands, uint32_t l1_word_mask,
                                           uint32_t l2_word_mask, uint8_t skip_l2_precheck,
                                           uint64_t *__restrict__ d_bloom1,
                                           uint64_t *__restrict__ d_bloom2) {
    const uint32_t tid = threadIdx.x;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_cands, row_begin, row_end);
    constexpr uint64_t kStep2 = static_cast<uint64_t>(kBlockThreads) * 2ULL;
    for (uint64_t base = row_begin; base < row_end; base += kStep2) {
        const uint64_t i0 = base + tid;
        const uint64_t i1 = i0 + kBlockThreads;
        const bool v0 = (i0 < row_end);
        const bool v1 = (i1 < row_end);
        uint64_t h0 = 0ULL;
        uint64_t h1 = 0ULL;
        uint32_t w1_0 = 0u;
        uint32_t w1_1 = 0u;
        uint64_t m1_0 = 0ULL;
        uint64_t m1_1 = 0ULL;
        if (v0) {
            h0 = SplitMix64(static_cast<uint64_t>(StreamLoadU32(&d_cand_hashes[i0])) ^
                            kBloomStage2Seed);
            BloomWordAndMaskL2Part4(h0, l1_word_mask, w1_0, m1_0);
        }
        if (v1) {
            h1 = SplitMix64(static_cast<uint64_t>(StreamLoadU32(&d_cand_hashes[i1])) ^
                            kBloomStage2Seed);
            BloomWordAndMaskL2Part4(h1, l1_word_mask, w1_1, m1_1);
        }
        if (skip_l2_precheck != 0u) {
            uint64_t old0 = 0ULL;
            uint64_t old1 = 0ULL;
            if (v0) old0 = AtomicOrU64(&d_bloom1[w1_0], m1_0);
            if (v1) old1 = AtomicOrU64(&d_bloom1[w1_1], m1_1);
            if (v0 && (old0 & m1_0) == m1_0) {
                uint32_t w2 = 0u;
                uint64_t m2 = 0ULL;
                BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2, m2);
                (void)AtomicOrU64(&d_bloom2[w2], m2);
            }
            if (v1 && (old1 & m1_1) == m1_1) {
                uint32_t w2 = 0u;
                uint64_t m2 = 0ULL;
                BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2, m2);
                (void)AtomicOrU64(&d_bloom2[w2], m2);
            }
        } else {
            if (v0) {
                bool seen0 = ((d_bloom1[w1_0] & m1_0) == m1_0);
                if (!seen0) seen0 = ((AtomicOrU64(&d_bloom1[w1_0], m1_0) & m1_0) == m1_0);
                if (seen0) {
                    uint32_t w2 = 0u;
                    uint64_t m2 = 0ULL;
                    BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2, m2);
                    if ((d_bloom2[w2] & m2) != m2) (void)AtomicOrU64(&d_bloom2[w2], m2);
                }
            }
            if (v1) {
                bool seen1 = ((d_bloom1[w1_1] & m1_1) == m1_1);
                if (!seen1) seen1 = ((AtomicOrU64(&d_bloom1[w1_1], m1_1) & m1_1) == m1_1);
                if (seen1) {
                    uint32_t w2 = 0u;
                    uint64_t m2 = 0ULL;
                    BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2, m2);
                    if ((d_bloom2[w2] & m2) != m2) (void)AtomicOrU64(&d_bloom2[w2], m2);
                }
            }
        }
    }
}

__launch_bounds__(256)
__global__ void A7BloomFilterHashOnlyKernel(const uint32_t *__restrict__ d_in_rows,
                                            const uint32_t *__restrict__ d_cand_hashes,
                                            uint64_t num_cands, uint32_t l2_word_mask,
                                            const uint64_t *__restrict__ d_bloom2,
                                            uint32_t *__restrict__ d_out_rows,
                                            uint32_t *__restrict__ d_out_cnt) {
    const uint32_t tid = threadIdx.x;
#if !(defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700)
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;
#endif

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_cands, row_begin, row_end);
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t lane = tid & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;
    constexpr uint64_t kStep2 = static_cast<uint64_t>(kBlockThreads) * 2ULL;
    for (uint64_t base = row_begin; base < row_end; base += kStep2) {
        const uint64_t idx0 = base + tid;
        const uint64_t idx1 = idx0 + kBlockThreads;
        const bool v0 = (idx0 < row_end);
        const bool v1 = (idx1 < row_end);
        uint32_t w2_0 = 0u;
        uint32_t w2_1 = 0u;
        uint64_t m2_0 = 0ULL;
        uint64_t m2_1 = 0ULL;
        if (v0) {
            const uint64_t h0 = SplitMix64(
                static_cast<uint64_t>(StreamLoadU32(&d_cand_hashes[idx0])) ^ kBloomStage2Seed);
            BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2_0, m2_0);
        }
        if (v1) {
            const uint64_t h1 = SplitMix64(
                static_cast<uint64_t>(StreamLoadU32(&d_cand_hashes[idx1])) ^ kBloomStage2Seed);
            BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2_1, m2_1);
        }
        const uint64_t b2_0 = v0 ? ReadOnlyLoadU64(&d_bloom2[w2_0]) : 0ULL;
        const uint64_t b2_1 = v1 ? ReadOnlyLoadU64(&d_bloom2[w2_1]) : 0ULL;
        const bool keep0 = v0 && ((b2_0 & m2_0) == m2_0);
        const bool keep1 = v1 && ((b2_1 & m2_1) == m2_1);
        const uint32_t km0 = __ballot_sync(0xFFFFFFFFu, keep0);
        const uint32_t km1 = __ballot_sync(0xFFFFFFFFu, keep1);
        const uint32_t wc0 = static_cast<uint32_t>(__popc(km0));
        const uint32_t wc1 = static_cast<uint32_t>(__popc(km1));
        const uint32_t wc_tot = wc0 + wc1;
        if (wc_tot != 0u) {
            uint32_t warp_base = 0u;
            if (lane == 0u) {
                warp_base = atomicAdd(d_out_cnt, wc_tot);
            }
            warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
            if (keep0) {
                const uint32_t pos = warp_base + static_cast<uint32_t>(__popc(km0 & lane_mask));
                BloomStreamStoreU32(&d_out_rows[pos], StreamLoadU32(&d_in_rows[idx0]));
            }
            if (keep1) {
                const uint32_t pos =
                    warp_base + wc0 + static_cast<uint32_t>(__popc(km1 & lane_mask));
                BloomStreamStoreU32(&d_out_rows[pos], StreamLoadU32(&d_in_rows[idx1]));
            }
        }
    }
#else
    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        __syncthreads();
        if (tid == 0u) s_tile_cnt = 0u;
        __syncthreads();
        const uint64_t idx = base + tid;
        bool keep = false;
        uint32_t r_keep = 0u;
        uint32_t local_off = 0u;
        if (idx < row_end) {
            const uint64_t h64 = SplitMix64(
                static_cast<uint64_t>(StreamLoadU32(&d_cand_hashes[idx])) ^ kBloomStage2Seed);
            uint32_t w2 = 0u;
            uint64_t m2 = 0ULL;
            BloomWordAndMaskL2Part4(BloomLevel2Hash(h64), l2_word_mask, w2, m2);
            if ((ReadOnlyLoadU64(&d_bloom2[w2]) & m2) == m2) {
                keep = true;
                r_keep = StreamLoadU32(&d_in_rows[idx]);
                local_off = atomicAdd(&s_tile_cnt, 1u);
            }
        }
        __syncthreads();
        if (tid == 0u && s_tile_cnt != 0u) {
            s_tile_base = atomicAdd(d_out_cnt, s_tile_cnt);
        }
        __syncthreads();
        const uint32_t tile_base = s_tile_base;
        if (keep) {
            BloomStreamStoreU32(&d_out_rows[tile_base + local_off], r_keep);
        }
    }
#endif
}


__global__ void A7BuildGe2ProbeTableKernel(GaggKeySet keys, int key_hash_mode,
                                           const uint32_t *d_rep_rows, const uint32_t *d_ge2_gids,
                                           uint32_t ge2_count, uint64_t *d_ge2_ht,
                                           uint64_t ptab_mask) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < ge2_count;
         j += stride) {
        const uint32_t rep = d_rep_rows[d_ge2_gids[j]];
        uint64_t h64 = 0ULL;
        if (key_hash_mode == 1) {
            h64 = SplitMix64(LoadInlineFixed64Key(keys, rep, false));
        } else if (key_hash_mode == 2) {
            h64 = SplitMix64(LoadInlineFixed64Key(keys, rep, true));
        } else if (key_hash_mode == 3) {
            h64 = HashInlineFixed2Key128(keys, rep);
        } else {
            h64 = HashKeyTuple(keys, rep);
        }
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(rep);
        uint64_t sl = h64 & ptab_mask;
        for (uint64_t step = 0ULL; step <= ptab_mask; ++step) {
            if (AtomicCasU64(&d_ge2_ht[sl], kEmptyEntryU64, desired) == kEmptyEntryU64) break;
            sl = (sl + 1ULL) & ptab_mask;
        }
    }
}

// Early-exit collector for up to `need_singletons` exact singleton rows (count == 1) by excluding
// keys present in the tiny `d_ge2_ht` table (eliminates duplicate aggregation + 12.5 MiB bitmask).
__global__ void A7CollectSingletonsExcludeGe2Kernel(
    GaggKeySet keys, int key_hash_mode, const uint64_t *global_filter,
    const uint32_t *d_active_rows_or_null, uint64_t num_rows, const uint64_t *d_ge2_ht_or_null,
    uint64_t ptab_mask, uint32_t need_singletons, uint32_t *d_sing_rows, uint32_t *d_sing_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_sing_cnt) >= need_singletons) return;
        const uint32_t r = d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if (d_ge2_ht_or_null != nullptr) {
            uint64_t h64 = 0ULL;
            uint64_t k0 = 0ULL;
            uint64_t k1 = 0ULL;
            if (key_hash_mode == 1) {
                k0 = LoadInlineFixed64Key(keys, r, false);
                h64 = SplitMix64(k0);
            } else if (key_hash_mode == 2) {
                k0 = LoadInlineFixed64Key(keys, r, true);
                h64 = SplitMix64(k0);
            } else if (key_hash_mode == 3) {
                k0 = EncodeTotalOrderKey64Fixed(keys.cols[0], r);
                k1 = EncodeTotalOrderKey64Fixed(keys.cols[1], r);
                h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
                h64 = CombineHash64(h64, SplitMix64(k1));
                if (h64 == 0ULL) h64 = 1ULL;
            } else {
                h64 = HashKeyTuple(keys, r);
            }
            const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
            uint64_t sl = h64 & ptab_mask;
            bool is_ge2 = false;
            for (uint64_t step = 0ULL; step <= ptab_mask; ++step) {
                const uint64_t ent = ReadOnlyLoadU64(&d_ge2_ht_or_null[sl]);
                if (ent == kEmptyEntryU64) break;
                if (static_cast<uint32_t>(ent >> 32u) == tag) {
                    const uint32_t crow = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
                    bool eq = false;
                    if (key_hash_mode == 1) {
                        eq = (LoadInlineFixed64Key(keys, crow, false) == k0);
                    } else if (key_hash_mode == 2) {
                        eq = (LoadInlineFixed64Key(keys, crow, true) == k0);
                    } else if (key_hash_mode == 3) {
                        eq = (EncodeTotalOrderKey64Fixed(keys.cols[0], crow) == k0 &&
                              EncodeTotalOrderKey64Fixed(keys.cols[1], crow) == k1);
                    } else {
                        eq = KeyTuplesEqual(keys, crow, r);
                    }
                    if (eq) {
                        is_ge2 = true;
                        break;
                    }
                }
                sl = (sl + 1ULL) & ptab_mask;
            }
            if (is_ge2) continue;
        }
        const uint32_t pos = atomicAdd(d_sing_cnt, 1u);
        if (pos < need_singletons) {
            d_sing_rows[pos] = r;
        } else {
            return;
        }
    }
}

// Early-exit collector for up to `need_singletons` provably exact singleton rows (count == 1).
__global__ void A7CollectSingletonsKernel(const uint64_t *global_filter,
                                          const uint32_t *d_active_rows_or_null,
                                          const uint64_t *d_is_ge2_row_or_null, uint64_t num_rows,
                                          uint32_t need_singletons, uint32_t *d_sing_rows,
                                          uint32_t *d_sing_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_sing_cnt) >= need_singletons) return;
        const uint32_t r = d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if (d_is_ge2_row_or_null != nullptr && RowIsValid(d_is_ge2_row_or_null, r)) continue;
        const uint32_t pos = atomicAdd(d_sing_cnt, 1u);
        if (pos < need_singletons) {
            d_sing_rows[pos] = r;
        } else {
            return;
        }
    }
}

__global__ void A7CollectGe2GidsKernel(const uint64_t *d_ord_counts, uint64_t num_groups,
                                       uint32_t max_ge2, uint32_t *d_ge2_gids, uint32_t *d_cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        if (d_ord_counts[g] >= 2ULL) {
            const uint32_t pos = atomicAdd(d_cursor, 1u);
            if (pos < max_ge2) d_ge2_gids[pos] = static_cast<uint32_t>(g);
        }
    }
}

__global__ void A7CopySelectedGroupsSoaKernel(GaggAggSet aggs, const uint32_t *src_rep_rows,
                                              AggSoaSet src_soa, const uint32_t *d_sel_gids,
                                              uint32_t count, uint32_t *dst_rep_rows,
                                              AggSoaSet dst_soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < count;
         j += stride) {
        const uint32_t sg = d_sel_gids[j];
        dst_rep_rows[j] = src_rep_rows[sg];
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const AggSoaPtrs &sp = src_soa.ptrs[a];
            const AggSoaPtrs &dp = dst_soa.ptrs[a];
            switch (ad.agg_op) {
            case TENZZA_AGG_OP_COUNT_STAR:
            case TENZZA_AGG_OP_COUNT:
            case TENZZA_AGG_OP_COUNT_DISTINCT:
                dp.u64_a[j] = sp.u64_a[sg];
                break;
            case TENZZA_AGG_OP_SUM_I128:
                dp.u64_a[j] = sp.u64_a[sg];
                dp.u64_b[j] = sp.u64_b[sg];
                dp.u64_c[j] = sp.u64_c[sg];
                dp.u64_d[j] = sp.u64_d[sg];
                break;
            case TENZZA_AGG_OP_SUM_F64:
                dp.f64_a[j] = sp.f64_a[sg];
                dp.u64_b[j] = sp.u64_b[sg];
                break;
            case TENZZA_AGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    dp.u64_a[j] = sp.u64_a[sg];
                    dp.u64_b[j] = sp.u64_b[sg];
                    dp.u64_c[j] = sp.u64_c[sg];
                    dp.u64_d[j] = sp.u64_d[sg];
                } else {
                    dp.f64_a[j] = sp.f64_a[sg];
                    dp.u64_b[j] = sp.u64_b[sg];
                }
                break;
            case TENZZA_AGG_OP_MIN:
            case TENZZA_AGG_OP_MAX:
                if (IsRowIdMinMaxCol(ad.val_col)) {
                    dp.row_id[j] = sp.row_id[sg];
                    if (IsVarcharMinMaxAgg(ad)) {
                        if (dp.u64_a && sp.u64_a) dp.u64_a[j] = sp.u64_a[sg];
                        if (dp.u64_b && sp.u64_b) dp.u64_b[j] = sp.u64_b[sg];
                        if (dp.u64_c && sp.u64_c) dp.u64_c[j] = sp.u64_c[sg];
                        if (dp.u64_d && sp.u64_d) dp.u64_d[j] = sp.u64_d[sg];
                    }
                } else {
                    dp.u64_a[j] = sp.u64_a[sg];
                    dp.u64_b[j] = sp.u64_b[sg];
                }
                break;
            case TENZZA_AGG_OP_VAR_SAMP:
            case TENZZA_AGG_OP_VAR_POP:
            case TENZZA_AGG_OP_STDDEV_SAMP:
            case TENZZA_AGG_OP_STDDEV_POP:
                dp.u64_b[j] = sp.u64_b[sg];
                dp.f64_a[j] = sp.f64_a[sg];
                dp.f64_b[j] = sp.f64_b[sg];
                dp.f64_c[j] = sp.f64_c[sg];
                break;
            default:
                break;
            }
        }
    }
}

__global__ void A7PopulateSingletonSoaKernel(GaggAggSet aggs, const uint32_t *d_sing_rows,
                                             uint64_t sing_count, uint32_t dst_offset,
                                             uint32_t *dst_rep_rows, AggSoaSet dst_soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < sing_count;
         j += stride) {
        const uint32_t r = d_sing_rows[j];
        const uint64_t dst_g = static_cast<uint64_t>(dst_offset) + j;
        dst_rep_rows[dst_g] = r;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const AggSoaPtrs &p = dst_soa.ptrs[a];
            if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                p.u64_a[dst_g] = 1ULL;
                continue;
            }
            if (!ColRowValid(ad.val_col, r)) continue;
            switch (ad.agg_op) {
            case TENZZA_AGG_OP_COUNT:
            case TENZZA_AGG_OP_COUNT_DISTINCT:
                p.u64_a[dst_g] = 1ULL;
                break;
            case TENZZA_AGG_OP_SUM_I128: {
                const auto sv = LoadNumericAsI128(ad.val_col, r);
                p.u64_a[dst_g] = sv.lo;
                p.u64_b[dst_g] = static_cast<uint64_t>(sv.hi);
                p.u64_c[dst_g] = (sv.hi < 0) ? ~0ULL : 0ULL;
                p.u64_d[dst_g] = 1ULL;
                break;
            }
            case TENZZA_AGG_OP_SUM_F64:
                p.f64_a[dst_g] = LoadNumericAsDouble(ad.val_col, r);
                p.u64_b[dst_g] = 1ULL;
                break;
            case TENZZA_AGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const auto sv = LoadNumericAsI128(ad.val_col, r);
                    p.u64_a[dst_g] = sv.lo;
                    p.u64_b[dst_g] = static_cast<uint64_t>(sv.hi);
                    p.u64_c[dst_g] = (sv.hi < 0) ? ~0ULL : 0ULL;
                    p.u64_d[dst_g] = 1ULL;
                } else {
                    p.f64_a[dst_g] = LoadNumericAsDouble(ad.val_col, r);
                    p.u64_b[dst_g] = 1ULL;
                }
                break;
            case TENZZA_AGG_OP_MIN:
            case TENZZA_AGG_OP_MAX:
                if (IsRowIdMinMaxCol(ad.val_col)) {
                    p.row_id[dst_g] = r;
                } else {
                    p.u64_a[dst_g] = EncodeTotalOrderKey64(ad.val_col, r);
                    p.u64_b[dst_g] = EncodeMinMaxRowTag(ad.val_col, r);
                }
                break;
            case TENZZA_AGG_OP_VAR_SAMP:
            case TENZZA_AGG_OP_VAR_POP:
            case TENZZA_AGG_OP_STDDEV_SAMP:
            case TENZZA_AGG_OP_STDDEV_POP:
                p.f64_a[dst_g] = LoadNumericAsDouble(ad.val_col, r);
                p.u64_b[dst_g] = 1ULL;
                p.f64_b[dst_g] = 0.0;
                p.f64_c[dst_g] = 0.0;
                break;
            default:
                break;
            }
        }
    }
}

// Monotonic ascending unsigned order key(s) for numeric A7 ORDER BY columns:
// smaller (k0, k1) ALWAYS sorts earlier (handles ASC/DESC; returns false iff group value is NULL).

} // namespace

void TryRunA7BloomStage1(A7StageContext &st) {
    const GaggResolvedContext &ctx = st.ctx;
    const TenzzaAggPlanDesc *plan = st.plan;
    const int32_t device_id = st.device_id;
    ScratchBudgetTracker &tracker = st.tracker;
    hipStream_t stream = st.stream;
    uint8_t *h_meta = st.h_meta;
    uint8_t *const d_sc_stage = st.d_sc_stage;
    const size_t d_sc_stage_cap = st.d_sc_stage_cap;
    const GaggKeySet *&d_keys_ptr = st.d_keys_ptr;
    auto ensure_d_keys = [&]() -> bool { return st.EnsureDeviceKeys(); };
    auto flush_deferred_after_sync = [&]() { st.FlushDeferredAfterSync(); };
    auto sync_and_flush_deferred = [&]() { st.SyncAndFlushDeferred(); };
    const uint32_t order_idx = st.order_idx;
    const int32_t order_op = st.order_op;
    const uint64_t active_rows = st.active_rows;
    const uint32_t *d_act_rows = st.d_act_rows;
    const bool limit_sum_safe = st.limit_sum_safe;
    const uint64_t needed_window = st.needed_window;
    const bool singleton_exact_eligible = st.singleton_exact_eligible;
    const bool defer_non_order_distinct = st.defer_non_order_distinct;
    const bool key_pair32 = st.key_pair32;
    const int key_hash_mode = st.key_hash_mode;
    const bool defer_inline64_zero_slots = st.defer_inline64_zero_slots;
    DeviceBuf *const pass1_row_gids_out = st.pass1_row_gids_out;
    uint64_t &total_groups = st.total_groups;
    DeviceBuf &d_rep_rows = st.d_rep_rows;
    DeviceBuf &d_soa_buf = st.d_soa_buf;
    std::vector<DeviceBuf> &deferred_agg_bufs = st.deferred_agg_bufs;
    StreamSyncGuard &deferred_sync_guard = st.deferred_sync_guard;
    AggSoaSet &soa = st.soa;
    bool &bloom_verified = st.bloom_verified;
    const bool skip_bloom = st.skip_bloom;
    const bool bloom_uniform_keys = st.bloom_uniform_keys;
    bool &has_deferred_distinct = st.has_deferred_distinct;
    DeviceBuf &d_deferred_row_gids = st.d_deferred_row_gids;
    DeviceBuf &d_deferred_row_ids_owner = st.d_deferred_row_ids_owner;
    const uint32_t *&d_deferred_row_ids = st.d_deferred_row_ids;
    const uint64_t *&d_deferred_global_filter = st.d_deferred_global_filter;
    uint64_t &deferred_num_rows = st.deferred_num_rows;

    // Stage 1: Blocked 64-Bit-Word k=3 2-Level Bloom heavy-hitter candidate identification +
    // exact verification (provably exact when ORDER BY COUNT(*)/COUNT DESC LIMIT K OFFSET M yields
    // >= K+M groups with exact count >= 2, pruning all singleton keys before hash aggregation!).
    // On >= 32M rows (with sufficient VRAM budget), uses L2-resident asymmetric 32 MiB L1 +
    // 16 MiB L2 (48 MiB total) k=3 Bloom with independent L2 hashing (< 1% FP on nearly-unique).
    const bool bloom_eligible =
        !bloom_verified && !skip_bloom && limit_sum_safe && (needed_window > 0ULL) &&
        ((plan->order_desc & 0x01u) != 0u) &&
        (order_op == TENZZA_AGG_OP_COUNT_STAR || order_op == TENZZA_AGG_OP_COUNT) &&
        (active_rows >= 256ULL);
    if (bloom_eligible) {
        const auto &bprof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
        DeviceBuf d_b1;
        DeviceBuf d_b2;
        DeviceBuf d_cand_rows;
        auto *d_cand_cnt_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
        uint32_t l1_words = 0u;
        uint32_t l2_words = 0u;
        bool bloom_alloc_ok = false;

        // Hardware-adaptive L2-resident 64-bit-word Bloom sizing (no hardcoded GPU assumptions).
        const uint64_t l2_bloom_cap =
            std::max<uint64_t>(static_cast<uint64_t>(kBloomMinWords) * 16ULL,
                               (bprof.l2_cache_bytes * 2ULL) / 3ULL);
        if (active_rows >= 33554432ULL && d_sc_stage_cap >= sizeof(uint32_t) &&
            (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (96ULL << 20))) {
            const uint32_t want_l1_w = kBloomLargeL1Words;
            const uint32_t want_l2_w = kBloomLargeL2Words;
            const size_t l1_bytes = static_cast<size_t>(want_l1_w) * sizeof(uint64_t);
            const size_t l2_bytes = static_cast<size_t>(want_l2_w) * sizeof(uint64_t);
            const bool large_budget_ok =
                (static_cast<uint64_t>(l1_bytes + l2_bytes) <= l2_bloom_cap) &&
                (plan->vram_budget_bytes != 0ULL || bprof.total_vram_bytes == 0ULL ||
                 bprof.total_vram_bytes >= static_cast<uint64_t>(l1_bytes + l2_bytes) * 16ULL);
            const uint32_t init_bloom_cand_cap = static_cast<uint32_t>(
                (active_rows > (32ULL << 20)) ? (32ULL << 20) : active_rows);
            const size_t cand_bytes = static_cast<size_t>(init_bloom_cand_cap) * sizeof(uint32_t);
            if (large_budget_ok && tracker.CanReserve(l1_bytes + l2_bytes + cand_bytes + 4096u) &&
                d_b1.Alloc(l1_bytes, &tracker) && d_b2.Alloc(l2_bytes, &tracker) &&
                d_cand_rows.Alloc(cand_bytes, &tracker)) {
                l1_words = want_l1_w;
                l2_words = want_l2_w;
                bloom_alloc_ok = true;
            } else {
                d_cand_rows.Reset();
                d_b2.Reset();
                d_b1.Reset();
            }
        }

        if (!bloom_alloc_ok && d_sc_stage_cap >= sizeof(uint32_t)) {
            uint64_t max_level_bytes = std::min<uint64_t>(
                static_cast<uint64_t>(kBloomMaxWords) * sizeof(uint64_t),
                std::max<uint64_t>(static_cast<uint64_t>(kBloomMinWords) * sizeof(uint64_t),
                                   l2_bloom_cap / 2ULL));
            if (plan->vram_budget_bytes > 0ULL) {
                max_level_bytes = std::min<uint64_t>(max_level_bytes, plan->vram_budget_bytes / 8ULL);
            } else if (bprof.total_vram_bytes > 0ULL) {
                max_level_bytes = std::min<uint64_t>(max_level_bytes, bprof.total_vram_bytes / 32ULL);
            }
            const uint64_t target_words = NextPow2(std::max<uint64_t>(
                static_cast<uint64_t>(kBloomMinWords), (active_rows * 6ULL + 63ULL) / 64ULL));
            const uint64_t max_words_raw = max_level_bytes / sizeof(uint64_t);
            uint32_t bloom_words = 0u;
            if (max_words_raw >= static_cast<uint64_t>(kBloomMinWords)) {
                uint64_t p2_max = static_cast<uint64_t>(kBloomMinWords);
                while ((p2_max << 1u) <= max_words_raw &&
                       p2_max < static_cast<uint64_t>(kBloomMaxWords)) {
                    p2_max <<= 1u;
                }
                bloom_words = static_cast<uint32_t>(std::min<uint64_t>(target_words, p2_max));
            }
            const uint32_t init_bloom_cand_cap = static_cast<uint32_t>(
                (active_rows > (32ULL << 20)) ? (32ULL << 20) : active_rows);
            while (bloom_words >= kBloomMinWords) {
                if (d_b1.Alloc(static_cast<size_t>(bloom_words) * sizeof(uint64_t), &tracker) &&
                    d_b2.Alloc(static_cast<size_t>(bloom_words) * sizeof(uint64_t), &tracker) &&
                    d_cand_rows.Alloc(static_cast<size_t>(init_bloom_cand_cap) * sizeof(uint32_t),
                                      &tracker)) {
                    l1_words = bloom_words;
                    l2_words = bloom_words;
                    bloom_alloc_ok = true;
                    break;
                }
                d_cand_rows.Reset();
                d_b2.Reset();
                d_b1.Reset();
                if (bloom_words == kBloomMinWords) break;
                bloom_words >>= 1u;
            }
        }

        if (bloom_alloc_ok && ensure_d_keys()) {
            const uint32_t l1_word_mask = l1_words - 1u;
            const uint32_t l2_word_mask = l2_words - 1u;
            const uint32_t bloom_cand_cap = static_cast<uint32_t>(
                (active_rows > (32ULL << 20)) ? (32ULL << 20) : active_rows);
            DeviceBuf d_cand_hashes;
            uint32_t hash_cache_cap = 0u;
            if (active_rows >= 8388608ULL) {
                const uint32_t want_cap = static_cast<uint32_t>(
                    std::min<uint64_t>(active_rows, static_cast<uint64_t>(kBloomStage2HashCacheCap)));
                const size_t hash_bytes = static_cast<size_t>(want_cap) * sizeof(uint32_t);
                if (tracker.CanReserve(hash_bytes + 4096u) &&
                    d_cand_hashes.Alloc(hash_bytes, &tracker)) {
                    hash_cache_cap = want_cap;
                }
            }
            if (!HipFail(hipMemsetAsync(d_b1.ptr, 0,
                                        static_cast<size_t>(l1_words) * sizeof(uint64_t),
                                        stream)) &&
                !HipFail(hipMemsetAsync(d_b2.ptr, 0,
                                        static_cast<size_t>(l2_words) * sizeof(uint64_t),
                                        stream)) &&
                !HipFail(hipMemsetAsync(d_cand_cnt_ptr, 0, sizeof(uint32_t), stream))) {
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(active_rows));
                const uint32_t bgrid = std::min<uint32_t>(kInsertMaxBlocks, rgrid);
                const uint8_t skip_l2_precheck = bloom_uniform_keys ? 1u : 0u;
                auto launch_bloom = [&](auto mode_tag, auto stage2_tag, bool run_build,
                                        const uint64_t *gf, const uint32_t *in_rows, uint64_t in_n,
                                        uint32_t grid_n, uint32_t w1_mask, uint32_t w2_mask,
                                        uint32_t *out_rows, uint32_t out_rows_cap,
                                        uint32_t *out_hashes, uint32_t out_hash_cap) {
                    constexpr int kMode = decltype(mode_tag)::value;
                    constexpr bool kStage2 = decltype(stage2_tag)::value;
                    if (run_build) {
                        A7BloomBuild2LevelKernel<kMode, kStage2>
                            <<<grid_n, kBlockThreads, 0, stream>>>(
                                d_keys_ptr, gf, in_rows, in_n, w1_mask, w2_mask, skip_l2_precheck,
                                d_b1.As<uint64_t>(), d_b2.As<uint64_t>());
                    }
                    A7BloomFilterCandidatesKernel<kMode, kStage2>
                        <<<grid_n, kBlockThreads, 0, stream>>>(
                            d_keys_ptr, gf, in_rows, in_n, w2_mask, d_b2.As<uint64_t>(),
                            out_rows, out_rows_cap, out_hashes, out_hash_cap, d_cand_cnt_ptr);
                };
                auto dispatch_bloom = [&](bool is_stage2, bool run_build, const uint64_t *gf,
                                          const uint32_t *in_rows, uint64_t in_n, uint32_t grid_n,
                                          uint32_t w1_mask, uint32_t w2_mask, uint32_t *out_rows,
                                          uint32_t out_rows_cap, uint32_t *out_hashes,
                                          uint32_t out_hash_cap) {
                    if (!is_stage2) {
                        if (key_hash_mode == 1)
                            launch_bloom(std::integral_constant<int, 1>{}, std::false_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else if (key_hash_mode == 2)
                            launch_bloom(std::integral_constant<int, 2>{}, std::false_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else if (key_hash_mode == 3)
                            launch_bloom(std::integral_constant<int, 3>{}, std::false_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else
                            launch_bloom(std::integral_constant<int, 0>{}, std::false_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                    } else {
                        if (key_hash_mode == 1)
                            launch_bloom(std::integral_constant<int, 1>{}, std::true_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else if (key_hash_mode == 2)
                            launch_bloom(std::integral_constant<int, 2>{}, std::true_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else if (key_hash_mode == 3)
                            launch_bloom(std::integral_constant<int, 3>{}, std::true_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else
                            launch_bloom(std::integral_constant<int, 0>{}, std::true_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                    }
                };
                dispatch_bloom(/*is_stage2=*/false, /*run_build=*/true, ctx.aggs.global_filter,
                               d_act_rows, active_rows, bgrid, l1_word_mask, l2_word_mask,
                               d_cand_rows.As<uint32_t>(), bloom_cand_cap,
                               d_cand_hashes.ptr ? d_cand_hashes.As<uint32_t>() : nullptr,
                               hash_cache_cap);
                uint32_t cand_cnt = 0u;
                bool bloom1_ok =
                    !HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(h_meta, d_cand_cnt_ptr, sizeof(uint32_t),
                                            hipMemcpyDeviceToHost, stream)) &&
                    SyncStream(stream);
                if (bloom1_ok) {
                    std::memcpy(&cand_cnt, h_meta, sizeof(uint32_t));
                    if (cand_cnt > bloom_cand_cap) {
                        const size_t exact_bytes =
                            static_cast<size_t>(cand_cnt) * sizeof(uint32_t);
                        d_cand_rows.Reset();
                        bloom1_ok =
                            tracker.CanReserve(exact_bytes + 4096u) &&
                            d_cand_rows.Alloc(exact_bytes, &tracker) &&
                            !HipFail(hipMemsetAsync(d_cand_cnt_ptr, 0, sizeof(uint32_t), stream));
                        if (bloom1_ok) {
                            dispatch_bloom(/*is_stage2=*/false, /*run_build=*/false,
                                           ctx.aggs.global_filter, d_act_rows, active_rows, bgrid,
                                           l1_word_mask, l2_word_mask, d_cand_rows.As<uint32_t>(),
                                           cand_cnt,
                                           d_cand_hashes.ptr ? d_cand_hashes.As<uint32_t>() : nullptr,
                                           hash_cache_cap);
                            bloom1_ok = !HipFail(hipGetLastError()) && SyncStream(stream);
                        }
                    }
                }
                if (bloom1_ok) {

                    // Stage 2 L2-Resident Bloom Cascade (0 extra Bloom VRAM, 0 false negatives!):
                    // Fires when Stage 1 survivors remain large (> 4M rows and < 65% of input),
                    // reusing a compact prefix of d_b1/d_b2 with an independent 64-bit seed and
                    // k=4 probes. When all Stage 1 survivors fit inside d_cand_hashes, Stage 2
                    // runs directly over the sequential 4B hash cache with ZERO key-column reads.
                    if (cand_cnt > 4000000u &&
                        static_cast<uint64_t>(cand_cnt) * 100ULL < active_rows * 65ULL) {
                        const uint32_t s2_target = static_cast<uint32_t>(NextPow2(std::max<uint64_t>(
                            static_cast<uint64_t>(kBloomMinWords),
                            (static_cast<uint64_t>(cand_cnt) * 6ULL + 63ULL) / 64ULL)));
                        const uint32_t s2_l1_w = std::min<uint32_t>(l1_words, s2_target);
                        const uint32_t s2_l2_w = std::min<uint32_t>(
                            l2_words, std::max<uint32_t>(kBloomMinWords, s2_l1_w >> 1u));
                        const size_t cand2_bytes =
                            static_cast<size_t>(cand_cnt) * sizeof(uint32_t);
                        DeviceBuf d_cand_rows2;
                        if (tracker.CanReserve(cand2_bytes + 4096u) &&
                            d_cand_rows2.Alloc(cand2_bytes, &tracker) &&
                            !HipFail(hipMemsetAsync(d_b1.ptr, 0,
                                                    static_cast<size_t>(s2_l1_w) * sizeof(uint64_t),
                                                    stream)) &&
                            !HipFail(hipMemsetAsync(d_b2.ptr, 0,
                                                    static_cast<size_t>(s2_l2_w) * sizeof(uint64_t),
                                                    stream)) &&
                            !HipFail(hipMemsetAsync(d_cand_cnt_ptr, 0, sizeof(uint32_t), stream))) {
                            const uint32_t bgrid2 = std::min<uint32_t>(
                                kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(cand_cnt)));
                            if (d_cand_hashes.ptr != nullptr && cand_cnt <= hash_cache_cap) {
                                A7BloomBuildHashOnlyKernel<<<bgrid2, kBlockThreads, 0, stream>>>(
                                    d_cand_hashes.As<uint32_t>(), static_cast<uint64_t>(cand_cnt),
                                    s2_l1_w - 1u, s2_l2_w - 1u, skip_l2_precheck,
                                    d_b1.As<uint64_t>(), d_b2.As<uint64_t>());
                                A7BloomFilterHashOnlyKernel<<<bgrid2, kBlockThreads, 0, stream>>>(
                                    d_cand_rows.As<uint32_t>(), d_cand_hashes.As<uint32_t>(),
                                    static_cast<uint64_t>(cand_cnt), s2_l2_w - 1u,
                                    d_b2.As<uint64_t>(), d_cand_rows2.As<uint32_t>(),
                                    d_cand_cnt_ptr);
                            } else {
                                dispatch_bloom(/*is_stage2=*/true, /*run_build=*/true,
                                               /*gf=*/nullptr, d_cand_rows.As<uint32_t>(),
                                               static_cast<uint64_t>(cand_cnt), bgrid2,
                                               s2_l1_w - 1u, s2_l2_w - 1u,
                                               d_cand_rows2.As<uint32_t>(), cand_cnt, nullptr, 0u);
                            }
                            uint32_t cand_cnt2 = 0u;
                            if (!HipFail(hipGetLastError()) &&
                                !HipFail(hipMemcpyAsync(h_meta, d_cand_cnt_ptr,
                                                        sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                        stream)) &&
                                SyncStream(stream)) {
                                std::memcpy(&cand_cnt2, h_meta, sizeof(uint32_t));
                                d_cand_rows = std::move(d_cand_rows2);
                                cand_cnt = cand_cnt2;
                            }
                        }
                    }

                    d_cand_hashes.Reset();
                    d_b1.Reset();
                    d_b2.Reset();
                    if (cand_cnt == 0u && singleton_exact_eligible && needed_window <= 1048576ULL) {
                        // Zero multi-row candidates: every passing row is an exact singleton.
                        d_cand_rows.Reset();
                        const uint32_t need_singletons = static_cast<uint32_t>(needed_window);
                        DeviceBuf d_sing_rows;
                        auto *d_sing_cnt_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
                        if (d_sing_rows.Alloc(static_cast<size_t>(need_singletons) * sizeof(uint32_t),
                                              &tracker) &&
                            !HipFail(hipMemsetAsync(d_sing_cnt_ptr, 0, sizeof(uint32_t), stream))) {
                            const uint32_t sgrid = std::min<uint32_t>(512u, rgrid);
                            A7CollectSingletonsKernel<<<sgrid, kBlockThreads, 0, stream>>>(
                                ctx.aggs.global_filter, d_act_rows, nullptr, active_rows,
                                need_singletons, d_sing_rows.As<uint32_t>(), d_sing_cnt_ptr);
                            uint32_t h_sing_cnt = 0u;
                            if (!HipFail(hipGetLastError()) &&
                                !HipFail(hipMemcpyAsync(h_meta, d_sing_cnt_ptr,
                                                        sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                        stream)) &&
                                SyncStream(stream)) {
                                std::memcpy(&h_sing_cnt, h_meta, sizeof(uint32_t));
                                const uint64_t collected = std::min<uint64_t>(
                                    static_cast<uint64_t>(h_sing_cnt), needed_window);
                                if (collected == 0ULL) {
                                    total_groups = 0ULL;
                                    bloom_verified = true;
                                } else {
                                    DeviceBuf d_new_rep;
                                    DeviceBuf d_new_soa;
                                    AggSoaSet new_soa{};
                                    const size_t new_soa_bytes =
                                        EstimateAggSoaBytes(ctx.aggs, collected, false);
                                    if (d_new_rep.Alloc(static_cast<size_t>(collected) *
                                                            sizeof(uint32_t),
                                                        &tracker) &&
                                        d_new_soa.Alloc(new_soa_bytes, &tracker)) {
                                        BumpAlloc nba(d_new_soa.As<uint8_t>(), d_new_soa.bytes);
                                        if (AllocAndInitAggSoa(ctx.aggs, collected, nba, stream,
                                                               new_soa, false)) {
                                            A7PopulateSingletonSoaKernel<<<
                                                std::max<uint32_t>(1u, GridBlocksFor(collected)),
                                                kBlockThreads, 0, stream>>>(
                                                ctx.aggs, d_sing_rows.As<uint32_t>(), collected, 0u,
                                                d_new_rep.As<uint32_t>(), new_soa);
                                            if (!HipFail(hipGetLastError())) {
                                                deferred_agg_bufs.push_back(std::move(d_sing_rows));
                                                deferred_sync_guard.Arm(stream);
                                                d_rep_rows = std::move(d_new_rep);
                                                d_soa_buf = std::move(d_new_soa);
                                                soa = new_soa;
                                                total_groups = collected;
                                                bloom_verified = true;
                                            } else {
                                                (void)SyncStream(stream);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if (cand_cnt > 0u && static_cast<uint64_t>(cand_cnt) < active_rows) {
                        const uint64_t cand_ndv_est =
                            std::min<uint64_t>(static_cast<uint64_t>(cand_cnt), 16777216ULL);
                        // Pass d_row_gids_out = nullptr unless deferring non-ordering distinct so
                        // pure COUNT(*) and fused multi-agg run single-pass without d_row_slots.
                        const int32_t arc = AggregateRowsIntoSoa(
                            stream, h_meta, ctx, d_cand_rows.As<uint32_t>(), cand_cnt,
                            nullptr, cand_ndv_est, total_groups, d_rep_rows, d_soa_buf, soa,
                            tracker, pass1_row_gids_out, &deferred_agg_bufs,
                            defer_non_order_distinct);
                        if (!deferred_agg_bufs.empty()) deferred_sync_guard.Arm(stream);
                        if (arc == TENZZA_AGG_OK && total_groups > 0ULL) {
                            auto *d_ge2_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
                            if (d_sc_stage_cap >= sizeof(uint32_t) &&
                                !HipFail(hipMemsetAsync(d_ge2_ptr, 0, sizeof(uint32_t), stream))) {
                                uint32_t ge2 = 0u;
                                if (LaunchA7CountGeThreshGroups(
                                        stream,
                                        std::max<uint32_t>(1u, GridBlocksFor(total_groups)),
                                        soa.ptrs[order_idx].u64_a, total_groups, 2ULL, d_ge2_ptr) &&
                                    !HipFail(hipMemcpyAsync(h_meta, d_ge2_ptr, sizeof(uint32_t),
                                                            hipMemcpyDeviceToHost, stream)) &&
                                    SyncStream(stream)) {
                                    flush_deferred_after_sync();
                                    ctx.pending_default_stream_work = false;
                                    std::memcpy(&ge2, h_meta, sizeof(uint32_t));
                                    if (static_cast<uint64_t>(ge2) >= needed_window) {
                                        bloom_verified = true;
                                        if (defer_non_order_distinct &&
                                            (d_deferred_row_gids.ptr != nullptr ||
                                             defer_inline64_zero_slots)) {
                                            d_deferred_row_ids_owner = std::move(d_cand_rows);
                                            d_deferred_row_ids =
                                                d_deferred_row_ids_owner.As<uint32_t>();
                                            d_deferred_global_filter = nullptr;
                                            deferred_num_rows = static_cast<uint64_t>(cand_cnt);
                                            has_deferred_distinct = true;
                                        }
                                    } else if (singleton_exact_eligible &&
                                               (needed_window - static_cast<uint64_t>(ge2)) <=
                                                   1048576ULL &&
                                               ge2 <= (1u << 20u)) {
                                        // Exact multi-row + singleton path WITHOUT re-running
                                        // AggregateRowsIntoSoa: every multi-row group (count >= 2)
                                        // is already exact in [0..total_groups); build a tiny probe
                                        // table of ONLY the `ge2` keys and collect `need_singletons`
                                        // exact singleton rows (count == 1) in O(need_singletons)!
                                        if (!(defer_non_order_distinct && ge2 > 0u &&
                                              (d_deferred_row_gids.ptr != nullptr ||
                                               defer_inline64_zero_slots))) {
                                            d_cand_rows.Reset();
                                            d_deferred_row_gids.Reset();
                                        }
                                        const uint32_t need_singletons = static_cast<uint32_t>(
                                            needed_window - static_cast<uint64_t>(ge2));
                                        const uint64_t ptab_cap =
                                            (ge2 > 0u)
                                                ? NextPow2(std::max<uint64_t>(
                                                      64ULL, static_cast<uint64_t>(ge2) * 4ULL))
                                                : 0ULL;
                                        const size_t ptab_bytes =
                                            static_cast<size_t>(ptab_cap) * sizeof(uint64_t);
                                        DeviceBuf d_ge2_gids;
                                        DeviceBuf d_ge2_cur;
                                        DeviceBuf d_ge2_ht;
                                        DeviceBuf d_sing_rows;
                                        DeviceBuf d_sing_cnt;
                                        const bool alloc_ok =
                                            (ge2 == 0u ||
                                             (tracker.CanReserve(ptab_bytes + 65536u) &&
                                              d_ge2_gids.Alloc(static_cast<size_t>(ge2) *
                                                                   sizeof(uint32_t),
                                                               &tracker) &&
                                              d_ge2_cur.Alloc(sizeof(uint32_t), &tracker) &&
                                              d_ge2_ht.Alloc(ptab_bytes, &tracker) &&
                                              !HipFail(hipMemsetAsync(d_ge2_cur.ptr, 0,
                                                                      sizeof(uint32_t), stream)) &&
                                              !HipFail(hipMemsetAsync(d_ge2_ht.ptr, 0xFF,
                                                                      ptab_bytes, stream)))) &&
                                            d_sing_rows.Alloc(static_cast<size_t>(need_singletons) *
                                                                  sizeof(uint32_t),
                                                              &tracker) &&
                                            d_sing_cnt.Alloc(sizeof(uint32_t), &tracker) &&
                                            !HipFail(hipMemsetAsync(d_sing_cnt.ptr, 0,
                                                                    sizeof(uint32_t), stream));
                                        if (alloc_ok) {
                                            bool probe_ok = true;
                                            if (ge2 > 0u) {
                                                A7CollectGe2GidsKernel<<<
                                                    std::max<uint32_t>(
                                                        1u, GridBlocksFor(total_groups)),
                                                    kBlockThreads, 0, stream>>>(
                                                    soa.ptrs[order_idx].u64_a, total_groups, ge2,
                                                    d_ge2_gids.As<uint32_t>(),
                                                    d_ge2_cur.As<uint32_t>());
                                                const uint32_t pgrid =
                                                    std::max<uint32_t>(1u, GridBlocksFor(ge2));
                                                A7BuildGe2ProbeTableKernel<<<pgrid, kBlockThreads,
                                                                             0, stream>>>(
                                                    ctx.keys, key_hash_mode,
                                                    d_rep_rows.As<uint32_t>(),
                                                    d_ge2_gids.As<uint32_t>(), ge2,
                                                    d_ge2_ht.As<uint64_t>(), ptab_cap - 1ULL);
                                                if (HipFail(hipGetLastError())) probe_ok = false;
                                            }
                                            if (probe_ok) {
                                                const uint32_t sgrid = std::min<uint32_t>(512u, rgrid);
                                                A7CollectSingletonsExcludeGe2Kernel<<<
                                                    sgrid, kBlockThreads, 0, stream>>>(
                                                    ctx.keys, key_hash_mode, ctx.aggs.global_filter,
                                                    d_act_rows, active_rows,
                                                    d_ge2_ht.ptr ? d_ge2_ht.As<uint64_t>() : nullptr,
                                                    (ptab_cap > 0ULL) ? (ptab_cap - 1ULL) : 0ULL,
                                                    need_singletons, d_sing_rows.As<uint32_t>(),
                                                    d_sing_cnt.As<uint32_t>());
                                                uint32_t h_sing_cnt = 0u;
                                                if (!HipFail(hipGetLastError()) &&
                                                    !HipFail(hipMemcpyAsync(h_meta,
                                                                            d_sing_cnt.ptr,
                                                                            sizeof(uint32_t),
                                                                            hipMemcpyDeviceToHost,
                                                                            stream)) &&
                                                    SyncStream(stream)) {
                                                    std::memcpy(&h_sing_cnt, h_meta,
                                                                sizeof(uint32_t));
                                                    d_ge2_ht.Reset();
                                                    d_ge2_cur.Reset();
                                                    const uint64_t collected = std::min<uint64_t>(
                                                        static_cast<uint64_t>(h_sing_cnt),
                                                        static_cast<uint64_t>(need_singletons));
                                                    const uint64_t final_groups =
                                                        static_cast<uint64_t>(ge2) + collected;
                                                    if (final_groups == 0ULL) {
                                                        total_groups = 0ULL;
                                                        bloom_verified = true;
                                                    } else {
                                                        DeviceBuf d_new_rep;
                                                        DeviceBuf d_new_soa;
                                                        AggSoaSet new_soa{};
                                                        const size_t new_soa_bytes =
                                                            EstimateAggSoaBytes(ctx.aggs,
                                                                                final_groups,
                                                                                false);
                                                        const bool out_alloc_ok =
                                                            d_new_rep.Alloc(
                                                                static_cast<size_t>(final_groups) *
                                                                    sizeof(uint32_t),
                                                                &tracker) &&
                                                            d_new_soa.Alloc(new_soa_bytes,
                                                                            &tracker);
                                                        if (out_alloc_ok) {
                                                            BumpAlloc nba(d_new_soa.As<uint8_t>(),
                                                                          d_new_soa.bytes);
                                                            if (AllocAndInitAggSoa(ctx.aggs,
                                                                                   final_groups,
                                                                                   nba, stream,
                                                                                   new_soa,
                                                                                   false)) {
                                                                bool copy_ok = true;
                                                                if (ge2 > 0u) {
                                                                    A7CopySelectedGroupsSoaKernel<<<
                                                                        std::max<uint32_t>(
                                                                            1u, GridBlocksFor(ge2)),
                                                                        kBlockThreads, 0, stream>>>(
                                                                        ctx.aggs,
                                                                        d_rep_rows.As<uint32_t>(),
                                                                        soa,
                                                                        d_ge2_gids.As<uint32_t>(),
                                                                        ge2,
                                                                        d_new_rep.As<uint32_t>(),
                                                                        new_soa);
                                                                    if (HipFail(hipGetLastError())) {
                                                                        copy_ok = false;
                                                                    }
                                                                    if (copy_ok &&
                                                                        defer_non_order_distinct &&
                                                                        (d_deferred_row_gids.ptr !=
                                                                             nullptr ||
                                                                         defer_inline64_zero_slots)) {
                                                                        int32_t drc = TENZZA_AGG_OK;
                                                                        if (defer_inline64_zero_slots &&
                                                                            d_deferred_row_gids.ptr ==
                                                                                nullptr) {
                                                                            drc = ComputeDeferredTopKInline64Distinct(
                                                                                stream, h_meta,
                                                                                d_sc_stage,
                                                                                d_sc_stage_cap, ctx,
                                                                                key_pair32, nullptr,
                                                                                d_cand_rows
                                                                                    .As<uint32_t>(),
                                                                                static_cast<
                                                                                    uint64_t>(
                                                                                    cand_cnt),
                                                                                d_ge2_gids
                                                                                    .As<uint32_t>(),
                                                                                d_new_rep
                                                                                    .As<uint32_t>(),
                                                                                static_cast<
                                                                                    uint64_t>(ge2),
                                                                                /*scatter_into_old_soa=*/
                                                                                false, new_soa,
                                                                                tracker);
                                                                        } else {
                                                                            drc = ComputeDeferredDistinctForSelectedGroups(
                                                                                stream, h_meta,
                                                                                d_sc_stage,
                                                                                d_sc_stage_cap, ctx,
                                                                                nullptr,
                                                                                d_cand_rows
                                                                                    .As<uint32_t>(),
                                                                                d_deferred_row_gids
                                                                                    .As<uint32_t>(),
                                                                                static_cast<
                                                                                    uint64_t>(
                                                                                    cand_cnt),
                                                                                total_groups,
                                                                                d_ge2_gids
                                                                                    .As<uint32_t>(),
                                                                                static_cast<
                                                                                    uint64_t>(ge2),
                                                                                /*scatter_into_old_soa=*/
                                                                                false, new_soa,
                                                                                tracker);
                                                                        }
                                                                        d_deferred_row_gids.Reset();
                                                                        d_cand_rows.Reset();
                                                                        if (drc != TENZZA_AGG_OK) {
                                                                            copy_ok = false;
                                                                        }
                                                                    }
                                                                }
                                                                if (copy_ok && collected > 0ULL) {
                                                                    A7PopulateSingletonSoaKernel<<<
                                                                        std::max<uint32_t>(
                                                                            1u, GridBlocksFor(
                                                                                    collected)),
                                                                        kBlockThreads, 0, stream>>>(
                                                                        ctx.aggs,
                                                                        d_sing_rows.As<uint32_t>(),
                                                                        collected, ge2,
                                                                        d_new_rep.As<uint32_t>(),
                                                                        new_soa);
                                                                    if (HipFail(hipGetLastError())) {
                                                                        copy_ok = false;
                                                                    }
                                                                }
                                                                if (copy_ok) {
                                                                    if (d_rep_rows.ptr)
                                                                        deferred_agg_bufs.push_back(
                                                                            std::move(d_rep_rows));
                                                                    if (d_soa_buf.ptr)
                                                                        deferred_agg_bufs.push_back(
                                                                            std::move(d_soa_buf));
                                                                    if (d_ge2_gids.ptr)
                                                                        deferred_agg_bufs.push_back(
                                                                            std::move(d_ge2_gids));
                                                                    if (d_sing_rows.ptr)
                                                                        deferred_agg_bufs.push_back(
                                                                            std::move(d_sing_rows));
                                                                    deferred_sync_guard.Arm(stream);
                                                                    d_rep_rows =
                                                                        std::move(d_new_rep);
                                                                    d_soa_buf =
                                                                        std::move(d_new_soa);
                                                                    soa = new_soa;
                                                                    total_groups = final_groups;
                                                                    bloom_verified = true;
                                                                } else {
                                                                    (void)SyncStream(stream);
                                                                }
                                                            } else {
                                                                (void)SyncStream(stream);
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    (void)SyncStream(stream);
                                                }
                                            } else {
                                                (void)SyncStream(stream);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (!bloom_verified) {
                            sync_and_flush_deferred();
                            d_deferred_row_gids.Reset();
                            d_deferred_row_ids_owner.Reset();
                            has_deferred_distinct = false;
                        }
                    }
                }
            }
        }
    }
}

} // namespace tenzza::agg
