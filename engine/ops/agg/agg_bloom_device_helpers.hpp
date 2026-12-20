// SPDX-License-Identifier: Apache-2.0
// Shared Variant A7 CMS/Bloom constants, hash indexing, and SMEM VNative segment cursor helpers.
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"

namespace tenzza::agg {

constexpr uint32_t kBloomMinWords = 32768u;             // 32K * 8B = 256 KiB per level baseline
constexpr uint32_t kBloomMaxWords = 1u << 21u;          // 2M * 8B = 16 MiB/level symmetric cap (32 MiB total)
constexpr uint32_t kBloomLargeL1Words = 1u << 22u;      // 4M * 8B = 32 MiB L1 (uint64 atomicOr, L2-resident)
constexpr uint32_t kBloomLargeL2Words = 1u << 21u;      // 2M * 8B = 16 MiB L2 (48 MiB total, L2-resident)
constexpr uint32_t kBloomStage2HashCacheCap = 1u << 24u; // 16M * 4B = 64 MiB Stage-2 hash cache cap
constexpr uint64_t kA7RadixMaxCands = 32768ULL;
constexpr uint32_t kCms1WidthLarge = 1u << 22u;  // 4M * 4B = 16 MiB single-array L2-hot CMS
constexpr uint32_t kCms1WidthMed = 1u << 22u;    // 4M * 4B = 16 MiB single-array CMS
constexpr uint32_t kCms1WidthSmall = 1u << 21u;  // 2M * 4B = 8 MiB single-array CMS
constexpr uint32_t kCmsHhCap = 4096u;
constexpr uint32_t kCmsHhMask = kCmsHhCap - 1u;
constexpr uint32_t kCmsSmemSlots = 512u;         // 512-slot (8 KiB) wait-free SMEM combiner with reset
constexpr uint32_t kCmsSmemMask = kCmsSmemSlots - 1u;
constexpr uint32_t kCmsSmemResetThresh = 320u;
constexpr uint64_t kBloomStage2Seed = 0x9E3779B97F4A7C15ULL;
constexpr uint32_t kA7SkewSampleRows = 131072u;
constexpr uint32_t kA7SkewTableCap = 262144u;
constexpr uint32_t kA7SkewTableMask = kA7SkewTableCap - 1u;
constexpr uint32_t kA7ProbeTableCap = 512u;
constexpr uint32_t kA7ProbeTableMask = kA7ProbeTableCap - 1u;


#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ uint32_t Cms1IndexFromHash(uint64_t h, uint32_t cms_mask) {
    return (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) & cms_mask;
}

struct VNativeSegSmemPod {
    uint32_t seg_idx;
    uint32_t seg_base;
    uint64_t row_start;
    uint64_t row_end;
    uint32_t num_entries;
    uint32_t empty_code;
    uint32_t flags;
    const uint8_t *packed;
    const uint64_t *vwords;
    uint8_t num_keys;
    uint8_t fast_multi;
    uint8_t vn_key_idx;
    uint8_t _pad0;
    GaggDeviceCol cols[4];
};

static __device__ __noinline__ void ReloadVNativeSegSmemPodDev(const GaggFlexVarcharRef *fref,
                                                               uint64_t row,
                                                               VNativeSegSmemPod *dst) {
    VNativeSegSlot tmp{};
    tmp.seg_idx = dst->seg_idx;
    tmp.row_start = dst->row_start;
    tmp.row_end = dst->row_end;
    if (!ReloadVNativeSegSlotDev(*fref, row, tmp)) {
        dst->seg_idx = 0xFFFFFFFFu;
        dst->seg_base = 0xFFFFFFFFu;
        dst->row_start = 0ULL;
        dst->row_end = 0ULL;
        dst->num_entries = 0u;
        dst->empty_code = 0xFFFFFFFFu;
        dst->flags = 0u;
        dst->packed = nullptr;
        dst->vwords = nullptr;
        return;
    }
    dst->seg_idx = tmp.seg_idx;
    dst->seg_base = tmp.seg_base;
    dst->row_start = tmp.row_start;
    dst->row_end = tmp.row_end;
    dst->num_entries = tmp.num_entries;
    dst->empty_code =
        (tmp.seg_idx < fref->flex.vn.num_segs) ? fref->flex.vn.d_segs[tmp.seg_idx].empty_code
                                               : 0xFFFFFFFFu;
    dst->flags = tmp.flags;
    dst->packed = tmp.packed;
    dst->vwords = tmp.vwords;
}

__device__ inline void InitSharedVNativeSegPod(const GaggKeySet *d_keys,
                                               const GaggFlexVarcharRef *&s_vn1_fref,
                                               VNativeSegSmemPod &s_vn1) {
    const GaggFlexVarcharRef *fref = nullptr;
    s_vn1.seg_idx = 0xFFFFFFFFu;
    s_vn1.seg_base = 0xFFFFFFFFu;
    s_vn1.row_start = 0ULL;
    s_vn1.row_end = 0ULL;
    s_vn1.num_entries = 0u;
    s_vn1.empty_code = 0xFFFFFFFFu;
    s_vn1.flags = 0u;
    s_vn1.packed = nullptr;
    s_vn1.vwords = nullptr;
    s_vn1.num_keys = 0u;
    s_vn1.fast_multi = 0u;
    s_vn1.vn_key_idx = 0xFFu;
    s_vn1._pad0 = 0u;
    if (d_keys->num_keys >= 1u && d_keys->num_keys <= 4u) {
        bool ok = true;
        uint8_t vn_idx = 0xFFu;
        for (uint32_t k = 0u; k < d_keys->num_keys; ++k) {
            const GaggDeviceCol &col = d_keys->cols[k];
            if (col.is_flex_varchar != 0u) {
                if (vn_idx != 0xFFu || col.d_flex == nullptr || col.d_flex->flex.kind != 1 ||
                    col.d_flex->flex.d_row_ids != nullptr ||
                    col.d_flex->d_ephemeral_dict_h64 == nullptr) {
                    ok = false;
                    break;
                }
                vn_idx = static_cast<uint8_t>(k);
                fref = col.d_flex;
            } else if (col.dtype == TENZZA_DTYPE_VARCHAR || col.dtype == TENZZA_DTYPE_I128 ||
                       col.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                ok = false;
                break;
            } else {
                s_vn1.cols[k] = col;
            }
        }
        if (ok) {
            s_vn1.num_keys = static_cast<uint8_t>(d_keys->num_keys);
            s_vn1.fast_multi = 1u;
            s_vn1.vn_key_idx = vn_idx;
        } else {
            fref = nullptr;
        }
    }
    s_vn1_fref = fref;
}

__device__ inline void MaybeReloadSharedVNativeSegPod(const GaggFlexVarcharRef *vn1_fref,
                                                      const uint32_t *d_active_rows_or_null,
                                                      uint64_t base, uint32_t tid,
                                                      VNativeSegSmemPod &s_vn1) {
    if (vn1_fref == nullptr) return;
    const uint32_t r0 =
        d_active_rows_or_null ? d_active_rows_or_null[base] : static_cast<uint32_t>(base);
    if (s_vn1.seg_idx == 0xFFFFFFFFu || r0 < s_vn1.row_start || r0 >= s_vn1.row_end) {
        __syncthreads();
        if (tid == 0u) {
            ReloadVNativeSegSmemPodDev(vn1_fref, r0, &s_vn1);
        }
        __syncthreads();
    }
}

template <typename T>
__device__ __forceinline__ T CmsReadOnlyLoadT(const T *ptr) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return *ptr;
#else
    return __ldg(ptr);
#endif
}

__device__ inline uint64_t HashRowWithSharedVNativeSegPod(const GaggKeySet *d_keys,
                                                          const GaggFlexVarcharRef *vn1_fref,
                                                          const VNativeSegSmemPod &s_vn1,
                                                          uint32_t r) {
    if (s_vn1.fast_multi != 0u) {
        if (vn1_fref != nullptr &&
            (s_vn1.seg_idx == 0xFFFFFFFFu || r < s_vn1.row_start || r >= s_vn1.row_end ||
             ((s_vn1.flags >> 24u) & 1u) == 0u || s_vn1.seg_base == 0xFFFFFFFFu)) {
            return HashKeyTuple(*d_keys, r);
        }
        uint64_t h = 0x243F6A8885A308D3ULL;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (k >= s_vn1.num_keys) break;
            if (k == s_vn1.vn_key_idx) {
                const uint32_t row_in_seg = static_cast<uint32_t>(r - s_vn1.row_start);
                const uint8_t valid_kind = static_cast<uint8_t>((s_vn1.flags >> 16u) & 0xFFu);
                uint64_t term = 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k);
                if (tenzza::tl::ValidityBitIsValid(valid_kind, s_vn1.vwords, row_in_seg)) {
                    const uint8_t bit_width = static_cast<uint8_t>((s_vn1.flags >> 8u) & 0xFFu);
                    uint32_t code = 0u;
                    if (bit_width == 8u) {
                        code = static_cast<uint32_t>(CmsReadOnlyLoadT(s_vn1.packed + row_in_seg));
                    } else if (bit_width == 16u &&
                               (reinterpret_cast<uintptr_t>(s_vn1.packed) & 1u) == 0u) {
                        code = static_cast<uint32_t>(CmsReadOnlyLoadT(
                            reinterpret_cast<const uint16_t *>(s_vn1.packed) + row_in_seg));
                    } else {
                        code = tenzza::tl::UnpackBitpackedU32(s_vn1.packed, row_in_seg, bit_width);
                    }
                    if (code != 0u && code < s_vn1.num_entries) {
                        term = (code == s_vn1.empty_code)
                                   ? 0xBF58476D1CE4E5B9ULL
                                   : ReadOnlyLoadU64(
                                         &vn1_fref->d_ephemeral_dict_h64[s_vn1.seg_base + code]);
                    }
                }
                h = CombineHash64(h, term);
            } else {
                const GaggDeviceCol &col = s_vn1.cols[k];
                if (col.has_nulls != 0u && !ColRowValidFixed(col, r)) {
                    h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    uint64_t ord = 0ULL;
                    if (col.data != nullptr && (col.fixed_width == 0u || col.fixed_width == 8u) &&
                        col.dtype == TENZZA_DTYPE_I64) {
                        ord = StreamLoadU64(static_cast<const uint64_t *>(col.data) + r) ^
                              0x8000000000000000ULL;
                    } else if (col.data != nullptr &&
                               (col.fixed_width == 0u || col.fixed_width == 4u) &&
                               col.dtype == TENZZA_DTYPE_I32) {
                        ord = static_cast<uint64_t>(
                            StreamLoadU32(static_cast<const uint32_t *>(col.data) + r) ^
                            0x80000000u);
                    } else if (col.data != nullptr && col.fixed_width == 4u &&
                               col.dtype == TENZZA_DTYPE_I64) {
                        const uint64_t sx = static_cast<uint64_t>(static_cast<int64_t>(
                            static_cast<int32_t>(
                                StreamLoadU32(static_cast<const uint32_t *>(col.data) + r))));
                        ord = sx ^ 0x8000000000000000ULL;
                    } else if (col.data != nullptr &&
                               (col.fixed_width == 0u || col.fixed_width == 1u) &&
                               col.dtype == TENZZA_DTYPE_U8) {
                        ord = static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[r]);
                    } else if (col.data != nullptr && col.fixed_width == 1u &&
                               col.dtype == TENZZA_DTYPE_I64) {
                        const uint64_t sx = static_cast<uint64_t>(static_cast<int64_t>(
                            static_cast<int8_t>(static_cast<const uint8_t *>(col.data)[r])));
                        ord = sx ^ 0x8000000000000000ULL;
                    } else {
                        ord = EncodeTotalOrderKey64Fixed(col, r);
                    }
                    h = CombineHash64(h, SplitMix64(ord));
                }
            }
        }
        return (h == 0ULL) ? 1ULL : h;
    }
    return HashKeyTuple(*d_keys, r);
}

// Register-hoisted non-null fixed-key decoder for CMS Pass 1 & Pass 2 loops (bit-exact with
// EncodeTotalOrderKey64Fixed / FastStreamEncodeKey64, eliminating per-row SMEM reloads/switches).

#endif // __CUDACC__ || __HIPCC__

} // namespace tenzza::agg
