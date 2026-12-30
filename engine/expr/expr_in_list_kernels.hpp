// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Decimal exponent and compressed date parsing changes are licensed under MITNAR-1.0.
// Interval cast diagnostics are licensed under LicenseRef-MITNAR-1.0.
// GPU device helpers and kernels for extended expression operators:
//   - Large-list `col [NOT] IN (list_col)` (fixed-width, INT128, FLAT/compressed VARCHAR)
//   - `TRY_CAST(VARCHAR AS target)` (FLAT, VARCHAR_NATIVE_REF, VARCHAR_DICT_REF)
// Included by engine/expr/expr_in_list.hip.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#if !defined(__CUDACC__) && !defined(__HIPCC__)
#error "expr_in_list_kernels.hpp is device-TU-only; never include from host .cpp!"
#endif

#pragma once

#include "common/text_and_format/printf_and_cast_rules.hpp"
#include "common/text_and_format/utc_offset.hpp"
#include "expr/expr_bytecode_vm.hpp"
#include "expr/expr_compressed_reader.hpp"
#include "expr/expr_interval_parse.hpp"
#include "tenzza_expr_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "storage/block_fsst_sym_cache.hpp"
#include "storage/column_store_internal.hpp"
#include "storage/vnative_dict_view.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace tenzza::expr::ext::in_list_detail {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kInListSmemKeysCap = 256u;
constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

// Wave32/wave64-safe warp-ballot LSB-first validity bitmask packer (256 rows -> 4 uint64_t words).
// MUST be called uniformly by all threads in the block!
// Barrier contract: does NOT guarantee a block barrier when dst_valid == nullptr or on ROCm
// wave64; callers that reuse other __shared__ state across tiles MUST call __syncthreads()
// before overwriting that shared state.
__device__ __forceinline__ void PackBlockValidBits(uint32_t *s_warp_masks, uint8_t valid_flag,
                                                   uint64_t block_row, uint64_t total_rows,
                                                   uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    const int pred = (valid_flag != 0u) ? 1 : 0;
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if (warpSize == 64) {
        const uint64_t word = static_cast<uint64_t>(__ballot(pred));
        if ((tid & 63u) == 0u) {
            const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid >> 6u);
            if ((word_idx << 6u) < total_rows) dst_valid[word_idx] = word;
        }
        return;
    }
    const uint32_t m = static_cast<uint32_t>(__ballot(pred));
#else
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, pred);
#endif
    if ((tid & 31u) == 0u) s_warp_masks[tid >> 5u] = m;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
        if ((word_idx << 6u) < total_rows) {
            const uint64_t lo = static_cast<uint64_t>(s_warp_masks[tid * 2u]);
            const uint64_t hi = static_cast<uint64_t>(s_warp_masks[tid * 2u + 1u]);
            dst_valid[word_idx] = lo | (hi << 32u);
        }
    }
    __syncthreads();
}

// Unified device view over FLAT, VARCHAR_NATIVE_REF, and VARCHAR_DICT_REF string columns.
struct VarcharSrcDev {
    int32_t is_flex = 0; // 0 = FLAT, 1 = FlexStrColDev, 2 = VARCHAR_DICT_TRANSIENT
    const uint8_t *flat_data = nullptr;
    const uint32_t *flat_offsets = nullptr;
    const uint32_t *flat_lengths = nullptr;
    const uint64_t *flat_valid_bits = nullptr;
    uint64_t flat_byte_count = 0ULL;
    const uint32_t *tdict_codes = nullptr;
    const uint64_t *tdict_valid_bits = nullptr;
    const int32_t *tdict_indexed_row_ids = nullptr;
    uint32_t tdict_cardinality = 0u;
    tenzza::storage::internal::FlexStrColDev flex{};
};

__device__ __forceinline__ VarcharNativeRowSpan ReadVarcharSrcRowDev(
    const VarcharSrcDev &src, uint64_t row, const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    if (src.is_flex == 1) {
        return tenzza::storage::internal::ReadFlexStrRowDev(src.flex, row, sym_out, slen_out);
    }
    VarcharNativeRowSpan sp{};
    if (src.is_flex == 2) {
        uint64_t src_row = row;
        if (src.tdict_indexed_row_ids != nullptr) {
            const int32_t mapped = src.tdict_indexed_row_ids[row];
            if (mapped < 0) {
                sp.is_null = 1u;
                return sp;
            }
            src_row = static_cast<uint64_t>(mapped);
        }
        if (!tenzza::expr::BitmaskValid(src.flat_valid_bits, src_row)) {
            sp.is_null = 1u;
            return sp;
        }
        const uint32_t code = src.tdict_codes[src_row];
        if (code == 0xFFFFFFFFu || code >= src.tdict_cardinality ||
            !tenzza::expr::BitmaskValid(src.tdict_valid_bits, code)) {
            sp.is_null = 1u;
            return sp;
        }
        const uint32_t off = src.flat_offsets[code];
        const uint32_t len = (src.flat_lengths != nullptr)
                                 ? src.flat_lengths[code]
                                 : ((src.flat_offsets[code + 1u] >= off)
                                        ? (src.flat_offsets[code + 1u] - off)
                                        : 0u);
        sp.len = len;
        sp.ptr = (len > 0u && src.flat_data != nullptr) ? (src.flat_data + off) : nullptr;
        return sp;
    }
    if (!tenzza::expr::BitmaskValid(src.flat_valid_bits, row)) {
        sp.is_null = 1u;
        return sp;
    }
    const uint32_t off = src.flat_offsets[row];
    const uint32_t len = (src.flat_lengths != nullptr)
                             ? src.flat_lengths[row]
                             : ((src.flat_offsets[row + 1ULL] >= off)
                                    ? (src.flat_offsets[row + 1ULL] - off)
                                    : 0u);
    sp.len = len;
    sp.ptr = (len > 0u && src.flat_data != nullptr) ? (src.flat_data + off) : nullptr;
    return sp;
}

// Bit-exact hash matching VNativeRowHash64Dev for both flat and FSST strings.
__device__ __forceinline__ uint64_t HashFlatStr64Dev(const uint8_t *ptr, uint32_t len) {
    if (len == 0u) return 0xBF58476D1CE4E5B9ULL;
    return HashBytes64(ptr, 0u, len);
}

inline size_t NextPow2(size_t n) {
    size_t p = 64u;
    while (p < n && p < (std::numeric_limits<size_t>::max() >> 1u)) p <<= 1u;
    return p;
}

// ===========================================================================
// 1. Large-List `col [NOT] IN (list_col)` (Fixed, I128, & FLAT/Comp VARCHAR)
// ===========================================================================

__device__ __forceinline__ uint64_t EncodeInKey64(uint8_t dtype, uint64_t raw) {
    switch (dtype) {
    case TENZZA_DTYPE_BOOL:
        return (raw != 0ULL) ? 1ULL : 0ULL;
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        return raw ^ 0x8000000000000000ULL;
    case TENZZA_DTYPE_U8:
        return raw & 0xFFULL;
    case TENZZA_DTYPE_U16:
        return raw & 0xFFFFULL;
    case TENZZA_DTYPE_U32:
        return raw & 0xFFFFFFFFULL;
    case TENZZA_DTYPE_U64:
        return raw;
    case TENZZA_DTYPE_F32:
        return static_cast<uint64_t>(
            tenzza::runtime::semantics::FloatTotalOrderKey(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(raw))));
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::semantics::DoubleTotalOrderKey(tenzza::runtime::semantics::BitsToDouble(raw));
    default:
        return raw;
    }
}

__global__ __launch_bounds__(kBlockThreads) void FillConstBoolKernel(
    uint64_t row_count, uint8_t val, uint8_t valid_flag, uint8_t *dst_bool, uint64_t *dst_valid) {
    __shared__ uint32_t s_valid[8];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            dst_bool[row] = val;
            vf = valid_flag;
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
}

__global__ __launch_bounds__(kBlockThreads) void ExtractFixedListKeysKernel(
    tenzza::expr::ExprDeviceCol list_col, uint64_t list_count, uint64_t *d_keys_out,
    uint32_t *d_meta) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < list_count; i += stride) {
        uint64_t raw = 0ULL;
        bool valid = false;
        tenzza::expr::LoadScalar64FromCol(list_col, i, raw, valid);
        if (!valid) {
            atomicOr(&d_meta[0], 1u);
            continue;
        }
        const uint32_t pos = atomicAdd(&d_meta[1], 1u);
        d_keys_out[pos] = EncodeInKey64(list_col.dtype, raw);
    }
}

__device__ __forceinline__ bool BinarySearchU64(const uint64_t *sorted, uint32_t count,
                                                uint64_t target) {
    uint32_t lo = 0u;
    uint32_t hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t v = sorted[mid];
        if (v < target) {
            lo = mid + 1u;
        } else if (v > target) {
            hi = mid;
        } else {
            return true;
        }
    }
    return false;
}

struct EmptyInListSegCache {
    uint32_t unused;
};

template <bool kHasCompressed>
__global__ __launch_bounds__(kBlockThreads) void EvalFixedInListKernel(
    tenzza::expr::CompressedFixedColDev col, uint64_t row_count, const uint64_t *d_sorted_keys,
    uint32_t num_keys, uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool,
    uint64_t *dst_valid, uint32_t *d_any_null, uint32_t *d_fallback) {
    __shared__ uint32_t s_valid[8];
    __shared__ uint64_t s_keys[kInListSmemKeysCap];
    __shared__ std::conditional_t<kHasCompressed, tenzza::expr::BlockFixedSegCache,
                                  EmptyInListSegCache>
        s_seg_cache;
    const uint32_t tid = threadIdx.x;

    const bool use_smem_keys = (num_keys <= kInListSmemKeysCap);
    if (use_smem_keys) {
        if (tid < num_keys) s_keys[tid] = d_sorted_keys[tid];
        __syncthreads();
    }
    const uint64_t *keys_ptr = use_smem_keys ? s_keys : d_sorted_keys;
    const uint64_t key_min = keys_ptr[0];
    const uint64_t key_max = keys_ptr[num_keys - 1u];

    if constexpr (kHasCompressed) {
        tenzza::expr::InitBlockFixedSegCache(s_seg_cache);
    } else {
        (void)s_seg_cache;
        (void)d_fallback;
    }

    const uint64_t total_blocks = (row_count + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t chunk_blocks = (total_blocks + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk_blocks;
    const uint64_t blk_end =
        (blk_start + chunk_blocks < total_blocks) ? (blk_start + chunk_blocks) : total_blocks;
    uint32_t local_null = 0u;
    uint32_t local_fb = 0u;

    for (uint64_t blk = blk_start; blk < blk_end; ++blk) {
        const uint64_t block_row = blk * kBlockThreads;
        const tenzza::expr::BlockFixedSegCache *cache_ptr = nullptr;
        if constexpr (kHasCompressed) {
            const uint64_t block_end =
                (block_row + kBlockThreads < row_count) ? (block_row + kBlockThreads) : row_count;
            tenzza::expr::LoadBlockFixedSegCache(&col, 1u, block_row, block_end - 1ULL, s_seg_cache,
                                                 /*allow_reuse=*/true);
            cache_ptr = &s_seg_cache;
        }
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            uint64_t raw = 0ULL;
            bool in_valid = false;
            bool need_fb = false;
            tenzza::expr::LoadCompressedFixedScalar64Dev(col, 0u, row, cache_ptr, raw, in_valid,
                                                         need_fb);
            if constexpr (kHasCompressed) {
                if (need_fb) {
                    local_fb = 1u;
                    dst_bool[row] = 0u;
                    vf = 0u;
                }
            }
            if (!need_fb) {
                if (!in_valid) {
                    dst_bool[row] = 0u;
                    vf = 0u;
                    local_null = 1u;
                } else {
                    const uint64_t k = EncodeInKey64(col.dtype, raw);
                    const bool found = (k >= key_min && k <= key_max) &&
                                       BinarySearchU64(keys_ptr, num_keys, k);
                    if (found) {
                        dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                        vf = 1u;
                    } else if (eff_list_has_null != 0u) {
                        dst_bool[row] = 0u;
                        vf = 0u;
                        local_null = 1u;
                    } else {
                        dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                        vf = 1u;
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
    if constexpr (kHasCompressed) {
        if (local_fb != 0u) atomicOr(d_fallback, 1u);
    } else {
        (void)local_fb;
    }
}

__device__ __forceinline__ uint64_t HashI128Dev(TenzzaI128 v) {
    uint64_t h = v.lo ^ (static_cast<uint64_t>(v.hi) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30u;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27u;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31u);
}

__global__ __launch_bounds__(kBlockThreads) void BuildI128InHashKernel(
    const TenzzaI128 *list_data, const uint64_t *list_valid, uint64_t list_count,
    uint32_t *d_ht_idx, size_t cap_mask, uint32_t *d_meta) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < list_count; i += stride) {
        if (!tenzza::expr::BitmaskValid(list_valid, i)) {
            atomicOr(&d_meta[0], 1u);
            continue;
        }
        atomicAdd(&d_meta[1], 1u);
        const uint64_t h = HashI128Dev(list_data[i]);
        size_t slot = static_cast<size_t>(h) & cap_mask;
        const uint32_t tag = static_cast<uint32_t>(i + 1ULL);
        for (;;) {
            const uint32_t prev = atomicCAS(&d_ht_idx[slot], 0u, tag);
            if (prev == 0u) break;
            slot = (slot + 1u) & cap_mask;
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void EvalI128InListKernel(
    const TenzzaI128 *col_data, const uint64_t *col_valid, uint64_t row_count,
    const TenzzaI128 *list_data, const uint32_t *d_ht_idx, size_t cap_mask,
    uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool, uint64_t *dst_valid,
    uint32_t *d_any_null) {
    __shared__ uint32_t s_valid[8];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            if (!tenzza::expr::BitmaskValid(col_valid, row)) {
                dst_bool[row] = 0u;
                vf = 0u;
                local_null = 1u;
            } else {
                const TenzzaI128 v = col_data[row];
                const uint64_t h = HashI128Dev(v);
                size_t slot = static_cast<size_t>(h) & cap_mask;
                bool found = false;
                for (;;) {
                    const uint32_t tag = d_ht_idx[slot];
                    if (tag == 0u) break;
                    const TenzzaI128 cand = list_data[tag - 1u];
                    if (cand.lo == v.lo && cand.hi == v.hi) {
                        found = true;
                        break;
                    }
                    slot = (slot + 1u) & cap_mask;
                }
                if (found) {
                    dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                    vf = 1u;
                } else if (eff_list_has_null != 0u) {
                    dst_bool[row] = 0u;
                    vf = 0u;
                    local_null = 1u;
                } else {
                    dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

__global__ __launch_bounds__(kBlockThreads) void BuildVarcharInHashKernel(
    const uint8_t *list_data, const uint32_t *list_offsets, const uint32_t *list_lengths,
    const uint64_t *list_valid, uint64_t list_count, uint32_t *d_ht_idx, uint64_t *d_ht_hash,
    size_t cap_mask, uint32_t *d_meta) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < list_count; i += stride) {
        if (!tenzza::expr::BitmaskValid(list_valid, i)) {
            atomicOr(&d_meta[0], 1u);
            continue;
        }
        atomicAdd(&d_meta[1], 1u);
        const uint32_t off = list_offsets[i];
        const uint32_t len = (list_lengths != nullptr)
                                 ? list_lengths[i]
                                 : ((list_offsets[i + 1ULL] >= off)
                                        ? (list_offsets[i + 1ULL] - off)
                                        : 0u);
        const uint8_t *p = (len > 0u && list_data != nullptr) ? (list_data + off) : nullptr;
        const uint64_t h = HashFlatStr64Dev(p, len);
        size_t slot = static_cast<size_t>(h) & cap_mask;
        const uint32_t tag = static_cast<uint32_t>(i + 1ULL);
        for (;;) {
            const uint32_t prev = atomicCAS(&d_ht_idx[slot], 0u, tag);
            if (prev == 0u) {
                d_ht_hash[slot] = h;
                break;
            }
            slot = (slot + 1u) & cap_mask;
        }
    }
}

__device__ __forceinline__ bool ProbeVarcharInHashDev(
    const VarcharNativeRowSpan &sp, const uint64_t *sym, const uint8_t *slen,
    const uint8_t *list_data, const uint32_t *list_offsets, const uint32_t *list_lengths,
    const uint32_t *d_ht_idx, const uint64_t *d_ht_hash, size_t cap_mask) {
    const uint64_t h = tenzza::storage::internal::VNativeRowHash64Dev(sp, sym, slen);
    size_t slot = static_cast<size_t>(h) & cap_mask;
    for (;;) {
        const uint32_t tag = d_ht_idx[slot];
        if (tag == 0u) return false;
        if (d_ht_hash[slot] == h) {
            const uint32_t lidx = tag - 1u;
            const uint32_t loff = list_offsets[lidx];
            const uint32_t llen = (list_lengths != nullptr)
                                      ? list_lengths[lidx]
                                      : ((list_offsets[lidx + 1u] >= loff)
                                             ? (list_offsets[lidx + 1u] - loff)
                                             : 0u);
            const uint8_t *lptr =
                (llen > 0u && list_data != nullptr) ? (list_data + loff) : nullptr;
            const bool eq =
                (sp.is_fsst != 0u)
                    ? FsstEqualsFlat(sp.ptr, 0u, sp.len, sym, slen, lptr, llen)
                    : ((sp.len == llen) &&
                       (llen == 0u ||
                        tenzza::storage::internal::BytesEqUnaligned(sp.ptr, lptr, llen)));
            if (eq) return true;
        }
        slot = (slot + 1u) & cap_mask;
    }
}

__global__ __launch_bounds__(kBlockThreads) void EvalDictEntriesInListKernel(
    VarcharSrcDev col_src, uint8_t dict_kind, uint32_t total_entries,
    const uint32_t *d_seg_entry_base, const uint8_t *list_data, const uint32_t *list_offsets,
    const uint32_t *list_lengths, const uint32_t *d_ht_idx, const uint64_t *d_ht_hash,
    size_t cap_mask, uint8_t *d_entry_res) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t eid64 = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         eid64 < static_cast<uint64_t>(total_entries); eid64 += stride) {
        const uint32_t eid = static_cast<uint32_t>(eid64);
        VarcharNativeRowSpan sp{};
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        if (dict_kind == 2u) {
            if (eid >= total_entries || !tenzza::expr::BitmaskValid(col_src.tdict_valid_bits, eid)) {
                sp.is_null = 1u;
            } else {
                const uint32_t off = col_src.flat_offsets[eid];
                sp.len = col_src.flat_lengths
                             ? col_src.flat_lengths[eid]
                             : ((col_src.flat_offsets[eid + 1u] >= off)
                                    ? (col_src.flat_offsets[eid + 1u] - off)
                                    : 0u);
                sp.ptr = (sp.len > 0u && col_src.flat_data) ? (col_src.flat_data + off) : nullptr;
            }
        } else if (dict_kind == 1u) {
            if (eid > 0u && eid <= col_src.flex.dict_num_unique) {
                sp.len = col_src.flex.d_dict_len[eid];
                sp.ptr = (sp.len > 0u) ? (col_src.flex.d_dict_bytes + col_src.flex.d_dict_off[eid]) : nullptr;
            }
        } else {
            uint32_t lo = 0u, hi = col_src.flex.vn.num_segs;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (d_seg_entry_base[mid] <= eid) lo = mid; else hi = mid;
            }
            const auto sv = tenzza::storage::VNativeDictSegView::FromColView(
                col_src.flex.vn, col_src.flex.vn.d_segs[lo]);
            sp = sv.ReadEntryRaw(eid - d_seg_entry_base[lo]);
            if (sp.is_fsst != 0u && sv.HasGlobalFsstTables()) { sym = sv.fsst_syms; slen = sv.fsst_slens; }
            else { sp.is_fsst = 0u; }
        }
        d_entry_res[eid] = (sp.is_null != 0u) ? 2u
            : (ProbeVarcharInHashDev(sp, sym, slen, list_data, list_offsets, list_lengths, d_ht_idx, d_ht_hash, cap_mask) ? 1u : 0u);
    }
}

__global__ __launch_bounds__(kBlockThreads) void BroadcastDictInListKernel(
    VarcharSrcDev col_src, uint8_t dict_kind, uint32_t total_entries,
    const uint32_t *d_seg_entry_base, const uint8_t *d_entry_res, uint64_t row_count,
    uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool, uint64_t *dst_valid,
    uint32_t *d_any_null) {
    __shared__ uint32_t s_valid[8];
    __shared__ uint32_t s_seg_idx;
    __shared__ uint8_t s_seg_uniform;
    __shared__ tenzza::storage::internal::VarcharNativeSegDesc s_seg;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        if (dict_kind == 0u) {
            __syncthreads();
            if (tid == 0u) {
                s_seg_uniform = 0u;
                uint32_t r_in = 0u;
                const uint32_t s0 = tenzza::storage::internal::FindVNativeSegDev(col_src.flex.vn, block_row, r_in);
                if (s0 != 0xFFFFFFFFu) {
                    const auto seg0 = col_src.flex.vn.d_segs[s0];
                    const uint64_t bend = (block_row + kBlockThreads < row_count) ? (block_row + kBlockThreads) : row_count;
                    if (bend <= seg0.row_start + static_cast<uint64_t>(seg0.row_count)) {
                        s_seg_idx = s0; s_seg = seg0; s_seg_uniform = 1u;
                    }
                }
            }
            __syncthreads();
        }
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            uint8_t res = 2u; // 2 = NULL, 1 = found, 0 = not found
            if (dict_kind == 2u) {
                uint64_t sr = row; bool ok_r = true;
                if (col_src.tdict_indexed_row_ids != nullptr) {
                    const int32_t m = col_src.tdict_indexed_row_ids[row];
                    if (m < 0) ok_r = false; else sr = static_cast<uint64_t>(m);
                }
                if (ok_r && tenzza::expr::BitmaskValid(col_src.flat_valid_bits, sr)) {
                    const uint32_t code = col_src.tdict_codes[sr];
                    if (code != 0xFFFFFFFFu && code < total_entries) res = d_entry_res[code];
                }
            } else if (dict_kind == 1u) {
                const uint32_t code = col_src.flex.d_dict_codes[row];
                if (code != 0xFFFFFFFFu) res = d_entry_res[(code < total_entries) ? code : 0u];
            } else {
                uint32_t sidx = 0xFFFFFFFFu, r_in = 0u;
                tenzza::storage::internal::VarcharNativeSegDesc seg{};
                if (s_seg_uniform != 0u) {
                    sidx = s_seg_idx; seg = s_seg; r_in = static_cast<uint32_t>(row - seg.row_start);
                } else {
                    sidx = tenzza::storage::internal::FindVNativeSegDev(col_src.flex.vn, row, r_in);
                    if (sidx != 0xFFFFFFFFu) seg = col_src.flex.vn.d_segs[sidx];
                }
                if (sidx != 0xFFFFFFFFu) {
                    const uint64_t *vw = (seg.valid_kind == TENZZA_VALID_BITMASK && col_src.flex.vn.d_valid_bits)
                        ? (col_src.flex.vn.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
                    if (tenzza::tl::ValidityBitIsValid(seg.valid_kind, vw, r_in)) {
                        const uint32_t code = tenzza::tl::UnpackBitpackedU32(
                            col_src.flex.vn.d_packed ? (col_src.flex.vn.d_packed + seg.packed_off) : nullptr, r_in, seg.bit_width);
                        if (code > 0u && code < seg.num_entries) res = d_entry_res[d_seg_entry_base[sidx] + code];
                    }
                }
            }
            if (res == 2u) {
                dst_bool[row] = 0u;
                local_null = 1u;
            } else if (res == 1u) {
                dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                vf = 1u;
            } else if (eff_list_has_null != 0u) {
                dst_bool[row] = 0u;
                local_null = 1u;
            } else {
                dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

__global__ __launch_bounds__(kBlockThreads) void EvalVarcharInListKernel(
    VarcharSrcDev col, uint64_t row_count, const uint8_t *list_data, const uint32_t *list_offsets,
    const uint32_t *list_lengths, const uint32_t *d_ht_idx, const uint64_t *d_ht_hash,
    size_t cap_mask, uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool,
    uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint32_t s_valid[8];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadVarcharSrcRowDev(col, row, sym, slen);
            if (sp.is_null != 0u) {
                dst_bool[row] = 0u;
                vf = 0u;
                local_null = 1u;
            } else {
                const bool found = ProbeVarcharInHashDev(sp, sym, slen, list_data, list_offsets,
                                                         list_lengths, d_ht_idx, d_ht_hash, cap_mask);
                if (found) {
                    dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                    vf = 1u;
                } else if (eff_list_has_null != 0u) {
                    dst_bool[row] = 0u;
                    vf = 0u;
                    local_null = 1u;
                } else {
                    dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

// ===========================================================================
// 3. GPU `TRY_CAST(VARCHAR AS target)` (DuckDB 1.3.0 Parsing Semantics)
// ===========================================================================

using tenzza::common::text::printf_cast::AsciiLower;
using tenzza::common::text::printf_cast::IsAsciiDigit;
using tenzza::common::text::printf_cast::IsAsciiSpace;
using tenzza::common::text::printf_cast::MatchCiLiteral;
using tenzza::common::text::printf_cast::ParseBoolDuckDB;

// Shared exact decimal-digit-stream parser used by DECIMAL64 and integer decimal fallback.
// Parses [+-]? digits [._digits]* [eE [+-]? digits] (already trimmed).
__device__ inline __int128 Pow10I128Dev(uint32_t e) {
    __int128 p = 1;
    for (uint32_t i = 0u; i < e; ++i) p *= 10;
    return p;
}

__device__ inline bool ParseHugeint128DuckDB(const uint8_t *s, uint32_t len, TenzzaI128 &out) {
    uint32_t p = 0u;
    while (p < len && IsAsciiSpace(s[p])) ++p;
    if (p >= len) return false;
    const bool neg = (s[p] == static_cast<uint8_t>('-'));
    if (!neg && len - p >= 2u && s[p] == static_cast<uint8_t>('0') &&
        (AsciiLower(s[p + 1u]) == 'x' || AsciiLower(s[p + 1u]) == 'b')) return false;
    const uint32_t start = (neg || s[p] == static_cast<uint8_t>('+')) ? (p + 1u) : p;
    constexpr __int128 kI128Min = static_cast<__int128>(static_cast<unsigned __int128>(1) << 127u);
    constexpr __int128 kI128Max = ~kI128Min;
    __int128 res = 0, dec = 0; int64_t dec_int = 0LL; uint32_t dec_id = 0u, dec_td = 0u;
    auto flush_dec = [&]() -> bool {
        if (dec_id == 0u) return true;
        if (dec != 0) {
            if (dec_id > 38u) return false;
            const __int128 pw = Pow10I128Dev(dec_id);
            if (dec > kI128Max / pw) return false;
            dec *= pw;
            if (dec > kI128Max - static_cast<__int128>(dec_int)) return false;
            dec += static_cast<__int128>(dec_int);
        } else { dec = static_cast<__int128>(dec_int); }
        dec_td += dec_id; dec_int = 0LL; dec_id = 0u; return true;
    };
    auto on_fin = [&]() -> bool {
        if (!flush_dec()) return false;
        if (dec != 0 && dec_td != 0u) {
            while (dec_td > 38u) { dec /= Pow10I128Dev(38u); dec_td -= 38u; }
            dec /= Pow10I128Dev(dec_td - 1u);
            if (dec >= 5) {
                if (neg) { if (res == kI128Min) return false; --res; }
                else { if (res == kI128Max) return false; ++res; }
            }
        }
        out.lo = static_cast<uint64_t>(static_cast<unsigned __int128>(res));
        out.hi = static_cast<int64_t>(static_cast<unsigned __int128>(res) >> 64u);
        return true;
    };
    auto on_dig = [&](uint8_t d) -> bool {
        if (neg) { if (res < (kI128Min + d) / 10) return false; res = res * 10 - d; }
        else { if (res > (kI128Max - d) / 10) return false; res = res * 10 + d; }
        return true;
    };
    auto on_dec = [&](uint8_t d) -> bool {
        if (dec_int > (INT64_MAX - static_cast<int64_t>(d)) / 10LL && !flush_dec()) return false;
        dec_int = dec_int * 10LL + static_cast<int64_t>(d); ++dec_id;
        return true;
    };
    auto on_exp = [&](int16_t exp_val) -> bool {
        const int32_t e = static_cast<int32_t>(exp_val);
        if (e < -38) { res = 0; dec = 0; dec_int = 0LL; dec_id = 0u; dec_td = 0u; return on_fin(); }
        if (e < 0) {
            const __int128 pw = Pow10I128Dev(static_cast<uint32_t>(-e));
            __int128 rem = res % pw; res /= pw; if (rem < 0) rem = -rem;
            dec = rem; dec_td = static_cast<uint32_t>(-e); dec_int = 0LL; dec_id = 0u;
            return on_fin();
        }
        if (res != 0) {
            if (e > 38) return false;
            const __int128 pw = Pow10I128Dev(static_cast<uint32_t>(e));
            if (res < kI128Min / pw || res > kI128Max / pw) return false;
            res *= pw;
        }
        if (!flush_dec()) return false;
        if (dec == 0) return on_fin();
        const int32_t de = e - static_cast<int32_t>(dec_td);
        __int128 rem = 0;
        if (de < 0) {
            if (de < -38) return false;
            const __int128 pw = Pow10I128Dev(static_cast<uint32_t>(-de));
            rem = dec % pw; dec /= pw; dec_td -= static_cast<uint32_t>(e);
        } else {
            if (de > 38) return false;
            const __int128 pw = Pow10I128Dev(static_cast<uint32_t>(de));
            if (dec > kI128Max / pw) return false;
            dec *= pw; dec_td = 0u;
        }
        if (neg) { if (res < kI128Min + dec) return false; res -= dec; }
        else { if (res > kI128Max - dec) return false; res += dec; }
        dec = rem; return on_fin();
    };
    return tenzza::common::text::printf_cast::RunDuckDbIntCastLoop(s, len, start, on_dig, on_dec, on_exp, on_fin);
}

__device__ inline bool ParseDecimal128DuckDB(const uint8_t *s, uint32_t len, uint8_t width,
                                             uint8_t scale, TenzzaI128 &out) {
    uint32_t p = 0u;
    while (p < len && IsAsciiSpace(s[p])) ++p;
    if (p >= len) return false;
    const bool neg = (s[p] == static_cast<uint8_t>('-'));
    if (!neg && len - p >= 2u && s[p] == static_cast<uint8_t>('0') &&
        (AsciiLower(s[p + 1u]) == 'x' || AsciiLower(s[p + 1u]) == 'b')) return false;
    const uint32_t start = (neg || s[p] == static_cast<uint8_t>('+')) ? (p + 1u) : p;
    __int128 res = 0; const __int128 limit = Pow10I128Dev(width);
    uint8_t dig_cnt = 0u, dec_cnt = 0u, exc_dec = 0u, exp_type = 0u;
    bool round_set = false, should_round = false;
    auto on_dig = [&](uint8_t d) -> bool {
        if (res == 0 && d == 0u) return true;
        if (dig_cnt == static_cast<uint8_t>(width - scale)) return false;
        ++dig_cnt; res = neg ? (res * 10 - d) : (res * 10 + d); return true;
    };
    auto on_dec = [&](uint8_t d) -> bool {
        if (dec_cnt == scale && !round_set) { round_set = true; should_round = (d >= 5u); }
        if (static_cast<uint32_t>(dig_cnt) + static_cast<uint32_t>(dec_cnt) < 38u) {
            ++dec_cnt; res = neg ? (res * 10 - d) : (res * 10 + d);
        }
        return true;
    };
    auto on_fin = [&]() -> bool {
        if (exp_type != 1u && dec_cnt > scale) exc_dec = static_cast<uint8_t>(dec_cnt - scale);
        if (exc_dec != 0u) {
            bool rup = false;
            for (uint8_t i = 0u; i < exc_dec; ++i) { const __int128 m = res % 10; rup = neg ? (m <= -5) : (m >= 5); res /= 10; }
            if (exp_type == 1u && rup) res += neg ? -1 : 1;
            dec_cnt = scale;
        }
        if (exp_type == 0u && round_set && should_round) res += neg ? -1 : 1;
        for (uint8_t i = dec_cnt; i < scale; ++i) res *= 10;
        return neg ? (res > -limit) : (res < limit);
    };
    auto on_exp = [&](int16_t exp16) -> bool {
        int32_t e = static_cast<int32_t>(exp16), dex = (dec_cnt > scale) ? static_cast<int32_t>(dec_cnt - scale) : 0;
        if (e > 0) { exp_type = 1u; if (dex > e) { exc_dec = static_cast<uint8_t>(dex - e); e = 0; } else e -= dex; }
        else if (e < 0) exp_type = 2u;
        if (!on_fin()) return false;
        if (e < 0) {
            bool rup = false;
            for (int32_t i = 0; i < -e; ++i) { const __int128 m = res % 10; rup = neg ? (m <= -5) : (m >= 5); res /= 10; if (res == 0) break; }
            if (rup) res += neg ? -1 : 1;
        } else {
            constexpr __int128 minimum = static_cast<__int128>(static_cast<unsigned __int128>(1) << 127u);
            return tenzza::common::text::printf_cast::AppendDecimalExponent(
                res, e, width - scale - dig_cnt, minimum, ~minimum);
        }
        return true;
    };
    if (!tenzza::common::text::printf_cast::RunDuckDbIntCastLoop(s, len, start, on_dig, on_dec, on_exp, on_fin)) return false;
    out.lo = static_cast<uint64_t>(static_cast<unsigned __int128>(res));
    out.hi = static_cast<int64_t>(static_cast<unsigned __int128>(res) >> 64u);
    return true;
}

__device__ inline bool ParseDoubleDigitDev(const uint8_t *s, uint32_t len, uint32_t &pos,
                                           int32_t &res) {
    if (pos >= len || !IsAsciiDigit(s[pos])) return false;
    res = static_cast<int32_t>(s[pos++] - static_cast<uint8_t>('0'));
    if (pos < len && IsAsciiDigit(s[pos])) {
        res = res * 10 + static_cast<int32_t>(s[pos++] - static_cast<uint8_t>('0'));
    }
    return true;
}

// Parses DuckDB 1.3.0 date prefix; sets `special_kind` (-1=-inf, +1=+inf, 2=epoch, 0=normal).
__device__ inline bool ParseDatePrefixDuckDB(const uint8_t *s, uint32_t len, uint32_t &pos,
                                             int32_t &days_out, int &special_kind) {
    pos = 0u;
    special_kind = 0;
    while (pos < len && IsAsciiSpace(s[pos])) ++pos;
    if (pos >= len) return false;

    bool yearneg = false;
    if (s[pos] == static_cast<uint8_t>('-')) {
        yearneg = true;
        ++pos;
        if (pos >= len) return false;
    }
    if (!IsAsciiDigit(s[pos])) {
        if (MatchCiLiteral(s, len, pos, "infinity", 8u)) {
            pos += 8u;
            special_kind = yearneg ? -1 : 1;
            days_out = yearneg ? -INT32_MAX : INT32_MAX;
        } else if (MatchCiLiteral(s, len, pos, "epoch", 5u)) {
            pos += 5u;
            special_kind = 2;
            days_out = 0;
        } else {
            return false;
        }
        while (pos < len && IsAsciiSpace(s[pos])) ++pos;
        return pos == len;
    }

    int64_t year = 0LL;
    while (pos < len && IsAsciiDigit(s[pos])) {
        if (year >= 100000000LL) return false;
        year = year * 10LL + static_cast<int64_t>(s[pos++] - static_cast<uint8_t>('0'));
    }
    if (yearneg) year = -year;
    if (pos >= len) return false;

    const uint8_t sep = s[pos++];
    if (sep != static_cast<uint8_t>('-') && sep != static_cast<uint8_t>('/') &&
        sep != static_cast<uint8_t>(' ') && sep != static_cast<uint8_t>('\\')) {
        return false;
    }
    int32_t month = 0;
    if (!ParseDoubleDigitDev(s, len, pos, month)) return false;
    if (pos >= len || s[pos++] != sep) return false;
    int32_t day = 0;
    if (!ParseDoubleDigitDev(s, len, pos, day)) return false;

    if (len - pos >= 5u && IsAsciiSpace(s[pos]) && s[pos + 1u] == static_cast<uint8_t>('(') &&
        AsciiLower(s[pos + 2u]) == 'b' && AsciiLower(s[pos + 3u]) == 'c' &&
        s[pos + 4u] == static_cast<uint8_t>(')')) {
        if (yearneg || year == 0LL) return false;
        year = -year + 1LL;
        pos += 5u;
    }
    if (pos < len && IsAsciiDigit(s[pos])) return false;

    return tenzza::runtime::semantics::MakeDateChecked(year, static_cast<int64_t>(month),
                                           static_cast<int64_t>(day), days_out);
}

__device__ inline bool ParseDateDuckDB(const uint8_t *s, uint32_t len, uint64_t &out) {
    uint32_t pos = 0u;
    int32_t days = 0;
    int special = 0;
    if (!ParseDatePrefixDuckDB(s, len, pos, days, special)) return false;
    out = static_cast<uint64_t>(static_cast<int64_t>(days));
    return true;
}

__device__ inline bool ParseClockDuckDB(const uint8_t *s, uint32_t len, uint32_t &pos, int64_t &time_us) {
    while (pos < len && IsAsciiSpace(s[pos])) ++pos;
    if (pos >= len || !IsAsciiDigit(s[pos])) return false;

    int64_t hh = 0LL;
    int32_t h_digs = 9;
    while (pos < len && IsAsciiDigit(s[pos])) {
        if (h_digs-- > 0) hh = hh * 10LL + static_cast<int64_t>(s[pos++] - static_cast<uint8_t>('0'));
        else return false;
    }
    if (pos >= len || s[pos++] != static_cast<uint8_t>(':')) return false;
    int32_t mm = 0, ss = 0;
    if (pos < len) {
        if (!ParseDoubleDigitDev(s, len, pos, mm) || mm < 0 || mm >= 60) return false;
    }
    if (pos < len) {
        if (s[pos++] != static_cast<uint8_t>(':')) return false;
        if (pos < len) {
            if (!ParseDoubleDigitDev(s, len, pos, ss) || ss < 0 || ss >= 60) return false;
        }
    }
    int64_t frac_us = 0LL;
    if (pos < len && s[pos] == static_cast<uint8_t>('.')) {
        ++pos;
        int64_t mult = 100000LL;
        while (pos < len && IsAsciiDigit(s[pos])) {
            if (mult > 0LL) frac_us += static_cast<int64_t>(s[pos] - static_cast<uint8_t>('0')) * mult;
            ++pos;
            mult /= 10LL;
        }
    }
    time_us = hh * 3600000000LL + static_cast<int64_t>(mm) * 60000000LL +
                            static_cast<int64_t>(ss) * 1000000LL + frac_us;
    return true;
}

__device__ inline bool ParseTimestampDuckDB(const uint8_t *s, uint32_t len, uint64_t &out,
                                            int32_t offset = 0, bool *unsupported = nullptr) {
    uint32_t pos = 0u;
    int32_t days = 0;
    int special = 0;
    if (!ParseDatePrefixDuckDB(s, len, pos, days, special)) return false;
    if (special != 0) {
        if (special == 1) out = static_cast<uint64_t>(INT64_MAX);
        else if (special == -1) out = static_cast<uint64_t>(-INT64_MAX);
        else out = 0ULL;
        return true;
    }

    int64_t base_us = 0LL;
    if (!tenzza::runtime::semantics::CheckedMulI64(static_cast<int64_t>(days), tenzza::runtime::semantics::kMicrosPerDay,
                                       base_us)) {
        return false;
    }

    if (pos == len) {
        if (!tenzza::runtime::semantics::CheckedSubI64(base_us, static_cast<int64_t>(offset) * 1000000LL, base_us)) return false;
        if (base_us >= INT64_MAX || base_us <= -INT64_MAX) return false;
        out = static_cast<uint64_t>(base_us);
        return true;
    }

    // Mirror DuckDB 1.3.0 Timestamp::TryConvertTimestampTZ + Time::TryConvertInternal(strict=false)
    if (s[pos] == static_cast<uint8_t>(' ') || s[pos] == static_cast<uint8_t>('T')) ++pos;
    int64_t time_us = 0;
    if (!ParseClockDuckDB(s, len, pos, time_us)) return false;
    if (time_us > tenzza::runtime::semantics::kMicrosPerDay) return false;

    int64_t total_us = 0LL;
    if (!tenzza::runtime::semantics::CheckedAddI64(base_us, time_us, total_us)) return false;

    if (pos < len) {
        if (s[pos] == static_cast<uint8_t>('Z')) {
            ++pos;
            offset = 0;
        } else if (s[pos] == '+' || s[pos] == '-') {
            if (!tenzza::common::text::utc_offset::ParseUtcOffset(s, len, pos, offset)) return false;
        } else if (s[pos] == static_cast<uint8_t>(' ')) {
            ++pos;
            const uint32_t tz_start = pos;
            while (pos < len) {
                const uint8_t c = s[pos];
                const bool ok_c = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                  (c >= '0' && c <= '9') || c == '/' || c == '_' || c == '+' ||
                                  c == '-';
                if (!ok_c) break;
                ++pos;
            }
            const uint32_t tz_len = pos - tz_start;
            if (tz_len != 0u && !(tz_len == 3u && MatchCiLiteral(s, len, tz_start, "utc", 3u))) {
                while (pos < len && IsAsciiSpace(s[pos])) ++pos;
                if (unsupported && pos == len) *unsupported = true;
                return false;
            }
            if (tz_len) offset = 0;
        } else {
            return false;
        }
        while (pos < len && IsAsciiSpace(s[pos])) ++pos;
        if (pos != len) return false;
    }

    if (!tenzza::runtime::semantics::CheckedSubI64(total_us, static_cast<int64_t>(offset) * 1000000LL, total_us)) return false;
    if (total_us >= INT64_MAX || total_us <= -INT64_MAX) return false;
    out = static_cast<uint64_t>(total_us);
    return true;
}

__device__ inline bool ParseTimeTzDuckDB(const uint8_t *text, uint32_t len, int32_t offset, uint64_t &out) {
    uint32_t pos = 0;
    int64_t micros = 0;
    if (ParseClockDuckDB(text, len, pos, micros)) {
        while (pos < len && IsAsciiSpace(text[pos])) ++pos;
        if (pos < len && !tenzza::common::text::utc_offset::ParseUtcOffset(text, len, pos, offset)) return false;
    } else {
        uint64_t stamp = 0;
        if (!ParseTimestampDuckDB(text, len, stamp)) return false;
        const int64_t value = static_cast<int64_t>(stamp);
        if (value == INT64_MAX || value == -INT64_MAX) return false;
        constexpr int64_t day = tenzza::runtime::semantics::kMicrosPerDay;
        micros = value % day;
        if (micros < 0) micros += day;
    }
    constexpr int32_t max_offset = 16 * 3600 - 1;
    if (offset < -max_offset || offset > max_offset) return false;
    out = (static_cast<uint64_t>(micros) << 24u) | static_cast<uint64_t>(max_offset - offset);
    return true;
}

constexpr uint32_t kTryCastFsstStackCap = 256u;

__device__ __forceinline__ bool IsHexDigitByte(uint8_t c) {
    const uint8_t lc = AsciiLower(c);
    return IsAsciiDigit(c) || (lc >= static_cast<uint8_t>('a') && lc <= static_cast<uint8_t>('f'));
}

__device__ __forceinline__ bool IsDecNumCharOrSpace(uint8_t c) {
    return IsAsciiDigit(c) || c == static_cast<uint8_t>('.') || c == static_cast<uint8_t>('_') ||
           c == static_cast<uint8_t>('+') || c == static_cast<uint8_t>('-') ||
           c == static_cast<uint8_t>('e') || c == static_cast<uint8_t>('E') || IsAsciiSpace(c);
}

// Necessary first-byte filter after leading whitespace skip (or raw byte 0 when preserve_ws).
// Returns false ONLY when no string starting with `b` can succeed (or raise an interval error)
// in the exact flat parser for `target_kind`.
__device__ __forceinline__ bool CanFirstPayloadByteBeValid(uint8_t b, int32_t target_kind) {
    const uint8_t lb = AsciiLower(b);
    switch (target_kind) {
    case TENZZA_TRYCAST_BOOL:
        return lb == static_cast<uint8_t>('t') || lb == static_cast<uint8_t>('f') ||
               lb == static_cast<uint8_t>('y') || lb == static_cast<uint8_t>('n') ||
               b == static_cast<uint8_t>('0') || b == static_cast<uint8_t>('1');
    case TENZZA_TRYCAST_I8:
    case TENZZA_TRYCAST_I16:
    case TENZZA_TRYCAST_I32:
    case TENZZA_TRYCAST_I64:
    case TENZZA_TRYCAST_U8:
    case TENZZA_TRYCAST_U16:
    case TENZZA_TRYCAST_U32:
    case TENZZA_TRYCAST_U64:
    case TENZZA_TRYCAST_DECIMAL64:
    case 14: // HUGEINT / DECIMAL128
        return IsAsciiDigit(b) || b == static_cast<uint8_t>('+') ||
               b == static_cast<uint8_t>('-') || b == static_cast<uint8_t>('.');
    case TENZZA_TRYCAST_F32:
    case TENZZA_TRYCAST_F64:
        return IsAsciiDigit(b) || b == static_cast<uint8_t>('+') ||
               b == static_cast<uint8_t>('-') || b == static_cast<uint8_t>('.') ||
               lb == static_cast<uint8_t>('n') || lb == static_cast<uint8_t>('i');
    case TENZZA_TRYCAST_DATE:
    case TENZZA_TRYCAST_TIMESTAMP:
        return IsAsciiDigit(b) || b == static_cast<uint8_t>('-') ||
               lb == static_cast<uint8_t>('i') || lb == static_cast<uint8_t>('e');
    case 15: // TIME_TZ
        return IsAsciiDigit(b) || b == static_cast<uint8_t>('-') ||
               lb == static_cast<uint8_t>('e');
    case kIntervalCastKind:
        return IsAsciiDigit(b) || b == static_cast<uint8_t>('-') ||
               b == static_cast<uint8_t>('@') || b == static_cast<uint8_t>(' ') ||
               b == static_cast<uint8_t>('\t') || b == static_cast<uint8_t>('\n');
    default:
        return true;
    }
}

__device__ inline bool CanOverflowTimestampPrefixBeValid(const uint8_t *buf, uint32_t len,
                                                         uint8_t next_b, bool allow_infinity) {
    auto byte_at = [&](uint32_t idx) -> uint8_t { return (idx < len) ? buf[idx] : next_b; };
    const uint32_t q = (buf[0] == static_cast<uint8_t>('-')) ? 1u : 0u;
    if (allow_infinity && MatchCiLiteral(buf, len, q, "infinity", 8u)) {
        for (uint32_t i = q + 8u; i <= len; ++i) {
            if (!IsAsciiSpace(byte_at(i))) return false;
        }
        return true;
    }
    if (MatchCiLiteral(buf, len, q, "epoch", 5u)) {
        for (uint32_t i = q + 5u; i <= len; ++i) {
            if (!IsAsciiSpace(byte_at(i))) return false;
        }
        return true;
    }
    if (q >= len || !IsAsciiDigit(buf[q])) return false;
    uint32_t nz = q;
    while (nz < len && buf[nz] == static_cast<uint8_t>('0')) ++nz;
    // ParseDatePrefixDuckDB consumes at most 21 bytes after leading year zeros.
    if (nz + 22u > len) return true;
    uint32_t pos = 0u;
    int32_t days = 0;
    int special = 0;
    if (!ParseDatePrefixDuckDB(buf, len, pos, days, special)) return false;
    if (pos < len &&
        (buf[pos] == static_cast<uint8_t>(' ') || buf[pos] == static_cast<uint8_t>('T'))) {
        ++pos;
    }
    while (pos < len && IsAsciiSpace(buf[pos])) ++pos;
    if (pos < len) {
        if (!IsAsciiDigit(buf[pos])) return false;
        if (pos + 10u <= len) {
            const uint32_t h0 = pos;
            while (pos < len && IsAsciiDigit(buf[pos]) && (pos - h0) <= 9u) ++pos;
            if ((pos - h0) > 9u || pos >= len || buf[pos] != static_cast<uint8_t>(':')) {
                return false;
            }
        }
    } else if (!IsAsciiSpace(next_b) && !IsAsciiDigit(next_b)) {
        return false;
    }
    return true;
}

// Sound prefix rejection when decoded FSST payload exceeds `len` bytes (`next_b` is byte `len`).
// Returns false ONLY when no continuation can make the exact flat parser succeed (or raise
// an interval error / unsupported named timezone signal).
__device__ inline bool CanOverflowPrefixBeValid(const uint8_t *buf, uint32_t len, uint8_t next_b,
                                                int32_t target_kind, uint8_t out_dtype) {
    if (len < 2u) return true;
    auto byte_at = [&](uint32_t idx) -> uint8_t { return (idx < len) ? buf[idx] : next_b; };
    switch (target_kind) {
    case TENZZA_TRYCAST_BOOL:
        return false;
    case TENZZA_TRYCAST_I8:
    case TENZZA_TRYCAST_I16:
    case TENZZA_TRYCAST_I32:
    case TENZZA_TRYCAST_I64:
    case TENZZA_TRYCAST_U8:
    case TENZZA_TRYCAST_U16:
    case TENZZA_TRYCAST_U32:
    case TENZZA_TRYCAST_U64: {
        const bool is_signed = tenzza::common::text::printf_cast::IsSignedIntCastDType(out_dtype);
        if (buf[0] == static_cast<uint8_t>('-') && !is_signed) {
            for (uint32_t i = 1u; i <= len; ++i) {
                if (byte_at(i) != static_cast<uint8_t>('0')) return false;
            }
            return true;
        }
        if (buf[0] == static_cast<uint8_t>('0') &&
            (AsciiLower(buf[1]) == static_cast<uint8_t>('x') ||
             AsciiLower(buf[1]) == static_cast<uint8_t>('b'))) {
            const bool is_hex = (AsciiLower(buf[1]) == static_cast<uint8_t>('x'));
            auto is_base_dig = [&](uint8_t ch) -> bool {
                return is_hex ? IsHexDigitByte(ch)
                              : (ch == static_cast<uint8_t>('0') ||
                                 ch == static_cast<uint8_t>('1'));
            };
            if (!is_base_dig(byte_at(2u))) return false;
            bool prev_us = false;
            for (uint32_t i = 3u; i <= len; ++i) {
                const uint8_t ch = byte_at(i);
                if (ch == static_cast<uint8_t>('_')) {
                    if (prev_us) return false;
                    prev_us = true;
                } else if (is_base_dig(ch)) {
                    prev_us = false;
                } else {
                    return false;
                }
            }
            return true;
        }
        for (uint32_t i = 0u; i <= len; ++i) {
            if (!IsDecNumCharOrSpace(byte_at(i))) return false;
        }
        return true;
    }
    case TENZZA_TRYCAST_DECIMAL64:
    case 14: { // HUGEINT / DECIMAL128
        if (buf[0] == static_cast<uint8_t>('0') &&
            (AsciiLower(buf[1]) == static_cast<uint8_t>('x') ||
             AsciiLower(buf[1]) == static_cast<uint8_t>('b'))) {
            return false;
        }
        for (uint32_t i = 0u; i <= len; ++i) {
            if (!IsDecNumCharOrSpace(byte_at(i))) return false;
        }
        return true;
    }
    case TENZZA_TRYCAST_F32:
    case TENZZA_TRYCAST_F64: {
        uint32_t q = 0u;
        if (q < len && buf[q] == static_cast<uint8_t>('+')) ++q;
        if (q < len && buf[q] == static_cast<uint8_t>('-')) ++q;
        if (q < len && (IsAsciiDigit(buf[q]) || buf[q] == static_cast<uint8_t>('.'))) {
            for (uint32_t i = q; i <= len; ++i) {
                if (!IsDecNumCharOrSpace(byte_at(i))) return false;
            }
            return true;
        }
        if (MatchCiLiteral(buf, len, q, "nan", 3u)) {
            uint32_t k = q + 3u;
            if (k < len && buf[k] == static_cast<uint8_t>('(')) {
                ++k;
                while (k <= len && byte_at(k) != static_cast<uint8_t>(')')) {
                    const uint8_t c = byte_at(k);
                    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          IsAsciiDigit(c) || c == static_cast<uint8_t>('_'))) {
                        return false;
                    }
                    ++k;
                }
                if (k <= len) {
                    ++k;
                    while (k <= len) {
                        if (!IsAsciiSpace(byte_at(k))) return false;
                        ++k;
                    }
                }
                return true;
            }
            while (k <= len) {
                if (!IsAsciiSpace(byte_at(k))) return false;
                ++k;
            }
            return true;
        }
        if (MatchCiLiteral(buf, len, q, "inf", 3u)) {
            uint32_t k = q + (MatchCiLiteral(buf, len, q + 3u, "inity", 5u) ? 8u : 3u);
            while (k <= len) {
                if (!IsAsciiSpace(byte_at(k))) return false;
                ++k;
            }
            return true;
        }
        return false;
    }
    case TENZZA_TRYCAST_DATE: {
        const uint32_t q = (buf[0] == static_cast<uint8_t>('-')) ? 1u : 0u;
        if (MatchCiLiteral(buf, len, q, "infinity", 8u)) {
            for (uint32_t i = q + 8u; i <= len; ++i) {
                if (!IsAsciiSpace(byte_at(i))) return false;
            }
            return true;
        }
        if (MatchCiLiteral(buf, len, q, "epoch", 5u)) {
            for (uint32_t i = q + 5u; i <= len; ++i) {
                if (!IsAsciiSpace(byte_at(i))) return false;
            }
            return true;
        }
        return q < len && IsAsciiDigit(buf[q]);
    }
    case TENZZA_TRYCAST_TIMESTAMP:
        return CanOverflowTimestampPrefixBeValid(buf, len, next_b, true);
    case 15: { // TIME_TZ: clock OR non-infinity timestamp
        if (IsAsciiDigit(buf[0])) {
            uint32_t pos = 0u;
            while (pos < len && IsAsciiDigit(buf[pos]) && pos <= 9u) ++pos;
            if (pos >= 1u && pos <= 9u && pos < len && buf[pos] == static_cast<uint8_t>(':')) {
                return true;
            }
        }
        return CanOverflowTimestampPrefixBeValid(buf, len, next_b, false);
    }
    case kIntervalCastKind: {
        uint32_t pos = (buf[0] == static_cast<uint8_t>('@')) ? 1u : 0u;
        while (pos <= len && (byte_at(pos) == static_cast<uint8_t>(' ') ||
                              byte_at(pos) == static_cast<uint8_t>('\t') ||
                              byte_at(pos) == static_cast<uint8_t>('\n'))) {
            ++pos;
        }
        if (pos > len) return true;
        if (byte_at(pos) == static_cast<uint8_t>('-')) {
            ++pos;
            if (pos > len) return true;
        }
        return IsAsciiDigit(byte_at(pos));
    }
    default:
        return true;
    }
}

// Streaming FSST decode into a bounded stack buffer without lossy truncation.
// Numeric DATE collapses redundant leading year zeros and reads only its prefix.
// Sets `may_be_valid_ovf = true` iff payload exceeds `cap` AND cannot be proven invalid
// from the prefix (so the caller routes the full decoded row to the exact flat parser).
__device__ inline bool DecodeFsstForTryCast(const uint8_t *cbytes, uint32_t clen,
                                            const uint64_t *sym, const uint8_t *slen,
                                            int32_t target_kind, uint8_t out_dtype, uint8_t *buf,
                                            uint32_t cap, uint32_t &out_len,
                                            bool &may_be_valid_ovf) {
    out_len = 0u;
    may_be_valid_ovf = false;
    const bool preserve_ws = target_kind == TENZZA_TRYCAST_BOOL || target_kind == kIntervalCastKind;
    bool date_complete = false;
    bool skipping_lead = !preserve_ws;

    auto emit_byte = [&](uint8_t b) -> bool {
        if (skipping_lead) {
            if (IsAsciiSpace(b)) return true;
            skipping_lead = false;
        }
        if (out_len == 0u && !CanFirstPayloadByteBeValid(b, target_kind)) {
            return false;
        }
        if (target_kind == TENZZA_TRYCAST_BOOL && out_len >= 5u) {
            return false;
        }
        if (target_kind == TENZZA_TRYCAST_DATE) {
            // Collapse redundant leading year zeros. The longest numeric
            // prefix is sign + 9 year digits + two separators + MM + DD
            // + optional " (BC)" + one byte to reject a trailing digit.
            constexpr uint32_t date_bytes = 1u + 9u + 2u + 2u + 2u + 5u + 1u;
            const uint32_t year = (out_len && buf[0] == '-') ? 1u : 0u;
            if (out_len == year + 1u && buf[year] == '0' && IsAsciiDigit(b)) {
                buf[year] = b;
                return true;
            }
            if (out_len == date_bytes && IsAsciiDigit(buf[year])) {
                date_complete = true;
                return false;
            }
        }
        if (out_len < cap) {
            buf[out_len++] = b;
            return true;
        }
        may_be_valid_ovf = CanOverflowPrefixBeValid(buf, out_len, b, target_kind, out_dtype);
        return false;
    };

    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (!emit_byte(cbytes[i + 1u])) return date_complete;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L; ++k) {
                if (!emit_byte(static_cast<uint8_t>(w & 0xFFu))) return date_complete;
                w >>= 8u;
            }
            i += 1u;
        }
    }
    return true;
}

__device__ __forceinline__ uint64_t FsstMeasureLen64Dev(const uint8_t *cptr, uint32_t clen,
                                                         const uint8_t *slen) {
    uint64_t out = 0ULL;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cptr[i];
        if (c == 255u) {
            if (i + 1u < clen) ++out;
            i += 2u;
        } else {
            out += static_cast<uint64_t>(slen[c]);
            ++i;
        }
    }
    return out;
}

__device__ __forceinline__ VarcharNativeRowSpan ReadVNativeDictEntryDev(
    const VarcharSrcDev &src, const uint32_t *d_seg_base, uint32_t eid, const uint64_t *&sym,
    const uint8_t *&slen) {
    sym = nullptr;
    slen = nullptr;
    VarcharNativeRowSpan sp{};
    uint32_t lo = 0u, hi = src.flex.vn.num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_seg_base[mid] <= eid) lo = mid;
        else hi = mid;
    }
    const uint32_t code = eid - d_seg_base[lo];
    const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
        src.flex.vn.d_segs[lo], nullptr, src.flex.vn.d_idx, src.flex.vn.d_bytes, nullptr, nullptr,
        src.flex.vn.d_fsst_syms, src.flex.vn.d_fsst_slens);
    if (sv.IsNullCode(code)) {
        sp.is_null = 1u;
        return sp;
    }
    sp = sv.ReadEntryRaw(code);
    if (sp.is_fsst != 0u) {
        sym = sv.FsstSyms();
        slen = sv.FsstSlens();
    }
    return sp;
}

__device__ inline bool EvalTryCastOneStr(const uint8_t *ptr, uint32_t len, int32_t target_kind,
                                         int32_t dec_width, int32_t dec_scale, uint8_t out_dtype,
                                         uint64_t &val_out) {
    if (len == 0u || ptr == nullptr) return false;
    switch (target_kind) {
    case TENZZA_TRYCAST_BOOL:
        return ParseBoolDuckDB(ptr, len, val_out);
    case TENZZA_TRYCAST_I8:
    case TENZZA_TRYCAST_I16:
    case TENZZA_TRYCAST_I32:
    case TENZZA_TRYCAST_I64:
    case TENZZA_TRYCAST_U8:
    case TENZZA_TRYCAST_U16:
    case TENZZA_TRYCAST_U32:
    case TENZZA_TRYCAST_U64:
        return tenzza::common::text::printf_cast::ParseIntDuckDB(ptr, len, out_dtype, val_out);
    case TENZZA_TRYCAST_F32:
        return tenzza::common::text::printf_cast::ParseFloatDuckDB(ptr, len, true, val_out);
    case TENZZA_TRYCAST_F64:
        return tenzza::common::text::printf_cast::ParseFloatDuckDB(ptr, len, false, val_out);
    case TENZZA_TRYCAST_DATE:
        return ParseDateDuckDB(ptr, len, val_out);
    case TENZZA_TRYCAST_TIMESTAMP:
        return ParseTimestampDuckDB(ptr, len, val_out);
    case TENZZA_TRYCAST_DECIMAL64:
        return tenzza::common::text::printf_cast::ParseDecimal64DuckDB(
            ptr, len, dec_width, dec_scale, out_dtype, val_out);
    default:
        return false;
    }
}

__device__ inline bool EvalTryCastFlatBytesDev(const uint8_t *p, uint32_t plen, bool dec_ok,
                                               int32_t target_kind, int32_t dec_width,
                                               int32_t dec_scale, uint8_t out_dtype,
                                               uint8_t is_tstz, int32_t default_tz_off_sec,
                                               TenzzaI128 &out128, uint64_t &out64,
                                               bool &row_unsup, uint8_t &numeric_error) {
    out128 = TenzzaI128{0ULL, 0LL};
    out64 = 0ULL;
    row_unsup = false;
    numeric_error = 0u;
    if (target_kind == kIntervalCastKind) {
        const bool valid = dec_ok && ParseIntervalDuckDB(p, plen, out128, numeric_error);
        if (out_dtype == TENZZA_DTYPE_BOOL) {
            // TRY(TRY_CAST(...) IS NULL) reports syntax failure as true
            // and a raised numeric error as a NULL boolean.
            out64 = valid ? 0ULL : 1ULL;
            return numeric_error == 0u;
        }
        return valid;
    }
    if (!dec_ok || plen == 0u || p == nullptr) return false;
    if (out_dtype == TENZZA_DTYPE_I128) {
        if (dec_width > 0) {
            return ParseDecimal128DuckDB(p, plen, static_cast<uint8_t>(dec_width),
                                         static_cast<uint8_t>(dec_scale), out128);
        }
        return ParseHugeint128DuckDB(p, plen, out128);
    }
    if (is_tstz != 0u) {
        if (target_kind == 15) return ParseTimeTzDuckDB(p, plen, default_tz_off_sec, out64);
        return ParseTimestampDuckDB(p, plen, out64, default_tz_off_sec, &row_unsup);
    }
    return EvalTryCastOneStr(p, plen, target_kind, dec_width, dec_scale, out_dtype, out64);
}

__device__ inline bool EvalTryCastRowSpanDev(const VarcharNativeRowSpan &sp,
                                             const uint64_t *sym, const uint8_t *slen,
                                             int32_t target_kind, int32_t dec_width,
                                             int32_t dec_scale, uint8_t out_dtype,
                                             uint8_t is_tstz, int32_t default_tz_off_sec,
                                             TenzzaI128 &out128, uint64_t &out64,
                                             bool &row_unsup, bool &row_fsst_ovf,
                                             uint8_t &numeric_error) {
    out128 = TenzzaI128{0ULL, 0LL};
    out64 = 0ULL;
    row_unsup = false;
    row_fsst_ovf = false;
    numeric_error = 0u;
    uint8_t dec_buf[kTryCastFsstStackCap];
    const uint8_t *p = sp.ptr;
    uint32_t plen = sp.len;
    bool dec_ok = (plen > 0u);
    if (dec_ok && sp.is_fsst != 0u) {
        if (sym == nullptr || slen == nullptr) return false;
        dec_ok = DecodeFsstForTryCast(sp.ptr, sp.len, sym, slen, target_kind, out_dtype, dec_buf,
                                      kTryCastFsstStackCap, plen, row_fsst_ovf);
        if (row_fsst_ovf) return false;
        p = dec_buf;
    }
    return EvalTryCastFlatBytesDev(p, plen, dec_ok, target_kind, dec_width, dec_scale, out_dtype,
                                   is_tstz, default_tz_off_sec, out128, out64, row_unsup,
                                   numeric_error);
}

// The first active failing row determines the exception. Dictionary
// entries are evaluated out of row order, so reduce after the lookup.
__device__ inline void RecordIntervalError(uint32_t *flags, uint64_t rows, uint64_t row, uint8_t code) {
    if (!code) return;
    const unsigned long long key = ((rows - 1ULL - row) << 2u) | code;
    atomicMax(reinterpret_cast<unsigned long long *>(flags + 4u), key);
}

__global__ __launch_bounds__(kBlockThreads) void EvalTryCastVarcharKernel(
    VarcharSrcDev src, uint64_t row_count, int32_t target_kind, int32_t dec_width,
    int32_t dec_scale, uint8_t out_dtype, uint8_t strict_mode, uint8_t is_tstz,
    int32_t default_tz_off_sec, const uint64_t *d_filter_bits, void *dst_data,
    uint64_t *dst_valid, uint32_t *d_flags) {
    __shared__ uint32_t s_valid[8];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;
    uint32_t local_parse_err = 0u;
    uint32_t local_unsup = 0u;
    uint32_t local_fsst_ovf = 0u;
    uint64_t local_ovf_cnt = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) || tenzza::expr::BitmaskValid(d_filter_bits, row);
            if (!active) {
                if (out_dtype == TENZZA_DTYPE_I128) {
                    static_cast<TenzzaI128 *>(dst_data)[row] = TenzzaI128{0ULL, 0LL};
                } else {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
                }
                local_null = 1u;
            } else {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const VarcharNativeRowSpan sp = ReadVarcharSrcRowDev(src, row, sym, slen);
                if (sp.is_null && target_kind == kIntervalCastKind && out_dtype == TENZZA_DTYPE_BOOL) {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, 1ULL);
                    vf = 1u;
                } else if (sp.is_null != 0u) {
                    if (out_dtype == TENZZA_DTYPE_I128) {
                        static_cast<TenzzaI128 *>(dst_data)[row] = TenzzaI128{0ULL, 0LL};
                    } else {
                        tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
                    }
                    local_null = 1u;
                } else {
                    TenzzaI128 out128{0ULL, 0LL};
                    uint64_t out64 = 0ULL;
                    bool row_unsup = false;
                    bool row_fsst_ovf = false;
                    uint8_t numeric_error = 0u;
                    const bool ok = EvalTryCastRowSpanDev(
                        sp, sym, slen, target_kind, dec_width, dec_scale, out_dtype, is_tstz,
                        default_tz_off_sec, out128, out64, row_unsup, row_fsst_ovf, numeric_error);
                    RecordIntervalError(d_flags, row_count, row, numeric_error);
                    if (out_dtype == TENZZA_DTYPE_I128) {
                        static_cast<TenzzaI128 *>(dst_data)[row] =
                            ok ? out128 : TenzzaI128{0ULL, 0LL};
                    } else {
                        tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, ok ? out64 : 0ULL);
                    }
                    if (ok) {
                        vf = 1u;
                    } else if (row_fsst_ovf) {
                        local_fsst_ovf = 1u;
                        ++local_ovf_cnt;
                    } else {
                        local_null = 1u;
                        if (row_unsup) local_unsup = 1u;
                        if (strict_mode != 0u) local_parse_err = 1u;
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(&d_flags[0], 1u);
    const uint32_t err_mask = (local_parse_err != 0u ? 1u : 0u) | (local_unsup != 0u ? 2u : 0u) |
                              (local_fsst_ovf != 0u ? 4u : 0u);
    if (err_mask != 0u) atomicOr(&d_flags[1], err_mask);
    if (local_ovf_cnt != 0ULL) {
        atomicAdd(reinterpret_cast<unsigned long long *>(d_flags + 6u),
                  static_cast<unsigned long long>(local_ovf_cnt));
    }
}

__global__ __launch_bounds__(kBlockThreads) void CollectTryCastFsstOverflowKernel(
    VarcharSrcDev src, uint64_t tile_start, uint64_t tile_end, int32_t target_kind,
    uint8_t out_dtype, const uint64_t *__restrict__ d_filter_bits,
    const uint64_t *__restrict__ dst_valid, uint32_t ovf_cap, uint64_t *__restrict__ d_ovf_rows,
    uint32_t *__restrict__ d_ovf_lens, uint32_t *__restrict__ d_flags) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_bytes = 0ULL;
    uint32_t local_len_ovf = 0u;
    for (uint64_t row = tile_start + static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         row < tile_end; row += stride) {
        if (d_filter_bits != nullptr && !tenzza::expr::BitmaskValid(d_filter_bits, row)) continue;
        if (dst_valid != nullptr && tenzza::expr::BitmaskValid(dst_valid, row)) continue;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVarcharSrcRowDev(src, row, sym, slen);
        if (sp.is_null != 0u || sp.is_fsst == 0u || sp.len <= (kTryCastFsstStackCap / 8u) ||
            sym == nullptr || slen == nullptr) {
            continue;
        }
        uint8_t dec_buf[kTryCastFsstStackCap];
        uint32_t plen = 0u;
        bool row_fsst_ovf = false;
        (void)DecodeFsstForTryCast(sp.ptr, sp.len, sym, slen, target_kind, out_dtype, dec_buf,
                                   kTryCastFsstStackCap, plen, row_fsst_ovf);
        if (!row_fsst_ovf) continue;
        const uint64_t dlen = FsstMeasureLen64Dev(sp.ptr, sp.len, slen);
        if (dlen > kMaxU32) {
            local_len_ovf = 1u;
            continue;
        }
        const uint32_t pos = atomicAdd(&d_flags[8], 1u);
        if (pos < ovf_cap) {
            d_ovf_rows[pos] = row;
            d_ovf_lens[pos] = static_cast<uint32_t>(dlen);
            local_bytes += dlen;
        }
    }
    if (local_bytes != 0ULL) {
        atomicAdd(reinterpret_cast<unsigned long long *>(d_flags + 10u),
                  static_cast<unsigned long long>(local_bytes));
    }
    if (local_len_ovf != 0u) atomicOr(&d_flags[1], 8u);
}

__global__ __launch_bounds__(kBlockThreads) void DecompressAndParseTryCastOverflowKernel(
    VarcharSrcDev src, uint64_t total_rows, const uint64_t *__restrict__ d_ovf_rows,
    const uint32_t *__restrict__ d_ovf_offs, const uint32_t *__restrict__ d_ovf_lens,
    uint32_t batch_count, uint8_t *__restrict__ d_dec_buf, int32_t target_kind, int32_t dec_width,
    int32_t dec_scale, uint8_t out_dtype, uint8_t strict_mode, uint8_t is_tstz,
    int32_t default_tz_off_sec, void *__restrict__ dst_data, uint64_t *__restrict__ dst_valid,
    uint32_t *__restrict__ d_flags) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    uint32_t local_null = 0u;
    uint32_t local_parse_err = 0u;
    uint32_t local_unsup = 0u;
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < batch_count; i += stride) {
        const uint64_t row = d_ovf_rows[i];
        const uint32_t off = (d_ovf_offs != nullptr) ? d_ovf_offs[i] : 0u;
        const uint32_t expected_len = d_ovf_lens[i];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVarcharSrcRowDev(src, row, sym, slen);
        uint8_t *my_buf = d_dec_buf + off;
        const uint32_t actual_len =
            (sp.is_null == 0u && sp.is_fsst != 0u && sp.len > 0u && expected_len > 0u &&
             sym != nullptr && slen != nullptr)
                ? tenzza::common::storage_views::FsstDecompressTo(sp.ptr, sp.len, sym, slen, my_buf)
                : 0u;
        TenzzaI128 out128{0ULL, 0LL};
        uint64_t out64 = 0ULL;
        bool row_unsup = false;
        uint8_t numeric_error = 0u;
        const bool ok = EvalTryCastFlatBytesDev(
            my_buf, actual_len, actual_len > 0u, target_kind, dec_width, dec_scale, out_dtype,
            is_tstz, default_tz_off_sec, out128, out64, row_unsup, numeric_error);
        RecordIntervalError(d_flags, total_rows, row, numeric_error);
        if (ok) {
            if (out_dtype == TENZZA_DTYPE_I128) {
                static_cast<TenzzaI128 *>(dst_data)[row] = out128;
            } else {
                tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, out64);
            }
            if (dst_valid != nullptr) {
                atomicOr(reinterpret_cast<unsigned long long *>(&dst_valid[row >> 6u]),
                         1ULL << (row & 63u));
            }
        } else {
            if (out_dtype == TENZZA_DTYPE_I128) {
                static_cast<TenzzaI128 *>(dst_data)[row] = TenzzaI128{0ULL, 0LL};
            } else {
                tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
            }
            local_null = 1u;
            if (row_unsup) local_unsup = 1u;
            if (strict_mode != 0u) local_parse_err = 1u;
        }
    }
    if (local_null != 0u) atomicOr(&d_flags[0], 1u);
    const uint32_t err_mask = (local_parse_err != 0u ? 1u : 0u) | (local_unsup != 0u ? 2u : 0u);
    if (err_mask != 0u) atomicOr(&d_flags[1], err_mask);
}

__global__ __launch_bounds__(kBlockThreads) void CollectDictFsstOverflowKernel(
    VarcharSrcDev src, const uint32_t *__restrict__ d_seg_base, uint32_t tile_start,
    uint32_t tile_end, uint8_t out_dtype, const void *__restrict__ d_entry_vals,
    const uint8_t *__restrict__ d_entry_state, uint32_t ovf_cap,
    uint64_t *__restrict__ d_ovf_eids, uint32_t *__restrict__ d_ovf_lens,
    uint32_t *__restrict__ d_flags) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    uint64_t local_bytes = 0ULL;
    uint32_t local_len_ovf = 0u;
    for (uint32_t eid = tile_start + blockIdx.x * kBlockThreads + threadIdx.x; eid < tile_end;
         eid += stride) {
        if ((d_entry_state[eid] & 4u) == 0u) continue;
        const uint64_t active_mark =
            (out_dtype == TENZZA_DTYPE_I128)
                ? static_cast<const TenzzaI128 *>(d_entry_vals)[eid].lo
                : static_cast<const uint64_t *>(d_entry_vals)[eid];
        if (active_mark == 0ULL) continue;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVNativeDictEntryDev(src, d_seg_base, eid, sym, slen);
        if (sp.is_null != 0u || sp.is_fsst == 0u || sp.len == 0u || slen == nullptr) continue;
        const uint64_t dlen = FsstMeasureLen64Dev(sp.ptr, sp.len, slen);
        if (dlen > kMaxU32) {
            local_len_ovf = 1u;
            continue;
        }
        const uint32_t pos = atomicAdd(&d_flags[8], 1u);
        if (pos < ovf_cap) {
            d_ovf_eids[pos] = static_cast<uint64_t>(eid);
            d_ovf_lens[pos] = static_cast<uint32_t>(dlen);
            local_bytes += dlen;
        }
    }
    if (local_bytes != 0ULL) {
        atomicAdd(reinterpret_cast<unsigned long long *>(d_flags + 10u),
                  static_cast<unsigned long long>(local_bytes));
    }
    if (local_len_ovf != 0u) atomicOr(&d_flags[1], 8u);
}

__global__ __launch_bounds__(kBlockThreads) void DecompressAndParseDictFsstOverflowKernel(
    VarcharSrcDev src, const uint32_t *__restrict__ d_seg_base,
    const uint64_t *__restrict__ d_ovf_eids, const uint32_t *__restrict__ d_ovf_offs,
    const uint32_t *__restrict__ d_ovf_lens, uint32_t batch_count,
    uint8_t *__restrict__ d_dec_buf, int32_t target_kind, int32_t dec_width, int32_t dec_scale,
    uint8_t out_dtype, uint8_t strict_mode, uint8_t is_tstz, int32_t default_tz_off_sec,
    void *__restrict__ d_entry_vals, uint8_t *__restrict__ d_entry_state) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < batch_count; i += stride) {
        const uint32_t eid = static_cast<uint32_t>(d_ovf_eids[i]);
        const uint32_t off = (d_ovf_offs != nullptr) ? d_ovf_offs[i] : 0u;
        const uint32_t expected_len = d_ovf_lens[i];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVNativeDictEntryDev(src, d_seg_base, eid, sym, slen);
        uint8_t *my_buf = d_dec_buf + off;
        const uint32_t actual_len =
            (sp.is_null == 0u && sp.is_fsst != 0u && sp.len > 0u && expected_len > 0u &&
             sym != nullptr && slen != nullptr)
                ? tenzza::common::storage_views::FsstDecompressTo(sp.ptr, sp.len, sym, slen, my_buf)
                : 0u;
        TenzzaI128 out128{0ULL, 0LL};
        uint64_t out64 = 0ULL;
        bool row_unsup = false;
        uint8_t numeric_error = 0u;
        const bool ok = EvalTryCastFlatBytesDev(
            my_buf, actual_len, actual_len > 0u, target_kind, dec_width, dec_scale, out_dtype,
            is_tstz, default_tz_off_sec, out128, out64, row_unsup, numeric_error);
        uint8_t state = 0u;
        if (ok) {
            state = 0x80u;
        } else {
            state |= static_cast<uint8_t>(numeric_error << 3u);
            if (row_unsup) state |= 2u;
            if (strict_mode != 0u) state |= 1u;
        }
        if (out_dtype == TENZZA_DTYPE_I128) {
            static_cast<TenzzaI128 *>(d_entry_vals)[eid] = ok ? out128 : TenzzaI128{0ULL, 0LL};
        } else {
            static_cast<uint64_t *>(d_entry_vals)[eid] = ok ? out64 : 0ULL;
        }
        d_entry_state[eid] = state;
    }
}

__global__ __launch_bounds__(kBlockThreads) void TryCastPopcntMaskKernel(
    const uint64_t *__restrict__ d_mask, uint64_t nrows, unsigned long long *__restrict__ d_out) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t nw = (nrows + 63ULL) >> 6u;
    const uint64_t rem = nrows & 63ULL;
    const uint64_t last_m = (rem == 0ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
    uint64_t acc = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; w < nw; w += stride) {
        uint64_t word = d_mask[w];
        if (w + 1ULL == nw) word &= last_m;
        acc += static_cast<uint64_t>(__popcll(word));
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] > 0ULL) atomicAdd(d_out, static_cast<unsigned long long>(s_sum[0]));
}

__global__ __launch_bounds__(kBlockThreads) void EvalDictEntriesTryCastKernel(
    VarcharSrcDev src, uint8_t dict_kind, const uint32_t *__restrict__ d_seg_base,
    uint32_t total_entries, int32_t target_kind, int32_t dec_width, int32_t dec_scale,
    uint8_t out_dtype, uint8_t strict_mode, uint8_t is_tstz, int32_t default_tz_off_sec,
    void *__restrict__ d_entry_vals, uint8_t *__restrict__ d_entry_state) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_seg_uniform;
    __shared__ uint32_t s_seg_base;
    __shared__ tenzza::storage::internal::VarcharNativeSegDesc s_seg_desc;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = gridDim.x * kBlockThreads;
    const bool check_vn = (dict_kind == 0u && src.flex.vn.num_segs > 0u);
    const uint32_t nsegs = check_vn ? src.flex.vn.num_segs : 0u;
    for (uint32_t br = blockIdx.x * kBlockThreads; br < total_entries; br += stride) {
        if (check_vn && src.flex.vn.d_fsst_syms != nullptr) {
            __syncthreads();
            if (tid == 0u) {
                uint32_t lo = 0u, hi = nsegs;
                while (lo + 1u < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (d_seg_base[mid] <= br) lo = mid;
                    else hi = mid;
                }
                const uint32_t bend = (br + kBlockThreads < total_entries) ? (br + kBlockThreads)
                                                                           : total_entries;
                const auto seg = src.flex.vn.d_segs[lo];
                if (bend <= d_seg_base[lo + 1u] && tenzza::storage::IsDictFsstSeg(seg) &&
                    seg.has_symtable) {
                    s_seg_uniform = 1u;
                    s_seg_base = d_seg_base[lo];
                    s_seg_desc = seg;
                } else {
                    s_seg_uniform = 0u;
                }
            }
            __syncthreads();
            if (s_seg_uniform != 0u) {
                s_fsst.Load(src.flex.vn.d_fsst_syms, src.flex.vn.d_fsst_slens,
                            s_seg_desc.fsst_seg_id, loaded_fsst_seg);
            }
        }
        const uint32_t eid = br + tid;
        if (eid >= total_entries) continue;
        VarcharNativeRowSpan sp{};
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        if (dict_kind == 1u) {
            if (eid > 0u) {
                sp.len = src.flex.d_dict_len[eid];
                sp.ptr = (sp.len > 0u) ? (src.flex.d_dict_bytes + src.flex.d_dict_off[eid])
                                       : nullptr;
            }
        } else if (dict_kind == 2u) {
            if (!tenzza::expr::BitmaskValid(src.tdict_valid_bits, eid)) {
                sp.is_null = 1u;
            } else {
                const uint32_t off = src.flat_offsets[eid];
                sp.len = src.flat_lengths ? src.flat_lengths[eid]
                                          : (src.flat_offsets[eid + 1u] - off);
                sp.ptr = (sp.len > 0u && src.flat_data) ? (src.flat_data + off) : nullptr;
            }
        } else if (check_vn && src.flex.vn.d_fsst_syms != nullptr && s_seg_uniform != 0u) {
            const uint32_t code = eid - s_seg_base;
            const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
                s_seg_desc, nullptr, src.flex.vn.d_idx, src.flex.vn.d_bytes, nullptr, nullptr,
                src.flex.vn.d_fsst_syms, src.flex.vn.d_fsst_slens);
            if (sv.IsNullCode(code)) {
                sp.is_null = 1u;
            } else {
                sp = sv.ReadEntryRaw(code);
                if (sp.is_fsst != 0u) {
                    sym = s_fsst.sym;
                    slen = s_fsst.slen;
                }
            }
        } else {
            sp = ReadVNativeDictEntryDev(src, d_seg_base, eid, sym, slen);
        }
        uint8_t state = 0u;
        TenzzaI128 out128{0ULL, 0LL};
        uint64_t out64 = 0ULL;
        if (sp.is_null == 0u) {
            bool row_unsup = false, row_fsst_ovf = false;
            uint8_t numeric_error = 0u;
            const bool ok = EvalTryCastRowSpanDev(
                sp, sym, slen, target_kind, dec_width, dec_scale, out_dtype, is_tstz,
                default_tz_off_sec, out128, out64, row_unsup, row_fsst_ovf, numeric_error);
            if (ok) {
                state = 0x80u;
            } else if (row_fsst_ovf) {
                state = 4u;
            } else {
                state |= static_cast<uint8_t>(numeric_error << 3u);
                if (row_unsup) state |= 2u;
                if (strict_mode != 0u) state |= 1u;
            }
        }
        if (out_dtype == TENZZA_DTYPE_I128) {
            static_cast<TenzzaI128 *>(d_entry_vals)[eid] =
                ((state & 0x80u) != 0u) ? out128 : TenzzaI128{0ULL, 0LL};
        } else {
            static_cast<uint64_t *>(d_entry_vals)[eid] = ((state & 0x80u) != 0u) ? out64 : 0ULL;
        }
        d_entry_state[eid] = state;
    }
}

__device__ __forceinline__ uint32_t FindTryCastVnSegDev(
    const tenzza::storage::internal::VarcharNativeSegDesc *d_segs, uint32_t num_segs,
    uint64_t row) {
    uint32_t lo = 0u, hi = num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t rs = d_segs[mid].row_start;
        if (row < rs) hi = mid;
        else if (row >= rs + static_cast<uint64_t>(d_segs[mid].row_count)) lo = mid + 1u;
        else return mid;
    }
    return 0xFFFFFFFFu;
}

// Marks only overflowing VarcharNative dictionary entries actually referenced by at least one
// active row (respecting `d_filter_bits`) using zero extra VRAM: reuses the zero-initialized,
// unread `d_entry_vals[eid]` slot for entries with `d_entry_state[eid] & 4u`, and counts the
// exact number of distinct active overflowing entries into `*d_active_ovf_count`.
__global__ __launch_bounds__(kBlockThreads) void MarkActiveDictFsstOverflowKernel(
    VarcharSrcDev src, const uint32_t *__restrict__ d_seg_base, uint32_t total_entries,
    const uint8_t *__restrict__ d_entry_state, uint64_t row_count, uint8_t out_dtype,
    const uint64_t *__restrict__ d_filter_bits, void *__restrict__ d_entry_vals,
    unsigned long long *__restrict__ d_active_ovf_count) {
    __shared__ tenzza::storage::internal::VarcharNativeSegDesc s_seg;
    __shared__ uint32_t s_seg_idx, s_seg_unif;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_active_ovf_cnt = 0ULL;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        __syncthreads();
        if (tid == 0u) {
            const uint64_t bend =
                (br + kBlockThreads < row_count) ? (br + kBlockThreads) : row_count;
            const uint32_t si = FindTryCastVnSegDev(src.flex.vn.d_segs, src.flex.vn.num_segs, br);
            if (si != 0xFFFFFFFFu &&
                bend - 1ULL < src.flex.vn.d_segs[si].row_start +
                                  static_cast<uint64_t>(src.flex.vn.d_segs[si].row_count)) {
                s_seg = src.flex.vn.d_segs[si];
                s_seg_idx = si;
                s_seg_unif = 1u;
            } else {
                s_seg_unif = 0u;
            }
        }
        __syncthreads();
        const uint64_t row = br + tid;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) || tenzza::expr::BitmaskValid(d_filter_bits, row);
            if (active) {
                const uint32_t si = (s_seg_unif != 0u)
                                        ? s_seg_idx
                                        : FindTryCastVnSegDev(src.flex.vn.d_segs,
                                                              src.flex.vn.num_segs, row);
                if (si != 0xFFFFFFFFu) {
                    const auto seg = (s_seg_unif != 0u) ? s_seg : src.flex.vn.d_segs[si];
                    const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
                    const uint64_t *vw =
                        (seg.valid_kind == TENZZA_VALID_BITMASK && src.flex.vn.d_valid_bits)
                            ? (src.flex.vn.d_valid_bits + (seg.valid_off >> 3u))
                            : nullptr;
                    if (tenzza::tl::ValidityBitIsValid(seg.valid_kind, vw, lr)) {
                        const uint8_t *pk =
                            src.flex.vn.d_packed ? (src.flex.vn.d_packed + seg.packed_off) : nullptr;
                        const uint32_t c = tenzza::tl::UnpackBitpackedU32(pk, lr, seg.bit_width);
                        if (c != 0u && c < seg.num_entries) {
                            const uint32_t eid = d_seg_base[si] + c;
                            if (eid < total_entries && (d_entry_state[eid] & 4u) != 0u) {
                                unsigned long long *mark_slot =
                                    (out_dtype == TENZZA_DTYPE_I128)
                                        ? reinterpret_cast<unsigned long long *>(
                                              &static_cast<TenzzaI128 *>(d_entry_vals)[eid].lo)
                                        : reinterpret_cast<unsigned long long *>(
                                              &static_cast<uint64_t *>(d_entry_vals)[eid]);
                                if (atomicExch(mark_slot, 1ULL) == 0ULL) {
                                    ++local_active_ovf_cnt;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (local_active_ovf_cnt != 0ULL && d_active_ovf_count != nullptr) {
        atomicAdd(d_active_ovf_count, static_cast<unsigned long long>(local_active_ovf_cnt));
    }
}

__global__ __launch_bounds__(kBlockThreads) void BroadcastDictTryCastKernel(
    VarcharSrcDev src, uint8_t dict_kind, const uint32_t *__restrict__ d_seg_base,
    uint32_t total_entries, const void *__restrict__ d_entry_vals,
    const uint8_t *__restrict__ d_entry_state, uint64_t row_count, uint8_t out_dtype,
    const uint64_t *__restrict__ d_filter_bits, void *__restrict__ dst_data,
    uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_flags) {
    __shared__ uint32_t s_valid[8];
    __shared__ tenzza::storage::internal::VarcharNativeSegDesc s_seg;
    __shared__ uint32_t s_seg_idx, s_seg_unif;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u, local_err = 0u;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (dict_kind == 0u) {
            __syncthreads();
            if (tid == 0u) {
                const uint64_t bend = (br + kBlockThreads < row_count) ? (br + kBlockThreads) : row_count;
                const uint32_t si = FindTryCastVnSegDev(src.flex.vn.d_segs, src.flex.vn.num_segs, br);
                if (si != 0xFFFFFFFFu &&
                    bend - 1ULL < src.flex.vn.d_segs[si].row_start +
                                      static_cast<uint64_t>(src.flex.vn.d_segs[si].row_count)) {
                    s_seg = src.flex.vn.d_segs[si]; s_seg_idx = si; s_seg_unif = 1u;
                } else { s_seg_unif = 0u; }
            }
            __syncthreads();
        }
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) || tenzza::expr::BitmaskValid(d_filter_bits, row);
            bool has_eid = false; uint32_t eid = 0u;
            if (active) {
                if (dict_kind == 1u) {
                    const uint32_t c = src.flex.d_dict_codes[row];
                    if (c != 0xFFFFFFFFu) { eid = (c < total_entries) ? c : 0u; has_eid = true; }
                } else if (dict_kind == 2u) {
                    uint64_t sr = row; bool ok_r = true;
                    if (src.tdict_indexed_row_ids != nullptr) {
                        const int32_t m = src.tdict_indexed_row_ids[row];
                        if (m < 0) ok_r = false; else sr = static_cast<uint64_t>(m);
                    }
                    if (ok_r && tenzza::expr::BitmaskValid(src.flat_valid_bits, sr)) {
                        const uint32_t c = src.tdict_codes[sr];
                        if (c != 0xFFFFFFFFu && c < total_entries &&
                            tenzza::expr::BitmaskValid(src.tdict_valid_bits, c)) {
                            eid = c; has_eid = true;
                        }
                    }
                } else {
                    const uint32_t si = (s_seg_unif != 0u) ? s_seg_idx
                        : FindTryCastVnSegDev(src.flex.vn.d_segs, src.flex.vn.num_segs, row);
                    if (si != 0xFFFFFFFFu) {
                        const auto seg = (s_seg_unif != 0u) ? s_seg : src.flex.vn.d_segs[si];
                        const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
                        const uint64_t *vw = (seg.valid_kind == TENZZA_VALID_BITMASK && src.flex.vn.d_valid_bits)
                            ? (src.flex.vn.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
                        if (tenzza::tl::ValidityBitIsValid(seg.valid_kind, vw, lr)) {
                            const uint8_t *pk = src.flex.vn.d_packed ? (src.flex.vn.d_packed + seg.packed_off) : nullptr;
                            const uint32_t c = tenzza::tl::UnpackBitpackedU32(pk, lr, seg.bit_width);
                            if (c != 0u && c < seg.num_entries) { eid = d_seg_base[si] + c; has_eid = true; }
                        }
                    }
                }
            }
            const uint8_t st = has_eid ? d_entry_state[eid] : 0u;
            local_err |= static_cast<uint32_t>(st & 7u);
            RecordIntervalError(d_flags, row_count, row, static_cast<uint8_t>((st >> 3u) & 3u));
            const bool ok = has_eid && ((st & 0x80u) != 0u);
            if (out_dtype == TENZZA_DTYPE_I128) {
                static_cast<TenzzaI128 *>(dst_data)[row] =
                    ok ? static_cast<const TenzzaI128 *>(d_entry_vals)[eid] : TenzzaI128{0ULL, 0LL};
            } else {
                tenzza::expr::StoreScalar64ToCol(
                    dst_data, out_dtype, row,
                    ok ? static_cast<const uint64_t *>(d_entry_vals)[eid] : 0ULL);
            }
            if (ok) vf = 1u; else local_null = 1u;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(&d_flags[0], 1u);
    if (local_err != 0u) atomicOr(&d_flags[1], local_err);
}


} // namespace tenzza::expr::ext::in_list_detail
