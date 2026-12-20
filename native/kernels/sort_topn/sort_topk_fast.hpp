// SPDX-License-Identifier: Apache-2.0
// Fast Single-Pass Sample-Threshold GPU Top-K, Multi-Key Boundary Tie-Cascading,
// Direct COL_FIXED_COMP Inline Decoding, and Localized Long-VARCHAR Full-Sort Tie-Breaking.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero spin-locks, zero LibTorch).
#pragma once

#include "runtime/gpu_device_profile.hpp"
#include <cmath>

namespace tqex_sort_v2 {
namespace {

constexpr uint32_t kTopKSampleSize = 65536u;
constexpr uint32_t kTopKMaxCascadePreds = 32u;
constexpr uint32_t kTopKMaxVarcharChunks = 16u;
constexpr uint32_t kBpGroupRows = 2048u;
constexpr uint64_t kFlexLongFlag = (1ULL << 62u);

// ---------------------------------------------------------------------------
// 1. Direct COL_FIXED_COMP Device View & In-Register Decoder
// ---------------------------------------------------------------------------

struct FixedCompColView {
    const tqex_gpu_store_internal::FixedCompSegDesc *d_segs;
    const uint8_t *d_payload;
    const uint64_t *d_valid_bits;
    const uint32_t *d_rle_prefix;
    uint32_t num_segs;
    uint32_t _pad;
};

struct FcBpGroupHeader {
    uint8_t mode;
    uint8_t bit_width;
    uint32_t payload_off;
    uint64_t frame_raw;
    uint64_t const_raw;
};

struct TopKKeyCursor {
    uint32_t vn_seg_idx = 0xFFFFFFFFu;
    uint64_t vn_row_start = 0ULL;
    uint64_t vn_row_end = 0ULL;
    uint32_t fc_seg_idx = 0xFFFFFFFFu;
    uint64_t fc_row_start = 0ULL;
    uint64_t fc_row_end = 0ULL;
    uint32_t fc_rle_run = 0xFFFFFFFFu;
    uint32_t fc_rle_start = 0u;
    uint32_t fc_rle_end = 0u;
    uint32_t fc_bp_group = 0xFFFFFFFFu;
    FcBpGroupHeader fc_bp_hdr{};
};

__host__ __device__ __forceinline__ uint16_t FcReadU16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}
__host__ __device__ __forceinline__ uint32_t FcReadU32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}
__host__ __device__ __forceinline__ uint64_t FcReadU64(const uint8_t *p) {
    return static_cast<uint64_t>(FcReadU32(p)) | (static_cast<uint64_t>(FcReadU32(p + 4)) << 32u);
}
__host__ __device__ __forceinline__ uint64_t FcReadRawU(const uint8_t *p, uint8_t w) {
    if (w == 1u) return static_cast<uint64_t>(p[0]);
    if (w == 2u) return static_cast<uint64_t>(FcReadU16(p));
    if (w == 4u) return static_cast<uint64_t>(FcReadU32(p));
    return FcReadU64(p);
}

__host__ __device__ __forceinline__ int64_t FcExtendRaw(uint64_t raw, uint8_t w, uint8_t is_signed) {
    if (w == 1u) return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw)) : static_cast<int64_t>(static_cast<uint8_t>(raw));
    if (w == 2u) return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw)) : static_cast<int64_t>(static_cast<uint16_t>(raw));
    if (w == 4u) return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw)) : static_cast<int64_t>(static_cast<uint32_t>(raw));
    return static_cast<int64_t>(raw);
}

__host__ __device__ __forceinline__ uint32_t FcFindSeg(
    const tqex_gpu_store_internal::FixedCompSegDesc *d_segs, uint32_t num_segs, uint64_t row) {
    uint32_t lo = 0u, hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_segs[mid].row_start <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

__host__ __device__ __forceinline__ uint32_t FcFindRleRun(const uint32_t *prefix,
                                                          uint32_t entry_count, uint32_t local_row) {
    uint32_t lo = 1u, hi = entry_count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (prefix[mid] <= local_row) lo = mid + 1u;
        else hi = mid;
    }
    return (lo > 0u) ? (lo - 1u) : 0u;
}

__host__ __device__ __forceinline__ FcBpGroupHeader FcDecodeBpHeader(
    const uint8_t *seg_base, const tqex_gpu_store_internal::FixedCompSegDesc &seg, uint32_t g) {
    FcBpGroupHeader h{};
    const uint32_t enc = FcReadU32(seg_base + (seg.aux_off - (g + 1u) * 4u));
    h.mode = static_cast<uint8_t>(enc >> 24u);
    const uint32_t off = enc & 0x00FFFFFFu;
    const uint8_t *gptr = seg_base + off;
    const uint8_t w = seg.src_width;
    if (h.mode == tqex_gpu_store::TQEX_BP_CONSTANT) {
        h.const_raw = FcReadRawU(gptr, w);
        h.payload_off = off + w;
    } else if (h.mode == tqex_gpu_store::TQEX_BP_CONSTANT_DELTA) {
        h.frame_raw = FcReadRawU(gptr, w);
        h.const_raw = FcReadRawU(gptr + w, w);
        h.payload_off = off + 2u * w;
    } else if (h.mode == tqex_gpu_store::TQEX_BP_FOR) {
        h.frame_raw = FcReadRawU(gptr, w);
        uint32_t bw = static_cast<uint32_t>(FcReadRawU(gptr + w, w));
        const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
        h.bit_width = static_cast<uint8_t>(bw > max_bits ? max_bits : bw);
        h.payload_off = off + 2u * w;
    }
    return h;
}

__host__ __device__ __forceinline__ uint64_t FcExtractBpU64(const uint8_t *packed, uint32_t gi,
                                                            uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint8_t *sub_ptr = packed + static_cast<size_t>(gi >> 5u) * 4u * bw;
    const uint32_t bit_pos = (gi & 31u) * bw;
    const uint32_t widx = bit_pos >> 5u;
    const uint32_t shift = bit_pos & 31u;
    uint64_t val = static_cast<uint64_t>(FcReadU32(sub_ptr + widx * 4u)) >> shift;
    if (shift + bw > 32u) val |= static_cast<uint64_t>(FcReadU32(sub_ptr + (widx + 1u) * 4u)) << (32u - shift);
    if (shift + bw > 64u) val |= static_cast<uint64_t>(FcReadU32(sub_ptr + (widx + 2u) * 4u)) << (64u - shift);
    if (bw < 64u) val &= (1ULL << bw) - 1ULL;
    return val;
}

__host__ __device__ __forceinline__ uint64_t CanonicalOrderFromScalar(uint64_t raw, int64_t sv,
                                                                      int32_t dtype) {
    switch (dtype) {
    case TQEX_TCR_F32: return static_cast<uint64_t>(tqex_semantics::FloatTotalOrderKey(tqex_semantics::BitsToFloat(static_cast<uint32_t>(raw))));
    case TQEX_TCR_F64: return tqex_semantics::DoubleTotalOrderKey(tqex_semantics::BitsToDouble(raw));
    case TQEX_TCR_I8: return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(sv)) ^ 0x80u);
    case TQEX_TCR_I16: return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(sv)) ^ 0x8000u);
    case TQEX_TCR_I32: return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(sv)) ^ 0x80000000u);
    case TQEX_TCR_I64: return static_cast<uint64_t>(sv) ^ 0x8000000000000000ULL;
    case TQEX_TCR_U8: return static_cast<uint64_t>(sv) & 0xFFULL;
    case TQEX_TCR_U16: return static_cast<uint64_t>(sv) & 0xFFFFULL;
    case TQEX_TCR_U32: return static_cast<uint64_t>(sv) & 0xFFFFFFFFULL;
    case TQEX_TCR_U64: return static_cast<uint64_t>(sv);
    case TQEX_TCR_BOOL: return (sv != 0LL) ? 1ULL : 0ULL;
    default: return 0ULL;
    }
}

__host__ __device__ __forceinline__ bool ReadFixedCompRowWithCursor(
    const FixedCompColView &fc, int32_t dtype, uint64_t row, TopKKeyCursor *cur, uint64_t &canon_out) {
    if (fc.num_segs == 0u || fc.d_segs == nullptr) return false;
    uint32_t sidx = 0u;
    if (cur != nullptr && cur->fc_seg_idx != 0xFFFFFFFFu &&
        row >= cur->fc_row_start && row < cur->fc_row_end) {
        sidx = cur->fc_seg_idx;
    } else {
        sidx = FcFindSeg(fc.d_segs, fc.num_segs, row);
        if (cur != nullptr) {
            const auto &s = fc.d_segs[sidx];
            cur->fc_seg_idx = sidx;
            cur->fc_row_start = s.row_start;
            cur->fc_row_end = s.row_start + static_cast<uint64_t>(s.row_count);
            cur->fc_rle_run = 0xFFFFFFFFu;
            cur->fc_bp_group = 0xFFFFFFFFu;
        }
    }
    const auto &seg = fc.d_segs[sidx];
    if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_CONST_ALL_NULL ||
        seg.valid_kind == tqex_gpu_store::TQEX_VALID_ALL_NULL) {
        return false;
    }
    const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
    if (seg.valid_kind == tqex_gpu_store::TQEX_VALID_BITMASK) {
        const uint64_t *vw = fc.d_valid_bits + (seg.valid_off >> 3u);
        if (((vw[lr >> 6u] >> (lr & 63u)) & 1ULL) == 0ULL) return false;
    }
    uint64_t raw = 0ULL;
    int64_t sv = 0LL;
    if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_CONST_VAL) {
        sv = seg.const_val;
        raw = static_cast<uint64_t>(seg.const_val);
    } else if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_UNCOMPRESSED) {
        const uint8_t w = seg.src_width;
        raw = FcReadRawU(fc.d_payload + seg.payload_off + static_cast<size_t>(lr) * w, w);
        sv = FcExtendRaw(raw, w, seg.is_signed);
    } else if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_RLE) {
        const uint32_t *prefix = fc.d_rle_prefix + seg.rle_prefix_off;
        uint32_t rk = 0u;
        if (cur != nullptr && cur->fc_rle_run != 0xFFFFFFFFu &&
            lr >= cur->fc_rle_start && lr < cur->fc_rle_end) {
            rk = cur->fc_rle_run;
        } else {
            rk = FcFindRleRun(prefix, seg.entry_count, lr);
            if (cur != nullptr) {
                cur->fc_rle_run = rk;
                cur->fc_rle_start = prefix[rk];
                cur->fc_rle_end = prefix[rk + 1u];
            }
        }
        const uint8_t w = seg.src_width;
        raw = FcReadRawU(fc.d_payload + seg.payload_off + 8u + static_cast<size_t>(rk) * w, w);
        sv = FcExtendRaw(raw, w, seg.is_signed);
    } else if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_BITPACKING) {
        const uint32_t g = lr / kBpGroupRows;
        const uint32_t gi = lr - g * kBpGroupRows;
        const uint8_t *seg_base = fc.d_payload + seg.payload_off;
        FcBpGroupHeader gh{};
        if (cur != nullptr && cur->fc_bp_group == g) {
            gh = cur->fc_bp_hdr;
        } else {
            gh = FcDecodeBpHeader(seg_base, seg, g);
            if (cur != nullptr) {
                cur->fc_bp_group = g;
                cur->fc_bp_hdr = gh;
            }
        }
        if (gh.mode == tqex_gpu_store::TQEX_BP_CONSTANT) raw = gh.const_raw;
        else if (gh.mode == tqex_gpu_store::TQEX_BP_CONSTANT_DELTA) raw = gh.const_raw * static_cast<uint64_t>(gi) + gh.frame_raw;
        else raw = FcExtractBpU64(seg_base + gh.payload_off, gi, gh.bit_width) + gh.frame_raw;
        sv = FcExtendRaw(raw, seg.src_width, seg.is_signed);
    } else {
        return false;
    }
    canon_out = CanonicalOrderFromScalar(raw, sv, dtype);
    return true;
}

__host__ __device__ __forceinline__ bool FixedCompRowValidDev(const FixedCompColView &fc,
                                                              uint64_t row) {
    if (fc.num_segs == 0u || fc.d_segs == nullptr) return false;
    const auto &seg = fc.d_segs[FcFindSeg(fc.d_segs, fc.num_segs, row)];
    if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_CONST_ALL_NULL ||
        seg.valid_kind == tqex_gpu_store::TQEX_VALID_ALL_NULL) return false;
    if (seg.valid_kind == tqex_gpu_store::TQEX_VALID_BITMASK) {
        const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
        const uint64_t *vw = fc.d_valid_bits + (seg.valid_off >> 3u);
        return ((vw[lr >> 6u] >> (lr & 63u)) & 1ULL) != 0ULL;
    }
    return true;
}

__global__ void CheckFixedCompBpSupportedKernel(
    const tqex_gpu_store_internal::FixedCompSegDesc *d_segs, const uint8_t *d_payload,
    uint32_t num_segs, uint32_t *d_unsupported) {
    uint32_t bad = 0u;
    for (uint32_t s = blockIdx.x; s < num_segs; s += gridDim.x) {
        const auto seg = d_segs[s];
        if (seg.encoding != tqex_gpu_store::TQEX_FIXED_SEG_BITPACKING) continue;
        const uint8_t *seg_base = d_payload + seg.payload_off;
        for (uint32_t g = threadIdx.x; g < seg.entry_count; g += kBlockThreads) {
            const uint32_t need_off = (g + 1u) * 4u;
            if (seg.aux_off < need_off || seg.aux_off > seg.payload_bytes) { bad = 1u; break; }
            const uint8_t mode = static_cast<uint8_t>(FcReadU32(seg_base + (seg.aux_off - need_off)) >> 24u);
            if (mode != tqex_gpu_store::TQEX_BP_CONSTANT &&
                mode != tqex_gpu_store::TQEX_BP_CONSTANT_DELTA &&
                mode != tqex_gpu_store::TQEX_BP_FOR) { bad = 1u; break; }
        }
    }
    if (bad != 0u) atomicOr(d_unsupported, 1u);
}

inline bool TryBuildFixedCompDirectView(const std::shared_ptr<tqex_gpu_store_internal::GpuFixedCompCol> &fc,
                                        int32_t dtype, uint64_t n, int32_t device_id,
                                        FixedCompColView &view_out, uint8_t &has_nulls_out) {
    if (!fc || fc->total_rows < n || fc->num_segs == 0u || !fc->d_segs) return false;
    if (fc->src_width != 1u && fc->src_width != 2u && fc->src_width != 4u && fc->src_width != 8u) return false;
    const bool is_float = (dtype == TQEX_TCR_F32 || dtype == TQEX_TCR_F64);
    if ((dtype == TQEX_TCR_F32 && fc->src_width != 4u) || (dtype == TQEX_TCR_F64 && fc->src_width != 8u)) return false;
    bool need_bp_check = false;
    bool any_null = fc->has_null;
    for (const auto &seg : fc->h_segs) {
        if (is_float && seg.src_width != fc->src_width) return false;
        if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == tqex_gpu_store::TQEX_VALID_ALL_NULL) { any_null = true; continue; }
        if (seg.valid_kind == tqex_gpu_store::TQEX_VALID_BITMASK) {
            if (!fc->d_valid_bits) return false;
            any_null = true;
        }
        if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_CONST_VAL) continue;
        if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_UNCOMPRESSED) {
            if (!fc->d_payload) return false;
        } else if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_RLE) {
            if (!fc->d_payload || !fc->d_rle_prefix || seg.entry_count == 0u) return false;
        } else if (seg.encoding == tqex_gpu_store::TQEX_FIXED_SEG_BITPACKING) {
            if (is_float || !fc->d_payload || seg.entry_count == 0u) return false;
            need_bp_check = true;
        } else {
            return false;
        }
    }
    if (need_bp_check) {
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, 64u, device_id)) return false;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return false;
        guard.dirty = true;
        auto *d_bad = reinterpret_cast<uint32_t *>(sc.d_base());
        auto *h_bad = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemsetAsync(d_bad, 0, sizeof(uint32_t), stream))) return false;
        CheckFixedCompBpSupportedKernel<<<std::min<uint32_t>(fc->num_segs, 2048u), kBlockThreads, 0, stream>>>(
            fc->d_segs, fc->d_payload, fc->num_segs, d_bad);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_bad, d_bad, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return false;
        guard.dirty = false;
        if (*h_bad != 0u) return false;
    }
    view_out = FixedCompColView{fc->d_segs, fc->d_payload, fc->d_valid_bits, fc->d_rle_prefix, fc->num_segs, 0u};
    has_nulls_out = any_null ? 1u : 0u;
    return true;
}

// ---------------------------------------------------------------------------
// 2. Device Sort Key Descriptor & Canonical / Multi-Chunk Base-257 Encoders
// ---------------------------------------------------------------------------

struct SortKeyColDev {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    const uint64_t *radix257_keys;
    const uint32_t *compact_to_row;
    uint64_t byte_count;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t descending;
    uint8_t nulls_last;
    uint8_t use_exact_lex_dict;
    uint8_t fixed_width;
    uint8_t valid_is_u8;
    uint8_t is_flex_str;
    uint8_t is_fixed_comp;
    tqex_gpu_store_internal::FlexStrColDev flex_str;
    FixedCompColView fixed_comp;
};

__host__ __device__ __forceinline__ uint32_t ResolveSlotRow(const SortKeyColDev &col, uint32_t slot) {
    return (col.compact_to_row != nullptr) ? col.compact_to_row[slot] : slot;
}
__host__ __device__ __forceinline__ bool RowValidFlat(const uint64_t *vb, uint8_t hn, uint64_t row) {
    return (hn == 0u || vb == nullptr) || (((vb[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL);
}
__host__ __device__ __forceinline__ bool FilterBitTest(const uint64_t *fm, uint64_t row) {
    return (fm == nullptr) || (((fm[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL);
}
__device__ __forceinline__ uint64_t BitmaskTailMask(uint64_t n) {
    const uint32_t rem = static_cast<uint32_t>(n & 63ULL);
    return (rem == 0u) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__host__ __device__ __forceinline__ bool RowValidCol(const SortKeyColDev &col, uint32_t slot, uint64_t row) {
    if (col.is_flex_str != 0u) return (col.radix257_keys == nullptr) || ((col.radix257_keys[slot] & kFlexNullSentinel) == 0ULL);
    if (col.is_fixed_comp != 0u) return (col.has_nulls == 0u) || FixedCompRowValidDev(col.fixed_comp, row);
    if (col.has_nulls == 0u) return true;
    if (col.valid_is_u8 != 0u) return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    return RowValidFlat(col.valid_bits, col.has_nulls, row);
}

__host__ __device__ __forceinline__ void ResolveVarcharSpan(const SortKeyColDev &col, uint64_t row,
                                                            const uint8_t *&ptr_out, uint32_t &len_out) {
    const uint32_t off = col.offsets[row];
    const uint32_t len = (col.lengths != nullptr) ? col.lengths[row] : (col.offsets[row + 1u] - off);
    ptr_out = (len > 0u && col.data != nullptr) ? (static_cast<const uint8_t *>(col.data) + off) : nullptr;
    len_out = len;
}

__host__ __device__ __forceinline__ uint64_t EncodeRadix257AtOffset(const uint8_t *bytes, uint32_t len,
                                                                    uint32_t byte_off, bool &has_more_out) {
    uint64_t key = 0ULL;
    has_more_out = (len > byte_off + kRadix257Bytes);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t k = 0u; k < kRadix257Bytes; ++k) {
        const uint32_t pos = byte_off + k;
        key = key * kRadix257Base + ((pos < len) ? (static_cast<uint64_t>(bytes[pos]) + 1ULL) : 0ULL);
    }
    return key;
}

__host__ __device__ __forceinline__ uint64_t EncodeRadix257(const uint8_t *bytes, uint32_t len) {
    bool dummy = false;
    return EncodeRadix257AtOffset(bytes, len, 0u, dummy);
}

__device__ __forceinline__ uint64_t EncodeRadix257FsstAtOffset(const uint8_t *cbytes, uint32_t clen,
                                                               const uint64_t *sym, const uint8_t *slen,
                                                               uint32_t byte_off, bool &has_more_out) {
    uint64_t key = 0ULL;
    uint32_t filled = 0u, pos = 0u;
    const uint32_t stop = byte_off + kRadix257Bytes;
    has_more_out = false;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (pos >= stop) { has_more_out = true; return key; }
                if (pos >= byte_off) { key = key * kRadix257Base + (static_cast<uint64_t>(cbytes[i + 1u]) + 1ULL); ++filled; }
                ++pos;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (pos + L <= byte_off) {
                pos += L;
            } else {
                uint64_t w = sym[c];
                for (uint32_t k = 0u; k < L; ++k) {
                    if (pos >= stop) { has_more_out = true; return key; }
                    if (pos >= byte_off) { key = key * kRadix257Base + (static_cast<uint64_t>(w & 0xFFu) + 1ULL); ++filled; }
                    w >>= 8u;
                    ++pos;
                }
            }
            ++i;
        }
    }
    while (filled < kRadix257Bytes) { key *= kRadix257Base; ++filled; }
    return key;
}

__device__ __forceinline__ uint64_t EncodeRadix257Fsst(const uint8_t *cbytes, uint32_t clen,
                                                       const uint64_t *sym, const uint8_t *slen,
                                                       bool &is_long_out) {
    return EncodeRadix257FsstAtOffset(cbytes, clen, sym, slen, 0u, is_long_out);
}

__host__ __device__ __forceinline__ uint64_t CanonicalOrderU64(const SortKeyColDev &col,
                                                               uint32_t slot, uint64_t row) {
    if (col.use_exact_lex_dict != 0u) return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    if (col.dtype == TQEX_TCR_VARCHAR) return col.radix257_keys[slot] & kRadix257Mask57;
    if (col.is_fixed_comp != 0u) {
        uint64_t canon = 0ULL;
        (void)ReadFixedCompRowWithCursor(col.fixed_comp, col.dtype, row, nullptr, canon);
        return canon;
    }
    if (col.fixed_width != 0u) {
        if (col.dtype == TQEX_TCR_F32) return static_cast<uint64_t>(tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
        if (col.dtype == TQEX_TCR_F64) return tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
        int64_t sv = 0LL;
        if (col.fixed_width == 1u) sv = static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
        else if (col.fixed_width == 2u) sv = static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
        else if (col.fixed_width == 4u) sv = static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
        else sv = static_cast<const int64_t *>(col.data)[row];
        return CanonicalOrderFromScalar(static_cast<uint64_t>(sv), sv, col.dtype);
    }
    switch (col.dtype) {
    case TQEX_TCR_I8: return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<const int8_t *>(col.data)[row]) ^ 0x80u);
    case TQEX_TCR_I16: return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<const int16_t *>(col.data)[row]) ^ 0x8000u);
    case TQEX_TCR_I32: return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<const int32_t *>(col.data)[row]) ^ 0x80000000u);
    case TQEX_TCR_I64: return static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]) ^ 0x8000000000000000ULL;
    case TQEX_TCR_U8: return static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TQEX_TCR_U16: return static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TQEX_TCR_U32: return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TQEX_TCR_U64: return static_cast<const uint64_t *>(col.data)[row];
    case TQEX_TCR_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
    case TQEX_TCR_F32: return static_cast<uint64_t>(tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
    case TQEX_TCR_F64: return tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
    default: return 0ULL;
    }
}

// ---------------------------------------------------------------------------
// 3. Unified Top-K Key Evaluator, Bound Rank & Portable Block Compaction
// ---------------------------------------------------------------------------

struct KeyBound {
    uint8_t tier; // 0 = first rank tier, 1 = second rank tier, 2 = accept-all sentinel
    uint8_t _pad[7];
    uint64_t key;
};

struct CascadeEqPred {
    uint32_t key_idx;
    uint8_t is_null;
    uint8_t is_varchar_chunk;
    uint16_t varchar_byte_off;
    uint8_t require_short_end;
    uint8_t _pad[3];
    uint64_t target_ord_key;
};

__host__ __device__ __forceinline__ int CompareKeyBound(uint8_t ta, uint64_t ka, const KeyBound &b) {
    if (ta != b.tier) return (ta < b.tier) ? -1 : 1;
    if (ka != b.key) return (ka < b.key) ? -1 : 1;
    return 0;
}

__device__ __forceinline__ void ComputeBlockRowChunk(uint64_t n, uint64_t &b0, uint64_t &b1) {
    const uint64_t g = static_cast<uint64_t>(gridDim.x);
    const uint64_t chunk = (n + g - 1ULL) / g;
    b0 = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (b0 > n) b0 = n;
    b1 = b0 + chunk;
    if (b1 > n) b1 = n;
}

__device__ __forceinline__ bool EvalTopKPlainKeyDev(const SortKeyColDev &col, uint32_t slot,
                                                    uint16_t v_off, TopKKeyCursor *cur,
                                                    uint64_t &ord_out, bool &more_out) {
    more_out = false;
    const uint64_t row = ResolveSlotRow(col, slot);
    if (col.dtype == TQEX_TCR_VARCHAR && col.use_exact_lex_dict == 0u) {
        if (col.is_flex_str != 0u) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            tqex_tl::VarcharNativeRowSpan sp{};
            if (col.flex_str.kind == 1 && cur != nullptr) {
                if (cur->vn_seg_idx == 0xFFFFFFFFu || row < cur->vn_row_start || row >= cur->vn_row_end) {
                    uint32_t r_tmp = 0u;
                    const uint32_t sidx = tqex_gpu_store_internal::FindVNativeSegDev(col.flex_str.vn, row, r_tmp);
                    if (sidx == 0xFFFFFFFFu) return false;
                    const auto &seg = col.flex_str.vn.d_segs[sidx];
                    cur->vn_seg_idx = sidx;
                    cur->vn_row_start = seg.row_start;
                    cur->vn_row_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
                }
                sp = tqex_gpu_store_internal::ReadVNativeSegRowDev(
                    col.flex_str.vn, cur->vn_seg_idx, static_cast<uint32_t>(row - cur->vn_row_start), sym, slen);
            } else {
                sp = tqex_gpu_store_internal::ReadFlexStrRowDev(col.flex_str, row, sym, slen);
            }
            if (sp.is_null != 0u) return false;
            const uint64_t raw = (sp.len == 0u) ? 0ULL
                                 : (sp.is_fsst ? EncodeRadix257FsstAtOffset(sp.ptr, sp.len, sym, slen, v_off, more_out)
                                               : EncodeRadix257AtOffset(sp.ptr, sp.len, v_off, more_out));
            ord_out = (col.descending != 0u) ? (kRadix257Mask57 - raw) : raw;
            return true;
        }
        if (!RowValidFlat(col.valid_bits, col.has_nulls, row)) return false;
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        ResolveVarcharSpan(col, row, ptr, len);
        const uint64_t raw = (len > 0u && ptr != nullptr) ? EncodeRadix257AtOffset(ptr, len, v_off, more_out) : 0ULL;
        ord_out = (col.descending != 0u) ? (kRadix257Mask57 - raw) : raw;
        return true;
    }
    if (col.is_fixed_comp != 0u) {
        uint64_t canon = 0ULL;
        if (!ReadFixedCompRowWithCursor(col.fixed_comp, col.dtype, row, cur, canon)) return false;
        ord_out = (col.descending != 0u) ? ~canon : canon;
        return true;
    }
    if (!RowValidCol(col, slot, row)) return false;
    const uint64_t canon = CanonicalOrderU64(col, slot, row);
    ord_out = (col.descending != 0u) ? ~canon : canon;
    return true;
}

__device__ __forceinline__ bool EvalTopKKeyAnyDev(
    const SortKeyColDev &col, const tqex_expr_inline::ExprInlineProgramRef *eref,
    const TqexExprProgramDesc *s_prog, const tqex_expr::ExprProgramMeta *s_meta,
    const tqex_expr::ExprDeviceCol *s_in, uint32_t slot, uint16_t v_off, TopKKeyCursor *cur,
    uint64_t &ord_out, bool &more_out, bool &ovf_out) {
    if (eref != nullptr && eref->active != 0u) {
        more_out = false;
        const uint64_t row = ResolveSlotRow(col, slot);
        const auto r = (s_prog != nullptr)
                           ? tqex_expr_inline::EvalFixedExprRow64(*s_prog, *s_meta, s_in, row)
                           : tqex_expr_inline::EvalFixedExprRow64(*eref->d_prog, *eref->d_meta, eref->d_inputs, row);
        if (r.overflow != 0u) { ovf_out = true; return false; }
        if (r.valid == 0u) return false;
        const uint64_t canon = CanonicalOrderFromScalar(r.val, static_cast<int64_t>(r.val), col.dtype);
        ord_out = (col.descending != 0u) ? ~canon : canon;
        return true;
    }
    return EvalTopKPlainKeyDev(col, slot, v_off, cur, ord_out, more_out);
}

template <bool kHasActiveExpr>
__device__ __forceinline__ bool EvalActiveKeyDev(
    const SortKeyColDev &col, const tqex_expr_inline::ExprInlineProgramRef *eref,
    const TqexExprProgramDesc *s_prog, const tqex_expr::ExprProgramMeta *s_meta,
    const tqex_expr::ExprDeviceCol *s_in, uint32_t slot, uint16_t v_off, TopKKeyCursor *cur,
    uint64_t &ord_out, bool &more_out, bool &ovf_out) {
    if constexpr (kHasActiveExpr) {
        return EvalTopKKeyAnyDev(col, eref, s_prog, s_meta, s_in, slot, v_off, cur, ord_out, more_out, ovf_out);
    } else {
        return EvalTopKPlainKeyDev(col, slot, v_off, cur, ord_out, more_out);
    }
}

__device__ __forceinline__ bool EvalCascadePredsDev(
    const SortKeyColDev *d_keys, const tqex_expr_inline::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint32_t slot, bool &ovf_out) {
    for (uint32_t p = 0u; p < num_preds; ++p) {
        const CascadeEqPred pred = d_preds[p];
        const tqex_expr_inline::ExprInlineProgramRef *eref =
            (d_expr_refs != nullptr) ? (d_expr_refs + pred.key_idx) : nullptr;
        uint64_t ok = 0ULL;
        bool more = false;
        const bool valid = EvalTopKKeyAnyDev(d_keys[pred.key_idx], eref, nullptr, nullptr, nullptr,
                                             slot, pred.varchar_byte_off, nullptr, ok, more, ovf_out);
        if (ovf_out) return false;
        if (pred.is_null != 0u) {
            if (valid) return false;
        } else {
            if (!valid || ok != pred.target_ord_key) return false;
            if (pred.require_short_end != 0u && more) return false;
        }
    }
    return true;
}

__device__ __forceinline__ void MakeKeyRank(const SortKeyColDev &col, bool valid, uint64_t ord_key,
                                            uint8_t &tier_out, uint64_t &key_out) {
    tier_out = valid ? ((col.nulls_last != 0u) ? 0u : 1u) : ((col.nulls_last != 0u) ? 1u : 0u);
    key_out = valid ? ord_key : 0ULL;
}

// Portable wave32/wave64-safe Blelloch exclusive scan & block compaction into d_out[0..max_out).
__device__ __forceinline__ void BlockCompactKeep(bool keep, uint32_t row_val, uint32_t max_out,
                                                 uint32_t *d_out, uint32_t *d_written,
                                                 uint32_t *s_scan, uint32_t &s_base,
                                                 uint32_t &s_any, bool &capped_io) {
    const uint32_t tid = threadIdx.x;
    if (capped_io) return;
    if (tid == 0u) s_any = 0u;
    __syncthreads();
    if (keep) s_any = 1u;
    __syncthreads();
    if (s_any != 0u) {
        s_scan[tid] = keep ? 1u : 0u;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t idx = (tid + 1u) * (off << 1u) - 1u;
            if (idx < kBlockThreads) s_scan[idx] += s_scan[idx - off];
            __syncthreads();
        }
        if (tid == 0u) {
            const uint32_t blk_cnt = s_scan[kBlockThreads - 1u];
            s_scan[kBlockThreads - 1u] = 0u;
            s_base = (blk_cnt > 0u) ? atomicAdd(d_written, blk_cnt) : 0u;
        }
        __syncthreads();
        for (uint32_t off = kBlockThreads >> 1u; off > 0u; off >>= 1u) {
            const uint32_t idx = (tid + 1u) * (off << 1u) - 1u;
            if (idx < kBlockThreads) {
                const uint32_t t = s_scan[idx - off];
                s_scan[idx - off] = s_scan[idx];
                s_scan[idx] += t;
            }
            __syncthreads();
        }
        if (s_base >= max_out) {
            capped_io = true;
        } else if (keep) {
            const uint32_t pos = s_base + s_scan[tid];
            if (pos < max_out) d_out[pos] = row_val;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void BlockReduceSumToGlobal(uint64_t val, uint64_t *s_red,
                                                       unsigned long long *d_dst) {
    const uint32_t tid = threadIdx.x;
    s_red[tid] = val;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_red[0] > 0ULL) atomicAdd(d_dst, static_cast<unsigned long long>(s_red[0]));
    __syncthreads();
}

// ---------------------------------------------------------------------------
// 4. Single-Pass Sample-Threshold & Radix Fallback / Cascade Kernels
// ---------------------------------------------------------------------------

template <bool kHasActiveExpr>
__global__ void TopKSampleKeyKernel(const SortKeyColDev *d_keys,
                                    const tqex_expr_inline::ExprInlineProgramRef *d_expr_refs,
                                    const CascadeEqPred *d_preds, uint32_t num_preds,
                                    uint32_t cur_key_idx, uint16_t v_off, uint64_t n,
                                    const uint64_t *d_filter_mask, uint32_t sample_n,
                                    uint64_t *d_samp_keys, uint8_t *d_samp_tag, uint32_t *d_ovf) {
    __shared__ TqexExprProgramDesc s_prog;
    __shared__ tqex_expr::ExprProgramMeta s_meta;
    __shared__ tqex_expr::ExprDeviceCol s_in[tqex_expr_inline::kInlineMaxInputs];
    const auto *eref = (kHasActiveExpr && d_expr_refs != nullptr) ? (d_expr_refs + cur_key_idx) : nullptr;
    if constexpr (kHasActiveExpr) tqex_expr_inline::LoadInlineProgramToShared(*eref, s_prog, s_meta, s_in);

    const uint32_t idx = blockIdx.x * kBlockThreads + threadIdx.x;
    if (idx >= sample_n) return;
    const uint64_t lo = (static_cast<uint64_t>(idx) * n) / sample_n;
    const uint64_t hi = (static_cast<uint64_t>(idx + 1u) * n) / sample_n;
    uint64_t h = static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    const uint64_t slot = lo + ((h ^ (h >> 27u)) % ((hi > lo) ? (hi - lo) : 1ULL));

    d_samp_tag[idx] = 0u;
    d_samp_keys[idx] = 0ULL;
    if (!FilterBitTest(d_filter_mask, slot)) return;
    bool ovf = false;
    if (num_preds > 0u && !EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, static_cast<uint32_t>(slot), ovf)) {
        if (ovf) atomicOr(d_ovf, 1u);
        return;
    }
    uint64_t ord_k = 0ULL;
    bool more = false;
    const bool valid = EvalActiveKeyDev<kHasActiveExpr>(
        d_keys[cur_key_idx], eref, &s_prog, &s_meta, s_in, static_cast<uint32_t>(slot), v_off, nullptr, ord_k, more, ovf);
    if (ovf) { atomicOr(d_ovf, 1u); return; }
    d_samp_tag[idx] = valid ? 2u : 1u;
    d_samp_keys[idx] = valid ? ord_k : 0ULL;
}

template <bool kHasActiveExpr>
__global__ void TopKSinglePassThresholdKernel(
    const SortKeyColDev *d_keys, const tqex_expr_inline::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint32_t cur_key_idx, uint16_t v_off,
    uint64_t n, const uint64_t *d_filter_mask, KeyBound thresh, uint32_t compact_cap,
    uint32_t *d_strict_rows, uint32_t *d_strict_written, uint32_t *d_eq_rows,
    uint32_t *d_eq_written, unsigned long long *d_counters) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint64_t s_red[kBlockThreads];
    __shared__ uint32_t s_base, s_any;
    __shared__ TqexExprProgramDesc s_prog;
    __shared__ tqex_expr::ExprProgramMeta s_meta;
    __shared__ tqex_expr::ExprDeviceCol s_in[tqex_expr_inline::kInlineMaxInputs];
    const auto *eref = (kHasActiveExpr && d_expr_refs != nullptr) ? (d_expr_refs + cur_key_idx) : nullptr;
    if constexpr (kHasActiveExpr) tqex_expr_inline::LoadInlineProgramToShared(*eref, s_prog, s_meta, s_in);

    const uint32_t tid = threadIdx.x;
    const SortKeyColDev col = d_keys[cur_key_idx];
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);

    TopKKeyCursor cur{};
    uint64_t l_act = 0ULL, l_strict = 0ULL, l_eq = 0ULL;
    uint32_t l_eq_long = 0u, l_ovf = 0u;
    bool strict_capped = false;
    bool eq_capped = (d_eq_rows == nullptr);

    for (uint64_t br = row_begin; br < row_end; br += kBlockThreads) {
        const uint64_t slot = br + tid;
        bool is_strict = false, is_eq = false;
        if (slot < row_end && FilterBitTest(d_filter_mask, slot)) {
            bool ovf = false;
            const bool pass = (num_preds == 0u) ||
                              EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, static_cast<uint32_t>(slot), ovf);
            if (ovf) {
                l_ovf = 1u;
            } else if (pass) {
                ++l_act;
                uint64_t ord_k = 0ULL;
                bool more = false;
                const bool valid = EvalActiveKeyDev<kHasActiveExpr>(
                    col, eref, &s_prog, &s_meta, s_in, static_cast<uint32_t>(slot), v_off, &cur, ord_k, more, ovf);
                if (ovf) {
                    l_ovf = 1u;
                } else {
                    uint8_t tier = 0u;
                    uint64_t rk = 0ULL;
                    MakeKeyRank(col, valid, ord_k, tier, rk);
                    const int cmp = CompareKeyBound(tier, rk, thresh);
                    if (cmp < 0) { is_strict = true; ++l_strict; }
                    else if (cmp == 0) { is_eq = true; ++l_eq; if (more) l_eq_long = 1u; }
                }
            }
        }
        BlockCompactKeep(is_strict, static_cast<uint32_t>(slot), compact_cap, d_strict_rows,
                         d_strict_written, s_scan, s_base, s_any, strict_capped);
        if (d_eq_rows != nullptr) {
            BlockCompactKeep(is_eq, static_cast<uint32_t>(slot), compact_cap, d_eq_rows,
                             d_eq_written, s_scan, s_base, s_any, eq_capped);
        }
    }
    BlockReduceSumToGlobal(l_act, s_red, &d_counters[0]);
    BlockReduceSumToGlobal(l_strict, s_red, &d_counters[1]);
    BlockReduceSumToGlobal(l_eq, s_red, &d_counters[2]);
    if (l_eq_long != 0u) atomicAdd(&d_counters[3], 1ULL);
    if (l_ovf != 0u) atomicAdd(&d_counters[4], 1ULL);
}

template <bool kHasActiveExpr>
__global__ void TopKCascadeStatsKernel(
    const SortKeyColDev *d_keys, const tqex_expr_inline::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint32_t cur_key_idx, uint16_t v_off,
    uint64_t n, const uint64_t *d_filter_mask, uint64_t *d_blk_min, uint64_t *d_blk_max,
    uint64_t *d_blk_valid, uint64_t *d_blk_active, uint32_t *d_ovf_flag) {
    __shared__ uint64_t s_min[kBlockThreads], s_max[kBlockThreads], s_val[kBlockThreads], s_act[kBlockThreads];
    __shared__ TqexExprProgramDesc s_prog;
    __shared__ tqex_expr::ExprProgramMeta s_meta;
    __shared__ tqex_expr::ExprDeviceCol s_in[tqex_expr_inline::kInlineMaxInputs];
    const auto *eref = (kHasActiveExpr && d_expr_refs != nullptr) ? (d_expr_refs + cur_key_idx) : nullptr;
    if constexpr (kHasActiveExpr) tqex_expr_inline::LoadInlineProgramToShared(*eref, s_prog, s_meta, s_in);

    const uint32_t tid = threadIdx.x;
    const SortKeyColDev col = d_keys[cur_key_idx];
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);
    TopKKeyCursor cur{};
    uint64_t lmin = UINT64_MAX, lmax = 0ULL, lval = 0ULL, lact = 0ULL;
    uint32_t lovf = 0u;
    for (uint64_t slot = row_begin + tid; slot < row_end; slot += kBlockThreads) {
        if (!FilterBitTest(d_filter_mask, slot)) continue;
        bool ovf = false;
        if (num_preds > 0u && !EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, static_cast<uint32_t>(slot), ovf)) {
            if (ovf) lovf = 1u;
            continue;
        }
        ++lact;
        uint64_t k = 0ULL;
        bool more = false;
        const bool valid = EvalActiveKeyDev<kHasActiveExpr>(
            col, eref, &s_prog, &s_meta, s_in, static_cast<uint32_t>(slot), v_off, &cur, k, more, ovf);
        if (ovf) lovf = 1u;
        else if (valid) { if (k < lmin) lmin = k; if (k > lmax) lmax = k; ++lval; }
    }
    s_min[tid] = lmin; s_max[tid] = lmax; s_val[tid] = lval; s_act[tid] = lact;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_val[tid] += s_val[tid + s];
            s_act[tid] += s_act[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_blk_min[blockIdx.x] = s_min[0]; d_blk_max[blockIdx.x] = s_max[0];
        d_blk_valid[blockIdx.x] = s_val[0]; d_blk_active[blockIdx.x] = s_act[0];
    }
    if (lovf != 0u) atomicOr(d_ovf_flag, 1u);
}

template <bool kHasActiveExpr>
__global__ void TopKCascadeRadixHistKernel(
    const SortKeyColDev *d_keys, const tqex_expr_inline::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint32_t cur_key_idx, uint16_t v_off,
    uint64_t n, const uint64_t *d_filter_mask, uint64_t prefix, uint64_t prefix_mask,
    uint32_t shift, uint32_t num_bins, unsigned long long *d_hist) {
    __shared__ uint32_t s_hist[kTopKHistBins];
    __shared__ TqexExprProgramDesc s_prog;
    __shared__ tqex_expr::ExprProgramMeta s_meta;
    __shared__ tqex_expr::ExprDeviceCol s_in[tqex_expr_inline::kInlineMaxInputs];
    const auto *eref = (kHasActiveExpr && d_expr_refs != nullptr) ? (d_expr_refs + cur_key_idx) : nullptr;
    if constexpr (kHasActiveExpr) tqex_expr_inline::LoadInlineProgramToShared(*eref, s_prog, s_meta, s_in);

    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) s_hist[b] = 0u;
    __syncthreads();

    const SortKeyColDev col = d_keys[cur_key_idx];
    const uint64_t bin_mask = static_cast<uint64_t>(num_bins - 1u);
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);
    TopKKeyCursor cur{};
    for (uint64_t slot = row_begin + tid; slot < row_end; slot += kBlockThreads) {
        if (!FilterBitTest(d_filter_mask, slot)) continue;
        bool ovf = false;
        if (num_preds > 0u && !EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, static_cast<uint32_t>(slot), ovf)) continue;
        uint64_t k = 0ULL;
        bool more = false;
        const bool valid = EvalActiveKeyDev<kHasActiveExpr>(
            col, eref, &s_prog, &s_meta, s_in, static_cast<uint32_t>(slot), v_off, &cur, k, more, ovf);
        if (!valid || ovf || (k & prefix_mask) != prefix) continue;
        atomicAdd(&s_hist[static_cast<uint32_t>((k >> shift) & bin_mask)], 1u);
    }
    __syncthreads();
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) {
        if (s_hist[b] != 0u) atomicAdd(&d_hist[b], static_cast<unsigned long long>(s_hist[b]));
    }
}

__global__ void TopKBlockMatchCountsKernel(const SortKeyColDev *d_keys,
                                           const tqex_expr_inline::ExprInlineProgramRef *d_expr_refs,
                                           const CascadeEqPred *d_preds, uint32_t num_preds,
                                           uint64_t range_lo, uint64_t range_hi,
                                           const uint64_t *d_filter_mask, uint64_t *d_blk_counts) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t c0 = 0ULL, c1 = 0ULL;
    ComputeBlockRowChunk((range_hi > range_lo) ? (range_hi - range_lo) : 0ULL, c0, c1);
    uint64_t lcnt = 0ULL;
    for (uint64_t slot = range_lo + c0 + tid; slot < range_lo + c1; slot += kBlockThreads) {
        if (!FilterBitTest(d_filter_mask, slot)) continue;
        bool ovf = false;
        if (EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, static_cast<uint32_t>(slot), ovf) && !ovf) ++lcnt;
    }
    s_sum[tid] = lcnt;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u) d_blk_counts[blockIdx.x] = s_sum[0];
}

__global__ void TopKCollectMatchingRangeKernel(
    const SortKeyColDev *d_keys, const tqex_expr_inline::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint64_t range_lo, uint64_t range_hi,
    const uint64_t *d_filter_mask, uint32_t max_out, uint32_t *d_out, uint32_t *d_written) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base, s_any;
    const uint32_t tid = threadIdx.x;
    uint64_t c0 = 0ULL, c1 = 0ULL;
    ComputeBlockRowChunk((range_hi > range_lo) ? (range_hi - range_lo) : 0ULL, c0, c1);
    bool capped = false;
    for (uint64_t br = range_lo + c0; br < range_lo + c1; br += kBlockThreads) {
        const uint64_t slot = br + tid;
        bool keep = false;
        if (slot < range_lo + c1 && FilterBitTest(d_filter_mask, slot)) {
            bool ovf = false;
            keep = EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, static_cast<uint32_t>(slot), ovf) && !ovf;
        }
        BlockCompactKeep(keep, static_cast<uint32_t>(slot), max_out, d_out, d_written, s_scan, s_base, s_any, capped);
    }
}

// ---------------------------------------------------------------------------
// 5. Host Driver: Single-Pass Sample-Threshold + Multi-Key Tie-Cascading
// ---------------------------------------------------------------------------

enum class TopKFastStatus { kFallback = 0, kCompacted = 1, kEmptyResult = 2, kExprOverflow = 3 };

struct TopKFastResult {
    TopKFastStatus status = TopKFastStatus::kFallback;
    uint32_t *d_cand_rows = nullptr;
    uint64_t cand_cnt = 0ULL;
    uint64_t active_cnt = 0ULL;
    bool has_active_cnt = false;
    size_t lease_used_prefix_bytes = 0u;
};

inline KeyBound PickSampleThresholdBound(const SortKeyColDev &col, const uint64_t *h_keys,
                                         const uint8_t *h_tag, uint32_t sample_n, uint64_t total_n,
                                         uint64_t remaining, uint64_t compact_cap) {
    uint32_t samp_active = 0u, samp_null = 0u;
    std::vector<uint64_t> valid_vals;
    valid_vals.reserve(sample_n);
    for (uint32_t i = 0u; i < sample_n; ++i) {
        if (h_tag[i] == 0u) continue;
        ++samp_active;
        if (h_tag[i] == 1u) ++samp_null;
        else valid_vals.push_back(h_keys[i]);
    }
    const KeyBound kAcceptAll{2u, {}, 0ULL};
    if (samp_active < 64u) return kAcceptAll;
    const double scale = static_cast<double>(total_n) / static_cast<double>(sample_n);
    const double est_active = static_cast<double>(samp_active) * scale;
    if (est_active <= static_cast<double>(compact_cap) * 0.5) return kAcceptAll;

    const uint32_t samp_valid = static_cast<uint32_t>(valid_vals.size());
    const double est_null = static_cast<double>(samp_null) * scale;
    const double est_valid = static_cast<double>(samp_valid) * scale;
    if (col.nulls_last == 0u) {
        if (samp_valid == 0u || est_null >= static_cast<double>(remaining) * 2.0 + 4096.0) return KeyBound{0u, {}, 0ULL};
    } else if (samp_valid == 0u || (est_valid < static_cast<double>(remaining) * 0.9 && samp_null > 0u)) {
        return KeyBound{1u, {}, 0ULL};
    }

    const double base_nulls = (col.nulls_last == 0u) ? est_null : 0.0;
    const double need_valid = std::max<double>(1.0, static_cast<double>(remaining) - base_nulls);
    const double mu = (est_valid > 0.0) ? ((need_valid / est_valid) * static_cast<double>(samp_valid)) : 1.0;
    const double sq = std::sqrt(std::max<double>(mu, 1.0));
    const double want_d = mu * 2.5 + 6.0 * sq + 32.0;
    const double cap_d = std::max<double>(
        mu + 4.0 * sq + 16.0,
        (static_cast<double>(compact_cap) * 0.6 / std::max<double>(est_active, 1.0)) * static_cast<double>(samp_active));
    uint32_t r_idx = static_cast<uint32_t>(std::ceil(std::min<double>(want_d, cap_d)));
    if (r_idx >= samp_valid) r_idx = samp_valid - 1u;
    std::nth_element(valid_vals.begin(), valid_vals.begin() + r_idx, valid_vals.end());
    uint64_t pivot = valid_vals[r_idx];

    uint32_t samp_lt = 0u, samp_eq = 0u;
    uint64_t max_lt = 0ULL;
    for (uint64_t v : valid_vals) {
        if (v < pivot) { if (samp_lt == 0u || v > max_lt) max_lt = v; ++samp_lt; }
        else if (v == pivot) ++samp_eq;
    }
    if (static_cast<double>(samp_eq) * scale > static_cast<double>(compact_cap) * 0.5 &&
        static_cast<double>(samp_lt) >= (mu * 1.5 + 5.0 * sq + 20.0) && samp_lt > 0u) {
        pivot = max_lt;
    }
    return KeyBound{static_cast<uint8_t>((col.nulls_last != 0u) ? 0u : 1u), {}, pivot};
}

inline TopKFastResult TryTopKFastAndCascade(
    const SortKeyColDev *keys_host, uint32_t num_keys,
    const std::vector<PreparedSortExprKey> &expr_keys, const int32_t *key_to_expr_idx,
    uint64_t n, const uint64_t *d_filter_mask, uint64_t offset_m, uint64_t limit_k,
    uint8_t stable_tiebreak, int32_t device_id, tqex_arena_pool::ExecSlotLease &sc_out) {
    TopKFastResult res{};
    const uint64_t target_window = offset_m + limit_k;
    if (target_window == 0ULL || target_window > kTopKMaxTargetK || n <= kTopKMinRows ||
        num_keys == 0u || keys_host[0].dtype == TQEX_TCR_I128) {
        return res;
    }

    const auto &prof = tqex_hw::GetGpuDeviceProfile(device_id);
    size_t free_b = 0u, total_b = 0u;
    if (HipFail(hipMemGetInfo(&free_b, &total_b))) free_b = 512ULL << 20;
    const uint64_t soft_cap = prof.ScratchSoftCapBytes(static_cast<uint64_t>(free_b));
    const uint64_t cap_vram = std::max<uint64_t>(target_window * 2ULL, std::min<uint64_t>(kTopKMaxCompactCap, soft_cap / 64ULL));
    const uint64_t compact_cap = std::min<uint64_t>(n, std::min<uint64_t>(kTopKMaxCompactCap, cap_vram));
    if (compact_cap < target_window) return res;

    const uint32_t sm_grid = std::clamp<uint32_t>(prof.multiprocessor_count * 16u, 128u, 4096u);
    const uint32_t scan_grid = std::min<uint32_t>(GridBlocksFor(n), sm_grid);
    const uint32_t sample_n = static_cast<uint32_t>(std::min<uint64_t>(n, kTopKSampleSize));

    size_t temp_sort_rows = 0u;
    if (HipFail(tqex_tcr_prim::RadixSortKeys(nullptr, temp_sort_rows, static_cast<const uint32_t *>(nullptr),
                                             static_cast<uint32_t *>(nullptr), static_cast<size_t>(compact_cap),
                                             false, nullptr))) return res;
    const size_t temp_sort_alloc = AlignUp(std::max<size_t>(temp_sort_rows, kScratchAlign));
    const size_t expr_bytes = expr_keys.empty() ? 0u
        : (AlignUp(TQEX_SORT_V2_MAX_KEYS * sizeof(tqex_expr_inline::ExprInlineProgramRef)) +
           expr_keys.size() * (AlignUp(sizeof(TqexExprProgramDesc)) + AlignUp(sizeof(tqex_expr::ExprProgramMeta)) +
                               AlignUp(tqex_expr_inline::kInlineMaxInputs * sizeof(tqex_expr::ExprDeviceCol))));
    const size_t need_dev =
        AlignUp(static_cast<size_t>(compact_cap) * sizeof(uint32_t)) * 3u +
        AlignUp(static_cast<size_t>(target_window) * sizeof(uint32_t)) + temp_sort_alloc + expr_bytes +
        AlignUp(TQEX_SORT_V2_MAX_KEYS * sizeof(SortKeyColDev)) +
        AlignUp(kTopKMaxCascadePreds * sizeof(CascadeEqPred)) +
        AlignUp(static_cast<size_t>(sample_n) * sizeof(uint64_t)) +
        AlignUp(static_cast<size_t>(sample_n) * sizeof(uint8_t)) +
        AlignUp(static_cast<size_t>(scan_grid) * sizeof(uint64_t)) * 4u +
        AlignUp(static_cast<size_t>(kTopKHistBins) * sizeof(unsigned long long)) + kScratchAlign * 4u;
    const size_t need_host = std::max<size_t>({
        AlignUp(static_cast<size_t>(sample_n) * sizeof(uint64_t), 64u) + AlignUp(static_cast<size_t>(sample_n) * sizeof(uint8_t), 64u),
        AlignUp(static_cast<size_t>(scan_grid) * sizeof(uint64_t) * 4u, 64u),
        AlignUp(static_cast<size_t>(kTopKHistBins) * sizeof(unsigned long long), 64u)}) + 256u;

    DefaultStreamFence fence;
    sc_out = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc_out || !sc_out.Ensure(need_dev, need_host, device_id)) { sc_out.Release(); return res; }
    hipStream_t stream = sc_out.stream();

    auto run_body = [&]() {
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return;
        guard.dirty = true;

        // Place `d_final_out` at `sc_out.d_base()` so `RunMultiKeySort` reuses `sc_out` with zero copy!
        BumpAlloc ba(sc_out.d_base(), sc_out.d_cap());
        auto *d_final_out = ba.Alloc<uint32_t>(static_cast<size_t>(compact_cap));
        auto *d_strict_rows = ba.Alloc<uint32_t>(static_cast<size_t>(compact_cap));
        auto *d_eq_rows = ba.Alloc<uint32_t>(static_cast<size_t>(compact_cap));
        auto *d_winners = ba.Alloc<uint32_t>(static_cast<size_t>(target_window));
        void *d_temp_sort = ba.AllocBytes(temp_sort_alloc);
        auto *d_keys_desc = ba.Alloc<SortKeyColDev>(TQEX_SORT_V2_MAX_KEYS);
        auto *d_preds = ba.Alloc<CascadeEqPred>(kTopKMaxCascadePreds);
        auto *d_samp_keys = ba.Alloc<uint64_t>(sample_n);
        auto *d_samp_tag = ba.Alloc<uint8_t>(sample_n);
        auto *d_blk_min = ba.Alloc<uint64_t>(scan_grid);
        auto *d_blk_max = ba.Alloc<uint64_t>(scan_grid);
        auto *d_blk_val = ba.Alloc<uint64_t>(scan_grid);
        auto *d_blk_act = ba.Alloc<uint64_t>(scan_grid);
        auto *d_hist = ba.Alloc<unsigned long long>(kTopKHistBins);
        auto *d_counters = ba.Alloc<unsigned long long>(8u);
        auto *d_written = ba.Alloc<uint32_t>(4u);
        if (!d_final_out || !d_strict_rows || !d_eq_rows || !d_winners || !d_temp_sort ||
            !d_keys_desc || !d_preds || !d_samp_keys || !d_samp_tag || !d_blk_min || !d_blk_max ||
            !d_blk_val || !d_blk_act || !d_hist || !d_counters || !d_written) return;

        if (HipFail(hipMemcpyAsync(d_keys_desc, keys_host, num_keys * sizeof(SortKeyColDev), hipMemcpyHostToDevice, stream))) return;

        tqex_expr_inline::ExprInlineProgramRef *d_expr_refs = nullptr;
        if (!expr_keys.empty() && key_to_expr_idx != nullptr) {
            d_expr_refs = ba.Alloc<tqex_expr_inline::ExprInlineProgramRef>(TQEX_SORT_V2_MAX_KEYS);
            if (!d_expr_refs) return;
            tqex_expr_inline::ExprInlineProgramRef h_refs[TQEX_SORT_V2_MAX_KEYS]{};
            for (const auto &pk : expr_keys) {
                auto *d_prog = ba.Alloc<TqexExprProgramDesc>(1u);
                auto *d_meta = ba.Alloc<tqex_expr::ExprProgramMeta>(1u);
                auto *d_in = (pk.num_inputs > 0u) ? ba.Alloc<tqex_expr::ExprDeviceCol>(pk.num_inputs) : nullptr;
                if (!d_prog || !d_meta || (pk.num_inputs > 0u && !d_in)) return;
                if (HipFail(hipMemcpyAsync(d_prog, &pk.prog, sizeof(TqexExprProgramDesc), hipMemcpyHostToDevice, stream)) ||
                    HipFail(hipMemcpyAsync(d_meta, &pk.meta, sizeof(tqex_expr::ExprProgramMeta), hipMemcpyHostToDevice, stream)) ||
                    (pk.num_inputs > 0u && HipFail(hipMemcpyAsync(d_in, pk.inputs, pk.num_inputs * sizeof(tqex_expr::ExprDeviceCol), hipMemcpyHostToDevice, stream)))) {
                    return;
                }
                h_refs[pk.key_idx] = tqex_expr_inline::ExprInlineProgramRef{d_prog, d_meta, d_in, pk.num_inputs, 1u, pk.out_dtype};
            }
            if (HipFail(hipMemcpyAsync(d_expr_refs, h_refs, TQEX_SORT_V2_MAX_KEYS * sizeof(h_refs[0]), hipMemcpyHostToDevice, stream))) return;
        }

        auto d2h_sync = [&](void *dst, const void *src, size_t bytes) -> bool {
            return !HipFail(hipGetLastError()) &&
                   !HipFail(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream)) &&
                   !HipFail(hipStreamSynchronize(stream));
        };

        auto finalize_candidates = [&](const uint32_t *d_tail, uint64_t tail_cnt, uint64_t w_cnt) -> bool {
            const uint64_t total_cands = w_cnt + tail_cnt;
            if (total_cands == 0ULL || total_cands > compact_cap) return false;
            uint32_t *d_asm = (stable_tiebreak != 0u && total_cands > 1ULL) ? d_strict_rows : d_final_out;
            if (!(d_tail == d_asm && w_cnt == 0ULL)) {
                if (d_tail == d_asm) {
                    if (tail_cnt > 0ULL && HipFail(hipMemcpyAsync(d_eq_rows, d_tail, static_cast<size_t>(tail_cnt) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream))) return false;
                    d_tail = d_eq_rows;
                }
                if (w_cnt > 0ULL && HipFail(hipMemcpyAsync(d_asm, d_winners, static_cast<size_t>(w_cnt) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream))) return false;
                if (tail_cnt > 0ULL && HipFail(hipMemcpyAsync(d_asm + w_cnt, d_tail, static_cast<size_t>(tail_cnt) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream))) return false;
            }
            if (stable_tiebreak != 0u && total_cands > 1ULL) {
                size_t exec_sort = temp_sort_alloc;
                if (HipFail(tqex_tcr_prim::RadixSortKeys(d_temp_sort, exec_sort, d_asm, d_final_out, static_cast<size_t>(total_cands), false, stream))) return false;
            }
            res.status = TopKFastStatus::kCompacted;
            res.d_cand_rows = d_final_out;
            res.cand_cnt = total_cands;
            res.lease_used_prefix_bytes = AlignUp(static_cast<size_t>(total_cands) * sizeof(uint32_t));
            guard.dirty = false;
            return true;
        };

        auto finalize_strict_eq = [&](uint64_t s_cnt, uint64_t e_cnt, uint64_t w_cnt) -> bool {
            if (s_cnt == 0ULL) return finalize_candidates(d_eq_rows, e_cnt, w_cnt);
            if (e_cnt > 0ULL && HipFail(hipMemcpyAsync(d_strict_rows + s_cnt, d_eq_rows, static_cast<size_t>(e_cnt) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream))) return false;
            return finalize_candidates(d_strict_rows, s_cnt + e_cnt, w_cnt);
        };

        auto run_threshold_pass = [&](bool is_expr, uint32_t k_idx, uint16_t v_off, uint32_t n_preds,
                                      const KeyBound &b, uint64_t cap, uint32_t *d_eq_ptr,
                                      unsigned long long *h_cnt) -> bool {
            if (HipFail(hipMemsetAsync(d_counters, 0, sizeof(unsigned long long) * 5u, stream)) ||
                HipFail(hipMemsetAsync(d_written, 0, sizeof(uint32_t) * 2u, stream))) return false;
            if (is_expr) {
                TopKSinglePassThresholdKernel<true><<<scan_grid, kBlockThreads, 0, stream>>>(
                    d_keys_desc, d_expr_refs, d_preds, n_preds, k_idx, v_off, n, d_filter_mask, b,
                    static_cast<uint32_t>(cap), d_strict_rows, d_written + 0, d_eq_ptr, d_written + 1, d_counters);
            } else {
                TopKSinglePassThresholdKernel<false><<<scan_grid, kBlockThreads, 0, stream>>>(
                    d_keys_desc, d_expr_refs, d_preds, n_preds, k_idx, v_off, n, d_filter_mask, b,
                    static_cast<uint32_t>(cap), d_strict_rows, d_written + 0, d_eq_ptr, d_written + 1, d_counters);
            }
            return d2h_sync(h_cnt, d_counters, sizeof(unsigned long long) * 5u);
        };

        std::vector<CascadeEqPred> h_preds;
        uint64_t winners_cnt = 0ULL, eff_target = target_window;
        uint32_t cur_key_idx = 0u, cur_v_depth = 0u;
        uint16_t cur_v_off = 0u;

        while (cur_key_idx < num_keys && h_preds.size() < kTopKMaxCascadePreds) {
            const SortKeyColDev &cur_col = keys_host[cur_key_idx];
            if (cur_col.dtype == TQEX_TCR_I128) return;
            const bool is_expr_cur = (key_to_expr_idx != nullptr) && (key_to_expr_idx[cur_key_idx] >= 0);
            const bool is_raw_varchar = !is_expr_cur && (cur_col.dtype == TQEX_TCR_VARCHAR && cur_col.use_exact_lex_dict == 0u);
            const uint64_t remaining = eff_target - winners_cnt;
            if (remaining == 0ULL) { (void)finalize_candidates(nullptr, 0ULL, winners_cnt); return; }

            const uint32_t num_preds = static_cast<uint32_t>(h_preds.size());
            if (num_preds > 0u && HipFail(hipMemcpyAsync(d_preds, h_preds.data(), num_preds * sizeof(CascadeEqPred), hipMemcpyHostToDevice, stream))) return;

            // Step A: Stratified GPU sample -> conservative upper-bound threshold T.
            if (HipFail(hipMemsetAsync(d_written, 0, sizeof(uint32_t) * 4u, stream))) return;
            const uint32_t samp_grid = GridBlocksFor(sample_n);
            if (is_expr_cur) {
                TopKSampleKeyKernel<true><<<samp_grid, kBlockThreads, 0, stream>>>(
                    d_keys_desc, d_expr_refs, d_preds, num_preds, cur_key_idx, cur_v_off, n, d_filter_mask, sample_n, d_samp_keys, d_samp_tag, d_written);
            } else {
                TopKSampleKeyKernel<false><<<samp_grid, kBlockThreads, 0, stream>>>(
                    d_keys_desc, d_expr_refs, d_preds, num_preds, cur_key_idx, cur_v_off, n, d_filter_mask, sample_n, d_samp_keys, d_samp_tag, d_written);
            }
            auto *h_samp_keys = reinterpret_cast<uint64_t *>(sc_out.h_meta());
            auto *h_samp_tag = reinterpret_cast<uint8_t *>(sc_out.h_meta() + AlignUp(static_cast<size_t>(sample_n) * sizeof(uint64_t), 64u));
            auto *h_ovf = reinterpret_cast<uint32_t *>(h_samp_tag + AlignUp(static_cast<size_t>(sample_n) * sizeof(uint8_t), 64u));
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_samp_keys, d_samp_keys, static_cast<size_t>(sample_n) * sizeof(uint64_t), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_samp_tag, d_samp_tag, static_cast<size_t>(sample_n) * sizeof(uint8_t), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_ovf, d_written, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) return;
            if (*h_ovf != 0u) { res.status = TopKFastStatus::kExprOverflow; guard.dirty = false; return; }

            const uint64_t avail_cap = compact_cap - winners_cnt;
            const KeyBound thresh = PickSampleThresholdBound(cur_col, h_samp_keys, h_samp_tag, sample_n, n, remaining, avail_cap);

            // Step B: Single-pass GPU filter + 2-bucket compaction pass over all `n` rows.
            auto *h_cnt = reinterpret_cast<unsigned long long *>(sc_out.h_meta());
            if (!run_threshold_pass(is_expr_cur, cur_key_idx, cur_v_off, num_preds, thresh, avail_cap, d_eq_rows, h_cnt)) return;
            if (h_cnt[4] != 0ULL) { res.status = TopKFastStatus::kExprOverflow; guard.dirty = false; return; }

            const uint64_t active_cnt = static_cast<uint64_t>(h_cnt[0]);
            const uint64_t strict_cnt = static_cast<uint64_t>(h_cnt[1]);
            const uint64_t eq_cnt = static_cast<uint64_t>(h_cnt[2]);
            const bool eq_has_long = (h_cnt[3] != 0ULL);

            if (num_preds == 0u) {
                res.active_cnt = active_cnt;
                res.has_active_cnt = true;
                if (active_cnt == 0ULL || offset_m >= active_cnt || limit_k == 0ULL) {
                    res.status = TopKFastStatus::kEmptyResult;
                    guard.dirty = false;
                    return;
                }
                eff_target = std::min<uint64_t>(target_window, active_cnt);
            }
            const uint64_t need_rem = eff_target - winners_cnt;

            if (strict_cnt >= need_rem && strict_cnt <= avail_cap) {
                (void)finalize_candidates(d_strict_rows, strict_cnt, winners_cnt);
                return;
            }
            if (strict_cnt + eq_cnt >= need_rem && strict_cnt + eq_cnt <= avail_cap) {
                (void)finalize_strict_eq(strict_cnt, eq_cnt, winners_cnt);
                return;
            }

            auto advance_cascade = [&](const KeyBound &pivot_b, uint64_t s_cnt, bool p_eq_long) -> bool {
                if (s_cnt > 0ULL) {
                    if (winners_cnt + s_cnt > target_window ||
                        HipFail(hipMemcpyAsync(d_winners + winners_cnt, d_strict_rows, static_cast<size_t>(s_cnt) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream))) return false;
                    winners_cnt += s_cnt;
                }
                const bool p_null = (cur_col.nulls_last == 0u) ? (pivot_b.tier == 0u) : (pivot_b.tier == 1u);
                CascadeEqPred cp{cur_key_idx, static_cast<uint8_t>(p_null ? 1u : 0u),
                                 static_cast<uint8_t>((!p_null && is_raw_varchar) ? 1u : 0u), cur_v_off, 0u, {},
                                 p_null ? 0ULL : pivot_b.key};
                if (!p_null && is_raw_varchar && p_eq_long) {
                    if (cur_v_depth + 1u >= kTopKMaxVarcharChunks) return false;
                    h_preds.push_back(cp);
                    cur_v_off = static_cast<uint16_t>(cur_v_off + kRadix257Bytes);
                    ++cur_v_depth;
                } else {
                    cp.require_short_end = (!p_null && is_raw_varchar) ? 1u : 0u;
                    h_preds.push_back(cp);
                    ++cur_key_idx;
                    cur_v_off = 0u;
                    cur_v_depth = 0u;
                }
                return true;
            };

            if (strict_cnt < need_rem && strict_cnt + eq_cnt >= need_rem && thresh.tier < 2u) {
                if (!advance_cascade(thresh, strict_cnt, eq_has_long)) return;
                continue;
            }

            // Sample miss fallback: exact radix histogram-select feeding seamlessly into Tie-Cascade.
            if (HipFail(hipMemsetAsync(d_written, 0, sizeof(uint32_t), stream))) return;
            if (is_expr_cur) {
                TopKCascadeStatsKernel<true><<<scan_grid, kBlockThreads, 0, stream>>>(
                    d_keys_desc, d_expr_refs, d_preds, num_preds, cur_key_idx, cur_v_off, n, d_filter_mask,
                    d_blk_min, d_blk_max, d_blk_val, d_blk_act, d_written);
            } else {
                TopKCascadeStatsKernel<false><<<scan_grid, kBlockThreads, 0, stream>>>(
                    d_keys_desc, d_expr_refs, d_preds, num_preds, cur_key_idx, cur_v_off, n, d_filter_mask,
                    d_blk_min, d_blk_max, d_blk_val, d_blk_act, d_written);
            }
            auto *h_min = reinterpret_cast<uint64_t *>(sc_out.h_meta());
            auto *h_max = h_min + scan_grid, *h_val = h_max + scan_grid, *h_act = h_val + scan_grid;
            auto *h_st_ovf = reinterpret_cast<uint32_t *>(h_act + scan_grid);
            const size_t blk_b = static_cast<size_t>(scan_grid) * sizeof(uint64_t);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_min, d_blk_min, blk_b, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_max, d_blk_max, blk_b, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_val, d_blk_val, blk_b, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_act, d_blk_act, blk_b, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_st_ovf, d_written, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) return;
            if (*h_st_ovf != 0u) { res.status = TopKFastStatus::kExprOverflow; guard.dirty = false; return; }

            uint64_t min_key = UINT64_MAX, max_key = 0ULL, valid_cnt = 0ULL, lvl_active = 0ULL;
            for (uint32_t b = 0u; b < scan_grid; ++b) {
                lvl_active += h_act[b];
                if (h_val[b] > 0ULL) {
                    if (h_min[b] < min_key) min_key = h_min[b];
                    if (h_max[b] > max_key) max_key = h_max[b];
                    valid_cnt += h_val[b];
                }
            }
            const uint64_t null_cnt = lvl_active - valid_cnt;
            const uint64_t early_cap = std::min<uint64_t>(avail_cap, std::max<uint64_t>(need_rem * 4ULL, 4096ULL));
            KeyBound exact_bound{2u, {}, 0ULL};
            bool found_tie = false;

            if (lvl_active <= avail_cap) {
                exact_bound = KeyBound{2u, {}, 0ULL};
            } else if (cur_col.nulls_last == 0u && null_cnt >= need_rem) {
                exact_bound = KeyBound{0u, {}, 0ULL};
                found_tie = (null_cnt > avail_cap);
            } else if (cur_col.nulls_last != 0u && valid_cnt < need_rem) {
                exact_bound = KeyBound{1u, {}, 0ULL};
                found_tie = (lvl_active > avail_cap);
            } else {
                const uint64_t base_nulls = (cur_col.nulls_last == 0u) ? null_cnt : 0ULL;
                const uint64_t need_valid = need_rem - base_nulls;
                const uint64_t diff = min_key ^ max_key;
                const uint8_t v_tier = (cur_col.nulls_last != 0u) ? 0u : 1u;
                if (diff == 0ULL) {
                    exact_bound = KeyBound{v_tier, {}, min_key};
                    found_tie = (base_nulls + valid_cnt > avail_cap);
                } else {
                    int bit_hi = 63;
                    while (bit_hi > 0 && ((diff >> bit_hi) & 1ULL) == 0ULL) --bit_hi;
                    uint64_t pmask = (bit_hi == 63) ? 0ULL : (~0ULL << (bit_hi + 1));
                    uint64_t pref = min_key & pmask, lt_cnt = 0ULL, win_cnt = valid_cnt, thi = max_key;
                    auto *h_hist = reinterpret_cast<unsigned long long *>(sc_out.h_meta());
                    while (bit_hi >= 0) {
                        const int bits = (bit_hi + 1 >= kTopKHistBits) ? kTopKHistBits : (bit_hi + 1);
                        const int shift = bit_hi + 1 - bits;
                        const uint32_t nb = 1u << bits;
                        if (HipFail(hipMemsetAsync(d_hist, 0, nb * sizeof(unsigned long long), stream))) return;
                        if (is_expr_cur) {
                            TopKCascadeRadixHistKernel<true><<<scan_grid, kBlockThreads, 0, stream>>>(
                                d_keys_desc, d_expr_refs, d_preds, num_preds, cur_key_idx, cur_v_off, n, d_filter_mask, pref, pmask, static_cast<uint32_t>(shift), nb, d_hist);
                        } else {
                            TopKCascadeRadixHistKernel<false><<<scan_grid, kBlockThreads, 0, stream>>>(
                                d_keys_desc, d_expr_refs, d_preds, num_preds, cur_key_idx, cur_v_off, n, d_filter_mask, pref, pmask, static_cast<uint32_t>(shift), nb, d_hist);
                        }
                        if (!d2h_sync(h_hist, d_hist, nb * sizeof(unsigned long long))) return;
                        uint64_t cum = lt_cnt;
                        uint32_t wb = nb - 1u;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            if (cum + static_cast<uint64_t>(h_hist[b]) >= need_valid) { wb = b; break; }
                            cum += static_cast<uint64_t>(h_hist[b]);
                        }
                        lt_cnt = cum;
                        win_cnt = static_cast<uint64_t>(h_hist[wb]);
                        pref |= (static_cast<uint64_t>(wb) << shift);
                        pmask |= (static_cast<uint64_t>(nb - 1u) << shift);
                        thi = pref | ((shift == 0) ? 0ULL : ((1ULL << shift) - 1ULL));
                        bit_hi = shift - 1;
                        if (base_nulls + lt_cnt + win_cnt <= early_cap) break;
                    }
                    exact_bound = KeyBound{v_tier, {}, thi};
                    found_tie = (base_nulls + lt_cnt + win_cnt > avail_cap) && (bit_hi < 0);
                    if (base_nulls + lt_cnt + win_cnt > avail_cap && !found_tie) return;
                }
            }

            if (!run_threshold_pass(is_expr_cur, cur_key_idx, cur_v_off, num_preds, exact_bound, avail_cap,
                                    found_tie ? nullptr : d_eq_rows, h_cnt)) return;
            if (h_cnt[4] != 0ULL) { res.status = TopKFastStatus::kExprOverflow; guard.dirty = false; return; }
            const uint64_t ex_s = static_cast<uint64_t>(h_cnt[1]), ex_e = static_cast<uint64_t>(h_cnt[2]);
            if (!found_tie) {
                if (ex_s + ex_e < need_rem || ex_s + ex_e > avail_cap) return;
                (void)finalize_strict_eq(ex_s, ex_e, winners_cnt);
                return;
            }
            if (ex_s >= need_rem || ex_s + ex_e < need_rem || !advance_cascade(exact_bound, ex_s, h_cnt[3] != 0ULL)) return;
        }

        // Terminal all-keys-tied: take the first `remaining` matching rows in ascending row-ID order.
        if (cur_key_idx >= num_keys && winners_cnt < eff_target && !h_preds.empty()) {
            const uint64_t need_rem = eff_target - winners_cnt;
            const uint32_t num_preds = static_cast<uint32_t>(h_preds.size());
            if (HipFail(hipMemcpyAsync(d_preds, h_preds.data(), num_preds * sizeof(CascadeEqPred), hipMemcpyHostToDevice, stream))) return;

            auto *h_w = reinterpret_cast<uint32_t *>(sc_out.h_meta());
            auto collect_range = [&](uint64_t lo, uint64_t hi, uint64_t cap, uint32_t *dst, uint32_t &out_n) -> bool {
                if (HipFail(hipMemsetAsync(d_written, 0, sizeof(uint32_t), stream))) return false;
                const uint32_t g = std::min<uint32_t>(GridBlocksFor(hi - lo), scan_grid);
                TopKCollectMatchingRangeKernel<<<g, kBlockThreads, 0, stream>>>(
                    d_keys_desc, d_expr_refs, d_preds, num_preds, lo, hi, d_filter_mask, static_cast<uint32_t>(cap), dst, d_written);
                if (!d2h_sync(h_w, d_written, sizeof(uint32_t))) return false;
                out_n = *h_w;
                return true;
            };

            const uint64_t win0_end = std::min<uint64_t>(n, std::min<uint64_t>(compact_cap, 262144ULL));
            uint32_t found = 0u;
            if (!collect_range(0ULL, win0_end, compact_cap, d_strict_rows, found)) return;
            if (static_cast<uint64_t>(found) < need_rem && win0_end < n) {
                const uint64_t rest = n - win0_end;
                const uint32_t c_grid = std::min<uint32_t>(GridBlocksFor(rest), scan_grid);
                TopKBlockMatchCountsKernel<<<c_grid, kBlockThreads, 0, stream>>>(
                    d_keys_desc, d_expr_refs, d_preds, num_preds, win0_end, n, d_filter_mask, d_blk_act);
                auto *h_bc = reinterpret_cast<uint64_t *>(sc_out.h_meta());
                if (!d2h_sync(h_bc, d_blk_act, static_cast<size_t>(c_grid) * sizeof(uint64_t))) return;
                const uint64_t chunk = (rest + c_grid - 1ULL) / c_grid;
                uint64_t cum = found;
                uint32_t stop_b = c_grid - 1u;
                for (uint32_t b = 0u; b < c_grid; ++b) {
                    cum += h_bc[b];
                    if (cum >= need_rem) { stop_b = b; break; }
                }
                const uint64_t prev_cum = cum - h_bc[stop_b];
                const uint64_t blk_lo = win0_end + static_cast<uint64_t>(stop_b) * chunk;
                const uint64_t blk_hi = std::min<uint64_t>(n, win0_end + static_cast<uint64_t>(stop_b + 1u) * chunk);
                if (cum <= compact_cap) {
                    if (!collect_range(0ULL, blk_hi, compact_cap, d_strict_rows, found)) return;
                } else {
                    found = 0u;
                    if (prev_cum > 0ULL && blk_lo > 0ULL && !collect_range(0ULL, blk_lo, compact_cap, d_strict_rows, found)) return;
                    for (uint64_t pos = blk_lo; static_cast<uint64_t>(found) < need_rem && pos < blk_hi;) {
                        const uint64_t room = compact_cap - static_cast<uint64_t>(found);
                        const uint64_t step_end = std::min<uint64_t>(blk_hi, pos + room);
                        uint32_t add_n = 0u;
                        if (!collect_range(pos, step_end, room, d_strict_rows + found, add_n)) return;
                        found += add_n;
                        pos = step_end;
                    }
                }
            }
            if (static_cast<uint64_t>(found) < need_rem || static_cast<uint64_t>(found) > compact_cap) return;
            const uint32_t *d_src = d_strict_rows;
            if (stable_tiebreak != 0u && found > 1u) {
                size_t exec_sort = temp_sort_alloc;
                if (HipFail(tqex_tcr_prim::RadixSortKeys(d_temp_sort, exec_sort, d_strict_rows, d_eq_rows, static_cast<size_t>(found), false, stream))) return;
                d_src = d_eq_rows;
            }
            (void)finalize_candidates(d_src, need_rem, winners_cnt);
        }
    };
    run_body();
    if (res.status != TopKFastStatus::kCompacted) sc_out.Release();
    return res;
}

} // namespace
} // namespace tqex_sort_v2
