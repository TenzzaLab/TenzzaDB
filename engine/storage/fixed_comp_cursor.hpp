// SPDX-License-Identifier: Apache-2.0
// Zero-decompress FixedComp SegmentCursor shared across runtime, storage, expr, and ops.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "common/port/gpu_qualifiers.hpp"
#include "common/storage_views/fixed_comp_codec.hpp"
#include "storage/column_store_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace tenzza::storage::internal {

// Lightweight device descriptor for direct zero-decompress FixedComp reads.
struct FixedCompCursorView {
    const FixedCompSegDesc *d_segs = nullptr;
    const uint8_t *d_payload = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    const uint32_t *d_rle_prefix = nullptr;
    uint64_t total_rows = 0ULL;
    uint32_t num_segs = 0u;
    uint8_t src_width = 8u;
    uint8_t is_signed = 1u;
    uint8_t has_null = 0u;
    uint8_t _pad = 0u;
};

using FixedCompBpGroupHeader = tenzza::common::storage_views::fixed_comp::BpGroupHeader;

// Per-thread stateful cursor caching segment, RLE run, and BP group header for O(1)
// amortized sequential or clustered random access without materializing a flat copy.
struct FixedCompSegmentCursor {
    uint32_t seg_idx = 0xFFFFFFFFu;
    uint64_t seg_row_start = 0ULL;
    uint64_t seg_row_end = 0ULL;
    uint32_t rle_run = 0xFFFFFFFFu;
    uint32_t rle_start = 0u;
    uint32_t rle_end = 0u;
    uint32_t bp_group = 0xFFFFFFFFu;
    FixedCompBpGroupHeader bp_hdr{};

    TENZZA_HD TENZZA_FORCEINLINE void Reset() {
        seg_idx = 0xFFFFFFFFu;
        seg_row_start = 0ULL;
        seg_row_end = 0ULL;
        rle_run = 0xFFFFFFFFu;
        rle_start = 0u;
        rle_end = 0u;
        bp_group = 0xFFFFFFFFu;
        bp_hdr = FixedCompBpGroupHeader{};
    }
};

namespace cursor_detail {

inline constexpr uint32_t kCursorBpGroupSize =
    tenzza::common::storage_views::fixed_comp::kBpGroupSize;

TENZZA_HD TENZZA_FORCEINLINE uint64_t ReadRawWidth(const uint8_t *p, uint8_t width) {
    return tenzza::common::storage_views::fixed_comp::ReadUnalignedRawU(p, width);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t MaskWidthBits(uint64_t raw, uint8_t width) {
    if (width == 1u) return raw & 0xFFULL;
    if (width == 2u) return raw & 0xFFFFULL;
    if (width == 4u) return raw & 0xFFFFFFFFULL;
    return raw;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t FindSegmentBinary(const FixedCompSegDesc *d_segs,
                                                        uint32_t num_segs, uint64_t row) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_segs[mid].row_start <= row) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t FindRleRunBinary(const uint32_t *prefix,
                                                       uint32_t entry_count, uint32_t local_row) {
    uint32_t lo = 1u;
    uint32_t hi = entry_count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (prefix[mid] <= local_row) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo > 0u) ? (lo - 1u) : 0u;
}

TENZZA_HD TENZZA_FORCEINLINE FixedCompBpGroupHeader DecodeBpGroupHeader(
    const uint8_t *seg_base, const FixedCompSegDesc &seg, uint32_t g) {
    return tenzza::common::storage_views::fixed_comp::DecodeBpGroupHeader(seg_base, seg, g);
}

TENZZA_HD TENZZA_FORCEINLINE uint64_t ExtractBpU64(const uint8_t *packed, uint32_t gi,
                                                   uint32_t bw) {
    return tenzza::common::storage_views::fixed_comp::ExtractBpU64FromBytes(
        packed, gi >> 5u, gi & 31u, bw);
}

} // namespace cursor_detail

// Reads raw width-masked bits for `row` directly from compressed FixedComp segments.
// Returns true iff row is valid (non-NULL); returns false on NULL or out-of-range row.
TENZZA_HD TENZZA_FORCEINLINE bool ReadFixedCompRawWithCursor(
    const FixedCompCursorView &fc, uint64_t row, FixedCompSegmentCursor *cur, uint64_t &raw_out,
    uint8_t *seg_width_out = nullptr) {
    raw_out = 0ULL;
    if (fc.num_segs == 0u || fc.d_segs == nullptr || row >= fc.total_rows) return false;
    uint32_t sidx = 0u;
    if (cur != nullptr && cur->seg_idx != 0xFFFFFFFFu && row >= cur->seg_row_start &&
        row < cur->seg_row_end) {
        sidx = cur->seg_idx;
    } else {
        sidx = cursor_detail::FindSegmentBinary(fc.d_segs, fc.num_segs, row);
        if (cur != nullptr) {
            const auto &s = fc.d_segs[sidx];
            cur->seg_idx = sidx;
            cur->seg_row_start = s.row_start;
            cur->seg_row_end = s.row_start + static_cast<uint64_t>(s.row_count);
            cur->rle_run = 0xFFFFFFFFu;
            cur->bp_group = 0xFFFFFFFFu;
        }
    }
    const auto &seg = fc.d_segs[sidx];
    if (seg_width_out != nullptr) *seg_width_out = seg.src_width;
    if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL) return false;
    const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
    if (!tenzza::common::storage_views::fixed_comp::SegRowValid(seg, fc.d_valid_bits, lr)) {
        return false;
    }
    const uint8_t w = seg.src_width;
    if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
        raw_out = cursor_detail::MaskWidthBits(static_cast<uint64_t>(seg.const_val), w);
        return true;
    }
    const uint8_t *seg_base = fc.d_payload + seg.payload_off;
    if (seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
        raw_out = cursor_detail::ReadRawWidth(seg_base + static_cast<size_t>(lr) * w, w);
        return true;
    }
    if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
        const uint32_t *pfx = fc.d_rle_prefix + seg.rle_prefix_off;
        uint32_t run = 0u;
        if (cur != nullptr && cur->rle_run != 0xFFFFFFFFu && lr >= cur->rle_start &&
            lr < cur->rle_end) {
            run = cur->rle_run;
        } else {
            run = cursor_detail::FindRleRunBinary(pfx, seg.entry_count, lr);
            if (cur != nullptr) {
                cur->rle_run = run;
                cur->rle_start = pfx[run];
                cur->rle_end = pfx[run + 1u];
            }
        }
        raw_out = cursor_detail::ReadRawWidth(seg_base + 8u + static_cast<size_t>(run) * w, w);
        return true;
    }
    if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
        const uint32_t g = lr / cursor_detail::kCursorBpGroupSize;
        const uint32_t gi = lr - g * cursor_detail::kCursorBpGroupSize;
        FixedCompBpGroupHeader h{};
        if (cur != nullptr && cur->bp_group == g) {
            h = cur->bp_hdr;
        } else {
            h = cursor_detail::DecodeBpGroupHeader(seg_base, seg, g);
            if (cur != nullptr) {
                cur->bp_group = g;
                cur->bp_hdr = h;
            }
        }
        if (h.mode == TENZZA_BP_CONSTANT) {
            raw_out = cursor_detail::MaskWidthBits(h.const_raw, w);
            return true;
        }
        if (h.mode == TENZZA_BP_CONSTANT_DELTA) {
            raw_out = cursor_detail::MaskWidthBits(
                h.frame_raw + static_cast<uint64_t>(gi) * h.const_raw, w);
            return true;
        }
        if (h.mode == TENZZA_BP_FOR) {
            const uint64_t off_v =
                cursor_detail::ExtractBpU64(seg_base + h.payload_off, gi, h.bit_width);
            raw_out = cursor_detail::MaskWidthBits(h.frame_raw + off_v, w);
            return true;
        }
        if (h.mode == TENZZA_BP_DELTA_FOR) {
            // Exact prefix accumulation within the 2048-element BP group (rare fallback).
            const uint8_t *packed = seg_base + h.payload_off;
            uint64_t acc = h.frame_raw;
            for (uint32_t k = 0u; k <= gi; ++k) {
                acc += h.delta_raw + cursor_detail::ExtractBpU64(packed, k, h.bit_width);
            }
            raw_out = cursor_detail::MaskWidthBits(acc, w);
            return true;
        }
        raw_out = cursor_detail::ReadRawWidth(
            seg_base + h.payload_off + static_cast<size_t>(gi) * w, w);
        return true;
    }
    return false;
}

// Reads a sign- or zero-extended 64-bit integer value using FixedCompSegmentCursor.
TENZZA_HD TENZZA_FORCEINLINE bool ReadFixedCompI64WithCursor(
    const FixedCompCursorView &fc, uint64_t row, FixedCompSegmentCursor *cur, int64_t &val_out) {
    uint64_t raw = 0ULL;
    uint8_t sw = fc.src_width;
    if (!ReadFixedCompRawWithCursor(fc, row, cur, raw, &sw)) {
        val_out = 0LL;
        return false;
    }
    val_out = tenzza::common::storage_views::fixed_comp::ExtendFixedRaw(raw, sw, fc.is_signed);
    return true;
}

// Host helper: validates that a resident GpuFixedCompCol can be accessed via FixedCompCursorView.
inline bool TryBuildFixedCompCursorView(const std::shared_ptr<GpuFixedCompCol> &fc,
                                        FixedCompCursorView &view_out,
                                        bool allow_delta_for = true) {
    view_out = FixedCompCursorView{};
    if (!fc || fc->total_rows == 0ULL || fc->num_segs == 0u || !fc->d_segs) return false;
    if (fc->src_width != 1u && fc->src_width != 2u && fc->src_width != 4u && fc->src_width != 8u) {
        return false;
    }
    if (!allow_delta_for && fc->has_delta_for) return false;
    for (const auto &seg : fc->h_segs) {
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            continue;
        }
        if (seg.valid_kind == TENZZA_VALID_BITMASK && !fc->d_valid_bits) return false;
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) continue;
        if (seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
            if (!fc->d_payload) return false;
        } else if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
            if (!fc->d_payload || !fc->d_rle_prefix) return false;
        } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
            if (!fc->d_payload) return false;
            if (fc->bp_supported_checked && !fc->bp_supported) return false;
        } else {
            return false;
        }
    }
    view_out.d_segs = fc->d_segs;
    view_out.d_payload = fc->d_payload;
    view_out.d_valid_bits = fc->d_valid_bits;
    view_out.d_rle_prefix = fc->d_rle_prefix;
    view_out.total_rows = fc->total_rows;
    view_out.num_segs = fc->num_segs;
    view_out.src_width = fc->src_width;
    view_out.is_signed = fc->is_signed ? 1u : 0u;
    view_out.has_null = fc->has_null ? 1u : 0u;
    return true;
}

} // namespace tenzza::storage::internal
