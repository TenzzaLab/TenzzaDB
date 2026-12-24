// SPDX-License-Identifier: Apache-2.0
// Canonical host/device predicates, host eligibility analyzer, bounded FSST decoder,
// and zero-overhead POD segment view for TENZZA_COL_VARCHAR_NATIVE_COMP dictionary segments.
// Zero dependency on engine/string/, engine/expr/, or engine/ops/; portable NVIDIA CUDA
// and AMD ROCm HIP (wave32/wave64 safe, C++20/C++23 -Werror clean).
#pragma once

#include "tenzza_storage_api.h"
#include "runtime/gpu_compat.hpp"
#include "storage/block_fsst_sym_cache.hpp"
#include "storage/column_store_internal.hpp"
#include "tilelang/tl_runtime.hpp"

#include <cstdint>

namespace tenzza::storage {

using VNativeSegDesc = internal::VarcharNativeSegDesc;

// 1. Host & Device VarcharNative Segment Encoding Predicates
__host__ __device__ __forceinline__ bool IsValidSegKind(int32_t enc) { return enc >= TENZZA_VNATIVE_SEG_LOCAL_DICT && enc <= TENZZA_VNATIVE_SEG_DICT_FSST; }
__host__ __device__ __forceinline__ bool IsValidSegKind(const VNativeSegDesc &s) { return IsValidSegKind(s.encoding); }
__host__ __device__ __forceinline__ bool IsLocalDictSeg(int32_t enc) { return enc == TENZZA_VNATIVE_SEG_LOCAL_DICT; }
__host__ __device__ __forceinline__ bool IsLocalDictSeg(const VNativeSegDesc &s) { return IsLocalDictSeg(s.encoding); }
__host__ __device__ __forceinline__ bool IsDictFsstSeg(int32_t enc) { return enc == TENZZA_VNATIVE_SEG_DICT_FSST; }
__host__ __device__ __forceinline__ bool IsDictFsstSeg(const VNativeSegDesc &s) { return IsDictFsstSeg(s.encoding); }
__host__ __device__ __forceinline__ bool IsDictSeg(int32_t enc) { return enc == TENZZA_VNATIVE_SEG_LOCAL_DICT || enc == TENZZA_VNATIVE_SEG_DICT_FSST; }
__host__ __device__ __forceinline__ bool IsDictSeg(const VNativeSegDesc &s) { return IsDictSeg(s.encoding); }
__host__ __device__ __forceinline__ bool IsFsstFlatSeg(int32_t enc) { return enc == TENZZA_VNATIVE_SEG_FSST; }
__host__ __device__ __forceinline__ bool IsFsstFlatSeg(const VNativeSegDesc &s) { return IsFsstFlatSeg(s.encoding); }
__host__ __device__ __forceinline__ bool IsFsstEncodedSeg(int32_t enc) { return enc == TENZZA_VNATIVE_SEG_FSST || enc == TENZZA_VNATIVE_SEG_DICT_FSST; }
__host__ __device__ __forceinline__ bool IsFsstEncodedSeg(const VNativeSegDesc &s) { return IsFsstEncodedSeg(s.encoding); }
__host__ __device__ __forceinline__ bool IsUncompInblockSeg(int32_t enc) { return enc == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK; }
__host__ __device__ __forceinline__ bool IsUncompInblockSeg(const VNativeSegDesc &s) { return IsUncompInblockSeg(s.encoding); }
__host__ __device__ __forceinline__ bool IsFallbackFlatSeg(int32_t enc) { return enc == TENZZA_VNATIVE_SEG_FALLBACK_FLAT; }
__host__ __device__ __forceinline__ bool IsFallbackFlatSeg(const VNativeSegDesc &s) { return IsFallbackFlatSeg(s.encoding); }
__host__ __device__ __forceinline__ bool IsFlatSeg(int32_t enc) { return enc == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK || enc == TENZZA_VNATIVE_SEG_FALLBACK_FLAT; }
__host__ __device__ __forceinline__ bool IsFlatSeg(const VNativeSegDesc &s) { return IsFlatSeg(s.encoding); }

__host__ __device__ __forceinline__ bool HasFsstSymtable(const VNativeSegDesc &s) {
    return IsFsstEncodedSeg(s) && s.has_symtable != 0u && s.fsst_seg_id != 0xFFFFFFFFu;
}
__host__ __device__ __forceinline__ bool HasFsstSymtable(const VNativeSegDesc &s, const uint64_t *d_syms, const uint8_t *d_slens) {
    return HasFsstSymtable(s) && d_syms != nullptr && d_slens != nullptr;
}
__host__ __device__ __forceinline__ bool HasDictFsstSymtable(const VNativeSegDesc &s) {
    return IsDictFsstSeg(s) && s.has_symtable != 0u && s.fsst_seg_id != 0xFFFFFFFFu;
}
__host__ __device__ __forceinline__ bool HasDictFsstSymtable(const VNativeSegDesc &s, const uint64_t *d_syms, const uint8_t *d_slens) {
    return HasDictFsstSymtable(s) && d_syms != nullptr && d_slens != nullptr;
}
__host__ __device__ __forceinline__ bool HasDictFsstSlenTable(const VNativeSegDesc &s, const uint8_t *d_slens) {
    return HasDictFsstSymtable(s) && d_slens != nullptr;
}
// Variant 1: permits empty-only (has_symtable == 0) DICT_FSST segments alongside LOCAL_DICT.
__host__ __device__ __forceinline__ bool IsDecodableDictSeg(
    const VNativeSegDesc &s, const uint64_t *d_syms, const uint8_t *d_slens, bool allow_df = true) {
    return IsLocalDictSeg(s) || (allow_df && IsDictFsstSeg(s) && (s.has_symtable == 0u || HasDictFsstSymtable(s, d_syms, d_slens)));
}
// Variant 2: requires a valid non-empty FSST symbol table on every DICT_FSST segment.
__host__ __device__ __forceinline__ bool IsStrictDictSeg(
    const VNativeSegDesc &s, const uint64_t *d_syms, const uint8_t *d_slens, bool allow_df = true) {
    return IsLocalDictSeg(s) || (allow_df && HasDictFsstSymtable(s, d_syms, d_slens));
}

__host__ __device__ __forceinline__ bool IsSingleSegDictFsst(uint32_t num_segs, const VNativeSegDesc &s) { return num_segs == 1u && IsDictFsstSeg(s); }
inline bool IsSingleSegDictFsst(const internal::GpuVarcharNativeCompCol &col) { return col.num_segs == 1u && col.h_segs.size() >= 1u && IsDictFsstSeg(col.h_segs[0]); }
inline bool IsSingleSegDictFsst(const internal::GpuVarcharNativeCompCol *vn) { return vn != nullptr && IsSingleSegDictFsst(*vn); }
__device__ __forceinline__ bool IsSingleSegDictFsst(const internal::VNativeColView &vn) { return vn.num_segs == 1u && vn.d_segs != nullptr && IsDictFsstSeg(vn.d_segs[0]); }

// 2. Host Dictionary Eligibility & Mixed-Column Segment Summary
struct VNativeDictEligibility {
    bool eligible = false;
    bool all_segs_dict = true;
    bool has_any_local_dict = false;
    bool has_plain_local_dict = false;
    bool has_any_dict_fsst = false;
    bool is_single_seg_dict_fsst = false;
    bool weights_dense = true;
    bool has_all_null_local_dict = false;
    bool dict_fsst_lut_ok = false;
    uint32_t dict_seg_count = 0u;
    uint64_t total_dict_entries = 0ULL;
    uint64_t non_dict_rows = 0ULL;
    uint64_t extra_all_null_rows = 0ULL;
    uint64_t plain_local_dict_bytes = 0ULL;
};

inline VNativeDictEligibility CheckVNativeDictEligibility(
    const internal::GpuVarcharNativeCompCol &col, bool allow_dict_fsst = true) {
    VNativeDictEligibility out{};
    if (col.h_segs.size() < col.num_segs) {
        out.all_segs_dict = false;
        out.weights_dense = false;
        return out;
    }
    out.is_single_seg_dict_fsst = IsSingleSegDictFsst(col);
    bool segs_ok = true;
    bool dict_fsst_ok = (col.total_local_entries > 0ULL);
    uint64_t expected_w_off = 0ULL;
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (IsDictSeg(seg)) {
            out.has_any_local_dict = true;
            ++out.dict_seg_count;
            const uint64_t nent = static_cast<uint64_t>(seg.num_entries);
            out.total_dict_entries += nent;
            const bool bounds_ok =
                (nent <= col.total_local_entries) && (seg.weights_off <= col.total_local_entries - nent);
            if (!bounds_ok) segs_ok = false;
            if (IsLocalDictSeg(seg)) {
                out.has_plain_local_dict = true;
                if (seg.num_entries > 1u) out.plain_local_dict_bytes += static_cast<uint64_t>(seg.bytes_len);
            } else {
                out.has_any_dict_fsst = true;
                const bool sym_ok =
                    allow_dict_fsst && HasDictFsstSymtable(seg, col.d_fsst_syms, col.d_fsst_slens);
                if (!sym_ok) segs_ok = false;
                if (!sym_ok || !bounds_ok) dict_fsst_ok = false;
            }
            if (seg.valid_kind == TENZZA_VALID_ALL_NULL) out.has_all_null_local_dict = true;
            if (seg.weights_off != expected_w_off) out.weights_dense = false;
            expected_w_off = seg.weights_off + nent;
        } else {
            out.all_segs_dict = false;
            out.non_dict_rows += static_cast<uint64_t>(seg.row_count);
            if (seg.valid_kind == TENZZA_VALID_ALL_NULL) out.extra_all_null_rows += static_cast<uint64_t>(seg.row_count);
            else segs_ok = false;
        }
    }
    if (expected_w_off != col.total_local_entries) out.weights_dense = false;
    out.dict_fsst_lut_ok = dict_fsst_ok;
    out.eligible = segs_ok && !(out.has_any_local_dict && col.total_local_entries > 0ULL && !col.d_local_weights);
    return out;
}

// 3. Overflow-Safe Bounded FSST Decompressor & Zero-Overhead POD Segment View
__host__ __device__ __forceinline__ bool FsstDecompressBounded(
    const uint8_t *cptr, uint32_t clen, const uint64_t *sym, const uint8_t *slen,
    uint8_t *dst, uint32_t cap, uint32_t &out_len) {
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cptr[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (out >= cap) return false;
                dst[out++] = cptr[i + 1u];
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (L > cap || out > cap - L) return false;
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L; ++k) {
                dst[out + k] = static_cast<uint8_t>(w & 0xFFu);
                w >>= 8u;
            }
            out += L;
            i += 1u;
        }
    }
    out_len = out;
    return true;
}

struct VNativeDictSegView {
    const uint8_t *packed;
    const uint32_t *idx_buf;
    const uint8_t *seg_bytes;
    const uint32_t *weights;
    const uint64_t *valid_words;
    const uint64_t *fsst_syms;
    const uint8_t *fsst_slens;
    uint32_t num_entries, empty_code, bytes_len, fsst_seg_id;
    uint8_t bit_width, valid_kind, is_dict_fsst, _pad;

    __host__ __device__ __forceinline__ static VNativeDictSegView FromSeg(
        const VNativeSegDesc &seg, const uint8_t *d_packed, const uint32_t *d_idx,
        const uint8_t *d_bytes, const uint32_t *d_local_weights = nullptr,
        const uint64_t *d_valid_bits = nullptr, const uint64_t *d_fsst_syms = nullptr,
        const uint8_t *d_fsst_slens = nullptr) {
        VNativeDictSegView v{};
        v.packed = d_packed ? (d_packed + seg.packed_off) : nullptr;
        v.idx_buf = d_idx ? (d_idx + seg.idx_off) : nullptr;
        v.seg_bytes = d_bytes ? (d_bytes + seg.bytes_off) : nullptr;
        v.weights = d_local_weights ? (d_local_weights + seg.weights_off) : nullptr;
        v.valid_words = (seg.valid_kind == TENZZA_VALID_BITMASK && d_valid_bits)
                            ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
        const bool has_df = HasDictFsstSymtable(seg);
        const uint64_t fbase = has_df ? (static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL) : 0ULL;
        v.fsst_syms = (has_df && d_fsst_syms) ? (d_fsst_syms + fbase) : nullptr;
        v.fsst_slens = (has_df && d_fsst_slens) ? (d_fsst_slens + fbase) : nullptr;
        v.num_entries = seg.num_entries;
        v.empty_code = seg.empty_code;
        v.bytes_len = (v.idx_buf && v.seg_bytes) ? seg.bytes_len : 0u;
        v.fsst_seg_id = seg.fsst_seg_id;
        v.bit_width = seg.bit_width;
        v.valid_kind = seg.valid_kind;
        v.is_dict_fsst = has_df ? 1u : 0u;
        v._pad = 0u;
        return v;
    }
    __host__ __device__ __forceinline__ static VNativeDictSegView FromColView(
        const internal::VNativeColView &col, const VNativeSegDesc &seg,
        const uint32_t *d_local_weights = nullptr) {
        return FromSeg(seg, col.d_packed, col.d_idx, col.d_bytes, d_local_weights,
                       col.d_valid_bits, col.d_fsst_syms, col.d_fsst_slens);
    }
    __host__ __device__ __forceinline__ static tenzza::tl::VarcharNativeRowSpan ReadEntryFromBuffers(
        uint32_t code, uint32_t num_entries, uint32_t empty_code, uint32_t bytes_len,
        const uint32_t *idx_buf, const uint8_t *seg_bytes, bool is_dict_fsst = false,
        uint8_t valid_kind = TENZZA_VALID_ALL_VALID) {
        tenzza::tl::VarcharNativeRowSpan out{};
        if (valid_kind == TENZZA_VALID_ALL_NULL || code == 0u || code >= num_entries) { out.is_null = 1u; return out; }
        if (code == empty_code) return out;
        if (!idx_buf) { out.is_null = 1u; return out; }
        const uint32_t end_off = idx_buf[code], prev_off = idx_buf[code - 1u];
        const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
        out.len = len;
        if (len > 0u && seg_bytes != nullptr && end_off <= bytes_len) {
            out.ptr = seg_bytes + (bytes_len - end_off);
            out.is_fsst = is_dict_fsst ? 1u : 0u;
        }
        return out;
    }

    __device__ __forceinline__ uint32_t ReadCodeUnchecked(uint32_t row_in_seg) const {
        if (bit_width == 8u) return static_cast<uint32_t>(packed[row_in_seg]);
        if (bit_width == 16u) {
            uint16_t u = 0u;
            __builtin_memcpy(&u, packed + (static_cast<uint64_t>(row_in_seg) << 1u), 2u);
            return static_cast<uint32_t>(u);
        }
        return tenzza::tl::UnpackBitpackedU32(packed, row_in_seg, bit_width);
    }
    __device__ __forceinline__ uint32_t ReadCode(uint32_t row_in_seg) const {
        if (!packed || !tenzza::tl::ValidityBitIsValid(valid_kind, valid_words, row_in_seg)) return 0u;
        const uint32_t c = ReadCodeUnchecked(row_in_seg);
        return (c < num_entries) ? c : 0u;
    }
    __device__ __forceinline__ bool ReadCode(uint32_t row_in_seg, uint32_t &code_out) const {
        const uint32_t c = ReadCode(row_in_seg);
        code_out = c;
        return c != 0u;
    }

    __host__ __device__ __forceinline__ bool IsNullCode(uint32_t code) const { return valid_kind == TENZZA_VALID_ALL_NULL || code == 0u || code >= num_entries; }
    __host__ __device__ __forceinline__ bool IsEmptyCode(uint32_t code) const { return empty_code != 0xFFFFFFFFu && code == empty_code; }
    __host__ __device__ __forceinline__ bool HasWeights() const { return weights != nullptr; }
    __host__ __device__ __forceinline__ uint32_t Weight(uint32_t code) const { return (weights && code < num_entries) ? weights[code] : 0u; }
    __host__ __device__ __forceinline__ bool IsUnreferenced(uint32_t code) const { return weights != nullptr && (code >= num_entries || weights[code] == 0u); }
    __host__ __device__ __forceinline__ bool IsFsst() const { return is_dict_fsst != 0u; }
    __host__ __device__ __forceinline__ bool HasGlobalFsstTables() const { return is_dict_fsst != 0u && fsst_syms != nullptr && fsst_slens != nullptr; }
    __host__ __device__ __forceinline__ bool HasGlobalFsstSlens() const { return is_dict_fsst != 0u && fsst_slens != nullptr; }
    __host__ __device__ __forceinline__ const uint64_t *FsstSyms(const BlockFsstSymCache *c = nullptr) const { return c ? c->sym : fsst_syms; }
    __host__ __device__ __forceinline__ const uint8_t *FsstSlens(const BlockFsstSymCache *c = nullptr) const { return c ? c->slen : fsst_slens; }
    __host__ __device__ __forceinline__ tenzza::tl::VarcharNativeRowSpan ReadEntryRaw(uint32_t code) const {
        return ReadEntryFromBuffers(code, num_entries, empty_code, bytes_len, idx_buf, seg_bytes, is_dict_fsst != 0u, valid_kind);
    }

    template <uint32_t kStackBytes>
    __host__ __device__ __forceinline__ bool DecodeEntry(
        uint32_t code, uint8_t *stack_buf, const uint8_t *&ptr_out, uint32_t &len_out,
        bool &overflow_out, const BlockFsstSymCache *cache = nullptr) const {
        static_assert(kStackBytes > 0u, "DecodeEntry requires non-zero stack capacity");
        ptr_out = nullptr; len_out = 0u; overflow_out = false;
        const auto sp = ReadEntryRaw(code);
        if (sp.is_null != 0u) return false;
        if (sp.is_fsst == 0u || sp.len == 0u || sp.ptr == nullptr) { ptr_out = sp.ptr; len_out = sp.len; return true; }
        const uint64_t *sym = FsstSyms(cache);
        const uint8_t *slen = FsstSlens(cache);
        uint32_t dl = 0u;
        if (sym && slen && FsstDecompressBounded(sp.ptr, sp.len, sym, slen, stack_buf, kStackBytes, dl)) {
            ptr_out = stack_buf; len_out = dl; return true;
        }
        ptr_out = sp.ptr; len_out = sp.len; overflow_out = true; return true;
    }
};

} // namespace tenzza::storage
