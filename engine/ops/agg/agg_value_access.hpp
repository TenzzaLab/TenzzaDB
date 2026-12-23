// SPDX-License-Identifier: Apache-2.0
// Portable math, bitmask, VARCHAR prefix/hash/compare, numeric loads, and total-order encoding.
#pragma once

#include "ops/agg/agg_descriptors.hpp"

namespace tenzza::agg {

// ---------------------------------------------------------------------------
// Portable Math, Bitmask, Hash, & DuckDB 1.3.0 Value Accessors
// ---------------------------------------------------------------------------

__host__ __device__ inline bool RowIsValid(const uint64_t *valid_bits, uint64_t row) {
    if (!valid_bits) return true;
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

__host__ __device__ inline int64_t ReadNarrowedSignedI64(const void *data, uint8_t width,
                                                         uint64_t row) {
    if (width == 1u) return static_cast<int64_t>(static_cast<const int8_t *>(data)[row]);
    if (width == 2u) return static_cast<int64_t>(static_cast<const int16_t *>(data)[row]);
    if (width == 4u) return static_cast<int64_t>(static_cast<const int32_t *>(data)[row]);
    return static_cast<const int64_t *>(data)[row];
}

template <typename T>
__host__ __device__ inline T ReadFixedTyped(const GaggDeviceCol &col, uint64_t row) {
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> ||
                  std::is_same_v<T, TenzzaI128>) {
        return static_cast<const T *>(col.data)[row];
    } else {
        if (col.fixed_width != 0u) {
            return static_cast<T>(ReadNarrowedSignedI64(col.data, col.fixed_width, row));
        }
        return static_cast<const T *>(col.data)[row];
    }
}

__host__ __device__ inline bool RemapFlexStrRow(
    const tenzza::storage::internal::FlexStrColDev &fc, uint64_t &row) {
    if (fc.d_row_ids == nullptr) return true;
    const int32_t mapped = fc.d_row_ids[row];
    if (mapped < 0) return false;
    row = static_cast<uint64_t>(mapped);
    return true;
}

__host__ __device__ inline uint32_t NormFlexDictCode(
    const tenzza::storage::internal::FlexStrColDev &fc, uint64_t row) {
    if (!RemapFlexStrRow(fc, row)) return 0xFFFFFFFFu;
    const uint32_t c = fc.d_dict_codes[row];
    return (c == 0xFFFFFFFFu || c <= fc.dict_num_unique) ? c : 0u;
}

__host__ __device__ inline uint32_t NormGaggDictCode(const GaggFlexVarcharRef &fref, uint64_t row) {
    if (fref.is_transient_dict != 0u) {
        if (fref.d_row_valid_bits != nullptr && !RowIsValid(fref.d_row_valid_bits, row)) {
            return 0xFFFFFFFFu;
        }
        if (!RemapFlexStrRow(fref.flex, row)) return 0xFFFFFFFFu;
        if (fref.flex.d_dict_codes == nullptr) return 0xFFFFFFFFu;
        const uint32_t c = fref.flex.d_dict_codes[row];
        if (c == 0xFFFFFFFFu || c >= fref.flex.dict_num_unique) return 0xFFFFFFFFu;
        if (fref.d_dict_valid_bits != nullptr && !RowIsValid(fref.d_dict_valid_bits, c)) {
            return 0xFFFFFFFFu;
        }
        return c;
    }
    return NormFlexDictCode(fref.flex, row);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ inline tenzza::tl::VarcharNativeRowSpan ReadGaggFlexStrRowDev(
    const GaggFlexVarcharRef &fref, uint64_t row, const uint64_t *&sym_out,
    const uint8_t *&slen_out) {
    if (fref.is_transient_dict != 0u) {
        sym_out = nullptr;
        slen_out = nullptr;
        tenzza::tl::VarcharNativeRowSpan out{};
        const uint32_t c = NormGaggDictCode(fref, row);
        if (c == 0xFFFFFFFFu) {
            out.is_null = 1u;
            return out;
        }
        const uint32_t off = fref.flex.d_dict_off ? fref.flex.d_dict_off[c] : 0u;
        const uint32_t len = fref.flex.d_dict_len
                                 ? fref.flex.d_dict_len[c]
                                 : (fref.flex.d_dict_off ? (fref.flex.d_dict_off[c + 1u] - off) : 0u);
        out.len = len;
        out.ptr = (len > 0u && fref.flex.d_dict_bytes) ? (fref.flex.d_dict_bytes + off) : nullptr;
        return out;
    }
    return tenzza::storage::internal::ReadFlexStrRowDev(fref.flex, row, sym_out, slen_out);
}
#endif

__device__ inline bool TryReadVNativeLocalDictFromSeg(
    const tenzza::storage::internal::VNativeColView &vn, uint32_t seg_idx, uint32_t row_in_seg,
    uint32_t &code_out, bool &is_null_out) {
    const auto &seg = vn.d_segs[seg_idx];
    if (seg.encoding != TENZZA_VNATIVE_SEG_LOCAL_DICT &&
        seg.encoding != TENZZA_VNATIVE_SEG_DICT_FSST) {
        return false;
    }
    const uint64_t *vwords =
        (seg.valid_kind == TENZZA_VALID_BITMASK && vn.d_valid_bits)
            ? (vn.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;
    if (!tenzza::tl::ValidityBitIsValid(seg.valid_kind, vwords, row_in_seg)) {
        code_out = 0u;
        is_null_out = true;
        return true;
    }
    const uint32_t code = tenzza::tl::UnpackBitpackedU32(
        vn.d_packed ? (vn.d_packed + seg.packed_off) : nullptr, row_in_seg, seg.bit_width);
    if (code == 0u || code >= seg.num_entries) {
        code_out = 0u;
        is_null_out = true;
        return true;
    }
    code_out = code;
    is_null_out = false;
    return true;
}

__device__ inline tenzza::tl::VarcharNativeRowSpan ReadVNativeLocalDictSpanByCode(
    const tenzza::storage::internal::VNativeColView &vn, uint32_t seg_idx, uint32_t code) {
    const auto &seg = vn.d_segs[seg_idx];
    return tenzza::tl::VarcharNativeReadLocalDictEntry(
        code, seg.num_entries, seg.empty_code, seg.bytes_len,
        vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr,
        vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr);
}

__device__ inline bool IsSingleSegUniqueDictFsstDev(
    const tenzza::storage::internal::VNativeColView &vn, uint32_t seg_idx) {
    return (vn.num_segs == 1u && seg_idx == 0u &&
            vn.d_segs[0].encoding == TENZZA_VNATIVE_SEG_DICT_FSST);
}

__device__ inline tenzza::tl::VarcharNativeRowSpan ReadVNativeDictSpanByCodeWithSym(
    const tenzza::storage::internal::VNativeColView &vn, uint32_t seg_idx, uint32_t code,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    const auto &seg = vn.d_segs[seg_idx];
    auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
        code, seg.num_entries, seg.empty_code, seg.bytes_len,
        vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr,
        vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr);
    if (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && seg.has_symtable != 0u &&
        sp.is_null == 0u && sp.len > 0u) {
        sp.is_fsst = 1u;
        const uint64_t fbase = static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL;
        sym_out = vn.d_fsst_syms ? (vn.d_fsst_syms + fbase) : nullptr;
        slen_out = vn.d_fsst_slens ? (vn.d_fsst_slens + fbase) : nullptr;
    }
    return sp;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
static __device__ __noinline__ bool ColRowValidFlexDev(const GaggDeviceCol &col, uint64_t row) {
    const auto &fref = *col.d_flex;
    const auto &fc = fref.flex;
    if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
        return NormGaggDictCode(fref, row) != 0xFFFFFFFFu;
    }
    if (!RemapFlexStrRow(fc, row)) return false;
    if (fc.kind == 1) {
        uint32_t r_in_seg = 0u;
        const uint32_t seg_idx = tenzza::storage::internal::FindVNativeSegDev(fc.vn, row, r_in_seg);
        if (seg_idx == 0xFFFFFFFFu) return false;
        uint32_t code = 0u;
        bool is_null = false;
        if (TryReadVNativeLocalDictFromSeg(fc.vn, seg_idx, r_in_seg, code, is_null)) {
            return !is_null;
        }
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp =
            tenzza::storage::internal::ReadVNativeSegRowDev(fc.vn, seg_idx, r_in_seg, sym, slen);
        return sp.is_null == 0u;
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = ReadGaggFlexStrRowDev(fref, row, sym, slen);
    return sp.is_null == 0u;
}
#endif

__host__ __device__ inline bool ColRowValidFixed(const GaggDeviceCol &col, uint64_t row) {
    if (col.has_nulls == 0u) return true;
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    }
    return RowIsValid(col.valid_bits, row);
}

__host__ __device__ inline bool ColRowValid(const GaggDeviceCol &col, uint64_t row) {
    if (col.is_flex_varchar != 0u) {
        if (col.has_nulls == 0u) return true;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return ColRowValidFlexDev(col, row);
#else
        return false;
#endif
    }
    if (col.has_nulls == 0u) return true;
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    }
    return RowIsValid(col.valid_bits, row);
}

__host__ __device__ inline bool RowPassesFilter(const uint64_t *global_filter,
                                                const uint64_t *agg_filter, uint64_t row) {
    if (global_filter != nullptr && !RowIsValid(global_filter, row)) return false;
    if (agg_filter != nullptr && !RowIsValid(agg_filter, row)) return false;
    return true;
}

__host__ __device__ inline double SignedI128ToDouble(tenzza::runtime::semantics::SignedI128 v) {
    constexpr double kTwo64 = 18446744073709551616.0;
    if (v.hi < 0) {
        if (v.hi == INT64_MIN && v.lo == 0ULL) return -9223372036854775808.0 * kTwo64;
        tenzza::runtime::semantics::SignedI128 neg{};
        (void)tenzza::runtime::semantics::CheckedNegI128(v, neg);
        return -(static_cast<double>(static_cast<uint64_t>(neg.hi)) * kTwo64 +
                 static_cast<double>(neg.lo));
    }
    return static_cast<double>(static_cast<uint64_t>(v.hi)) * kTwo64 + static_cast<double>(v.lo);
}

__host__ __device__ inline uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__host__ __device__ inline uint64_t CombineHash64(uint64_t seed, uint64_t v) {
    return SplitMix64(seed ^ (v + 0x9E3779B97F4A7C15ULL + (seed << 6u) + (seed >> 2u)));
}

__host__ __device__ inline void GetVarcharSpan(const GaggDeviceCol &col, uint64_t row,
                                               const uint8_t *&ptr_out, uint32_t &len_out) {
    const uint32_t off = col.offsets ? col.offsets[row] : 0u;
    const uint32_t len =
        col.lengths ? col.lengths[row] : (col.offsets ? (col.offsets[row + 1u] - off) : 0u);
    ptr_out = col.data ? (static_cast<const uint8_t *>(col.data) + off) : nullptr;
    len_out = len;
}

__host__ __device__ inline uint64_t LoadPrefix64(const uint8_t *p, uint32_t count) {
    uint64_t out = 0ULL;
    const uint32_t n = (count < 8u) ? count : 8u;
    for (uint32_t i = 0u; i < n; ++i) {
        out |= static_cast<uint64_t>(p[i]) << ((7u - i) * 8u);
    }
    return out;
}

// 8-byte big-endian zero-right-padded lexicographical prefix of a byte slice.
// Theorem (holds for all byte strings including embedded NULs):
//   pref(a) < pref(b) => a < b strictly;  pref(a) > pref(b) => a > b strictly.
// Only when pref(a) == pref(b) is a full lexicographical comparison required.
__host__ __device__ inline uint64_t LoadVarcharBe64Prefix(const uint8_t *ptr, uint32_t len) {
    if (len == 0u || ptr == nullptr) return 0ULL;
    if (len >= 8u) {
        return (static_cast<uint64_t>(ptr[0]) << 56u) | (static_cast<uint64_t>(ptr[1]) << 48u) |
               (static_cast<uint64_t>(ptr[2]) << 40u) | (static_cast<uint64_t>(ptr[3]) << 32u) |
               (static_cast<uint64_t>(ptr[4]) << 24u) | (static_cast<uint64_t>(ptr[5]) << 16u) |
               (static_cast<uint64_t>(ptr[6]) << 8u) | static_cast<uint64_t>(ptr[7]);
    }
    uint64_t out = 0ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        out |= static_cast<uint64_t>(ptr[i]) << ((7u - i) * 8u);
    }
    return out;
}

// 16-byte big-endian zero-right-padded lexicographical prefix (p0 = bytes 0..7, p1 = bytes 8..15).
// Exact for all byte strings including embedded NULs:
//   p0(a) < p0(b) => a < b;  p0(a) == p0(b) && p1(a) < p1(b) => a < b.
__host__ __device__ inline void LoadVarcharBe128Prefix(const uint8_t *ptr, uint32_t len,
                                                       uint64_t &p0_out, uint64_t &p1_out) {
    if (len == 0u || ptr == nullptr) {
        p0_out = 0ULL;
        p1_out = 0ULL;
        return;
    }
    p0_out = LoadVarcharBe64Prefix(ptr, len);
    p1_out = (len > 8u) ? LoadVarcharBe64Prefix(ptr + 8u, len - 8u) : 0ULL;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ inline uint64_t LoadFsstBe64Prefix(const uint8_t *cbytes, uint32_t clen,
                                              const uint64_t *sym, const uint8_t *slen) {
    uint64_t out = 0ULL;
    uint32_t filled = 0u;
    for (uint32_t i = 0u; i < clen && filled < 8u;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                out |= static_cast<uint64_t>(cbytes[i + 1u]) << ((7u - filled) * 8u);
                ++filled;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L && filled < 8u; ++k) {
                out |= (w & 0xFFULL) << ((7u - filled) * 8u);
                w >>= 8u;
                ++filled;
            }
            i += 1u;
        }
    }
    return out;
}

__device__ inline void LoadFsstBe128Prefix(const uint8_t *cbytes, uint32_t clen,
                                           const uint64_t *sym, const uint8_t *slen,
                                           uint64_t &p0_out, uint64_t &p1_out) {
    uint64_t p0 = 0ULL;
    uint64_t p1 = 0ULL;
    uint32_t filled = 0u;
    for (uint32_t i = 0u; i < clen && filled < 16u;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint64_t b = static_cast<uint64_t>(cbytes[i + 1u]);
                if (filled < 8u) p0 |= b << ((7u - filled) * 8u);
                else p1 |= b << ((15u - filled) * 8u);
                ++filled;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L && filled < 16u; ++k) {
                const uint64_t b = w & 0xFFULL;
                if (filled < 8u) p0 |= b << ((7u - filled) * 8u);
                else p1 |= b << ((15u - filled) * 8u);
                w >>= 8u;
                ++filled;
            }
            i += 1u;
        }
    }
    p0_out = p0;
    p1_out = p1;
}

__device__ inline uint64_t VNativeSpanBe64PrefixDev(const tenzza::tl::VarcharNativeRowSpan &sp,
                                                    const uint64_t *sym, const uint8_t *slen) {
    if (sp.is_null != 0u || sp.len == 0u) return 0ULL;
    if (sp.is_fsst == 0u) return LoadVarcharBe64Prefix(sp.ptr, sp.len);
    return LoadFsstBe64Prefix(sp.ptr, sp.len, sym, slen);
}

__device__ inline void VNativeSpanBe128PrefixDev(const tenzza::tl::VarcharNativeRowSpan &sp,
                                                 const uint64_t *sym, const uint8_t *slen,
                                                 uint64_t &p0_out, uint64_t &p1_out) {
    if (sp.is_null != 0u || sp.len == 0u) {
        p0_out = 0ULL;
        p1_out = 0ULL;
        return;
    }
    if (sp.is_fsst == 0u) {
        LoadVarcharBe128Prefix(sp.ptr, sp.len, p0_out, p1_out);
        return;
    }
    LoadFsstBe128Prefix(sp.ptr, sp.len, sym, slen, p0_out, p1_out);
}

static __device__ __noinline__ bool ReadVarcharBe64PrefixFlexDev(const GaggDeviceCol &col,
                                                                 uint64_t row,
                                                                 uint64_t &pref_out) {
    const auto &fref = *col.d_flex;
    const auto &fc = fref.flex;
    if (fc.kind == 2 && fc.d_dict_codes != nullptr && fc.d_row_ids == nullptr &&
        fref.is_transient_dict == 0u) {
        const uint32_t code = fc.d_dict_codes[row];
        if (code == 0xFFFFFFFFu) {
            pref_out = 0ULL;
            return false;
        }
        if (code == 0u || code > fc.dict_num_unique) {
            pref_out = 0ULL;
            return true;
        }
        const uint32_t len = fc.d_dict_len[code];
        const uint8_t *ptr = (len > 0u) ? (fc.d_dict_bytes + fc.d_dict_off[code]) : nullptr;
        pref_out = LoadVarcharBe64Prefix(ptr, len);
        return true;
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = ReadGaggFlexStrRowDev(fref, row, sym, slen);
    if (sp.is_null != 0u) {
        pref_out = 0ULL;
        return false;
    }
    pref_out = VNativeSpanBe64PrefixDev(sp, sym, slen);
    return true;
}

static __device__ __noinline__ bool ReadVarcharBe128PrefixFlexDev(const GaggDeviceCol &col,
                                                                  uint64_t row, uint64_t &p0_out,
                                                                  uint64_t &p1_out) {
    const auto &fref = *col.d_flex;
    const auto &fc = fref.flex;
    if (fc.kind == 2 && fc.d_dict_codes != nullptr && fc.d_row_ids == nullptr &&
        fref.is_transient_dict == 0u) {
        const uint32_t code = fc.d_dict_codes[row];
        if (code == 0xFFFFFFFFu) {
            p0_out = 0ULL;
            p1_out = 0ULL;
            return false;
        }
        if (code == 0u || code > fc.dict_num_unique) {
            p0_out = 0ULL;
            p1_out = 0ULL;
            return true;
        }
        const uint32_t len = fc.d_dict_len[code];
        const uint8_t *ptr = (len > 0u) ? (fc.d_dict_bytes + fc.d_dict_off[code]) : nullptr;
        LoadVarcharBe128Prefix(ptr, len, p0_out, p1_out);
        return true;
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = ReadGaggFlexStrRowDev(fref, row, sym, slen);
    if (sp.is_null != 0u) {
        p0_out = 0ULL;
        p1_out = 0ULL;
        return false;
    }
    VNativeSpanBe128PrefixDev(sp, sym, slen, p0_out, p1_out);
    return true;
}

__device__ inline bool ReadVarcharBe64PrefixAndValid(const GaggDeviceCol &col, uint64_t row,
                                                     uint64_t &pref_out) {
    if (col.is_flex_varchar != 0u) {
        return ReadVarcharBe64PrefixFlexDev(col, row, pref_out);
    }
    if (!ColRowValid(col, row)) {
        pref_out = 0ULL;
        return false;
    }
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    pref_out = LoadVarcharBe64Prefix(p, len);
    return true;
}

__device__ inline bool ReadVarcharBe128PrefixAndValid(const GaggDeviceCol &col, uint64_t row,
                                                      uint64_t &p0_out, uint64_t &p1_out) {
    if (col.is_flex_varchar != 0u) {
        return ReadVarcharBe128PrefixFlexDev(col, row, p0_out, p1_out);
    }
    if (!ColRowValid(col, row)) {
        p0_out = 0ULL;
        p1_out = 0ULL;
        return false;
    }
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    LoadVarcharBe128Prefix(p, len, p0_out, p1_out);
    return true;
}

// Per-thread segment cursor for fast contiguous MIN/MAX(VARCHAR) prefix extraction over VNative.
struct VNativePrefCursor {
    uint32_t seg_idx = 0xFFFFFFFFu;
    uint64_t row_start = 0ULL;
    uint64_t row_end = 0ULL;
    int32_t encoding = -1;
    uint8_t bit_width = 0u;
    uint8_t has_symtable = 0u;
    uint8_t valid_kind = 0u;
    uint32_t num_entries = 0u;
    uint32_t empty_code = 0xFFFFFFFFu;
    uint32_t bytes_len = 0u;
    const uint8_t *packed = nullptr;
    const uint32_t *idx_buf = nullptr;
    const uint8_t *seg_bytes = nullptr;
    const uint32_t *fsst_coffs = nullptr;
    const uint32_t *fsst_clens = nullptr;
    const uint64_t *fsst_syms = nullptr;
    const uint8_t *fsst_slens = nullptr;
    const uint64_t *vwords = nullptr;
};

__device__ inline bool ReadVarcharBe128PrefixWithCursor(const GaggDeviceCol &col, uint64_t row,
                                                        VNativePrefCursor &cur, uint64_t &p0_out,
                                                        uint64_t &p1_out) {
    if (col.is_flex_varchar == 1u && col.d_flex != nullptr && col.d_flex->flex.kind == 1) {
        const auto &vn = col.d_flex->flex.vn;
        if (cur.seg_idx == 0xFFFFFFFFu || row < cur.row_start || row >= cur.row_end) {
            uint32_t r_in_seg_tmp = 0u;
            const uint32_t sidx = tenzza::storage::internal::FindVNativeSegDev(vn, row, r_in_seg_tmp);
            if (sidx == 0xFFFFFFFFu) {
                p0_out = 0ULL;
                p1_out = 0ULL;
                return false;
            }
            const auto &seg = vn.d_segs[sidx];
            cur.seg_idx = sidx;
            cur.row_start = seg.row_start;
            cur.row_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
            cur.encoding = seg.encoding;
            cur.bit_width = seg.bit_width;
            cur.has_symtable = seg.has_symtable;
            cur.valid_kind = seg.valid_kind;
            cur.num_entries = seg.num_entries;
            cur.empty_code = seg.empty_code;
            cur.bytes_len = seg.bytes_len;
            cur.packed = vn.d_packed ? (vn.d_packed + seg.packed_off) : nullptr;
            cur.idx_buf = vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr;
            cur.seg_bytes = vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr;
            if ((seg.encoding == TENZZA_VNATIVE_SEG_FSST ||
                 seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) &&
                seg.has_symtable) {
                const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                cur.fsst_syms = vn.d_fsst_syms + fbase;
                cur.fsst_slens = vn.d_fsst_slens + fbase;
                cur.fsst_coffs = vn.d_fsst_coffs ? (vn.d_fsst_coffs + seg.fsst_row_off) : nullptr;
                cur.fsst_clens = vn.d_fsst_clens ? (vn.d_fsst_clens + seg.fsst_row_off) : nullptr;
            } else {
                cur.fsst_syms = nullptr;
                cur.fsst_slens = nullptr;
                cur.fsst_coffs = nullptr;
                cur.fsst_clens = nullptr;
            }
            cur.vwords = (seg.valid_kind == TENZZA_VALID_BITMASK &&
                          vn.d_valid_bits != nullptr)
                             ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                             : nullptr;
        }
        const uint32_t row_in_seg = static_cast<uint32_t>(row - cur.row_start);
        const auto sp = tenzza::tl::VarcharNativeReadBackwards(
            cur.encoding, cur.bit_width, cur.has_symtable, cur.valid_kind, cur.num_entries,
            cur.empty_code, cur.bytes_len, cur.packed, cur.idx_buf, cur.seg_bytes, cur.fsst_coffs,
            cur.fsst_clens, cur.vwords, row_in_seg);
        if (sp.is_null != 0u) {
            p0_out = 0ULL;
            p1_out = 0ULL;
            return false;
        }
        VNativeSpanBe128PrefixDev(sp, cur.fsst_syms, cur.fsst_slens, p0_out, p1_out);
        return true;
    }
    return ReadVarcharBe128PrefixAndValid(col, row, p0_out, p1_out);
}

__device__ inline bool ReadVarcharBe64PrefixWithCursor(const GaggDeviceCol &col, uint64_t row,
                                                       VNativePrefCursor &cur,
                                                       uint64_t &pref_out) {
    uint64_t p1_unused = 0ULL;
    return ReadVarcharBe128PrefixWithCursor(col, row, cur, pref_out, p1_unused);
}
#endif

// Fast 4-byte/8-byte aligned-word bulk byte-slice hash, strictly in-bounds and bit-exact
// with tenzza::tl::HashBytes64 and tenzza::tl::FsstHashBytes64 on little-endian CUDA/ROCm targets.
__host__ __device__ inline uint64_t FastHashBytes64Exact(const uint8_t *bytes, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint64_t tail = 0ULL;
    if (len >= 8u && bytes != nullptr) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(bytes);
        const uint32_t align4 = static_cast<uint32_t>(addr & 3u);
        if (align4 == 0u) {
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(bytes);
            const uint32_t n64 = len >> 3u;
            for (uint32_t i = 0u; i < n64; ++i) {
                const uint64_t lo = static_cast<uint64_t>(p32[i * 2u]);
                const uint64_t hi = static_cast<uint64_t>(p32[i * 2u + 1u]);
                h ^= (lo | (hi << 32u));
                h *= 0x9E3779B185EBCA87ULL;
                h ^= h >> 31u;
            }
            uint32_t pos = n64 << 3u;
            uint32_t sh = 0u;
            if (pos + 4u <= len) {
                tail = static_cast<uint64_t>(p32[n64 * 2u]);
                pos += 4u;
                sh = 32u;
            }
            for (; pos < len; ++pos, sh += 8u) {
                tail |= static_cast<uint64_t>(bytes[pos]) << sh;
            }
        } else {
            const uint32_t lead = 4u - align4; // 1, 2, or 3 bytes before 4-byte boundary
            uint64_t carry = 0ULL;
            for (uint32_t i = 0u; i < lead; ++i) {
                carry |= static_cast<uint64_t>(bytes[i]) << (i << 3u);
            }
            uint32_t carry_bits = lead << 3u; // 8, 16, or 24
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(bytes + lead);
            uint32_t rem = len - lead;
            while (rem >= 8u) {
                const uint64_t a = static_cast<uint64_t>(p32[0]);
                const uint64_t b = static_cast<uint64_t>(p32[1]);
                p32 += 2;
                rem -= 8u;
                const uint64_t w = carry | (a << carry_bits) | (b << (carry_bits + 32u));
                h ^= w;
                h *= 0x9E3779B185EBCA87ULL;
                h ^= h >> 31u;
                carry = b >> (32u - carry_bits);
            }
            if (rem >= 4u) {
                const uint64_t a = static_cast<uint64_t>(p32[0]);
                p32 += 1;
                rem -= 4u;
                carry |= (a << carry_bits);
                carry_bits += 32u;
            }
            const uint8_t *ptail = reinterpret_cast<const uint8_t *>(p32);
            for (uint32_t i = 0u; i < rem; ++i) {
                carry |= static_cast<uint64_t>(ptail[i]) << carry_bits;
                carry_bits += 8u;
                if (carry_bits == 64u) {
                    h ^= carry;
                    h *= 0x9E3779B185EBCA87ULL;
                    h ^= h >> 31u;
                    carry = 0ULL;
                    carry_bits = 0u;
                }
            }
            tail = carry;
        }
    } else if (bytes != nullptr) {
        for (uint32_t pos = 0u; pos < len; ++pos) {
            tail |= static_cast<uint64_t>(bytes[pos]) << (pos << 3u);
        }
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ inline uint64_t FastVNativeRowHash64Dev(const tenzza::tl::VarcharNativeRowSpan &sp,
                                                   const uint64_t *sym,
                                                   const uint8_t *slen) {
    if (sp.is_null) return 0x9E3779B97F4A7C15ULL;
    if (sp.len == 0u) return 0xBF58476D1CE4E5B9ULL;
    if (!sp.is_fsst) return FastHashBytes64Exact(sp.ptr, sp.len);
    return tenzza::tl::FsstHashBytes64(sp.ptr, 0u, sp.len, sym, slen);
}
#endif

inline __host__ __device__ __noinline__ uint64_t HashVarcharRow(const GaggDeviceCol &col, uint64_t row) {
    if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const auto &fref = *col.d_flex;
        const auto &fc = fref.flex;
        if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
            return SplitMix64(static_cast<uint64_t>(NormGaggDictCode(fref, row)));
        }
        if (fc.kind == 1 && IsSingleSegUniqueDictFsstDev(fc.vn, 0u)) {
            uint64_t r_vn = row;
            if (!RemapFlexStrRow(fc, r_vn)) return 0x9E3779B97F4A7C15ULL;
            const auto &seg0 = fc.vn.d_segs[0];
            if (r_vn < seg0.row_start ||
                r_vn >= seg0.row_start + static_cast<uint64_t>(seg0.row_count)) {
                return 0x9E3779B97F4A7C15ULL;
            }
            uint32_t code = 0u;
            bool is_null = false;
            if (TryReadVNativeLocalDictFromSeg(fc.vn, 0u,
                                               static_cast<uint32_t>(r_vn - seg0.row_start), code,
                                               is_null)) {
                return is_null ? 0x9E3779B97F4A7C15ULL
                               : SplitMix64(static_cast<uint64_t>(code));
            }
            return 0x9E3779B97F4A7C15ULL;
        }
        if (fc.kind == 1 && fc.d_row_ids == nullptr) {
            uint32_t r_in_seg = 0u;
            const uint32_t seg_idx = tenzza::storage::internal::FindVNativeSegDev(fc.vn, row, r_in_seg);
            if (seg_idx == 0xFFFFFFFFu) return 0x9E3779B97F4A7C15ULL;
            if (fref.d_ephemeral_dict_h64 != nullptr && seg_idx < fref.ephemeral_num_segs) {
                const uint32_t seg_base = fref.d_ephemeral_seg_dict_base[seg_idx];
                if (seg_base != 0xFFFFFFFFu) {
                    uint32_t code = 0u;
                    bool is_null = false;
                    if (TryReadVNativeLocalDictFromSeg(fc.vn, seg_idx, r_in_seg, code, is_null)) {
                        return is_null ? 0x9E3779B97F4A7C15ULL
                                       : fref.d_ephemeral_dict_h64[seg_base + code];
                    }
                }
            }
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const auto sp =
                tenzza::storage::internal::ReadVNativeSegRowDev(fc.vn, seg_idx, r_in_seg, sym, slen);
            return FastVNativeRowHash64Dev(sp, sym, slen);
        }
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = ReadGaggFlexStrRowDev(fref, row, sym, slen);
        return FastVNativeRowHash64Dev(sp, sym, slen);
#else
        return 0ULL;
#endif
    }
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (len == 0u) return 0xBF58476D1CE4E5B9ULL;
    return FastHashBytes64Exact(p, len);
}

// Fast Prefix64 short-circuit + exact byte lexicographical comparison (handles embedded NULs).
inline __host__ __device__ __noinline__ int CompareVarcharRows(const GaggDeviceCol &col, uint64_t row_a,
                                                  uint64_t row_b) {
    if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const auto &fref = *col.d_flex;
        const auto &fc = fref.flex;
        if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
            if (NormGaggDictCode(fref, row_a) == NormGaggDictCode(fref, row_b)) return 0;
        }
        if (fc.kind == 1 && fc.d_row_ids == nullptr) {
            uint32_t ra = 0u;
            uint32_t rb = 0u;
            const uint32_t seg_a = tenzza::storage::internal::FindVNativeSegDev(fc.vn, row_a, ra);
            const uint32_t seg_b = tenzza::storage::internal::FindVNativeSegDev(fc.vn, row_b, rb);
            if (seg_a == seg_b && seg_a != 0xFFFFFFFFu) {
                uint32_t ca = 0u;
                uint32_t cb = 0u;
                bool na = false;
                bool nb = false;
                if (TryReadVNativeLocalDictFromSeg(fc.vn, seg_a, ra, ca, na) &&
                    TryReadVNativeLocalDictFromSeg(fc.vn, seg_b, rb, cb, nb)) {
                    if (na != nb) return na ? -1 : 1;
                    if (na || ca == cb) return 0;
                    const uint64_t *sym_a = nullptr;
                    const uint8_t *slen_a = nullptr;
                    const uint64_t *sym_b = nullptr;
                    const uint8_t *slen_b = nullptr;
                    const auto sp_a =
                        ReadVNativeDictSpanByCodeWithSym(fc.vn, seg_a, ca, sym_a, slen_a);
                    const auto sp_b =
                        ReadVNativeDictSpanByCodeWithSym(fc.vn, seg_b, cb, sym_b, slen_b);
                    return tenzza::tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
                }
            }
            const uint64_t *sym_a = nullptr;
            const uint8_t *slen_a = nullptr;
            const uint64_t *sym_b = nullptr;
            const uint8_t *slen_b = nullptr;
            tenzza::tl::VarcharNativeRowSpan sp_a{};
            tenzza::tl::VarcharNativeRowSpan sp_b{};
            if (seg_a == 0xFFFFFFFFu) sp_a.is_null = 1u;
            else sp_a = tenzza::storage::internal::ReadVNativeSegRowDev(fc.vn, seg_a, ra, sym_a, slen_a);
            if (seg_b == 0xFFFFFFFFu) sp_b.is_null = 1u;
            else sp_b = tenzza::storage::internal::ReadVNativeSegRowDev(fc.vn, seg_b, rb, sym_b, slen_b);
            return tenzza::tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
        }
        const uint64_t *sym_a = nullptr;
        const uint8_t *slen_a = nullptr;
        const uint64_t *sym_b = nullptr;
        const uint8_t *slen_b = nullptr;
        const auto sp_a = ReadGaggFlexStrRowDev(fref, row_a, sym_a, slen_a);
        const auto sp_b = ReadGaggFlexStrRowDev(fref, row_b, sym_b, slen_b);
        return tenzza::tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
#else
        return 0;
#endif
    }
    const uint8_t *pa = nullptr;
    const uint8_t *pb = nullptr;
    uint32_t la = 0u;
    uint32_t lb = 0u;
    GetVarcharSpan(col, row_a, pa, la);
    GetVarcharSpan(col, row_b, pb, lb);
    const uint32_t min_len = (la < lb) ? la : lb;
    const uint32_t min_p = (min_len < 8u) ? min_len : 8u;
    if (min_p > 0u) {
        const uint64_t p64a = LoadPrefix64(pa, min_p);
        const uint64_t p64b = LoadPrefix64(pb, min_p);
        if (p64a != p64b) return (p64a < p64b) ? -1 : 1;
    }
    for (uint32_t i = min_p; i < min_len; ++i) {
        if (pa[i] != pb[i]) return (pa[i] < pb[i]) ? -1 : 1;
    }
    if (la != lb) return (la < lb) ? -1 : 1;
    return 0;
}

inline __host__ __device__ __noinline__ bool VarcharRowsEqual(const GaggDeviceCol &col, uint64_t row_a,
                                                 uint64_t row_b) {
    if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const auto &fref = *col.d_flex;
        const auto &fc = fref.flex;
        if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
            return NormGaggDictCode(fref, row_a) == NormGaggDictCode(fref, row_b);
        }
        if (fc.kind == 1 && IsSingleSegUniqueDictFsstDev(fc.vn, 0u)) {
            uint64_t ra_vn = row_a;
            uint64_t rb_vn = row_b;
            const bool va = RemapFlexStrRow(fc, ra_vn);
            const bool vb = RemapFlexStrRow(fc, rb_vn);
            const auto &seg0 = fc.vn.d_segs[0];
            const uint64_t end0 = seg0.row_start + static_cast<uint64_t>(seg0.row_count);
            uint32_t ca = 0u;
            uint32_t cb = 0u;
            bool na = !va || ra_vn < seg0.row_start || ra_vn >= end0;
            bool nb = !vb || rb_vn < seg0.row_start || rb_vn >= end0;
            if (!na) {
                TryReadVNativeLocalDictFromSeg(
                    fc.vn, 0u, static_cast<uint32_t>(ra_vn - seg0.row_start), ca, na);
            }
            if (!nb) {
                TryReadVNativeLocalDictFromSeg(
                    fc.vn, 0u, static_cast<uint32_t>(rb_vn - seg0.row_start), cb, nb);
            }
            if (na != nb) return false;
            return na || (ca == cb);
        }
        if (fc.kind == 1 && fc.d_row_ids == nullptr) {
            uint32_t ra = 0u;
            uint32_t rb = 0u;
            const uint32_t seg_a = tenzza::storage::internal::FindVNativeSegDev(fc.vn, row_a, ra);
            const uint32_t seg_b = tenzza::storage::internal::FindVNativeSegDev(fc.vn, row_b, rb);
            if (seg_a != 0xFFFFFFFFu && seg_b != 0xFFFFFFFFu) {
                uint32_t ca = 0u;
                uint32_t cb = 0u;
                bool na = false;
                bool nb = false;
                const bool loc_a = TryReadVNativeLocalDictFromSeg(fc.vn, seg_a, ra, ca, na);
                const bool loc_b = TryReadVNativeLocalDictFromSeg(fc.vn, seg_b, rb, cb, nb);
                if (loc_a && loc_b) {
                    if (na != nb) return false;
                    if (na) return true;
                    if (seg_a == seg_b && ca == cb) return true;
                    if (fref.d_ephemeral_dict_h64 != nullptr &&
                        seg_a < fref.ephemeral_num_segs && seg_b < fref.ephemeral_num_segs) {
                        const uint32_t ba = fref.d_ephemeral_seg_dict_base[seg_a];
                        const uint32_t bb = fref.d_ephemeral_seg_dict_base[seg_b];
                        if (ba != 0xFFFFFFFFu && bb != 0xFFFFFFFFu &&
                            fref.d_ephemeral_dict_h64[ba + ca] !=
                                fref.d_ephemeral_dict_h64[bb + cb]) {
                            return false;
                        }
                    }
                    const uint64_t *sym_a = nullptr;
                    const uint8_t *slen_a = nullptr;
                    const uint64_t *sym_b = nullptr;
                    const uint8_t *slen_b = nullptr;
                    const auto sp_a =
                        ReadVNativeDictSpanByCodeWithSym(fc.vn, seg_a, ca, sym_a, slen_a);
                    const auto sp_b =
                        ReadVNativeDictSpanByCodeWithSym(fc.vn, seg_b, cb, sym_b, slen_b);
                    return tenzza::storage::internal::VNativeSpansEqualDev(
                        sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
                }
            }
            const uint64_t *sym_a = nullptr;
            const uint8_t *slen_a = nullptr;
            const uint64_t *sym_b = nullptr;
            const uint8_t *slen_b = nullptr;
            tenzza::tl::VarcharNativeRowSpan sp_a{};
            tenzza::tl::VarcharNativeRowSpan sp_b{};
            if (seg_a == 0xFFFFFFFFu) sp_a.is_null = 1u;
            else sp_a = tenzza::storage::internal::ReadVNativeSegRowDev(fc.vn, seg_a, ra, sym_a, slen_a);
            if (seg_b == 0xFFFFFFFFu) sp_b.is_null = 1u;
            else sp_b = tenzza::storage::internal::ReadVNativeSegRowDev(fc.vn, seg_b, rb, sym_b, slen_b);
            return tenzza::storage::internal::VNativeSpansEqualDev(sp_a, sym_a, slen_a, sp_b, sym_b,
                                                                 slen_b);
        }
        const uint64_t *sym_a = nullptr;
        const uint8_t *slen_a = nullptr;
        const uint64_t *sym_b = nullptr;
        const uint8_t *slen_b = nullptr;
        const auto sp_a = ReadGaggFlexStrRowDev(fref, row_a, sym_a, slen_a);
        const auto sp_b = ReadGaggFlexStrRowDev(fref, row_b, sym_b, slen_b);
        return tenzza::storage::internal::VNativeSpansEqualDev(sp_a, sym_a, slen_a, sp_b, sym_b,
                                                             slen_b);
#else
        return false;
#endif
    }
    const uint8_t *pa = nullptr;
    const uint8_t *pb = nullptr;
    uint32_t la = 0u;
    uint32_t lb = 0u;
    GetVarcharSpan(col, row_a, pa, la);
    GetVarcharSpan(col, row_b, pb, lb);
    if (la != lb) return false;
    const uint32_t pbytes = (la < 8u) ? la : 8u;
    if (pbytes > 0u && LoadPrefix64(pa, pbytes) != LoadPrefix64(pb, pbytes)) return false;
    for (uint32_t i = pbytes; i < la; ++i) {
        if (pa[i] != pb[i]) return false;
    }
    return true;
}

// Order-preserving 7-byte prefix key for VARCHAR (0 = NULL, 1 = "", strictly monotone for <= 7B).
inline __host__ __device__ __noinline__ uint64_t EncodeVarcharBase257Key(const GaggDeviceCol &col, uint64_t row,
                                                            uint32_t *len_out = nullptr) {
    if (col.is_flex_varchar != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = ReadGaggFlexStrRowDev(*col.d_flex, row, sym, slen);
        if (sp.is_null != 0u) {
            if (len_out) *len_out = 0u;
            return 0ULL;
        }
        const uint32_t dec_len = tenzza::storage::internal::VNativeRowDecodedLenDev(sp, slen);
        if (len_out) *len_out = dec_len;
        return tenzza::storage::internal::VNativePackLex7x9Dev(sp, sym, slen, 0u) + 1ULL;
#else
        if (len_out) *len_out = 0u;
        return 0ULL;
#endif
    }
    if (!ColRowValid(col, row)) {
        if (len_out) *len_out = 0u;
        return 0ULL;
    }
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (len_out) *len_out = len;
    uint64_t acc = 0ULL;
    for (uint32_t i = 0u; i < 7u; ++i) {
        const uint64_t digit = (i < len) ? (static_cast<uint64_t>(p[i]) + 1ULL) : 0ULL;
        acc = acc * 257ULL + digit;
    }
    return acc + 1ULL;
}

// Exact DuckDB UTF-8 codepoint length (non-continuation bytes: (b & 0xC0) != 0x80) with
// 8-byte aligned SWAR ASCII fast-path and 3-instruction __popcll UTF-8 path.
__host__ __device__ inline uint32_t CountUtf8CodepointsSwar(const uint8_t *bytes, uint32_t len) {
    if (len == 0u || bytes == nullptr) return 0u;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    uint32_t cnt = 0u;
    uint32_t pos = 0u;
    while (pos < len && (reinterpret_cast<uintptr_t>(bytes + pos) & 7u) != 0u) {
        cnt += ((bytes[pos++] & 0xC0u) != 0x80u) ? 1u : 0u;
    }
    while (pos + 8u <= len) {
        const uint64_t w = *reinterpret_cast<const uint64_t *>(bytes + pos);
        if ((w & 0x8080808080808080ULL) == 0ULL) {
            cnt += 8u;
        } else {
            cnt += static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(
                ((~w) | (w << 1u)) & 0x8080808080808080ULL)));
        }
        pos += 8u;
    }
    while (pos < len) {
        cnt += ((bytes[pos++] & 0xC0u) != 0x80u) ? 1u : 0u;
    }
    return cnt;
#else
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        cnt += ((bytes[i] & 0xC0u) != 0x80u) ? 1u : 0u;
    }
    return cnt;
#endif
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ inline uint32_t ReadOnlyLoadU32(const uint32_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ inline uint64_t ReadOnlyLoadU64(const uint64_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ReadOnlyLoadU4(const uint4 *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t StreamLoadU32(const uint32_t *ptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t StreamLoadU64(const uint64_t *ptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 StreamLoadU4(const uint4 *ptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t LoadL2OnlyU64(const uint64_t *ptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void StreamStoreU64(uint64_t *ptr, uint64_t val) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    __stcs(ptr, val);
#else
    *ptr = val;
#endif
}

// Pure-scalar out-of-line binary search returning segment index in a register (zero stack frame).
static __device__ __noinline__ uint32_t FindVNativeSegBinaryDev(
    const tenzza::storage::internal::VarcharNativeSegDesc *d_segs, uint32_t num_segs, uint64_t row) {
    if (d_segs == nullptr || num_segs == 0u) return 0xFFFFFFFFu;
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_segs[mid].row_start <= row) lo = mid;
        else hi = mid;
    }
    const auto &seg = d_segs[lo];
    return (row >= seg.row_start && row < seg.row_start + static_cast<uint64_t>(seg.row_count))
               ? lo
               : 0xFFFFFFFFu;
}

__device__ inline uint32_t VNativeSpanCharLenDev(const tenzza::tl::VarcharNativeRowSpan &sp,
                                                 const uint64_t *sym, const uint8_t *slen) {
    if (sp.is_null != 0u || sp.len == 0u || sp.ptr == nullptr) return 0u;
    if (sp.is_fsst == 0u) return CountUtf8CodepointsSwar(sp.ptr, sp.len);
    if (sym == nullptr || slen == nullptr) return 0u;
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < sp.len;) {
        const uint8_t c = sp.ptr[i];
        if (c == 255u) {
            if (i + 1u < sp.len) {
                cnt += ((sp.ptr[i + 1u] & 0xC0u) != 0x80u) ? 1u : 0u;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (L > 0u) {
                const uint64_t w = sym[c];
                const uint64_t mask =
                    (L >= 8u) ? 0x8080808080808080ULL
                              : (((1ULL << (L << 3u)) - 1ULL) & 0x8080808080808080ULL);
                cnt += static_cast<uint32_t>(
                    __popcll(static_cast<unsigned long long>(((~w) | (w << 1u)) & mask)));
            }
            i += 1u;
        }
    }
    return cnt;
}

// Scalar-arg out-of-line slow fallback for non-LocalDict segments (FSST/RAW/CONST) and
// TENZZA_COL_VARCHAR_DICT. Returns -1LL iff row is NULL, else >= 0LL transformed length.
static __device__ __noinline__ int64_t LoadVarcharTransformedLenFlexSlowScalarDev(
    const GaggFlexVarcharRef *d_flex, uint64_t row, uint8_t val_transform) {
    if (d_flex == nullptr) return -1LL;
    const auto &fc = d_flex->flex;
    if (fc.kind == 2 && fc.d_dict_codes != nullptr && fc.d_row_ids == nullptr &&
        d_flex->is_transient_dict == 0u) {
        const uint32_t code = fc.d_dict_codes[row];
        if (code == 0xFFFFFFFFu) return -1LL;
        if (code == 0u || code > fc.dict_num_unique) return 0LL;
        const uint32_t blen = fc.d_dict_len[code];
        if (val_transform == TENZZA_AGG_VAL_VARCHAR_OCTET_LEN || blen == 0u) {
            return static_cast<int64_t>(blen);
        }
        const uint8_t *ptr = fc.d_dict_bytes + fc.d_dict_off[code];
        return static_cast<int64_t>(CountUtf8CodepointsSwar(ptr, blen));
    }
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = ReadGaggFlexStrRowDev(*d_flex, row, sym, slen);
    if (sp.is_null != 0u) return -1LL;
    if (val_transform == TENZZA_AGG_VAL_VARCHAR_OCTET_LEN) {
        return static_cast<int64_t>(tenzza::storage::internal::VNativeRowDecodedLenDev(sp, slen));
    }
    return static_cast<int64_t>(VNativeSpanCharLenDev(sp, sym, slen));
}

// 100% LEAF inline transformed-length loader (ZERO __noinline__ calls -> 0 stack frame, 0 spills).
// Valid strictly when ad.val_xform_leaf_ok == 1 (flat VARCHAR or all-LocalDict VNative with
// d_ephemeral_dict_len != nullptr). Returns -1LL iff row is NULL, else >= 0LL transformed length.
__device__ inline int64_t LoadVarcharTransformedLenLeafDev(const GaggDeviceCol &col,
                                                           uint64_t row, uint32_t &seg_hint) {
    if (col.is_flex_varchar != 0u) {
        const GaggFlexVarcharRef *fref_ptr = col.d_flex;
        if (fref_ptr == nullptr) return -1LL;
        const auto &fref = *fref_ptr;
        const auto &vn = fref.flex.vn;
        if (vn.d_segs == nullptr || vn.num_segs == 0u || fref.d_ephemeral_dict_len == nullptr ||
            fref.d_ephemeral_seg_dict_base == nullptr) {
            return -1LL;
        }
        uint32_t sidx = seg_hint;
        bool seg_ok = false;
        if (sidx < vn.num_segs) {
            const auto &seg = vn.d_segs[sidx];
            if (row >= seg.row_start &&
                row < seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                seg_ok = true;
            } else if (sidx + 1u < vn.num_segs) {
                const auto &nxt = vn.d_segs[sidx + 1u];
                if (row >= nxt.row_start &&
                    row < nxt.row_start + static_cast<uint64_t>(nxt.row_count)) {
                    sidx = sidx + 1u;
                    seg_ok = true;
                }
            }
        }
        if (!seg_ok) {
            uint32_t lo = 0u;
            uint32_t hi = vn.num_segs;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (vn.d_segs[mid].row_start <= row) lo = mid;
                else hi = mid;
            }
            const auto &seg = vn.d_segs[lo];
            if (row < seg.row_start ||
                row >= seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                return -1LL;
            }
            sidx = lo;
        }
        seg_hint = sidx;
        if (sidx >= fref.ephemeral_num_segs) return -1LL;
        const uint32_t seg_base = ReadOnlyLoadU32(&fref.d_ephemeral_seg_dict_base[sidx]);
        if (seg_base == 0xFFFFFFFFu) return -1LL;
        const auto &seg = vn.d_segs[sidx];
        const uint32_t row_in_seg = static_cast<uint32_t>(row - seg.row_start);
        uint32_t code = 0u;
        bool is_null = false;
        if (!TryReadVNativeLocalDictFromSeg(vn, sidx, row_in_seg, code, is_null) || is_null) {
            return -1LL;
        }
        return static_cast<int64_t>(ReadOnlyLoadU32(&fref.d_ephemeral_dict_len[seg_base + code]));
    }
    if (!ColRowValidFixed(col, row)) return -1LL;
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (col.val_transform == TENZZA_AGG_VAL_VARCHAR_OCTET_LEN) {
        return static_cast<int64_t>(len);
    }
    return static_cast<int64_t>(CountUtf8CodepointsSwar(p, len));
}

// Fast O(1) LocalDict ephemeral-length lookup (with 1-register segment hint) + exact fallback.
// Returns -1LL iff row is NULL, else >= 0LL transformed length.
__device__ inline int64_t LoadVarcharTransformedLenDevWithHint(const GaggDeviceCol &col,
                                                               uint64_t row, uint32_t &seg_hint) {
    if (col.is_flex_varchar != 0u) {
        const GaggFlexVarcharRef *fref_ptr = col.d_flex;
        if (fref_ptr == nullptr) return -1LL;
        const auto &fref = *fref_ptr;
        if (fref.flex.kind == 1 && fref.flex.d_row_ids == nullptr) {
            const auto &vn = fref.flex.vn;
            uint32_t sidx = seg_hint;
            bool seg_ok = false;
            if (sidx < vn.num_segs) {
                const auto &seg = vn.d_segs[sidx];
                if (row >= seg.row_start &&
                    row < seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                    seg_ok = true;
                } else if (sidx + 1u < vn.num_segs) {
                    const auto &nxt = vn.d_segs[sidx + 1u];
                    if (row >= nxt.row_start &&
                        row < nxt.row_start + static_cast<uint64_t>(nxt.row_count)) {
                        sidx = sidx + 1u;
                        seg_ok = true;
                    }
                }
            }
            if (!seg_ok) {
                sidx = FindVNativeSegBinaryDev(vn.d_segs, vn.num_segs, row);
            }
            if (sidx == 0xFFFFFFFFu) return -1LL;
            seg_hint = sidx;
            if (fref.d_ephemeral_dict_len != nullptr && fref.d_ephemeral_seg_dict_base != nullptr &&
                sidx < fref.ephemeral_num_segs) {
                const uint32_t seg_base = ReadOnlyLoadU32(&fref.d_ephemeral_seg_dict_base[sidx]);
                if (seg_base != 0xFFFFFFFFu) {
                    const auto &seg = vn.d_segs[sidx];
                    const uint32_t row_in_seg = static_cast<uint32_t>(row - seg.row_start);
                    uint32_t code = 0u;
                    bool is_null = false;
                    if (TryReadVNativeLocalDictFromSeg(vn, sidx, row_in_seg, code, is_null)) {
                        return is_null ? -1LL
                                       : static_cast<int64_t>(ReadOnlyLoadU32(
                                             &fref.d_ephemeral_dict_len[seg_base + code]));
                    }
                }
            }
        }
        return LoadVarcharTransformedLenFlexSlowScalarDev(fref_ptr, row, col.val_transform);
    }
    if (!ColRowValidFixed(col, row)) return -1LL;
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (col.val_transform == TENZZA_AGG_VAL_VARCHAR_OCTET_LEN) {
        return static_cast<int64_t>(len);
    }
    return static_cast<int64_t>(CountUtf8CodepointsSwar(p, len));
}
#endif

__host__ __device__ inline int64_t LoadVarcharTransformedLenI64(const GaggDeviceCol &col,
                                                                uint64_t row) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    uint32_t dummy_seg = 0xFFFFFFFFu;
    const int64_t v = LoadVarcharTransformedLenDevWithHint(col, row, dummy_seg);
    return (v < 0LL) ? 0LL : v;
#else
    if (col.is_flex_varchar != 0u) return 0LL;
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (col.val_transform == TENZZA_AGG_VAL_VARCHAR_OCTET_LEN) {
        return static_cast<int64_t>(len);
    }
    return static_cast<int64_t>(CountUtf8CodepointsSwar(p, len));
#endif
}

__host__ __device__ inline tenzza::runtime::semantics::SignedI128 LoadNumericAsI128Fixed(
    const GaggDeviceCol &col, uint64_t row) {
    if (col.fixed_width != 0u) {
        const int64_t v = ReadNarrowedSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_I8:
        case TENZZA_DTYPE_I16:
        case TENZZA_DTYPE_I32:
        case TENZZA_DTYPE_I64:
            return tenzza::runtime::semantics::MakeI128FromI64(v);
        case TENZZA_DTYPE_U8:
            return tenzza::runtime::semantics::SignedI128{static_cast<uint64_t>(static_cast<uint8_t>(v)), 0LL};
        case TENZZA_DTYPE_U16:
            return tenzza::runtime::semantics::SignedI128{static_cast<uint64_t>(static_cast<uint16_t>(v)), 0LL};
        case TENZZA_DTYPE_U32:
            return tenzza::runtime::semantics::SignedI128{static_cast<uint64_t>(static_cast<uint32_t>(v)), 0LL};
        case TENZZA_DTYPE_U64:
            return tenzza::runtime::semantics::SignedI128{static_cast<uint64_t>(v), 0LL};
        case TENZZA_DTYPE_BOOL:
            return tenzza::runtime::semantics::SignedI128{static_cast<uint64_t>(v != 0LL), 0LL};
        default:
            return tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
        return tenzza::runtime::semantics::MakeI128FromI64(static_cast<const int8_t *>(col.data)[row]);
    case TENZZA_DTYPE_I16:
        return tenzza::runtime::semantics::MakeI128FromI64(static_cast<const int16_t *>(col.data)[row]);
    case TENZZA_DTYPE_I32:
        return tenzza::runtime::semantics::MakeI128FromI64(static_cast<const int32_t *>(col.data)[row]);
    case TENZZA_DTYPE_I64:
        return tenzza::runtime::semantics::MakeI128FromI64(static_cast<const int64_t *>(col.data)[row]);
    case TENZZA_DTYPE_U8:
        return tenzza::runtime::semantics::SignedI128{static_cast<const uint8_t *>(col.data)[row], 0LL};
    case TENZZA_DTYPE_U16:
        return tenzza::runtime::semantics::SignedI128{static_cast<const uint16_t *>(col.data)[row], 0LL};
    case TENZZA_DTYPE_U32:
        return tenzza::runtime::semantics::SignedI128{static_cast<const uint32_t *>(col.data)[row], 0LL};
    case TENZZA_DTYPE_U64:
        return tenzza::runtime::semantics::SignedI128{static_cast<const uint64_t *>(col.data)[row], 0LL};
    case TENZZA_DTYPE_BOOL:
        return tenzza::runtime::semantics::SignedI128{
            static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row] != 0u), 0LL};
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(col.data)[row];
        return tenzza::runtime::semantics::SignedI128{v.lo, v.hi};
    }
    default:
        return tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
    }
}

__host__ __device__ inline tenzza::runtime::semantics::SignedI128 LoadNumericAsI128(const GaggDeviceCol &col,
                                                                        uint64_t row) {
    if (col.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        return tenzza::runtime::semantics::MakeI128FromI64(LoadVarcharTransformedLenI64(col, row));
    }
    return LoadNumericAsI128Fixed(col, row);
}

__host__ __device__ inline double LoadNumericAsDoubleFixed(const GaggDeviceCol &col, uint64_t row) {
    if (col.fixed_width != 0u) {
        if (col.dtype == TENZZA_DTYPE_F32) return static_cast<double>(static_cast<const float *>(col.data)[row]);
        if (col.dtype == TENZZA_DTYPE_F64) return static_cast<const double *>(col.data)[row];
        const int64_t v = ReadNarrowedSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_I8:
        case TENZZA_DTYPE_I16:
        case TENZZA_DTYPE_I32:
        case TENZZA_DTYPE_I64:  return static_cast<double>(v);
        case TENZZA_DTYPE_U8:   return static_cast<double>(static_cast<uint8_t>(v));
        case TENZZA_DTYPE_U16:  return static_cast<double>(static_cast<uint16_t>(v));
        case TENZZA_DTYPE_U32:  return static_cast<double>(static_cast<uint32_t>(v));
        case TENZZA_DTYPE_U64:  return static_cast<double>(static_cast<uint64_t>(v));
        case TENZZA_DTYPE_BOOL: return (v != 0LL) ? 1.0 : 0.0;
        default:            return 0.0;
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:   return static_cast<double>(static_cast<const int8_t *>(col.data)[row]);
    case TENZZA_DTYPE_I16:  return static_cast<double>(static_cast<const int16_t *>(col.data)[row]);
    case TENZZA_DTYPE_I32:  return static_cast<double>(static_cast<const int32_t *>(col.data)[row]);
    case TENZZA_DTYPE_I64:  return static_cast<double>(static_cast<const int64_t *>(col.data)[row]);
    case TENZZA_DTYPE_U8:   return static_cast<double>(static_cast<const uint8_t *>(col.data)[row]);
    case TENZZA_DTYPE_U16:  return static_cast<double>(static_cast<const uint16_t *>(col.data)[row]);
    case TENZZA_DTYPE_U32:  return static_cast<double>(static_cast<const uint32_t *>(col.data)[row]);
    case TENZZA_DTYPE_U64:  return static_cast<double>(static_cast<const uint64_t *>(col.data)[row]);
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1.0 : 0.0;
    case TENZZA_DTYPE_F32:  return static_cast<double>(static_cast<const float *>(col.data)[row]);
    case TENZZA_DTYPE_F64:  return static_cast<const double *>(col.data)[row];
    case TENZZA_DTYPE_I128: return SignedI128ToDouble(LoadNumericAsI128Fixed(col, row));
    default:            return 0.0;
    }
}

__host__ __device__ inline double LoadNumericAsDouble(const GaggDeviceCol &col, uint64_t row) {
    if (col.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        return static_cast<double>(LoadVarcharTransformedLenI64(col, row));
    }
    return LoadNumericAsDoubleFixed(col, row);
}

__host__ __device__ inline int64_t LoadIntKeyAsI64(const GaggDeviceCol &col, uint64_t row) {
    if (col.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        return LoadVarcharTransformedLenI64(col, row);
    }
    if (col.fixed_width != 0u) {
        const int64_t v = ReadNarrowedSignedI64(col.data, col.fixed_width, row);
        return (col.dtype == TENZZA_DTYPE_BOOL) ? ((v != 0LL) ? 1LL : 0LL) : v;
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:   return static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
    case TENZZA_DTYPE_I16:  return static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
    case TENZZA_DTYPE_I32:  return static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
    case TENZZA_DTYPE_I64:  return static_cast<const int64_t *>(col.data)[row];
    case TENZZA_DTYPE_U8:   return static_cast<int64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TENZZA_DTYPE_U16:  return static_cast<int64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TENZZA_DTYPE_U32:  return static_cast<int64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TENZZA_DTYPE_U64:  return static_cast<int64_t>(static_cast<const uint64_t *>(col.data)[row]);
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1LL : 0LL;
    default:            return 0LL;
    }
}

// Unsigned total-order key for <= 64-bit fixed types (DuckDB: -Inf < finite < +Inf < NaN, -0 == +0).
__host__ __device__ inline uint64_t EncodeTotalOrderKey64Fixed(const GaggDeviceCol &col,
                                                               uint64_t row) {
    if (col.fixed_width != 0u) {
        if (col.dtype == TENZZA_DTYPE_F32) {
            return static_cast<uint64_t>(
                tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
        }
        if (col.dtype == TENZZA_DTYPE_F64) {
            return tenzza::runtime::semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
        }
        const int64_t v = ReadNarrowedSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_I8: return tenzza::expr::inlined::SignedOrderBits<uint8_t>(v);
        case TENZZA_DTYPE_I16: return tenzza::expr::inlined::SignedOrderBits<uint16_t>(v);
        case TENZZA_DTYPE_I32: return tenzza::expr::inlined::SignedOrderBits<uint32_t>(v);
        case TENZZA_DTYPE_I64: return tenzza::expr::inlined::SignedOrderBits<uint64_t>(v);
        case TENZZA_DTYPE_U8:   return static_cast<uint64_t>(static_cast<uint8_t>(v));
        case TENZZA_DTYPE_U16:  return static_cast<uint64_t>(static_cast<uint16_t>(v));
        case TENZZA_DTYPE_U32:  return static_cast<uint64_t>(static_cast<uint32_t>(v));
        case TENZZA_DTYPE_U64:  return static_cast<uint64_t>(v);
        case TENZZA_DTYPE_BOOL: return (v != 0LL) ? 1ULL : 0ULL;
        default:            return 0ULL;
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
        return tenzza::expr::inlined::SignedOrderBits<uint8_t>(static_cast<const int8_t *>(col.data)[row]);
    case TENZZA_DTYPE_I16:
        return tenzza::expr::inlined::SignedOrderBits<uint16_t>(static_cast<const int16_t *>(col.data)[row]);
    case TENZZA_DTYPE_I32:
        return tenzza::expr::inlined::SignedOrderBits<uint32_t>(static_cast<const int32_t *>(col.data)[row]);
    case TENZZA_DTYPE_I64:
        return tenzza::expr::inlined::SignedOrderBits<uint64_t>(static_cast<const int64_t *>(col.data)[row]);
    case TENZZA_DTYPE_U8:   return static_cast<const uint8_t *>(col.data)[row];
    case TENZZA_DTYPE_U16:  return static_cast<const uint16_t *>(col.data)[row];
    case TENZZA_DTYPE_U32:  return static_cast<const uint32_t *>(col.data)[row];
    case TENZZA_DTYPE_U64:  return static_cast<const uint64_t *>(col.data)[row];
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
    case TENZZA_DTYPE_F32:
        return static_cast<uint64_t>(
            tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
    default:
        return 0ULL;
    }
}

__host__ __device__ inline uint64_t EncodeTotalOrderKey64(const GaggDeviceCol &col, uint64_t row) {
    if (col.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        return static_cast<uint64_t>(LoadVarcharTransformedLenI64(col, row)) ^
               0x8000000000000000ULL;
    }
    return EncodeTotalOrderKey64Fixed(col, row);
}

// Lossless sign-preserving order keys for MIN/MAX/QUANTILE (-0.0 -> 0x7FFF..., +0.0 -> 0x8000...).
__host__ __device__ inline uint64_t EncodeSignPreservingOrderKey64Fixed(const GaggDeviceCol &col,
                                                                        uint64_t row) {
    if (col.dtype == TENZZA_DTYPE_F32) {
        return static_cast<uint64_t>(tenzza::runtime::semantics::FloatSignPreservingOrderKey(
            static_cast<const float *>(col.data)[row]));
    }
    if (col.dtype == TENZZA_DTYPE_F64) {
        return tenzza::runtime::semantics::DoubleSignPreservingOrderKey(
            static_cast<const double *>(col.data)[row]);
    }
    return EncodeTotalOrderKey64Fixed(col, row);
}

__host__ __device__ inline uint64_t EncodeSignPreservingOrderKey64(const GaggDeviceCol &col,
                                                                   uint64_t row) {
    if (col.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        return static_cast<uint64_t>(LoadVarcharTransformedLenI64(col, row)) ^
               0x8000000000000000ULL;
    }
    return EncodeSignPreservingOrderKey64Fixed(col, row);
}

__device__ inline uint64_t EncodeInlineScalarSignPreservingOrderKey64(uint8_t dtype,
                                                                               uint64_t raw) {
    if (dtype == TENZZA_DTYPE_F32) {
        return static_cast<uint64_t>(tenzza::runtime::semantics::FloatSignPreservingOrderKey(
            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(raw))));
    }
    if (dtype == TENZZA_DTYPE_F64) {
        return tenzza::runtime::semantics::DoubleSignPreservingOrderKey(
            tenzza::runtime::semantics::BitsToDouble(raw));
    }
    return tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dtype, raw);
}

__host__ __device__ inline void DecodeTotalOrderKey64(void *dst, int32_t dtype, uint64_t idx,
                                                      uint64_t key) {
    switch (dtype) {
    case TENZZA_DTYPE_I8:
        static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(tenzza::expr::inlined::SignedOrderBits<uint8_t>(key));
        break;
    case TENZZA_DTYPE_I16:
        static_cast<int16_t *>(dst)[idx] = static_cast<int16_t>(tenzza::expr::inlined::SignedOrderBits<uint16_t>(key));
        break;
    case TENZZA_DTYPE_I32:
        static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(tenzza::expr::inlined::SignedOrderBits<uint32_t>(key));
        break;
    case TENZZA_DTYPE_I64:
        static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(tenzza::expr::inlined::SignedOrderBits<uint64_t>(key));
        break;
    case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(key); break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(key); break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(key); break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[idx] = key; break;
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[idx] = (key != 0ULL) ? 1u : 0u; break;
    case TENZZA_DTYPE_F32:
        static_cast<float *>(dst)[idx] =
            tenzza::runtime::prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(key));
        break;
    case TENZZA_DTYPE_F64:
        static_cast<double *>(dst)[idx] = tenzza::runtime::prim::CanonicalOrderKeyToDouble(key);
        break;
    default:
        break;
    }
}

// Canonical float zero order keys + deterministic first-seen zero-row tag for MIN/MAX u64_b/u3:
//   0ULL = empty (all-NULL group)
//   1ULL = valid non-zero seen
//   ((kMinMaxZeroRowMax - (row & kMinMaxZeroRowMax)) << 2u) | (is_neg0 ? 3ULL : 2ULL)
//        = +/-0.0 seen at `row` (larger tag == smaller row_id -> max/AtomicMax picks first-seen).
constexpr uint64_t kMinMaxZeroRowMax = 0x3FFFFFFFFFFFFFFFULL;
constexpr uint64_t kCanonZeroF32Key = 0x80000000ULL;
constexpr uint64_t kCanonZeroF64Key = 0x8000000000000000ULL;

__host__ __device__ __forceinline__ bool IsFloatKeyDType(int32_t dtype) {
    return dtype == TENZZA_DTYPE_F32 || dtype == TENZZA_DTYPE_F64;
}

__host__ __device__ __forceinline__ bool KeysHaveFloatDType(const GaggKeySet &keys) {
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        if (IsFloatKeyDType(keys.cols[k].dtype)) return true;
    }
    return false;
}

__host__ __device__ __forceinline__ uint64_t MakeMinMaxZeroTag(uint64_t row_id, bool is_neg_zero) {
    const uint64_t inv = kMinMaxZeroRowMax - (row_id & kMinMaxZeroRowMax);
    return (inv << 2u) | (is_neg_zero ? 3ULL : 2ULL);
}

__host__ __device__ __forceinline__ uint64_t EncodeMinMaxRowTagFixed(const GaggDeviceCol &col,
                                                                     uint64_t row) {
    if (col.dtype == TENZZA_DTYPE_F32) {
        const uint32_t bits = tenzza::runtime::semantics::FloatToBits(
            static_cast<const float *>(col.data)[row]);
        if ((bits & 0x7FFFFFFFu) == 0u) {
            return MakeMinMaxZeroTag(row, (bits & 0x80000000u) != 0u);
        }
    } else if (col.dtype == TENZZA_DTYPE_F64) {
        const uint64_t bits = tenzza::runtime::semantics::DoubleToBits(
            static_cast<const double *>(col.data)[row]);
        if ((bits & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) {
            return MakeMinMaxZeroTag(row, (bits & 0x8000000000000000ULL) != 0ULL);
        }
    }
    return 1ULL;
}

__host__ __device__ __forceinline__ uint64_t EncodeMinMaxRowTag(const GaggDeviceCol &col,
                                                                uint64_t row) {
    if (col.val_transform != TENZZA_AGG_VAL_IDENTITY) return 1ULL;
    return EncodeMinMaxRowTagFixed(col, row);
}

__host__ __device__ __forceinline__ uint64_t EncodeInlineScalarMinMaxTag(uint8_t dtype,
                                                                         uint64_t raw,
                                                                         uint64_t row) {
    if (dtype == TENZZA_DTYPE_F32) {
        const uint32_t bits = static_cast<uint32_t>(raw);
        if ((bits & 0x7FFFFFFFu) == 0u) {
            return MakeMinMaxZeroTag(row, (bits & 0x80000000u) != 0u);
        }
    } else if (dtype == TENZZA_DTYPE_F64) {
        if ((raw & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) {
            return MakeMinMaxZeroTag(row, (raw & 0x8000000000000000ULL) != 0ULL);
        }
    }
    return 1ULL;
}

__host__ __device__ __forceinline__ void DecodeMinMaxOrderKey64(void *dst, int32_t dtype,
                                                                uint64_t idx, uint64_t key,
                                                                uint64_t tag) {
    if (tag >= 2ULL && (tag & 1ULL) != 0ULL) {
        if (dtype == TENZZA_DTYPE_F32 && key == kCanonZeroF32Key) {
            static_cast<float *>(dst)[idx] =
                tenzza::runtime::semantics::BitsToFloat(0x80000000u);
            return;
        }
        if (dtype == TENZZA_DTYPE_F64 && key == kCanonZeroF64Key) {
            static_cast<double *>(dst)[idx] =
                tenzza::runtime::semantics::BitsToDouble(0x8000000000000000ULL);
            return;
        }
    }
    DecodeTotalOrderKey64(dst, dtype, idx, key);
}

} // namespace tenzza::agg
