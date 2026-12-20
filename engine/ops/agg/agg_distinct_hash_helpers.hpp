// SPDX-License-Identifier: Apache-2.0
// Shared 128-bit streaming hash helpers and cross-TU entry declarations for
// LocalDict and L2-partitioned GPU COUNT(DISTINCT) execution engines.
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"
#include "runtime/workspace_policy.hpp"

namespace tenzza::agg {

inline constexpr uint32_t kFastDistMinParts = 16u;
inline constexpr uint32_t kFastDistMaxParts = 512u;
inline constexpr uint32_t kFastDistMaxHistBlocks = 1024u;
inline constexpr uint32_t kLocalDictNonLdFlag = 0x80000000u;

inline bool FastDistSyncStream(hipStream_t stream) {
    return !HipFail(hipStreamSynchronize(stream));
}

// ---------------------------------------------------------------------------
// Exact Encoding-Invariant 128-bit Streaming VARCHAR Fingerprint
// ---------------------------------------------------------------------------

struct StreamHash128 {
    uint64_t s0 = 0x243F6A8885A308D3ULL;
    uint64_t s1 = 0x9E3779B97F4A7C15ULL;
    uint64_t pending = 0ULL;
    uint32_t pbytes = 0u;
    uint32_t total_len = 0u;

    __device__ inline void MixWord(uint64_t w) {
        s0 = SplitMix64(s0 ^ w);
        s1 = SplitMix64(s1 ^ (w * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL));
    }

    __device__ inline void PushByte(uint8_t b) {
        pending |= static_cast<uint64_t>(b) << (pbytes * 8u);
        ++pbytes;
        ++total_len;
        if (pbytes == 8u) {
            MixWord(pending);
            pending = 0ULL;
            pbytes = 0u;
        }
    }

    __device__ inline void PushBytes(const uint8_t *p, uint32_t n) {
        uint32_t i = 0u;
        while (i < n && pbytes != 0u) PushByte(p[i++]);
        while (i + 8u <= n) {
            uint64_t w = 0ULL;
            if ((reinterpret_cast<uintptr_t>(p + i) & 7u) == 0u) {
                w = *reinterpret_cast<const uint64_t *>(p + i);
            } else {
#pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    w |= static_cast<uint64_t>(p[i + k]) << (k * 8u);
                }
            }
            MixWord(w);
            i += 8u;
            total_len += 8u;
        }
        while (i < n) PushByte(p[i++]);
    }

    __device__ inline void Finish(uint64_t &h_a, uint64_t &h_b) const {
        uint64_t a = s0;
        uint64_t b = s1;
        if (pbytes != 0u) {
            a = SplitMix64(a ^ pending);
            b = SplitMix64(b ^ (pending * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL));
        }
        const uint64_t lmix = static_cast<uint64_t>(total_len) * 0xD1B54A32D192ED03ULL;
        h_a = SplitMix64(a ^ lmix ^ (b >> 17u));
        h_b = SplitMix64(b ^ (lmix * 0x94D049BB133111EBULL) ^ (a << 13u));
        if (h_a == 0ULL && h_b == 0ULL) h_a = 1ULL;
    }
};

__device__ inline bool HashVarcharRow128Dev(const GaggDeviceCol &col, uint32_t row, uint64_t &h_a,
                                            uint64_t &h_b) {
    if (col.is_flex_varchar != 0u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp =
            tenzza::storage::internal::ReadFlexStrRowDev(col.d_flex->flex, row, sym, slen);
        if (sp.is_null != 0u) return false;
        StreamHash128 h{};
        if (sp.is_fsst == 0u) {
            if (sp.len > 0u) h.PushBytes(sp.ptr, sp.len);
        } else {
            for (uint32_t i = 0u; i < sp.len;) {
                const uint8_t c = sp.ptr[i];
                if (c == 255u) {
                    if (i + 1u < sp.len) {
                        h.PushByte(sp.ptr[i + 1u]);
                        i += 2u;
                    } else {
                        break;
                    }
                } else {
                    const uint32_t L = static_cast<uint32_t>(slen[c]);
                    uint64_t w = sym[c];
                    for (uint32_t k = 0u; k < L; ++k) {
                        h.PushByte(static_cast<uint8_t>(w & 0xFFu));
                        w >>= 8u;
                    }
                    ++i;
                }
            }
        }
        h.Finish(h_a, h_b);
        return true;
    }
    if (!ColRowValid(col, row)) return false;
    const uint8_t *ptr = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, ptr, len);
    StreamHash128 h{};
    if (len > 0u) h.PushBytes(ptr, len);
    h.Finish(h_a, h_b);
    return true;
}

// Fast ephemeral-dict-aware Mode-3 fingerprint (64-bit encoding-invariant hash + exact decoded
// byte length). Reuses precomputed d_ephemeral_dict_h64 on LocalDict segments in O(1) without
// reading string bytes, and computes the bit-exact FastHashBytes64Exact / FsstHashBytes64WithLen
// hash on FSST / flat segments of the same column.
template <bool kNeedLen>
__device__ inline bool HashVarcharRowFastMode3Dev(const GaggDeviceCol &col, uint32_t row,
                                                  const uint32_t *d_ld_prefix,
                                                  const uint64_t *d_ld_canon_len,
                                                  uint64_t &k0_out, uint64_t &k1_out,
                                                  uint32_t &seg_hint) {
    if (col.is_flex_varchar == 1u && col.d_flex != nullptr &&
        (col.d_flex->d_ephemeral_dict_h64 != nullptr || d_ld_canon_len != nullptr)) {
        const auto &fref = *col.d_flex;
        const auto &vn = fref.flex.vn;
        const uint32_t er = (fref.flex.d_row_ids != nullptr) ? fref.flex.d_row_ids[row] : row;
        uint32_t r_in_seg = 0u;
        uint32_t seg_idx = seg_hint;
        if (seg_idx < vn.num_segs &&
            static_cast<uint64_t>(er) >= vn.d_segs[seg_idx].row_start &&
            static_cast<uint64_t>(er) <
                vn.d_segs[seg_idx].row_start + static_cast<uint64_t>(vn.d_segs[seg_idx].row_count)) {
            r_in_seg = static_cast<uint32_t>(static_cast<uint64_t>(er) - vn.d_segs[seg_idx].row_start);
        } else {
            seg_idx = tenzza::storage::internal::FindVNativeSegDev(vn, er, r_in_seg);
            seg_hint = seg_idx;
        }
        if (seg_idx == 0xFFFFFFFFu) return false;
        uint32_t code = 0u;
        bool is_null = true;
        if (TryReadVNativeLocalDictFromSeg(vn, seg_idx, r_in_seg, code, is_null)) {
            if (is_null) return false;
            const bool has_eph =
                (fref.d_ephemeral_dict_h64 != nullptr && seg_idx < fref.ephemeral_num_segs &&
                 fref.d_ephemeral_seg_dict_base[seg_idx] != 0xFFFFFFFFu);
            if (has_eph) {
                k0_out = fref.d_ephemeral_dict_h64[fref.d_ephemeral_seg_dict_base[seg_idx] + code];
                if constexpr (kNeedLen) {
                    k1_out = (d_ld_canon_len != nullptr && d_ld_prefix != nullptr)
                                 ? d_ld_canon_len[d_ld_prefix[seg_idx] + code]
                                 : static_cast<uint64_t>(
                                       ReadVNativeLocalDictSpanByCode(vn, seg_idx, code).len);
                }
                return true;
            }
            const auto sp = ReadVNativeLocalDictSpanByCode(vn, seg_idx, code);
            if (sp.is_null != 0u) return false;
            k0_out = (sp.len == 0u) ? 0xBF58476D1CE4E5B9ULL : FastHashBytes64Exact(sp.ptr, sp.len);
            if constexpr (kNeedLen) {
                k1_out = (d_ld_canon_len != nullptr && d_ld_prefix != nullptr)
                             ? d_ld_canon_len[d_ld_prefix[seg_idx] + code]
                             : static_cast<uint64_t>(sp.len);
            }
            return true;
        }
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp =
            tenzza::storage::internal::ReadVNativeSegRowDev(vn, seg_idx, r_in_seg, sym, slen);
        if (sp.is_null != 0u) return false;
        if (sp.is_fsst == 0u) {
            k0_out = (sp.len == 0u) ? 0xBF58476D1CE4E5B9ULL : FastHashBytes64Exact(sp.ptr, sp.len);
            k1_out = static_cast<uint64_t>(sp.len);
            return true;
        }
        const uint32_t dlen = tenzza::tl::FsstMeasureLen(sp.ptr, 0u, sp.len, slen);
        k0_out = (dlen == 0u) ? 0xBF58476D1CE4E5B9ULL
                              : tenzza::tl::FsstHashBytes64WithLen(sp.ptr, 0u, sp.len, sym, slen, dlen);
        k1_out = static_cast<uint64_t>(dlen);
        return true;
    }
    return HashVarcharRow128Dev(col, row, k0_out, k1_out);
}

// Fast Mode-3 byte-exact equality with O(1) same-segment LocalDict code match and length guard
// before any FSST decode or full byte comparison.
__device__ inline bool FastDistVarcharRowsEqual(const GaggDeviceCol &col, uint32_t row_a,
                                                uint32_t row_b) {
    if (row_a == row_b) return true;
    if (col.is_flex_varchar == 0u) {
        const uint8_t *pa = nullptr;
        const uint8_t *pb = nullptr;
        uint32_t la = 0u;
        uint32_t lb = 0u;
        GetVarcharSpan(col, row_a, pa, la);
        GetVarcharSpan(col, row_b, pb, lb);
        if (la != lb) return false;
        return la == 0u || tenzza::storage::internal::BytesEqUnaligned(pa, pb, la);
    }
    if (col.is_flex_varchar == 1u && col.d_flex != nullptr &&
        col.d_flex->flex.d_row_ids == nullptr &&
        col.d_flex->d_ephemeral_dict_h64 != nullptr) {
        const auto &vn = col.d_flex->flex.vn;
        uint32_t ra = 0u;
        uint32_t rb = 0u;
        const uint32_t seg_a = tenzza::storage::internal::FindVNativeSegDev(vn, row_a, ra);
        const uint32_t seg_b = tenzza::storage::internal::FindVNativeSegDev(vn, row_b, rb);
        if (seg_a == 0xFFFFFFFFu || seg_b == 0xFFFFFFFFu) return seg_a == seg_b;
        if (seg_a == seg_b) {
            uint32_t ca = 0u;
            uint32_t cb = 0u;
            bool na = false;
            bool nb = false;
            if (TryReadVNativeLocalDictFromSeg(vn, seg_a, ra, ca, na) &&
                TryReadVNativeLocalDictFromSeg(vn, seg_b, rb, cb, nb)) {
                if (na != nb) return false;
                if (na || ca == cb) return true;
                const auto sp_a = ReadVNativeLocalDictSpanByCode(vn, seg_a, ca);
                const auto sp_b = ReadVNativeLocalDictSpanByCode(vn, seg_b, cb);
                if (sp_a.len != sp_b.len) return false;
                return sp_a.len == 0u ||
                       tenzza::storage::internal::BytesEqUnaligned(sp_a.ptr, sp_b.ptr, sp_a.len);
            }
        }
        const uint64_t *sym_a = nullptr;
        const uint8_t *slen_a = nullptr;
        const uint64_t *sym_b = nullptr;
        const uint8_t *slen_b = nullptr;
        const auto sp_a = tenzza::storage::internal::ReadVNativeSegRowDev(vn, seg_a, ra, sym_a, slen_a);
        const auto sp_b = tenzza::storage::internal::ReadVNativeSegRowDev(vn, seg_b, rb, sym_b, slen_b);
        if (sp_a.is_null != sp_b.is_null) return false;
        if (sp_a.is_null != 0u) return true;
        if (sp_a.is_fsst == 0u && sp_b.is_fsst == 0u) {
            if (sp_a.len != sp_b.len) return false;
            return sp_a.len == 0u ||
                   tenzza::storage::internal::BytesEqUnaligned(sp_a.ptr, sp_b.ptr, sp_a.len);
        }
        const uint32_t la =
            (sp_a.is_fsst != 0u) ? tenzza::tl::FsstMeasureLen(sp_a.ptr, 0u, sp_a.len, slen_a) : sp_a.len;
        const uint32_t lb =
            (sp_b.is_fsst != 0u) ? tenzza::tl::FsstMeasureLen(sp_b.ptr, 0u, sp_b.len, slen_b) : sp_b.len;
        if (la != lb) return false;
        if (la == 0u) return true;
        return tenzza::tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b) == 0;
    }
    return VarcharRowsEqual(col, row_a, row_b);
}

// Cross-TU entry points implemented in agg_distinct_localdict.hip and agg_distinct_partitioned.hip.
void LaunchFastDistExtractPartOffsets(hipStream_t stream, uint32_t grid,
                                      const uint32_t *d_block_off, uint32_t num_parts,
                                      uint32_t num_blocks, uint32_t *d_part_off);

int32_t TryRunLocalDictBitsetDistinct(hipStream_t stream, uint8_t *h_meta,
                                      const GaggAggDesc &agg, const uint64_t *d_global_filter,
                                      const uint32_t *d_row_ids_or_null, const uint32_t *d_row_gids,
                                      uint64_t num_rows, uint64_t num_groups,
                                      uint64_t *d_distinct_counts_out,
                                      ScratchBudgetTracker &tracker, bool &done_out);

int32_t RunLdPartitionedDedupCanon(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
    const tenzza::storage::internal::VNativeColView &vn_view, const uint32_t *d_ld_prefix,
    uint32_t num_segs, uint32_t total_entries, uint64_t num_rows, uint64_t scratch_cap,
    uint32_t *d_ctrl, uint64_t *d_ld_canon_len, ScratchBudgetTracker &tracker, bool &ok_out);

int32_t TryRunFastPartitionedDistinct(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
                                      const uint64_t *d_global_filter,
                                      const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                      uint64_t num_groups, uint64_t *d_counts_out,
                                      ScratchBudgetTracker &tracker, bool &done_out);

} // namespace tenzza::agg
