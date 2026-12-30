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

// Fused d_row_slots -> d_slot_gid[sl] lookup helper (zero overhead when d_slot_gid_or_null == nullptr).
__device__ __forceinline__ uint32_t ResolveDistinctRowGid(const uint32_t *d_row_gids_or_null,
                                                          const uint32_t *d_slot_gid_or_null,
                                                          uint64_t idx) {
    if (d_row_gids_or_null == nullptr) return 0u;
    const uint32_t raw = StreamLoadU32(&d_row_gids_or_null[idx]);
    if (d_slot_gid_or_null == nullptr) return raw;
    return (raw == kEmptyRowId) ? kInvalidGroupId : ReadOnlyLoadU32(&d_slot_gid_or_null[raw]);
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

    __device__ inline void PushSymbol(uint64_t w, uint32_t L) {
        if (L == 0u) return;
        if (L > 8u) L = 8u;
        if (L < 8u) w &= (1ULL << (L << 3u)) - 1ULL;
        pending |= (w << (pbytes << 3u));
        total_len += L;
        if (pbytes + L >= 8u) {
            MixWord(pending);
            const uint32_t consumed = 8u - pbytes;
            pending = (consumed < 8u && consumed < L) ? (w >> (consumed << 3u)) : 0ULL;
            pbytes = L - consumed;
        } else {
            pbytes += L;
        }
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
        if (h_a == 0ULL) h_a = 1ULL;
    }
};

__device__ inline bool HashVarcharRow128WithHintDev(const GaggDeviceCol &col, uint32_t row,
                                                    uint64_t &h_a, uint64_t &h_b,
                                                    uint32_t &seg_hint) {
    if (col.is_flex_varchar != 0u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        tenzza::tl::VarcharNativeRowSpan sp{};
        const auto &fref = *col.d_flex;
        if (col.is_flex_varchar == 1u && fref.flex.kind == 1) {
            const auto &vn = fref.flex.vn;
            uint64_t er = static_cast<uint64_t>(row);
            if (fref.flex.d_row_ids != nullptr) {
                const int32_t mapped = fref.flex.d_row_ids[row];
                if (mapped < 0) return false;
                er = static_cast<uint64_t>(mapped);
            }
            uint32_t r_in_seg = 0u;
            uint32_t seg_idx = seg_hint;
            bool hit = false;
            if (seg_idx < vn.num_segs) {
                const auto &s0 = vn.d_segs[seg_idx];
                if (er >= s0.row_start && er < s0.row_start + static_cast<uint64_t>(s0.row_count)) {
                    r_in_seg = static_cast<uint32_t>(er - s0.row_start);
                    hit = true;
                } else if (seg_idx + 1u < vn.num_segs) {
                    const auto &s1 = vn.d_segs[seg_idx + 1u];
                    if (er >= s1.row_start &&
                        er < s1.row_start + static_cast<uint64_t>(s1.row_count)) {
                        ++seg_idx;
                        r_in_seg = static_cast<uint32_t>(er - s1.row_start);
                        hit = true;
                    }
                }
            }
            if (!hit) {
                seg_idx = tenzza::storage::internal::FindVNativeSegDev(vn, er, r_in_seg);
                if (seg_idx == 0xFFFFFFFFu) return false;
            }
            seg_hint = seg_idx;
            sp = tenzza::storage::internal::ReadVNativeSegRowDev(vn, seg_idx, r_in_seg, sym, slen);
        } else {
            sp = ReadGaggFlexStrRowDev(fref, row, sym, slen);
        }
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
                    h.PushSymbol(sym[c], static_cast<uint32_t>(slen[c]));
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

__device__ inline bool HashVarcharRow128Dev(const GaggDeviceCol &col, uint32_t row, uint64_t &h_a,
                                            uint64_t &h_b) {
    uint32_t seg_hint = 0xFFFFFFFFu;
    return HashVarcharRow128WithHintDev(col, row, h_a, h_b, seg_hint);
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
        uint64_t er = static_cast<uint64_t>(row);
        if (fref.flex.d_row_ids != nullptr) {
            const int32_t mapped = fref.flex.d_row_ids[row];
            if (mapped < 0) return false;
            er = static_cast<uint64_t>(mapped);
        }
        uint32_t r_in_seg = 0u;
        uint32_t seg_idx = seg_hint;
        bool seg_hit = false;
        if (seg_idx < vn.num_segs) {
            const auto &s0 = vn.d_segs[seg_idx];
            if (er >= s0.row_start && er < s0.row_start + static_cast<uint64_t>(s0.row_count)) {
                r_in_seg = static_cast<uint32_t>(er - s0.row_start);
                seg_hit = true;
            } else if (seg_idx + 1u < vn.num_segs) {
                const auto &s1 = vn.d_segs[seg_idx + 1u];
                if (er >= s1.row_start && er < s1.row_start + static_cast<uint64_t>(s1.row_count)) {
                    ++seg_idx;
                    r_in_seg = static_cast<uint32_t>(er - s1.row_start);
                    seg_hit = true;
                }
            }
        }
        if (!seg_hit) {
            seg_idx = tenzza::storage::internal::FindVNativeSegDev(vn, er, r_in_seg);
        }
        seg_hint = seg_idx;
        if (seg_idx == 0xFFFFFFFFu) return false;
        uint32_t code = 0u;
        bool is_null = true;
        if (TryReadVNativeLocalDictFromSeg(vn, seg_idx, r_in_seg, code, is_null)) {
            if (is_null) return false;
            if (IsSingleSegUniqueDictFsstDev(vn, seg_idx)) {
                k0_out = SplitMix64(static_cast<uint64_t>(code));
                if (k0_out == 0ULL) k0_out = 1ULL;
                if constexpr (kNeedLen) k1_out = static_cast<uint64_t>(code);
                return true;
            }
            const bool has_eph =
                (fref.d_ephemeral_dict_h64 != nullptr && seg_idx < fref.ephemeral_num_segs &&
                 fref.d_ephemeral_seg_dict_base[seg_idx] != 0xFFFFFFFFu);
            if (has_eph) {
                k0_out = fref.d_ephemeral_dict_h64[fref.d_ephemeral_seg_dict_base[seg_idx] + code];
                if (k0_out == 0ULL) k0_out = 1ULL;
                if constexpr (kNeedLen) {
                    if (d_ld_canon_len != nullptr && d_ld_prefix != nullptr) {
                        k1_out = d_ld_canon_len[d_ld_prefix[seg_idx] + code];
                    } else {
                        const uint64_t *sym_c = nullptr;
                        const uint8_t *slen_c = nullptr;
                        const auto sp_c =
                            ReadVNativeDictSpanByCodeWithSym(vn, seg_idx, code, sym_c, slen_c);
                        k1_out = static_cast<uint64_t>(
                            (sp_c.is_fsst != 0u)
                                ? tenzza::tl::FsstMeasureLen(sp_c.ptr, 0u, sp_c.len, slen_c)
                                : sp_c.len);
                    }
                }
                return true;
            }
            const uint64_t *sym_c = nullptr;
            const uint8_t *slen_c = nullptr;
            const auto sp = ReadVNativeDictSpanByCodeWithSym(vn, seg_idx, code, sym_c, slen_c);
            if (sp.is_null != 0u) return false;
            if (sp.is_fsst != 0u) {
                const uint32_t dlen = tenzza::tl::FsstMeasureLen(sp.ptr, 0u, sp.len, slen_c);
                k0_out = (dlen == 0u)
                             ? 0xBF58476D1CE4E5B9ULL
                             : tenzza::tl::FsstHashBytes64WithLen(sp.ptr, 0u, sp.len, sym_c, slen_c,
                                                                  dlen);
                if (k0_out == 0ULL) k0_out = 1ULL;
                if constexpr (kNeedLen) {
                    k1_out = (d_ld_canon_len != nullptr && d_ld_prefix != nullptr)
                                 ? d_ld_canon_len[d_ld_prefix[seg_idx] + code]
                                 : static_cast<uint64_t>(dlen);
                }
                return true;
            }
            k0_out = (sp.len == 0u) ? 0xBF58476D1CE4E5B9ULL : FastHashBytes64Exact(sp.ptr, sp.len);
            if (k0_out == 0ULL) k0_out = 1ULL;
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
            if (k0_out == 0ULL) k0_out = 1ULL;
            k1_out = static_cast<uint64_t>(sp.len);
            return true;
        }
        const uint32_t dlen = tenzza::tl::FsstMeasureLen(sp.ptr, 0u, sp.len, slen);
        k0_out = (dlen == 0u) ? 0xBF58476D1CE4E5B9ULL
                              : tenzza::tl::FsstHashBytes64WithLen(sp.ptr, 0u, sp.len, sym, slen, dlen);
        if (k0_out == 0ULL) k0_out = 1ULL;
        k1_out = static_cast<uint64_t>(dlen);
        return true;
    }
    return HashVarcharRow128WithHintDev(col, row, k0_out, k1_out, seg_hint);
}

// Fast Mode-3 byte-exact equality with O(1) same-segment LocalDict code match and sound
// same-symbol-table FSST compressed-byte equality fast path before full streaming compare.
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
    if (col.is_flex_varchar == 1u && col.d_flex != nullptr && col.d_flex->flex.kind == 1) {
        const auto &fc = col.d_flex->flex;
        uint64_t abs_a = static_cast<uint64_t>(row_a);
        uint64_t abs_b = static_cast<uint64_t>(row_b);
        const bool ok_a = RemapFlexStrRow(fc, abs_a);
        const bool ok_b = RemapFlexStrRow(fc, abs_b);
        if (!ok_a || !ok_b) return ok_a == ok_b;
        if (abs_a == abs_b) return true;
        const auto &vn = fc.vn;
        uint32_t ra = 0u;
        uint32_t rb = 0u;
        const uint32_t seg_a = tenzza::storage::internal::FindVNativeSegDev(vn, abs_a, ra);
        if (seg_a == 0xFFFFFFFFu) {
            const uint32_t seg_b_chk = tenzza::storage::internal::FindVNativeSegDev(vn, abs_b, rb);
            return seg_b_chk == 0xFFFFFFFFu;
        }
        uint32_t seg_b = seg_a;
        const auto &sa_desc = vn.d_segs[seg_a];
        if (abs_b >= sa_desc.row_start &&
            abs_b < sa_desc.row_start + static_cast<uint64_t>(sa_desc.row_count)) {
            rb = static_cast<uint32_t>(abs_b - sa_desc.row_start);
        } else {
            seg_b = tenzza::storage::internal::FindVNativeSegDev(vn, abs_b, rb);
            if (seg_b == 0xFFFFFFFFu) return false;
        }
        if (seg_a == seg_b && tenzza::storage::IsDictSeg(sa_desc)) {
            uint32_t ca = 0u;
            uint32_t cb = 0u;
            bool na = false;
            bool nb = false;
            if (TryReadVNativeLocalDictFromSeg(vn, seg_a, ra, ca, na) &&
                TryReadVNativeLocalDictFromSeg(vn, seg_b, rb, cb, nb)) {
                if (na != nb) return false;
                if (na || ca == cb) return true;
                if (IsSingleSegUniqueDictFsstDev(vn, seg_a)) return false;
                if (tenzza::storage::IsLocalDictSeg(sa_desc)) {
                    const auto sp_a = ReadVNativeLocalDictSpanByCode(vn, seg_a, ca);
                    const auto sp_b = ReadVNativeLocalDictSpanByCode(vn, seg_b, cb);
                    if (sp_a.len != sp_b.len) return false;
                    return sp_a.len == 0u ||
                           tenzza::storage::internal::BytesEqUnaligned(sp_a.ptr, sp_b.ptr, sp_a.len);
                }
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
        // Sound fast path: identical FSST symbol table + identical compressed bytes guarantees
        // identical decoded plaintext. Mismatched compressed bytes fall through to exact compare.
        if (sp_a.is_fsst != 0u && sp_b.is_fsst != 0u && sym_a == sym_b && slen_a == slen_b &&
            sp_a.len == sp_b.len &&
            (sp_a.len == 0u ||
             tenzza::storage::internal::BytesEqUnaligned(sp_a.ptr, sp_b.ptr, sp_a.len))) {
            return true;
        }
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

struct Fixed64NdvSampleResult {
    uint32_t valid_count = 0u;
    uint32_t unique_count = 0u;
    uint32_t ge2_count = 0u;
    uint32_t saturated = 0u;
    uint64_t est_ndv = 0ULL;
};

bool SampleFixed64DistinctNdv(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
                              const uint64_t *d_global_filter, const uint32_t *d_row_ids_or_null,
                              const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                              uint64_t num_groups, ScratchBudgetTracker &tracker,
                              Fixed64NdvSampleResult &out,
                              const uint32_t *d_slot_gid_or_null = nullptr);

int32_t TryRunFastPartitionedDistinct(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
                                      const uint64_t *d_global_filter,
                                      const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                      uint64_t num_groups, uint64_t *d_counts_out,
                                      ScratchBudgetTracker &tracker, bool &done_out,
                                      const uint32_t *d_slot_gid_or_null = nullptr);

} // namespace tenzza::agg
