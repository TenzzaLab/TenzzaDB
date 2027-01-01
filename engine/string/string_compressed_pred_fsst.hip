// SPDX-License-Identifier: Apache-2.0
// Resident Native Compressed (LocalDict SWAR/Entry/Broadcast, SMEM-FSST,
// Uncompressed) kernels, S1 LocalDict weighted predicate counter, and
// multi-predicate bitmask evaluation.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "common/hash_and_keys/hash_primitives.hpp"
#include "storage/block_fsst_sym_cache.hpp"
#include "string/string_compressed_fsst_dev.hpp"

namespace tenzza::string::s1 {
namespace {

__host__ __device__ __forceinline__ bool IsSortedLexRangePred(int32_t op_kind,
                                                              const CompiledPatternDev &cp) {
    if (cp.case_insensitive != 0u || cp.has_wildcard != 0u) return false;
    if (op_kind >= TENZZA_STR_OP_EQ && op_kind <= TENZZA_STR_OP_GE) {
        return cp.total_len > 0u;
    }
    if (op_kind == TENZZA_STR_OP_PREFIX ||
        (op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT && cp.num_segments == 1u &&
         cp.anchored_start != 0u && cp.anchored_end == 0u)) {
        return true;
    }
    return false;
}

__device__ __forceinline__ int CompareBytesLex(const uint8_t *a, uint32_t la,
                                               const uint8_t *b, uint32_t lb) {
    const uint32_t m = (la < lb) ? la : lb;
    for (uint32_t i = 0u; i < m; ++i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    if (la != lb) return (la < lb) ? -1 : 1;
    return 0;
}

__device__ __forceinline__ void ComputeSortedLexCodeRange(
    const tenzza::storage::VNativeDictSegView &sv, uint32_t num_entries, int32_t op_kind,
    const CompiledPatternDev &cp, uint32_t &lo_out, uint32_t &hi_out, uint32_t &inv_out) {
    inv_out = 0u;
    if (num_entries <= 1u) {
        lo_out = 1u;
        hi_out = 1u;
        return;
    }
    const bool is_order = (op_kind >= TENZZA_STR_OP_EQ && op_kind <= TENZZA_STR_OP_GE);
    const uint8_t *pat = (cp.d_pat != nullptr) ? (is_order ? cp.d_pat : (cp.d_pat + cp.seg_offsets[0])) : nullptr;
    const uint32_t plen = is_order ? cp.total_len : cp.seg_lengths[0];
    if (!is_order && plen == 0u) {
        lo_out = 1u;
        hi_out = num_entries;
        inv_out = (cp.negated != 0u) ? 1u : 0u;
        return;
    }
    // lower_bound: first code in [1, num_entries) with entry >= pat
    uint32_t lo = 1u, hi = num_entries;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const auto sp = sv.ReadEntryRaw(mid);
        if (!sp.is_null && CompareBytesLex(sp.ptr, sp.len, pat, plen) < 0) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    const uint32_t lb = lo;
    if (!is_order) {
        // Monotone prefix upper bound on [lb, num_entries): entry >= pat && starts_with(pat)
        uint32_t ulo = lb, uhi = num_entries;
        while (ulo < uhi) {
            const uint32_t mid = ulo + ((uhi - ulo) >> 1u);
            const auto sp = sv.ReadEntryRaw(mid);
            bool match_pref = (!sp.is_null && sp.len >= plen);
            for (uint32_t i = 0u; match_pref && i < plen; ++i) {
                if (sp.ptr[i] != pat[i]) match_pref = false;
            }
            if (match_pref) ulo = mid + 1u;
            else uhi = mid;
        }
        lo_out = lb;
        hi_out = ulo;
        inv_out = (cp.negated != 0u) ? 1u : 0u;
        return;
    }
    if (op_kind == TENZZA_STR_OP_LT) {
        lo_out = 1u;
        hi_out = lb;
        return;
    }
    if (op_kind == TENZZA_STR_OP_GE) {
        lo_out = lb;
        hi_out = num_entries;
        return;
    }
    // upper_bound: first code in [lb, num_entries) with entry > pat
    uint32_t ulo = lb, uhi = num_entries;
    while (ulo < uhi) {
        const uint32_t mid = ulo + ((uhi - ulo) >> 1u);
        const auto sp = sv.ReadEntryRaw(mid);
        if (!sp.is_null && CompareBytesLex(sp.ptr, sp.len, pat, plen) <= 0) {
            ulo = mid + 1u;
        } else {
            uhi = mid;
        }
    }
    const uint32_t ub = ulo;
    if (op_kind == TENZZA_STR_OP_EQ) {
        lo_out = lb;
        hi_out = ub;
    } else if (op_kind == TENZZA_STR_OP_NEQ) {
        lo_out = lb;
        hi_out = ub;
        inv_out = 1u;
    } else if (op_kind == TENZZA_STR_OP_LE) {
        lo_out = 1u;
        hi_out = ub;
    } else { // TENZZA_STR_OP_GT
        lo_out = ub;
        hi_out = num_entries;
    }
}

constexpr uint32_t kFsstEncLitMaxPlain = 64u;
constexpr uint32_t kFsstEncLitMaxCoded = 128u;

__device__ __forceinline__ void BuildFsstLiteralEncInSmem(
    const uint64_t *s_sym, const uint8_t *s_slen, int32_t op_kind, const CompiledPatternDev &cp,
    uint8_t *out_enc, uint32_t &out_len, uint64_t &out_hash, uint32_t &out_plain_len,
    uint8_t &out_mode) {
    out_mode = 0u;
    out_len = 0u;
    out_hash = 0ULL;
    out_plain_len = 0u;
    if (cp.case_insensitive != 0u || cp.has_wildcard != 0u || cp.d_pat == nullptr) return;
    uint8_t mode = 0u;
    const uint8_t *pat = nullptr;
    uint32_t plen = 0u;
    if (op_kind == TENZZA_STR_OP_EQ || op_kind == TENZZA_STR_OP_NEQ) {
        pat = cp.d_pat;
        plen = cp.total_len;
        mode = (op_kind == TENZZA_STR_OP_EQ) ? 1u : 2u;
    } else if (op_kind == TENZZA_STR_OP_PREFIX ||
               (op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT && cp.num_segments == 1u &&
                cp.anchored_start != 0u && cp.anchored_end == 0u)) {
        pat = cp.d_pat + cp.seg_offsets[0];
        plen = cp.seg_lengths[0];
        mode = (cp.negated != 0u) ? 4u : 3u;
    }
    if (mode == 0u || plen == 0u || plen > kFsstEncLitMaxPlain) return;
    uint32_t pos = 0u;
    uint32_t elen = 0u;
    while (pos < plen) {
        const uint32_t rem = plen - pos;
        uint32_t best_l = 0u;
        uint8_t best_c = 0u;
        for (uint32_t c = 0u; c < 255u; ++c) {
            const uint32_t sl = static_cast<uint32_t>(s_slen[c]);
            if (sl <= best_l || sl > rem || sl > 8u) continue;
            const uint64_t sw = s_sym[c];
            bool ok = true;
            for (uint32_t j = 0u; j < sl; ++j) {
                if (static_cast<uint8_t>((sw >> (j << 3u)) & 0xFFu) != pat[pos + j]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                best_l = sl;
                best_c = static_cast<uint8_t>(c);
                if (best_l == 8u || best_l == rem) break;
            }
        }
        if (best_l > 0u) {
            if (elen + 1u > kFsstEncLitMaxCoded) return;
            out_enc[elen++] = best_c;
            pos += best_l;
        } else {
            if (elen + 2u > kFsstEncLitMaxCoded) return;
            out_enc[elen++] = 255u;
            out_enc[elen++] = pat[pos++];
        }
    }
    out_len = elen;
    out_hash = tenzza::common::hash::HashBytes64(out_enc, elen);
    out_plain_len = plen;
    out_mode = mode;
}

__device__ __forceinline__ bool EvalFsstEncodedFastPath(
    const uint8_t *cptr, uint32_t clen, uint32_t plain_len, const uint8_t *enc_pat,
    uint32_t enc_len, uint64_t enc_hash, uint8_t enc_mode, bool &res_out) {
    if (enc_mode == 0u) return false;
    if (enc_mode == 1u || enc_mode == 2u) {
        if (clen == enc_len && clen > 0u &&
            tenzza::common::hash::HashBytes64(cptr, clen) == enc_hash) {
            bool eq = true;
            for (uint32_t i = 0u; i < clen; ++i) {
                if (cptr[i] != enc_pat[i]) { eq = false; break; }
            }
            if (eq) {
                res_out = (enc_mode == 1u);
                return true;
            }
        }
        if ((static_cast<uint64_t>(clen) << 3u) < static_cast<uint64_t>(plain_len) ||
            clen > (plain_len << 1u)) {
            res_out = (enc_mode == 2u);
            return true;
        }
        return false;
    }
    // PREFIX (3) / NOT PREFIX (4)
    if (clen >= enc_len && enc_len > 0u &&
        tenzza::common::hash::HashBytes64(cptr, enc_len) == enc_hash) {
        bool eq = true;
        for (uint32_t i = 0u; i < enc_len; ++i) {
            if (cptr[i] != enc_pat[i]) { eq = false; break; }
        }
        if (eq) {
            res_out = (enc_mode == 3u);
            return true;
        }
    }
    if ((static_cast<uint64_t>(clen) << 3u) < static_cast<uint64_t>(plain_len)) {
        res_out = (enc_mode == 4u);
        return true;
    }
    return false;
}

__global__ void PackValidBytesToBitmaskKernel(const uint8_t *__restrict__ d_vb, uint64_t n,
                                              uint64_t *__restrict__ dst_valid,
                                              uint32_t *__restrict__ d_any_null) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t l_null = 0u;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < nw; w += stride) {
        const uint64_t base = w << 6u, lim = (n - base < 64ULL) ? (n - base) : 64ULL;
        uint64_t word = 0ULL;
        for (uint64_t b = 0u; b < lim; ++b) {
            if (d_vb[base + b]) word |= (1ULL << b);
            else l_null = 1u;
        }
        dst_valid[w] = word;
    }
    if (l_null) atomicOr(d_any_null, 1u);
}

struct SwarSegCtx {
    const uint8_t *seg_bytes;
    const uint32_t *idx_buf;
    uint8_t *d_epred;
    uint64_t weights_off;
    uint32_t bytes_len;
    uint32_t num_entries;
    uint32_t empty_code;
};

template <bool CaseInsensitive>
static __device__ __noinline__ void SwarVerifyAndMarkHit(
    const SwarSegCtx *s_seg, const uint8_t *s_pat, uint32_t gpos, uint32_t packed_meta) {
    const uint32_t m = packed_meta & 0xFFu;
    const uint8_t bL = static_cast<uint8_t>((packed_meta >> 8u) & 0xFFu);
    const uint8_t match_val = static_cast<uint8_t>((packed_meta >> 16u) & 0xFFu);
    const uint8_t *seg_bytes = s_seg->seg_bytes;
    if (m > 1u) {
        const uint8_t last_ch =
            CaseInsensitive ? AsciiToLower(seg_bytes[gpos + m - 1u]) : seg_bytes[gpos + m - 1u];
        if (last_ch != bL) return;
        for (uint32_t j = 1u; j + 1u < m; ++j) {
            const uint8_t ch =
                CaseInsensitive ? AsciiToLower(seg_bytes[gpos + j]) : seg_bytes[gpos + j];
            if (ch != s_pat[j]) return;
        }
    }
    const uint32_t bytes_len = s_seg->bytes_len;
    const uint32_t num_entries = s_seg->num_entries;
    const uint32_t *idx_buf = s_seg->idx_buf;
    const uint32_t rev = bytes_len - gpos;
    uint32_t lo = 1u;
    uint32_t hi = num_entries;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (idx_buf[mid] < rev) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < num_entries && lo != s_seg->empty_code) {
        const uint32_t end_off = idx_buf[lo];
        const uint32_t prev_off = idx_buf[lo - 1u];
        if (end_off <= bytes_len && end_off >= rev && rev >= prev_off && (rev - prev_off) >= m) {
            uint8_t *d_epred = s_seg->d_epred;
            const uint64_t slot = s_seg->weights_off + static_cast<uint64_t>(lo);
            if (d_epred[slot] != match_val) {
                d_epred[slot] = match_val;
            }
        }
    }
}

template <bool CaseInsensitive>
__device__ __forceinline__ uint64_t SwarByteEqMask64(uint64_t w, uint64_t splat,
                                                     uint32_t alpha_mask, uint32_t bit_idx) {
    if constexpr (CaseInsensitive) {
        const uint64_t folded =
            ((alpha_mask & (1u << bit_idx)) != 0u) ? (w | 0x2020202020202020ULL) : w;
        return SwarEqZeroMask(folded ^ splat);
    } else {
        (void)alpha_mask;
        (void)bit_idx;
        return SwarEqZeroMask(w ^ splat);
    }
}

template <bool CaseInsensitive>
__device__ __forceinline__ void SwarScanVec16(
    uint4 vec, uint32_t next_x, bool has_next, int64_t vec_seg_byte, uint32_t tile_start,
    uint32_t tile_end_start, const SwarSegCtx *s_seg, const uint8_t *s_pat, uint32_t m,
    uint32_t packed_meta, uint64_t splat0, uint64_t splat1, uint64_t splat2, uint64_t splat3,
    uint32_t alpha_mask) {
    const uint64_t wa = (static_cast<uint64_t>(vec.y) << 32u) | static_cast<uint64_t>(vec.x);
    const uint64_t wb = (static_cast<uint64_t>(vec.w) << 32u) | static_cast<uint64_t>(vec.z);

    uint64_t ha = SwarByteEqMask64<CaseInsensitive>(wa, splat0, alpha_mask, 0u);
    uint64_t hb = SwarByteEqMask64<CaseInsensitive>(wb, splat0, alpha_mask, 0u);

    if (m >= 2u) {
        const uint64_t wa1 = (wa >> 8u) | (wb << 56u);
        ha &= SwarByteEqMask64<CaseInsensitive>(wa1, splat1, alpha_mask, 1u);

        const uint64_t wb1 =
            has_next ? ((wb >> 8u) | (static_cast<uint64_t>(next_x) << 56u)) : (wb >> 8u);
        uint64_t mb1 = SwarByteEqMask64<CaseInsensitive>(wb1, splat1, alpha_mask, 1u);
        if (!has_next) mb1 |= 0x8000000000000000ULL;
        hb &= mb1;
    }

    if (ha != 0ULL) {
        if (m >= 3u) {
            const uint64_t wa2 = (wa >> 16u) | (wb << 48u);
            ha &= SwarByteEqMask64<CaseInsensitive>(wa2, splat2, alpha_mask, 2u);
        }
        if (ha != 0ULL && m >= 4u) {
            const uint64_t wa3 = (wa >> 24u) | (wb << 40u);
            ha &= SwarByteEqMask64<CaseInsensitive>(wa3, splat3, alpha_mask, 3u);
        }
        while (ha != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(ha)) - 1);
            ha &= (ha - 1ULL);
            const int64_t rel_pos = vec_seg_byte + static_cast<int64_t>(bit >> 3u);
            if (rel_pos < static_cast<int64_t>(tile_start) ||
                rel_pos >= static_cast<int64_t>(tile_end_start)) {
                continue;
            }
            SwarVerifyAndMarkHit<CaseInsensitive>(s_seg, s_pat, static_cast<uint32_t>(rel_pos),
                                                  packed_meta);
        }
    }

    if (hb != 0ULL) {
        if (m >= 3u) {
            const uint64_t wb2 =
                has_next ? ((wb >> 16u) | (static_cast<uint64_t>(next_x) << 48u)) : (wb >> 16u);
            uint64_t mb2 = SwarByteEqMask64<CaseInsensitive>(wb2, splat2, alpha_mask, 2u);
            if (!has_next) mb2 |= 0x8080000000000000ULL;
            hb &= mb2;
        }
        if (hb != 0ULL && m >= 4u) {
            const uint64_t wb3 =
                has_next ? ((wb >> 24u) | (static_cast<uint64_t>(next_x) << 40u)) : (wb >> 24u);
            uint64_t mb3 = SwarByteEqMask64<CaseInsensitive>(wb3, splat3, alpha_mask, 3u);
            if (!has_next) mb3 |= 0x8080800000000000ULL;
            hb &= mb3;
        }
        while (hb != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(hb)) - 1);
            hb &= (hb - 1ULL);
            const int64_t rel_pos = vec_seg_byte + 8LL + static_cast<int64_t>(bit >> 3u);
            if (rel_pos < static_cast<int64_t>(tile_start) ||
                rel_pos >= static_cast<int64_t>(tile_end_start)) {
                continue;
            }
            SwarVerifyAndMarkHit<CaseInsensitive>(s_seg, s_pat, static_cast<uint32_t>(rel_pos),
                                                  packed_meta);
        }
    }
}

// High-bandwidth streaming uint4 (__ldcs) + 4-byte 64-bit SWAR literal substring scanner for
// LOCAL_DICT. Uses converged warp shuffle (__shfl_down_sync) to pass the next 4 bytes across
// lane boundaries (eliminating 96.9% of cross-vector boundary false positives), precomputes
// needle[0..3] SWAR masks once per block, keeps segment metadata in SMEM, and keeps cold hit
// verification __noinline__ for 100% occupancy (0 spills).
template <bool CaseInsensitive>
__launch_bounds__(256, 6)
__global__ void LocalDictSwarContainsKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                            uint32_t num_tiles, const uint8_t *__restrict__ d_needle,
                                            uint32_t needle_len, uint8_t negated,
                                            uint8_t *__restrict__ d_epred) {
    __shared__ uint8_t s_pat[kSwarMaxNeedle];
    __shared__ SwarSegCtx s_seg;
    const uint32_t tid = threadIdx.x;
    if (tid < needle_len && tid < kSwarMaxNeedle) {
        s_pat[tid] = d_needle[tid];
    }
    __syncthreads();

    const uint32_t m = needle_len;
    if (m == 0u || m > kSwarMaxNeedle || !v.d_bytes || !v.d_idx) return;

    const uint8_t b0 = s_pat[0];
    const uint8_t b1 = (m >= 2u) ? s_pat[1] : 0u;
    const uint8_t b2 = (m >= 3u) ? s_pat[2] : 0u;
    const uint8_t b3 = (m >= 4u) ? s_pat[3] : 0u;
    const uint8_t bL = s_pat[m - 1u];
    const uint64_t splat0 = static_cast<uint64_t>(b0) * 0x0101010101010101ULL;
    const uint64_t splat1 = static_cast<uint64_t>(b1) * 0x0101010101010101ULL;
    const uint64_t splat2 = static_cast<uint64_t>(b2) * 0x0101010101010101ULL;
    const uint64_t splat3 = static_cast<uint64_t>(b3) * 0x0101010101010101ULL;
    uint32_t alpha_mask = 0u;
    if constexpr (CaseInsensitive) {
        if (b0 >= static_cast<uint8_t>('a') && b0 <= static_cast<uint8_t>('z')) alpha_mask |= 1u;
        if (m >= 2u && b1 >= static_cast<uint8_t>('a') && b1 <= static_cast<uint8_t>('z')) {
            alpha_mask |= 2u;
        }
        if (m >= 3u && b2 >= static_cast<uint8_t>('a') && b2 <= static_cast<uint8_t>('z')) {
            alpha_mask |= 4u;
        }
        if (m >= 4u && b3 >= static_cast<uint8_t>('a') && b3 <= static_cast<uint8_t>('z')) {
            alpha_mask |= 8u;
        }
    }
    const uint8_t match_val = negated ? 0u : 1u;
    const uint32_t packed_meta =
        m | (static_cast<uint32_t>(bL) << 8u) | (static_cast<uint32_t>(match_val) << 16u);
    const uint8_t *__restrict__ g_bytes = v.d_bytes;
    const bool base_aligned16 = ((reinterpret_cast<uintptr_t>(g_bytes) & 15u) == 0u);

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        if (tile.count == 0u) continue;
        const auto seg = v.d_segs[tile.seg_idx];
        if (seg.num_entries <= 1u || seg.bytes_len < m) continue;
        const uint32_t max_valid_start = seg.bytes_len - m + 1u;
        if (tile.start >= max_valid_start) continue;
        const uint32_t tile_end_start = (tile.count < max_valid_start - tile.start)
                                            ? (tile.start + tile.count)
                                            : max_valid_start;

        const uint8_t *__restrict__ seg_bytes = g_bytes + seg.bytes_off;
        __syncthreads();
        if (tid == 0u) {
            s_seg.seg_bytes = seg_bytes;
            s_seg.idx_buf = v.d_idx + seg.idx_off;
            s_seg.d_epred = d_epred;
            s_seg.weights_off = seg.weights_off;
            s_seg.bytes_len = seg.bytes_len;
            s_seg.num_entries = seg.num_entries;
            s_seg.empty_code = seg.empty_code;
        }
        __syncthreads();

        const uint64_t abs_start = seg.bytes_off + static_cast<uint64_t>(tile.start);
        const uint64_t abs_end_start = seg.bytes_off + static_cast<uint64_t>(tile_end_start);
        const uint64_t abs_seg_end = seg.bytes_off + static_cast<uint64_t>(seg.bytes_len);

        uint64_t tail_start = abs_start;
        if (base_aligned16) {
            const uint64_t vec_start_byte = abs_start & ~15ULL;
            const uint64_t vec_safe_end = abs_seg_end & ~15ULL;
            const uint64_t vec_stop_byte =
                (abs_end_start <= vec_safe_end) ? ((abs_end_start + 15ULL) & ~15ULL) : vec_safe_end;
            if (vec_stop_byte > vec_start_byte) {
                const uint32_t n_vecs =
                    static_cast<uint32_t>((vec_stop_byte - vec_start_byte) >> 4u);
                const uint4 *__restrict__ src_v =
                    reinterpret_cast<const uint4 *>(g_bytes + vec_start_byte);
                const int64_t vec_seg_base =
                    static_cast<int64_t>(vec_start_byte) - static_cast<int64_t>(seg.bytes_off);
                const uint32_t n_iters = (n_vecs + kBlockThreads - 1u) / kBlockThreads;
                uint32_t it = 0u;
#pragma unroll 1
                for (; it + 1u < n_iters; it += 2u) {
                    const uint32_t vi0 = it * kBlockThreads + tid;
                    const uint32_t vi1 = vi0 + kBlockThreads;
                    const bool in0 = (vi0 < n_vecs);
                    const bool in1 = (vi1 < n_vecs);
                    const uint4 v0 = in0 ? StreamLoadU4(&src_v[vi0]) : uint4{0u, 0u, 0u, 0u};
                    const uint4 v1 = in1 ? StreamLoadU4(&src_v[vi1]) : uint4{0u, 0u, 0u, 0u};
                    uint32_t next_x0 = 0u;
                    uint32_t next_x1 = 0u;
                    bool has_next0 = false;
                    bool has_next1 = false;
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    next_x0 = __shfl_down_sync(0xFFFFFFFFu, v0.x, 1);
                    next_x1 = __shfl_down_sync(0xFFFFFFFFu, v1.x, 1);
                    has_next0 = ((tid & 31u) != 31u) && (vi0 + 1u < n_vecs);
                    has_next1 = ((tid & 31u) != 31u) && (vi1 + 1u < n_vecs);
#endif
                    if (in0) {
                        SwarScanVec16<CaseInsensitive>(
                            v0, next_x0, has_next0,
                            vec_seg_base + (static_cast<int64_t>(vi0) << 4u), tile.start,
                            tile_end_start, &s_seg, s_pat, m, packed_meta, splat0, splat1, splat2,
                            splat3, alpha_mask);
                    }
                    if (in1) {
                        SwarScanVec16<CaseInsensitive>(
                            v1, next_x1, has_next1,
                            vec_seg_base + (static_cast<int64_t>(vi1) << 4u), tile.start,
                            tile_end_start, &s_seg, s_pat, m, packed_meta, splat0, splat1, splat2,
                            splat3, alpha_mask);
                    }
                }
                if (it < n_iters) {
                    const uint32_t vi0 = it * kBlockThreads + tid;
                    const bool in0 = (vi0 < n_vecs);
                    const uint4 v0 = in0 ? StreamLoadU4(&src_v[vi0]) : uint4{0u, 0u, 0u, 0u};
                    uint32_t next_x0 = 0u;
                    bool has_next0 = false;
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    next_x0 = __shfl_down_sync(0xFFFFFFFFu, v0.x, 1);
                    has_next0 = ((tid & 31u) != 31u) && (vi0 + 1u < n_vecs);
#endif
                    if (in0) {
                        SwarScanVec16<CaseInsensitive>(
                            v0, next_x0, has_next0,
                            vec_seg_base + (static_cast<int64_t>(vi0) << 4u), tile.start,
                            tile_end_start, &s_seg, s_pat, m, packed_meta, splat0, splat1, splat2,
                            splat3, alpha_mask);
                    }
                }
                tail_start = (vec_stop_byte > abs_start) ? vec_stop_byte : abs_start;
            }
        }
        for (uint64_t abs_pos = tail_start + tid; abs_pos < abs_end_start;
             abs_pos += kBlockThreads) {
            const uint32_t gpos = static_cast<uint32_t>(abs_pos - seg.bytes_off);
            const uint8_t ch0 = CaseInsensitive ? AsciiToLower(seg_bytes[gpos]) : seg_bytes[gpos];
            if (ch0 == b0) {
                SwarVerifyAndMarkHit<CaseInsensitive>(&s_seg, s_pat, gpos, packed_meta);
            }
        }
    }
}

// LocalDict O(|dict|) entry evaluator (Mode 0=Pred, 1=Len/Strpos, 2=Xform)
template <int Mode>
__global__ void LocalDictEntryKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                     uint32_t num_tiles, int32_t op_kind, CompiledPatternDev cp,
                                     SliceParamsDev sp_desc, uint8_t *__restrict__ d_epred,
                                     uint32_t *__restrict__ d_eoff, uint32_t *__restrict__ d_elen,
                                     uint32_t *__restrict__ d_non_ascii) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, EmptySmem, FlatSmemPred>;
    __shared__ ExtraSmem smem;
    __shared__ uint32_t s_lex[3];
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    const bool is_empty_order_pred =
        (Mode == kModePred) && (cp.total_len == 0u) &&
        (op_kind >= TENZZA_STR_OP_EQ && op_kind <= TENZZA_STR_OP_GE);
    const bool is_lex_range_pred =
        (Mode == kModePred) && !is_empty_order_pred && IsSortedLexRangePred(op_kind, cp);
    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if (((Mode == kModePred && !is_empty_order_pred) ||
             (Mode == kModeLen && op_kind == TENZZA_STR_OP_STRPOS)) &&
            cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        __syncthreads();
    }
    const bool check_case = (Mode == kModeXform) &&
                            (op_kind == TENZZA_STR_OP_LOWER_ASCII ||
                             op_kind == TENZZA_STR_OP_UPPER_ASCII ||
                             op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP ||
                             op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP);
    uint32_t l_non_ascii = 0u;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
            seg, nullptr, v.d_idx, v.d_bytes, v.d_local_weights);
        const uint32_t *idx = sv.idx_buf;
        const uint8_t *bytes = sv.seg_bytes;
        const uint32_t *weights = sv.weights;
        if constexpr (Mode == kModePred) {
            if (is_empty_order_pred) {
                const bool has_unique_empty = (seg.empty_code != 0xFFFFFFFFu);
                const bool want_empty =
                    (op_kind == TENZZA_STR_OP_EQ || op_kind == TENZZA_STR_OP_LE);
                for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
                    const uint32_t code = tile.start + k;
                    uint8_t res = 0u;
                    if (!sv.IsNullCode(code)) {
                        if (op_kind == TENZZA_STR_OP_LT) {
                            res = 0u;
                        } else if (op_kind == TENZZA_STR_OP_GE) {
                            res = 1u;
                        } else {
                            const bool is_empty = has_unique_empty
                                                      ? (code == seg.empty_code)
                                                      : (!idx || idx[code] <= idx[code - 1u]);
                            res = (want_empty ? is_empty : !is_empty) ? 1u : 0u;
                        }
                    }
                    d_epred[seg.weights_off + code] = res;
                }
                continue;
            }
            if (is_lex_range_pred && tenzza::storage::IsSortedLexDictSeg(seg) &&
                tile.start == 0u && tile.count == seg.num_entries) {
                if (tid == 0u) {
                    if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
                        s_lex[0] = 1u; s_lex[1] = 1u; s_lex[2] = 0u;
                    } else {
                        ComputeSortedLexCodeRange(sv, seg.num_entries, op_kind, cp,
                                                  s_lex[0], s_lex[1], s_lex[2]);
                    }
                }
                __syncthreads();
                const uint32_t lo = s_lex[0], hi = s_lex[1], inv = s_lex[2];
                for (uint32_t code = tid; code < tile.count; code += kBlockThreads) {
                    const uint8_t m = (code != 0u && ((((code >= lo && code < hi) ? 1u : 0u) ^ inv) != 0u))
                                          ? 1u : 0u;
                    d_epred[seg.weights_off + code] = m;
                }
                __syncthreads();
                continue;
            }
        }
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t code = tile.start + k;
            if constexpr (Mode == kModeXform) {
                if (sv.IsNullCode(code) || sv.IsEmptyCode(code)) {
                    d_eoff[seg.weights_off + code] = 0u;
                    d_elen[seg.weights_off + code] = 0u;
                    continue;
                }
            }
            const auto sp = sv.ReadEntryRaw(code);
            if constexpr (Mode == kModePred) {
                d_epred[seg.weights_off + code] =
                    (!sp.is_null && FlatEvalPredicate(op_kind, sp.ptr, sp.len, cp, cm_ptr)) ? 1u : 0u;
            } else if constexpr (Mode == kModeLen) {
                uint32_t res = 0u;
                if (!sp.is_null) {
                    if (op_kind == TENZZA_STR_OP_STRPOS) {
                        res = FlatEvalStrpos(sp.ptr, sp.len, cp, cm_ptr);
                    } else if (op_kind == TENZZA_STR_OP_LENGTH_UTF8 && sp.len > 0u) {
                        res = CountUtf8Swar(sp.ptr, sp.len);
                    } else {
                        res = sp.len;
                    }
                }
                d_elen[seg.weights_off + code] = res;
            } else {
                uint32_t rel = 0u, ol = 0u;
                if (!sp.is_null && sp.len > 0u) {
                    if (check_case) {
                        const bool active = (!weights) || (weights[code] > 0u);
                        rel = 0u;
                        if (active) {
                            if (MeasureCaseFoldFlat(op_kind, sp.ptr, sp.len, ol)) {
                                l_non_ascii = 1u;
                                ol = 0u;
                            }
                        } else {
                            ol = 0u;
                        }
                    } else {
                        FlatTransformSlice(op_kind, sp.ptr, sp.len, sp_desc, rel, ol);
                    }
                }
                d_eoff[seg.weights_off + code] = (ol > 0u) ? (static_cast<uint32_t>(sp.ptr - bytes) + rel) : 0u;
                d_elen[seg.weights_off + code] = ol;
            }
        }
    }
    if constexpr (Mode == kModeXform) {
        if (l_non_ascii && d_non_ascii) atomicOr(d_non_ascii, 1u);
    }
}

// LocalDict O(N) row broadcast by bitpacked code lookup
template <int Mode>
__launch_bounds__(256)
__global__ void LocalDictBroadcastKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                         uint32_t num_tiles, int32_t out_dtype,
                                         const uint8_t *__restrict__ d_epred,
                                         const uint32_t *__restrict__ d_eoff,
                                         const uint32_t *__restrict__ d_elen,
                                         void *__restrict__ dst_data,
                                         uint32_t *__restrict__ d_row_off,
                                         uint32_t *__restrict__ d_row_len,
                                         uint32_t *__restrict__ dst_lens,
                                         uint8_t *__restrict__ d_row_valid,
                                         uint32_t *__restrict__ d_any_null,
                                         unsigned long long *__restrict__ d_total_bytes) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, FlatSmemXform, EmptySmem>;
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint64_t w_off = seg.weights_off;
        const uint32_t empty_code = seg.empty_code;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t r = tile.start + k;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            uint32_t code = 0u;
            const bool valid = ReadLocalDictCode(v, seg, r, code);
            if (!valid) l_null = 1u;
            if (d_row_valid) d_row_valid[abs_row] = valid ? 1u : 0u;
            if constexpr (Mode == kModePred) {
                static_cast<uint8_t *>(dst_data)[abs_row] =
                    valid ? d_epred[w_off + code] : 0u;
            } else if constexpr (Mode == kModeLen) {
                const uint32_t len_v = valid ? d_elen[w_off + code] : 0u;
                WriteLenTyped(dst_data, out_dtype, abs_row, len_v);
            } else {
                const bool non_empty = valid && (code != empty_code);
                const uint32_t so = non_empty ? d_eoff[w_off + code] : 0u;
                const uint32_t sl = non_empty ? d_elen[w_off + code] : 0u;
                d_row_off[abs_row] = so;
                d_row_len[abs_row] = sl;
                if (dst_lens) dst_lens[abs_row] = sl;
                tbytes += static_cast<uint64_t>(sl);
            }
        }
    }
    if constexpr (Mode == kModeXform) BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(d_any_null, 1u);
}

struct alignas(16) FsstSymNfaTrans {
    uint32_t and_m;
    uint32_t gen_m;
    uint32_t hit_m;
    uint32_t slen;
};
struct FsstSmemPred {
    union {
        tenzza::storage::BlockFsstSymCache cache;
        FsstSymNfaTrans nfa[256];
    };
    uint64_t cm[256];
    uint64_t enc_hash;
    uint32_t enc_len;
    uint32_t enc_plain_len;
    uint8_t enc_pat[kFsstEncLitMaxCoded];
    uint8_t enc_mode;
};
struct FsstSmemLen {
    tenzza::storage::BlockFsstSymCache cache;
    uint64_t cm[256];
    uint8_t utf8[256];
};
struct FsstSmemXform {
    tenzza::storage::BlockFsstSymCache cache;
    uint64_t has_nl[4], bytes[kBlockThreads];
    uint8_t utf8[256], non_ascii[256];
};

// Zero-stack UTF-8 codepoint-aware '_' wildcard LIKE matcher over an FSST stream.
__device__ __forceinline__ bool FsstAdvanceUtf8Cp(FsstCursor &cur, const uint8_t *p, uint32_t clen,
                                                  const uint64_t *s_sym, const uint8_t *s_slen) {
    uint8_t b = 0u;
    if (!cur.NextByte(p, clen, s_sym, s_slen, b)) return false;
    while (true) {
        FsstCursor peek = cur;
        uint8_t nb = 0u;
        if (!peek.NextByte(p, clen, s_sym, s_slen, nb) || (nb & 0xC0u) != 0x80u) break;
        cur = peek;
    }
    return true;
}

__device__ __forceinline__ bool FsstMatchSegUtf8(FsstCursor &cur, const uint8_t *p, uint32_t clen,
                                                 const uint64_t *s_sym, const uint8_t *s_slen,
                                                 const uint8_t *pat, const uint8_t *wmask,
                                                 uint32_t L, uint8_t ci) {
    for (uint32_t j = 0u; j < L; ++j) {
        if (wmask && wmask[j] != 0u) {
            if (!FsstAdvanceUtf8Cp(cur, p, clen, s_sym, s_slen)) return false;
        } else {
            uint8_t b = 0u;
            if (!cur.NextByte(p, clen, s_sym, s_slen, b)) return false;
            const uint8_t mb = ci ? AsciiToLower(b) : b;
            if (mb != pat[j]) return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool FsstFindEarliestSegUtf8(FsstCursor &cur, const uint8_t *p,
                                                        uint32_t clen, const uint64_t *s_sym,
                                                        const uint8_t *s_slen,
                                                        const CompiledPatternDev &cp, uint32_t s) {
    const uint32_t L = cp.seg_lengths[s];
    if (L == 0u) return true;
    const uint32_t off = cp.seg_offsets[s];
    const uint8_t *seg_pat = cp.d_pat + off;
    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    const bool lead_wc = (seg_wm != nullptr && seg_wm[0] != 0u);
    while (true) {
        FsstCursor probe = cur;
        if (lead_wc) {
            uint8_t b0 = 0u;
            FsstCursor chk = cur;
            if (!chk.NextByte(p, clen, s_sym, s_slen, b0)) return false;
            if (cur.byte_pos == 0u || (b0 & 0xC0u) != 0x80u) {
                if (FsstMatchSegUtf8(probe, p, clen, s_sym, s_slen, seg_pat, seg_wm, L,
                                     cp.case_insensitive)) {
                    cur = probe;
                    return true;
                }
            }
            if (!FsstAdvanceUtf8Cp(cur, p, clen, s_sym, s_slen)) return false;
        } else {
            if (FsstMatchSegUtf8(probe, p, clen, s_sym, s_slen, seg_pat, seg_wm, L,
                                 cp.case_insensitive)) {
                cur = probe;
                return true;
            }
            uint8_t dummy = 0u;
            if (!cur.NextByte(p, clen, s_sym, s_slen, dummy)) return false;
        }
    }
}

__device__ __forceinline__ bool FsstMatchAnchoredEndSegUtf8(FsstCursor cur, const uint8_t *p,
                                                            uint32_t clen, const uint64_t *s_sym,
                                                            const uint8_t *s_slen,
                                                            const CompiledPatternDev &cp,
                                                            uint32_t s) {
    const uint32_t L = cp.seg_lengths[s];
    if (L == 0u) return true;
    const uint32_t off = cp.seg_offsets[s];
    const uint8_t *seg_pat = cp.d_pat + off;
    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    const bool lead_wc = (seg_wm != nullptr && seg_wm[0] != 0u);
    while (true) {
        FsstCursor probe = cur;
        if (lead_wc) {
            uint8_t b0 = 0u;
            FsstCursor chk = cur;
            if (!chk.NextByte(p, clen, s_sym, s_slen, b0)) return false;
            if (cur.byte_pos == 0u || (b0 & 0xC0u) != 0x80u) {
                uint8_t tail = 0u;
                if (FsstMatchSegUtf8(probe, p, clen, s_sym, s_slen, seg_pat, seg_wm, L,
                                     cp.case_insensitive) &&
                    !probe.NextByte(p, clen, s_sym, s_slen, tail)) {
                    return true;
                }
            }
            if (!FsstAdvanceUtf8Cp(cur, p, clen, s_sym, s_slen)) return false;
        } else {
            uint8_t tail = 0u;
            if (FsstMatchSegUtf8(probe, p, clen, s_sym, s_slen, seg_pat, seg_wm, L,
                                 cp.case_insensitive) &&
                !probe.NextByte(p, clen, s_sym, s_slen, tail)) {
                return true;
            }
            uint8_t dummy = 0u;
            if (!cur.NextByte(p, clen, s_sym, s_slen, dummy)) return false;
        }
    }
}

__device__ __noinline__ bool FsstEvalLikeWildcardUtf8(int32_t op_kind, const uint8_t *seg_bytes,
                                                      uint32_t coff, uint32_t clen,
                                                      const uint64_t *s_sym, const uint8_t *s_slen,
                                                      const CompiledPatternDev &cp) {
    if (clen == 0u) return FlatEvalLikeWildcardUtf8(op_kind, nullptr, 0u, cp);
    const uint8_t *p = seg_bytes + coff;
    FsstCursor cur{};
    bool matched = false;
    if (op_kind == TENZZA_STR_OP_PREFIX) {
        const uint32_t L = cp.seg_lengths[0];
        matched = (L == 0u) || FsstMatchSegUtf8(cur, p, clen, s_sym, s_slen, cp.d_pat, cp.d_wmask,
                                                L, cp.case_insensitive);
    } else if (op_kind == TENZZA_STR_OP_SUFFIX) {
        matched = FsstMatchAnchoredEndSegUtf8(cur, p, clen, s_sym, s_slen, cp, 0u);
    } else if (op_kind == TENZZA_STR_OP_CONTAINS) {
        matched = FsstFindEarliestSegUtf8(cur, p, clen, s_sym, s_slen, cp, 0u);
    } else {
        auto seg_cur = [&](uint32_t s) {
            const uint32_t off = cp.seg_offsets[s], L = cp.seg_lengths[s];
            return L == 0u || FsstMatchSegUtf8(cur, p, clen, s_sym, s_slen, cp.d_pat + off,
                                               cp.d_wmask ? (cp.d_wmask + off) : nullptr, L,
                                               cp.case_insensitive);
        };
        matched = EvalMultiLikeGeneric(
            cp, false,
            [&]() {
                uint8_t x = 0u;
                return seg_cur(0u) && !cur.NextByte(p, clen, s_sym, s_slen, x);
            },
            [&]() { return seg_cur(0u); },
            [&](uint32_t s) { return FsstFindEarliestSegUtf8(cur, p, clen, s_sym, s_slen, cp, s); },
            [&]() {
                return FsstMatchAnchoredEndSegUtf8(cur, p, clen, s_sym, s_slen, cp,
                                                   cp.num_segments - 1u);
            });
    }
    return cp.negated ? !matched : matched;
}

// FSST segment evaluator (shared symbol table, zero global scratch per row)
template <int Mode, bool HasWildcard = false>
__global__ void FsstEvalKernel(NativeS1View v, const SegTile *__restrict__ tiles, uint32_t num_tiles,
                               int32_t op_kind, int32_t out_dtype, CompiledPatternDev cp,
                               SliceParamsDev sp_desc, void *__restrict__ dst_data,
                               uint32_t *__restrict__ d_row_off, uint32_t *__restrict__ d_row_len,
                               uint32_t *__restrict__ dst_lens, uint8_t *__restrict__ d_row_valid,
                               uint32_t *__restrict__ d_any_null,
                               uint32_t *__restrict__ d_non_ascii,
                               unsigned long long *__restrict__ d_total_bytes) {
    using SmemT = std::conditional_t<Mode == kModePred, FsstSmemPred,
                  std::conditional_t<Mode == kModeLen, FsstSmemLen, FsstSmemXform>>;
    __shared__ SmemT smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    const bool is_strpos = (Mode == kModeLen) && (op_kind == TENZZA_STR_OP_STRPOS);
    const bool check_ascii = (Mode == kModeXform) &&
                             (op_kind == TENZZA_STR_OP_LOWER_ASCII || op_kind == TENZZA_STR_OP_UPPER_ASCII);
    const bool check_utf8_bmp =
        (Mode == kModeXform) &&
        (op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP || op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP);
    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if ((Mode == kModePred || is_strpos) && cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        if constexpr (Mode == kModePred) {
            if (tid == 0u) smem.enc_mode = 0u;
        }
        __syncthreads();
    }
    const bool is_utf8 = (op_kind == TENZZA_STR_OP_LENGTH_UTF8);
    uint32_t l_null = 0u, l_non_ascii = 0u;
    uint64_t tbytes = 0ULL;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        if (seg.has_symtable) {
            if constexpr (Mode == kModePred) {
                const bool reloaded = smem.cache.Load(v.d_fsst_syms, v.d_fsst_slens,
                                                      seg.fsst_seg_id, loaded_fsst_seg);
                if constexpr (!HasWildcard) {
                    if (reloaded) {
                        if (tid == 0u) {
                            BuildFsstLiteralEncInSmem(
                                smem.cache.sym, smem.cache.slen, op_kind, cp, smem.enc_pat,
                                smem.enc_len, smem.enc_hash, smem.enc_plain_len,
                                smem.enc_mode);
                        }
                        __syncthreads();
                    }
                }
            } else if constexpr (Mode == kModeLen) {
                if (is_strpos) {
                    const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                    smem.cache.LoadWith(v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id,
                                        loaded_fsst_seg, [&](uint32_t i, uint64_t, uint8_t) {
                                            smem.utf8[i] = v.d_fsst_utf8_lens[fbase + i];
                                        });
                } else {
                    smem.cache.LoadLenOnly(is_utf8 ? v.d_fsst_utf8_lens : v.d_fsst_slens,
                                           seg.fsst_seg_id, loaded_fsst_seg);
                }
            } else {
                const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                smem.cache.LoadWith(
                    v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id, loaded_fsst_seg,
                    [&](uint32_t i, uint64_t sw, uint8_t sl) {
                        smem.utf8[i] = v.d_fsst_utf8_lens[fbase + i];
                        if (check_ascii || check_utf8_bmp) {
                            const uint32_t sl32 = static_cast<uint32_t>(sl);
                            const uint64_t lmask =
                                (sl32 >= 8u)
                                    ? ~0ULL
                                    : ((sl32 == 0u) ? 0ULL : ((1ULL << (sl32 << 3u)) - 1ULL));
                            smem.non_ascii[i] =
                                ((sw & lmask & 0x8080808080808080ULL) != 0ULL) ? 1u : 0u;
                        }
                        if (i < 4u) {
                            smem.has_nl[i] =
                                v.d_fsst_has_nl[static_cast<size_t>(seg.fsst_seg_id) * 4u + i];
                        }
                    });
            }
        }
        const bool is_dict_fsst = tenzza::storage::IsDictFsstSeg(seg);
        const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
            seg, v.d_packed, v.d_idx, v.d_bytes, nullptr, v.d_valid_bits);
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *coffs =
            (!is_dict_fsst && v.d_fsst_coffs) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr;
        const uint32_t *clens =
            (!is_dict_fsst && v.d_fsst_clens) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr;
        const uint64_t *vwords = SegValidPtr(v, seg);
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t r = tile.start + k;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            bool valid = false;
            uint32_t cl = 0u, co = 0u;
            if (is_dict_fsst) {
                uint32_t code = 0u;
                if (sv.idx_buf && sv.ReadCode(r, code)) {
                    const auto sp = sv.ReadEntryRaw(code);
                    valid = (sp.is_null == 0u);
                    if (valid && sv.IsFsst() && sp.len > 0u && sp.ptr != nullptr) {
                        co = static_cast<uint32_t>(sp.ptr - sv.seg_bytes);
                        cl = sp.len;
                    }
                }
            } else {
                valid = ValidityBitIsValid(seg.valid_kind, vwords, r);
                cl = (valid && seg.has_symtable && clens) ? clens[r] : 0u;
                co = (cl > 0u && coffs) ? coffs[r] : 0u;
            }
            if (!valid) l_null = 1u;
            if (d_row_valid) d_row_valid[abs_row] = valid ? 1u : 0u;
            if constexpr (Mode == kModePred) {
                bool pred_ok = false;
                if (valid) {
                    if constexpr (HasWildcard) {
                        pred_ok = FsstEvalLikeWildcardUtf8(op_kind, seg_bytes, co, cl,
                                                           smem.cache.sym, smem.cache.slen, cp);
                    } else {
                        const bool decided =
                            (seg.has_symtable != 0u) &&
                            EvalFsstEncodedFastPath(
                                (cl > 0u) ? (seg_bytes + co) : nullptr, cl,
                                smem.enc_plain_len, smem.enc_pat, smem.enc_len,
                                smem.enc_hash, smem.enc_mode, pred_ok);
                        if (!decided) {
                            pred_ok = FsstEvalPredicate(op_kind, seg_bytes, co, cl,
                                                        smem.cache.sym, smem.cache.slen,
                                                        cp, cm_ptr);
                        }
                    }
                }
                static_cast<uint8_t *>(dst_data)[abs_row] = pred_ok ? 1u : 0u;
            } else if constexpr (Mode == kModeLen) {
                uint32_t res = 0u;
                if (valid) {
                    if (is_strpos) {
                        res = FsstEvalStrpos(seg_bytes, co, cl, smem.cache.sym, smem.cache.slen,
                                             smem.utf8, cp, cm_ptr);
                    } else if (cl > 0u) {
                        res = is_utf8 ? FsstMeasureUtf8Len(seg_bytes, co, cl, smem.cache.slen)
                                      : FsstMeasureLen(seg_bytes, co, cl, smem.cache.slen);
                    }
                }
                WriteLenTyped(dst_data, out_dtype, abs_row, res);
            } else {
                uint32_t so = 0u, sl = 0u;
                if (cl > 0u) {
                    if (op_kind == TENZZA_STR_OP_HOST_EXTRACT) {
                        uint32_t dec_bytes_unused = 0u;
                        (void)tenzza::tl::FsstFindDelimitedCaptureSlice(
                            seg_bytes, co, cl, smem.cache.sym, smem.cache.slen, smem.has_nl,
                            sp_desc.capture, so, sl, dec_bytes_unused);
                    } else if (op_kind == TENZZA_STR_OP_TRIM_WS || op_kind == TENZZA_STR_OP_LTRIM_WS ||
                               op_kind == TENZZA_STR_OP_RTRIM_WS) {
                        FsstFindTrimSlice(seg_bytes, co, cl, smem.cache.sym, smem.cache.slen,
                                          op_kind, so, sl);
                    } else if (op_kind == TENZZA_STR_OP_TRIM_CHARS ||
                               op_kind == TENZZA_STR_OP_LTRIM_CHARS ||
                               op_kind == TENZZA_STR_OP_RTRIM_CHARS) {
                        FsstFindTrimCharsSlice(seg_bytes, co, cl, smem.cache.sym, smem.cache.slen,
                                               op_kind, sp_desc.trim_chars, so, sl);
                    } else if (op_kind == TENZZA_STR_OP_LEFT_UTF8 ||
                               op_kind == TENZZA_STR_OP_RIGHT_UTF8) {
                        FsstFindLeftRightSlice(seg_bytes, co, cl, smem.cache.sym, smem.cache.slen,
                                               smem.utf8, sp_desc.slice_len,
                                               op_kind == TENZZA_STR_OP_RIGHT_UTF8, so, sl);
                    } else if (check_ascii) {
                        bool na = false;
                        sl = FsstMeasureLenAndCheckAscii(seg_bytes, co, cl, smem.cache.slen,
                                                         smem.non_ascii, na);
                        if (na) l_non_ascii = 1u;
                        so = 0u;
                    } else if (check_utf8_bmp) {
                        bool unsup = false;
                        sl = (op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP)
                                 ? FsstMeasureLenAndCheckUtf8Bmp<true>(
                                       seg_bytes, co, cl, smem.cache.sym, smem.cache.slen,
                                       smem.non_ascii, unsup)
                                 : FsstMeasureLenAndCheckUtf8Bmp<false>(
                                       seg_bytes, co, cl, smem.cache.sym, smem.cache.slen,
                                       smem.non_ascii, unsup);
                        if (unsup) l_non_ascii = 1u;
                        so = 0u;
                    } else {
                        FsstFindSubstrSlice(seg_bytes, co, cl, smem.cache.sym, smem.cache.slen,
                                            smem.utf8, sp_desc, so, sl);
                    }
                    tbytes += static_cast<uint64_t>(sl);
                }
                d_row_off[abs_row] = so;
                d_row_len[abs_row] = sl;
                if (dst_lens) dst_lens[abs_row] = sl;
            }
        }
        __syncthreads();
    }
    if constexpr (Mode == kModeXform) {
        BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
        if (l_non_ascii && d_non_ascii) atomicOr(d_non_ascii, 1u);
    }
    if (l_null) atomicOr(d_any_null, 1u);
}

// UNCOMPRESSED_INBLOCK & FALLBACK_FLAT segment evaluator
template <int Mode>
__global__ void UncompFlatEvalKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                     uint32_t num_tiles, int32_t op_kind, int32_t out_dtype,
                                     CompiledPatternDev cp, SliceParamsDev sp_desc,
                                     void *__restrict__ dst_data, uint32_t *__restrict__ d_row_off,
                                     uint32_t *__restrict__ d_row_len,
                                     uint32_t *__restrict__ dst_lens,
                                     uint8_t *__restrict__ d_row_valid,
                                     uint32_t *__restrict__ d_any_null,
                                     uint32_t *__restrict__ d_non_ascii,
                                     unsigned long long *__restrict__ d_total_bytes) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, FlatSmemXform, FlatSmemPred>;
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if ((Mode == kModePred || op_kind == TENZZA_STR_OP_STRPOS) &&
            cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        __syncthreads();
    }
    const bool check_case = (Mode == kModeXform) &&
                            (op_kind == TENZZA_STR_OP_LOWER_ASCII ||
                             op_kind == TENZZA_STR_OP_UPPER_ASCII ||
                             op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP ||
                             op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP);
    uint32_t l_null = 0u, l_non_ascii = 0u;
    uint64_t tbytes = 0ULL;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t r = tile.start + k;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            const auto sp = ReadUncompRow(v, seg, r);
            if (sp.is_null) l_null = 1u;
            if (d_row_valid) d_row_valid[abs_row] = sp.is_null ? 0u : 1u;
            if constexpr (Mode == kModePred) {
                static_cast<uint8_t *>(dst_data)[abs_row] =
                    (!sp.is_null && FlatEvalPredicate(op_kind, sp.ptr, sp.len, cp, cm_ptr)) ? 1u : 0u;
            } else if constexpr (Mode == kModeLen) {
                uint32_t res = 0u;
                if (!sp.is_null) {
                    if (op_kind == TENZZA_STR_OP_STRPOS) {
                        res = FlatEvalStrpos(sp.ptr, sp.len, cp, cm_ptr);
                    } else if (op_kind == TENZZA_STR_OP_LENGTH_UTF8 && sp.len > 0u) {
                        res = CountUtf8Swar(sp.ptr, sp.len);
                    } else {
                        res = sp.len;
                    }
                }
                WriteLenTyped(dst_data, out_dtype, abs_row, res);
            } else {
                uint32_t rel = 0u, sl = 0u;
                if (!sp.is_null && sp.len > 0u) {
                    if (check_case) {
                        rel = 0u;
                        if (MeasureCaseFoldFlat(op_kind, sp.ptr, sp.len, sl)) {
                            l_non_ascii = 1u;
                            sl = 0u;
                        }
                    } else {
                        FlatTransformSlice(op_kind, sp.ptr, sp.len, sp_desc, rel, sl);
                    }
                    tbytes += static_cast<uint64_t>(sl);
                }
                d_row_off[abs_row] = (sl > 0u) ? (static_cast<uint32_t>(sp.ptr - seg_bytes) + rel) : 0u;
                d_row_len[abs_row] = sl;
                if (dst_lens) dst_lens[abs_row] = sl;
            }
        }
    }
    if constexpr (Mode == kModeXform) {
        BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
        if (l_non_ascii && d_non_ascii) atomicOr(d_non_ascii, 1u);
    }
    if (l_null) atomicOr(d_any_null, 1u);
}

template <int CaseMode = 0>
__launch_bounds__(256)
__global__ void SegSliceCopyKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                   uint32_t num_tiles, const uint32_t *__restrict__ d_row_off,
                                   const uint32_t *__restrict__ d_row_len,
                                   const uint32_t *__restrict__ dst_offsets,
                                   uint8_t *__restrict__ dst_chars) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint64_t base_row = seg.row_start + static_cast<uint64_t>(tile.start);
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint64_t abs_row = base_row + static_cast<uint64_t>(k);
            const uint32_t len = d_row_len[abs_row];
            if (len == 0u) continue;
            const uint8_t *sp = seg_bytes + d_row_off[abs_row];
            uint8_t *dp = dst_chars + dst_offsets[abs_row];
            CopyBytesBulk<CaseMode>(dp, sp, len, v.d_bytes);
        }
    }
}

template <int CaseMode = 0>
__global__ void FsstTransformCopyKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                        uint32_t num_tiles, const uint32_t *__restrict__ d_row_off,
                                        const uint32_t *__restrict__ d_row_len,
                                        const uint32_t *__restrict__ dst_offsets,
                                        uint8_t *__restrict__ dst_chars) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    const uint32_t tid = threadIdx.x;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        if (seg.has_symtable) {
            s_fsst.Load(v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id, loaded_fsst_seg);
        }
        const bool is_dict_fsst = tenzza::storage::IsDictFsstSeg(seg);
        const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
            seg, v.d_packed, v.d_idx, v.d_bytes);
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *coffs =
            (!is_dict_fsst && v.d_fsst_coffs) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr;
        const uint32_t *clens =
            (!is_dict_fsst && v.d_fsst_clens) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t r = tile.start + k;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            const uint32_t sl = d_row_len[abs_row];
            if (sl == 0u || !seg.has_symtable) continue;
            uint32_t co = 0u, cl = 0u;
            if (is_dict_fsst) {
                if (sv.packed && sv.idx_buf) {
                    const uint32_t code = sv.ReadCodeUnchecked(r);
                    const auto sp = sv.ReadEntryRaw(code);
                    if (sp.is_null == 0u && sp.len > 0u && sp.ptr != nullptr) {
                        co = static_cast<uint32_t>(sp.ptr - sv.seg_bytes);
                        cl = sp.len;
                    }
                }
            } else if (coffs && clens) {
                co = coffs[r];
                cl = clens[r];
            }
            FsstDecodeSliceTo<CaseMode>(seg_bytes, co, cl, s_fsst.sym, s_fsst.slen,
                                        d_row_off[abs_row], sl, dst_chars + dst_offsets[abs_row]);
        }
    }
}

// DICT_FSST O(|dict|) entry evaluator (Mode 0=Pred with exact FSST-symbol bit-parallel
// Shift-And NFA composition, 1=Len/Strpos, 2=Xform)
template <int Mode, bool HasWildcard = false>
__launch_bounds__(256)
__global__ void DictFsstEntryKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                    uint32_t num_tiles, int32_t op_kind, CompiledPatternDev cp,
                                    SliceParamsDev sp_desc, uint8_t *__restrict__ d_epred,
                                    uint32_t *__restrict__ d_eoff, uint32_t *__restrict__ d_elen,
                                    uint32_t *__restrict__ d_df_elen,
                                    uint32_t *__restrict__ d_non_ascii,
                                    unsigned long long *__restrict__ d_df_dict_bytes) {
    using SmemT = std::conditional_t<Mode == kModePred, FsstSmemPred,
                  std::conditional_t<Mode == kModeLen, FsstSmemLen, FsstSmemXform>>;
    __shared__ SmemT smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    const bool is_empty_order_pred =
        (Mode == kModePred) && (cp.total_len == 0u) &&
        (op_kind >= TENZZA_STR_OP_EQ && op_kind <= TENZZA_STR_OP_GE);
    const bool use_sym_nfa =
        (Mode == kModePred) && !is_empty_order_pred && (cp.use_shift_and != 0u) &&
        (cp.d_char_mask != nullptr) && (cp.has_wildcard == 0u) && (cp.num_segments == 1u) &&
        (cp.seg_lengths[0] >= 1u) && (cp.seg_lengths[0] <= 31u) &&
        ((op_kind == TENZZA_STR_OP_CONTAINS) ||
         (op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT && cp.anchored_start == 0u &&
          cp.anchored_end == 0u));
    const bool is_strpos = (Mode == kModeLen) && (op_kind == TENZZA_STR_OP_STRPOS);
    const bool is_utf8 = (op_kind == TENZZA_STR_OP_LENGTH_UTF8);
    const bool check_ascii =
        (Mode == kModeXform) &&
        (op_kind == TENZZA_STR_OP_LOWER_ASCII || op_kind == TENZZA_STR_OP_UPPER_ASCII);
    const bool check_utf8_bmp =
        (Mode == kModeXform) &&
        (op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP || op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP);

    const uint32_t nfa_len = use_sym_nfa ? cp.seg_lengths[0] : 1u;
    const uint32_t nfa_bbase = use_sym_nfa ? static_cast<uint32_t>(cp.seg_bit_base[0]) : 0u;
    const uint32_t nfa_pat_mask = (1u << nfa_len) - 1u;
    const uint32_t nfa_accept = 1u << (nfa_len - 1u);
    const uint32_t nfa_state_mask = nfa_accept - 1u;

    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if (((Mode == kModePred && !is_empty_order_pred) || is_strpos) && cp.use_shift_and &&
            cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        if constexpr (Mode == kModePred) {
            if (tid == 0u) smem.enc_mode = 0u;
        }
        __syncthreads();
    }
    uint32_t l_non_ascii = 0u;
    uint64_t l_dict_bytes = 0ULL;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        if (seg.has_symtable) {
            if constexpr (Mode == kModePred) {
                if (use_sym_nfa) {
                    tenzza::storage::BlockFsstSymCache::LoadTransformOnly(
                        v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id, loaded_fsst_seg,
                        [&](uint32_t i, uint64_t sw, uint8_t sl) {
                            const uint32_t sl32 = (sl > 8u) ? 8u : static_cast<uint32_t>(sl);
                            uint32_t surv = nfa_state_mask;
                            uint32_t gen = 0u;
                            uint32_t hit_in = 0u;
                            bool self_hit = false;
                            for (uint32_t r = 0u; r < sl32; ++r) {
                                const uint8_t ch =
                                    static_cast<uint8_t>((sw >> (r << 3u)) & 0xFFu);
                                const uint32_t mb =
                                    static_cast<uint32_t>(smem.cm[ch] >> nfa_bbase) & nfa_pat_mask;
                                surv = (surv << 1u) & mb;
                                if ((surv & nfa_accept) != 0u) {
                                    hit_in |= (1u << (nfa_len - 2u - r));
                                }
                                gen = ((gen << 1u) | 1u) & mb;
                                if ((gen & nfa_accept) != 0u) {
                                    self_hit = true;
                                }
                            }
                            smem.nfa[i] = FsstSymNfaTrans{
                                surv & nfa_state_mask,
                                gen & nfa_state_mask,
                                hit_in | (self_hit ? 0x80000000u : 0u),
                                sl32,
                            };
                        });
                } else {
                    const bool reloaded = smem.cache.Load(v.d_fsst_syms, v.d_fsst_slens,
                                                          seg.fsst_seg_id, loaded_fsst_seg);
                    if constexpr (!HasWildcard) {
                        if (reloaded) {
                            if (tid == 0u) {
                                BuildFsstLiteralEncInSmem(
                                    smem.cache.sym, smem.cache.slen, op_kind, cp, smem.enc_pat,
                                    smem.enc_len, smem.enc_hash, smem.enc_plain_len,
                                    smem.enc_mode);
                            }
                            __syncthreads();
                        }
                    }
                }
            } else if constexpr (Mode == kModeLen) {
                if (is_strpos) {
                    const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                    smem.cache.LoadWith(v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id,
                                        loaded_fsst_seg, [&](uint32_t i, uint64_t, uint8_t) {
                                            smem.utf8[i] = v.d_fsst_utf8_lens[fbase + i];
                                        });
                } else {
                    smem.cache.LoadLenOnly(is_utf8 ? v.d_fsst_utf8_lens : v.d_fsst_slens,
                                           seg.fsst_seg_id, loaded_fsst_seg);
                }
            } else {
                const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                smem.cache.LoadWith(
                    v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id, loaded_fsst_seg,
                    [&](uint32_t i, uint64_t sw, uint8_t sl) {
                        smem.utf8[i] = v.d_fsst_utf8_lens[fbase + i];
                        if (check_ascii || check_utf8_bmp) {
                            const uint32_t sl32 = static_cast<uint32_t>(sl);
                            const uint64_t lmask =
                                (sl32 >= 8u)
                                    ? ~0ULL
                                    : ((sl32 == 0u) ? 0ULL : ((1ULL << (sl32 << 3u)) - 1ULL));
                            smem.non_ascii[i] =
                                ((sw & lmask & 0x8080808080808080ULL) != 0ULL) ? 1u : 0u;
                        }
                        if (i < 4u) {
                            smem.has_nl[i] =
                                v.d_fsst_has_nl[static_cast<size_t>(seg.fsst_seg_id) * 4u + i];
                        }
                    });
            }
        }
        const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
            seg, nullptr, v.d_idx, v.d_bytes, v.d_local_weights);
        const uint8_t *bytes = sv.seg_bytes;
        const uint32_t *weights = sv.weights;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t code = tile.start + k;
            if (sv.IsNullCode(code) || !sv.idx_buf) {
                if constexpr (Mode == kModePred) d_epred[seg.weights_off + code] = 0u;
                else if constexpr (Mode == kModeLen) d_elen[seg.weights_off + code] = 0u;
                else {
                    d_eoff[seg.weights_off + code] = 0u;
                    d_elen[seg.weights_off + code] = 0u;
                    if (d_df_elen) d_df_elen[seg.weights_off + code] = 0u;
                }
                continue;
            }
            const auto sp = sv.ReadEntryRaw(code);
            if (sp.is_null != 0u) {
                if constexpr (Mode == kModePred) d_epred[seg.weights_off + code] = 0u;
                else if constexpr (Mode == kModeLen) d_elen[seg.weights_off + code] = 0u;
                else {
                    d_eoff[seg.weights_off + code] = 0u;
                    d_elen[seg.weights_off + code] = 0u;
                    if (d_df_elen) d_df_elen[seg.weights_off + code] = 0u;
                }
                continue;
            }
            const uint32_t cl = (sv.IsFsst() && sp.ptr != nullptr) ? sp.len : 0u;
            const uint32_t co = (cl > 0u) ? static_cast<uint32_t>(sp.ptr - bytes) : 0u;
            if constexpr (Mode == kModePred) {
                uint8_t hit = 0u;
                if (is_empty_order_pred) {
                    if (op_kind == TENZZA_STR_OP_LT) hit = 0u;
                    else if (op_kind == TENZZA_STR_OP_GE) hit = 1u;
                    else if (op_kind == TENZZA_STR_OP_EQ || op_kind == TENZZA_STR_OP_LE) {
                        hit = (cl == 0u) ? 1u : 0u;
                    } else {
                        hit = (cl > 0u) ? 1u : 0u;
                    }
                } else if (use_sym_nfa) {
                    bool matched = false;
                    uint32_t st = 0u;
                    const uint8_t *cp_bytes = bytes + co;
                    for (uint32_t i = 0u; i < cl;) {
                        const uint8_t c = cp_bytes[i];
                        if (c == 255u) {
                            if (i + 1u < cl) {
                                const uint8_t lit = cp_bytes[i + 1u];
                                const uint32_t mb =
                                    static_cast<uint32_t>(smem.cm[lit] >> nfa_bbase) &
                                    nfa_pat_mask;
                                st = ((st << 1u) | 1u) & mb;
                                if ((st & nfa_accept) != 0u) {
                                    matched = true;
                                    break;
                                }
                            }
                            i += 2u;
                        } else {
                            const FsstSymNfaTrans tr = smem.nfa[c];
                            if (((tr.hit_m & 0x80000000u) != 0u) || ((st & tr.hit_m) != 0u)) {
                                matched = true;
                                break;
                            }
                            st = ((st << tr.slen) & tr.and_m) | tr.gen_m;
                            i += 1u;
                        }
                    }
                    hit = (matched != (cp.negated != 0u)) ? 1u : 0u;
                } else if constexpr (HasWildcard) {
                    hit = FsstEvalLikeWildcardUtf8(op_kind, bytes, co, cl, smem.cache.sym,
                                                   smem.cache.slen, cp)
                              ? 1u
                              : 0u;
                } else {
                    bool ok = false;
                    const bool decided =
                        (seg.has_symtable != 0u) &&
                        EvalFsstEncodedFastPath((cl > 0u) ? (bytes + co) : nullptr, cl,
                                                smem.enc_plain_len, smem.enc_pat,
                                                smem.enc_len, smem.enc_hash, smem.enc_mode, ok);
                    if (!decided) {
                        ok = FsstEvalPredicate(op_kind, bytes, co, cl, smem.cache.sym,
                                               smem.cache.slen, cp, cm_ptr);
                    }
                    hit = ok ? 1u : 0u;
                }
                d_epred[seg.weights_off + code] = hit;
            } else if constexpr (Mode == kModeLen) {
                uint32_t res = 0u;
                if (is_strpos) {
                    res = FsstEvalStrpos(bytes, co, cl, smem.cache.sym, smem.cache.slen, smem.utf8,
                                         cp, cm_ptr);
                } else if (cl > 0u) {
                    res = is_utf8 ? FsstMeasureUtf8Len(bytes, co, cl, smem.cache.slen)
                                  : FsstMeasureLen(bytes, co, cl, smem.cache.slen);
                }
                d_elen[seg.weights_off + code] = res;
            } else {
                uint32_t so = 0u, sl = 0u;
                const bool active = (!weights) || (weights[code] > 0u);
                if (cl > 0u && active) {
                    if (op_kind == TENZZA_STR_OP_HOST_EXTRACT) {
                        uint32_t dec_bytes_unused = 0u;
                        (void)tenzza::tl::FsstFindDelimitedCaptureSlice(
                            bytes, co, cl, smem.cache.sym, smem.cache.slen, smem.has_nl,
                            sp_desc.capture, so, sl, dec_bytes_unused);
                    } else if (op_kind == TENZZA_STR_OP_TRIM_WS ||
                               op_kind == TENZZA_STR_OP_LTRIM_WS ||
                               op_kind == TENZZA_STR_OP_RTRIM_WS) {
                        FsstFindTrimSlice(bytes, co, cl, smem.cache.sym, smem.cache.slen, op_kind,
                                          so, sl);
                    } else if (op_kind == TENZZA_STR_OP_TRIM_CHARS ||
                               op_kind == TENZZA_STR_OP_LTRIM_CHARS ||
                               op_kind == TENZZA_STR_OP_RTRIM_CHARS) {
                        FsstFindTrimCharsSlice(bytes, co, cl, smem.cache.sym, smem.cache.slen,
                                               op_kind, sp_desc.trim_chars, so, sl);
                    } else if (op_kind == TENZZA_STR_OP_LEFT_UTF8 ||
                               op_kind == TENZZA_STR_OP_RIGHT_UTF8) {
                        FsstFindLeftRightSlice(bytes, co, cl, smem.cache.sym, smem.cache.slen,
                                               smem.utf8, sp_desc.slice_len,
                                               op_kind == TENZZA_STR_OP_RIGHT_UTF8, so, sl);
                    } else if (check_ascii) {
                        bool na = false;
                        sl = FsstMeasureLenAndCheckAscii(bytes, co, cl, smem.cache.slen,
                                                         smem.non_ascii, na);
                        if (na) l_non_ascii = 1u;
                        so = 0u;
                    } else if (check_utf8_bmp) {
                        bool unsup = false;
                        sl = (op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP)
                                 ? FsstMeasureLenAndCheckUtf8Bmp<true>(bytes, co, cl,
                                                                       smem.cache.sym,
                                                                       smem.cache.slen,
                                                                       smem.non_ascii, unsup)
                                 : FsstMeasureLenAndCheckUtf8Bmp<false>(bytes, co, cl,
                                                                        smem.cache.sym,
                                                                        smem.cache.slen,
                                                                        smem.non_ascii, unsup);
                        if (unsup) l_non_ascii = 1u;
                        so = 0u;
                    } else {
                        FsstFindSubstrSlice(bytes, co, cl, smem.cache.sym, smem.cache.slen,
                                            smem.utf8, sp_desc, so, sl);
                    }
                    l_dict_bytes += static_cast<uint64_t>(sl);
                }
                d_eoff[seg.weights_off + code] = so;
                d_elen[seg.weights_off + code] = sl;
                if (d_df_elen) d_df_elen[seg.weights_off + code] = sl;
            }
        }
    }
    if constexpr (Mode == kModeXform) {
        if (d_df_dict_bytes) BlockAccumBytes(smem.bytes, l_dict_bytes, d_df_dict_bytes);
        if (l_non_ascii && d_non_ascii) atomicOr(d_non_ascii, 1u);
    }
}

template <int CaseMode = 0>
__global__ void DictFsstWriteXformEntryKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                              uint32_t num_tiles,
                                              const uint32_t *__restrict__ d_eoff,
                                              const uint32_t *__restrict__ d_df_elen,
                                              const uint32_t *__restrict__ d_df_eoff,
                                              uint8_t *__restrict__ d_df_bytes) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    const uint32_t tid = threadIdx.x;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        if (seg.has_symtable) {
            s_fsst.Load(v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id, loaded_fsst_seg);
        }
        const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
            seg, nullptr, v.d_idx, v.d_bytes);
        if (sv.IsFsst() && sv.valid_kind != TENZZA_VALID_ALL_NULL && sv.idx_buf && sv.seg_bytes) {
            for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
                const uint32_t code = tile.start + k;
                if (sv.IsNullCode(code)) continue;
                const uint32_t slot = seg.weights_off + code;
                const uint32_t sl = d_df_elen[slot];
                if (sl == 0u) continue;
                const auto sp = sv.ReadEntryRaw(code);
                if (sp.is_null == 0u && sp.len > 0u && sp.ptr != nullptr) {
                    const uint32_t co = static_cast<uint32_t>(sp.ptr - sv.seg_bytes);
                    FsstDecodeSliceTo<CaseMode>(sv.seg_bytes, co, sp.len, s_fsst.sym, s_fsst.slen,
                                                d_eoff[slot], sl, d_df_bytes + d_df_eoff[slot]);
                }
            }
        }
    }
}

__launch_bounds__(256)
__global__ void DictFsstBroadcastCopyKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                            uint32_t num_tiles,
                                            const uint32_t *__restrict__ d_df_eoff,
                                            const uint32_t *__restrict__ d_df_elen,
                                            const uint8_t *__restrict__ d_df_bytes,
                                            const uint32_t *__restrict__ dst_offsets,
                                            uint8_t *__restrict__ dst_chars) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint8_t *packed = v.d_packed ? (v.d_packed + seg.packed_off) : nullptr;
        const uint64_t *vwords = SegValidPtr(v, seg);
        if (!packed || seg.valid_kind == TENZZA_VALID_ALL_NULL) continue;
        const uint64_t base_row = seg.row_start + static_cast<uint64_t>(tile.start);
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t r = tile.start + k;
            if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
            const uint32_t code = UnpackBitpackedU32(packed, r, seg.bit_width);
            if (code == 0u || code >= seg.num_entries || code == seg.empty_code) continue;
            const uint32_t slot = seg.weights_off + code;
            const uint32_t sl = d_df_elen[slot];
            if (sl == 0u) continue;
            const uint64_t abs_row = base_row + static_cast<uint64_t>(k);
            CopyBytesBulk<0>(dst_chars + dst_offsets[abs_row], d_df_bytes + d_df_eoff[slot], sl,
                             d_df_bytes);
        }
    }
}

__launch_bounds__(256)
__global__ void ZeroLocalDictNullPredKernel(const VarcharNativeSegDesc *__restrict__ d_segs,
                                            uint32_t num_segs,
                                            uint8_t *__restrict__ d_epred) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t s = blockIdx.x * kBlockThreads + threadIdx.x; s < num_segs; s += stride) {
        const auto seg = d_segs[s];
        if (!tenzza::storage::IsDictSeg(seg) || seg.num_entries == 0u) {
            continue;
        }
        d_epred[seg.weights_off] = 0u;
        if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            for (uint32_t c = 1u; c < seg.num_entries; ++c) {
                d_epred[seg.weights_off + c] = 0u;
            }
        }
    }
}

__launch_bounds__(256)
__global__ void SumMatchingLocalDictWeightsKernel(const uint8_t *__restrict__ d_epred,
                                                  const uint32_t *__restrict__ d_local_weights,
                                                  uint64_t total_dict,
                                                  unsigned long long *__restrict__ d_total) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local = 0ULL;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_epred) & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(d_local_weights) & 15u) == 0u);
    if (aligned16) {
        const uint64_t vec_n = total_dict >> 2u;
        const auto *ep4 = reinterpret_cast<const uchar4 *>(d_epred);
        const auto *wt4 = reinterpret_cast<const uint4 *>(d_local_weights);
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; i < vec_n;
             i += stride) {
            const uchar4 p = ep4[i];
            if ((p.x | p.y | p.z | p.w) != 0u) {
                const uint4 w = wt4[i];
                if (p.x) local += static_cast<uint64_t>(w.x);
                if (p.y) local += static_cast<uint64_t>(w.y);
                if (p.z) local += static_cast<uint64_t>(w.z);
                if (p.w) local += static_cast<uint64_t>(w.w);
            }
        }
        for (uint64_t e = (vec_n << 2u) + static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid;
             e < total_dict; e += stride) {
            if (d_epred[e] != 0u) local += static_cast<uint64_t>(d_local_weights[e]);
        }
    } else {
        for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; e < total_dict;
             e += stride) {
            if (d_epred[e] != 0u) local += static_cast<uint64_t>(d_local_weights[e]);
        }
    }
    BlockAccumBytes(s_sum, local, d_total);
}

__launch_bounds__(256)
__global__ void SumMatchingLocalDictWeightsTiledKernel(
    NativeS1View v, const SegTile *__restrict__ tiles, uint32_t num_tiles,
    const uint8_t *__restrict__ d_epred, unsigned long long *__restrict__ d_total) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t local = 0ULL;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        if (seg.valid_kind == TENZZA_VALID_ALL_NULL) continue;
        const uint8_t *ep = d_epred + seg.weights_off;
        const uint32_t *wt = v.d_local_weights + seg.weights_off;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t code = tile.start + k;
            if (code != 0u && ep[code] != 0u) {
                local += static_cast<uint64_t>(wt[code]);
            }
        }
    }
    BlockAccumBytes(s_sum, local, d_total);
}

int32_t EvalLocalDictCountPred(const GpuVarcharNativeCompCol &col,
                               const LocalDictEligibility &elig, int32_t op_kind,
                               HostPreparedPattern &hp, uint64_t *h_count_out,
                               int32_t device_id) {
    if (col.total_rows == 0ULL || !elig.has_any_local_dict || col.total_local_entries == 0ULL) {
        *h_count_out = 0ULL;
        return TENZZA_STRING_OK;
    }
    const size_t total_dict = static_cast<size_t>(col.total_local_entries);
    LocalDictPredPlan plan;
    BuildLocalDictPredPlan(col, op_kind, hp, plan);

    std::vector<SegTile> red_tiles;
    if (!elig.weights_dense) {
        for (uint32_t s = 0u; s < col.num_segs; ++s) {
            const auto &seg = col.h_segs[s];
            if (!tenzza::storage::IsDictSeg(seg) || seg.valid_kind == TENZZA_VALID_ALL_NULL) {
                continue;
            }
            for (uint32_t o = 0u; o < seg.num_entries; o += kSliceAggEntryTile) {
                red_tiles.push_back(
                    {s, o, std::min(kSliceAggEntryTile, seg.num_entries - o), 0u});
            }
        }
    }

    size_t need = kScratchAlign * 2u;
    if (!AddPatternScratch(need, hp) || !AddAligned(need, total_dict, 1u) ||
        (!plan.dict_swar_t.empty() && !AddAligned(need, plan.dict_swar_t.size(), sizeof(SegTile))) ||
        (!plan.dict_et.empty() && !AddAligned(need, plan.dict_et.size(), sizeof(SegTile))) ||
        (!plan.dict_fsst_et.empty() &&
         !AddAligned(need, plan.dict_fsst_et.size(), sizeof(SegTile))) ||
        (!red_tiles.empty() && !AddAligned(need, red_tiles.size(), sizeof(SegTile)))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    ScopedDeviceBuf df_mat_buf(device_id);
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_total = ba.Alloc<unsigned long long>(1u);
    uint8_t *d_epred = ba.Alloc<uint8_t>(total_dict);
    if (!d_total || !d_epred) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_total, 0, sizeof(unsigned long long), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const NativeS1View nv = MakeNativeS1View(col);
    const int32_t prc = LaunchLocalDictPredEval(col, nv, op_kind, hp, plan,
                                                elig.has_all_null_local_dict, ba, stream, d_epred);
    if (prc != TENZZA_STRING_OK) return prc;

    if (elig.weights_dense) {
        const uint32_t red_grid =
            std::max<uint32_t>(1u, std::min<uint32_t>(256u, GridBlocksFor((total_dict + 3u) >> 2u)));
        SumMatchingLocalDictWeightsKernel<<<red_grid, kBlockThreads, 0, stream>>>(
            d_epred, nv.d_local_weights, static_cast<uint64_t>(total_dict), d_total);
    } else if (!red_tiles.empty()) {
        SegTile *d_rt = ba.Alloc<SegTile>(red_tiles.size());
        if (!d_rt ||
            HipFail(hipMemcpyAsync(d_rt, red_tiles.data(), red_tiles.size() * sizeof(SegTile),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        SumMatchingLocalDictWeightsTiledKernel<<<TileGrid(red_tiles.size()), kBlockThreads, 0, stream>>>(
            nv, d_rt, static_cast<uint32_t>(red_tiles.size()), d_epred, d_total);
    }

    auto *h_total = reinterpret_cast<unsigned long long *>(sc.h_meta());
    *h_total = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_total, d_total, sizeof(unsigned long long), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    *h_count_out = static_cast<uint64_t>(*h_total);
    return TENZZA_STRING_OK;
}

#include "string/string_mask_pred.hpp"

} // namespace

int32_t EvalNativeCompCol(const GpuVarcharNativeCompCol &col, int32_t op_kind,
                          HostPreparedPattern &hp, const SliceParamsDev &sp_desc,
                          TenzzaColumnView *dst_out, int32_t device_id) {
    const uint64_t n = col.total_rows;
    if (n == 0u) return HandleEmptyOutput(op_kind, dst_out, device_id);
    const bool is_pred = IsPredOp(op_kind), is_len = IsLenOp(op_kind), is_xform = IsXformOp(op_kind);
    const bool needs_pat = NeedsPatternOp(op_kind);
    const int case_mode = CaseFoldModeForOp(op_kind);
    const bool is_empty_pred =
        is_pred && (hp.dev.total_len == 0u) &&
        (op_kind == TENZZA_STR_OP_EQ || op_kind == TENZZA_STR_OP_NEQ || op_kind == TENZZA_STR_OP_LE ||
         op_kind == TENZZA_STR_OP_GT);
    const bool direct_bitmask_mode =
        is_empty_pred && (dst_out->dtype == TENZZA_DTYPE_BOOL) && (dst_out->d_data == nullptr) &&
        (dst_out->d_valid_bits != nullptr);
    if (!is_xform && !direct_bitmask_mode && !dst_out->d_data) return TENZZA_STRING_ERR_INVALID_ARG;
    if (is_xform && !dst_out->d_offs) return TENZZA_STRING_ERR_INVALID_ARG;
    if (is_empty_pred) {
        const bool want_non_empty = (op_kind == TENZZA_STR_OP_NEQ || op_kind == TENZZA_STR_OP_GT);
        return EvalNativeCompEmptyPred(col, want_non_empty, direct_bitmask_mode, dst_out,
                                       device_id);
    }

    const bool is_pure_literal_contains =
        is_pred && (hp.dev.has_wildcard == 0u) && (hp.dev.num_segments == 1u) &&
        (hp.dev.seg_lengths[0] >= 1u) && (hp.dev.seg_lengths[0] <= kSwarMaxNeedle) &&
        ((op_kind == TENZZA_STR_OP_CONTAINS) ||
         (op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT && hp.dev.anchored_start == 0u &&
          hp.dev.anchored_end == 0u));
    const size_t total_dict = static_cast<size_t>(col.total_local_entries);
    const auto elig = tenzza::storage::CheckVNativeDictEligibility(col, true);
    const bool has_plain_ld = elig.has_plain_local_dict;
    const uint64_t total_local_dict_bytes = elig.plain_local_dict_bytes;
    const bool use_local_dict_swar = is_pure_literal_contains && (total_dict > 0u) && has_plain_ld;
    const uint32_t swar_tile_bytes =
        (total_local_dict_bytes > (256ULL << 20u))   ? (kSwarChunkBytes * 64u)
        : (total_local_dict_bytes > (64ULL << 20u))  ? (kSwarChunkBytes * 16u)
                                                     : kSwarChunkBytes;
    const uint32_t swar_needle_len = use_local_dict_swar ? hp.dev.seg_lengths[0] : 0u;

    std::vector<SegTile> dict_et, dict_fsst_et, dict_swar_t, dict_rt, dict_plain_copy_rt,
        dict_fsst_copy_rt, fsst_rt, uncomp_rt;
    if (use_local_dict_swar) {
        dict_swar_t.reserve(static_cast<size_t>(total_local_dict_bytes / swar_tile_bytes) +
                            col.num_segs + 16u);
    }
    if (total_dict > 0u) {
        dict_rt.reserve(static_cast<size_t>(n / kLocalDictRowTile) + col.num_segs + 16u);
    }
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        auto push_rows = [&](std::vector<SegTile> &dst, uint32_t tile_rows) {
            for (uint32_t o = 0u; o < seg.row_count; o += tile_rows) {
                dst.push_back({s, o, std::min(tile_rows, seg.row_count - o), 0u});
            }
        };
        if (tenzza::storage::IsLocalDictSeg(seg)) {
            if (use_local_dict_swar) {
                if (seg.num_entries > 1u && seg.bytes_len >= swar_needle_len) {
                    for (uint32_t o = 0u; o < seg.bytes_len; o += swar_tile_bytes) {
                        if (seg.bytes_len - o < swar_needle_len) break;
                        dict_swar_t.push_back(
                            {s, o, std::min(swar_tile_bytes, seg.bytes_len - o), 0u});
                    }
                }
            } else if (is_pred && tenzza::storage::IsSortedLexDictSeg(seg) &&
                       IsSortedLexRangePred(op_kind, hp.dev)) {
                dict_et.push_back({s, 0u, seg.num_entries, 0u});
            } else {
                for (uint32_t o = 0u; o < seg.num_entries; o += kDictEntryTile) {
                    dict_et.push_back({s, o, std::min(kDictEntryTile, seg.num_entries - o), 0u});
                }
            }
            push_rows(dict_rt, kLocalDictRowTile);
            if (is_xform) push_rows(dict_plain_copy_rt, kLocalDictRowTile);
        } else if (tenzza::storage::HasDictFsstSymtable(seg) && (is_pred || is_len || is_xform) &&
                   seg.num_entries > 0u && total_dict > 0u &&
                   seg.weights_off <= static_cast<uint64_t>(total_dict) &&
                   static_cast<uint64_t>(seg.num_entries) <=
                       static_cast<uint64_t>(total_dict) - seg.weights_off) {
            for (uint32_t o = 0u; o < seg.num_entries; o += kDictEntryTile) {
                dict_fsst_et.push_back({s, o, std::min(kDictEntryTile, seg.num_entries - o), 0u});
            }
            push_rows(dict_rt, kLocalDictRowTile);
            if (is_xform) push_rows(dict_fsst_copy_rt, kNativeRowTile);
        } else if (tenzza::storage::IsFsstEncodedSeg(seg)) {
            push_rows(fsst_rt, kNativeRowTile);
        } else {
            push_rows(uncomp_rt, kNativeRowTile);
        }
    }

    const bool has_df_xform = is_xform && !dict_fsst_et.empty();
    const bool need_vbytes = (dst_out->d_valid_bits != nullptr);
    size_t scan_count = 0u, scan_temp = 0u, df_scan_temp = 0u;
    if (is_xform) {
        if (n >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        }
        scan_count = static_cast<size_t>(n) + 1u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_temp,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), scan_count,
                                                nullptr))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (has_df_xform) {
            if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, df_scan_temp,
                                                    static_cast<const uint32_t *>(nullptr),
                                                    static_cast<uint32_t *>(nullptr), total_dict,
                                                    nullptr))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            if (df_scan_temp > scan_temp) scan_temp = df_scan_temp;
        }
    }

    size_t need = kScratchAlign * 2u;
    if ((needs_pat && !AddPatternScratch(need, hp)) ||
        (!dict_et.empty() && !AddAligned(need, dict_et.size(), sizeof(SegTile))) ||
        (!dict_fsst_et.empty() && !AddAligned(need, dict_fsst_et.size(), sizeof(SegTile))) ||
        (!dict_swar_t.empty() && !AddAligned(need, dict_swar_t.size(), sizeof(SegTile))) ||
        (!dict_rt.empty() && !AddAligned(need, dict_rt.size(), sizeof(SegTile))) ||
        (!dict_plain_copy_rt.empty() &&
         !AddAligned(need, dict_plain_copy_rt.size(), sizeof(SegTile))) ||
        (!dict_fsst_copy_rt.empty() &&
         !AddAligned(need, dict_fsst_copy_rt.size(), sizeof(SegTile))) ||
        (!fsst_rt.empty() && !AddAligned(need, fsst_rt.size(), sizeof(SegTile))) ||
        (!uncomp_rt.empty() && !AddAligned(need, uncomp_rt.size(), sizeof(SegTile))) ||
        (need_vbytes && !AddAligned(need, static_cast<size_t>(n), 1u)) ||
        (total_dict > 0u && is_pred && !AddAligned(need, total_dict, 1u)) ||
        (total_dict > 0u && is_len && !AddAligned(need, total_dict, sizeof(uint32_t))) ||
        (total_dict > 0u && is_xform &&
         (!AddAligned(need, total_dict, sizeof(uint32_t)) ||
          !AddAligned(need, total_dict, sizeof(uint32_t)))) ||
        (has_df_xform &&
         (!AddAligned(need, total_dict, sizeof(uint32_t)) ||
          !AddAligned(need, total_dict, sizeof(uint32_t)))) ||
        (is_xform && (!AddAligned(need, static_cast<size_t>(n), sizeof(uint32_t)) ||
                      !AddAligned(need, scan_count, sizeof(uint32_t)) ||
                      !AddAligned(need, scan_temp, 1u)))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    ScopedDeviceBuf df_mat_buf(device_id);
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    uint32_t *d_any_null = d_flags;
    uint32_t *d_non_ascii = d_flags ? (d_flags + 1u) : nullptr;
    auto *d_total_bytes = is_xform ? ba.Alloc<unsigned long long>(2u) : nullptr;
    auto *d_df_dict_bytes = (is_xform && d_total_bytes) ? (d_total_bytes + 1u) : nullptr;
    uint32_t *d_row_off = is_xform ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_row_len = is_xform ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    const size_t temp_alloc = is_xform ? AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) : 0u;
    void *d_temp = is_xform ? ba.AllocBytes(temp_alloc) : nullptr;
    uint8_t *d_row_valid = need_vbytes ? ba.Alloc<uint8_t>(static_cast<size_t>(n)) : nullptr;
    if (!d_flags || (need_vbytes && !d_row_valid) ||
        (is_xform && (!d_total_bytes || !d_row_off || !d_row_len || !d_temp))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        (is_xform &&
         (HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long) * 2u, stream)) ||
          HipFail(hipMemsetAsync(d_row_len + n, 0, sizeof(uint32_t), stream))))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (needs_pat) {
        const int32_t prc = UploadPattern(hp, ba, stream);
        if (prc != TENZZA_STRING_OK) return prc;
    }

    auto up_tiles = [&](const std::vector<SegTile> &ht, SegTile *&dt) -> bool {
        dt = nullptr;
        if (ht.empty()) return true;
        dt = ba.Alloc<SegTile>(ht.size());
        return dt && !HipFail(hipMemcpyAsync(dt, ht.data(), ht.size() * sizeof(SegTile),
                                             hipMemcpyHostToDevice, stream));
    };
    SegTile *d_det = nullptr, *d_dfet = nullptr, *d_dswar = nullptr, *d_drt = nullptr,
            *d_dpcrt = nullptr, *d_dfcrt = nullptr, *d_frt = nullptr, *d_urt = nullptr;
    if (!up_tiles(dict_et, d_det) || !up_tiles(dict_fsst_et, d_dfet) ||
        !up_tiles(dict_swar_t, d_dswar) || !up_tiles(dict_rt, d_drt) ||
        !up_tiles(dict_plain_copy_rt, d_dpcrt) || !up_tiles(dict_fsst_copy_rt, d_dfcrt) ||
        !up_tiles(fsst_rt, d_frt) || !up_tiles(uncomp_rt, d_urt)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const NativeS1View nv = MakeNativeS1View(col);
    const bool has_local_dict =
        (total_dict > 0u) &&
        (!dict_et.empty() || !dict_fsst_et.empty() || !dict_rt.empty() || !dict_swar_t.empty());
    uint32_t *d_xform_eo = nullptr;
    uint32_t *d_xform_df_el = nullptr;
    uint32_t *d_xform_df_eo = nullptr;
    auto dispatch_mode = [&](auto mode_tag) -> int32_t {
        constexpr int M = decltype(mode_tag)::value;
        if (has_local_dict) {
            uint8_t *d_ep = (M == kModePred) ? ba.Alloc<uint8_t>(total_dict) : nullptr;
            uint32_t *d_eo = (M == kModeXform) ? ba.Alloc<uint32_t>(total_dict) : nullptr;
            uint32_t *d_el = (M != kModePred) ? ba.Alloc<uint32_t>(total_dict) : nullptr;
            uint32_t *d_df_el = (M == kModeXform && has_df_xform)
                                    ? ba.Alloc<uint32_t>(total_dict)
                                    : nullptr;
            uint32_t *d_df_eo = (M == kModeXform && has_df_xform)
                                    ? ba.Alloc<uint32_t>(total_dict)
                                    : nullptr;
            if ((M == kModePred && !d_ep) || (M == kModeXform && !d_eo) ||
                (M != kModePred && !d_el) || (M == kModeXform && has_df_xform && (!d_df_el || !d_df_eo))) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }
            if constexpr (M == kModeXform) {
                d_xform_eo = d_eo;
                d_xform_df_el = d_df_el;
                d_xform_df_eo = d_df_eo;
                if (has_df_xform &&
                    HipFail(hipMemsetAsync(d_df_el, 0, total_dict * sizeof(uint32_t), stream))) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
            }
            if constexpr (M == kModePred) {
                if (use_local_dict_swar) {
                    const int init_byte = (hp.dev.negated != 0u) ? 1 : 0;
                    if (HipFail(hipMemsetAsync(d_ep, init_byte, total_dict, stream))) {
                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                    }
                    if (!dict_swar_t.empty()) {
                        const uint8_t *d_needle = hp.dev.d_pat + hp.dev.seg_offsets[0];
                        const uint32_t swar_grid =
                            std::min<uint32_t>(TileGrid(dict_swar_t.size()), 2048u);
                        if (hp.dev.case_insensitive != 0u) {
                            LocalDictSwarContainsKernel<true><<<swar_grid, kBlockThreads, 0, stream>>>(
                                nv, d_dswar, static_cast<uint32_t>(dict_swar_t.size()), d_needle,
                                swar_needle_len, hp.dev.negated, d_ep);
                        } else {
                            LocalDictSwarContainsKernel<false><<<swar_grid, kBlockThreads, 0, stream>>>(
                                nv, d_dswar, static_cast<uint32_t>(dict_swar_t.size()), d_needle,
                                swar_needle_len, hp.dev.negated, d_ep);
                        }
                    }
                } else if (!dict_et.empty()) {
                    LocalDictEntryKernel<M><<<TileGrid(dict_et.size()), kBlockThreads, 0, stream>>>(
                        nv, d_det, static_cast<uint32_t>(dict_et.size()), op_kind, hp.dev, sp_desc,
                        d_ep, d_eo, d_el, d_non_ascii);
                }
                if (!dict_fsst_et.empty()) {
                    if (hp.dev.has_wildcard != 0u) {
                        DictFsstEntryKernel<kModePred, true>
                            <<<TileGrid(dict_fsst_et.size()), kBlockThreads, 0, stream>>>(
                                nv, d_dfet, static_cast<uint32_t>(dict_fsst_et.size()), op_kind,
                                hp.dev, sp_desc, d_ep, nullptr, nullptr, nullptr, nullptr, nullptr);
                    } else {
                        DictFsstEntryKernel<kModePred, false>
                            <<<TileGrid(dict_fsst_et.size()), kBlockThreads, 0, stream>>>(
                                nv, d_dfet, static_cast<uint32_t>(dict_fsst_et.size()), op_kind,
                                hp.dev, sp_desc, d_ep, nullptr, nullptr, nullptr, nullptr, nullptr);
                    }
                }
            } else {
                if (!dict_et.empty()) {
                    LocalDictEntryKernel<M><<<TileGrid(dict_et.size()), kBlockThreads, 0, stream>>>(
                        nv, d_det, static_cast<uint32_t>(dict_et.size()), op_kind, hp.dev, sp_desc,
                        d_ep, d_eo, d_el, d_non_ascii);
                }
                if (!dict_fsst_et.empty()) {
                    DictFsstEntryKernel<M>
                        <<<TileGrid(dict_fsst_et.size()), kBlockThreads, 0, stream>>>(
                            nv, d_dfet, static_cast<uint32_t>(dict_fsst_et.size()), op_kind, hp.dev,
                            sp_desc, nullptr, d_eo, d_el, d_df_el, d_non_ascii, d_df_dict_bytes);
                }
            }
            if (!dict_rt.empty()) {
                LocalDictBroadcastKernel<M><<<TileGrid(dict_rt.size()), kBlockThreads, 0, stream>>>(
                    nv, d_drt, static_cast<uint32_t>(dict_rt.size()), dst_out->dtype, d_ep, d_eo,
                    d_el, dst_out->d_data, d_row_off, d_row_len, dst_out->d_lens, d_row_valid,
                    d_any_null, d_total_bytes);
            }
        }
        if (!fsst_rt.empty()) {
            if constexpr (M == kModePred) {
                if (hp.dev.has_wildcard != 0u) {
                    FsstEvalKernel<M, true><<<TileGrid(fsst_rt.size()), kBlockThreads, 0, stream>>>(
                        nv, d_frt, static_cast<uint32_t>(fsst_rt.size()), op_kind, dst_out->dtype,
                        hp.dev, sp_desc, dst_out->d_data, d_row_off, d_row_len, dst_out->d_lens,
                        d_row_valid, d_any_null, d_non_ascii, d_total_bytes);
                } else {
                    FsstEvalKernel<M, false><<<TileGrid(fsst_rt.size()), kBlockThreads, 0, stream>>>(
                        nv, d_frt, static_cast<uint32_t>(fsst_rt.size()), op_kind, dst_out->dtype,
                        hp.dev, sp_desc, dst_out->d_data, d_row_off, d_row_len, dst_out->d_lens,
                        d_row_valid, d_any_null, d_non_ascii, d_total_bytes);
                }
            } else {
                FsstEvalKernel<M, false><<<TileGrid(fsst_rt.size()), kBlockThreads, 0, stream>>>(
                    nv, d_frt, static_cast<uint32_t>(fsst_rt.size()), op_kind, dst_out->dtype,
                    hp.dev, sp_desc, dst_out->d_data, d_row_off, d_row_len, dst_out->d_lens,
                    d_row_valid, d_any_null, d_non_ascii, d_total_bytes);
            }
        }
        if (!uncomp_rt.empty()) {
            UncompFlatEvalKernel<M><<<TileGrid(uncomp_rt.size()), kBlockThreads, 0, stream>>>(
                nv, d_urt, static_cast<uint32_t>(uncomp_rt.size()), op_kind, dst_out->dtype, hp.dev,
                sp_desc, dst_out->d_data, d_row_off, d_row_len, dst_out->d_lens, d_row_valid,
                d_any_null, d_non_ascii, d_total_bytes);
        }
        return TENZZA_STRING_OK;
    };

    const int32_t mrc = is_pred ? dispatch_mode(std::integral_constant<int, kModePred>{})
                      : is_len  ? dispatch_mode(std::integral_constant<int, kModeLen>{})
                                : dispatch_mode(std::integral_constant<int, kModeXform>{});
    if (mrc != TENZZA_STRING_OK) return mrc;

    if (need_vbytes) {
        PackValidBytesToBitmaskKernel<<<GridBlocksFor((n + 63ULL) >> 6u), kBlockThreads, 0, stream>>>(
            d_row_valid, n, dst_out->d_valid_bits, d_any_null);
    }

    struct XMeta {
        uint32_t any_null, non_ascii;
        unsigned long long total_bytes;
        unsigned long long df_dict_bytes;
    };
    auto *hm = reinterpret_cast<XMeta *>(sc.h_meta());
    hm->total_bytes = 0ULL;
    hm->df_dict_bytes = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&hm->any_null, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        (is_xform && HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes,
                                            sizeof(unsigned long long) * 2u, hipMemcpyDeviceToHost,
                                            stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (case_mode != 0 && hm->non_ascii != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    if (is_xform) {
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        const int32_t crc = CheckOutCap(total_bytes, n, dst_out);
        if (crc != TENZZA_STRING_OK) return crc;
        guard.dirty = true;
        size_t exec_temp = temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_row_len, dst_out->d_offs,
                                                scan_count, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        bool use_df_dict_copy = false;
        const uint64_t df_dict_bytes = static_cast<uint64_t>(hm->df_dict_bytes);
        constexpr uint64_t kMaxDictFsstXformMatBytes = 256ULL << 20u;
        if (total_bytes > 0u && has_df_xform && df_dict_bytes > 0ULL &&
            df_dict_bytes <= kMaxDictFsstXformMatBytes && d_xform_df_el != nullptr &&
            d_xform_df_eo != nullptr) {
            size_t df_exec_temp = temp_alloc;
            if (!HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, df_exec_temp, d_xform_df_el,
                                                     d_xform_df_eo, total_dict, stream)) &&
                df_mat_buf.Alloc(df_dict_bytes)) {
                use_df_dict_copy = true;
            }
        }
        if (total_bytes > 0u) {
            auto *d_chars = static_cast<uint8_t *>(dst_out->d_data);
            auto launch_copy = [&](auto cm_tag) {
                constexpr int CM = decltype(cm_tag)::value;
                if (!dict_plain_copy_rt.empty()) {
                    SegSliceCopyKernel<CM>
                        <<<TileGrid(dict_plain_copy_rt.size()), kBlockThreads, 0, stream>>>(
                            nv, d_dpcrt, static_cast<uint32_t>(dict_plain_copy_rt.size()),
                            d_row_off, d_row_len, dst_out->d_offs, d_chars);
                }
                if (!dict_fsst_copy_rt.empty()) {
                    if (use_df_dict_copy) {
                        DictFsstWriteXformEntryKernel<CM>
                            <<<TileGrid(dict_fsst_et.size()), kBlockThreads, 0, stream>>>(
                                nv, d_dfet, static_cast<uint32_t>(dict_fsst_et.size()), d_xform_eo,
                                d_xform_df_el, d_xform_df_eo,
                                static_cast<uint8_t *>(df_mat_buf.ptr));
                        DictFsstBroadcastCopyKernel
                            <<<TileGrid(dict_fsst_copy_rt.size()), kBlockThreads, 0, stream>>>(
                                nv, d_dfcrt, static_cast<uint32_t>(dict_fsst_copy_rt.size()),
                                d_xform_df_eo, d_xform_df_el,
                                static_cast<const uint8_t *>(df_mat_buf.ptr), dst_out->d_offs,
                                d_chars);
                    } else {
                        FsstTransformCopyKernel<CM>
                            <<<TileGrid(dict_fsst_copy_rt.size()), kBlockThreads, 0, stream>>>(
                                nv, d_dfcrt, static_cast<uint32_t>(dict_fsst_copy_rt.size()),
                                d_row_off, d_row_len, dst_out->d_offs, d_chars);
                    }
                }
                if (!fsst_rt.empty()) {
                    FsstTransformCopyKernel<CM><<<TileGrid(fsst_rt.size()), kBlockThreads, 0, stream>>>(
                        nv, d_frt, static_cast<uint32_t>(fsst_rt.size()), d_row_off, d_row_len,
                        dst_out->d_offs, d_chars);
                }
                if (!uncomp_rt.empty()) {
                    SegSliceCopyKernel<CM><<<TileGrid(uncomp_rt.size()), kBlockThreads, 0, stream>>>(
                        nv, d_urt, static_cast<uint32_t>(uncomp_rt.size()), d_row_off, d_row_len,
                        dst_out->d_offs, d_chars);
                }
            };
            if (case_mode == 1) launch_copy(std::integral_constant<int, 1>{});
            else if (case_mode == 2) launch_copy(std::integral_constant<int, 2>{});
            else if (case_mode == 3) launch_copy(std::integral_constant<int, 3>{});
            else if (case_mode == 4) launch_copy(std::integral_constant<int, 4>{});
            else launch_copy(std::integral_constant<int, 0>{});
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
        dst_out->byte_count = total_bytes;
    }

    dst_out->row_count = n;
    dst_out->has_nulls = (hm->any_null != 0u) ? 1u : 0u;
    return TENZZA_STRING_OK;
}

void BuildLocalDictPredPlan(const GpuVarcharNativeCompCol &col, int32_t op_kind,
                            const HostPreparedPattern &hp, LocalDictPredPlan &plan) {
    plan = LocalDictPredPlan{};
    const bool is_pure_literal_contains =
        (hp.dev.has_wildcard == 0u) && (hp.dev.num_segments == 1u) &&
        (hp.dev.seg_lengths[0] >= 1u) && (hp.dev.seg_lengths[0] <= kSwarMaxNeedle) &&
        ((op_kind == TENZZA_STR_OP_CONTAINS) ||
         (op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT && hp.dev.anchored_start == 0u &&
          hp.dev.anchored_end == 0u));
    bool has_plain_ld = false;
    uint64_t total_local_dict_bytes = 0ULL;
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (tenzza::storage::IsLocalDictSeg(seg)) {
            has_plain_ld = true;
            if (seg.valid_kind != TENZZA_VALID_ALL_NULL && seg.num_entries > 1u) {
                total_local_dict_bytes += static_cast<uint64_t>(seg.bytes_len);
            }
        }
    }
    plan.use_swar = is_pure_literal_contains && (col.total_local_entries > 0ULL) && has_plain_ld;
    const uint32_t swar_tile_bytes =
        (total_local_dict_bytes > (256ULL << 20u))   ? (kSwarChunkBytes * 64u)
        : (total_local_dict_bytes > (64ULL << 20u))  ? (kSwarChunkBytes * 16u)
                                                     : kSwarChunkBytes;
    plan.swar_needle_len = plan.use_swar ? hp.dev.seg_lengths[0] : 0u;
    if (plan.use_swar) {
        plan.dict_swar_t.reserve(static_cast<size_t>(total_local_dict_bytes / swar_tile_bytes) +
                                 col.num_segs + 16u);
    }
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (tenzza::storage::IsLocalDictSeg(seg)) {
            if (plan.use_swar) {
                if (seg.valid_kind != TENZZA_VALID_ALL_NULL && seg.num_entries > 1u &&
                    seg.bytes_len >= plan.swar_needle_len) {
                    for (uint32_t o = 0u; o < seg.bytes_len; o += swar_tile_bytes) {
                        if (seg.bytes_len - o < plan.swar_needle_len) break;
                        plan.dict_swar_t.push_back(
                            {s, o, std::min(swar_tile_bytes, seg.bytes_len - o), 0u});
                    }
                }
            } else if (tenzza::storage::IsSortedLexDictSeg(seg) &&
                       IsSortedLexRangePred(op_kind, hp.dev)) {
                plan.dict_et.push_back({s, 0u, seg.num_entries, 0u});
            } else {
                for (uint32_t o = 0u; o < seg.num_entries; o += kDictEntryTile) {
                    plan.dict_et.push_back({s, o, std::min(kDictEntryTile, seg.num_entries - o), 0u});
                }
            }
        } else if (tenzza::storage::IsDictFsstSeg(seg)) {
            for (uint32_t o = 0u; o < seg.num_entries; o += kDictEntryTile) {
                plan.dict_fsst_et.push_back(
                    {s, o, std::min(kDictEntryTile, seg.num_entries - o), 0u});
            }
        }
    }
}

int32_t LaunchLocalDictPredEval(const GpuVarcharNativeCompCol &col, const NativeS1View &nv,
                                int32_t op_kind, HostPreparedPattern &hp,
                                const LocalDictPredPlan &plan, bool has_all_null_local_dict,
                                BumpAlloc &ba, hipStream_t stream, uint8_t *d_epred) {
    const int32_t prc = UploadPattern(hp, ba, stream);
    if (prc != TENZZA_STRING_OK) return prc;

    const size_t total_dict = static_cast<size_t>(col.total_local_entries);
    if (plan.use_swar) {
        const int init_byte = (hp.dev.negated != 0u) ? 1 : 0;
        if (HipFail(hipMemsetAsync(d_epred, init_byte, total_dict, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (!plan.dict_swar_t.empty()) {
            SegTile *d_dswar = ba.Alloc<SegTile>(plan.dict_swar_t.size());
            if (!d_dswar ||
                HipFail(hipMemcpyAsync(d_dswar, plan.dict_swar_t.data(),
                                       plan.dict_swar_t.size() * sizeof(SegTile),
                                       hipMemcpyHostToDevice, stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            const uint8_t *d_needle = hp.dev.d_pat + hp.dev.seg_offsets[0];
            const uint32_t swar_grid =
                std::min<uint32_t>(TileGrid(plan.dict_swar_t.size()), 2048u);
            if (hp.dev.case_insensitive != 0u) {
                LocalDictSwarContainsKernel<true>
                    <<<swar_grid, kBlockThreads, 0, stream>>>(
                        nv, d_dswar, static_cast<uint32_t>(plan.dict_swar_t.size()), d_needle,
                        plan.swar_needle_len, hp.dev.negated, d_epred);
            } else {
                LocalDictSwarContainsKernel<false>
                    <<<swar_grid, kBlockThreads, 0, stream>>>(
                        nv, d_dswar, static_cast<uint32_t>(plan.dict_swar_t.size()), d_needle,
                        plan.swar_needle_len, hp.dev.negated, d_epred);
            }
        }
        if (hp.dev.negated != 0u || has_all_null_local_dict) {
            ZeroLocalDictNullPredKernel<<<GridBlocksFor(col.num_segs), kBlockThreads, 0, stream>>>(
                nv.d_segs, col.num_segs, d_epred);
        }
    } else if (!plan.dict_et.empty()) {
        SegTile *d_det = ba.Alloc<SegTile>(plan.dict_et.size());
        if (!d_det ||
            HipFail(hipMemcpyAsync(d_det, plan.dict_et.data(),
                                   plan.dict_et.size() * sizeof(SegTile),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const SliceParamsDev empty_sp{};
        LocalDictEntryKernel<kModePred>
            <<<TileGrid(plan.dict_et.size()), kBlockThreads, 0, stream>>>(
                nv, d_det, static_cast<uint32_t>(plan.dict_et.size()), op_kind, hp.dev,
                empty_sp, d_epred, nullptr, nullptr, nullptr);
        if (has_all_null_local_dict) {
            ZeroLocalDictNullPredKernel<<<GridBlocksFor(col.num_segs), kBlockThreads, 0, stream>>>(
                nv.d_segs, col.num_segs, d_epred);
        }
    }
    if (!plan.dict_fsst_et.empty()) {
        SegTile *d_dfet = ba.Alloc<SegTile>(plan.dict_fsst_et.size());
        if (!d_dfet ||
            HipFail(hipMemcpyAsync(d_dfet, plan.dict_fsst_et.data(),
                                   plan.dict_fsst_et.size() * sizeof(SegTile),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const SliceParamsDev empty_sp{};
        if (hp.dev.has_wildcard != 0u) {
            DictFsstEntryKernel<kModePred, true>
                <<<TileGrid(plan.dict_fsst_et.size()), kBlockThreads, 0, stream>>>(
                    nv, d_dfet, static_cast<uint32_t>(plan.dict_fsst_et.size()), op_kind, hp.dev,
                    empty_sp, d_epred, nullptr, nullptr, nullptr, nullptr, nullptr);
        } else {
            DictFsstEntryKernel<kModePred, false>
                <<<TileGrid(plan.dict_fsst_et.size()), kBlockThreads, 0, stream>>>(
                    nv, d_dfet, static_cast<uint32_t>(plan.dict_fsst_et.size()), op_kind, hp.dev,
                    empty_sp, d_epred, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
    }
    return HipFail(hipGetLastError()) ? TENZZA_STRING_ERR_KERNEL_LAUNCH : TENZZA_STRING_OK;
}

} // namespace tenzza::string::s1

extern "C" {

int32_t tenzza_string_local_dict_count_pred(const TenzzaColumnView *str_col, int32_t op_kind,
                                                const TenzzaLikePatternDesc *pattern_or_null,
                                                uint64_t *h_count_out, int32_t device_id) {
    using namespace tenzza::string::s1;
    if (!str_col || !h_count_out) return TENZZA_STRING_ERR_INVALID_ARG;
    *h_count_out = 0ULL;
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;
    if (!IsPredOp(op_kind)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (!pattern_or_null) return TENZZA_STRING_ERR_INVALID_ARG;
    if (pattern_or_null->collation_is_non_binary != 0u) {
        return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    }
    if (str_col->storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;
    if (device_id != 0) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    HostPreparedPattern hp;
    const int32_t prc = PreparePatternHost(op_kind, pattern_or_null, hp);
    if (prc != TENZZA_STRING_OK) return prc;

    TenzzaColKey key{str_col->store_table_hash,
               (str_col->store_table_rows != 0u) ? str_col->store_table_rows : str_col->row_count,
               str_col->store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(key);
    if (!entry || entry->layout != TENZZA_COL_VARCHAR_NATIVE_COMP || !entry->vnative) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    const GpuVarcharNativeCompCol &col = *entry->vnative;
    if (str_col->row_count != 0u && str_col->row_count != col.total_rows) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    const LocalDictEligibility elig = CheckAllLocalDictEligibility(col);
    if (!elig.eligible) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    return EvalLocalDictCountPred(col, elig, op_kind, hp, h_count_out, device_id);
}

int32_t tenzza_string_eval_pred_bitmask(const TenzzaColumnView *str_col,
                                         const TenzzaStringOpDesc *ops, uint32_t num_ops,
                                         const uint64_t *d_in_mask_or_null, uint64_t *d_out_mask,
                                         uint8_t intersect, int32_t device_id) {
    // If any LIKE predicate contains UTF-8 '_' wildcards on a native compressed column
    // containing FSST or DICT_FSST segments, decline the multi-op mask shortcut so the
    // caller routes through tenzza_string_eval_compressed's UTF-8 codepoint-aware
    // FsstEvalLikeWildcardUtf8 kernels (FLAT/LOCAL_DICT/UNCOMPRESSED already route through
    // FlatEvalLikeWildcardUtf8 inside FlatEvalPredicate).
    if (str_col && ops && num_ops > 0u &&
        str_col->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
        bool any_wc = false;
        for (uint32_t k = 0u; k < num_ops && !any_wc; ++k) {
            const TenzzaLikePatternDesc *pat = ops[k].pattern;
            if (pat && pat->wildcard_mask && pat->total_pattern_bytes > 0u) {
                for (uint32_t i = 0u; i < pat->total_pattern_bytes; ++i) {
                    if (pat->wildcard_mask[i] != 0u) {
                        any_wc = true;
                        break;
                    }
                }
            }
        }
        if (any_wc) {
            TenzzaColKey key{
                str_col->store_table_hash,
                (str_col->store_table_rows != 0u) ? str_col->store_table_rows : str_col->row_count,
                str_col->store_col_idx, 0u};
            auto entry = tenzza::storage::internal::Store().Find(key);
            if (entry && entry->layout == TENZZA_COL_VARCHAR_NATIVE_COMP && entry->vnative) {
                for (uint32_t s = 0u; s < entry->vnative->num_segs; ++s) {
                    if (tenzza::storage::IsFsstEncodedSeg(entry->vnative->h_segs[s])) {
                        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                    }
                }
            }
        }
    }
    return tenzza::string::s1::DispatchStringEvalPredBitmask(
        str_col, ops, num_ops, d_in_mask_or_null, d_out_mask, intersect, device_id);
}

} // extern "C"
