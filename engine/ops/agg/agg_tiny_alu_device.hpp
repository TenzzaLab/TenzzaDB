// SPDX-License-Identifier: Apache-2.0
// Device-only Tiny ALU/Filter inline expression evaluator helpers (no __global__ kernels).
#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "expr/expr_logical_cast.hpp"
#include "ops/agg/agg_tiny_alu_types.hpp"

namespace tenzza::agg {

__device__ __forceinline__ bool TinyCheckedMulI64(int64_t a, int64_t b, int64_t &out) {
    const int64_t lo = static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
    out = lo; return __mul64hi(a, b) == (lo >> 63);
}

__device__ __forceinline__ bool TinyCheckedMulU64(uint64_t a, uint64_t b, uint64_t &out) {
    out = a * b;
    return __umul64hi(a, b) == 0ULL;
}

__device__ __forceinline__ uint64_t TinyUnsignedMax(uint8_t sz) {
    if (sz == 3u) return 0xFFULL;
    if (sz == 2u) return 0xFFFFULL;
    if (sz == 1u) return 0xFFFFFFFFULL;
    return 0xFFFFFFFFFFFFFFFFULL;
}

__device__ __forceinline__ int64_t TinyFastSignedDiv64(int64_t n, const TinyMagicDiv64 &m) {
    int64_t q = 0LL;
    if ((m.flags & 4u) != 0u) {
        q = n;
    } else if ((m.flags & 2u) != 0u) {
        const uint64_t bias = static_cast<uint64_t>(n >> 63) >> (64u - m.shift);
        q = static_cast<int64_t>(static_cast<uint64_t>(n) + bias) >> m.shift;
    } else {
        q = __mul64hi(n, static_cast<int64_t>(m.magic));
        if ((m.flags & 1u) != 0u) q = static_cast<int64_t>(static_cast<uint64_t>(q) + static_cast<uint64_t>(n));
        q >>= m.shift;
        q += static_cast<int64_t>(static_cast<uint64_t>(q) >> 63u);
    }
    return ((m.flags & 8u) != 0u) ? static_cast<int64_t>(0ULL - static_cast<uint64_t>(q)) : q;
}

// Markstein exact IEEE-754 RN-even division by normal constant b (odd mantissa < 2^49)
// for normal bounded dividend a (0 or 1e-100 <= |a| <= 1e100): zero fdiv, zero CALL.
__device__ __forceinline__ double TinyFastF64DivK(double a, double b, double r_hi) {
    const double q0 = a * r_hi;
    if (a == 0.0 || !IsFiniteF64(q0)) return q0;
    return fma(fma(-q0, b, a), r_hi, q0);
}

__device__ __forceinline__ uint64_t TinySelReg(uint8_t i, uint64_t r0, uint64_t r1, uint64_t r2,
                                               uint64_t r3, uint64_t r4, uint64_t r5, uint64_t r6, uint64_t r7) {
    const uint64_t a01 = ((i & 1u) != 0u) ? r1 : r0, a23 = ((i & 1u) != 0u) ? r3 : r2;
    const uint64_t a45 = ((i & 1u) != 0u) ? r5 : r4, a67 = ((i & 1u) != 0u) ? r7 : r6;
    const uint64_t a03 = ((i & 2u) != 0u) ? a23 : a01, a47 = ((i & 2u) != 0u) ? a67 : a45;
    return ((i & 4u) != 0u) ? a47 : a03;
}

__device__ __forceinline__ void TinyWriteReg(uint8_t dst, uint64_t v, uint64_t &r0, uint64_t &r1,
                                             uint64_t &r2, uint64_t &r3, uint64_t &r4, uint64_t &r5,
                                             uint64_t &r6, uint64_t &r7) {
    if (dst == 0u) r0 = v; if (dst == 1u) r1 = v; if (dst == 2u) r2 = v; if (dst == 3u) r3 = v;
    if (dst == 4u) r4 = v; if (dst == 5u) r5 = v; if (dst == 6u) r6 = v; if (dst == 7u) r7 = v;
}

struct TinyRowColCache {
    uint64_t v0, v1, v2, v3, v4, v5, v6, v7;
    uint8_t loaded_mask;
    uint8_t valid_mask;
};

__device__ __forceinline__ void ResetTinyRowColCache(TinyRowColCache &rc) {
    rc.loaded_mask = 0u;
    rc.valid_mask = 0u;
}

__device__ __forceinline__ void TinyBlockInclusiveScanU64(uint64_t *__restrict__ s_scan,
                                                          uint32_t tid) {
    __syncthreads();
    for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
        const uint64_t add = (tid >= off) ? s_scan[tid - off] : 0ULL;
        __syncthreads();
        s_scan[tid] += add;
        __syncthreads();
    }
}

__device__ __forceinline__ uint64_t TinyDecodeBpNonDeltaElem(
    const uint8_t *seg_base, uint8_t mode, uint32_t off, uint32_t gi, uint8_t w, uint8_t sgn) {
    const uint8_t *gptr = seg_base + off;
    if (mode == TENZZA_BP_CONSTANT) {
        return tenzza::expr::CompExtendRaw(tenzza::expr::CompReadRawU(gptr, w), w, sgn);
    }
    if (mode == TENZZA_BP_CONSTANT_DELTA) {
        const uint64_t frame_raw = tenzza::expr::CompReadRawU(gptr, w);
        const uint64_t const_raw = tenzza::expr::CompReadRawU(gptr + w, w);
        return tenzza::expr::CompExtendRaw(const_raw * static_cast<uint64_t>(gi) + frame_raw, w, sgn);
    }
    const uint64_t frame_raw = tenzza::expr::CompReadRawU(gptr, w);
    uint32_t bw = static_cast<uint32_t>(tenzza::expr::CompReadRawU(gptr + w, w));
    const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
    if (bw > max_bits) bw = max_bits;
    const uint64_t u = tenzza::expr::CompExtractBpU64(seg_base + off + 2u * w, gi, bw);
    return tenzza::expr::CompExtendRaw(u + frame_raw, w, sgn);
}

struct TinyBlockCompCache {
    tenzza::storage::internal::FixedCompSegDesc segs[kTinyMaxCompCols];
    uint64_t rle_single_val[kTinyMaxCompCols];
    uint64_t df_bp_carry[kTinyMaxCompCols];
    uint64_t df_vals[kTinyMaxDeltaForSlots][kBlockThreads];
    uint64_t df_scan_tmp[kBlockThreads];
    uint32_t rle_lo[kTinyMaxCompCols];
    uint32_t rle_hi[kTinyMaxCompCols];
    uint32_t rle_prev_end[kTinyMaxCompCols];
    uint32_t df_bp_group[kTinyMaxCompCols];
    uint32_t df_bp_next_gi[kTinyMaxCompCols];
    uint8_t uniform[kTinyMaxCompCols];
    uint8_t rle_mode[kTinyMaxCompCols]; // 0=none, 1=single_run, 2=unit_runs, 3=bracket[lo..hi]
    uint8_t df_slot[kTinyMaxCompCols];  // 0..kTinyMaxDeltaForSlots-1 or 0xFF=none
    uint8_t has_any_rle;
    uint8_t has_any_df_active;
    uint8_t _pad[6];
    uint64_t cached_start;
    uint64_t cached_end;
    uint64_t rle_valid_end;
    uint64_t bp_valid_end;
    uint64_t df_row0;
};

struct TinyEmptyCompCache {
    uint32_t unused;
};

__device__ __forceinline__ void InitTinyBlockCompCache(TinyBlockCompCache &s_cache) {
    const uint32_t tid = threadIdx.x;
    if (tid < kTinyMaxCompCols) {
        s_cache.uniform[tid] = 0u;
        s_cache.rle_mode[tid] = 0u;
        s_cache.df_slot[tid] = 0xFFu;
        s_cache.rle_lo[tid] = 0u;
        s_cache.rle_hi[tid] = 0u;
        s_cache.rle_prev_end[tid] = 0u;
        s_cache.rle_single_val[tid] = 0ULL;
        s_cache.df_bp_group[tid] = 0xFFFFFFFFu;
        s_cache.df_bp_next_gi[tid] = 0u;
        s_cache.df_bp_carry[tid] = 0ULL;
    }
    if (tid == 0u) {
        s_cache.has_any_rle = 0u;
        s_cache.has_any_df_active = 0u;
        s_cache.cached_start = 1ULL;
        s_cache.cached_end = 0ULL;
        s_cache.rle_valid_end = 0ULL;
        s_cache.bp_valid_end = 0ULL;
        s_cache.df_row0 = 0ULL;
    }
}

// Segment-boundary-hoisted cooperative loader + monotonic 256-row RLE & DELTA_FOR tile cache:
//  - Returns `fast_valid_end` (exclusive row index): callers skip invoking this function while
//    `block_end <= fast_valid_end`, yielding zero barriers inside uniform non-DELTA_FOR segments
//    and inside long single-run RLE spans.
//  - For TENZZA_BP_DELTA_FOR groups, cooperatively decodes 256 rows in O(1)/thread via shared
//    prefix scan with monotonic carry reuse across consecutive tiles.
// MUST be called uniformly by all threads in the block with identical (block_row0, block_row_last).
__device__ __forceinline__ uint64_t RefreshTinyBlockCompCache(
    const tenzza::expr::CompressedFixedColDev *comp_cols, uint32_t num_comp_cols,
    uint64_t block_row0, uint64_t block_row_last, TinyBlockCompCache &s_cache,
    uint16_t delta_for_mask = 0u) {
    const bool seg_hit = (block_row0 >= s_cache.cached_start && block_row_last < s_cache.cached_end);
    const bool rle_ok = (s_cache.has_any_rle == 0u || block_row_last < s_cache.rle_valid_end);
    const bool df_ok = (delta_for_mask == 0u) ||
                       (s_cache.has_any_df_active == 0u && block_row_last < s_cache.bp_valid_end);
    if (seg_hit && rle_ok && df_ok) {
        uint64_t ve = s_cache.cached_end;
        if (s_cache.has_any_rle != 0u && s_cache.rle_valid_end < ve) ve = s_cache.rle_valid_end;
        if (delta_for_mask != 0u && s_cache.bp_valid_end < ve) ve = s_cache.bp_valid_end;
        return ve;
    }
    __syncthreads();
    const uint32_t tid = threadIdx.x;
    const uint32_t lim = (num_comp_cols < kTinyMaxCompCols) ? num_comp_cols : kTinyMaxCompCols;
    if (!seg_hit) {
        if (tid < lim) {
            const auto &c = comp_cols[tid];
            s_cache.rle_lo[tid] = 0u;
            s_cache.rle_hi[tid] = 0u;
            s_cache.rle_prev_end[tid] = 0u;
            s_cache.rle_mode[tid] = 0u;
            s_cache.df_slot[tid] = 0xFFu;
            s_cache.df_bp_group[tid] = 0xFFFFFFFFu;
            s_cache.df_bp_next_gi[tid] = 0u;
            s_cache.df_bp_carry[tid] = 0ULL;
            if (c.is_compressed != 0u && c.num_segs > 0u) {
                const uint32_t si = tenzza::expr::CompFindSegForRow(c.d_segs, c.num_segs, block_row0);
                const auto seg = c.d_segs[si];
                if (block_row0 >= seg.row_start &&
                    block_row_last < seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                    s_cache.segs[tid] = seg;
                    s_cache.uniform[tid] = 1u;
                } else {
                    s_cache.uniform[tid] = 0u;
                }
            } else {
                s_cache.uniform[tid] = 0u;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint64_t lo = 0ULL;
            uint64_t hi = ~0ULL;
            bool all_u = true;
            bool any_rle = false;
            for (uint32_t c = 0u; c < lim; ++c) {
                if (comp_cols[c].is_compressed == 0u) continue;
                if (s_cache.uniform[c] == 0u) {
                    all_u = false;
                    continue;
                }
                if (s_cache.segs[c].encoding == TENZZA_FIXED_SEG_RLE &&
                    comp_cols[c].d_rle_prefix != nullptr && s_cache.segs[c].entry_count > 0u) {
                    any_rle = true;
                }
                const uint64_t rs = s_cache.segs[c].row_start;
                const uint64_t re = rs + static_cast<uint64_t>(s_cache.segs[c].row_count);
                if (rs > lo) lo = rs;
                if (re < hi) hi = re;
            }
            s_cache.has_any_rle = any_rle ? 1u : 0u;
            s_cache.rle_valid_end = 0ULL;
            s_cache.bp_valid_end = 0ULL;
            s_cache.has_any_df_active = 0u;
            if (all_u && lo <= block_row0 && block_row_last < hi) {
                s_cache.cached_start = lo;
                s_cache.cached_end = hi;
            } else {
                s_cache.cached_start = 1ULL;
                s_cache.cached_end = 0ULL;
            }
        }
        __syncthreads();
    }

    if (s_cache.has_any_rle != 0u && (!seg_hit || block_row_last >= s_cache.rle_valid_end)) {
        if (tid < lim && s_cache.uniform[tid] != 0u) {
            const auto &seg = s_cache.segs[tid];
            const auto &col = comp_cols[tid];
            if (seg.encoding == TENZZA_FIXED_SEG_RLE && col.d_rle_prefix != nullptr &&
                seg.entry_count > 0u && block_row0 >= seg.row_start) {
                const uint32_t nruns = seg.entry_count;
                const uint32_t *prefix = col.d_rle_prefix + seg.rle_prefix_off;
                const uint32_t lr0 = static_cast<uint32_t>(block_row0 - seg.row_start);
                const uint32_t lr1 = static_cast<uint32_t>(block_row_last - seg.row_start);
                uint32_t lo = 0u;
                const uint32_t prev_lo = seg_hit ? s_cache.rle_lo[tid] : 0u;
                if (seg_hit && prev_lo < nruns && prefix[prev_lo] <= lr0) {
                    if (prev_lo + 1u >= nruns || prefix[prev_lo + 1u] > lr0) {
                        lo = prev_lo;
                    } else {
                        uint32_t b = prev_lo;
                        uint32_t step = 1u;
                        while (b + step < nruns && prefix[b + step] <= lr0) {
                            b += step;
                            step <<= 1u;
                        }
                        uint32_t l = b + 1u;
                        uint32_t r = (b + step < nruns) ? (b + step) : nruns;
                        while (l < r) {
                            const uint32_t m = l + ((r - l) >> 1u);
                            if (prefix[m] <= lr0) l = m + 1u;
                            else r = m;
                        }
                        lo = (l > 0u) ? (l - 1u) : 0u;
                    }
                } else {
                    lo = tenzza::expr::CompFindRleRun(prefix, nruns, lr0);
                }

                if (lo + 1u >= nruns || prefix[lo + 1u] > lr1) {
                    const uint8_t *vals = col.d_payload + seg.payload_off + 8u;
                    uint64_t raw = tenzza::expr::CompExtendRaw(
                        tenzza::expr::CompReadRawU(vals + static_cast<size_t>(lo) * seg.src_width,
                                                   seg.src_width),
                        seg.src_width, seg.is_signed);
                    if (col.dtype == TENZZA_DTYPE_BOOL) raw = (raw != 0ULL) ? 1ULL : 0ULL;
                    s_cache.rle_lo[tid] = lo;
                    s_cache.rle_hi[tid] = lo;
                    s_cache.rle_prev_end[tid] = (lo + 1u < nruns) ? prefix[lo + 1u] : seg.row_count;
                    s_cache.rle_single_val[tid] = raw;
                    s_cache.rle_mode[tid] = 1u;
                } else {
                    const uint32_t span_max = lr1 - lr0 + 1u;
                    uint32_t l = lo + 1u;
                    uint32_t r = (lo + span_max < nruns) ? (lo + span_max + 1u) : nruns;
                    while (l < r) {
                        const uint32_t m = l + ((r - l) >> 1u);
                        if (prefix[m] <= lr1) l = m + 1u;
                        else r = m;
                    }
                    const uint32_t hi = (l > 0u) ? (l - 1u) : lo;
                    const uint32_t lo_start = prefix[lo];
                    const uint32_t hi_end = (hi + 1u < nruns) ? prefix[hi + 1u] : seg.row_count;
                    s_cache.rle_lo[tid] = lo;
                    s_cache.rle_hi[tid] = hi;
                    s_cache.rle_prev_end[tid] = lo_start;
                    s_cache.rle_mode[tid] = ((hi_end - lo_start) == (hi - lo + 1u)) ? 2u : 3u;
                }
            } else {
                s_cache.rle_mode[tid] = 0u;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint64_t rve = ~0ULL;
            for (uint32_t c = 0u; c < lim; ++c) {
                if (s_cache.uniform[c] == 0u || s_cache.segs[c].encoding != TENZZA_FIXED_SEG_RLE) {
                    continue;
                }
                if (s_cache.rle_mode[c] != 1u) {
                    rve = 0ULL;
                    break;
                }
                const uint64_t end_row =
                    s_cache.segs[c].row_start + static_cast<uint64_t>(s_cache.rle_prev_end[c]);
                if (end_row < rve) rve = end_row;
            }
            s_cache.rle_valid_end = rve;
        }
        __syncthreads();
    }

    if (delta_for_mask != 0u &&
        (!seg_hit || s_cache.has_any_df_active != 0u || block_row_last >= s_cache.bp_valid_end)) {
        if (tid < lim) s_cache.df_slot[tid] = 0xFFu;
        __syncthreads();
        uint32_t df_used = 0u;
        uint64_t bp_end = ~0ULL;
        const uint32_t tile_len = static_cast<uint32_t>(block_row_last - block_row0 + 1ULL);
        for (uint32_t c = 0u; c < lim; ++c) {
            if (((delta_for_mask >> c) & 1u) == 0u) continue;
            if (s_cache.uniform[c] == 0u) {
                bp_end = 0ULL;
                continue;
            }
            const auto seg = s_cache.segs[c];
            if (seg.encoding != TENZZA_FIXED_SEG_BITPACKING) continue;
            const auto &col = comp_cols[c];
            const uint8_t *seg_base = col.d_payload + seg.payload_off;
            const uint8_t w = seg.src_width;
            const uint8_t sgn = seg.is_signed;
            const uint32_t lr0 = static_cast<uint32_t>(block_row0 - seg.row_start);
            const uint32_t lr1 = static_cast<uint32_t>(block_row_last - seg.row_start);
            const uint32_t g0 = lr0 / tenzza::expr::kCompBpGroupSize;
            const uint32_t gi0 = lr0 - g0 * tenzza::expr::kCompBpGroupSize;
            const uint32_t g1 = lr1 / tenzza::expr::kCompBpGroupSize;
            const uint32_t enc0 = tenzza::expr::CompReadU32(seg_base + (seg.aux_off - (g0 + 1u) * 4u));
            const uint8_t mode0 = static_cast<uint8_t>(enc0 >> 24u);
            const uint32_t off0 = enc0 & 0x00FFFFFFu;
            uint8_t mode1 = mode0;
            uint32_t off1 = off0;
            if (g1 != g0) {
                const uint32_t enc1 =
                    tenzza::expr::CompReadU32(seg_base + (seg.aux_off - (g1 + 1u) * 4u));
                mode1 = static_cast<uint8_t>(enc1 >> 24u);
                off1 = enc1 & 0x00FFFFFFu;
            }
            if (mode0 != TENZZA_BP_DELTA_FOR && (g1 == g0 || mode1 != TENZZA_BP_DELTA_FOR)) {
                const uint64_t grp_end =
                    seg.row_start + static_cast<uint64_t>(g1 + 1u) * tenzza::expr::kCompBpGroupSize;
                if (grp_end < bp_end) bp_end = grp_end;
                continue;
            }
            if (df_used >= kTinyMaxDeltaForSlots) {
                bp_end = 0ULL;
                continue;
            }
            const uint32_t slot = df_used++;
            const uint32_t len0 = (g1 == g0) ? tile_len : (tenzza::expr::kCompBpGroupSize - gi0);
            const uint32_t len1 = tile_len - len0;

            if (mode0 == TENZZA_BP_DELTA_FOR) {
                const uint8_t *gptr0 = seg_base + off0;
                const uint64_t frame0 = tenzza::expr::CompReadRawU(gptr0, w);
                uint32_t bw0 = static_cast<uint32_t>(tenzza::expr::CompReadRawU(gptr0 + w, w));
                const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
                if (bw0 > max_bits) bw0 = max_bits;
                const uint64_t delta0 = tenzza::expr::CompReadRawU(gptr0 + 2u * w, w);
                const uint8_t *packed0 = seg_base + off0 + 3u * w;
                const bool seq_hit =
                    seg_hit && (s_cache.df_bp_group[c] == g0) && (s_cache.df_bp_next_gi[c] == gi0);
                uint64_t carry = seq_hit ? s_cache.df_bp_carry[c] : delta0;
                if (!seq_hit && gi0 > 0u) {
                    for (uint32_t t0 = 0u; t0 < gi0; t0 += kBlockThreads) {
                        const uint32_t ch =
                            (t0 + kBlockThreads < gi0) ? kBlockThreads : (gi0 - t0);
                        s_cache.df_vals[slot][tid] =
                            (tid < ch) ? (tenzza::expr::CompExtractBpU64(packed0, t0 + tid, bw0) +
                                          frame0)
                                       : 0ULL;
                        TinyBlockInclusiveScanU64(s_cache.df_vals[slot], tid);
                        carry += s_cache.df_vals[slot][ch - 1u];
                        __syncthreads();
                    }
                }
                s_cache.df_vals[slot][tid] =
                    (tid < len0)
                        ? (tenzza::expr::CompExtractBpU64(packed0, gi0 + tid, bw0) + frame0)
                        : 0ULL;
                TinyBlockInclusiveScanU64(s_cache.df_vals[slot], tid);
                const uint64_t val0 = (tid < len0)
                                          ? tenzza::expr::CompExtendRaw(
                                                carry + s_cache.df_vals[slot][tid], w, sgn)
                                          : 0ULL;
                const uint64_t next_carry0 = carry + s_cache.df_vals[slot][len0 - 1u];
                __syncthreads();
                if (tid < len0) s_cache.df_vals[slot][tid] = val0;
                if (tid == 0u && g1 == g0) {
                    s_cache.df_bp_group[c] = g0;
                    s_cache.df_bp_next_gi[c] = gi0 + len0;
                    s_cache.df_bp_carry[c] = next_carry0;
                }
                __syncthreads();
            } else {
                if (tid < len0) {
                    s_cache.df_vals[slot][tid] =
                        TinyDecodeBpNonDeltaElem(seg_base, mode0, off0, gi0 + tid, w, sgn);
                }
                __syncthreads();
            }

            if (len1 > 0u) {
                if (mode1 == TENZZA_BP_DELTA_FOR) {
                    const uint8_t *gptr1 = seg_base + off1;
                    const uint64_t frame1 = tenzza::expr::CompReadRawU(gptr1, w);
                    uint32_t bw1 = static_cast<uint32_t>(tenzza::expr::CompReadRawU(gptr1 + w, w));
                    const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
                    if (bw1 > max_bits) bw1 = max_bits;
                    const uint64_t delta1 = tenzza::expr::CompReadRawU(gptr1 + 2u * w, w);
                    const uint8_t *packed1 = seg_base + off1 + 3u * w;
                    s_cache.df_scan_tmp[tid] =
                        (tid < len1)
                            ? (tenzza::expr::CompExtractBpU64(packed1, tid, bw1) + frame1)
                            : 0ULL;
                    TinyBlockInclusiveScanU64(s_cache.df_scan_tmp, tid);
                    if (tid < len1) {
                        s_cache.df_vals[slot][len0 + tid] =
                            tenzza::expr::CompExtendRaw(delta1 + s_cache.df_scan_tmp[tid], w, sgn);
                    }
                    if (tid == 0u) {
                        s_cache.df_bp_group[c] = g1;
                        s_cache.df_bp_next_gi[c] = len1;
                        s_cache.df_bp_carry[c] = delta1 + s_cache.df_scan_tmp[len1 - 1u];
                    }
                    __syncthreads();
                } else {
                    if (tid < len1) {
                        s_cache.df_vals[slot][len0 + tid] =
                            TinyDecodeBpNonDeltaElem(seg_base, mode1, off1, tid, w, sgn);
                    }
                    __syncthreads();
                }
            }

            if (tid == 0u) s_cache.df_slot[c] = static_cast<uint8_t>(slot);
            __syncthreads();
        }
        if (tid == 0u) {
            s_cache.df_row0 = block_row0;
            s_cache.has_any_df_active = (df_used > 0u) ? 1u : 0u;
            s_cache.bp_valid_end = (df_used > 0u) ? 0ULL : bp_end;
        }
        __syncthreads();
    }

    if (s_cache.cached_end <= block_row_last || s_cache.has_any_df_active != 0u) return 0ULL;
    uint64_t ve = s_cache.cached_end;
    if (s_cache.has_any_rle != 0u && s_cache.rle_valid_end < ve) ve = s_cache.rle_valid_end;
    if (delta_for_mask != 0u && s_cache.bp_valid_end < ve) ve = s_cache.bp_valid_end;
    return ve;
}

__device__ __forceinline__ bool TinyLoadCompScalar64(
    const tenzza::expr::CompressedFixedColDev &col, uint32_t comp_idx, uint64_t row,
    const TinyBlockCompCache *cache_opt, uint64_t &val_out, bool &need_fb) {
    if (col.is_compressed == 0u) {
        tenzza::expr::ExprDeviceCol flat{};
        flat.dtype = col.dtype;
        flat.has_nulls = col.has_nulls;
        flat.fixed_width = col.fixed_width;
        flat.valid_is_u8 = col.valid_is_u8;
        flat.data = col.data;
        flat.valid_bits = col.valid_bits;
        flat.valid_u8 = col.valid_u8;
        bool valid = false;
        tenzza::expr::LoadScalar64FromCol(flat, row, val_out, valid);
        return valid;
    }

    tenzza::storage::internal::FixedCompSegDesc seg{};
    if (cache_opt != nullptr && comp_idx < kTinyMaxCompCols &&
        cache_opt->uniform[comp_idx] != 0u) {
        seg = cache_opt->segs[comp_idx];
    } else {
        const uint32_t si = tenzza::expr::CompFindSegForRow(col.d_segs, col.num_segs, row);
        seg = col.d_segs[si];
    }

    if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
        seg.valid_kind == TENZZA_VALID_ALL_NULL) {
        val_out = 0ULL;
        return false;
    }
    const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
    if (!tenzza::expr::CompSegRowValid(seg, col.d_comp_valid, lr)) {
        val_out = 0ULL;
        return false;
    }

    uint64_t raw = 0ULL;
    const uint8_t w = seg.src_width;
    const uint8_t sgn = seg.is_signed;

    if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
        raw = static_cast<uint64_t>(seg.const_val);
    } else if (seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
        const uint8_t *base = col.d_payload + seg.payload_off;
        raw = tenzza::expr::CompExtendRaw(
            tenzza::expr::CompReadRawU(base + static_cast<size_t>(lr) * w, w), w, sgn);
    } else if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
        const uint8_t rm =
            (cache_opt != nullptr && comp_idx < kTinyMaxCompCols &&
             cache_opt->uniform[comp_idx] != 0u)
                ? cache_opt->rle_mode[comp_idx]
                : 0u;
        if (rm == 1u) {
            val_out = cache_opt->rle_single_val[comp_idx];
            return true;
        }
        const uint32_t *prefix = col.d_rle_prefix + seg.rle_prefix_off;
        const uint8_t *vals = col.d_payload + seg.payload_off + 8u;
        uint32_t rk = 0u;
        if (rm == 2u) {
            rk = cache_opt->rle_lo[comp_idx] + (lr - cache_opt->rle_prev_end[comp_idx]);
        } else if (rm == 3u) {
            uint32_t l = cache_opt->rle_lo[comp_idx] + 1u;
            uint32_t r = cache_opt->rle_hi[comp_idx] + 1u;
            while (l < r) {
                const uint32_t m = l + ((r - l) >> 1u);
                if (prefix[m] <= lr) l = m + 1u;
                else r = m;
            }
            rk = l - 1u;
        } else {
            rk = tenzza::expr::CompFindRleRun(prefix, seg.entry_count, lr);
        }
        raw = tenzza::expr::CompExtendRaw(
            tenzza::expr::CompReadRawU(vals + static_cast<size_t>(rk) * w, w), w, sgn);
    } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
        if (cache_opt != nullptr && comp_idx < kTinyMaxCompCols &&
            cache_opt->df_slot[comp_idx] < kTinyMaxDeltaForSlots && row >= cache_opt->df_row0 &&
            (row - cache_opt->df_row0) < kBlockThreads) {
            raw = cache_opt->df_vals[cache_opt->df_slot[comp_idx]][row - cache_opt->df_row0];
        } else {
            const uint8_t *seg_base = col.d_payload + seg.payload_off;
            const uint32_t g = lr / tenzza::expr::kCompBpGroupSize;
            const uint32_t gi = lr - g * tenzza::expr::kCompBpGroupSize;
            const uint32_t enc = tenzza::expr::CompReadU32(seg_base + (seg.aux_off - (g + 1u) * 4u));
            const uint8_t mode = static_cast<uint8_t>(enc >> 24u);
            const uint32_t off = enc & 0x00FFFFFFu;
            const uint8_t *gptr = seg_base + off;
            if (mode == TENZZA_BP_CONSTANT || mode == TENZZA_BP_CONSTANT_DELTA ||
                mode == TENZZA_BP_FOR) {
                raw = TinyDecodeBpNonDeltaElem(seg_base, mode, off, gi, w, sgn);
            } else if (mode == TENZZA_BP_DELTA_FOR) {
                const uint64_t frame_raw = tenzza::expr::CompReadRawU(gptr, w);
                uint32_t bw = static_cast<uint32_t>(tenzza::expr::CompReadRawU(gptr + w, w));
                const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
                if (bw > max_bits) bw = max_bits;
                const uint64_t delta_raw = tenzza::expr::CompReadRawU(gptr + 2u * w, w);
                const uint8_t *packed = seg_base + off + 3u * w;
                uint64_t acc = delta_raw;
                for (uint32_t k = 0u; k <= gi; ++k) {
                    acc += frame_raw + tenzza::expr::CompExtractBpU64(packed, k, bw);
                }
                raw = tenzza::expr::CompExtendRaw(acc, w, sgn);
            } else {
                need_fb = true;
                val_out = 0ULL;
                return false;
            }
        }
    } else {
        need_fb = true;
        val_out = 0ULL;
        return false;
    }

    if (col.dtype == TENZZA_DTYPE_BOOL) raw = (raw != 0ULL) ? 1ULL : 0ULL;
    val_out = raw;
    return true;
}

__device__ __forceinline__ bool TinyLoadCol(const void *data, const void *valid, uint8_t tag,
                                            uint64_t row, uint64_t &val_out) {
    if (tag >= 16u) {
        const bool ok = (tag < 32u)
                            ? ((((static_cast<const uint64_t *>(valid)[row >> 6u]) >> (row & 63u)) & 1ULL) != 0ULL)
                            : (static_cast<const uint8_t *>(valid)[row] != 0u);
        if (!ok) { val_out = 0ULL; return false; }
    }
    switch (tag & 15u) {
    case TENZZA_DTYPE_I8:  val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(data)[row])); return true;
    case TENZZA_DTYPE_I16: val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(data)[row])); return true;
    case TENZZA_DTYPE_I32: val_out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(data)[row])); return true;
    case TENZZA_DTYPE_I64: val_out = static_cast<uint64_t>(static_cast<const int64_t *>(data)[row]); return true;
    case TENZZA_DTYPE_U8:  val_out = static_cast<const uint8_t *>(data)[row]; return true;
    case TENZZA_DTYPE_U16: val_out = static_cast<const uint16_t *>(data)[row]; return true;
    case TENZZA_DTYPE_U32: val_out = static_cast<const uint32_t *>(data)[row]; return true;
    case TENZZA_DTYPE_U64: val_out = static_cast<const uint64_t *>(data)[row]; return true;
    case TENZZA_DTYPE_F32: val_out = tenzza::runtime::semantics::FloatToBits(static_cast<const float *>(data)[row]); return true;
    case TENZZA_DTYPE_F64: val_out = tenzza::runtime::semantics::DoubleToBits(static_cast<const double *>(data)[row]); return true;
    default:           val_out = (static_cast<const uint8_t *>(data)[row] != 0u) ? 1ULL : 0ULL; return true;
    }
}

template <bool kHasComp>
__device__ __forceinline__ bool TinyLoadColOrComp(
    const void *data, const void *valid, uint8_t tag, uint8_t comp_idx,
    const tenzza::expr::CompressedFixedColDev *comp_cols, const TinyBlockCompCache *cache_opt,
    uint64_t row, uint64_t &val_out, bool &need_fb) {
    if constexpr (kHasComp) {
        if (comp_idx != 0xFFu && comp_cols != nullptr) {
            return TinyLoadCompScalar64(comp_cols[comp_idx], comp_idx, row, cache_opt, val_out,
                                        need_fb);
        }
    }
    return TinyLoadCol(data, valid, tag, row, val_out);
}

template <bool kHasComp, bool kUseRowCache>
__device__ __forceinline__ bool TinyLoadColCached(
    const void *data, const void *valid, uint8_t tag, uint8_t comp_idx, uint8_t cache_idx,
    const tenzza::expr::CompressedFixedColDev *comp_cols, const TinyBlockCompCache *cache_opt,
    TinyRowColCache *row_cache, uint64_t row, uint64_t &val_out, bool &need_fb) {
    if constexpr (kUseRowCache) {
        if (row_cache != nullptr && cache_idx < kTinyMaxRowCacheCols) {
            if (((row_cache->loaded_mask >> cache_idx) & 1u) != 0u) {
                val_out = TinySelReg(cache_idx, row_cache->v0, row_cache->v1, row_cache->v2,
                                     row_cache->v3, row_cache->v4, row_cache->v5, row_cache->v6,
                                     row_cache->v7);
                return ((row_cache->valid_mask >> cache_idx) & 1u) != 0u;
            }
            const bool rv = TinyLoadColOrComp<kHasComp>(data, valid, tag, comp_idx, comp_cols,
                                                        cache_opt, row, val_out, need_fb);
            if (!need_fb) {
                TinyWriteReg(cache_idx, val_out, row_cache->v0, row_cache->v1, row_cache->v2,
                             row_cache->v3, row_cache->v4, row_cache->v5, row_cache->v6,
                             row_cache->v7);
                row_cache->loaded_mask |= static_cast<uint8_t>(1u << cache_idx);
                if (rv) row_cache->valid_mask |= static_cast<uint8_t>(1u << cache_idx);
            }
            return rv;
        }
    }
    return TinyLoadColOrComp<kHasComp>(data, valid, tag, comp_idx, comp_cols, cache_opt, row,
                                       val_out, need_fb);
}

__device__ __forceinline__ void CopyTinyProgToShared(const TinyAluProg *src, TinyAluProg &dst) {
    const auto *s4 = reinterpret_cast<const uint4 *>(src);
    auto *d4 = reinterpret_cast<uint4 *>(&dst);
    constexpr uint32_t kW = static_cast<uint32_t>(sizeof(TinyAluProg) / sizeof(uint4));
    for (uint32_t i = threadIdx.x; i < kW; i += blockDim.x) d4[i] = s4[i];
}

// Register mux/demux hoisted ONCE outside opcode switch: compact, 0 external CALL, 0 STL.
template <bool kHasComp = false, bool kUseRowCache = false>
__device__ __forceinline__ tenzza::expr::inlined::InlineEvalResult64 EvalTinyAluProg(
    const TinyAluProg &sp, uint64_t row,
    const tenzza::expr::CompressedFixedColDev *comp_cols = nullptr,
    const TinyBlockCompCache *cache_opt = nullptr, bool *need_fb_out = nullptr,
    TinyRowColCache *row_cache = nullptr) {
    uint64_t r0 = 0ULL, r1 = 0ULL, r2 = 0ULL, r3 = 0ULL, r4 = 0ULL, r5 = 0ULL, r6 = 0ULL, r7 = 0ULL;
    uint32_t vmask = 0u, emask = 0u;
    bool local_fb = false;
    const uint16_t ni = sp.num_instrs;
    for (uint16_t pc = 0u; pc < ni; ++pc) {
        const TinyAluInstr ins = sp.instrs[pc];
        const uint8_t dst = ins.dst, s0 = ins.s0, s1 = ins.s1, s2 = ins.s2;
        const uint64_t a = TinySelReg(s0, r0, r1, r2, r3, r4, r5, r6, r7);
        const uint64_t b = TinySelReg(s1, r0, r1, r2, r3, r4, r5, r6, r7);
        const bool va = ((vmask >> s0) & 1u) != 0u, vb = ((vmask >> s1) & 1u) != 0u;
        uint64_t res = 0ULL; bool rv = false, ovf = false; uint8_t chosen = 0u;
        switch (ins.op) {
        case TINY_COL:
            rv = TinyLoadColCached<kHasComp, kUseRowCache>(
                sp.cols[s0].data, sp.cols[s0].valid, s1, sp.col_comp_idx[s0], s2, comp_cols,
                cache_opt, row_cache, row, res, local_fb);
            break;
        case TINY_CONST: res = ins.imm; rv = (ins.aux != 0u); break;
        case TINY_MOV:   res = a; rv = va; break;
        case TINY_ADD_S: case TINY_SUB_S: case TINY_MUL_S:
            if (va && vb) {
                const int64_t sa = static_cast<int64_t>(a), sb = static_cast<int64_t>(b);
                int64_t sr = 0LL; bool ok = true;
                if (ins.aux >= 1u && ins.aux <= 3u) {
                    sr = (ins.op == TINY_ADD_S) ? (sa + sb) : ((ins.op == TINY_SUB_S) ? (sa - sb) : (sa * sb));
                    const int64_t lo = (ins.aux == 1u) ? INT32_MIN : ((ins.aux == 2u) ? INT16_MIN : INT8_MIN);
                    const int64_t hi = (ins.aux == 1u) ? INT32_MAX : ((ins.aux == 2u) ? INT16_MAX : INT8_MAX);
                    ok = (sr >= lo && sr <= hi);
                } else {
                    ok = (ins.op == TINY_ADD_S) ? tenzza::runtime::semantics::CheckedAddI64(sa, sb, sr)
                         : ((ins.op == TINY_SUB_S) ? tenzza::runtime::semantics::CheckedSubI64(sa, sb, sr) : TinyCheckedMulI64(sa, sb, sr));
                    if (ok && ins.aux == 4u) { const int64_t ma = static_cast<int64_t>(ins.imm); ok = (sr >= -ma && sr <= ma); }
                }
                if (ok) { res = static_cast<uint64_t>(sr); rv = true; } else ovf = true;
            } break;
        case TINY_ADD_U:
            if (va && vb) {
                const uint64_t ur = a + b;
                if (ur >= a && ur <= TinyUnsignedMax(ins.aux)) { res = ur; rv = true; } else ovf = true;
            } break;
        case TINY_SUB_U:
            if (va && vb) {
                if (a >= b) { res = a - b; rv = true; } else ovf = true;
            } break;
        case TINY_MUL_U:
            if (va && vb) {
                uint64_t ur = 0ULL;
                if (TinyCheckedMulU64(a, b, ur) && ur <= TinyUnsignedMax(ins.aux)) { res = ur; rv = true; } else ovf = true;
            } break;
        case TINY_F64_ARITH:
            if (va && vb) {
                const double da = tenzza::runtime::semantics::BitsToDouble(a), db = tenzza::runtime::semantics::BitsToDouble(b);
                const double dr = (ins.aux == 0u) ? (da + db)
                                  : ((ins.aux == 1u) ? (da - db) : ((ins.aux == 2u) ? (da * db) : (da / db)));
                res = tenzza::runtime::semantics::DoubleToBits(
                    (ins.aux == 3u) ? tenzza::runtime::semantics::CanonicalizeF64(dr) : dr);
                rv = true;
            } break;
        case TINY_F32_ARITH:
            if (va && vb) {
                const float fa = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a));
                const float fb = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(b));
                const float fr = (ins.aux == 0u) ? (fa + fb)
                                 : ((ins.aux == 1u) ? (fa - fb) : ((ins.aux == 2u) ? (fa * fb) : (fa / fb)));
                res = static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(
                    (ins.aux == 3u) ? tenzza::runtime::semantics::CanonicalizeF32(fr) : fr));
                rv = true;
            } break;
        case TINY_F64_DIV_K:
            if (va && vb) {
                const double q = TinyFastF64DivK(tenzza::runtime::semantics::BitsToDouble(a), tenzza::runtime::semantics::BitsToDouble(sp.divs[ins.aux].d), tenzza::runtime::semantics::BitsToDouble(ins.imm));
                res = tenzza::runtime::semantics::DoubleToBits(tenzza::runtime::semantics::CanonicalizeF64(q)); rv = true;
            } break;
        case TINY_SDIV_K: case TINY_SMOD_K:
            if (va) {
                const int64_t n = static_cast<int64_t>(a);
                const TinyMagicDiv64 &md = sp.divs[ins.aux];
                if ((md.flags & 12u) == 12u && n == static_cast<int64_t>(ins.imm)) {
                    if (ins.op == TINY_SDIV_K) ovf = true;
                    else { res = 0ULL; rv = true; }
                } else {
                    const int64_t q = TinyFastSignedDiv64(n, md);
                    const int64_t sd = ((md.flags & 8u) != 0u) ? (-static_cast<int64_t>(md.d)) : static_cast<int64_t>(md.d);
                    res = static_cast<uint64_t>((ins.op == TINY_SDIV_K) ? q : (n - q * sd));
                    rv = true;
                }
            } break;
        case TINY_DEC64_DIV_K:
            if (va) {
                const int64_t sa = static_cast<int64_t>(a);
                const uint64_t mul10 = tenzza::runtime::semantics::Pow10U64(ins.aux);
                int64_t scaled = 0LL;
                if (!TinyCheckedMulI64(sa, static_cast<int64_t>(mul10), scaled)) {
                    local_fb = true;
                } else {
                    const int64_t q = TinyFastSignedDiv64(scaled, sp.divs[ins.s1]);
                    if (q == INT64_MIN) {
                        ovf = true;
                    } else {
                        const uint64_t aq = (q < 0LL) ? static_cast<uint64_t>(-q) : static_cast<uint64_t>(q);
                        if (aq > ins.imm) ovf = true;
                        else { res = static_cast<uint64_t>(q); rv = true; }
                    }
                }
            } break;
        case TINY_CMP_S: case TINY_CMP_U: case TINY_CMP_F32: case TINY_CMP_F64:
            if (va && vb) {
                uint64_t ua = a, ub = b;
                if (ins.op == TINY_CMP_S) { ua ^= (1ULL << 63u); ub ^= (1ULL << 63u); }
                else if (ins.op == TINY_CMP_F32) {
                    ua = static_cast<uint64_t>(tenzza::runtime::semantics::FloatTotalOrderKey(
                        tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(ua))));
                    ub = static_cast<uint64_t>(tenzza::runtime::semantics::FloatTotalOrderKey(
                        tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(ub))));
                } else if (ins.op == TINY_CMP_F64) {
                    ua = tenzza::runtime::semantics::DoubleTotalOrderKey(tenzza::runtime::semantics::BitsToDouble(ua));
                    ub = tenzza::runtime::semantics::DoubleTotalOrderKey(tenzza::runtime::semantics::BitsToDouble(ub));
                }
                const bool cr = (ins.aux == 0u) ? (ua == ub) : ((ins.aux == 1u) ? (ua != ub)
                    : ((ins.aux == 2u) ? (ua < ub) : ((ins.aux == 3u) ? (ua <= ub) : ((ins.aux == 4u) ? (ua > ub) : (ua >= ub)))));
                res = cr ? 1ULL : 0ULL; rv = true;
            } break;
        case TINY_AND: case TINY_OR: {
            const bool a0 = a != 0ULL, a1 = b != 0ULL;
            const bool dom = (ins.op == TINY_AND) ? ((va && !a0) || (vb && !a1)) : ((va && a0) || (vb && a1));
            if (dom) { res = (ins.op == TINY_OR) ? 1ULL : 0ULL; rv = true; }
            else if (va && vb) { res = (ins.op == TINY_AND) ? 1ULL : 0ULL; rv = true; }
            break;
        }
        case TINY_NOT: res = (va && a == 0ULL) ? 1ULL : 0ULL; rv = va; break;
        case TINY_NULL_TEST: {
            const bool nz = a != 0ULL;
            const bool nr = (ins.aux == 0u) ? !va : ((ins.aux == 1u) ? va : ((ins.aux == 2u) ? (va && nz)
                            : ((ins.aux == 3u) ? (va && !nz) : ((ins.aux == 4u) ? !(va && nz) : !(va && !nz)))));
            res = nr ? 1ULL : 0ULL; rv = true; break;
        }
        case TINY_CASE: {
            const bool cond = va && (a != 0ULL); chosen = cond ? s1 : s2;
            res = cond ? b : TinySelReg(s2, r0, r1, r2, r3, r4, r5, r6, r7);
            rv = ((vmask >> chosen) & 1u) != 0u; break;
        }
        case TINY_COALESCE: chosen = va ? s0 : s1; res = va ? a : b; rv = va ? va : vb; break;
        case TINY_NULLIF: {
            if (!va) { rv = false; }
            else {
                bool eq = false;
                if (vb) {
                    if (ins.aux == 2u) {
                        eq = tenzza::runtime::semantics::DoubleEqDuckDB(
                            tenzza::runtime::semantics::BitsToDouble(a),
                            tenzza::runtime::semantics::BitsToDouble(b));
                    } else if (ins.aux == 1u) {
                        eq = tenzza::runtime::semantics::FloatEqDuckDB(
                            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)),
                            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(b)));
                    } else {
                        eq = (a == b);
                    }
                }
                if (!eq) { res = a; rv = true; }
            }
            break;
        }
        case TINY_CAST_INT_DEC:
            if (va) {
                bool ok = (s1 == 0u || a <= static_cast<uint64_t>(INT64_MAX));
                int64_t sc = static_cast<int64_t>(a);
                if (ok && ins.imm != 1ULL) {
                    if (ins.imm == 0ULL) { ok = (sc == 0LL); sc = 0LL; }
                    else ok = TinyCheckedMulI64(sc, static_cast<int64_t>(ins.imm), sc);
                }
                const int64_t lim = static_cast<int64_t>(sp.divs[ins.aux].d);
                if (ok && sc > -lim && sc < lim) { res = static_cast<uint64_t>(sc); rv = true; }
                else if (s2 == 0u) ovf = true;
            } break;
        case TINY_CAST_DEC_F64:
            if (va) {
                const int64_t sv = static_cast<int64_t>(a); double dr = static_cast<double>(sv);
                if (s1 != 0u) {
                    const TinyMagicDiv64 &md = sp.divs[ins.aux]; int64_t q_i = 0LL, rem_i = sv;
                    if (sv < -(1LL << 53) || sv > (1LL << 53)) { q_i = TinyFastSignedDiv64(sv, md); rem_i = sv - q_i * static_cast<int64_t>(md.d); }
                    const double frac = TinyFastF64DivK(static_cast<double>(rem_i), static_cast<double>(md.d), tenzza::runtime::semantics::BitsToDouble(ins.imm));
                    dr = (q_i != 0LL) ? (static_cast<double>(q_i) + frac) : frac;
                }
                res = tenzza::runtime::semantics::DoubleToBits(dr); rv = true;
            } break;
        case TINY_CAST_TO_F64:
            if (va) {
                if (s1 == 1u) {
                    if (ins.aux == 3u) {
                        const double d = tenzza::runtime::semantics::BitsToDouble(a);
                        const float f = static_cast<float>(d);
                        if (IsFiniteF64(d) && !IsFiniteF64(static_cast<double>(f))) {
                            if (s2 == 0u) ovf = true;
                        } else {
                            res = static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(f));
                            rv = true;
                        }
                    } else {
                        const float f = (ins.aux == 0u) ? static_cast<float>(static_cast<int64_t>(a))
                                        : ((ins.aux == 2u) ? tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a))
                                           : static_cast<float>(a));
                        res = static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(f));
                        rv = true;
                    }
                } else {
                    const double d = (ins.aux == 0u) ? static_cast<double>(static_cast<int64_t>(a))
                                     : ((ins.aux == 2u) ? static_cast<double>(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)))
                                        : ((ins.aux == 3u) ? tenzza::runtime::semantics::BitsToDouble(a) : static_cast<double>(a)));
                    res = tenzza::runtime::semantics::DoubleToBits(d); rv = true;
                }
            } break;
        case TINY_CAST_TEMPORAL:
            if (va) {
                const auto sp_t = tenzza::expr::cast::Decode(ins.imm);
                uint64_t tout = 0ULL;
                if (tenzza::expr::cast::ConvertTemporal(sp_t, a, tout)) {
                    res = tout;
                    rv = true;
                } else if (tenzza::expr::cast::ThrowsOnFailure(sp_t, s2 != 0u)) {
                    ovf = true;
                }
            } break;
        case TINY_CAST_INT_CHK:
            if (va) {
                bool ok = true;
                if (ins.aux >= 16u) {
                    const uint8_t ddt = static_cast<uint8_t>(ins.aux - 16u);
                    const double dv = (s1 != 0u)
                                          ? static_cast<double>(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)))
                                          : tenzza::runtime::semantics::BitsToDouble(a);
                    if (!IsFiniteF64(dv)) {
                        ok = false;
                    } else {
                        const double lo = (ddt == TENZZA_DTYPE_I64) ? -9223372036854775808.0
                                          : ((ddt == TENZZA_DTYPE_I32) ? -2147483648.0
                                             : ((ddt == TENZZA_DTYPE_I16) ? -32768.0 : -128.0));
                        const double hi = -lo;
                        ok = (dv >= lo && dv < hi);
                        if (ok) {
                            const double rvd = rint(dv);
                            res = static_cast<uint64_t>(
                                rvd == hi ? tenzza::expr::SignedMinFor(ddt)
                                          : static_cast<int64_t>(rvd));
                        }
                    }
                } else if (ins.aux <= TENZZA_DTYPE_I64) {
                    const int64_t lo = tenzza::expr::SignedMinFor(ins.aux), hi = tenzza::expr::SignedMaxFor(ins.aux);
                    ok = (s1 != 0u) ? (static_cast<int64_t>(a) >= lo && static_cast<int64_t>(a) <= hi) : (a <= static_cast<uint64_t>(hi));
                    res = a;
                } else {
                    ok = !(s1 != 0u && static_cast<int64_t>(a) < 0LL) && a <= tenzza::expr::UnsignedMaxFor(ins.aux);
                    res = a;
                }
                if (ok) rv = true; else if (s2 == 0u) ovf = true;
            } break;
        case TINY_UNARY_S:
            if (va) {
                if (ins.aux == 2u) { res = tenzza::runtime::semantics::DoubleToBits(tenzza::runtime::semantics::CanonicalizeF64(-tenzza::runtime::semantics::BitsToDouble(a))); rv = true; }
                else if (ins.aux == 3u) { res = tenzza::runtime::semantics::DoubleToBits(tenzza::runtime::semantics::CanonicalizeF64(fabs(tenzza::runtime::semantics::BitsToDouble(a)))); rv = true; }
                else if (ins.aux == 6u) { res = static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(tenzza::runtime::semantics::CanonicalizeF32(-tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a))))); rv = true; }
                else if (ins.aux == 7u) { res = static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(tenzza::runtime::semantics::CanonicalizeF32(fabsf(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)))))); rv = true; }
                else if (ins.aux == 4u) {
                    const int64_t sv = static_cast<int64_t>(a);
                    res = static_cast<uint64_t>((sv > 0LL) ? 1LL : ((sv < 0LL) ? -1LL : 0LL));
                    rv = true;
                } else if (ins.aux == 5u) {
                    const double dv = tenzza::runtime::semantics::BitsToDouble(a);
                    res = tenzza::runtime::semantics::IsNaNF64(dv) ? 0ULL
                          : static_cast<uint64_t>((dv > 0.0) ? 1LL : ((dv < 0.0) ? -1LL : 0LL));
                    rv = true;
                } else {
                    const int64_t sv = static_cast<int64_t>(a);
                    if (ins.aux == 1u && sv >= 0LL) { res = a; rv = true; }
                    else if (sv == static_cast<int64_t>(ins.imm)) ovf = true;
                    else { res = static_cast<uint64_t>(0ULL - a); rv = true; }
                }
            } break;
        case TINY_BITWISE:
            if (va && (ins.aux == TENZZA_EOP_BIT_NOT || vb)) {
                tenzza::expr::EvalBitwiseOp64(ins.aux, s2, a, b, res, ovf);
                rv = !ovf;
            } break;
        case TINY_MINMAX:
            if (va || vb) {
                if (!va) { res = b; rv = true; }
                else if (!vb) { res = a; rv = true; }
                else {
                    const bool is_least = (ins.aux & 1u) != 0u;
                    const uint8_t cls = static_cast<uint8_t>(ins.aux >> 1u);
                    bool a_lt_b = false;
                    if (cls == 0u) a_lt_b = static_cast<int64_t>(a) < static_cast<int64_t>(b);
                    else if (cls == 1u) a_lt_b = a < b;
                    else if (cls == 2u) {
                        a_lt_b = tenzza::runtime::semantics::DoubleLtDuckDB(
                            tenzza::runtime::semantics::BitsToDouble(a),
                            tenzza::runtime::semantics::BitsToDouble(b));
                    } else {
                        a_lt_b = tenzza::runtime::semantics::FloatLtDuckDB(
                            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)),
                            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(b)));
                    }
                    res = (is_least ? a_lt_b : !a_lt_b) ? a : b;
                    rv = true;
                }
            } break;
        case TINY_IS_DISTINCT: {
            const bool neg = (ins.aux & 1u) != 0u;
            const uint8_t cls = static_cast<uint8_t>(ins.aux >> 1u);
            bool eq = false;
            if (!va && !vb) eq = true;
            else if (va && vb) {
                if (cls == 2u) {
                    eq = tenzza::runtime::semantics::DoubleEqDuckDB(
                        tenzza::runtime::semantics::BitsToDouble(a),
                        tenzza::runtime::semantics::BitsToDouble(b));
                } else if (cls == 1u) {
                    eq = tenzza::runtime::semantics::FloatEqDuckDB(
                        tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)),
                        tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(b)));
                } else {
                    eq = (a == b);
                }
            }
            res = (neg ? eq : !eq) ? 1ULL : 0ULL;
            rv = true;
            break;
        }
        case TINY_F64_ROUND:
            if (va) {
                const double dv = tenzza::runtime::semantics::BitsToDouble(a);
                double rr = dv;
                if (IsFiniteF64(dv)) {
                    if (ins.aux == 0u) rr = floor(dv);
                    else if (ins.aux == 1u) rr = ceil(dv);
                    else if (ins.aux == 2u) rr = trunc(dv);
                    else rr = round(dv);
                }
                res = tenzza::runtime::semantics::DoubleToBits(
                    tenzza::runtime::semantics::CanonicalizeF64(rr));
                rv = true;
            } break;
        case TINY_TEMPORAL:
            if (va) {
                bool tv = true;
                tenzza::expr::EvalTemporal64(ins.aux, s1, s2, a, res, &tv);
                rv = tv;
            } break;
        case TINY_EPOCH_MS:
            if (va) {
                tenzza::expr::EvalEpochMs64(s1, a, res, ovf);
                rv = !ovf;
            } break;
        default: break;
        }
        TinyWriteReg(dst, res, r0, r1, r2, r3, r4, r5, r6, r7);
        if (rv) vmask |= (1u << dst); else vmask &= ~(1u << dst);
        if (ovf || emask != 0u) {
            const bool inh = ovf || (((ins.use_mask & 0x80u) != 0u)
                ? ((((emask >> s0) | (emask >> chosen)) & 1u) != 0u)
                : ((((ins.use_mask & 1u) != 0u) && (((emask >> s0) & 1u) != 0u)) ||
                   (((ins.use_mask & 2u) != 0u) && (((emask >> s1) & 1u) != 0u))));
            if (inh) emask |= (1u << dst); else emask &= ~(1u << dst);
        }
    }
    if (local_fb && need_fb_out != nullptr) *need_fb_out = true;
    const uint8_t out_r = sp.output_reg;
    const bool ovf = ((emask >> out_r) & 1u) != 0u, ok = (((vmask >> out_r) & 1u) != 0u) && !ovf && !local_fb;
    return tenzza::expr::inlined::InlineEvalResult64{ok ? TinySelReg(out_r, r0, r1, r2, r3, r4, r5, r6, r7) : 0ULL,
                                                ok ? uint8_t{1u} : uint8_t{0u},
                                                ovf ? uint8_t{1u} : uint8_t{0u}, {0u, 0u}};
}

// ---------------------------------------------------------------------------
// A0 Ungrouped & A4 Inline64 Grouped Tiny ALU Multi-Agg Kernels (0 CALL, 0 STL)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void TinyAccumCompact(uint8_t op, uint8_t is_iavg, uint8_t dt,
                                                 uint64_t raw, uint64_t &u0, uint64_t &u1,
                                                 uint64_t &cnt, uint32_t &ovf_bit, uint32_t *d_ovf) {
    if (op == TENZZA_AGG_OP_COUNT) { u0 += 1ULL; return; }
    if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
        const auto v = tenzza::expr::inlined::InlineScalarToI128(dt, raw);
        tenzza::runtime::semantics::SignedI128 next{};
        if (!tenzza::runtime::semantics::CheckedAddI128({u0, static_cast<int64_t>(u1)}, v, next) &&
            op == TENZZA_AGG_OP_SUM_I128) { ovf_bit = 1u; atomicOr(d_ovf, 1u); }
        u0 = next.lo; u1 = static_cast<uint64_t>(next.hi); cnt += 1ULL;
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        const double x = tenzza::expr::inlined::InlineScalarToDouble(dt, raw);
        u0 = tenzza::runtime::semantics::DoubleToBits((cnt == 0ULL) ? x : (tenzza::runtime::semantics::BitsToDouble(u0) + x)); cnt += 1ULL;
    } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
        const uint64_t ok = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(dt, raw);
        if (cnt == 0ULL || ((op == TENZZA_AGG_OP_MIN) ? (ok < u0) : (ok > u0))) u0 = ok;
        cnt += 1ULL;
    }
}

__device__ __forceinline__ void TinyCombinePartial(uint8_t op, uint8_t is_iavg, GaggPartialAggState &dst,
                                                   const GaggPartialAggState &src, uint32_t *d_ovf) {
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) { dst.u0 += src.u0; return; }
    if (src.u3 == 0ULL) return;
    if (dst.u3 == 0ULL) { dst = src; return; }
    if (op == TENZZA_AGG_OP_SUM_I128 || (op == TENZZA_AGG_OP_AVG && is_iavg != 0u)) {
        const int64_t ahi = static_cast<int64_t>(dst.u1), bhi = static_cast<int64_t>(src.u1);
        const bool ovf_in = (dst.u2 != ((ahi < 0) ? ~0ULL : 0ULL)) || (src.u2 != ((bhi < 0) ? ~0ULL : 0ULL));
        tenzza::runtime::semantics::SignedI128 next{};
        const bool ok = tenzza::runtime::semantics::CheckedAddI128({dst.u0, ahi}, {src.u0, bhi}, next);
        if (!ok && op == TENZZA_AGG_OP_SUM_I128) atomicOr(d_ovf, 1u);
        const uint64_t ext = (next.hi < 0) ? ~0ULL : 0ULL;
        dst.u0 = next.lo; dst.u1 = static_cast<uint64_t>(next.hi);
        dst.u2 = ((ovf_in || !ok) && op == TENZZA_AGG_OP_SUM_I128) ? (ext ^ 1ULL) : ext;
        dst.u3 += src.u3;
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) { dst.d0 += src.d0; dst.u3 += src.u3; }
    else if (op == TENZZA_AGG_OP_MIN) { if (src.u0 < dst.u0) dst.u0 = src.u0; dst.u3 += src.u3; }
    else if (op == TENZZA_AGG_OP_MAX) { if (src.u0 > dst.u0) dst.u0 = src.u0; dst.u3 += src.u3; }
}

// ---------------------------------------------------------------------------
// Host-Side Tiny ALU Compiler, Direct DELTA_FOR Resolver, & Shared Row Cache
// ---------------------------------------------------------------------------

struct TinyFlatCacheEntry {
    TenzzaColKey key{};
    uint8_t dtype = 0u;
    TinyColPtr ptr{};
    uint8_t tag = 0xFFu;
    bool has_nulls = false;
};

struct TinyCompColTable {
    tenzza::expr::CompressedFixedColDev cols[kTinyMaxCompCols]{};
    TenzzaColKey keys[kTinyMaxCompCols]{};
    uint8_t num_cols = 0u;
    bool has_comp = false;
    uint16_t delta_for_mask = 0u;
    TinyFlatCacheEntry flat_cache[16]{};
    uint8_t num_flat_cache = 0u;
};

inline TinyMagicDiv64 TinyMakeMagicSigned64(int64_t d) {
    TinyMagicDiv64 m{};
    const bool neg = (d < 0LL);
    const uint64_t ad = neg ? static_cast<uint64_t>(-d) : static_cast<uint64_t>(d);
    m.d = ad;
    if (ad == 1ULL) {
        m.flags = static_cast<uint8_t>(4u | (neg ? 8u : 0u));
        return m;
    }
    if ((ad & (ad - 1ULL)) == 0ULL) {
        for (uint64_t t = ad; t > 1ULL; t >>= 1u) ++m.shift;
        m.flags = static_cast<uint8_t>(2u | (neg ? 8u : 0u));
        return m;
    }
    constexpr uint64_t kT = 1ULL << 63u;
    const uint64_t anc = kT - 1ULL - (kT % ad);
    uint32_t p = 63u;
    uint64_t q1 = kT / anc, r1 = kT - q1 * anc, q2 = kT / ad, r2 = kT - q2 * ad, delta = 0ULL;
    do {
        ++p; q1 <<= 1u; r1 <<= 1u; if (r1 >= anc) { ++q1; r1 -= anc; }
        q2 <<= 1u; r2 <<= 1u; if (r2 >= ad) { ++q2; r2 -= ad; }
        delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0ULL));
    const int64_t M = static_cast<int64_t>(q2 + 1ULL);
    m.magic = static_cast<uint64_t>(M); m.shift = static_cast<uint8_t>(p - 64u);
    m.flags = static_cast<uint8_t>((M < 0LL ? 1u : 0u) | (neg ? 8u : 0u));
    return m;
}

inline uint8_t TinyResolveColTag(uint8_t dt, uint8_t fw, uint8_t has_nulls, uint8_t is_u8, const void *vp) {
    if (dt > TENZZA_DTYPE_BOOL) return 0xFFu;
    uint8_t eff = dt;
    if (fw != 0u && dt != TENZZA_DTYPE_F32 && dt != TENZZA_DTYPE_F64) {
        if (tenzza::expr::IsSignedIntDType(dt)) {
            eff = (fw == 1u) ? static_cast<uint8_t>(TENZZA_DTYPE_I8)
                  : ((fw == 2u) ? static_cast<uint8_t>(TENZZA_DTYPE_I16)
                  : ((fw == 4u) ? static_cast<uint8_t>(TENZZA_DTYPE_I32)
                  : ((fw == 8u) ? static_cast<uint8_t>(TENZZA_DTYPE_I64) : static_cast<uint8_t>(0xFFu))));
            if (eff == 0xFFu) return 0xFFu;
        } else if (dt == TENZZA_DTYPE_BOOL) {
            if (fw != 1u) return 0xFFu;
        } else {
            const uint8_t nw = (dt == TENZZA_DTYPE_U8) ? 1u : ((dt == TENZZA_DTYPE_U16) ? 2u : ((dt == TENZZA_DTYPE_U32) ? 4u : 8u));
            if (fw != nw) return 0xFFu;
        }
    }
    return (has_nulls == 0u || vp == nullptr) ? eff : static_cast<uint8_t>((is_u8 != 0u ? 32u : 16u) + eff);
}

inline bool TinyIsLosslessIntWiden(uint8_t s, uint8_t d) {
    if (s == d) return true;
    if (tenzza::expr::IsSignedIntDType(s) && tenzza::expr::IsSignedIntDType(d)) return d > s;
    if (tenzza::expr::IsUnsignedIntDType(s) && tenzza::expr::IsUnsignedIntDType(d)) return d > s;
    return (s == TENZZA_DTYPE_U8 && (d == TENZZA_DTYPE_I16 || d == TENZZA_DTYPE_I32 || d == TENZZA_DTYPE_I64)) ||
           (s == TENZZA_DTYPE_U16 && (d == TENZZA_DTYPE_I32 || d == TENZZA_DTYPE_I64)) || (s == TENZZA_DTYPE_U32 && d == TENZZA_DTYPE_I64);
}

inline bool TinyIsExactF64DivConst(double b) {
    if (!std::isfinite(b)) return false;
    const double ab = std::fabs(b);
    if (ab < 1e-100 || ab > 1e100) return false;
    const uint64_t bits = tenzza::runtime::semantics::DoubleToBits(ab);
    uint64_t mant = (bits & ((1ULL << 52u) - 1ULL)) | (1ULL << 52u);
    while ((mant & 1ULL) == 0ULL) mant >>= 1u;
    return mant < (1ULL << 49u);
}

inline bool ResolveViewForTiny(const TenzzaColumnView &v, uint64_t rows, int32_t device_id,
                               std::vector<std::shared_ptr<void>> &pins, TinyCompColTable &comp_tbl,
                               TinyColPtr &ptr_out, uint8_t &tag_out, uint8_t &comp_idx_out,
                               bool &has_nulls_out) {
    ptr_out = TinyColPtr{nullptr, nullptr};
    tag_out = 0xFFu;
    comp_idx_out = 0xFFu;
    has_nulls_out = false;
    if (v.d_indexed_row_ids != nullptr || v.dtype > TENZZA_DTYPE_BOOL) return false;
    if (v.storage_kind != TENZZA_STORAGE_FLAT && v.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) {
        return false;
    }
    if (rows == 0ULL) {
        tag_out = static_cast<uint8_t>(v.dtype);
        has_nulls_out = (v.has_nulls != 0u);
        return true;
    }
    const bool is_store_ref = (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF);
    const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : rows;
    const TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
    if (is_store_ref) {
        for (uint8_t i = 0u; i < comp_tbl.num_flat_cache; ++i) {
            const auto &fe = comp_tbl.flat_cache[i];
            if (fe.key.table_hash == ck.table_hash && fe.key.row_count == ck.row_count &&
                fe.key.col_idx == ck.col_idx && fe.dtype == static_cast<uint8_t>(v.dtype)) {
                ptr_out = fe.ptr;
                tag_out = fe.tag;
                has_nulls_out = fe.has_nulls;
                return true;
            }
        }
        for (uint8_t i = 0u; i < comp_tbl.num_cols; ++i) {
            if (comp_tbl.keys[i].table_hash == ck.table_hash &&
                comp_tbl.keys[i].row_count == ck.row_count &&
                comp_tbl.keys[i].col_idx == ck.col_idx &&
                comp_tbl.cols[i].dtype == static_cast<uint8_t>(v.dtype)) {
                comp_idx_out = i;
                tag_out = comp_tbl.cols[i].dtype;
                has_nulls_out = (comp_tbl.cols[i].has_nulls != 0u);
                return true;
            }
        }
        // Direct compressed path supporting TENZZA_BP_DELTA_FOR without triggering EnsureFixedCompFlat.
        if (device_id == 0 && comp_tbl.num_cols < kTinyMaxCompCols) {
            const uint8_t dt = static_cast<uint8_t>(v.dtype);
            const uint8_t want_w = tenzza::expr::FixedDTypeByteWidth(dt);
            auto entry = tenzza::storage::internal::Store().Find(ck);
            if (entry && entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp) {
                const auto &fc = *entry->fixed_comp;
                uint32_t df_cnt = 0u;
                for (uint32_t m = comp_tbl.delta_for_mask; m != 0u; m &= (m - 1u)) ++df_cnt;
                const bool df_room = !fc.has_delta_for || (df_cnt < kTinyMaxDeltaForSlots);
                const bool want_signed = tenzza::expr::IsSignedIntDType(dt);
                const bool fc_w_ok =
                    (dt == TENZZA_DTYPE_BOOL)
                        ? (fc.src_width == 1u)
                        : (fc.src_width > 0u && fc.src_width <= want_w &&
                           (fc.is_signed == want_signed ||
                            (!fc.is_signed && want_signed && fc.src_width < want_w)));
                if (!fc.lazy_flat && df_room && fc.total_rows >= rows && fc.num_segs > 0u &&
                    fc.d_segs != nullptr && !tenzza::expr::IsFloatDType(dt) && fc_w_ok) {
                    bool all_supported = (fc.h_segs.size() == fc.num_segs);
                    uint64_t rle_rows = 0ULL;
                    uint64_t rle_runs = 0ULL;
                    for (uint32_t s = 0u; all_supported && s < fc.num_segs; ++s) {
                        const auto &hs = fc.h_segs[s];
                        const uint8_t enc = hs.encoding;
                        const bool seg_w_ok =
                            (enc == TENZZA_FIXED_SEG_CONST_ALL_NULL) ||
                            (dt == TENZZA_DTYPE_BOOL
                                 ? (hs.src_width == 1u || enc == TENZZA_FIXED_SEG_CONST_VAL)
                                 : (hs.src_width > 0u && hs.src_width <= want_w &&
                                    ((hs.is_signed != 0u) == want_signed ||
                                     (hs.is_signed == 0u && want_signed && hs.src_width < want_w))));
                        if (!seg_w_ok) {
                            all_supported = false;
                            break;
                        }
                        if (enc == TENZZA_FIXED_SEG_CONST_VAL ||
                            enc == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
                            enc == TENZZA_FIXED_SEG_UNCOMPRESSED ||
                            enc == TENZZA_FIXED_SEG_BITPACKING) {
                            continue;
                        }
                        if (enc == TENZZA_FIXED_SEG_RLE && fc.d_rle_prefix != nullptr) {
                            rle_rows += static_cast<uint64_t>(hs.row_count);
                            rle_runs += static_cast<uint64_t>(hs.entry_count);
                            continue;
                        }
                        all_supported = false;
                    }
                    if (all_supported && rle_runs > 0ULL && rle_runs * 8ULL > rle_rows) {
                        all_supported = false;
                    }
                    if (all_supported) {
                        tenzza::expr::CompressedFixedColDev cc{};
                        cc.is_compressed = 1u;
                        cc.dtype = dt;
                        cc.has_nulls = fc.has_null ? 1u : 0u;
                        cc.src_width = fc.src_width;
                        cc.is_signed = fc.is_signed ? 1u : 0u;
                        cc.num_segs = fc.num_segs;
                        cc.d_segs = fc.d_segs;
                        cc.d_payload = fc.d_payload;
                        cc.d_comp_valid = fc.d_valid_bits;
                        cc.d_rle_prefix = fc.d_rle_prefix;
                        const uint8_t slot = comp_tbl.num_cols++;
                        comp_tbl.cols[slot] = cc;
                        comp_tbl.keys[slot] = ck;
                        if (fc.has_delta_for) {
                            comp_tbl.delta_for_mask |= static_cast<uint16_t>(1u << slot);
                        }
                        comp_tbl.has_comp = true;
                        pins.push_back(std::move(entry));
                        comp_idx_out = slot;
                        tag_out = cc.dtype;
                        has_nulls_out = (cc.has_nulls != 0u);
                        return true;
                    }
                }
            }
        }
    }
    tenzza::expr::CompressedFixedColDev cc{};
    bool is_comp = false;
    if (tenzza::expr::ResolveCompressedOrFlatCol(v, rows, device_id, pins, cc, is_comp) !=
        TENZZA_EXPR_OK) {
        return false;
    }
    has_nulls_out = (cc.has_nulls != 0u);
    if (is_comp) {
        uint8_t slot = comp_tbl.num_cols;
        for (uint8_t i = 0u; i < comp_tbl.num_cols; ++i) {
            if (comp_tbl.keys[i].table_hash == ck.table_hash &&
                comp_tbl.keys[i].row_count == ck.row_count &&
                comp_tbl.keys[i].col_idx == ck.col_idx &&
                comp_tbl.cols[i].dtype == cc.dtype) {
                slot = i;
                break;
            }
        }
        if (slot == comp_tbl.num_cols) {
            if (comp_tbl.num_cols >= kTinyMaxCompCols) return false;
            comp_tbl.cols[slot] = cc;
            comp_tbl.keys[slot] = ck;
            ++comp_tbl.num_cols;
        }
        comp_tbl.has_comp = true;
        comp_idx_out = slot;
        tag_out = cc.dtype;
        return true;
    }
    const void *vp = (cc.has_nulls == 0u)
                         ? nullptr
                         : (cc.valid_is_u8 != 0u ? static_cast<const void *>(cc.valid_u8)
                                                 : static_cast<const void *>(cc.valid_bits));
    tag_out = TinyResolveColTag(cc.dtype, cc.fixed_width, cc.has_nulls, cc.valid_is_u8, vp);
    if (tag_out == 0xFFu) return false;
    ptr_out = TinyColPtr{cc.data, vp};
    if (is_store_ref && comp_tbl.num_flat_cache < 16u) {
        auto &fe = comp_tbl.flat_cache[comp_tbl.num_flat_cache++];
        fe.key = ck;
        fe.dtype = static_cast<uint8_t>(v.dtype);
        fe.ptr = ptr_out;
        fe.tag = tag_out;
        fe.has_nulls = has_nulls_out;
    }
    return true;
}

inline bool LowerTinyAluInstructions(const TenzzaExprProgramDesc &p,
                                     const tenzza::expr::ExprProgramMeta &meta, uint32_t num_inputs,
                                     TinyAluProg &out) {
    uint8_t num_divs = 0u;
    auto add_div = [&](const TinyMagicDiv64 &md, uint8_t &idx_out) -> bool {
        for (uint8_t i = 0u; i < num_divs; ++i) {
            if (out.divs[i].d == md.d && out.divs[i].magic == md.magic &&
                out.divs[i].shift == md.shift && out.divs[i].flags == md.flags) {
                idx_out = i;
                return true;
            }
        }
        if (num_divs >= kTinyMaxDivs) return false;
        idx_out = num_divs;
        out.divs[num_divs++] = md;
        return true;
    };

    bool r_const[8]{}, r_cvalid[8]{};
    uint64_t r_cval[8]{};
    uint8_t r_sf64[8]{};
    int8_t r_col[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    for (uint16_t pc = 0u; pc < p.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = p.instructions[pc];
        if (ins.dst_reg >= 8u || ins.result_type > TENZZA_DTYPE_BOOL) return false;
        const uint8_t dst = ins.dst_reg, s0 = ins.src0_reg, s1 = ins.src1_reg, s2 = ins.src2_reg;
        const uint8_t s0_dt = meta.src0_dtype[pc], s1_dt = meta.src1_dtype[pc], dt = ins.result_type;
        TinyAluInstr ti{};
        ti.dst = dst;
        ti.s0 = s0;
        ti.s1 = s1;
        ti.s2 = s2;
        bool dst_const = false, dst_cvalid = false;
        uint64_t dst_cval = 0ULL;
        uint8_t dst_sf64 = 0u;
        int8_t dst_col = -1;

        switch (ins.opcode) {
        case TENZZA_EOP_COLUMN: {
            if (s0 >= num_inputs) return false;
            uint8_t hit_r = 8u;
            for (uint8_t rr = 0u; rr < 8u; ++rr) {
                if (r_col[rr] == static_cast<int8_t>(s0)) {
                    hit_r = rr;
                    break;
                }
            }
            if (hit_r < 8u) {
                ti.op = TINY_MOV;
                ti.s0 = hit_r;
                ti.s1 = 0u;
                ti.use_mask = 1u;
            } else {
                ti.op = TINY_COL;
                ti.s1 = out.col_tag[s0];
                ti.s2 = 0xFFu;
            }
            dst_col = static_cast<int8_t>(s0);
            break;
        }
        case TENZZA_EOP_CONSTANT:
            tenzza::expr::EvalConstScalar64(ins, dst_cval, dst_cvalid);
            ti.op = TINY_CONST;
            ti.imm = dst_cval;
            ti.aux = dst_cvalid ? 1u : 0u;
            dst_const = true;
            if (dt == TENZZA_DTYPE_F64 && dst_cvalid) {
                const double dv = tenzza::runtime::semantics::BitsToDouble(dst_cval);
                if (dv == 0.0 || (std::fabs(dv) >= 1e-100 && std::fabs(dv) <= 1e100)) dst_sf64 = 1u;
            }
            break;
        case TENZZA_EOP_REFERENCE:
            if (s0 >= 8u) return false;
            ti.op = TINY_MOV;
            ti.use_mask = 1u;
            dst_const = r_const[s0];
            dst_cval = r_cval[s0];
            dst_cvalid = r_cvalid[s0];
            dst_sf64 = r_sf64[s0];
            dst_col = r_col[s0];
            break;
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.use_mask = 3u;
            if (tenzza::expr::IsSignedIntDType(dt)) {
                ti.op = (ins.opcode == TENZZA_EOP_ADD)
                            ? TINY_ADD_S
                            : ((ins.opcode == TENZZA_EOP_SUBTRACT) ? TINY_SUB_S : TINY_MUL_S);
                ti.aux = (dt == TENZZA_DTYPE_I64)
                             ? 0u
                             : ((dt == TENZZA_DTYPE_I32) ? 1u
                                                         : ((dt == TENZZA_DTYPE_I16) ? 2u : 3u));
            } else if (tenzza::expr::IsUnsignedIntDType(dt)) {
                ti.op = (ins.opcode == TENZZA_EOP_ADD)
                            ? TINY_ADD_U
                            : ((ins.opcode == TENZZA_EOP_SUBTRACT) ? TINY_SUB_U : TINY_MUL_U);
                ti.aux = (dt == TENZZA_DTYPE_U64)
                             ? 0u
                             : ((dt == TENZZA_DTYPE_U32) ? 1u
                                                         : ((dt == TENZZA_DTYPE_U16) ? 2u : 3u));
            } else if (dt == TENZZA_DTYPE_F64) {
                ti.op = TINY_F64_ARITH;
                ti.aux = (ins.opcode == TENZZA_EOP_ADD)
                             ? 0u
                             : ((ins.opcode == TENZZA_EOP_SUBTRACT) ? 1u : 2u);
                if (r_sf64[s0] == 1u && r_sf64[s1] == 1u) dst_sf64 = 2u;
            } else if (dt == TENZZA_DTYPE_F32) {
                ti.op = TINY_F32_ARITH;
                ti.aux = (ins.opcode == TENZZA_EOP_ADD)
                             ? 0u
                             : ((ins.opcode == TENZZA_EOP_SUBTRACT) ? 1u : 2u);
            } else {
                return false;
            }
            break;
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY: {
            if (s0 >= 8u || s1 >= 8u) return false;
            const uint32_t w = tenzza::expr::ResolveDecimalWidth(
                ins.aux_u8, ins.imm_i64, (dt == TENZZA_DTYPE_I32) ? 9u : 18u);
            if (w == 0u || w > 18u) return false;
            uint64_t ma = tenzza::runtime::semantics::Pow10U64(w) - 1ULL;
            if (dt == TENZZA_DTYPE_I32 && ma > static_cast<uint64_t>(INT32_MAX)) {
                ma = static_cast<uint64_t>(INT32_MAX);
            }
            ti.op = (ins.opcode == TENZZA_EOP_DECIMAL_ADD)
                        ? TINY_ADD_S
                        : ((ins.opcode == TENZZA_EOP_DECIMAL_SUBTRACT) ? TINY_SUB_S : TINY_MUL_S);
            ti.aux = 4u;
            ti.imm = ma;
            ti.use_mask = 3u;
            break;
        }
        case TENZZA_EOP_DECIMAL_DIV: {
            if (s0 >= 8u || s1 >= 8u || !r_const[s1] || !r_cvalid[s1]) return false;
            if (dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64) return false;
            if (ins.imm_i64 < 0LL || ins.imm_i64 > 18LL) return false;
            const int64_t d = static_cast<int64_t>(r_cval[s1]);
            if (d == 0LL || d == INT64_MIN) return false;
            const uint32_t def_w = (dt == TENZZA_DTYPE_I32) ? 9u : 18u;
            const uint32_t w = (ins.aux_u8 != 0u && ins.aux_u8 <= def_w)
                                   ? static_cast<uint32_t>(ins.aux_u8)
                                   : def_w;
            uint64_t ma = tenzza::runtime::semantics::Pow10U64(w) - 1ULL;
            if (dt == TENZZA_DTYPE_I32 && ma > static_cast<uint64_t>(INT32_MAX)) {
                ma = static_cast<uint64_t>(INT32_MAX);
            }
            uint8_t didx = 0u;
            if (!add_div(TinyMakeMagicSigned64(d), didx)) return false;
            ti.op = TINY_DEC64_DIV_K;
            ti.aux = static_cast<uint8_t>(ins.imm_i64);
            ti.s1 = didx;
            ti.imm = ma;
            ti.use_mask = 1u;
            break;
        }
        case TENZZA_EOP_DIVIDE: {
            if (s0 >= 8u || s1 >= 8u) return false;
            if (dt == TENZZA_DTYPE_F32 && s0_dt == TENZZA_DTYPE_F32 && s1_dt == TENZZA_DTYPE_F32) {
                ti.op = TINY_F32_ARITH;
                ti.aux = 3u;
                ti.use_mask = 3u;
                break;
            }
            if (dt != TENZZA_DTYPE_F64 || s0_dt != TENZZA_DTYPE_F64 ||
                s1_dt != TENZZA_DTYPE_F64) {
                return false;
            }
            if (r_const[s1] && r_cvalid[s1] && r_sf64[s0] != 0u) {
                const double b = tenzza::runtime::semantics::BitsToDouble(r_cval[s1]);
                if (TinyIsExactF64DivConst(b)) {
                    if (r_const[s0] && r_cvalid[s0]) {
                        const double q = tenzza::runtime::semantics::CanonicalizeF64(
                            tenzza::runtime::semantics::BitsToDouble(r_cval[s0]) / b);
                        dst_const = true;
                        dst_cvalid = true;
                        dst_cval = tenzza::runtime::semantics::DoubleToBits(q);
                        ti.op = TINY_CONST;
                        ti.imm = dst_cval;
                        ti.aux = 1u;
                        ti.use_mask = 0u;
                        break;
                    }
                    TinyMagicDiv64 fd{};
                    fd.d = r_cval[s1];
                    uint8_t didx = 0u;
                    if (add_div(fd, didx)) {
                        ti.op = TINY_F64_DIV_K;
                        ti.aux = didx;
                        ti.imm = tenzza::runtime::semantics::DoubleToBits(1.0 / b);
                        ti.use_mask = 3u;
                        break;
                    }
                }
            }
            ti.op = TINY_F64_ARITH;
            ti.aux = 3u;
            ti.use_mask = 3u;
            break;
        }
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD: {
            if (s0 >= 8u || s1 >= 8u || !r_const[s1] || !r_cvalid[s1]) return false;
            const bool ok_u =
                (dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32);
            if (!tenzza::expr::IsSignedIntDType(dt) && !ok_u) return false;
            const int64_t d = static_cast<int64_t>(r_cval[s1]);
            if (d == 0LL || d == INT64_MIN) return false;
            if (ok_u && d < 0LL) return false;
            uint8_t didx = 0u;
            if (!add_div(TinyMakeMagicSigned64(d), didx)) return false;
            ti.op = (ins.opcode == TENZZA_EOP_INT_DIV) ? TINY_SDIV_K : TINY_SMOD_K;
            ti.aux = didx;
            ti.imm = tenzza::expr::IsSignedIntDType(dt)
                         ? static_cast<uint64_t>(tenzza::expr::SignedMinFor(dt))
                         : 0ULL;
            ti.use_mask = 3u;
            break;
        }
        case TENZZA_EOP_EQUAL:
        case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN:
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = tenzza::expr::IsSignedIntDType(s0_dt)
                        ? static_cast<uint8_t>(TINY_CMP_S)
                        : ((tenzza::expr::IsUnsignedIntDType(s0_dt) || s0_dt == TENZZA_DTYPE_BOOL)
                               ? static_cast<uint8_t>(TINY_CMP_U)
                               : ((s0_dt == TENZZA_DTYPE_F32)
                                      ? static_cast<uint8_t>(TINY_CMP_F32)
                                      : ((s0_dt == TENZZA_DTYPE_F64)
                                             ? static_cast<uint8_t>(TINY_CMP_F64)
                                             : static_cast<uint8_t>(0xFFu))));
            if (ti.op == 0xFFu) return false;
            ti.aux = static_cast<uint8_t>(ins.opcode - TENZZA_EOP_EQUAL);
            ti.use_mask = 3u;
            break;
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM: {
            if (s0 >= 8u || s1 >= 8u || s0_dt > TENZZA_DTYPE_BOOL) return false;
            const uint8_t cls = (s0_dt == TENZZA_DTYPE_F64)
                                    ? 2u
                                    : ((s0_dt == TENZZA_DTYPE_F32) ? 1u : 0u);
            const uint8_t neg = (ins.opcode == TENZZA_EOP_IS_NOT_DISTINCT_FROM) ? 1u : 0u;
            ti.op = TINY_IS_DISTINCT;
            ti.aux = static_cast<uint8_t>((cls << 1u) | neg);
            ti.use_mask = 3u;
            break;
        }
        case TENZZA_EOP_AND:
        case TENZZA_EOP_OR:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = (ins.opcode == TENZZA_EOP_AND) ? TINY_AND : TINY_OR;
            ti.use_mask = 3u;
            break;
        case TENZZA_EOP_NOT:
            if (s0 >= 8u) return false;
            ti.op = TINY_NOT;
            ti.use_mask = 1u;
            break;
        case TENZZA_EOP_IS_NULL:
        case TENZZA_EOP_IS_NOT_NULL:
        case TENZZA_EOP_IS_TRUE:
        case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE:
        case TENZZA_EOP_IS_NOT_FALSE:
            if (s0 >= 8u) return false;
            ti.op = TINY_NULL_TEST;
            ti.use_mask = 1u;
            ti.aux = (ins.opcode == TENZZA_EOP_IS_NULL)
                         ? 0u
                         : ((ins.opcode == TENZZA_EOP_IS_NOT_NULL)
                                ? 1u
                                : static_cast<uint8_t>(2u + (ins.opcode - TENZZA_EOP_IS_TRUE)));
            break;
        case TENZZA_EOP_CASE_WHEN:
            if (s0 >= 8u || s1 >= 8u || s2 >= 8u) return false;
            ti.op = TINY_CASE;
            ti.use_mask = 0x80u;
            if (r_sf64[s1] != 0u && r_sf64[s2] != 0u) dst_sf64 = std::max(r_sf64[s1], r_sf64[s2]);
            break;
        case TENZZA_EOP_COALESCE:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = TINY_COALESCE;
            ti.use_mask = 0x80u;
            if (r_sf64[s0] != 0u && r_sf64[s1] != 0u) dst_sf64 = std::max(r_sf64[s0], r_sf64[s1]);
            break;
        case TENZZA_EOP_NULLIF:
            if (s0 >= 8u || s1 >= 8u) return false;
            ti.op = TINY_NULLIF;
            ti.aux = (dt == TENZZA_DTYPE_F64) ? 2u : ((dt == TENZZA_DTYPE_F32) ? 1u : 0u);
            ti.use_mask = 3u;
            dst_sf64 = r_sf64[s0];
            break;
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST: {
            if (s0 >= 8u || s1 >= 8u) return false;
            const uint8_t cls = tenzza::expr::IsSignedIntDType(dt)
                                    ? 0u
                                    : ((tenzza::expr::IsUnsignedIntDType(dt) ||
                                        dt == TENZZA_DTYPE_BOOL)
                                           ? 1u
                                           : ((dt == TENZZA_DTYPE_F64) ? 2u : 3u));
            const uint8_t is_l = (ins.opcode == TENZZA_EOP_LEAST) ? 1u : 0u;
            ti.op = TINY_MINMAX;
            ti.aux = static_cast<uint8_t>((cls << 1u) | is_l);
            ti.use_mask = 3u;
            if (r_sf64[s0] != 0u && r_sf64[s1] != 0u) dst_sf64 = std::max(r_sf64[s0], r_sf64[s1]);
            break;
        }
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL:
        case TENZZA_EOP_BIT_SHR:
            if (s0 >= 8u || s1 >= 8u || !tenzza::expr::IsIntegerDType(dt)) return false;
            ti.op = TINY_BITWISE;
            ti.aux = ins.opcode;
            ti.s2 = dt;
            ti.use_mask = 3u;
            break;
        case TENZZA_EOP_BIT_NOT:
            if (s0 >= 8u || !tenzza::expr::IsIntegerDType(dt)) return false;
            ti.op = TINY_BITWISE;
            ti.aux = TENZZA_EOP_BIT_NOT;
            ti.s2 = dt;
            ti.use_mask = 1u;
            break;
        case TENZZA_EOP_FLOOR:
        case TENZZA_EOP_CEIL:
        case TENZZA_EOP_TRUNC:
            if (s0 >= 8u || dt != TENZZA_DTYPE_F64) return false;
            ti.op = TINY_F64_ROUND;
            ti.aux = (ins.opcode == TENZZA_EOP_FLOOR)
                         ? 0u
                         : ((ins.opcode == TENZZA_EOP_CEIL) ? 1u : 2u);
            ti.use_mask = 1u;
            dst_sf64 = r_sf64[s0];
            break;
        case TENZZA_EOP_ROUND:
            if (s0 >= 8u || dt != TENZZA_DTYPE_F64 ||
                ins.src1_reg != tenzza::expr::kExprUnusedReg || ins.imm_i64 != 0LL) {
                return false;
            }
            ti.op = TINY_F64_ROUND;
            ti.aux = 3u;
            ti.use_mask = 1u;
            dst_sf64 = r_sf64[s0];
            break;
        case TENZZA_EOP_SIGN:
            if (s0 >= 8u) return false;
            ti.op = TINY_UNARY_S;
            ti.use_mask = 1u;
            if (tenzza::expr::IsSignedIntDType(s0_dt)) ti.aux = 4u;
            else if (s0_dt == TENZZA_DTYPE_F64) ti.aux = 5u;
            else return false;
            break;
        case TENZZA_EOP_EPOCH_MS:
            if (s0 >= 8u || dt != TENZZA_DTYPE_I64 ||
                (s0_dt != TENZZA_DTYPE_I32 && s0_dt != TENZZA_DTYPE_I64)) {
                return false;
            }
            ti.op = TINY_EPOCH_MS;
            ti.s1 = s0_dt;
            ti.use_mask = 1u;
            break;
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS:
            if (s0 >= 8u) return false;
            ti.op = TINY_UNARY_S;
            ti.use_mask = 1u;
            if (tenzza::expr::IsSignedIntDType(dt)) {
                ti.aux = (ins.opcode == TENZZA_EOP_NEG) ? 0u : 1u;
                ti.imm = static_cast<uint64_t>(tenzza::expr::SignedMinFor(dt));
            } else if (dt == TENZZA_DTYPE_F64) {
                ti.aux = (ins.opcode == TENZZA_EOP_NEG) ? 2u : 3u;
                dst_sf64 = r_sf64[s0];
            } else if (dt == TENZZA_DTYPE_F32) {
                ti.aux = (ins.opcode == TENZZA_EOP_NEG) ? 6u : 7u;
            } else {
                return false;
            }
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST: {
            if (s0 >= 8u) return false;
            const bool is_try = (ins.opcode == TENZZA_EOP_TRY_CAST);
            if (is_try && ins.aux_u8 != 0u) return false;
            ti.use_mask = 1u;
            if ((ins.flags & tenzza::expr::cast::kLogicalCast) != 0u) {
                const auto sp = tenzza::expr::cast::Decode(ins.imm_u64);
                if (sp.src >= tenzza::expr::cast::DATE || sp.dst >= tenzza::expr::cast::DATE) {
                    if (!tenzza::expr::cast::TimestampPair(sp.src, sp.dst)) return false;
                    ti.op = TINY_CAST_TEMPORAL;
                    ti.s2 = is_try ? 1u : 0u;
                    ti.imm = ins.imm_u64;
                    break;
                }
                if (sp.src == tenzza::expr::cast::DECIMAL && dt == TENZZA_DTYPE_F64 &&
                    sp.src_scale <= 18u) {
                    const int64_t div_i =
                        static_cast<int64_t>(tenzza::runtime::semantics::Pow10U64(sp.src_scale));
                    dst_sf64 = 1u;
                    if (r_const[s0] && r_cvalid[s0]) {
                        const int64_t v = static_cast<int64_t>(r_cval[s0]);
                        const double dv =
                            (sp.src_scale == 0u)
                                ? static_cast<double>(v)
                                : (static_cast<double>(v / div_i) +
                                   static_cast<double>(v % div_i) / static_cast<double>(div_i));
                        dst_const = true;
                        dst_cvalid = true;
                        dst_cval = tenzza::runtime::semantics::DoubleToBits(dv);
                        ti.op = TINY_CONST;
                        ti.imm = dst_cval;
                        ti.aux = 1u;
                        ti.use_mask = 0u;
                    } else {
                        uint8_t didx = 0u;
                        if (sp.src_scale > 0u && !add_div(TinyMakeMagicSigned64(div_i), didx)) {
                            return false;
                        }
                        ti.op = TINY_CAST_DEC_F64;
                        ti.s1 = sp.src_scale > 0u ? 1u : 0u;
                        ti.aux = didx;
                        ti.imm = tenzza::runtime::semantics::DoubleToBits(
                            1.0 / static_cast<double>(div_i));
                    }
                } else if (sp.dst == tenzza::expr::cast::DECIMAL &&
                           !tenzza::expr::IsFloatDType(s0_dt) && s0_dt != TENZZA_DTYPE_BOOL &&
                           sp.src_scale <= sp.dst_scale && sp.dst_width >= 1u &&
                           sp.dst_width <= 18u) {
                    const uint32_t diff = static_cast<uint32_t>(sp.dst_scale - sp.src_scale);
                    const uint64_t scale_m =
                        (diff > 18u) ? 0ULL : tenzza::runtime::semantics::Pow10U64(diff);
                    const int64_t lim_i =
                        static_cast<int64_t>(tenzza::runtime::semantics::Pow10U64(sp.dst_width));
                    bool folded = false;
                    if (r_const[s0] && r_cvalid[s0]) {
                        const bool is_u = tenzza::expr::IsUnsignedIntDType(s0_dt);
                        bool ok = (!is_u || r_cval[s0] <= static_cast<uint64_t>(INT64_MAX));
                        int64_t sc = static_cast<int64_t>(r_cval[s0]);
                        if (ok && scale_m != 1ULL) {
                            if (scale_m == 0ULL) {
                                ok = (sc == 0LL);
                                sc = 0LL;
                            } else {
                                ok = tenzza::runtime::semantics::CheckedMulI64(
                                    sc, static_cast<int64_t>(scale_m), sc);
                            }
                        }
                        if (ok && sc > -lim_i && sc < lim_i) {
                            dst_const = true;
                            dst_cvalid = true;
                            dst_cval = static_cast<uint64_t>(sc);
                            ti.op = TINY_CONST;
                            ti.imm = dst_cval;
                            ti.aux = 1u;
                            ti.use_mask = 0u;
                            folded = true;
                        }
                    }
                    if (!folded) {
                        TinyMagicDiv64 lim{};
                        lim.d = static_cast<uint64_t>(lim_i);
                        uint8_t didx = 0u;
                        if (!add_div(lim, didx)) return false;
                        ti.op = TINY_CAST_INT_DEC;
                        ti.s1 = tenzza::expr::IsUnsignedIntDType(s0_dt) ? 1u : 0u;
                        ti.s2 = is_try ? 1u : 0u;
                        ti.aux = didx;
                        ti.imm = scale_m;
                    }
                } else if (sp.src == tenzza::expr::cast::DECIMAL &&
                           sp.dst == tenzza::expr::cast::NUMBER && dt == TENZZA_DTYPE_I64 &&
                           sp.src_scale == 0u) {
                    ti.op = TINY_MOV;
                    dst_const = r_const[s0];
                    dst_cval = r_cval[s0];
                    dst_cvalid = r_cvalid[s0];
                } else {
                    return false;
                }
            } else {
                if (TinyIsLosslessIntWiden(s0_dt, dt)) {
                    ti.op = TINY_MOV;
                    dst_const = r_const[s0];
                    dst_cval = r_cval[s0];
                    dst_cvalid = r_cvalid[s0];
                } else if (dt == TENZZA_DTYPE_F64 && s0_dt <= TENZZA_DTYPE_BOOL) {
                    dst_sf64 = (s0_dt != TENZZA_DTYPE_F64) ? 1u : r_sf64[s0];
                    ti.op = TINY_CAST_TO_F64;
                    ti.s1 = 0u;
                    ti.s2 = 0u;
                    ti.aux = tenzza::expr::IsSignedIntDType(s0_dt)
                                 ? 0u
                                 : ((s0_dt == TENZZA_DTYPE_F32)
                                        ? 2u
                                        : ((s0_dt == TENZZA_DTYPE_F64) ? 3u : 1u));
                    if (r_const[s0] && r_cvalid[s0]) {
                        const uint64_t raw = r_cval[s0];
                        const double dv =
                            (ti.aux == 0u)
                                ? static_cast<double>(static_cast<int64_t>(raw))
                                : ((ti.aux == 2u)
                                       ? static_cast<double>(
                                             tenzza::runtime::semantics::BitsToFloat(
                                                 static_cast<uint32_t>(raw)))
                                       : ((ti.aux == 3u)
                                              ? tenzza::runtime::semantics::BitsToDouble(raw)
                                              : static_cast<double>(raw)));
                        dst_const = true;
                        dst_cvalid = true;
                        dst_cval = tenzza::runtime::semantics::DoubleToBits(dv);
                        ti.op = TINY_CONST;
                        ti.imm = dst_cval;
                        ti.aux = 1u;
                        ti.use_mask = 0u;
                    }
                } else if (dt == TENZZA_DTYPE_F32 && s0_dt <= TENZZA_DTYPE_BOOL) {
                    ti.op = TINY_CAST_TO_F64;
                    ti.s1 = 1u;
                    ti.s2 = is_try ? 1u : 0u;
                    ti.aux = tenzza::expr::IsSignedIntDType(s0_dt)
                                 ? 0u
                                 : ((s0_dt == TENZZA_DTYPE_F32)
                                        ? 2u
                                        : ((s0_dt == TENZZA_DTYPE_F64) ? 3u : 1u));
                } else if (tenzza::expr::IsIntegerDType(s0_dt) &&
                           tenzza::expr::IsIntegerDType(dt)) {
                    ti.op = TINY_CAST_INT_CHK;
                    ti.s1 = tenzza::expr::IsSignedIntDType(s0_dt) ? 1u : 0u;
                    ti.s2 = is_try ? 1u : 0u;
                    ti.aux = dt;
                } else if ((s0_dt == TENZZA_DTYPE_F64 || s0_dt == TENZZA_DTYPE_F32) &&
                           tenzza::expr::IsSignedIntDType(dt)) {
                    ti.op = TINY_CAST_INT_CHK;
                    ti.s1 = (s0_dt == TENZZA_DTYPE_F32) ? 1u : 0u;
                    ti.s2 = is_try ? 1u : 0u;
                    ti.aux = static_cast<uint8_t>(16u + dt);
                } else {
                    return false;
                }
            }
            break;
        }
        default:
            if (tenzza::expr::IsTemporalOpcode(ins.opcode)) {
                if (s0 >= 8u) return false;
                ti.op = TINY_TEMPORAL;
                ti.aux = ins.opcode;
                ti.s1 = s0_dt;
                ti.s2 = dt;
                ti.use_mask = 1u;
                break;
            }
            return false;
        }
        out.instrs[pc] = ti;
        r_const[dst] = dst_const;
        r_cval[dst] = dst_cval;
        r_cvalid[dst] = dst_cvalid;
        r_sf64[dst] = dst_sf64;
        r_col[dst] = dst_col;
    }
    out.num_instrs = p.num_instructions;
    out.output_reg = p.output_reg;
    out.output_dtype = p.output_dtype;
    out.active = 1u;
    return true;
}

struct TinyRowCacheAssigner {
    struct Entry {
        uint8_t comp_idx = 0xFFu;
        uint8_t tag = 0xFFu;
        const void *data = nullptr;
        const void *valid = nullptr;
        uint16_t refs = 0u;
        uint8_t slot = 0xFFu;
    };
    Entry entries[64]{};
    uint32_t count = 0u;

    int32_t FindOrAdd(uint8_t comp_idx, uint8_t tag, const void *data, const void *valid) {
        if (comp_idx == 0xFFu && data == nullptr) return -1;
        for (uint32_t i = 0u; i < count; ++i) {
            const auto &e = entries[i];
            if (comp_idx != 0xFFu || e.comp_idx != 0xFFu) {
                if (e.comp_idx == comp_idx && e.tag == tag) {
                    ++entries[i].refs;
                    return static_cast<int32_t>(i);
                }
            } else if (e.data == data && e.valid == valid && e.tag == tag) {
                ++entries[i].refs;
                return static_cast<int32_t>(i);
            }
        }
        if (count >= 64u) return -1;
        const uint32_t idx = count++;
        entries[idx] = Entry{comp_idx, tag, data, valid, 1u, 0xFFu};
        return static_cast<int32_t>(idx);
    }

    uint8_t LookupSlot(uint8_t comp_idx, uint8_t tag, const void *data, const void *valid) const {
        if (comp_idx == 0xFFu && data == nullptr) return 0xFFu;
        for (uint32_t i = 0u; i < count; ++i) {
            const auto &e = entries[i];
            if (comp_idx != 0xFFu || e.comp_idx != 0xFFu) {
                if (e.comp_idx == comp_idx && e.tag == tag) return e.slot;
            } else if (e.data == data && e.valid == valid && e.tag == tag) {
                return e.slot;
            }
        }
        return 0xFFu;
    }

    void CountProg(const TinyAluProg &prog) {
        if (prog.active == 0u) return;
        for (uint16_t pc = 0u; pc < prog.num_instrs; ++pc) {
            const auto &ins = prog.instrs[pc];
            if (ins.op == TINY_COL && ins.s0 < kTinyMaxInputs) {
                FindOrAdd(prog.col_comp_idx[ins.s0], ins.s1, prog.cols[ins.s0].data,
                          prog.cols[ins.s0].valid);
            }
        }
    }

    uint8_t FinalizeSlots() {
        uint8_t next_slot = 0u;
        while (next_slot < kTinyMaxRowCacheCols) {
            int32_t best = -1;
            uint32_t best_score = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                if (entries[i].slot != 0xFFu || entries[i].refs < 2u) continue;
                const uint32_t score =
                    static_cast<uint32_t>(entries[i].refs) +
                    ((entries[i].comp_idx != 0xFFu) ? 1024u : 0u);
                if (score > best_score) {
                    best_score = score;
                    best = static_cast<int32_t>(i);
                }
            }
            if (best < 0) break;
            entries[best].slot = next_slot++;
        }
        return next_slot;
    }

    void PatchProg(TinyAluProg &prog) const {
        if (prog.active == 0u) return;
        for (uint16_t pc = 0u; pc < prog.num_instrs; ++pc) {
            auto &ins = prog.instrs[pc];
            if (ins.op == TINY_COL && ins.s0 < kTinyMaxInputs) {
                ins.s2 = LookupSlot(prog.col_comp_idx[ins.s0], ins.s1, prog.cols[ins.s0].data,
                                    prog.cols[ins.s0].valid);
            }
        }
    }
};

inline void AssignTinyRowCacheSlotsA0(TinyAluA0Plan &plan) {
    TinyRowCacheAssigner a{};
    if (plan.has_filter != 0u) a.CountProg(plan.filter_prog);
    for (uint32_t i = 0u; i < plan.num_aggs && i < kTinyMaxAggs; ++i) {
        auto &am = plan.aggs[i];
        am.row_cache_idx = 0xFFu;
        if (am.is_inline_expr != 0u) {
            a.CountProg(plan.agg_progs[i]);
        } else if (am.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            a.FindOrAdd(am.comp_idx, am.col_tag, am.data, am.valid);
        }
    }
    plan.num_shared_cols = a.FinalizeSlots();
    if (plan.num_shared_cols == 0u) return;
    if (plan.has_filter != 0u) a.PatchProg(plan.filter_prog);
    for (uint32_t i = 0u; i < plan.num_aggs && i < kTinyMaxAggs; ++i) {
        auto &am = plan.aggs[i];
        if (am.is_inline_expr != 0u) {
            a.PatchProg(plan.agg_progs[i]);
        } else if (am.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            am.row_cache_idx = a.LookupSlot(am.comp_idx, am.col_tag, am.data, am.valid);
        }
    }
}

inline void AssignTinyRowCacheSlotsA4(TinyAluA4Plan &plan) {
    TinyRowCacheAssigner a{};
    plan.key0_row_cache_idx = 0xFFu;
    plan.key1_row_cache_idx = 0xFFu;
    if (plan.has_filter != 0u) a.CountProg(plan.filter_prog);
    if (plan.has_key_expr != 0u) {
        a.CountProg(plan.key_prog);
    } else {
        a.FindOrAdd(plan.key0_comp_idx, plan.key0_tag, plan.key0_ptr.data, plan.key0_ptr.valid);
    }
    if (plan.is_pair32 != 0u) {
        if (plan.has_key1_expr != 0u) {
            a.CountProg(plan.key_prog1);
        } else {
            a.FindOrAdd(plan.key1_comp_idx, plan.key1_tag, plan.key1_ptr.data, plan.key1_ptr.valid);
        }
    }
    for (uint32_t i = 0u; i < plan.num_aggs && i < kTinyMaxAggs; ++i) {
        auto &am = plan.aggs[i];
        am.row_cache_idx = 0xFFu;
        if (am.is_inline_expr != 0u) {
            a.CountProg(plan.agg_progs[i]);
        } else if (am.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            a.FindOrAdd(am.comp_idx, am.col_tag, am.data, am.valid);
        }
    }
    plan.num_shared_cols = a.FinalizeSlots();
    if (plan.num_shared_cols == 0u) return;
    if (plan.has_filter != 0u) a.PatchProg(plan.filter_prog);
    if (plan.has_key_expr != 0u) {
        a.PatchProg(plan.key_prog);
    } else {
        plan.key0_row_cache_idx =
            a.LookupSlot(plan.key0_comp_idx, plan.key0_tag, plan.key0_ptr.data, plan.key0_ptr.valid);
    }
    if (plan.is_pair32 != 0u) {
        if (plan.has_key1_expr != 0u) {
            a.PatchProg(plan.key_prog1);
        } else {
            plan.key1_row_cache_idx =
                a.LookupSlot(plan.key1_comp_idx, plan.key1_tag, plan.key1_ptr.data, plan.key1_ptr.valid);
        }
    }
    for (uint32_t i = 0u; i < plan.num_aggs && i < kTinyMaxAggs; ++i) {
        auto &am = plan.aggs[i];
        if (am.is_inline_expr != 0u) {
            a.PatchProg(plan.agg_progs[i]);
        } else if (am.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            am.row_cache_idx = a.LookupSlot(am.comp_idx, am.col_tag, am.data, am.valid);
        }
    }
}

} // namespace tenzza::agg
