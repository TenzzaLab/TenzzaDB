// SPDX-License-Identifier: Apache-2.0
// Device-only Tiny ALU/Filter inline expression evaluator helpers (no __global__ kernels).
#pragma once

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

struct TinyBlockCompCache {
    tenzza::storage::internal::FixedCompSegDesc segs[kTinyMaxCompCols];
    uint64_t rle_single_val[kTinyMaxCompCols];
    uint32_t rle_lo[kTinyMaxCompCols];
    uint32_t rle_hi[kTinyMaxCompCols];
    uint32_t rle_prev_end[kTinyMaxCompCols];
    uint8_t uniform[kTinyMaxCompCols];
    uint8_t rle_mode[kTinyMaxCompCols]; // 0=none, 1=single_run, 2=unit_runs, 3=bracket[lo..hi]
    uint8_t has_any_rle;
    uint8_t _pad[7];
    uint64_t cached_start;
    uint64_t cached_end;
};

struct TinyEmptyCompCache {
    uint32_t unused;
};

__device__ __forceinline__ void InitTinyBlockCompCache(TinyBlockCompCache &s_cache) {
    const uint32_t tid = threadIdx.x;
    if (tid < kTinyMaxCompCols) {
        s_cache.uniform[tid] = 0u;
        s_cache.rle_mode[tid] = 0u;
        s_cache.rle_lo[tid] = 0u;
        s_cache.rle_hi[tid] = 0u;
        s_cache.rle_prev_end[tid] = 0u;
        s_cache.rle_single_val[tid] = 0ULL;
    }
    if (tid == 0u) {
        s_cache.has_any_rle = 0u;
        s_cache.cached_start = 1ULL;
        s_cache.cached_end = 0ULL;
    }
}

// Segment-boundary-cached cooperative loader + monotonic 256-row RLE tile bracket:
//  - Zero barriers inside non-RLE uniform segments.
//  - For uniform RLE segments, cooperatively brackets [rle_lo..rle_hi] (width <= 256) once per
//    256-row tile so per-row reads avoid 16-step DRAM binary searches (single-run broadcast,
//    O(1) unit-run direct indexing, or <=8-step L1-resident bracketed search).
// MUST be called uniformly by all threads in the block with identical (block_row0, block_row_last).
__device__ __forceinline__ void RefreshTinyBlockCompCache(
    const tenzza::expr::CompressedFixedColDev *comp_cols, uint32_t num_comp_cols,
    uint64_t block_row0, uint64_t block_row_last, TinyBlockCompCache &s_cache) {
    const bool seg_hit = (block_row0 >= s_cache.cached_start && block_row_last < s_cache.cached_end);
    if (seg_hit && s_cache.has_any_rle == 0u) {
        return;
    }
    __syncthreads();
    const uint32_t tid = threadIdx.x;
    if (!seg_hit) {
        if (tid < num_comp_cols && tid < kTinyMaxCompCols) {
            const auto &c = comp_cols[tid];
            s_cache.rle_lo[tid] = 0u;
            s_cache.rle_hi[tid] = 0u;
            s_cache.rle_prev_end[tid] = 0u;
            s_cache.rle_mode[tid] = 0u;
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
            const uint32_t lim = (num_comp_cols < kTinyMaxCompCols) ? num_comp_cols : kTinyMaxCompCols;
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

    if (s_cache.has_any_rle != 0u) {
        if (tid < num_comp_cols && tid < kTinyMaxCompCols && s_cache.uniform[tid] != 0u) {
            const auto &seg = s_cache.segs[tid];
            const auto &col = comp_cols[tid];
            if (seg.encoding == TENZZA_FIXED_SEG_RLE && col.d_rle_prefix != nullptr &&
                seg.entry_count > 0u && block_row0 >= seg.row_start) {
                const uint32_t nruns = seg.entry_count;
                const uint32_t *prefix = col.d_rle_prefix + seg.rle_prefix_off;
                const uint32_t lr0 = static_cast<uint32_t>(block_row0 - seg.row_start);
                const uint32_t lr1 = static_cast<uint32_t>(block_row_last - seg.row_start);
                // d_rle_prefix is an EXCLUSIVE prefix sum: prefix[k] is the start row of run k.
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
                    const uint32_t hi_end =
                        (hi + 1u < nruns) ? prefix[hi + 1u] : seg.row_count;
                    s_cache.rle_lo[tid] = lo;
                    s_cache.rle_hi[tid] = hi;
                    s_cache.rle_prev_end[tid] = lo_start;
                    s_cache.rle_mode[tid] =
                        ((hi_end - lo_start) == (hi - lo + 1u)) ? 2u : 3u;
                }
            } else {
                s_cache.rle_mode[tid] = 0u;
            }
        }
        __syncthreads();
    }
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
        const uint8_t *seg_base = col.d_payload + seg.payload_off;
        const uint32_t g = lr / tenzza::expr::kCompBpGroupSize;
        const uint32_t gi = lr - g * tenzza::expr::kCompBpGroupSize;
        const uint32_t enc = tenzza::expr::CompReadU32(seg_base + (seg.aux_off - (g + 1u) * 4u));
        const uint8_t mode = static_cast<uint8_t>(enc >> 24u);
        const uint32_t off = enc & 0x00FFFFFFu;
        const uint8_t *gptr = seg_base + off;
        if (mode == TENZZA_BP_CONSTANT) {
            raw = tenzza::expr::CompExtendRaw(tenzza::expr::CompReadRawU(gptr, w), w, sgn);
        } else if (mode == TENZZA_BP_CONSTANT_DELTA) {
            const uint64_t frame_raw = tenzza::expr::CompReadRawU(gptr, w);
            const uint64_t const_raw = tenzza::expr::CompReadRawU(gptr + w, w);
            raw = tenzza::expr::CompExtendRaw(const_raw * static_cast<uint64_t>(gi) + frame_raw, w, sgn);
        } else if (mode == TENZZA_BP_FOR) {
            const uint64_t frame_raw = tenzza::expr::CompReadRawU(gptr, w);
            uint32_t bw = static_cast<uint32_t>(tenzza::expr::CompReadRawU(gptr + w, w));
            const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
            if (bw > max_bits) bw = max_bits;
            const uint64_t u = tenzza::expr::CompExtractBpU64(seg_base + off + 2u * w, gi, bw);
            raw = tenzza::expr::CompExtendRaw(u + frame_raw, w, sgn);
        } else {
            need_fb = true;
            val_out = 0ULL;
            return false;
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

__device__ __forceinline__ void CopyTinyProgToShared(const TinyAluProg *src, TinyAluProg &dst) {
    const auto *s4 = reinterpret_cast<const uint4 *>(src);
    auto *d4 = reinterpret_cast<uint4 *>(&dst);
    constexpr uint32_t kW = static_cast<uint32_t>(sizeof(TinyAluProg) / sizeof(uint4));
    for (uint32_t i = threadIdx.x; i < kW; i += blockDim.x) d4[i] = s4[i];
}

// Register mux/demux hoisted ONCE outside opcode switch: compact, 0 external CALL, 0 STL.
template <bool kHasComp = false>
__device__ __forceinline__ tenzza::expr::inlined::InlineEvalResult64 EvalTinyAluProg(
    const TinyAluProg &sp, uint64_t row,
    const tenzza::expr::CompressedFixedColDev *comp_cols = nullptr,
    const TinyBlockCompCache *cache_opt = nullptr, bool *need_fb_out = nullptr) {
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
            rv = TinyLoadColOrComp<kHasComp>(sp.cols[s0].data, sp.cols[s0].valid, s1,
                                             sp.col_comp_idx[s0], comp_cols, cache_opt, row, res,
                                             local_fb);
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
                const double d = (ins.aux == 0u) ? static_cast<double>(static_cast<int64_t>(a))
                                 : ((ins.aux == 2u) ? static_cast<double>(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(a)))
                                    : ((ins.aux == 3u) ? tenzza::runtime::semantics::BitsToDouble(a) : static_cast<double>(a)));
                res = tenzza::runtime::semantics::DoubleToBits(d); rv = true;
            } break;
        case TINY_CAST_INT_CHK:
            if (va) {
                bool ok = true;
                if (ins.aux >= 16u) {
                    const uint8_t ddt = static_cast<uint8_t>(ins.aux - 16u);
                    const double dv = tenzza::runtime::semantics::BitsToDouble(a);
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

} // namespace tenzza::agg
