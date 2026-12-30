// SPDX-License-Identifier: Apache-2.0
// Direct in-register compressed TENZZA_COL_FIXED_COMP reader for E3/TinyAlu VM kernels.
// Reads CONST_VAL, CONST_ALL_NULL, UNCOMPRESSED, RLE, and BITPACKING (CONSTANT,
// CONSTANT_DELTA, FOR, DELTA_FOR) segments directly on-device without forcing
// EnsureFixedCompFlat unpacks. Cleanly signals fallback only on unknown encodings.
// Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "expr/expr_bytecode_vm.hpp"
#include "storage/column_store_internal.hpp"

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace tenzza::expr {

constexpr uint32_t kCompFixedMaxInputs = 8u;
constexpr uint32_t kCompFixedMaxDeltaForSlots = 2u;
constexpr uint32_t kCompBpGroupSize = 2048u;
constexpr uint32_t kCompBpWordsCap = 1024u;

struct CompressedFixedColDev {
    uint8_t is_compressed = 0u;
    uint8_t dtype = TENZZA_DTYPE_I64;
    uint8_t has_nulls = 0u;
    uint8_t fixed_width = 0u;
    uint8_t valid_is_u8 = 0u;
    uint8_t src_width = 0u;
    uint8_t is_signed = 0u;
    uint8_t has_delta_for = 0u;
    uint32_t num_segs = 0u;
    uint32_t _pad2 = 0u;
    // Flat view fields (when is_compressed == 0)
    const void *data = nullptr;
    const uint64_t *valid_bits = nullptr;
    const uint8_t *valid_u8 = nullptr;
    // Direct TENZZA_COL_FIXED_COMP fields (when is_compressed == 1)
    const tenzza::storage::internal::FixedCompSegDesc *d_segs = nullptr;
    const uint8_t *d_payload = nullptr;
    const uint64_t *d_comp_valid = nullptr;
    const uint32_t *d_rle_prefix = nullptr;
};

// Trivial aggregate mirror of FixedCompSegDesc (no default member initializers) so
// __shared__ BlockFixedSegCache is trivially default-constructible with zero #20054-D warnings.
struct TrivialFixedCompSegDesc {
    uint64_t row_start;
    uint32_t row_count;
    int32_t encoding;
    uint8_t src_width;
    uint8_t is_signed;
    uint8_t seg_has_null;
    uint8_t valid_kind;
    int64_t const_val;
    int64_t min_val;
    int64_t max_val;
    uint64_t payload_off;
    uint32_t payload_bytes;
    uint32_t aux_off;
    uint32_t entry_count;
    uint32_t rle_prefix_off;
    uint64_t valid_off;
    uint32_t valid_bytes;
    uint32_t has_minmax;
};

static_assert(sizeof(TrivialFixedCompSegDesc) ==
                  sizeof(tenzza::storage::internal::FixedCompSegDesc),
              "TrivialFixedCompSegDesc size must match FixedCompSegDesc");
static_assert(alignof(TrivialFixedCompSegDesc) ==
                  alignof(tenzza::storage::internal::FixedCompSegDesc),
              "TrivialFixedCompSegDesc alignment must match FixedCompSegDesc");
static_assert(std::is_trivially_default_constructible_v<TrivialFixedCompSegDesc>,
              "TrivialFixedCompSegDesc must be trivially default-constructible");

__device__ __forceinline__ TrivialFixedCompSegDesc
PackFixedCompSegDesc(const tenzza::storage::internal::FixedCompSegDesc &s) {
    TrivialFixedCompSegDesc d;
    d.row_start = s.row_start;
    d.row_count = s.row_count;
    d.encoding = s.encoding;
    d.src_width = s.src_width;
    d.is_signed = s.is_signed;
    d.seg_has_null = s.seg_has_null;
    d.valid_kind = s.valid_kind;
    d.const_val = s.const_val;
    d.min_val = s.min_val;
    d.max_val = s.max_val;
    d.payload_off = s.payload_off;
    d.payload_bytes = s.payload_bytes;
    d.aux_off = s.aux_off;
    d.entry_count = s.entry_count;
    d.rle_prefix_off = s.rle_prefix_off;
    d.valid_off = s.valid_off;
    d.valid_bytes = s.valid_bytes;
    d.has_minmax = s.has_minmax;
    return d;
}

__device__ __forceinline__ tenzza::storage::internal::FixedCompSegDesc
UnpackFixedCompSegDesc(const TrivialFixedCompSegDesc &s) {
    tenzza::storage::internal::FixedCompSegDesc d;
    d.row_start = s.row_start;
    d.row_count = s.row_count;
    d.encoding = s.encoding;
    d.src_width = s.src_width;
    d.is_signed = s.is_signed;
    d.seg_has_null = s.seg_has_null;
    d.valid_kind = s.valid_kind;
    d.const_val = s.const_val;
    d.min_val = s.min_val;
    d.max_val = s.max_val;
    d.payload_off = s.payload_off;
    d.payload_bytes = s.payload_bytes;
    d.aux_off = s.aux_off;
    d.entry_count = s.entry_count;
    d.rle_prefix_off = s.rle_prefix_off;
    d.valid_off = s.valid_off;
    d.valid_bytes = s.valid_bytes;
    d.has_minmax = s.has_minmax;
    return d;
}

struct BlockFixedSegCache {
    TrivialFixedCompSegDesc segs[kCompFixedMaxInputs];
    uint64_t rle_single_val[kCompFixedMaxInputs];
    uint32_t rle_lo[kCompFixedMaxInputs];
    uint32_t rle_hi[kCompFixedMaxInputs];
    uint32_t rle_prev_end[kCompFixedMaxInputs];
    uint8_t uniform[kCompFixedMaxInputs];
    uint8_t rle_mode[kCompFixedMaxInputs]; // 0=none, 1=single_run, 2=unit_runs, 3=bracket[lo..hi]
    uint8_t dfor_cand[kCompFixedMaxInputs];
    uint8_t dfor_slot[kCompFixedMaxInputs];
    uint8_t dfor_cand_bw[kCompFixedMaxInputs];
    uint8_t dfor_cand_num_subs[kCompFixedMaxInputs];
    uint8_t has_any_rle;
    uint8_t has_any_dfor;
    uint8_t has_any_bp;
    uint8_t _pad[5];
    uint32_t dfor_cand_group[kCompFixedMaxInputs];
    uint32_t dfor_cand_packed_off[kCompFixedMaxInputs];
    uint32_t dfor_group[kCompFixedMaxDeltaForSlots];
    uint64_t cached_start;
    uint64_t cached_end;
    uint64_t rle_valid_end;
    uint64_t dfor_valid_end;
    uint64_t dfor_sub_prefix[kCompFixedMaxDeltaForSlots][64u];
    uint64_t bp_frame[kCompFixedMaxInputs];
    uint64_t bp_param[kCompFixedMaxInputs];
    uint32_t bp_grp[kCompFixedMaxInputs];
    uint32_t bp_off[kCompFixedMaxInputs];
    uint16_t bp_word_off[kCompFixedMaxInputs];
    uint8_t bp_sub0[kCompFixedMaxInputs];
    uint8_t bp_bw[kCompFixedMaxInputs];
    uint8_t bp_mode[kCompFixedMaxInputs]; // 0=none, 2=CONST, 3=CONST_DELTA, 5=FOR_SMEM, 6=FOR_META
    uint64_t bp_row0;
    uint64_t bp_row1;
    uint64_t bp_valid_start;
    uint64_t bp_valid_end;
    uint32_t bp_words[kCompBpWordsCap];
};

static_assert(std::is_trivially_default_constructible_v<BlockFixedSegCache>,
              "BlockFixedSegCache must be trivially default-constructible for __shared__");

__device__ __forceinline__ void InitBlockFixedSegCache(BlockFixedSegCache &s_cache) {
    const uint32_t tid = threadIdx.x;
    if (tid < kCompFixedMaxInputs) {
        s_cache.uniform[tid] = 0u;
        s_cache.rle_mode[tid] = 0u;
        s_cache.rle_lo[tid] = 0u;
        s_cache.rle_hi[tid] = 0u;
        s_cache.rle_prev_end[tid] = 0u;
        s_cache.rle_single_val[tid] = 0ULL;
        s_cache.dfor_cand[tid] = 0u;
        s_cache.dfor_slot[tid] = 0xFFu;
        s_cache.bp_mode[tid] = 0u;
        s_cache.bp_grp[tid] = 0u;
        s_cache.bp_off[tid] = 0u;
        s_cache.bp_word_off[tid] = 0u;
        s_cache.bp_sub0[tid] = 0u;
        s_cache.bp_bw[tid] = 0u;
        s_cache.bp_frame[tid] = 0ULL;
        s_cache.bp_param[tid] = 0ULL;
    }
    if (tid == 0u) {
        s_cache.has_any_rle = 0u;
        s_cache.has_any_dfor = 0u;
        s_cache.has_any_bp = 0u;
        s_cache.cached_start = 1ULL;
        s_cache.cached_end = 0ULL;
        s_cache.rle_valid_end = 0ULL;
        s_cache.dfor_valid_end = 0ULL;
        s_cache.bp_row0 = 1ULL;
        s_cache.bp_row1 = 0ULL;
        s_cache.bp_valid_start = 1ULL;
        s_cache.bp_valid_end = 0ULL;
    }
    __syncthreads();
}

__device__ __forceinline__ uint16_t CompReadU16(const uint8_t *p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        return *reinterpret_cast<const uint16_t *>(p);
    }
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

__device__ __forceinline__ uint32_t CompReadU32(const uint8_t *p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return *reinterpret_cast<const uint32_t *>(p);
    }
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

__device__ __forceinline__ uint64_t CompReadU64(const uint8_t *p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        return *reinterpret_cast<const uint64_t *>(p);
    }
    return static_cast<uint64_t>(CompReadU32(p)) |
           (static_cast<uint64_t>(CompReadU32(p + 4u)) << 32u);
}

__device__ __forceinline__ uint64_t CompReadRawU(const uint8_t *p, uint8_t w) {
    if (w == 1u) return static_cast<uint64_t>(p[0]);
    if (w == 2u) return static_cast<uint64_t>(CompReadU16(p));
    if (w == 4u) return static_cast<uint64_t>(CompReadU32(p));
    return CompReadU64(p);
}

__device__ __forceinline__ uint64_t CompExtendRaw(uint64_t raw, uint8_t w, uint8_t is_signed) {
    if (w == 1u) {
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(raw)))
                         : (raw & 0xFFULL);
    }
    if (w == 2u) {
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(raw)))
                         : (raw & 0xFFFFULL);
    }
    if (w == 4u) {
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(raw)))
                         : (raw & 0xFFFFFFFFULL);
    }
    return raw;
}

__device__ __forceinline__ bool CompSegRowValid(
    const tenzza::storage::internal::FixedCompSegDesc &seg,
    const uint64_t *__restrict__ d_comp_valid, uint32_t local_row) {
    if (seg.valid_kind == TENZZA_VALID_ALL_VALID) return true;
    if (seg.valid_kind == TENZZA_VALID_ALL_NULL) return false;
    if (!d_comp_valid) return true;
    const uint64_t *words = d_comp_valid + (seg.valid_off >> 3u);
    return ((words[local_row >> 6u] >> (local_row & 63u)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ uint32_t CompFindSegForRow(
    const tenzza::storage::internal::FixedCompSegDesc *__restrict__ d_segs, uint32_t num_segs,
    uint64_t row) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_segs[mid].row_start <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ uint32_t CompFindRleRun(const uint32_t *__restrict__ prefix,
                                                   uint32_t entry_count, uint32_t local_row) {
    uint32_t lo = 1u;
    uint32_t hi = entry_count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (prefix[mid] <= local_row) lo = mid + 1u;
        else hi = mid;
    }
    return (lo > 0u) ? (lo - 1u) : 0u;
}

__device__ __forceinline__ uint64_t CompExtractBpSubU64(const uint8_t *__restrict__ sb_ptr,
                                                        uint32_t lane, uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint32_t bit_pos = lane * bw;
    const uint32_t widx = bit_pos >> 5u;
    const uint32_t shift = bit_pos & 31u;
    uint64_t val = static_cast<uint64_t>(CompReadU32(sb_ptr + widx * 4u)) >> shift;
    if (shift + bw > 32u) {
        val |= static_cast<uint64_t>(CompReadU32(sb_ptr + (widx + 1u) * 4u)) << (32u - shift);
    }
    if (shift + bw > 64u) {
        val |= static_cast<uint64_t>(CompReadU32(sb_ptr + (widx + 2u) * 4u)) << (64u - shift);
    }
    if (bw < 64u) val &= (1ULL << bw) - 1ULL;
    return val;
}

__device__ __forceinline__ uint64_t CompExtractBpU64(const uint8_t *__restrict__ packed,
                                                     uint32_t gi, uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint32_t sub = gi >> 5u;
    const uint32_t lane = gi & 31u;
    const uint8_t *sb_ptr = packed + static_cast<size_t>(sub) * 4u * bw;
    return CompExtractBpSubU64(sb_ptr, lane, bw);
}

__device__ __forceinline__ uint64_t CompExtractBpSmemU64(const uint32_t *__restrict__ pk,
                                                         uint32_t sub_off, uint32_t lane,
                                                         uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint32_t bit_pos = lane * bw;
    const uint32_t widx = sub_off + (bit_pos >> 5u);
    const uint32_t shift = bit_pos & 31u;
    uint64_t val = static_cast<uint64_t>(pk[widx]) >> shift;
    if (shift + bw > 32u) {
        val |= static_cast<uint64_t>(pk[widx + 1u]) << (32u - shift);
    }
    if (shift + bw > 64u) {
        val |= static_cast<uint64_t>(pk[widx + 2u]) << (64u - shift);
    }
    if (bw < 64u) val &= (1ULL << bw) - 1ULL;
    return val;
}

__device__ __forceinline__ void LoadBlockFixedSegCache(const CompressedFixedColDev *cols,
                                                       uint32_t num_cols, uint64_t block_row0,
                                                       uint64_t block_row_last,
                                                       BlockFixedSegCache &s_cache,
                                                       bool allow_reuse = false) {
    const bool seg_hit =
        allow_reuse && (block_row0 >= s_cache.cached_start && block_row_last < s_cache.cached_end);
    const bool rle_ok =
        (s_cache.has_any_rle == 0u || block_row_last < s_cache.rle_valid_end);
    const bool bp_ok =
        (s_cache.has_any_bp == 0u ||
         (block_row0 >= s_cache.bp_valid_start && block_row_last < s_cache.bp_valid_end));
    const bool dfor_ok =
        (s_cache.has_any_dfor == 0u || block_row_last < s_cache.dfor_valid_end);
    if (seg_hit && rle_ok && bp_ok && dfor_ok) {
        return;
    }
    __syncthreads();

    const uint32_t tid = threadIdx.x;
    const uint32_t lim = (num_cols < kCompFixedMaxInputs) ? num_cols : kCompFixedMaxInputs;

    if (!seg_hit) {
        if (tid < kCompFixedMaxInputs) {
            s_cache.uniform[tid] = 0u;
            s_cache.rle_mode[tid] = 0u;
            s_cache.rle_lo[tid] = 0u;
            s_cache.rle_hi[tid] = 0u;
            s_cache.rle_prev_end[tid] = 0u;
            s_cache.rle_single_val[tid] = 0ULL;
            s_cache.dfor_cand[tid] = 0u;
            s_cache.dfor_slot[tid] = 0xFFu;
            if (tid < num_cols) {
                const CompressedFixedColDev &c = cols[tid];
                if (c.is_compressed != 0u && c.num_segs > 0u) {
                    const uint32_t si = CompFindSegForRow(c.d_segs, c.num_segs, block_row0);
                    const auto seg = c.d_segs[si];
                    if (block_row0 >= seg.row_start &&
                        block_row_last < seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                        s_cache.segs[tid] = PackFixedCompSegDesc(seg);
                        s_cache.uniform[tid] = 1u;
                        if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL &&
                            seg.valid_kind == TENZZA_VALID_ALL_VALID) {
                            uint64_t raw = static_cast<uint64_t>(seg.const_val);
                            if (c.dtype == TENZZA_DTYPE_BOOL) raw = (raw != 0ULL) ? 1ULL : 0ULL;
                            s_cache.rle_single_val[tid] = raw;
                            s_cache.rle_mode[tid] = 4u;
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint64_t lo = 0ULL;
            uint64_t hi = ~0ULL;
            bool all_u = true;
            bool any_rle = false;
            bool any_bp = false;
            bool any_dfor = false;
            for (uint32_t c = 0u; c < lim; ++c) {
                if (cols[c].is_compressed == 0u) continue;
                if (s_cache.uniform[c] == 0u) {
                    all_u = false;
                    continue;
                }
                const auto &sg = s_cache.segs[c];
                if (sg.encoding == TENZZA_FIXED_SEG_RLE && cols[c].d_rle_prefix != nullptr &&
                    sg.entry_count > 0u) {
                    any_rle = true;
                } else if (sg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
                    any_bp = true;
                    if (cols[c].has_delta_for != 0u) any_dfor = true;
                }
                const uint64_t rs = sg.row_start;
                const uint64_t re = rs + static_cast<uint64_t>(sg.row_count);
                if (rs > lo) lo = rs;
                if (re < hi) hi = re;
            }
            s_cache.has_any_rle = any_rle ? 1u : 0u;
            s_cache.has_any_bp = any_bp ? 1u : 0u;
            s_cache.has_any_dfor = any_dfor ? 1u : 0u;
            s_cache.rle_valid_end = 0ULL;
            s_cache.bp_valid_start = 1ULL;
            s_cache.bp_valid_end = 0ULL;
            s_cache.dfor_valid_end = 0ULL;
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
            const auto &col = cols[tid];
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
                    lo = CompFindRleRun(prefix, nruns, lr0);
                }

                if (lo + 1u >= nruns || prefix[lo + 1u] > lr1) {
                    const uint8_t *vals = col.d_payload + seg.payload_off + 8u;
                    uint64_t raw = CompExtendRaw(
                        CompReadRawU(vals + static_cast<size_t>(lo) * seg.src_width, seg.src_width),
                        seg.src_width, seg.is_signed);
                    if (col.dtype == TENZZA_DTYPE_BOOL) raw = (raw != 0ULL) ? 1ULL : 0ULL;
                    s_cache.rle_lo[tid] = lo;
                    s_cache.rle_hi[tid] = lo;
                    s_cache.rle_prev_end[tid] = (lo + 1u < nruns) ? prefix[lo + 1u] : seg.row_count;
                    s_cache.rle_single_val[tid] = raw;
                    s_cache.rle_mode[tid] =
                        (seg.valid_kind == TENZZA_VALID_ALL_VALID) ? 4u : 1u;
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
            } else if (seg.encoding != TENZZA_FIXED_SEG_CONST_VAL ||
                       seg.valid_kind != TENZZA_VALID_ALL_VALID) {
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
                if (s_cache.rle_mode[c] != 1u && s_cache.rle_mode[c] != 4u) {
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

    if (s_cache.has_any_bp != 0u &&
        (!seg_hit || block_row0 < s_cache.bp_valid_start || block_row_last >= s_cache.bp_valid_end)) {
        if (tid < kCompFixedMaxInputs) s_cache.bp_mode[tid] = 0u;
        __syncthreads();
        uint32_t bp_used = 0u;
        uint64_t bp_end = ~0ULL;
        for (uint32_t c = 0u; c < lim; ++c) {
            if (s_cache.uniform[c] == 0u ||
                s_cache.segs[c].encoding != TENZZA_FIXED_SEG_BITPACKING) {
                continue;
            }
            const auto &seg = s_cache.segs[c];
            const uint32_t lr0 = static_cast<uint32_t>(block_row0 - seg.row_start);
            const uint32_t lr1 = static_cast<uint32_t>(block_row_last - seg.row_start);
            const uint32_t g0 = lr0 / kCompBpGroupSize;
            const uint32_t g1 = lr1 / kCompBpGroupSize;
            if (g0 != g1) {
                bp_end = 0ULL;
                continue;
            }
            const uint8_t *seg_base = cols[c].d_payload + seg.payload_off;
            const uint32_t enc = CompReadU32(seg_base + seg.aux_off - (g0 + 1u) * 4u);
            const uint8_t m0 = static_cast<uint8_t>(enc >> 24u);
            const uint32_t o0 = enc & 0x00FFFFFFu;
            const uint8_t w = seg.src_width;
            const uint8_t sgn = seg.is_signed;
            const uint64_t ge_loc = static_cast<uint64_t>(g0 + 1u) * kCompBpGroupSize;
            const uint64_t ge =
                seg.row_start +
                ((ge_loc < static_cast<uint64_t>(seg.row_count))
                     ? ge_loc
                     : static_cast<uint64_t>(seg.row_count));
            if (m0 == TENZZA_BP_CONSTANT) {
                if (tid == 0u) {
                    s_cache.bp_mode[c] = 2u;
                    s_cache.bp_grp[c] = g0;
                    s_cache.bp_frame[c] = CompExtendRaw(CompReadRawU(seg_base + o0, w), w, sgn);
                }
                if (ge < bp_end) bp_end = ge;
            } else if (m0 == TENZZA_BP_CONSTANT_DELTA) {
                if (tid == 0u) {
                    s_cache.bp_mode[c] = 3u;
                    s_cache.bp_grp[c] = g0;
                    s_cache.bp_frame[c] = CompReadRawU(seg_base + o0, w);
                    s_cache.bp_param[c] = CompReadRawU(seg_base + o0 + w, w);
                }
                if (ge < bp_end) bp_end = ge;
            } else if (m0 == TENZZA_BP_FOR) {
                uint32_t bw = static_cast<uint32_t>(CompReadRawU(seg_base + o0 + w, w));
                const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
                if (bw > max_bits) bw = max_bits;
                if (bw == 0u) {
                    if (tid == 0u) {
                        s_cache.bp_mode[c] = 2u;
                        s_cache.bp_grp[c] = g0;
                        s_cache.bp_frame[c] = CompExtendRaw(CompReadRawU(seg_base + o0, w), w, sgn);
                    }
                    if (ge < bp_end) bp_end = ge;
                } else {
                    const uint32_t gi0 = lr0 - g0 * kCompBpGroupSize;
                    const uint32_t gi1 = lr1 - g0 * kCompBpGroupSize;
                    const uint32_t sub0 = gi0 >> 5u;
                    const uint32_t sub1 = gi1 >> 5u;
                    const uint32_t nsubs = sub1 - sub0 + 1u;
                    const uint32_t nwords = nsubs * bw;
                    const uint64_t pk_off = static_cast<uint64_t>(o0 + 2u * static_cast<uint32_t>(w)) +
                                            static_cast<uint64_t>(sub0) * 4ULL * static_cast<uint64_t>(bw);
                    if (bp_used + nwords <= kCompBpWordsCap &&
                        pk_off + static_cast<uint64_t>(nwords) * 4ULL <=
                            static_cast<uint64_t>(seg.payload_bytes)) {
                        const uint8_t *src_p = seg_base + pk_off;
                        if ((reinterpret_cast<uintptr_t>(src_p) & 3u) == 0u) {
                            const auto *src32 = reinterpret_cast<const uint32_t *>(src_p);
                            for (uint32_t i = tid; i < nwords; i += blockDim.x) {
                                s_cache.bp_words[bp_used + i] = src32[i];
                            }
                        } else {
                            auto *dst8 = reinterpret_cast<uint8_t *>(&s_cache.bp_words[bp_used]);
                            const uint32_t nbytes = nwords * 4u;
                            for (uint32_t i = tid; i < nbytes; i += blockDim.x) {
                                dst8[i] = src_p[i];
                            }
                        }
                        if (tid == 0u) {
                            s_cache.bp_mode[c] = 5u;
                            s_cache.bp_grp[c] = g0;
                            s_cache.bp_bw[c] = static_cast<uint8_t>(bw);
                            s_cache.bp_sub0[c] = static_cast<uint8_t>(sub0);
                            s_cache.bp_word_off[c] = static_cast<uint16_t>(bp_used);
                            s_cache.bp_frame[c] = CompReadRawU(seg_base + o0, w);
                        }
                        bp_used += nwords;
                        const uint64_t te = block_row_last + 1ULL;
                        if (te < bp_end) bp_end = te;
                    } else {
                        if (tid == 0u) {
                            s_cache.bp_mode[c] = 6u;
                            s_cache.bp_grp[c] = g0;
                            s_cache.bp_bw[c] = static_cast<uint8_t>(bw);
                            s_cache.bp_off[c] = o0 + 2u * static_cast<uint32_t>(w);
                            s_cache.bp_frame[c] = CompReadRawU(seg_base + o0, w);
                        }
                        if (ge < bp_end) bp_end = ge;
                    }
                }
            } else {
                if (ge < bp_end) bp_end = ge;
            }
        }
        if (tid == 0u) {
            s_cache.bp_row0 = block_row0;
            s_cache.bp_row1 = block_row_last;
            s_cache.bp_valid_start = block_row0;
            s_cache.bp_valid_end = bp_end;
        }
        __syncthreads();
    }

    if (s_cache.has_any_dfor == 0u || (seg_hit && block_row_last < s_cache.dfor_valid_end)) {
        return;
    }

    if (tid < lim) {
        s_cache.dfor_cand[tid] = 0u;
        s_cache.dfor_slot[tid] = 0xFFu;
        if (s_cache.uniform[tid] != 0u &&
            s_cache.segs[tid].encoding == TENZZA_FIXED_SEG_BITPACKING) {
            const auto &seg = s_cache.segs[tid];
            const uint32_t lr0 = static_cast<uint32_t>(block_row0 - seg.row_start);
            const uint32_t lr1 = static_cast<uint32_t>(block_row_last - seg.row_start);
            const uint32_t g0 = lr0 / kCompBpGroupSize;
            const uint32_t g1 = lr1 / kCompBpGroupSize;
            if (g0 == g1) {
                const uint8_t *seg_base = cols[tid].d_payload + seg.payload_off;
                const uint32_t enc = CompReadU32(seg_base + seg.aux_off - (g0 + 1u) * 4u);
                if (static_cast<uint8_t>(enc >> 24u) == TENZZA_BP_DELTA_FOR) {
                    const uint32_t off = enc & 0x00FFFFFFu;
                    const uint8_t w = seg.src_width;
                    uint32_t bw = static_cast<uint32_t>(CompReadRawU(seg_base + off + w, w));
                    const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
                    if (bw > max_bits) bw = max_bits;
                    if (bw > 0u) {
                        const uint32_t grp_rem = seg.row_count - g0 * kCompBpGroupSize;
                        const uint32_t grp_len =
                            (grp_rem < kCompBpGroupSize) ? grp_rem : kCompBpGroupSize;
                        const uint32_t gi_end =
                            allow_reuse ? (grp_len - 1u) : (lr1 - g0 * kCompBpGroupSize);
                        s_cache.dfor_cand[tid] = 1u;
                        s_cache.dfor_cand_group[tid] = g0;
                        s_cache.dfor_cand_bw[tid] = static_cast<uint8_t>(bw);
                        s_cache.dfor_cand_packed_off[tid] = off + 3u * w;
                        s_cache.dfor_cand_num_subs[tid] =
                            static_cast<uint8_t>((gi_end >> 5u) + 1u);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t dve = ~0ULL;
        for (uint32_t c = 0u; c < lim; ++c) {
            if (s_cache.uniform[c] == 0u ||
                s_cache.segs[c].encoding != TENZZA_FIXED_SEG_BITPACKING) {
                continue;
            }
            const auto &seg = s_cache.segs[c];
            const uint32_t lr0 = static_cast<uint32_t>(block_row0 - seg.row_start);
            const uint32_t lr1 = static_cast<uint32_t>(block_row_last - seg.row_start);
            const uint32_t g0 = lr0 / kCompBpGroupSize;
            const uint32_t g1 = lr1 / kCompBpGroupSize;
            if (g0 != g1) {
                dve = 0ULL;
                break;
            }
            const uint64_t g_end_local = static_cast<uint64_t>(g0 + 1u) * kCompBpGroupSize;
            const uint64_t g_end =
                seg.row_start +
                ((g_end_local < static_cast<uint64_t>(seg.row_count))
                     ? g_end_local
                     : static_cast<uint64_t>(seg.row_count));
            if (g_end < dve) dve = g_end;
        }
        s_cache.dfor_valid_end = dve;
    }

    uint8_t cand_cols[kCompFixedMaxDeltaForSlots];
    uint32_t num_dfor = 0u;
    for (uint32_t c_idx = 0u; c_idx < lim; ++c_idx) {
        if (s_cache.dfor_cand[c_idx] != 0u && num_dfor < kCompFixedMaxDeltaForSlots) {
            cand_cols[num_dfor++] = static_cast<uint8_t>(c_idx);
        }
    }
    if (num_dfor == 0u) {
        __syncthreads();
        return;
    }

    for (uint32_t slot = 0u; slot < num_dfor; ++slot) {
        const uint32_t c_idx = static_cast<uint32_t>(cand_cols[slot]);
        const uint32_t num_subs = static_cast<uint32_t>(s_cache.dfor_cand_num_subs[c_idx]);
        const uint32_t bw = static_cast<uint32_t>(s_cache.dfor_cand_bw[c_idx]);
        const uint8_t *packed = cols[c_idx].d_payload + s_cache.segs[c_idx].payload_off +
                                s_cache.dfor_cand_packed_off[c_idx];

        if (tid == 0u) {
            s_cache.dfor_slot[c_idx] = static_cast<uint8_t>(slot);
            s_cache.dfor_group[slot] = s_cache.dfor_cand_group[c_idx];
            s_cache.dfor_sub_prefix[slot][0] = 0ULL;
        }
        if (tid + 1u < num_subs) {
            const uint8_t *sb_ptr = packed + static_cast<size_t>(tid) * 4u * bw;
            uint64_t sb_sum = 0ULL;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                sb_sum += CompExtractBpSubU64(sb_ptr, lane, bw);
            }
            s_cache.dfor_sub_prefix[slot][tid + 1u] = sb_sum;
        }
        __syncthreads();
        for (uint32_t off = 1u; off < num_subs; off <<= 1u) {
            const uint64_t add = (tid < num_subs && tid >= off)
                                     ? s_cache.dfor_sub_prefix[slot][tid - off]
                                     : 0ULL;
            __syncthreads();
            if (tid < num_subs) {
                s_cache.dfor_sub_prefix[slot][tid] += add;
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void LoadCompressedFixedScalar64Dev(
    const CompressedFixedColDev &col, uint32_t col_idx, uint64_t row,
    const BlockFixedSegCache *cache_opt, uint64_t &val_out, bool &valid_out,
    bool &need_fallback_out) {
    if (cache_opt != nullptr && col_idx < kCompFixedMaxInputs &&
        cache_opt->rle_mode[col_idx] == 4u) {
        val_out = cache_opt->rle_single_val[col_idx];
        valid_out = true;
        return;
    }
    if (col.is_compressed == 0u) {
        ExprDeviceCol flat{};
        flat.dtype = col.dtype;
        flat.has_nulls = col.has_nulls;
        flat.fixed_width = col.fixed_width;
        flat.valid_is_u8 = col.valid_is_u8;
        flat.data = col.data;
        flat.valid_bits = col.valid_bits;
        flat.valid_u8 = col.valid_u8;
        LoadScalar64FromCol(flat, row, val_out, valid_out);
        return;
    }

    tenzza::storage::internal::FixedCompSegDesc seg{};
    if (cache_opt != nullptr && col_idx < kCompFixedMaxInputs &&
        cache_opt->uniform[col_idx] != 0u) {
        seg = UnpackFixedCompSegDesc(cache_opt->segs[col_idx]);
    } else {
        const uint32_t si = CompFindSegForRow(col.d_segs, col.num_segs, row);
        seg = col.d_segs[si];
    }

    if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
        seg.valid_kind == TENZZA_VALID_ALL_NULL) {
        valid_out = false;
        val_out = 0ULL;
        return;
    }
    const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
    if (!CompSegRowValid(seg, col.d_comp_valid, lr)) {
        valid_out = false;
        val_out = 0ULL;
        return;
    }

    uint64_t raw = 0ULL;
    const uint8_t w = seg.src_width;
    const uint8_t sgn = seg.is_signed;

    if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
        raw = static_cast<uint64_t>(seg.const_val);
    } else if (seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
        const uint8_t *base = col.d_payload + seg.payload_off;
        raw = CompExtendRaw(CompReadRawU(base + static_cast<size_t>(lr) * w, w), w, sgn);
    } else if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
        const uint8_t rm =
            (cache_opt != nullptr && col_idx < kCompFixedMaxInputs &&
             cache_opt->uniform[col_idx] != 0u)
                ? cache_opt->rle_mode[col_idx]
                : 0u;
        if (rm == 1u) {
            val_out = cache_opt->rle_single_val[col_idx];
            valid_out = true;
            return;
        }
        const uint32_t *prefix = col.d_rle_prefix + seg.rle_prefix_off;
        const uint8_t *vals = col.d_payload + seg.payload_off + 8u;
        uint32_t rk = 0u;
        if (rm == 2u) {
            rk = cache_opt->rle_lo[col_idx] + (lr - cache_opt->rle_prev_end[col_idx]);
        } else if (rm == 3u) {
            uint32_t l = cache_opt->rle_lo[col_idx] + 1u;
            uint32_t r = cache_opt->rle_hi[col_idx] + 1u;
            while (l < r) {
                const uint32_t m = l + ((r - l) >> 1u);
                if (prefix[m] <= lr) l = m + 1u;
                else r = m;
            }
            rk = l - 1u;
        } else {
            rk = CompFindRleRun(prefix, seg.entry_count, lr);
        }
        raw = CompExtendRaw(CompReadRawU(vals + static_cast<size_t>(rk) * w, w), w, sgn);
    } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
        bool bp_hit = false;
        if (cache_opt != nullptr && col_idx < kCompFixedMaxInputs &&
            cache_opt->uniform[col_idx] != 0u) {
            const uint8_t bm = cache_opt->bp_mode[col_idx];
            if (bm == 5u && row >= cache_opt->bp_row0 && row <= cache_opt->bp_row1) {
                const uint32_t gi = lr - cache_opt->bp_grp[col_idx] * kCompBpGroupSize;
                const uint32_t bw = static_cast<uint32_t>(cache_opt->bp_bw[col_idx]);
                const uint32_t sub_off =
                    static_cast<uint32_t>(cache_opt->bp_word_off[col_idx]) +
                    ((gi >> 5u) - static_cast<uint32_t>(cache_opt->bp_sub0[col_idx])) * bw;
                const uint64_t u = CompExtractBpSmemU64(cache_opt->bp_words, sub_off, gi & 31u, bw);
                raw = CompExtendRaw(u + cache_opt->bp_frame[col_idx], w, sgn);
                bp_hit = true;
            } else if (bm != 0u) {
                const uint32_t gbase = cache_opt->bp_grp[col_idx] * kCompBpGroupSize;
                if (lr >= gbase && (lr - gbase) < kCompBpGroupSize) {
                    const uint32_t gi = lr - gbase;
                    if (bm == 2u) {
                        raw = cache_opt->bp_frame[col_idx];
                        bp_hit = true;
                    } else if (bm == 3u) {
                        raw = CompExtendRaw(cache_opt->bp_param[col_idx] * static_cast<uint64_t>(gi) +
                                                cache_opt->bp_frame[col_idx],
                                            w, sgn);
                        bp_hit = true;
                    } else if (bm == 6u) {
                        const uint8_t *pk =
                            col.d_payload + seg.payload_off + cache_opt->bp_off[col_idx];
                        const uint64_t u = CompExtractBpU64(
                            pk, gi, static_cast<uint32_t>(cache_opt->bp_bw[col_idx]));
                        raw = CompExtendRaw(u + cache_opt->bp_frame[col_idx], w, sgn);
                        bp_hit = true;
                    }
                }
            }
        }
        if (!bp_hit) {
        const uint8_t *seg_base = col.d_payload + seg.payload_off;
        const uint32_t g = lr / kCompBpGroupSize;
        const uint32_t gi = lr - g * kCompBpGroupSize;
        const uint32_t meta_pos = seg.aux_off - (g + 1u) * 4u;
        const uint32_t enc = CompReadU32(seg_base + meta_pos);
        const uint8_t mode = static_cast<uint8_t>(enc >> 24u);
        const uint32_t off = enc & 0x00FFFFFFu;
        const uint8_t *gptr = seg_base + off;
        if (mode == TENZZA_BP_CONSTANT) {
            raw = CompExtendRaw(CompReadRawU(gptr, w), w, sgn);
        } else if (mode == TENZZA_BP_CONSTANT_DELTA) {
            const uint64_t frame_raw = CompReadRawU(gptr, w);
            const uint64_t const_raw = CompReadRawU(gptr + w, w);
            raw = CompExtendRaw(const_raw * static_cast<uint64_t>(gi) + frame_raw, w, sgn);
        } else if (mode == TENZZA_BP_FOR) {
            const uint64_t frame_raw = CompReadRawU(gptr, w);
            uint32_t bw = static_cast<uint32_t>(CompReadRawU(gptr + w, w));
            const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
            if (bw > max_bits) bw = max_bits;
            const uint64_t u = CompExtractBpU64(seg_base + off + 2u * w, gi, bw);
            raw = CompExtendRaw(u + frame_raw, w, sgn);
        } else if (mode == TENZZA_BP_DELTA_FOR) {
            const uint64_t frame_raw = CompReadRawU(gptr, w);
            uint32_t bw = static_cast<uint32_t>(CompReadRawU(gptr + w, w));
            const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
            if (bw > max_bits) bw = max_bits;
            const uint64_t delta_raw = CompReadRawU(gptr + 2u * w, w);
            const uint64_t base_acc =
                delta_raw + frame_raw * static_cast<uint64_t>(gi + 1u);
            if (bw == 0u) {
                raw = CompExtendRaw(base_acc, w, sgn);
            } else {
                const uint8_t *packed = seg_base + off + 3u * w;
                const uint32_t sb = gi >> 5u;
                const uint32_t lane = gi & 31u;
                uint64_t u_sum = 0ULL;
                bool cache_hit = false;
                if (cache_opt != nullptr && col_idx < kCompFixedMaxInputs) {
                    const uint8_t dslot = cache_opt->dfor_slot[col_idx];
                    if (dslot < kCompFixedMaxDeltaForSlots && cache_opt->dfor_group[dslot] == g) {
                        u_sum = cache_opt->dfor_sub_prefix[dslot][sb];
                        cache_hit = true;
                    }
                }
                if (!cache_hit) {
                    for (uint32_t s = 0u; s < sb; ++s) {
                        const uint8_t *sb_ptr = packed + static_cast<size_t>(s) * 4u * bw;
                        for (uint32_t l = 0u; l < 32u; ++l) {
                            u_sum += CompExtractBpSubU64(sb_ptr, l, bw);
                        }
                    }
                }
                const uint8_t *sb_ptr = packed + static_cast<size_t>(sb) * 4u * bw;
                for (uint32_t l = 0u; l <= lane; ++l) {
                    u_sum += CompExtractBpSubU64(sb_ptr, l, bw);
                }
                raw = CompExtendRaw(base_acc + u_sum, w, sgn);
            }
        } else {
            // Unknown bitpacking mode -> clean host fallback to lazy flat view.
            need_fallback_out = true;
            valid_out = false;
            val_out = 0ULL;
            return;
        }
        }
    } else {
        need_fallback_out = true;
        valid_out = false;
        val_out = 0ULL;
        return;
    }

    if (col.dtype == TENZZA_DTYPE_BOOL) raw = (raw != 0ULL) ? 1ULL : 0ULL;
    val_out = raw;
    valid_out = true;
}

inline uint8_t FixedDTypeByteWidth(uint8_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_BOOL:
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
        return 1u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        return 2u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        return 4u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        return 8u;
    default:
        return 0u;
    }
}

// Host resolver: builds direct compressed TENZZA_COL_FIXED_COMP descriptor when eligible (ZERO unpack!),
// otherwise falls back cleanly to ResolveDeviceCol (flat or cached lazy_flat).
inline int32_t ResolveCompressedOrFlatCol(const TenzzaColumnView &v, uint64_t row_count,
                                          int32_t device_id,
                                          std::vector<std::shared_ptr<void>> &pins,
                                          CompressedFixedColDev &out, bool &used_comp_out) {
    out = CompressedFixedColDev{};
    used_comp_out = false;

    if (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && v.d_indexed_row_ids == nullptr &&
        row_count > 0ULL && device_id == 0 &&
        v.dtype != TENZZA_DTYPE_VARCHAR && v.dtype != TENZZA_DTYPE_I128) {
        const uint8_t dt = static_cast<uint8_t>(v.dtype);
        const uint8_t want_w = FixedDTypeByteWidth(dt);
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : row_count;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (entry && entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp) {
            const auto &fc = *entry->fixed_comp;
            // If lazy_flat is already cached in VRAM, prefer reading it directly;
            // otherwise scan compressed segments directly (including DELTA_FOR).
            const bool want_signed = IsSignedIntDType(dt);
            const bool fc_w_ok =
                (dt == TENZZA_DTYPE_BOOL)
                    ? (fc.src_width == 1u)
                    : (fc.src_width > 0u && fc.src_width <= want_w &&
                       (fc.is_signed == want_signed ||
                        (!fc.is_signed && want_signed && fc.src_width < want_w)));
            auto lazy_flat = tenzza::storage::internal::Store().GetLazyFlat(entry);
            if (!lazy_flat && fc.total_rows >= row_count && fc.num_segs > 0u &&
                fc.d_segs != nullptr && !IsFloatDType(dt) && fc_w_ok) {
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
                    pins.push_back(std::move(entry));
                    out.is_compressed = 1u;
                    out.dtype = dt;
                    out.has_nulls = fc.has_null ? 1u : 0u;
                    out.src_width = fc.src_width;
                    out.is_signed = fc.is_signed ? 1u : 0u;
                    out.has_delta_for = fc.has_delta_for ? 1u : 0u;
                    out.num_segs = fc.num_segs;
                    out.d_segs = fc.d_segs;
                    out.d_payload = fc.d_payload;
                    out.d_comp_valid = fc.d_valid_bits;
                    out.d_rle_prefix = fc.d_rle_prefix;
                    used_comp_out = true;
                    return TENZZA_EXPR_OK;
                }
            }
        }
    }

    ExprDeviceCol flat{};
    const int32_t rc = ResolveDeviceCol(v, row_count, device_id, pins, flat);
    if (rc != TENZZA_EXPR_OK) return rc;
    out.is_compressed = 0u;
    out.dtype = flat.dtype;
    out.has_nulls = flat.has_nulls;
    out.fixed_width = flat.fixed_width;
    out.valid_is_u8 = flat.valid_is_u8;
    out.data = flat.data;
    out.valid_bits = flat.valid_bits;
    out.valid_u8 = flat.valid_u8;
    return TENZZA_EXPR_OK;
}

} // namespace tenzza::expr
