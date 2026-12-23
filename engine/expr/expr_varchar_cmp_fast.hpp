// SPDX-License-Identifier: Apache-2.0
// Fast 2-column VARCHAR comparison kernels for E3 VM:
//   - Flat: instant length mismatch short-circuit for EQ/NEQ + 8-byte word compare.
//   - Direct GpuVarcharNativeCompCol (LOCAL_DICT / DICT_FSST / FSST / UNCOMPRESSED / FLAT):
//     block-uniform __shared__ FSST symtable caching for both columns + streaming register-only
//     FsstCmpCursor with early exit on first differing byte (zero flat decompression, zero spill).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "expr/expr_bytecode_vm.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "storage/column_store_internal.hpp"
#include "runtime/gpu_compat.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace tenzza::expr::varchar_cmp {

// Word-accelerated flat string comparison with instant length short-circuit for EQ/NEQ.
TENZZA_SEM_HD inline bool FastEvalCompareStr(uint8_t opcode, const ExprStrSlice &a,
                                             const ExprStrSlice &b) {
    if (opcode == TENZZA_EOP_EQUAL || opcode == TENZZA_EOP_NOT_EQUAL) {
        if (a.len != b.len) {
            return (opcode == TENZZA_EOP_NOT_EQUAL);
        }
        uint32_t i = 0u;
        for (; i + 8u <= a.len; i += 8u) {
            uint64_t wa = 0ULL;
            uint64_t wb = 0ULL;
            __builtin_memcpy(&wa, a.ptr + i, 8u);
            __builtin_memcpy(&wb, b.ptr + i, 8u);
            if (wa != wb) {
                return (opcode == TENZZA_EOP_NOT_EQUAL);
            }
        }
        for (; i < a.len; ++i) {
            if (a.ptr[i] != b.ptr[i]) {
                return (opcode == TENZZA_EOP_NOT_EQUAL);
            }
        }
        return (opcode == TENZZA_EOP_EQUAL);
    }
    const uint32_t n = (a.len < b.len) ? a.len : b.len;
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        uint64_t wa = 0ULL;
        uint64_t wb = 0ULL;
        __builtin_memcpy(&wa, a.ptr + i, 8u);
        __builtin_memcpy(&wb, b.ptr + i, 8u);
        if (wa != wb) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint8_t ca = a.ptr[i + k];
                const uint8_t cb = b.ptr[i + k];
                if (ca != cb) {
                    return ApplyCmpResult(opcode, (ca < cb) ? -1 : 1);
                }
            }
        }
    }
    for (; i < n; ++i) {
        if (a.ptr[i] != b.ptr[i]) {
            return ApplyCmpResult(opcode, (a.ptr[i] < b.ptr[i]) ? -1 : 1);
        }
    }
    return ApplyCmpResult(opcode, (a.len < b.len) ? -1 : (a.len > b.len ? 1 : 0));
}

#if defined(__CUDACC__) || defined(__HIPCC__)

namespace detail {

using tenzza::storage::internal::GpuVarcharNativeCompCol;
using tenzza::storage::internal::VarcharNativeSegDesc;

constexpr uint32_t kCmpBlockThreads = 256u;
constexpr uint32_t kCmpMaxGridBlocks = 65535u;

struct VarcharCmpColDev {
    uint8_t is_vnative;
    uint8_t flat_has_nulls;
    uint16_t _pad0;
    // Flat view fields
    const uint8_t *flat_bytes;
    const uint32_t *flat_offs;
    const uint32_t *flat_lens;
    const uint64_t *flat_valid;
    // VarcharNative view fields
    const VarcharNativeSegDesc *d_segs;
    uint32_t num_segs;
    uint32_t _pad1;
    const uint8_t *d_packed;
    const uint32_t *d_idx;
    const uint8_t *d_bytes;
    const uint32_t *d_fsst_coffs;
    const uint32_t *d_fsst_clens;
    const uint64_t *d_fsst_syms;
    const uint8_t *d_fsst_slens;
    const uint64_t *d_valid_bits;
};

struct RawOrFsstSpan {
    const uint8_t *ptr;
    uint32_t len;
    uint8_t is_null;
    uint8_t is_fsst;
    uint16_t _pad;
    const uint64_t *fsst_syms;
    const uint8_t *fsst_slens;
};

__device__ __forceinline__ uint32_t FindSegIdxDev(const VarcharNativeSegDesc *d_segs,
                                                  uint32_t num_segs, uint64_t row,
                                                  uint32_t hint_seg) {
    if (hint_seg < num_segs) {
        const VarcharNativeSegDesc &h = d_segs[hint_seg];
        if (row >= h.row_start && row < h.row_start + static_cast<uint64_t>(h.row_count)) {
            return hint_seg;
        }
        if (hint_seg + 1u < num_segs) {
            const VarcharNativeSegDesc &n = d_segs[hint_seg + 1u];
            if (row >= n.row_start && row < n.row_start + static_cast<uint64_t>(n.row_count)) {
                return hint_seg + 1u;
            }
        }
    }
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const VarcharNativeSegDesc &m = d_segs[mid];
        if (row < m.row_start) {
            hi = mid;
        } else if (row >= m.row_start + static_cast<uint64_t>(m.row_count)) {
            lo = mid + 1u;
        } else {
            return mid;
        }
    }
    return (lo < num_segs) ? lo : (num_segs - 1u);
}

__device__ __forceinline__ RawOrFsstSpan ReadColSpanDev(
    const VarcharCmpColDev &col, uint64_t row, uint32_t uniform_seg, uint8_t smem_fsst_active,
    const uint64_t *s_syms, const uint8_t *s_slens) {
    RawOrFsstSpan out{};
    if (col.is_vnative == 0u) {
        if (col.flat_has_nulls != 0u && !BitmaskValid(col.flat_valid, row)) {
            out.is_null = 1u;
            return out;
        }
        const uint32_t off = col.flat_offs[row];
        const uint32_t len = (col.flat_lens != nullptr)
                                 ? col.flat_lens[row]
                                 : ((col.flat_offs[row + 1ULL] >= off)
                                        ? (col.flat_offs[row + 1ULL] - off)
                                        : 0u);
        out.ptr = (len > 0u && col.flat_bytes != nullptr) ? (col.flat_bytes + off) : nullptr;
        out.len = len;
        return out;
    }

    const uint32_t seg_idx = (uniform_seg != 0xFFFFFFFFu)
                                 ? uniform_seg
                                 : FindSegIdxDev(col.d_segs, col.num_segs, row, 0u);
    const VarcharNativeSegDesc &seg = col.d_segs[seg_idx];
    if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
        out.is_null = 1u;
        return out;
    }
    const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
    if (seg.valid_kind == TENZZA_VALID_BITMASK && col.d_valid_bits != nullptr) {
        const uint64_t *vwords = col.d_valid_bits + (seg.valid_off >> 3u);
        if (!tenzza::tl::ValidityBitIsValid(seg.valid_kind, vwords, lr)) {
            out.is_null = 1u;
            return out;
        }
    }

    if (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT ||
        seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
        const uint8_t *packed = col.d_packed ? (col.d_packed + seg.packed_off) : nullptr;
        uint32_t code = 0u;
        if (packed != nullptr && seg.bit_width > 0u) {
            code = (seg.bit_width == 32u)
                       ? tenzza::tl::ReadU32Unaligned(packed + static_cast<uint64_t>(lr) * 4ULL)
                       : tenzza::tl::UnpackBitpackedU32(packed, lr, seg.bit_width);
        }
        const uint32_t *idx_buf = col.d_idx ? (col.d_idx + seg.idx_off) : nullptr;
        const uint8_t *seg_bytes = col.d_bytes ? (col.d_bytes + seg.bytes_off) : nullptr;
        const tenzza::tl::VarcharNativeRowSpan sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
            code, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
        if (sp.is_null != 0u) {
            out.is_null = 1u;
            return out;
        }
        out.ptr = sp.ptr;
        out.len = sp.len;
        if (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && seg.has_symtable != 0u &&
            sp.len > 0u && sp.ptr != nullptr) {
            out.is_fsst = 1u;
            if (smem_fsst_active != 0u) {
                out.fsst_syms = s_syms;
                out.fsst_slens = s_slens;
            } else {
                const uint64_t fbase = static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL;
                out.fsst_syms = col.d_fsst_syms + fbase;
                out.fsst_slens = col.d_fsst_slens + fbase;
            }
        }
        return out;
    }

    if (seg.encoding == TENZZA_VNATIVE_SEG_FSST) {
        if (seg.has_symtable != 0u && col.d_fsst_coffs != nullptr && col.d_fsst_clens != nullptr &&
            col.d_bytes != nullptr) {
            const uint32_t clen = col.d_fsst_clens[seg.fsst_row_off + static_cast<uint64_t>(lr)];
            if (clen > 0u) {
                const uint32_t coff =
                    col.d_fsst_coffs[seg.fsst_row_off + static_cast<uint64_t>(lr)];
                out.ptr = col.d_bytes + seg.bytes_off + coff;
                out.len = clen;
                out.is_fsst = 1u;
                if (smem_fsst_active != 0u) {
                    out.fsst_syms = s_syms;
                    out.fsst_slens = s_slens;
                } else {
                    const uint64_t fbase = static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL;
                    out.fsst_syms = col.d_fsst_syms + fbase;
                    out.fsst_slens = col.d_fsst_slens + fbase;
                }
            }
        }
        return out;
    }

    const uint32_t *idx_buf = col.d_idx ? (col.d_idx + seg.idx_off) : nullptr;
    const uint8_t *seg_bytes = col.d_bytes ? (col.d_bytes + seg.bytes_off) : nullptr;
    if (!idx_buf) return out;
    if (seg.encoding == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
        const uint32_t end_off = idx_buf[lr];
        const uint32_t prev_off = (lr > 0u) ? idx_buf[lr - 1u] : 0u;
        const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
        out.len = len;
        out.ptr = (len > 0u && seg_bytes != nullptr && end_off <= seg.bytes_len)
                      ? (seg_bytes + (seg.bytes_len - end_off))
                      : nullptr;
        return out;
    }
    // TENZZA_VNATIVE_SEG_FALLBACK_FLAT
    const uint32_t b0 = idx_buf[lr];
    const uint32_t b1 = idx_buf[lr + 1u];
    const uint32_t len = (b1 >= b0) ? (b1 - b0) : 0u;
    out.len = len;
    out.ptr = (len > 0u && seg_bytes != nullptr && b1 <= seg.bytes_len) ? (seg_bytes + b0) : nullptr;
    return out;
}

// Register-only streaming byte cursor over either raw bytes or FSST-compressed bytes.
struct StreamByteCursor {
    const uint8_t *src;
    uint32_t pos;
    uint32_t end;
    const uint64_t *syms;
    const uint8_t *slens;
    uint64_t buf;
    uint8_t rem;
    uint8_t is_fsst;

    __device__ __forceinline__ void Init(const RawOrFsstSpan &sp) {
        src = sp.ptr;
        pos = 0u;
        end = (sp.ptr != nullptr) ? sp.len : 0u;
        syms = sp.fsst_syms;
        slens = sp.fsst_slens;
        buf = 0ULL;
        rem = 0u;
        is_fsst = sp.is_fsst;
    }

    __device__ __forceinline__ bool Refill() {
        while (rem == 0u) {
            if (pos >= end) return false;
            if (is_fsst == 0u) {
                const uint32_t avail = end - pos;
                if (avail >= 8u) {
                    __builtin_memcpy(&buf, src + pos, 8u);
                    pos += 8u;
                    rem = 8u;
                } else {
                    buf = 0ULL;
                    for (uint32_t k = 0u; k < avail; ++k) {
                        buf |= static_cast<uint64_t>(src[pos + k]) << (k * 8u);
                    }
                    pos = end;
                    rem = static_cast<uint8_t>(avail);
                }
                return true;
            }
            const uint8_t code = src[pos++];
            if (code == 255u) {
                if (pos < end) {
                    buf = static_cast<uint64_t>(src[pos++]);
                    rem = 1u;
                    return true;
                }
                return false;
            }
            const uint8_t sl = slens[code];
            if (sl > 0u) {
                buf = syms[code];
                rem = sl;
                return true;
            }
        }
        return true;
    }
};

__device__ __forceinline__ int CompareRawOrFsstSpansDev(const RawOrFsstSpan &a,
                                                        const RawOrFsstSpan &b, uint8_t opcode) {
    if (a.is_fsst == 0u && b.is_fsst == 0u) {
        if ((opcode == TENZZA_EOP_EQUAL || opcode == TENZZA_EOP_NOT_EQUAL ||
             opcode == TENZZA_EOP_IS_DISTINCT_FROM || opcode == TENZZA_EOP_IS_NOT_DISTINCT_FROM) &&
            a.len != b.len) {
            return (a.len < b.len) ? -1 : 1;
        }
        const uint32_t n = (a.len < b.len) ? a.len : b.len;
        uint32_t i = 0u;
        for (; i + 8u <= n; i += 8u) {
            uint64_t wa = 0ULL;
            uint64_t wb = 0ULL;
            __builtin_memcpy(&wa, a.ptr + i, 8u);
            __builtin_memcpy(&wb, b.ptr + i, 8u);
            if (wa != wb) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint8_t ca = a.ptr[i + k];
                    const uint8_t cb = b.ptr[i + k];
                    if (ca != cb) return (ca < cb) ? -1 : 1;
                }
            }
        }
        for (; i < n; ++i) {
            if (a.ptr[i] != b.ptr[i]) return (a.ptr[i] < b.ptr[i]) ? -1 : 1;
        }
        return (a.len < b.len) ? -1 : (a.len > b.len ? 1 : 0);
    }

    // Fast empty-string short-circuit before entering streaming cursor.
    if (a.len == 0u && b.len == 0u) return 0;

    StreamByteCursor ca;
    StreamByteCursor cb;
    ca.Init(a);
    cb.Init(b);
    while (true) {
        const bool ha = (ca.rem != 0u) || ca.Refill();
        const bool hb = (cb.rem != 0u) || cb.Refill();
        if (!ha || !hb) {
            if (!ha && !hb) return 0;
            return ha ? 1 : -1;
        }
        const uint8_t step = (ca.rem < cb.rem) ? ca.rem : cb.rem;
        const uint64_t mask = (step == 8u) ? ~0ULL : ((1ULL << (static_cast<uint32_t>(step) * 8u)) - 1ULL);
        const uint64_t diff = (ca.buf ^ cb.buf) & mask;
        if (diff != 0ULL) {
            for (uint8_t k = 0u; k < step; ++k) {
                const uint8_t ba = static_cast<uint8_t>((ca.buf >> (k * 8u)) & 0xFFu);
                const uint8_t bb = static_cast<uint8_t>((cb.buf >> (k * 8u)) & 0xFFu);
                if (ba != bb) return (ba < bb) ? -1 : 1;
            }
        }
        if (step == 8u) {
            ca.buf = 0ULL;
            cb.buf = 0ULL;
        } else {
            ca.buf >>= (static_cast<uint32_t>(step) * 8u);
            cb.buf >>= (static_cast<uint32_t>(step) * 8u);
        }
        ca.rem -= step;
        cb.rem -= step;
    }
}

template <bool DirectBitmaskOut>
__global__ void EvalFastCmp2VarcharKernel(
    VarcharCmpColDev col0, VarcharCmpColDev col1, uint64_t row_count, uint8_t opcode,
    uint8_t *__restrict__ d_out_bool, uint64_t *__restrict__ d_out_valid_or_bits,
    uint32_t *__restrict__ d_any_null) {
    __shared__ uint64_t s_sym0[256];
    __shared__ uint8_t s_slen0[256];
    __shared__ uint64_t s_sym1[256];
    __shared__ uint8_t s_slen1[256];
    __shared__ uint32_t s_loaded_fsst0;
    __shared__ uint32_t s_loaded_fsst1;
    __shared__ uint32_t s_hint_seg0;
    __shared__ uint32_t s_hint_seg1;
    __shared__ uint32_t s_uni_seg0;
    __shared__ uint32_t s_uni_seg1;
    __shared__ uint8_t s_use_smem0;
    __shared__ uint8_t s_use_smem1;
    __shared__ uint8_t s_row_bits[256];
    __shared__ uint8_t s_row_valid[256];

    const uint32_t tx = threadIdx.x;
    if (tx == 0u) {
        s_loaded_fsst0 = 0xFFFFFFFFu;
        s_loaded_fsst1 = 0xFFFFFFFFu;
        s_hint_seg0 = 0u;
        s_hint_seg1 = 0u;
    }
    __syncthreads();

    uint32_t local_any_null = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kCmpBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kCmpBlockThreads;
         base < row_count; base += block_stride) {
        const uint64_t rem = row_count - base;
        const uint32_t bcnt = (rem < kCmpBlockThreads) ? static_cast<uint32_t>(rem) : kCmpBlockThreads;

        if (tx == 0u) {
            s_uni_seg0 = 0xFFFFFFFFu;
            s_uni_seg1 = 0xFFFFFFFFu;
            s_use_smem0 = 0u;
            s_use_smem1 = 0u;
            const uint64_t last_r = base + static_cast<uint64_t>(bcnt - 1u);
            if (col0.is_vnative != 0u && col0.num_segs > 0u) {
                const uint32_t s0 = FindSegIdxDev(col0.d_segs, col0.num_segs, base, s_hint_seg0);
                s_hint_seg0 = s0;
                const VarcharNativeSegDesc &sd = col0.d_segs[s0];
                if (last_r < sd.row_start + static_cast<uint64_t>(sd.row_count)) {
                    s_uni_seg0 = s0;
                    if ((sd.encoding == TENZZA_VNATIVE_SEG_DICT_FSST ||
                         sd.encoding == TENZZA_VNATIVE_SEG_FSST) &&
                        sd.has_symtable != 0u && col0.d_fsst_syms != nullptr &&
                        col0.d_fsst_slens != nullptr) {
                        s_use_smem0 = 1u;
                    }
                }
            }
            if (col1.is_vnative != 0u && col1.num_segs > 0u) {
                const uint32_t s1 = FindSegIdxDev(col1.d_segs, col1.num_segs, base, s_hint_seg1);
                s_hint_seg1 = s1;
                const VarcharNativeSegDesc &sd = col1.d_segs[s1];
                if (last_r < sd.row_start + static_cast<uint64_t>(sd.row_count)) {
                    s_uni_seg1 = s1;
                    if ((sd.encoding == TENZZA_VNATIVE_SEG_DICT_FSST ||
                         sd.encoding == TENZZA_VNATIVE_SEG_FSST) &&
                        sd.has_symtable != 0u && col1.d_fsst_syms != nullptr &&
                        col1.d_fsst_slens != nullptr) {
                        s_use_smem1 = 1u;
                    }
                }
            }
        }
        __syncthreads();

        if (s_use_smem0 != 0u) {
            const uint32_t fid0 = col0.d_segs[s_uni_seg0].fsst_seg_id;
            if (s_loaded_fsst0 != fid0) {
                const uint64_t fbase = static_cast<uint64_t>(fid0) * 256ULL;
                s_sym0[tx] = col0.d_fsst_syms[fbase + tx];
                s_slen0[tx] = col0.d_fsst_slens[fbase + tx];
                __syncthreads();
                if (tx == 0u) s_loaded_fsst0 = fid0;
                __syncthreads();
            }
        }
        if (s_use_smem1 != 0u) {
            const uint32_t fid1 = col1.d_segs[s_uni_seg1].fsst_seg_id;
            if (s_loaded_fsst1 != fid1) {
                const uint64_t fbase = static_cast<uint64_t>(fid1) * 256ULL;
                s_sym1[tx] = col1.d_fsst_syms[fbase + tx];
                s_slen1[tx] = col1.d_fsst_slens[fbase + tx];
                __syncthreads();
                if (tx == 0u) s_loaded_fsst1 = fid1;
                __syncthreads();
            }
        }

        uint8_t res_b = 0u;
        uint8_t valid_b = 1u;
        if (tx < bcnt) {
            const uint64_t r = base + tx;
            const RawOrFsstSpan sp0 =
                ReadColSpanDev(col0, r, s_uni_seg0, s_use_smem0, s_sym0, s_slen0);
            const RawOrFsstSpan sp1 =
                ReadColSpanDev(col1, r, s_uni_seg1, s_use_smem1, s_sym1, s_slen1);
            if (opcode == TENZZA_EOP_IS_DISTINCT_FROM ||
                opcode == TENZZA_EOP_IS_NOT_DISTINCT_FROM) {
                const bool want_eq = (opcode == TENZZA_EOP_IS_NOT_DISTINCT_FROM);
                if (sp0.is_null != 0u && sp1.is_null != 0u) {
                    res_b = want_eq ? 1u : 0u;
                } else if (sp0.is_null != 0u || sp1.is_null != 0u) {
                    res_b = want_eq ? 0u : 1u;
                } else {
                    const int cmp = CompareRawOrFsstSpansDev(sp0, sp1, opcode);
                    res_b = (want_eq ? (cmp == 0) : (cmp != 0)) ? 1u : 0u;
                }
                valid_b = 1u;
            } else if (sp0.is_null != 0u || sp1.is_null != 0u) {
                res_b = 0u;
                valid_b = 0u;
                local_any_null = 1u;
            } else {
                const int cmp = CompareRawOrFsstSpansDev(sp0, sp1, opcode);
                res_b = ApplyCmpResult(opcode, cmp) ? 1u : 0u;
                valid_b = 1u;
            }
            if constexpr (!DirectBitmaskOut) {
                d_out_bool[r] = res_b;
            }
        }

        if constexpr (DirectBitmaskOut) {
            s_row_bits[tx] = (tx < bcnt && valid_b != 0u && res_b != 0u) ? 1u : 0u;
            __syncthreads();
            if (tx < 4u) {
                const uint32_t lane0 = tx * 64u;
                if (lane0 < bcnt) {
                    const uint32_t nbits = (bcnt - lane0 < 64u) ? (bcnt - lane0) : 64u;
                    uint64_t word = 0ULL;
                    for (uint32_t b = 0u; b < nbits; ++b) {
                        if (s_row_bits[lane0 + b] != 0u) word |= (1ULL << b);
                    }
                    d_out_valid_or_bits[(base >> 6u) + tx] = word;
                }
            }
            __syncthreads();
        } else {
            if (d_out_valid_or_bits != nullptr) {
                s_row_valid[tx] = (tx < bcnt) ? valid_b : 0u;
                __syncthreads();
                if (tx < 4u) {
                    const uint32_t lane0 = tx * 64u;
                    if (lane0 < bcnt) {
                        const uint32_t nbits = (bcnt - lane0 < 64u) ? (bcnt - lane0) : 64u;
                        uint64_t word = 0ULL;
                        for (uint32_t b = 0u; b < nbits; ++b) {
                            if (s_row_valid[lane0 + b] != 0u) word |= (1ULL << b);
                        }
                        d_out_valid_or_bits[(base >> 6u) + tx] = word;
                    }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (!DirectBitmaskOut) {
        if (local_any_null != 0u && d_any_null != nullptr) {
            atomicOr(d_any_null, 1u);
        }
    }
}

inline bool ResolveCmpCol(const TenzzaColumnView &v, uint64_t row_count, int32_t device_id,
                          std::vector<std::shared_ptr<void>> &pins, VarcharCmpColDev &out) {
    std::memset(&out, 0, sizeof(out));
    if (v.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (v.d_indexed_row_ids != nullptr) return false;
    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (row_count > 0ULL && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) return false;
        out.is_vnative = 0u;
        out.flat_has_nulls = v.has_nulls;
        out.flat_bytes = static_cast<const uint8_t *>(v.d_data);
        out.flat_offs = v.d_offs;
        out.flat_lens = v.d_lens;
        out.flat_valid = v.d_valid_bits;
        return true;
    }
    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF && v.d_data == nullptr) {
        if (device_id != 0) return false;
        const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : row_count;
        TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry || entry->layout != TENZZA_COL_VARCHAR_NATIVE_COMP || !entry->vnative) {
            return false;
        }
        const GpuVarcharNativeCompCol &col = *entry->vnative;
        if (col.num_segs == 0u || col.d_segs == nullptr || row_count > col.total_rows) {
            return false;
        }
        pins.push_back(entry);
        out.is_vnative = 1u;
        out.d_segs = col.d_segs;
        out.num_segs = col.num_segs;
        out.d_packed = col.d_packed;
        out.d_idx = col.d_idx;
        out.d_bytes = col.d_bytes;
        out.d_fsst_coffs = col.d_fsst_coffs;
        out.d_fsst_clens = col.d_fsst_clens;
        out.d_fsst_syms = col.d_fsst_syms;
        out.d_fsst_slens = col.d_fsst_slens;
        out.d_valid_bits = col.d_valid_bits;
        return true;
    }
    return false;
}

} // namespace detail

// Returns 1 if not matched (caller proceeds with normal VM validation/dispatch),
// otherwise returns TENZZA_EXPR_OK or a negative TENZZA_EXPR_ERR_* code.
inline int32_t TryDispatchFastCmp2Varchar(const TenzzaExprProgramDesc *prog,
                                          const TenzzaColumnView *inputs, uint32_t num_inputs,
                                          TenzzaColumnView *dst_out, int32_t device_id) {
    if (!prog || !inputs || !dst_out || num_inputs != 2u) return 1;
    if (prog->collation_is_non_binary != 0u || prog->num_instructions != 3u ||
        prog->output_dtype != TENZZA_DTYPE_BOOL) {
        return 1;
    }
    if (dst_out->dtype != TENZZA_DTYPE_BOOL || dst_out->storage_kind != TENZZA_STORAGE_FLAT) {
        return 1;
    }
    const TenzzaExprInstr &i0 = prog->instructions[0];
    const TenzzaExprInstr &i1 = prog->instructions[1];
    const TenzzaExprInstr &i2 = prog->instructions[2];
    if (i0.opcode != TENZZA_EOP_COLUMN || i1.opcode != TENZZA_EOP_COLUMN ||
        i0.result_type != TENZZA_DTYPE_VARCHAR || i1.result_type != TENZZA_DTYPE_VARCHAR ||
        i0.src0_reg >= 2u || i1.src0_reg >= 2u || i0.dst_reg == i1.dst_reg) {
        return 1;
    }
    const uint8_t op = i2.opcode;
    if (op != TENZZA_EOP_EQUAL && op != TENZZA_EOP_NOT_EQUAL && op != TENZZA_EOP_LESS_THAN &&
        op != TENZZA_EOP_LESS_THAN_OR_EQUAL && op != TENZZA_EOP_GREATER_THAN &&
        op != TENZZA_EOP_GREATER_THAN_OR_EQUAL && op != TENZZA_EOP_IS_DISTINCT_FROM &&
        op != TENZZA_EOP_IS_NOT_DISTINCT_FROM) {
        return 1;
    }
    if (i2.result_type != TENZZA_DTYPE_BOOL || i2.dst_reg != prog->output_reg) return 1;

    uint32_t lhs_in = 0u;
    uint32_t rhs_in = 1u;
    if (i2.src0_reg == i0.dst_reg && i2.src1_reg == i1.dst_reg) {
        lhs_in = i0.src0_reg;
        rhs_in = i1.src0_reg;
    } else if (i2.src0_reg == i1.dst_reg && i2.src1_reg == i0.dst_reg) {
        lhs_in = i1.src0_reg;
        rhs_in = i0.src0_reg;
    } else {
        return 1;
    }

    if (inputs[lhs_in].row_count != inputs[rhs_in].row_count) return 1;
    const uint64_t row_count = inputs[lhs_in].row_count;
    if (dst_out->row_count != 0ULL && dst_out->row_count != row_count) return 1;
    const bool direct_bitmask = (dst_out->d_data == nullptr && dst_out->d_valid_bits != nullptr);
    if (row_count > 0ULL && !direct_bitmask && dst_out->d_data == nullptr) return 1;

    std::vector<std::shared_ptr<void>> pins;
    detail::VarcharCmpColDev col0{};
    detail::VarcharCmpColDev col1{};
    if (!detail::ResolveCmpCol(inputs[lhs_in], row_count, device_id, pins, col0) ||
        !detail::ResolveCmpCol(inputs[rhs_in], row_count, device_id, pins, col1)) {
        return 1;
    }

    int cur_dev = -1;
    if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev != device_id) {
        if (hipSetDevice(device_id) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
    }
    if (row_count == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TENZZA_EXPR_OK;
    }

    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, direct_bitmask ? 0u : 256u, device_id);
    if (!sc) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    if (!direct_bitmask && !sc.Ensure(256u, 64u, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();

    hipEvent_t ev = nullptr;
    if (stream != nullptr) {
        if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess ||
            hipEventRecord(ev, nullptr) != hipSuccess ||
            hipStreamWaitEvent(stream, ev, 0u) != hipSuccess) {
            if (ev) (void)hipEventDestroy(ev);
            (void)hipGetLastError();
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }

    const uint64_t blocks_raw = (row_count + detail::kCmpBlockThreads - 1ULL) / detail::kCmpBlockThreads;
    const uint32_t grid = static_cast<uint32_t>(
        blocks_raw == 0ULL ? 1ULL
                           : (blocks_raw > detail::kCmpMaxGridBlocks ? detail::kCmpMaxGridBlocks : blocks_raw));

    uint32_t *d_any_null = nullptr;
    if (!direct_bitmask) {
        d_any_null = reinterpret_cast<uint32_t *>(sc.d_base());
        if (hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream) != hipSuccess) {
            if (ev) (void)hipEventDestroy(ev);
            (void)hipGetLastError();
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        detail::EvalFastCmp2VarcharKernel<false><<<grid, detail::kCmpBlockThreads, 0, stream>>>(
            col0, col1, row_count, op, static_cast<uint8_t *>(dst_out->d_data),
            dst_out->d_valid_bits, d_any_null);
    } else {
        detail::EvalFastCmp2VarcharKernel<true><<<grid, detail::kCmpBlockThreads, 0, stream>>>(
            col0, col1, row_count, op, nullptr, dst_out->d_valid_bits, nullptr);
    }
    if (hipGetLastError() != hipSuccess) {
        if (ev) (void)hipEventDestroy(ev);
        (void)hipGetLastError();
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    uint32_t h_any_null = 0u;
    if (!direct_bitmask) {
        auto *h_ptr = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (hipMemcpyAsync(h_ptr, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            if (ev) (void)hipEventDestroy(ev);
            (void)hipGetLastError();
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        h_any_null = *h_ptr;
    } else {
        if (hipStreamSynchronize(stream) != hipSuccess) {
            if (ev) (void)hipEventDestroy(ev);
            (void)hipGetLastError();
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }
    if (ev) (void)hipEventDestroy(ev);
    dst_out->row_count = row_count;
    dst_out->has_nulls = direct_bitmask ? 0u : ((h_any_null != 0u) ? 1u : 0u);
    return TENZZA_EXPR_OK;
}

#endif

} // namespace tenzza::expr::varchar_cmp
