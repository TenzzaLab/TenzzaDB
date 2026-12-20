// SPDX-License-Identifier: Apache-2.0
// Per-segment hybrid SMEM-FSST, VARCHAR materialization kernels, and unified
// I64 / BOOL / VARCHAR host dispatchers over HybridSegPlanHost.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "string/string_hybrid_seg_core.hpp"

namespace tenzza::string::ext {

// Single-pass bounded FSST decompressor operating on __shared__ symbol table.
__device__ __forceinline__ bool FsstDecompressBoundedDev(const uint8_t *cptr, uint32_t clen,
                                                         const uint64_t *sym,
                                                         const uint8_t *slen, uint8_t *dst,
                                                         uint32_t cap, uint32_t &out_len) {
    uint32_t out = 0u;
    uint32_t i = 0u;
    while (i < clen) {
        const uint8_t c = cptr[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (out >= cap) return false;
                dst[out++] = cptr[i + 1u];
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (out + L > cap) return false;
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

// ---------------------------------------------------------------------------
// Hybrid Per-Segment SMEM-FSST I64 & BOOL Kernels
// ---------------------------------------------------------------------------

template <typename EvalOp>
__global__ void HybridFsstI64Kernel(ExtStrInputDev src,
                                    const HybridSegSlice *__restrict__ d_fsst,
                                    uint32_t num_fsst, typename EvalOp::HostArgs args,
                                    int64_t *__restrict__ dst_i64,
                                    uint64_t *__restrict__ dst_valid,
                                    uint32_t *__restrict__ d_flags) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint64_t s_fsst_sym[256];
    __shared__ uint8_t s_fsst_slen[256];
    __shared__ uint8_t s_valid[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint32_t si = blockIdx.y; si < num_fsst; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_fsst[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        if (s_seg.has_symtable != 0u && s_seg.fsst_seg_id != 0xFFFFFFFFu &&
            src.d_fsst_syms != nullptr && src.d_fsst_slens != nullptr) {
            const uint64_t fbase = static_cast<uint64_t>(s_seg.fsst_seg_id) * 256ULL;
            s_fsst_sym[tid] = src.d_fsst_syms[fbase + tid];
            s_fsst_slen[tid] = src.d_fsst_slens[fbase + tid];
        } else {
            s_fsst_sym[tid] = 0ULL;
            s_fsst_slen[tid] = 0u;
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TENZZA_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint32_t lr = local_start + rel;
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                if (tenzza::tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                    vf = 1u;
                    bool u = false;
                    if (!s_seg.has_symtable || !src.d_fsst_coffs || !src.d_fsst_clens ||
                        !src.d_bytes) {
                        dst_i64[out_row] = EvalOp::EvalI64(s_op, nullptr, 0u, u);
                    } else {
                        const uint32_t clen =
                            src.d_fsst_clens[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
                        if (clen == 0u) {
                            dst_i64[out_row] = EvalOp::EvalI64(s_op, nullptr, 0u, u);
                        } else {
                            const uint32_t coff =
                                src.d_fsst_coffs[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
                            const uint8_t *cptr = src.d_bytes + s_seg.bytes_off + coff;
                            uint8_t dec[kFsstStackBufBytes];
                            uint32_t dl = 0u;
                            if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec,
                                                         kFsstStackBufBytes, dl)) {
                                dst_i64[out_row] = EvalOp::EvalI64(s_op, dec, dl, u);
                            } else {
                                u = true;
                                dst_i64[out_row] = 0LL;
                            }
                        }
                    }
                    if (u) l_unsup = 1u;
                } else {
                    dst_i64[out_row] = 0LL;
                    l_null = 1u;
                }
            }
            PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}

template <typename EvalOp>
__global__ void HybridFsstBoolKernel(ExtStrInputDev src,
                                     const HybridSegSlice *__restrict__ d_fsst,
                                     uint32_t num_fsst, typename EvalOp::HostArgs args,
                                     RegexReqLit req_lit,
                                     uint8_t *__restrict__ dst_bool,
                                     uint64_t *__restrict__ dst_valid,
                                     uint32_t *__restrict__ d_flags) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint64_t s_fsst_sym[256];
    __shared__ uint8_t s_fsst_slen[256];
    __shared__ uint8_t s_valid[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint32_t si = blockIdx.y; si < num_fsst; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_fsst[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        if (s_seg.has_symtable != 0u && s_seg.fsst_seg_id != 0xFFFFFFFFu &&
            src.d_fsst_syms != nullptr && src.d_fsst_slens != nullptr) {
            const uint64_t fbase = static_cast<uint64_t>(s_seg.fsst_seg_id) * 256ULL;
            s_fsst_sym[tid] = src.d_fsst_syms[fbase + tid];
            s_fsst_slen[tid] = src.d_fsst_slens[fbase + tid];
        } else {
            s_fsst_sym[tid] = 0ULL;
            s_fsst_slen[tid] = 0u;
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TENZZA_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint32_t lr = local_start + rel;
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                if (tenzza::tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                    vf = 1u;
                    bool u = false;
                    bool hit = false;
                    if (!s_seg.has_symtable || !src.d_fsst_coffs || !src.d_fsst_clens ||
                        !src.d_bytes) {
                        hit = ContainsReqLitDev(nullptr, 0u, req_lit) &&
                              EvalOp::EvalBool(s_op, nullptr, 0u, u);
                    } else {
                        const uint32_t clen =
                            src.d_fsst_clens[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
                        if (clen == 0u) {
                            hit = ContainsReqLitDev(nullptr, 0u, req_lit) &&
                                  EvalOp::EvalBool(s_op, nullptr, 0u, u);
                        } else {
                            const uint32_t coff =
                                src.d_fsst_coffs[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
                            const uint8_t *cptr = src.d_bytes + s_seg.bytes_off + coff;
                            uint8_t dec[kFsstStackBufBytes];
                            uint32_t dl = 0u;
                            if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec,
                                                         kFsstStackBufBytes, dl)) {
                                hit = ContainsReqLitDev(dec, dl, req_lit) &&
                                      EvalOp::EvalBool(s_op, dec, dl, u);
                            } else {
                                u = true;
                            }
                        }
                    }
                    if (u) l_unsup = 1u;
                    dst_bool[out_row] = hit ? 1u : 0u;
                } else {
                    dst_bool[out_row] = 0u;
                    l_null = 1u;
                }
            }
            PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}

// ---------------------------------------------------------------------------
// Hybrid Per-Segment VARCHAR Kernels (LocalDict O(|dict|) + SMEM FSST + Uncomp)
// ---------------------------------------------------------------------------

template <typename EvalOp>
__global__ void HybridLdMeasureVarcharKernel(ExtStrInputDev src,
                                             const HybridSegSlice *__restrict__ d_ld,
                                             const uint32_t *__restrict__ d_ld_entry_base,
                                             const uint32_t *__restrict__ d_local_weights,
                                             uint32_t num_ld, uint32_t total_entries,
                                             typename EvalOp::HostArgs args,
                                             uint32_t *__restrict__ d_entry_len,
                                             uint8_t *__restrict__ d_entry_err,
                                             unsigned long long *__restrict__ d_total_bytes) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint32_t s_ebase;
    __shared__ uint32_t s_same_seg;
    __shared__ uint64_t s_bytes[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint64_t l_bytes = 0ULL;
    for (uint32_t base = blockIdx.x * kBlockThreads; base < total_entries;
         base += gridDim.x * kBlockThreads) {
        __syncthreads();
        if (tid == 0u) {
            uint32_t lo = 0u, hi = num_ld;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (d_ld_entry_base[mid] <= base) lo = mid;
                else hi = mid;
            }
            const uint32_t end_e =
                (total_entries - base < kBlockThreads) ? total_entries : (base + kBlockThreads);
            if (end_e <= d_ld_entry_base[lo + 1u]) {
                s_same_seg = 1u;
                s_ebase = d_ld_entry_base[lo];
                s_seg = src.d_segs[d_ld[lo].seg_idx];
            } else {
                s_same_seg = 0u;
            }
        }
        __syncthreads();
        const uint32_t eid = base + tid;
        if (eid < total_entries) {
            const uint8_t *ptr = nullptr;
            uint32_t len = 0u;
            const bool ok =
                (s_same_seg != 0u)
                    ? ReadHybridLdEntryWithSegDev(src, s_seg, d_local_weights, eid - s_ebase, ptr,
                                                  len)
                    : ReadHybridLdEntryDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld, eid,
                                           ptr, len);
            if (ok) {
                uint32_t olen = 0u;
                bool u = false, ovf = false;
                EvalOp::EvalVarcharMeasure(s_op, ptr, len, olen, u, ovf);
                const uint8_t err = (u ? kHybridErrUnsup : 0u) | (ovf ? kHybridErrOvf : 0u);
                d_entry_err[eid] = err;
                d_entry_len[eid] = (err == 0u) ? olen : 0u;
                if (err == 0u) l_bytes += olen;
            } else {
                d_entry_err[eid] = 0u;
                d_entry_len[eid] = 0u;
            }
        }
    }
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <typename EvalOp>
__global__ void HybridLdWriteVarcharKernel(ExtStrInputDev src,
                                           const HybridSegSlice *__restrict__ d_ld,
                                           const uint32_t *__restrict__ d_ld_entry_base,
                                           const uint32_t *__restrict__ d_local_weights,
                                           uint32_t num_ld, uint32_t total_entries,
                                           typename EvalOp::HostArgs args,
                                           const uint8_t *__restrict__ d_entry_err,
                                           const uint32_t *__restrict__ d_entry_off,
                                           uint8_t *__restrict__ d_entry_bytes) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint32_t s_ebase;
    __shared__ uint32_t s_same_seg;
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    for (uint32_t base = blockIdx.x * kBlockThreads; base < total_entries;
         base += gridDim.x * kBlockThreads) {
        __syncthreads();
        if (tid == 0u) {
            uint32_t lo = 0u, hi = num_ld;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (d_ld_entry_base[mid] <= base) lo = mid;
                else hi = mid;
            }
            const uint32_t end_e =
                (total_entries - base < kBlockThreads) ? total_entries : (base + kBlockThreads);
            if (end_e <= d_ld_entry_base[lo + 1u]) {
                s_same_seg = 1u;
                s_ebase = d_ld_entry_base[lo];
                s_seg = src.d_segs[d_ld[lo].seg_idx];
            } else {
                s_same_seg = 0u;
            }
        }
        __syncthreads();
        const uint32_t eid = base + tid;
        if (eid < total_entries && d_entry_err[eid] == 0u) {
            const uint8_t *ptr = nullptr;
            uint32_t len = 0u;
            const bool ok =
                (s_same_seg != 0u)
                    ? ReadHybridLdEntryWithSegDev(src, s_seg, d_local_weights, eid - s_ebase, ptr,
                                                  len)
                    : ReadHybridLdEntryDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld, eid,
                                           ptr, len);
            if (ok) EvalOp::EvalVarcharWrite(s_op, ptr, len, d_entry_bytes + d_entry_off[eid]);
        }
    }
}

__global__ void HybridLdBroadcastVarcharMeasureKernel(
    ExtStrInputDev src, const HybridSegSlice *__restrict__ d_ld, uint32_t num_ld,
    const uint32_t *__restrict__ d_entry_len, const uint8_t *__restrict__ d_entry_err,
    uint32_t *__restrict__ d_row_len, uint64_t *__restrict__ dst_valid,
    uint32_t *__restrict__ d_flags, unsigned long long *__restrict__ d_total_bytes) {
    constexpr uint32_t kSmemLenCap = 512u;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ uint32_t s_elen[kSmemLenCap];
    __shared__ uint8_t s_eerr[kSmemLenCap];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t l_bytes = 0ULL;
    for (uint32_t si = blockIdx.y; si < num_ld; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_ld[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint32_t ebase = s_sl.entry_base;
        const uint32_t nent = s_seg.num_entries;
        const bool use_smem = (nent <= kSmemLenCap);
        if (use_smem) {
            for (uint32_t c = tid; c < nent; c += kBlockThreads) {
                s_elen[c] = d_entry_len[ebase + c];
                s_eerr[c] = d_entry_err[ebase + c];
            }
            __syncthreads();
        }
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TENZZA_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint8_t *seg_packed = src.d_packed ? (src.d_packed + s_seg.packed_off) : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint32_t lr = local_start + rel;
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                if (tenzza::tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                    const uint32_t code =
                        tenzza::tl::UnpackBitpackedU32(seg_packed, lr, s_seg.bit_width);
                    if (code != 0u && code < nent) {
                        vf = 1u;
                        const uint8_t e = use_smem ? s_eerr[code] : d_entry_err[ebase + code];
                        if (e != 0u) l_err |= e;
                        const uint32_t rlen = use_smem ? s_elen[code] : d_entry_len[ebase + code];
                        d_row_len[out_row] = rlen;
                        l_bytes += rlen;
                    } else {
                        d_row_len[out_row] = 0u;
                        l_null = 1u;
                    }
                } else {
                    d_row_len[out_row] = 0u;
                    l_null = 1u;
                }
            }
            PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

__global__ void HybridLdBroadcastVarcharCopyKernel(
    ExtStrInputDev src, const HybridSegSlice *__restrict__ d_ld, uint32_t num_ld,
    const uint8_t *__restrict__ d_entry_bytes, const uint32_t *__restrict__ d_entry_off,
    const uint32_t *__restrict__ d_entry_len, const uint32_t *__restrict__ dst_offsets,
    uint8_t *__restrict__ dst_bytes) {
    constexpr uint32_t kSmemCopyEntries = 256u;
    constexpr uint32_t kSmemCopyBytes = 4096u;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint32_t s_seg_bstart;
    __shared__ uint32_t s_seg_blen;
    __shared__ uint32_t s_elen[kSmemCopyEntries];
    __shared__ uint32_t s_eoff[kSmemCopyEntries];
    __shared__ uint8_t s_ebytes[kSmemCopyBytes];
    const uint32_t tid = threadIdx.x;
    for (uint32_t si = blockIdx.y; si < num_ld; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_ld[si];
            s_seg = src.d_segs[s_sl.seg_idx];
            const uint32_t b0 = d_entry_off[s_sl.entry_base];
            const uint32_t b1 = d_entry_off[s_sl.entry_base + s_seg.num_entries];
            s_seg_bstart = b0;
            s_seg_blen = (b1 >= b0) ? (b1 - b0) : 0u;
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint32_t ebase = s_sl.entry_base;
        const uint32_t nent = s_seg.num_entries;
        const uint32_t seg_bstart = s_seg_bstart;
        const uint32_t seg_blen = s_seg_blen;
        const bool use_smem = (nent <= kSmemCopyEntries && seg_blen <= kSmemCopyBytes);
        if (use_smem) {
            if (tid < nent) {
                s_elen[tid] = d_entry_len[ebase + tid];
                s_eoff[tid] = d_entry_off[ebase + tid] - seg_bstart;
            }
            for (uint32_t k = tid; k < seg_blen; k += kBlockThreads) {
                s_ebytes[k] = d_entry_bytes[seg_bstart + k];
            }
            __syncthreads();
        }
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TENZZA_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint8_t *seg_packed = src.d_packed ? (src.d_packed + s_seg.packed_off) : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            if (rel >= local_count) continue;
            const uint32_t lr = local_start + rel;
            if (!tenzza::tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) continue;
            const uint32_t code = tenzza::tl::UnpackBitpackedU32(seg_packed, lr, s_seg.bit_width);
            if (code == 0u || code >= nent) continue;
            const uint32_t rlen = use_smem ? s_elen[code] : d_entry_len[ebase + code];
            if (rlen == 0u) continue;
            const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
            const uint8_t *src_p =
                use_smem ? (s_ebytes + s_eoff[code]) : (d_entry_bytes + d_entry_off[ebase + code]);
            HybridCopyBytesFastDev(dst_bytes + dst_offsets[out_row], src_p, rlen);
        }
    }
}

template <typename EvalOp>
__global__ void HybridFsstMeasureVarcharKernel(ExtStrInputDev src,
                                               const HybridSegSlice *__restrict__ d_fsst,
                                               uint32_t num_fsst, typename EvalOp::HostArgs args,
                                               uint32_t *__restrict__ d_row_len,
                                               uint64_t *__restrict__ dst_valid,
                                               uint32_t *__restrict__ d_flags,
                                               unsigned long long *__restrict__ d_total_bytes) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint64_t s_fsst_sym[256];
    __shared__ uint8_t s_fsst_slen[256];
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t l_bytes = 0ULL;
    for (uint32_t si = blockIdx.y; si < num_fsst; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_fsst[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        if (s_seg.has_symtable != 0u && s_seg.fsst_seg_id != 0xFFFFFFFFu &&
            src.d_fsst_syms != nullptr && src.d_fsst_slens != nullptr) {
            const uint64_t fbase = static_cast<uint64_t>(s_seg.fsst_seg_id) * 256ULL;
            s_fsst_sym[tid] = src.d_fsst_syms[fbase + tid];
            s_fsst_slen[tid] = src.d_fsst_slens[fbase + tid];
        } else {
            s_fsst_sym[tid] = 0ULL;
            s_fsst_slen[tid] = 0u;
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TENZZA_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint32_t lr = local_start + rel;
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                if (tenzza::tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                    vf = 1u;
                    uint32_t olen = 0u;
                    bool u = false;
                    bool ovf = false;
                    if (!s_seg.has_symtable || !src.d_fsst_coffs || !src.d_fsst_clens ||
                        !src.d_bytes) {
                        EvalOp::EvalVarcharMeasure(s_op, nullptr, 0u, olen, u, ovf);
                    } else {
                        const uint32_t clen =
                            src.d_fsst_clens[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
                        if (clen == 0u) {
                            EvalOp::EvalVarcharMeasure(s_op, nullptr, 0u, olen, u, ovf);
                        } else {
                            const uint32_t coff =
                                src.d_fsst_coffs[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
                            const uint8_t *cptr = src.d_bytes + s_seg.bytes_off + coff;
                            uint8_t dec[kFsstStackBufBytes];
                            uint32_t dl = 0u;
                            if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec,
                                                         kFsstStackBufBytes, dl)) {
                                EvalOp::EvalVarcharMeasure(s_op, dec, dl, olen, u, ovf);
                            } else {
                                u = true;
                            }
                        }
                    }
                    if (u) l_err |= kHybridErrUnsup;
                    if (ovf) l_err |= kHybridErrOvf;
                    d_row_len[out_row] = olen;
                    l_bytes += olen;
                } else {
                    d_row_len[out_row] = 0u;
                    l_null = 1u;
                }
            }
            PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <typename EvalOp>
__global__ void HybridFsstWriteVarcharKernel(ExtStrInputDev src,
                                             const HybridSegSlice *__restrict__ d_fsst,
                                             uint32_t num_fsst, typename EvalOp::HostArgs args,
                                             const uint32_t *__restrict__ dst_offsets,
                                             uint8_t *__restrict__ dst_bytes) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint64_t s_fsst_sym[256];
    __shared__ uint8_t s_fsst_slen[256];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    for (uint32_t si = blockIdx.y; si < num_fsst; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_fsst[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        if (s_seg.has_symtable != 0u && s_seg.fsst_seg_id != 0xFFFFFFFFu &&
            src.d_fsst_syms != nullptr && src.d_fsst_slens != nullptr) {
            const uint64_t fbase = static_cast<uint64_t>(s_seg.fsst_seg_id) * 256ULL;
            s_fsst_sym[tid] = src.d_fsst_syms[fbase + tid];
            s_fsst_slen[tid] = src.d_fsst_slens[fbase + tid];
        } else {
            s_fsst_sym[tid] = 0ULL;
            s_fsst_slen[tid] = 0u;
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TENZZA_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            if (rel >= local_count) continue;
            const uint32_t lr = local_start + rel;
            if (!tenzza::tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) continue;
            const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
            uint8_t *dst = dst_bytes + dst_offsets[out_row];
            if (!s_seg.has_symtable || !src.d_fsst_coffs || !src.d_fsst_clens || !src.d_bytes) {
                EvalOp::EvalVarcharWrite(s_op, nullptr, 0u, dst);
            } else {
                const uint32_t clen =
                    src.d_fsst_clens[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
                if (clen == 0u) {
                    EvalOp::EvalVarcharWrite(s_op, nullptr, 0u, dst);
                } else {
                    const uint32_t coff =
                        src.d_fsst_coffs[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
                    const uint8_t *cptr = src.d_bytes + s_seg.bytes_off + coff;
                    uint8_t dec[kFsstStackBufBytes];
                    uint32_t dl = 0u;
                    if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec,
                                                 kFsstStackBufBytes, dl)) {
                        EvalOp::EvalVarcharWrite(s_op, dec, dl, dst);
                    }
                }
            }
        }
    }
}

template <typename EvalOp>
__global__ void HybridUncompMeasureVarcharKernel(ExtStrInputDev src,
                                                 const HybridSegSlice *__restrict__ d_uncomp,
                                                 uint32_t num_uncomp,
                                                 typename EvalOp::HostArgs args,
                                                 uint32_t *__restrict__ d_row_len,
                                                 uint64_t *__restrict__ dst_valid,
                                                 uint32_t *__restrict__ d_flags,
                                                 unsigned long long *__restrict__ d_total_bytes) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t l_bytes = 0ULL;
    for (uint32_t si = blockIdx.y; si < num_uncomp; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_uncomp[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint64_t out_base = s_sl.out_row_base;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint64_t abs_row =
                    s_seg.row_start + static_cast<uint64_t>(local_start + rel);
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                ExtStrRowRawOrFsst sp{};
                if (ReadVNativeRowWithSegDev(src, s_seg, abs_row, sp)) {
                    vf = 1u;
                    uint32_t olen = 0u;
                    bool u = false;
                    bool ovf = false;
                    EvalOp::EvalVarcharMeasure(s_op, sp.ptr, sp.len, olen, u, ovf);
                    if (u) l_err |= kHybridErrUnsup;
                    if (ovf) l_err |= kHybridErrOvf;
                    d_row_len[out_row] = olen;
                    l_bytes += olen;
                } else {
                    d_row_len[out_row] = 0u;
                    l_null = 1u;
                }
            }
            PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <typename EvalOp>
__global__ void HybridUncompWriteVarcharKernel(ExtStrInputDev src,
                                               const HybridSegSlice *__restrict__ d_uncomp,
                                               uint32_t num_uncomp,
                                               typename EvalOp::HostArgs args,
                                               const uint32_t *__restrict__ dst_offsets,
                                               uint8_t *__restrict__ dst_bytes) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    for (uint32_t si = blockIdx.y; si < num_uncomp; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_uncomp[si];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint64_t out_base = s_sl.out_row_base;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            if (rel >= local_count) continue;
            const uint64_t abs_row =
                s_seg.row_start + static_cast<uint64_t>(local_start + rel);
            ExtStrRowRawOrFsst sp{};
            if (!ReadVNativeRowWithSegDev(src, s_seg, abs_row, sp)) continue;
            const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
            EvalOp::EvalVarcharWrite(s_op, sp.ptr, sp.len, dst_bytes + dst_offsets[out_row]);
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Host Runners (I64 / BOOL / VARCHAR) over HybridSegPlanHost
// ---------------------------------------------------------------------------

template <typename EvalOp>
inline int32_t RunHybridVNativeI64Host(const ExtStrInputDev &src,
                                       const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                       typename EvalOp::HostArgs args, uint64_t row_count,
                                       TenzzaColumnView *dst_out, int32_t device_id,
                                       hipStream_t stream) {
    HybridSegPlanHost plan(device_id);
    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedDeviceBuf b_data(device_id), b_val(device_id), b_flags(device_id), b_eres(device_id);
    uint32_t h_flags[2]{0u, 0u};
    StreamSyncGuard guard(stream);

    if (!BuildHybridSegPlanHost(src, vnative, row_count, false, device_id, stream, plan)) {
        return 1; // fallback sentinel
    }
    guard.dirty = true;
    if (!b_data.Alloc(row_count * sizeof(int64_t)) ||
        (!plan.all_valid_no_nulls && !b_val.Alloc(valid_words * sizeof(uint64_t))) ||
        !b_flags.Alloc(8u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 8u, stream)) ||
        (!plan.all_valid_no_nulls &&
         HipFail(hipMemsetAsync(b_val.ptr, 0, valid_words * sizeof(uint64_t), stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_flags = b_flags.As<uint32_t>();
    auto *d_val = plan.all_valid_no_nulls ? nullptr : b_val.As<uint64_t>();

    if (!plan.h_ld.empty()) {
        if (!b_eres.Alloc(static_cast<uint64_t>(plan.ld_total_entries) * sizeof(int64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        HybridLdEvalI64Kernel<EvalOp>
            <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
                src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                static_cast<uint32_t>(plan.h_ld.size()), plan.ld_total_entries, args,
                b_eres.As<int64_t>());
        const dim3 g_ld =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
        HybridLdBroadcastI64Kernel<<<g_ld, kBlockThreads, 0, stream>>>(
            src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_eres.As<int64_t>(),
            b_data.As<int64_t>(), d_val, d_flags);
    }
    if (!plan.h_fsst.empty()) {
        const dim3 g_fs =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_fsst.size()), plan.fsst_max_rows);
        HybridFsstI64Kernel<EvalOp><<<g_fs, kBlockThreads, 0, stream>>>(
            src, plan.d_fsst, static_cast<uint32_t>(plan.h_fsst.size()), args,
            b_data.As<int64_t>(), d_val, d_flags);
    }
    if (!plan.h_uncomp.empty()) {
        const dim3 g_uc =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_uncomp.size()), plan.uncomp_max_rows);
        HybridUncompI64Kernel<EvalOp><<<g_uc, kBlockThreads, 0, stream>>>(
            src, plan.d_uncomp, static_cast<uint32_t>(plan.h_uncomp.size()), args,
            b_data.As<int64_t>(), d_val, d_flags);
    }
    if (!plan.h_null.empty()) {
        const dim3 g_nl =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_null.size()), plan.null_max_rows);
        HybridFillNullSlicesKernel<int64_t><<<g_nl, kBlockThreads, 0, stream>>>(
            plan.d_null, static_cast<uint32_t>(plan.h_null.size()), b_data.As<int64_t>());
    }

    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_flags, d_flags, 8u, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (h_flags[1] != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    dst_out->dtype = TENZZA_DTYPE_I64;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = row_count * sizeof(int64_t);
    dst_out->d_data = b_data.Release();
    if (!plan.all_valid_no_nulls && (h_flags[0] != 0u || !plan.h_null.empty())) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TENZZA_STRING_OK;
}

template <typename EvalOp>
inline int32_t RunHybridVNativeBoolHost(const ExtStrInputDev &src,
                                        const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                        typename EvalOp::HostArgs args, uint64_t row_count,
                                        TenzzaColumnView *dst_out, int32_t device_id,
                                        hipStream_t stream) {
    HybridSegPlanHost plan(device_id);
    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedDeviceBuf b_data(device_id), b_val(device_id), b_flags(device_id), b_eres(device_id),
        b_ld_tiles(device_id), b_uc_tiles(device_id), b_cand_eids(device_id);
    uint32_t h_flags[2]{0u, 0u};
    StreamSyncGuard guard(stream);

    const uint64_t max_ld_bool = std::max<uint64_t>(
        1ULL << 24, std::min<uint64_t>(1ULL << 26, HybridMaxDictMaterializeBytes(device_id)));
    if (!BuildHybridSegPlanHost(src, vnative, row_count, false, device_id, stream, plan,
                                max_ld_bool)) {
        return 1; // fallback sentinel
    }
    guard.dirty = true;

    RegexReqLit req_lit{};
    bool use_swar_prefilter = false;
    if constexpr (HasRegexProgShared<EvalOp>::value) {
        if (args != nullptr &&
            (!plan.h_ld.empty() || !plan.h_uncomp.empty() || !plan.h_fsst.empty())) {
            using ProgT = typename std::remove_cv<
                typename std::remove_pointer<typename EvalOp::HostArgs>::type>::type;
            ProgT h_prog{};
            if (!HipFail(hipMemcpyAsync(&h_prog, args, sizeof(ProgT), hipMemcpyDeviceToHost,
                                        stream)) &&
                !HipFail(hipStreamSynchronize(stream))) {
                if (ExtractRegexReqLitFromProg(h_prog, req_lit) && row_count >= 16384ULL) {
                    use_swar_prefilter = true;
                }
            }
        }
    }

    if (!b_data.Alloc(row_count) ||
        (!plan.all_valid_no_nulls && !b_val.Alloc(valid_words * sizeof(uint64_t))) ||
        !b_flags.Alloc(12u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 12u, stream)) ||
        (!plan.all_valid_no_nulls &&
         HipFail(hipMemsetAsync(b_val.ptr, 0, valid_words * sizeof(uint64_t), stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_flags = b_flags.As<uint32_t>();
    auto *d_cand_cnt = d_flags + 2;
    auto *d_val = plan.all_valid_no_nulls ? nullptr : b_val.As<uint64_t>();

    if (use_swar_prefilter && !plan.h_uncomp.empty()) {
        if (HipFail(hipMemsetAsync(b_data.ptr, 0, row_count, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    auto build_byte_tiles = [&](const std::vector<HybridSegSlice> &slices, bool is_ld_bucket,
                                std::vector<HybridSwarByteTile> &tiles_out) {
        tiles_out.clear();
        const uint32_t min_bytes = (req_lit.icase != 0u) ? 1u : static_cast<uint32_t>(req_lit.len);
        for (uint32_t si = 0u; si < static_cast<uint32_t>(slices.size()); ++si) {
            const auto &seg = vnative->h_segs[slices[si].seg_idx];
            if (!is_ld_bucket && seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT) continue;
            if (is_ld_bucket && seg.num_entries <= 1u) continue;
            if (seg.bytes_len < min_bytes) continue;
            const uint32_t scan_lim =
                (req_lit.icase != 0u) ? seg.bytes_len : (seg.bytes_len - req_lit.len + 1u);
            for (uint32_t off = 0u; off < scan_lim; off += kHybridSwarByteTileSize) {
                const uint32_t cnt =
                    std::min<uint32_t>(kHybridSwarByteTileSize, scan_lim - off);
                tiles_out.push_back(HybridSwarByteTile{si, off, cnt, 0u});
            }
        }
    };

    if (!plan.h_ld.empty()) {
        if (!b_eres.Alloc(static_cast<uint64_t>(plan.ld_total_entries))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        bool ran_ld_swar = false;
        if (use_swar_prefilter) {
            std::vector<HybridSwarByteTile> h_ld_tiles;
            build_byte_tiles(plan.h_ld, true, h_ld_tiles);
            if (!HipFail(hipMemsetAsync(b_eres.ptr, 0, plan.ld_total_entries, stream))) {
                if (h_ld_tiles.empty()) {
                    ran_ld_swar = true;
                } else {
                    const size_t tbytes = h_ld_tiles.size() * sizeof(HybridSwarByteTile);
                    const uint64_t cand_bytes =
                        static_cast<uint64_t>(plan.ld_total_entries) * sizeof(uint32_t);
                    if (b_ld_tiles.Alloc(tbytes) && b_cand_eids.Alloc(cand_bytes) &&
                        !HipFail(hipMemcpyAsync(b_ld_tiles.ptr, h_ld_tiles.data(), tbytes,
                                                hipMemcpyHostToDevice, stream))) {
                        const uint32_t nt = static_cast<uint32_t>(h_ld_tiles.size());
                        const uint32_t tgrid = (nt > kMaxGridBlocks) ? kMaxGridBlocks : nt;
                        if (req_lit.icase != 0u) {
                            HybridSwarPrefilterKernel<true, true><<<tgrid, kBlockThreads, 0, stream>>>(
                                src, plan.d_ld, b_ld_tiles.As<HybridSwarByteTile>(), nt,
                                plan.d_local_weights, req_lit, b_eres.As<uint8_t>());
                        } else {
                            HybridSwarPrefilterKernel<true, false><<<tgrid, kBlockThreads, 0, stream>>>(
                                src, plan.d_ld, b_ld_tiles.As<HybridSwarByteTile>(), nt,
                                plan.d_local_weights, req_lit, b_eres.As<uint8_t>());
                        }
                        const uint32_t c_blocks = static_cast<uint32_t>(std::min<uint64_t>(
                            kMaxGridBlocks,
                            (static_cast<uint64_t>(plan.ld_total_entries) + 4095ULL) / 4096ULL));
                        HybridCompactCandEidsKernel<<<c_blocks, kBlockThreads, 0, stream>>>(
                            b_eres.As<uint8_t>(), plan.ld_total_entries,
                            b_cand_eids.As<uint32_t>(), d_cand_cnt);
                        uint32_t h_cand_cnt = 0u;
                        if (HipFail(hipGetLastError()) ||
                            HipFail(hipMemcpyAsync(&h_cand_cnt, d_cand_cnt, sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            HipFail(hipStreamSynchronize(stream))) {
                            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                        }
                        if (h_cand_cnt > plan.ld_total_entries) h_cand_cnt = plan.ld_total_entries;
                        if (h_cand_cnt == 0u) {
                            b_cand_eids.Reset();
                        } else {
                            HybridLdEvalBoolCompactKernel<EvalOp>
                                <<<GridBlocksFor(h_cand_cnt), kBlockThreads, 0, stream>>>(
                                    src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                                    static_cast<uint32_t>(plan.h_ld.size()),
                                    b_cand_eids.As<uint32_t>(), h_cand_cnt, args,
                                    b_eres.As<uint8_t>());
                        }
                        ran_ld_swar = true;
                    }
                }
            }
        }
        if (!ran_ld_swar) {
            HybridLdEvalBoolKernel<EvalOp>
                <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
                    src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                    static_cast<uint32_t>(plan.h_ld.size()), plan.ld_total_entries, args, req_lit,
                    b_eres.As<uint8_t>());
        }
        const dim3 g_ld =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
        HybridLdBroadcastBoolKernel<<<g_ld, kBlockThreads, 0, stream>>>(
            src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_eres.As<uint8_t>(),
            b_data.As<uint8_t>(), d_val, d_flags);
    }
    if (!plan.h_fsst.empty()) {
        const dim3 g_fs =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_fsst.size()), plan.fsst_max_rows);
        HybridFsstBoolKernel<EvalOp><<<g_fs, kBlockThreads, 0, stream>>>(
            src, plan.d_fsst, static_cast<uint32_t>(plan.h_fsst.size()), args, req_lit,
            b_data.As<uint8_t>(), d_val, d_flags);
    }
    if (!plan.h_uncomp.empty()) {
        const dim3 g_uc =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_uncomp.size()), plan.uncomp_max_rows);
        bool ran_uc_swar = false;
        if (use_swar_prefilter) {
            std::vector<HybridSwarByteTile> h_uc_tiles;
            build_byte_tiles(plan.h_uncomp, false, h_uc_tiles);
            bool tiles_ok = true;
            if (!h_uc_tiles.empty()) {
                const size_t tbytes = h_uc_tiles.size() * sizeof(HybridSwarByteTile);
                if (b_uc_tiles.Alloc(tbytes) &&
                    !HipFail(hipMemcpyAsync(b_uc_tiles.ptr, h_uc_tiles.data(), tbytes,
                                            hipMemcpyHostToDevice, stream))) {
                    const uint32_t nt = static_cast<uint32_t>(h_uc_tiles.size());
                    const uint32_t tgrid = (nt > kMaxGridBlocks) ? kMaxGridBlocks : nt;
                    if (req_lit.icase != 0u) {
                        HybridSwarPrefilterKernel<false, true><<<tgrid, kBlockThreads, 0, stream>>>(
                            src, plan.d_uncomp, b_uc_tiles.As<HybridSwarByteTile>(), nt, nullptr,
                            req_lit, b_data.As<uint8_t>());
                    } else {
                        HybridSwarPrefilterKernel<false, false><<<tgrid, kBlockThreads, 0, stream>>>(
                            src, plan.d_uncomp, b_uc_tiles.As<HybridSwarByteTile>(), nt, nullptr,
                            req_lit, b_data.As<uint8_t>());
                    }
                } else {
                    tiles_ok = false;
                }
            }
            if (tiles_ok) {
                HybridUncompBoolCandidatesKernel<EvalOp><<<g_uc, kBlockThreads, 0, stream>>>(
                    src, plan.d_uncomp, static_cast<uint32_t>(plan.h_uncomp.size()), args, req_lit,
                    b_data.As<uint8_t>(), d_val, d_flags);
                ran_uc_swar = true;
            }
        }
        if (!ran_uc_swar) {
            HybridUncompBoolKernel<EvalOp><<<g_uc, kBlockThreads, 0, stream>>>(
                src, plan.d_uncomp, static_cast<uint32_t>(plan.h_uncomp.size()), args, req_lit,
                b_data.As<uint8_t>(), d_val, d_flags);
        }
    }
    if (!plan.h_null.empty()) {
        const dim3 g_nl =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_null.size()), plan.null_max_rows);
        HybridFillNullSlicesKernel<uint8_t><<<g_nl, kBlockThreads, 0, stream>>>(
            plan.d_null, static_cast<uint32_t>(plan.h_null.size()), b_data.As<uint8_t>());
    }

    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_flags, d_flags, 8u, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (h_flags[1] != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    dst_out->dtype = TENZZA_DTYPE_BOOL;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = row_count;
    dst_out->d_data = b_data.Release();
    if (!plan.all_valid_no_nulls && (h_flags[0] != 0u || !plan.h_null.empty())) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TENZZA_STRING_OK;
}

template <typename EvalOp>
inline int32_t RunHybridVNativeVarcharHost(
    const ExtStrInputDev &src, const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
    typename EvalOp::HostArgs args, uint64_t row_count, TenzzaColumnView *dst_out,
    int32_t device_id, hipStream_t stream) {
    HybridSegPlanHost plan(device_id);
    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedDeviceBuf b_off(device_id), b_len(device_id), b_val(device_id), b_data(device_id),
        b_scan_tmp(device_id), b_meta(device_id), b_elen(device_id), b_eoff(device_id),
        b_eerr(device_id), b_etotal(device_id), b_escan(device_id), b_ebytes(device_id);
    unsigned long long h_etotal = 0ULL;
    struct MetaPod {
        uint32_t flags[2];
        unsigned long long total_bytes;
    } h_meta{};
    StreamSyncGuard guard(stream);

    if (!BuildHybridSegPlanHost(src, vnative, row_count, true, device_id, stream, plan)) {
        return 1; // fallback sentinel
    }
    guard.dirty = true;

    bool use_ld_dict = false;
    if (!plan.h_ld.empty()) {
        const uint32_t n_ent = plan.ld_total_entries;
        size_t escan_bytes = 0u;
        if (b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) &&
            b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) &&
            b_eerr.Alloc(static_cast<uint64_t>(n_ent)) &&
            b_etotal.Alloc(sizeof(unsigned long long)) &&
            !HipFail(hipMemsetAsync(b_etotal.ptr, 0, sizeof(unsigned long long), stream)) &&
            !HipFail(hipMemsetAsync(b_eoff.ptr, 0, sizeof(uint32_t), stream)) &&
            !HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, escan_bytes, b_elen.As<uint32_t>(),
                                                 b_eoff.As<uint32_t>() + 1, n_ent, stream)) &&
            b_escan.Alloc(escan_bytes)) {
            const uint32_t egrid = GridBlocksFor(n_ent);
            HybridLdMeasureVarcharKernel<EvalOp><<<egrid, kBlockThreads, 0, stream>>>(
                src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                static_cast<uint32_t>(plan.h_ld.size()), n_ent, args, b_elen.As<uint32_t>(),
                b_eerr.As<uint8_t>(), b_etotal.As<unsigned long long>());
            if (!HipFail(hipGetLastError()) &&
                !HipFail(tenzza::runtime::prim::InclusiveSum(b_escan.ptr, escan_bytes,
                                                     b_elen.As<uint32_t>(),
                                                     b_eoff.As<uint32_t>() + 1, n_ent, stream)) &&
                !HipFail(hipMemcpyAsync(&h_etotal, b_etotal.ptr, sizeof(unsigned long long),
                                        hipMemcpyDeviceToHost, stream)) &&
                !HipFail(hipStreamSynchronize(stream))) {
                const uint64_t dict_bytes = static_cast<uint64_t>(h_etotal);
                if (dict_bytes <= HybridMaxDictMaterializeBytes(device_id) &&
                    dict_bytes <= kMaxExtOutBytes) {
                    if (dict_bytes == 0ULL) {
                        use_ld_dict = true;
                    } else if (b_ebytes.Alloc(dict_bytes)) {
                        HybridLdWriteVarcharKernel<EvalOp><<<egrid, kBlockThreads, 0, stream>>>(
                            src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                            static_cast<uint32_t>(plan.h_ld.size()), n_ent, args,
                            b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(), b_ebytes.As<uint8_t>());
                        if (!HipFail(hipGetLastError())) {
                            use_ld_dict = true;
                        } else {
                            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                        }
                    }
                }
            } else {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
        }
    }

    if (!b_off.Alloc((row_count + 1ULL) * sizeof(uint32_t)) ||
        !b_len.Alloc(row_count * sizeof(uint32_t)) ||
        (!plan.all_valid_no_nulls && !b_val.Alloc(valid_words * sizeof(uint64_t))) ||
        !b_meta.Alloc(16u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_meta.ptr, 0, 16u, stream)) ||
        HipFail(hipMemsetAsync(b_off.ptr, 0, sizeof(uint32_t), stream)) ||
        (!plan.all_valid_no_nulls &&
         HipFail(hipMemsetAsync(b_val.ptr, 0, valid_words * sizeof(uint64_t), stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_flags = b_meta.As<uint32_t>();
    auto *d_total = reinterpret_cast<unsigned long long *>(d_flags + 2);
    auto *d_val = plan.all_valid_no_nulls ? nullptr : b_val.As<uint64_t>();

    size_t scan_tmp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1,
                                            static_cast<size_t>(row_count), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (!b_scan_tmp.Alloc(scan_tmp_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    if (!plan.h_ld.empty()) {
        const dim3 g_ld =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
        if (use_ld_dict) {
            HybridLdBroadcastVarcharMeasureKernel<<<g_ld, kBlockThreads, 0, stream>>>(
                src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_elen.As<uint32_t>(),
                b_eerr.As<uint8_t>(), b_len.As<uint32_t>(), d_val, d_flags, d_total);
        } else {
            HybridUncompMeasureVarcharKernel<EvalOp><<<g_ld, kBlockThreads, 0, stream>>>(
                src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), args, b_len.As<uint32_t>(),
                d_val, d_flags, d_total);
        }
    }
    if (!plan.h_fsst.empty()) {
        const dim3 g_fs =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_fsst.size()), plan.fsst_max_rows);
        HybridFsstMeasureVarcharKernel<EvalOp><<<g_fs, kBlockThreads, 0, stream>>>(
            src, plan.d_fsst, static_cast<uint32_t>(plan.h_fsst.size()), args, b_len.As<uint32_t>(),
            d_val, d_flags, d_total);
    }
    if (!plan.h_uncomp.empty()) {
        const dim3 g_uc =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_uncomp.size()), plan.uncomp_max_rows);
        HybridUncompMeasureVarcharKernel<EvalOp><<<g_uc, kBlockThreads, 0, stream>>>(
            src, plan.d_uncomp, static_cast<uint32_t>(plan.h_uncomp.size()), args,
            b_len.As<uint32_t>(), d_val, d_flags, d_total);
    }
    if (!plan.h_null.empty()) {
        const dim3 g_nl =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_null.size()), plan.null_max_rows);
        HybridFillNullSlicesKernel<uint32_t><<<g_nl, kBlockThreads, 0, stream>>>(
            plan.d_null, static_cast<uint32_t>(plan.h_null.size()), b_len.As<uint32_t>());
    }

    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(b_scan_tmp.ptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1,
                                            static_cast<size_t>(row_count), stream)) ||
        HipFail(hipMemcpyAsync(&h_meta, b_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if ((h_meta.flags[1] & kHybridErrUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((h_meta.flags[1] & kHybridErrOvf) != 0u) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_bytes);
    if (total_bytes > kMaxExtOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;

    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        if (!plan.h_ld.empty()) {
            const dim3 g_ld =
                HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
            if (use_ld_dict) {
                HybridLdBroadcastVarcharCopyKernel<<<g_ld, kBlockThreads, 0, stream>>>(
                    src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_ebytes.As<uint8_t>(),
                    b_eoff.As<uint32_t>(), b_elen.As<uint32_t>(), b_off.As<uint32_t>(),
                    b_data.As<uint8_t>());
            } else {
                HybridUncompWriteVarcharKernel<EvalOp><<<g_ld, kBlockThreads, 0, stream>>>(
                    src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), args,
                    b_off.As<uint32_t>(), b_data.As<uint8_t>());
            }
        }
        if (!plan.h_fsst.empty()) {
            const dim3 g_fs =
                HybridBucketGrid(static_cast<uint32_t>(plan.h_fsst.size()), plan.fsst_max_rows);
            HybridFsstWriteVarcharKernel<EvalOp><<<g_fs, kBlockThreads, 0, stream>>>(
                src, plan.d_fsst, static_cast<uint32_t>(plan.h_fsst.size()), args,
                b_off.As<uint32_t>(), b_data.As<uint8_t>());
        }
        if (!plan.h_uncomp.empty()) {
            const dim3 g_uc =
                HybridBucketGrid(static_cast<uint32_t>(plan.h_uncomp.size()), plan.uncomp_max_rows);
            HybridUncompWriteVarcharKernel<EvalOp><<<g_uc, kBlockThreads, 0, stream>>>(
                src, plan.d_uncomp, static_cast<uint32_t>(plan.h_uncomp.size()), args,
                b_off.As<uint32_t>(), b_data.As<uint8_t>());
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    guard.dirty = false;
    dst_out->dtype = TENZZA_DTYPE_VARCHAR;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_off.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_len.Release());
    if (!plan.all_valid_no_nulls && (h_meta.flags[0] != 0u || !plan.h_null.empty())) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TENZZA_STRING_OK;
}

} // namespace tenzza::string::ext
