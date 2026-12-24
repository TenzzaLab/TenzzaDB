// SPDX-License-Identifier: Apache-2.0
// Per-segment hybrid SMEM-FSST, VARCHAR materialization kernels, and unified
// I64 / BOOL / VARCHAR host dispatchers over HybridSegPlanHost.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "string/string_hybrid_seg_core.hpp"
#include "string/string_hybrid_long_fsst.hpp"

namespace tenzza::string::ext {

// ---------------------------------------------------------------------------
// Hybrid Per-Segment SMEM-FSST I64 & BOOL Kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool ReadHybridFsstRowDev(const ExtStrInputDev &src,
                                                     const VarcharNativeSegDesc &s_seg,
                                                     const uint64_t *vwords, uint32_t lr,
                                                     const uint8_t *&cptr_out,
                                                     uint32_t &clen_out) {
    cptr_out = nullptr;
    clen_out = 0u;
    if (!tenzza::tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) return false;
    if (s_seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
        if (!src.d_packed || !src.d_offsets || !src.d_bytes) return false;
        const uint32_t code = tenzza::tl::UnpackBitpackedU32(
            src.d_packed + s_seg.packed_off, lr, s_seg.bit_width);
        const auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
            code, s_seg.num_entries, s_seg.empty_code, s_seg.bytes_len,
            src.d_offsets + s_seg.idx_off, src.d_bytes + s_seg.bytes_off);
        if (sp.is_null != 0u) return false;
        if (s_seg.has_symtable && sp.len > 0u && sp.ptr != nullptr) {
            cptr_out = sp.ptr;
            clen_out = sp.len;
        }
        return true;
    }
    if (s_seg.has_symtable && src.d_fsst_coffs && src.d_fsst_clens && src.d_bytes) {
        const uint32_t clen = src.d_fsst_clens[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
        if (clen > 0u) {
            const uint32_t coff = src.d_fsst_coffs[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
            cptr_out = src.d_bytes + s_seg.bytes_off + coff;
            clen_out = clen;
        }
    }
    return true;
}

template <typename EvalOp>
__device__ __noinline__ int64_t EvalHybridFsstLongI64Cold(
    const typename EvalOp::Shared &s_op, const uint8_t *cptr, uint32_t clen,
    const uint64_t *s_fsst_sym, const uint8_t *s_fsst_slen, bool &u) {
    uint8_t dec[kFsstStackBufBytes];
    uint32_t dl = 0u;
    if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec, kFsstStackBufBytes,
                                 dl)) {
        return EvalOp::EvalI64(s_op, dec, dl, u);
    }
    u = true;
    return 0LL;
}

template <typename EvalOp>
__device__ __noinline__ bool EvalHybridFsstLongBoolCold(
    const typename EvalOp::Shared &s_op, const uint8_t *cptr, uint32_t clen,
    const uint64_t *s_fsst_sym, const uint8_t *s_fsst_slen, const RegexMultiReqLit &mreq_lit,
    bool &u) {
    uint8_t dec[kFsstStackBufBytes];
    uint32_t dl = 0u;
    if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec, kFsstStackBufBytes,
                                 dl)) {
        return ContainsAnyReqLitDev(dec, dl, mreq_lit) && EvalOp::EvalBool(s_op, dec, dl, u);
    }
    u = true;
    return false;
}

template <typename EvalOp>
__device__ __noinline__ void EvalHybridFsstLongMeasureCold(
    const typename EvalOp::Shared &s_op, const uint8_t *cptr, uint32_t clen,
    const uint64_t *s_fsst_sym, const uint8_t *s_fsst_slen, uint32_t &olen, bool &u, bool &ovf) {
    uint8_t dec[kFsstStackBufBytes];
    uint32_t dl = 0u;
    if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec, kFsstStackBufBytes,
                                 dl)) {
        EvalOp::EvalVarcharMeasure(s_op, dec, dl, olen, u, ovf);
    } else {
        u = true;
    }
}

template <typename EvalOp>
__device__ __noinline__ void EvalHybridFsstLongWriteCold(
    const typename EvalOp::Shared &s_op, const uint8_t *cptr, uint32_t clen,
    const uint64_t *s_fsst_sym, const uint8_t *s_fsst_slen, uint8_t *dst) {
    uint8_t dec[kFsstStackBufBytes];
    uint32_t dl = 0u;
    if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec, kFsstStackBufBytes,
                                 dl)) {
        EvalOp::EvalVarcharWrite(s_op, dec, dl, dst);
    }
}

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
                const uint8_t *cptr = nullptr;
                uint32_t clen = 0u;
                if (ReadHybridFsstRowDev(src, s_seg, vwords, lr, cptr, clen)) {
                    vf = 1u;
                    bool u = false;
                    if (clen == 0u) {
                        dst_i64[out_row] = EvalOp::EvalI64(s_op, nullptr, 0u, u);
                    } else {
                        uint8_t dec[kFsstFastStackBytes];
                        uint32_t dl = 0u;
                        if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec,
                                                     kFsstFastStackBytes, dl)) {
                            dst_i64[out_row] = EvalOp::EvalI64(s_op, dec, dl, u);
                        } else {
                            dst_i64[out_row] = EvalHybridFsstLongI64Cold<EvalOp>(
                                s_op, cptr, clen, s_fsst_sym, s_fsst_slen, u);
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
                                     RegexMultiReqLit mreq_lit,
                                     uint8_t *__restrict__ dst_bool,
                                     uint64_t *__restrict__ dst_valid,
                                     uint32_t *__restrict__ d_flags) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint64_t s_fsst_sym[256];
    __shared__ uint8_t s_fsst_slen[256];
    __shared__ uint16_t s_sym_mask[256];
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
            const uint64_t sw = src.d_fsst_syms[fbase + tid];
            const uint8_t sl = src.d_fsst_slens[fbase + tid];
            s_fsst_sym[tid] = sw;
            s_fsst_slen[tid] = sl;
            s_sym_mask[tid] = (mreq_lit.count != 0u)
                                  ? HybridFsstComputeMultiSymMaskDev(sw, sl, mreq_lit)
                                  : 0u;
        } else {
            s_fsst_sym[tid] = 0ULL;
            s_fsst_slen[tid] = 0u;
            s_sym_mask[tid] = 0u;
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
                const uint8_t *cptr = nullptr;
                uint32_t clen = 0u;
                if (ReadHybridFsstRowDev(src, s_seg, vwords, lr, cptr, clen)) {
                    vf = 1u;
                    bool u = false;
                    bool hit = false;
                    if (clen == 0u) {
                        hit = ContainsAnyReqLitDev(nullptr, 0u, mreq_lit) &&
                              EvalOp::EvalBool(s_op, nullptr, 0u, u);
                    } else if (HybridFsstMayContainMultiReqLitDev(cptr, clen, s_sym_mask,
                                                                  mreq_lit)) {
                        uint8_t dec[kFsstFastStackBytes];
                        uint32_t dl = 0u;
                        if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec,
                                                     kFsstFastStackBytes, dl)) {
                            hit = ContainsAnyReqLitDev(dec, dl, mreq_lit) &&
                                  EvalOp::EvalBool(s_op, dec, dl, u);
                        } else {
                            hit = EvalHybridFsstLongBoolCold<EvalOp>(
                                s_op, cptr, clen, s_fsst_sym, s_fsst_slen, mreq_lit, u);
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

template <typename EvalOp, bool HasDictFsst = false>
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
    __shared__ uint64_t s_fsst_sym[HasDictFsst ? 256u : 1u];
    __shared__ uint8_t s_fsst_slen[HasDictFsst ? 256u : 1u];
    __shared__ uint32_t s_fsst_loaded_seg;
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    if constexpr (HasDictFsst) {
        if (tid == 0u) s_fsst_loaded_seg = 0xFFFFFFFFu;
        __syncthreads();
    } else {
        (void)s_fsst_sym;
        (void)s_fsst_slen;
        (void)s_fsst_loaded_seg;
    }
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
        if constexpr (HasDictFsst) {
            if (s_same_seg != 0u && s_seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST &&
                s_seg.has_symtable != 0u && s_seg.fsst_seg_id != 0xFFFFFFFFu &&
                s_seg.fsst_seg_id != s_fsst_loaded_seg && src.d_fsst_syms != nullptr &&
                src.d_fsst_slens != nullptr) {
                const uint64_t fbase = static_cast<uint64_t>(s_seg.fsst_seg_id) * 256ULL;
                s_fsst_sym[tid] = src.d_fsst_syms[fbase + tid];
                s_fsst_slen[tid] = src.d_fsst_slens[fbase + tid];
                __syncthreads();
                if (tid == 0u) s_fsst_loaded_seg = s_seg.fsst_seg_id;
                __syncthreads();
            }
        }
        const uint32_t eid = base + tid;
        if (eid < total_entries) {
            const uint8_t *ptr = nullptr;
            uint32_t len = 0u;
            bool is_fsst = false;
            uint32_t fsid = 0xFFFFFFFFu;
            const bool ok =
                (s_same_seg != 0u)
                    ? ReadHybridLdEntryWithSegExDev(src, s_seg, d_local_weights, eid - s_ebase, ptr,
                                                    len, is_fsst, fsid)
                    : ReadHybridLdEntryExDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld,
                                             eid, ptr, len, is_fsst, fsid);
            if (ok) {
                uint32_t olen = 0u;
                bool u = false, ovf = false;
                if constexpr (HasDictFsst) {
                    if (is_fsst) {
                        const uint64_t *sym =
                            (s_same_seg != 0u && s_fsst_loaded_seg == fsid)
                                ? s_fsst_sym
                                : (src.d_fsst_syms + static_cast<uint64_t>(fsid) * 256ULL);
                        const uint8_t *slen =
                            (s_same_seg != 0u && s_fsst_loaded_seg == fsid)
                                ? s_fsst_slen
                                : (src.d_fsst_slens + static_cast<uint64_t>(fsid) * 256ULL);
                        uint8_t dec[kFsstFastStackBytes];
                        uint32_t dl = 0u;
                        if (FsstDecompressBoundedDev(ptr, len, sym, slen, dec, kFsstFastStackBytes,
                                                     dl)) {
                            EvalOp::EvalVarcharMeasure(s_op, dec, dl, olen, u, ovf);
                        } else {
                            d_entry_err[eid] = kHybridErrFsstLong;
                            d_entry_len[eid] = 0u;
                            atomicAdd(d_total_bytes + 1, 1ULL);
                            continue;
                        }
                    } else {
                        EvalOp::EvalVarcharMeasure(s_op, ptr, len, olen, u, ovf);
                    }
                } else {
                    EvalOp::EvalVarcharMeasure(s_op, ptr, len, olen, u, ovf);
                }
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

template <typename EvalOp, bool HasDictFsst = false>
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
    __shared__ uint64_t s_fsst_sym[HasDictFsst ? 256u : 1u];
    __shared__ uint8_t s_fsst_slen[HasDictFsst ? 256u : 1u];
    __shared__ uint32_t s_fsst_loaded_seg;
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    if constexpr (HasDictFsst) {
        if (tid == 0u) s_fsst_loaded_seg = 0xFFFFFFFFu;
        __syncthreads();
    } else {
        (void)s_fsst_sym;
        (void)s_fsst_slen;
        (void)s_fsst_loaded_seg;
    }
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
        if constexpr (HasDictFsst) {
            if (s_same_seg != 0u && s_seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST &&
                s_seg.has_symtable != 0u && s_seg.fsst_seg_id != 0xFFFFFFFFu &&
                s_seg.fsst_seg_id != s_fsst_loaded_seg && src.d_fsst_syms != nullptr &&
                src.d_fsst_slens != nullptr) {
                const uint64_t fbase = static_cast<uint64_t>(s_seg.fsst_seg_id) * 256ULL;
                s_fsst_sym[tid] = src.d_fsst_syms[fbase + tid];
                s_fsst_slen[tid] = src.d_fsst_slens[fbase + tid];
                __syncthreads();
                if (tid == 0u) s_fsst_loaded_seg = s_seg.fsst_seg_id;
                __syncthreads();
            }
        }
        const uint32_t eid = base + tid;
        if (eid < total_entries && d_entry_err[eid] == 0u) {
            const uint8_t *ptr = nullptr;
            uint32_t len = 0u;
            bool is_fsst = false;
            uint32_t fsid = 0xFFFFFFFFu;
            const bool ok =
                (s_same_seg != 0u)
                    ? ReadHybridLdEntryWithSegExDev(src, s_seg, d_local_weights, eid - s_ebase, ptr,
                                                    len, is_fsst, fsid)
                    : ReadHybridLdEntryExDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld,
                                             eid, ptr, len, is_fsst, fsid);
            if (ok) {
                uint8_t *dst = d_entry_bytes + d_entry_off[eid];
                if constexpr (HasDictFsst) {
                    if (is_fsst) {
                        const uint64_t *sym =
                            (s_same_seg != 0u && s_fsst_loaded_seg == fsid)
                                ? s_fsst_sym
                                : (src.d_fsst_syms + static_cast<uint64_t>(fsid) * 256ULL);
                        const uint8_t *slen =
                            (s_same_seg != 0u && s_fsst_loaded_seg == fsid)
                                ? s_fsst_slen
                                : (src.d_fsst_slens + static_cast<uint64_t>(fsid) * 256ULL);
                        uint8_t dec[kFsstFastStackBytes];
                        uint32_t dl = 0u;
                        if (FsstDecompressBoundedDev(ptr, len, sym, slen, dec, kFsstFastStackBytes,
                                                     dl)) {
                            EvalOp::EvalVarcharWrite(s_op, dec, dl, dst);
                        }
                    } else {
                        EvalOp::EvalVarcharWrite(s_op, ptr, len, dst);
                    }
                } else {
                    EvalOp::EvalVarcharWrite(s_op, ptr, len, dst);
                }
            }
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
                const uint8_t *cptr = nullptr;
                uint32_t clen = 0u;
                if (ReadHybridFsstRowDev(src, s_seg, vwords, lr, cptr, clen)) {
                    vf = 1u;
                    uint32_t olen = 0u;
                    bool u = false;
                    bool ovf = false;
                    if (clen == 0u) {
                        EvalOp::EvalVarcharMeasure(s_op, nullptr, 0u, olen, u, ovf);
                    } else {
                        uint8_t dec[kFsstFastStackBytes];
                        uint32_t dl = 0u;
                        if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec,
                                                     kFsstFastStackBytes, dl)) {
                            EvalOp::EvalVarcharMeasure(s_op, dec, dl, olen, u, ovf);
                        } else {
                            EvalHybridFsstLongMeasureCold<EvalOp>(
                                s_op, cptr, clen, s_fsst_sym, s_fsst_slen, olen, u, ovf);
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
            const uint8_t *cptr = nullptr;
            uint32_t clen = 0u;
            if (!ReadHybridFsstRowDev(src, s_seg, vwords, lr, cptr, clen)) continue;
            const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
            uint8_t *dst = dst_bytes + dst_offsets[out_row];
            if (clen == 0u) {
                EvalOp::EvalVarcharWrite(s_op, nullptr, 0u, dst);
            } else {
                uint8_t dec[kFsstFastStackBytes];
                uint32_t dl = 0u;
                if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec,
                                             kFsstFastStackBytes, dl)) {
                    EvalOp::EvalVarcharWrite(s_op, dec, dl, dst);
                } else {
                    EvalHybridFsstLongWriteCold<EvalOp>(s_op, cptr, clen, s_fsst_sym, s_fsst_slen,
                                                        dst);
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
    ScopedDeviceBuf b_data(device_id, stream), b_val(device_id, stream),
        b_flags(device_id, stream), b_eres(device_id, stream);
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
        if (plan.ld_has_dict_fsst) {
            HybridLdEvalI64Kernel<EvalOp, true>
                <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
                    src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                    static_cast<uint32_t>(plan.h_ld.size()), plan.ld_total_entries, args,
                    b_eres.As<int64_t>());
        } else {
            HybridLdEvalI64Kernel<EvalOp, false>
                <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
                    src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                    static_cast<uint32_t>(plan.h_ld.size()), plan.ld_total_entries, args,
                    b_eres.As<int64_t>());
        }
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
    if ((h_flags[1] & kHybridErrUnsup) != 0u) {
        guard.dirty = false;
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    if ((h_flags[1] & kHybridErrFsstLong) != 0u && !plan.h_ld.empty() && plan.ld_has_dict_fsst) {
        uint32_t total_long = 0u;
        const int32_t lrc = RunHybridLdLongBatchedHost<int64_t>(
            src, plan, b_eres.As<int64_t>(), kHybridEntryFsstLongI64, device_id, stream,
            [&](uint32_t bcnt, const uint32_t *d_beids, const uint64_t *d_boffs,
                const uint64_t *d_blens, const uint8_t *d_bdec) -> int32_t {
                HybridLdEvalLongI64Kernel<EvalOp>
                    <<<GridBlocksFor(bcnt), kBlockThreads, 0, stream>>>(
                        bcnt, d_beids, d_boffs, d_blens, d_bdec, args, b_eres.As<int64_t>());
                return HipFail(hipGetLastError()) ? TENZZA_STRING_ERR_KERNEL_LAUNCH
                                                  : TENZZA_STRING_OK;
            },
            total_long);
        if (lrc != TENZZA_STRING_OK) return lrc;
        if (total_long > 0u) {
            const uint32_t zero_err = 0u;
            if (tenzza::runtime::StageH2DAsync(d_flags + 1, &zero_err, sizeof(uint32_t), device_id,
                                               stream) != TENZZA_PRIM_OK) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            const dim3 g_ld =
                HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
            HybridLdBroadcastI64Kernel<<<g_ld, kBlockThreads, 0, stream>>>(
                src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_eres.As<int64_t>(),
                b_data.As<int64_t>(), d_val, d_flags);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_flags, d_flags, 8u, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
        }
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
                                        hipStream_t stream,
                                        const RegexMultiReqLit *preset_mreq_lit = nullptr) {
    HybridSegPlanHost plan(device_id);
    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedDeviceBuf b_data(device_id, stream), b_val(device_id, stream),
        b_flags(device_id, stream), b_eres(device_id, stream), b_ld_tiles(device_id, stream),
        b_uc_tiles(device_id, stream), b_cand_eids(device_id, stream);
    uint32_t h_flags[2]{0u, 0u};
    StreamSyncGuard guard(stream);

    const uint64_t max_ld_bool = std::max<uint64_t>(
        1ULL << 24, std::min<uint64_t>(1ULL << 26, HybridMaxDictMaterializeBytes(device_id)));
    if (!BuildHybridSegPlanHost(src, vnative, row_count, false, device_id, stream, plan,
                                max_ld_bool)) {
        return 1; // fallback sentinel
    }
    guard.dirty = true;

    RegexMultiReqLit mreq_lit{};
    RegexReqLit req_lit{};
    bool use_swar_prefilter = false;
    if (preset_mreq_lit != nullptr && preset_mreq_lit->count > 0u) {
        mreq_lit = *preset_mreq_lit;
        if (mreq_lit.count == 1u) {
            req_lit = mreq_lit.lits[0];
            if (row_count >= 16384ULL) use_swar_prefilter = true;
        }
    } else if constexpr (HasRegexProgShared<EvalOp>::value) {
        if (args != nullptr &&
            (!plan.h_ld.empty() || !plan.h_uncomp.empty() || !plan.h_fsst.empty())) {
            using ProgT = typename std::remove_cv<
                typename std::remove_pointer<typename EvalOp::HostArgs>::type>::type;
            ProgT h_prog{};
            if (!HipFail(hipMemcpyAsync(&h_prog, args, sizeof(ProgT), hipMemcpyDeviceToHost,
                                        stream)) &&
                !HipFail(hipStreamSynchronize(stream))) {
                if (ExtractRegexMultiReqLitFromProg(h_prog, mreq_lit)) {
                    if (mreq_lit.count == 1u) {
                        req_lit = mreq_lit.lits[0];
                        if (row_count >= 16384ULL) use_swar_prefilter = true;
                    }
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
        if (use_swar_prefilter && !plan.ld_has_dict_fsst) {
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
                        tenzza::runtime::StageH2DAsync(b_ld_tiles.ptr, h_ld_tiles.data(), tbytes,
                                                       device_id, stream) == TENZZA_PRIM_OK) {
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
            if (plan.ld_has_dict_fsst) {
                HybridLdEvalBoolKernel<EvalOp, true>
                    <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
                        src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                        static_cast<uint32_t>(plan.h_ld.size()), plan.ld_total_entries, args,
                        mreq_lit, b_eres.As<uint8_t>());
            } else {
                HybridLdEvalBoolKernel<EvalOp, false>
                    <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
                        src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                        static_cast<uint32_t>(plan.h_ld.size()), plan.ld_total_entries, args,
                        mreq_lit, b_eres.As<uint8_t>());
            }
        }
        const dim3 g_ld =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
        HybridLdBroadcastBoolKernel<<<g_ld, kBlockThreads, 0, stream>>>(
            src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_eres.As<uint8_t>(),
            b_data.As<uint8_t>(), d_val, d_flags);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (!plan.h_fsst.empty()) {
        const dim3 g_fs =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_fsst.size()), plan.fsst_max_rows);
        HybridFsstBoolKernel<EvalOp><<<g_fs, kBlockThreads, 0, stream>>>(
            src, plan.d_fsst, static_cast<uint32_t>(plan.h_fsst.size()), args, mreq_lit,
            b_data.As<uint8_t>(), d_val, d_flags);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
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
                    tenzza::runtime::StageH2DAsync(b_uc_tiles.ptr, h_uc_tiles.data(), tbytes,
                                                   device_id, stream) == TENZZA_PRIM_OK) {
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
    if ((h_flags[1] & kHybridErrUnsup) != 0u) {
        guard.dirty = false;
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    if ((h_flags[1] & kHybridErrFsstLong) != 0u && !plan.h_ld.empty() && plan.ld_has_dict_fsst) {
        uint32_t total_long = 0u;
        const int32_t lrc = RunHybridLdLongBatchedHost<uint8_t>(
            src, plan, b_eres.As<uint8_t>(), kHybridEntryFsstLongBool, device_id, stream,
            [&](uint32_t bcnt, const uint32_t *d_beids, const uint64_t *d_boffs,
                const uint64_t *d_blens, const uint8_t *d_bdec) -> int32_t {
                HybridLdEvalLongBoolKernel<EvalOp>
                    <<<GridBlocksFor(bcnt), kBlockThreads, 0, stream>>>(
                        bcnt, d_beids, d_boffs, d_blens, d_bdec, args, mreq_lit,
                        b_eres.As<uint8_t>());
                return HipFail(hipGetLastError()) ? TENZZA_STRING_ERR_KERNEL_LAUNCH
                                                  : TENZZA_STRING_OK;
            },
            total_long);
        if (lrc != TENZZA_STRING_OK) return lrc;
        if (total_long > 0u) {
            const uint32_t zero_err = 0u;
            if (tenzza::runtime::StageH2DAsync(d_flags + 1, &zero_err, sizeof(uint32_t), device_id,
                                               stream) != TENZZA_PRIM_OK) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            const dim3 g_ld =
                HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
            HybridLdBroadcastBoolKernel<<<g_ld, kBlockThreads, 0, stream>>>(
                src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_eres.As<uint8_t>(),
                b_data.As<uint8_t>(), d_val, d_flags);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_flags, d_flags, 8u, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
        }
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
    ScopedDeviceBuf b_off(device_id, stream), b_len(device_id, stream), b_val(device_id, stream),
        b_data(device_id, stream), b_scan_tmp(device_id, stream), b_meta(device_id, stream),
        b_elen(device_id, stream), b_eoff(device_id, stream), b_eerr(device_id, stream),
        b_etotal(device_id, stream), b_escan(device_id, stream), b_ebytes(device_id, stream),
        b_ld_fb(device_id, stream);
    std::vector<HybridSegSlice> h_ld_fb_uncomp;
    std::vector<HybridSegSlice> h_ld_fb_fsst;
    uint32_t ld_fb_uncomp_max = 0u;
    uint32_t ld_fb_fsst_max = 0u;
    const HybridSegSlice *d_ld_fb_uncomp = nullptr;
    const HybridSegSlice *d_ld_fb_fsst = nullptr;
    unsigned long long h_etotal[2]{0ULL, 0ULL};
    HybridLongFsstIndex lidx_vc(device_id, stream);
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
            b_etotal.Alloc(2u * sizeof(unsigned long long)) &&
            !HipFail(hipMemsetAsync(b_etotal.ptr, 0, 2u * sizeof(unsigned long long), stream)) &&
            !HipFail(hipMemsetAsync(b_eoff.ptr, 0, sizeof(uint32_t), stream)) &&
            !HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, escan_bytes, b_elen.As<uint32_t>(),
                                                 b_eoff.As<uint32_t>() + 1, n_ent, stream)) &&
            b_escan.Alloc(escan_bytes)) {
            const uint32_t egrid = GridBlocksFor(n_ent);
            if (plan.ld_has_dict_fsst) {
                HybridLdMeasureVarcharKernel<EvalOp, true><<<egrid, kBlockThreads, 0, stream>>>(
                    src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                    static_cast<uint32_t>(plan.h_ld.size()), n_ent, args, b_elen.As<uint32_t>(),
                    b_eerr.As<uint8_t>(), b_etotal.As<unsigned long long>());
            } else {
                HybridLdMeasureVarcharKernel<EvalOp, false><<<egrid, kBlockThreads, 0, stream>>>(
                    src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                    static_cast<uint32_t>(plan.h_ld.size()), n_ent, args, b_elen.As<uint32_t>(),
                    b_eerr.As<uint8_t>(), b_etotal.As<unsigned long long>());
            }
            if (!HipFail(hipGetLastError()) &&
                !HipFail(hipMemcpyAsync(h_etotal, b_etotal.ptr, 2u * sizeof(unsigned long long),
                                        hipMemcpyDeviceToHost, stream)) &&
                !HipFail(hipStreamSynchronize(stream))) {
                if (h_etotal[1] > 0ULL && plan.ld_has_dict_fsst) {
                    const int32_t lrc = CollectHybridLdLongIndexHost<uint8_t>(
                        src, plan, b_eerr.As<uint8_t>(), kHybridErrFsstLong, device_id, stream,
                        lidx_vc);
                    if (lrc != TENZZA_STRING_OK) return lrc;
                    if (lidx_vc.count > 0u) {
                        const int32_t mrc = ForEachHybridLdLongBatchHost(
                            src, plan, lidx_vc, stream,
                            [&](uint32_t bcnt, const uint32_t *d_beids, const uint64_t *d_boffs,
                                const uint64_t *d_blens, const uint8_t *d_bdec) -> int32_t {
                                HybridLdMeasureLongVarcharKernel<EvalOp>
                                    <<<GridBlocksFor(bcnt), kBlockThreads, 0, stream>>>(
                                        bcnt, d_beids, d_boffs, d_blens, d_bdec, args,
                                        b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(),
                                        b_etotal.As<unsigned long long>());
                                return HipFail(hipGetLastError()) ? TENZZA_STRING_ERR_KERNEL_LAUNCH
                                                                  : TENZZA_STRING_OK;
                            });
                        if (mrc != TENZZA_STRING_OK) return mrc;
                        if (HipFail(hipMemcpyAsync(h_etotal, b_etotal.ptr,
                                                   sizeof(unsigned long long),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            HipFail(hipStreamSynchronize(stream))) {
                            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                        }
                    }
                }
                if (HipFail(tenzza::runtime::prim::InclusiveSum(b_escan.ptr, escan_bytes,
                                                        b_elen.As<uint32_t>(),
                                                        b_eoff.As<uint32_t>() + 1, n_ent,
                                                        stream))) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
                const uint64_t dict_bytes = static_cast<uint64_t>(h_etotal[0]);
                if (dict_bytes <= HybridMaxDictMaterializeBytes(device_id) &&
                    dict_bytes <= kMaxExtOutBytes) {
                    if (dict_bytes == 0ULL) {
                        use_ld_dict = true;
                    } else if (b_ebytes.Alloc(dict_bytes)) {
                        if (plan.ld_has_dict_fsst) {
                            HybridLdWriteVarcharKernel<EvalOp, true>
                                <<<egrid, kBlockThreads, 0, stream>>>(
                                    src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                                    static_cast<uint32_t>(plan.h_ld.size()), n_ent, args,
                                    b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                    b_ebytes.As<uint8_t>());
                            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                            if (lidx_vc.count > 0u) {
                                const int32_t wrc = ForEachHybridLdLongBatchHost(
                                    src, plan, lidx_vc, stream,
                                    [&](uint32_t bcnt, const uint32_t *d_beids,
                                        const uint64_t *d_boffs, const uint64_t *d_blens,
                                        const uint8_t *d_bdec) -> int32_t {
                                        HybridLdWriteLongVarcharKernel<EvalOp>
                                            <<<GridBlocksFor(bcnt), kBlockThreads, 0, stream>>>(
                                                bcnt, d_beids, d_boffs, d_blens, d_bdec, args,
                                                b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                                b_ebytes.As<uint8_t>());
                                        return HipFail(hipGetLastError())
                                                   ? TENZZA_STRING_ERR_KERNEL_LAUNCH
                                                   : TENZZA_STRING_OK;
                                    });
                                if (wrc != TENZZA_STRING_OK) return wrc;
                            }
                        } else {
                            HybridLdWriteVarcharKernel<EvalOp, false>
                                <<<egrid, kBlockThreads, 0, stream>>>(
                                    src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                                    static_cast<uint32_t>(plan.h_ld.size()), n_ent, args,
                                    b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                    b_ebytes.As<uint8_t>());
                        }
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
        if (!use_ld_dict && plan.ld_has_dict_fsst) {
            for (const auto &sl : plan.h_ld) {
                if (vnative->h_segs[sl.seg_idx].encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
                    h_ld_fb_fsst.push_back(sl);
                    if (sl.local_count > ld_fb_fsst_max) ld_fb_fsst_max = sl.local_count;
                } else {
                    h_ld_fb_uncomp.push_back(sl);
                    if (sl.local_count > ld_fb_uncomp_max) ld_fb_uncomp_max = sl.local_count;
                }
            }
            const size_t sz_u = h_ld_fb_uncomp.size() * sizeof(HybridSegSlice);
            const size_t sz_f = h_ld_fb_fsst.size() * sizeof(HybridSegSlice);
            const size_t off_f = (sz_u + 15u) & ~15u;
            const size_t tot_fb = off_f + sz_f;
            if (tot_fb > 0u) {
                std::vector<uint8_t> h_fb(tot_fb, 0u);
                if (sz_u > 0u) std::memcpy(h_fb.data(), h_ld_fb_uncomp.data(), sz_u);
                if (sz_f > 0u) std::memcpy(h_fb.data() + off_f, h_ld_fb_fsst.data(), sz_f);
                if (!b_ld_fb.Alloc(tot_fb)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
                if (tenzza::runtime::StageH2DAsync(b_ld_fb.ptr, h_fb.data(), tot_fb, device_id,
                                                   stream) != TENZZA_PRIM_OK) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
                const auto *fb_base = static_cast<const uint8_t *>(b_ld_fb.ptr);
                if (sz_u > 0u) d_ld_fb_uncomp = reinterpret_cast<const HybridSegSlice *>(fb_base);
                if (sz_f > 0u) {
                    d_ld_fb_fsst = reinterpret_cast<const HybridSegSlice *>(fb_base + off_f);
                }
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
        if (use_ld_dict) {
            const dim3 g_ld =
                HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
            HybridLdBroadcastVarcharMeasureKernel<<<g_ld, kBlockThreads, 0, stream>>>(
                src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_elen.As<uint32_t>(),
                b_eerr.As<uint8_t>(), b_len.As<uint32_t>(), d_val, d_flags, d_total);
        } else if (plan.ld_has_dict_fsst) {
            if (!h_ld_fb_uncomp.empty()) {
                const dim3 g_u =
                    HybridBucketGrid(static_cast<uint32_t>(h_ld_fb_uncomp.size()), ld_fb_uncomp_max);
                HybridUncompMeasureVarcharKernel<EvalOp><<<g_u, kBlockThreads, 0, stream>>>(
                    src, d_ld_fb_uncomp, static_cast<uint32_t>(h_ld_fb_uncomp.size()), args,
                    b_len.As<uint32_t>(), d_val, d_flags, d_total);
            }
            if (!h_ld_fb_fsst.empty()) {
                const dim3 g_f =
                    HybridBucketGrid(static_cast<uint32_t>(h_ld_fb_fsst.size()), ld_fb_fsst_max);
                HybridFsstMeasureVarcharKernel<EvalOp><<<g_f, kBlockThreads, 0, stream>>>(
                    src, d_ld_fb_fsst, static_cast<uint32_t>(h_ld_fb_fsst.size()), args,
                    b_len.As<uint32_t>(), d_val, d_flags, d_total);
            }
        } else {
            const dim3 g_ld =
                HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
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
            if (use_ld_dict) {
                const dim3 g_ld =
                    HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
                HybridLdBroadcastVarcharCopyKernel<<<g_ld, kBlockThreads, 0, stream>>>(
                    src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_ebytes.As<uint8_t>(),
                    b_eoff.As<uint32_t>(), b_elen.As<uint32_t>(), b_off.As<uint32_t>(),
                    b_data.As<uint8_t>());
            } else if (plan.ld_has_dict_fsst) {
                if (!h_ld_fb_uncomp.empty()) {
                    const dim3 g_u = HybridBucketGrid(
                        static_cast<uint32_t>(h_ld_fb_uncomp.size()), ld_fb_uncomp_max);
                    HybridUncompWriteVarcharKernel<EvalOp><<<g_u, kBlockThreads, 0, stream>>>(
                        src, d_ld_fb_uncomp, static_cast<uint32_t>(h_ld_fb_uncomp.size()), args,
                        b_off.As<uint32_t>(), b_data.As<uint8_t>());
                }
                if (!h_ld_fb_fsst.empty()) {
                    const dim3 g_f = HybridBucketGrid(
                        static_cast<uint32_t>(h_ld_fb_fsst.size()), ld_fb_fsst_max);
                    HybridFsstWriteVarcharKernel<EvalOp><<<g_f, kBlockThreads, 0, stream>>>(
                        src, d_ld_fb_fsst, static_cast<uint32_t>(h_ld_fb_fsst.size()), args,
                        b_off.As<uint32_t>(), b_data.As<uint8_t>());
                }
            } else {
                const dim3 g_ld =
                    HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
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
