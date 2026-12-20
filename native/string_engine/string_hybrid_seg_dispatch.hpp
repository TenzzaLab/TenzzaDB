// SPDX-License-Identifier: Apache-2.0
// Per-segment hybrid LocalDict + SMEM-FSST + Uncompressed + All-Null GPU string dispatch.
// Shared by string_dict_ops.hpp (fused chains) and string_regexp_replace.hpp (regex ops).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero warp-size assumptions).
#pragma once

#include "runtime/gpu_device_profile.hpp"
#include "string_engine/string_extended_ops_common.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace tqex_string_ext {

constexpr int64_t kHybridEntryUnsupI64 = -1LL;
constexpr uint8_t kHybridEntryUnsupBool = 2u;
constexpr uint8_t kHybridErrUnsup = 1u;
constexpr uint8_t kHybridErrOvf = 2u;

inline size_t HybridMaxDictMaterializeBytes(int32_t device_id) {
    const auto prof = tqex_hw::GetGpuDeviceProfile(device_id);
    const size_t cap_by_vram =
        (prof.total_vram_bytes > 0u) ? (prof.total_vram_bytes / 32u) : (128ULL << 20);
    return std::min<size_t>(256ULL << 20, std::max<size_t>(16ULL << 20, cap_by_vram));
}

struct HybridSegSlice {
    uint32_t seg_idx = 0u;
    uint32_t local_start = 0u;
    uint32_t local_count = 0u;
    uint32_t entry_base = 0u;
    uint64_t out_row_base = 0ULL;
};

struct HybridSegPlanHost {
    bool active = false;
    std::vector<HybridSegSlice> h_ld;
    std::vector<HybridSegSlice> h_fsst;
    std::vector<HybridSegSlice> h_uncomp;
    std::vector<HybridSegSlice> h_null;
    std::vector<uint32_t> h_ld_entry_base;
    std::vector<uint8_t> h_stage_bytes;
    uint32_t ld_total_entries = 0u;
    uint32_t ld_max_rows = 0u;
    uint32_t fsst_max_rows = 0u;
    uint32_t uncomp_max_rows = 0u;
    uint32_t null_max_rows = 0u;
    ScopedTcrBuf d_buf;
    const HybridSegSlice *d_ld = nullptr;
    const HybridSegSlice *d_fsst = nullptr;
    const HybridSegSlice *d_uncomp = nullptr;
    const HybridSegSlice *d_null = nullptr;
    const uint32_t *d_ld_entry_base = nullptr;
    const uint32_t *d_local_weights = nullptr;

    explicit HybridSegPlanHost(int32_t dev_id = 0) : d_buf(dev_id) {}
};

inline dim3 HybridBucketGrid(uint32_t num_slices, uint32_t max_local_count) {
    if (num_slices == 0u || max_local_count == 0u) return dim3(0u, 0u, 1u);
    const uint32_t grid_y = std::min<uint32_t>(num_slices, 4096u);
    const uint32_t max_tiles = (max_local_count + kBlockThreads - 1u) / kBlockThreads;
    const uint32_t target_x = (grid_y >= 512u) ? 4u : ((grid_y >= 64u) ? 16u : 128u);
    const uint32_t grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(max_tiles, target_x));
    return dim3(grid_x, grid_y, 1u);
}

inline bool BuildHybridSegPlanHost(const ExtStrInputDev &src,
                                   const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                   uint64_t eff_rows, bool strict_ld_ratio_2x,
                                   int32_t device_id, hipStream_t stream,
                                   HybridSegPlanHost &out) {
    out = HybridSegPlanHost(device_id);
    if (eff_rows == 0ULL || !vnative || vnative->num_segs == 0u ||
        vnative->h_segs.size() != vnative->num_segs ||
        (src.kind != kInVNativeNoFsst && src.kind != kInVNativeFsst)) {
        return false;
    }

    const uint64_t r_start = src.row_offset;
    const uint64_t r_end = src.row_offset + eff_rows;
    uint32_t seg_lo = 0u;
    while (seg_lo < vnative->num_segs &&
           vnative->h_segs[seg_lo].row_start +
                   static_cast<uint64_t>(vnative->h_segs[seg_lo].row_count) <=
               r_start) {
        ++seg_lo;
    }

    uint64_t covered = 0ULL;
    uint64_t ld_entries_acc = 0ULL;
    for (uint32_t si = seg_lo; si < vnative->num_segs && vnative->h_segs[si].row_start < r_end;
         ++si) {
        const VarcharNativeSegDesc &seg = vnative->h_segs[si];
        const uint64_t s_lo = std::max<uint64_t>(r_start, seg.row_start);
        const uint64_t s_hi =
            std::min<uint64_t>(r_end, seg.row_start + static_cast<uint64_t>(seg.row_count));
        if (s_hi <= s_lo) continue;
        HybridSegSlice sl{};
        sl.seg_idx = si;
        sl.local_start = static_cast<uint32_t>(s_lo - seg.row_start);
        sl.local_count = static_cast<uint32_t>(s_hi - s_lo);
        sl.out_row_base = s_lo - r_start;
        covered += static_cast<uint64_t>(sl.local_count);

        if (seg.valid_kind == TQEX_VALID_ALL_NULL) {
            out.h_null.push_back(sl);
            if (sl.local_count > out.null_max_rows) out.null_max_rows = sl.local_count;
            continue;
        }
        if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            const uint64_t nent = static_cast<uint64_t>(seg.num_entries);
            const bool ratio_ok = strict_ld_ratio_2x
                                      ? (nent > 0ULL && nent * 2ULL <= sl.local_count)
                                      : (nent > 0ULL && nent < sl.local_count);
            if (ratio_ok && ld_entries_acc + nent <= (1ULL << 24)) {
                sl.entry_base = static_cast<uint32_t>(ld_entries_acc);
                out.h_ld_entry_base.push_back(sl.entry_base);
                ld_entries_acc += nent;
                out.h_ld.push_back(sl);
                if (sl.local_count > out.ld_max_rows) out.ld_max_rows = sl.local_count;
                continue;
            }
            out.h_uncomp.push_back(sl);
            if (sl.local_count > out.uncomp_max_rows) out.uncomp_max_rows = sl.local_count;
            continue;
        }
        if (seg.encoding == TQEX_VNATIVE_SEG_FSST) {
            out.h_fsst.push_back(sl);
            if (sl.local_count > out.fsst_max_rows) out.fsst_max_rows = sl.local_count;
            continue;
        }
        out.h_uncomp.push_back(sl);
        if (sl.local_count > out.uncomp_max_rows) out.uncomp_max_rows = sl.local_count;
    }

    if (covered != eff_rows) return false;
    out.ld_total_entries = static_cast<uint32_t>(ld_entries_acc);
    if (!out.h_ld.empty()) out.h_ld_entry_base.push_back(out.ld_total_entries);
    out.d_local_weights = vnative->d_local_weights;

    auto align16 = [](size_t x) -> size_t { return (x + 15u) & ~15u; };
    const size_t off_ld = 0u;
    const size_t sz_ld = out.h_ld.size() * sizeof(HybridSegSlice);
    const size_t off_fsst = align16(off_ld + sz_ld);
    const size_t sz_fsst = out.h_fsst.size() * sizeof(HybridSegSlice);
    const size_t off_uncomp = align16(off_fsst + sz_fsst);
    const size_t sz_uncomp = out.h_uncomp.size() * sizeof(HybridSegSlice);
    const size_t off_null = align16(off_uncomp + sz_uncomp);
    const size_t sz_null = out.h_null.size() * sizeof(HybridSegSlice);
    const size_t off_ebase = align16(off_null + sz_null);
    const size_t sz_ebase = out.h_ld_entry_base.size() * sizeof(uint32_t);
    const size_t total_stage = align16(off_ebase + sz_ebase);

    if (total_stage > 0u) {
        out.h_stage_bytes.assign(total_stage, 0u);
        if (sz_ld > 0u) std::memcpy(out.h_stage_bytes.data() + off_ld, out.h_ld.data(), sz_ld);
        if (sz_fsst > 0u) {
            std::memcpy(out.h_stage_bytes.data() + off_fsst, out.h_fsst.data(), sz_fsst);
        }
        if (sz_uncomp > 0u) {
            std::memcpy(out.h_stage_bytes.data() + off_uncomp, out.h_uncomp.data(), sz_uncomp);
        }
        if (sz_null > 0u) {
            std::memcpy(out.h_stage_bytes.data() + off_null, out.h_null.data(), sz_null);
        }
        if (sz_ebase > 0u) {
            std::memcpy(out.h_stage_bytes.data() + off_ebase, out.h_ld_entry_base.data(),
                        sz_ebase);
        }
        if (!out.d_buf.Alloc(total_stage)) return false;
        if (HipFail(hipMemcpyAsync(out.d_buf.ptr, out.h_stage_bytes.data(), total_stage,
                                   hipMemcpyHostToDevice, stream))) {
            return false;
        }
        const auto *base = static_cast<const uint8_t *>(out.d_buf.ptr);
        if (sz_ld > 0u) out.d_ld = reinterpret_cast<const HybridSegSlice *>(base + off_ld);
        if (sz_fsst > 0u) out.d_fsst = reinterpret_cast<const HybridSegSlice *>(base + off_fsst);
        if (sz_uncomp > 0u) {
            out.d_uncomp = reinterpret_cast<const HybridSegSlice *>(base + off_uncomp);
        }
        if (sz_null > 0u) out.d_null = reinterpret_cast<const HybridSegSlice *>(base + off_null);
        if (sz_ebase > 0u) {
            out.d_ld_entry_base = reinterpret_cast<const uint32_t *>(base + off_ebase);
        }
    }
    out.active = true;
    return true;
}

// Race-free validity bitmask writer for arbitrary (possibly unaligned) segment slices.
// Caller MUST pre-zero dst_valid on stream before launching hybrid bucket kernels.
__device__ __forceinline__ void PackSliceValidBits(uint8_t s_valid[kBlockThreads], uint8_t vf,
                                                   uint64_t out_base, uint32_t local_off,
                                                   uint32_t local_count, uint64_t *dst_valid) {
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = (local_off + tid < local_count) ? vf : 0u;
    __syncthreads();
    if (dst_valid != nullptr) {
        if ((out_base & 63ULL) == 0ULL) {
            if (tid < 4u) {
                const uint32_t base_t = tid * 64u;
                if (local_off + base_t < local_count) {
                    const uint32_t n = (local_count - (local_off + base_t) < 64u)
                                           ? (local_count - (local_off + base_t))
                                           : 64u;
                    uint64_t mask = 0ULL;
                    for (uint32_t b = 0u; b < n; ++b) {
                        if (s_valid[base_t + b] != 0u) mask |= (1ULL << b);
                    }
                    const uint64_t w = (out_base + local_off + base_t) >> 6u;
                    if (n == 64u) {
                        dst_valid[w] = mask;
                    } else if (mask != 0ULL) {
                        atomicOr(reinterpret_cast<unsigned long long *>(&dst_valid[w]),
                                 static_cast<unsigned long long>(mask));
                    }
                }
            }
        } else {
            const uint32_t n_act = (local_off < local_count)
                                       ? ((local_count - local_off < kBlockThreads)
                                              ? (local_count - local_off)
                                              : kBlockThreads)
                                       : 0u;
            if (n_act > 0u && tid < 5u) {
                const uint64_t seg_lo = out_base + static_cast<uint64_t>(local_off);
                const uint64_t seg_hi = seg_lo + static_cast<uint64_t>(n_act);
                const uint64_t w = (seg_lo >> 6u) + static_cast<uint64_t>(tid);
                const uint64_t w_lo = w << 6u;
                if (w_lo < seg_hi) {
                    const uint64_t lo = (seg_lo > w_lo) ? seg_lo : w_lo;
                    const uint64_t hi = (seg_hi < w_lo + 64ULL) ? seg_hi : (w_lo + 64ULL);
                    uint64_t mask = 0ULL;
                    for (uint64_t r = lo; r < hi; ++r) {
                        if (s_valid[static_cast<uint32_t>(r - seg_lo)] != 0u) {
                            mask |= (1ULL << static_cast<uint32_t>(r - w_lo));
                        }
                    }
                    if (lo == w_lo && hi == w_lo + 64ULL) {
                        dst_valid[w] = mask;
                    } else if (mask != 0ULL) {
                        atomicOr(reinterpret_cast<unsigned long long *>(&dst_valid[w]),
                                 static_cast<unsigned long long>(mask));
                    }
                }
            }
        }
    }
    __syncthreads();
}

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

__device__ __forceinline__ bool ReadHybridLdEntryWithSegDev(const ExtStrInputDev &src,
                                                            const VarcharNativeSegDesc &seg,
                                                            const uint32_t *d_local_weights,
                                                            uint32_t code,
                                                            const uint8_t *&ptr_out,
                                                            uint32_t &len_out) {
    ptr_out = nullptr;
    len_out = 0u;
    if (seg.valid_kind == TQEX_VALID_ALL_NULL || code == 0u || code >= seg.num_entries) {
        return false;
    }
    if (d_local_weights != nullptr && d_local_weights[seg.weights_off + code] == 0u) {
        return false;
    }
    const uint8_t *seg_bytes = src.d_bytes ? (src.d_bytes + seg.bytes_off) : nullptr;
    const uint32_t *seg_idx_buf = src.d_offsets ? (src.d_offsets + seg.idx_off) : nullptr;
    const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
        code, seg.num_entries, seg.empty_code, seg.bytes_len, seg_idx_buf, seg_bytes);
    if (sp.is_null) return false;
    ptr_out = sp.ptr;
    len_out = sp.len;
    return true;
}

__device__ __forceinline__ bool ReadHybridLdEntryDev(const ExtStrInputDev &src,
                                                     const HybridSegSlice *d_ld,
                                                     const uint32_t *d_ld_entry_base,
                                                     const uint32_t *d_local_weights,
                                                     uint32_t num_ld, uint32_t eid,
                                                     const uint8_t *&ptr_out, uint32_t &len_out) {
    uint32_t lo = 0u;
    uint32_t hi = num_ld;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_ld_entry_base[mid] <= eid) lo = mid;
        else hi = mid;
    }
    const uint32_t code = eid - d_ld_entry_base[lo];
    const VarcharNativeSegDesc seg = src.d_segs[d_ld[lo].seg_idx];
    return ReadHybridLdEntryWithSegDev(src, seg, d_local_weights, code, ptr_out, len_out);
}

template <typename T>
__global__ void HybridFillNullSlicesKernel(const HybridSegSlice *__restrict__ d_null,
                                           uint32_t num_null, T *__restrict__ dst) {
    __shared__ HybridSegSlice s_sl;
    const uint32_t tid = threadIdx.x;
    for (uint32_t si = blockIdx.y; si < num_null; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) s_sl = d_null[si];
        __syncthreads();
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < s_sl.local_count; off += stride) {
            const uint32_t rel = off + tid;
            if (rel < s_sl.local_count) {
                dst[s_sl.out_row_base + static_cast<uint64_t>(rel)] = static_cast<T>(0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Hybrid Per-Segment I64 Kernels (LocalDict O(|dict|) + SMEM FSST + Uncomp)
// ---------------------------------------------------------------------------

template <typename EvalOp>
__global__ void HybridLdEvalI64Kernel(ExtStrInputDev src,
                                      const HybridSegSlice *__restrict__ d_ld,
                                      const uint32_t *__restrict__ d_ld_entry_base,
                                      const uint32_t *__restrict__ d_local_weights,
                                      uint32_t num_ld, uint32_t total_entries,
                                      typename EvalOp::HostArgs args,
                                      int64_t *__restrict__ d_entry_res) {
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
            uint32_t lo = 0u;
            uint32_t hi = num_ld;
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
                bool u = false;
                const int64_t v = EvalOp::EvalI64(s_op, ptr, len, u);
                d_entry_res[eid] = u ? kHybridEntryUnsupI64 : v;
            } else {
                d_entry_res[eid] = 0LL;
            }
        }
    }
}

__global__ void HybridLdBroadcastI64Kernel(ExtStrInputDev src,
                                           const HybridSegSlice *__restrict__ d_ld,
                                           uint32_t num_ld,
                                           const int64_t *__restrict__ d_entry_res,
                                           int64_t *__restrict__ dst_i64,
                                           uint64_t *__restrict__ dst_valid,
                                           uint32_t *__restrict__ d_flags) {
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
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
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TQEX_VALID_BITMASK && src.d_valid_bits)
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
                if (tqex_tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                    const uint32_t code =
                        tqex_tl::UnpackBitpackedU32(seg_packed, lr, s_seg.bit_width);
                    if (code != 0u && code < s_seg.num_entries) {
                        vf = 1u;
                        const int64_t v = d_entry_res[ebase + code];
                        if (v < 0LL) {
                            l_unsup = 1u;
                            dst_i64[out_row] = 0LL;
                        } else {
                            dst_i64[out_row] = v;
                        }
                    } else {
                        dst_i64[out_row] = 0LL;
                        l_null = 1u;
                    }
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
        const uint64_t *vwords = (s_seg.valid_kind == TQEX_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint32_t lr = local_start + rel;
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                if (tqex_tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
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
__global__ void HybridUncompI64Kernel(ExtStrInputDev src,
                                      const HybridSegSlice *__restrict__ d_uncomp,
                                      uint32_t num_uncomp, typename EvalOp::HostArgs args,
                                      int64_t *__restrict__ dst_i64,
                                      uint64_t *__restrict__ dst_valid,
                                      uint32_t *__restrict__ d_flags) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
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
                    bool u = false;
                    dst_i64[out_row] = EvalOp::EvalI64(s_op, sp.ptr, sp.len, u);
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

// ---------------------------------------------------------------------------
// Hybrid Per-Segment BOOL Kernels (LocalDict O(|dict|) + SMEM FSST + Uncomp)
// ---------------------------------------------------------------------------

template <typename EvalOp>
__global__ void HybridLdEvalBoolKernel(ExtStrInputDev src,
                                       const HybridSegSlice *__restrict__ d_ld,
                                       const uint32_t *__restrict__ d_ld_entry_base,
                                       const uint32_t *__restrict__ d_local_weights,
                                       uint32_t num_ld, uint32_t total_entries,
                                       typename EvalOp::HostArgs args,
                                       uint8_t *__restrict__ d_entry_res) {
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
            uint32_t lo = 0u;
            uint32_t hi = num_ld;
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
                bool u = false;
                const bool hit = EvalOp::EvalBool(s_op, ptr, len, u);
                d_entry_res[eid] = u ? kHybridEntryUnsupBool : (hit ? 1u : 0u);
            } else {
                d_entry_res[eid] = 0u;
            }
        }
    }
}

__global__ void HybridLdBroadcastBoolKernel(ExtStrInputDev src,
                                            const HybridSegSlice *__restrict__ d_ld,
                                            uint32_t num_ld,
                                            const uint8_t *__restrict__ d_entry_res,
                                            uint8_t *__restrict__ dst_bool,
                                            uint64_t *__restrict__ dst_valid,
                                            uint32_t *__restrict__ d_flags) {
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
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
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TQEX_VALID_BITMASK && src.d_valid_bits)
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
                if (tqex_tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                    const uint32_t code =
                        tqex_tl::UnpackBitpackedU32(seg_packed, lr, s_seg.bit_width);
                    if (code != 0u && code < s_seg.num_entries) {
                        vf = 1u;
                        const uint8_t v = d_entry_res[ebase + code];
                        if (v > 1u) {
                            l_unsup = 1u;
                            dst_bool[out_row] = 0u;
                        } else {
                            dst_bool[out_row] = v;
                        }
                    } else {
                        dst_bool[out_row] = 0u;
                        l_null = 1u;
                    }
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

template <typename EvalOp>
__global__ void HybridFsstBoolKernel(ExtStrInputDev src,
                                     const HybridSegSlice *__restrict__ d_fsst,
                                     uint32_t num_fsst, typename EvalOp::HostArgs args,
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
        const uint64_t *vwords = (s_seg.valid_kind == TQEX_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint32_t lr = local_start + rel;
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                if (tqex_tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                    vf = 1u;
                    bool u = false;
                    bool hit = false;
                    if (!s_seg.has_symtable || !src.d_fsst_coffs || !src.d_fsst_clens ||
                        !src.d_bytes) {
                        hit = EvalOp::EvalBool(s_op, nullptr, 0u, u);
                    } else {
                        const uint32_t clen =
                            src.d_fsst_clens[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
                        if (clen == 0u) {
                            hit = EvalOp::EvalBool(s_op, nullptr, 0u, u);
                        } else {
                            const uint32_t coff =
                                src.d_fsst_coffs[s_seg.fsst_row_off + static_cast<uint64_t>(lr)];
                            const uint8_t *cptr = src.d_bytes + s_seg.bytes_off + coff;
                            uint8_t dec[kFsstStackBufBytes];
                            uint32_t dl = 0u;
                            if (FsstDecompressBoundedDev(cptr, clen, s_fsst_sym, s_fsst_slen, dec,
                                                         kFsstStackBufBytes, dl)) {
                                hit = EvalOp::EvalBool(s_op, dec, dl, u);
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

template <typename EvalOp>
__global__ void HybridUncompBoolKernel(ExtStrInputDev src,
                                       const HybridSegSlice *__restrict__ d_uncomp,
                                       uint32_t num_uncomp, typename EvalOp::HostArgs args,
                                       uint8_t *__restrict__ dst_bool,
                                       uint64_t *__restrict__ dst_valid,
                                       uint32_t *__restrict__ d_flags) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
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
                    bool u = false;
                    const bool hit = EvalOp::EvalBool(s_op, sp.ptr, sp.len, u);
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
    __shared__ uint64_t s_bytes[kBlockThreads];
    EvalOp::LoadShared(args, s_op);
    uint64_t l_bytes = 0ULL;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < total_entries;
         eid += gridDim.x * kBlockThreads) {
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        if (ReadHybridLdEntryDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld, eid, ptr,
                                 len)) {
            uint32_t olen = 0u;
            bool u = false;
            bool ovf = false;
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
    EvalOp::LoadShared(args, s_op);
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < total_entries;
         eid += gridDim.x * kBlockThreads) {
        if (d_entry_err[eid] != 0u) continue;
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        if (!ReadHybridLdEntryDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld, eid, ptr,
                                  len)) {
            continue;
        }
        EvalOp::EvalVarcharWrite(s_op, ptr, len, d_entry_bytes + d_entry_off[eid]);
    }
}

__global__ void HybridLdBroadcastVarcharMeasureKernel(
    ExtStrInputDev src, const HybridSegSlice *__restrict__ d_ld, uint32_t num_ld,
    const uint32_t *__restrict__ d_entry_len, const uint8_t *__restrict__ d_entry_err,
    uint32_t *__restrict__ d_row_len, uint64_t *__restrict__ dst_valid,
    uint32_t *__restrict__ d_flags, unsigned long long *__restrict__ d_total_bytes) {
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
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
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TQEX_VALID_BITMASK && src.d_valid_bits)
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
                if (tqex_tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                    const uint32_t code =
                        tqex_tl::UnpackBitpackedU32(seg_packed, lr, s_seg.bit_width);
                    if (code != 0u && code < s_seg.num_entries) {
                        vf = 1u;
                        const uint32_t eid = ebase + code;
                        const uint8_t e = d_entry_err[eid];
                        if (e != 0u) l_err |= e;
                        const uint32_t rlen = d_entry_len[eid];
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
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    const uint32_t tid = threadIdx.x;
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
        const uint64_t out_base = s_sl.out_row_base;
        const uint64_t *vwords = (s_seg.valid_kind == TQEX_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint8_t *seg_packed = src.d_packed ? (src.d_packed + s_seg.packed_off) : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            if (rel >= local_count) continue;
            const uint32_t lr = local_start + rel;
            if (!tqex_tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) continue;
            const uint32_t code = tqex_tl::UnpackBitpackedU32(seg_packed, lr, s_seg.bit_width);
            if (code == 0u || code >= s_seg.num_entries) continue;
            const uint32_t eid = ebase + code;
            const uint32_t rlen = d_entry_len[eid];
            if (rlen == 0u) continue;
            const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
            CopyBytesSimple(dst_bytes + dst_offsets[out_row], d_entry_bytes + d_entry_off[eid],
                            rlen);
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
        const uint64_t *vwords = (s_seg.valid_kind == TQEX_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (rel < local_count) {
                const uint32_t lr = local_start + rel;
                const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                if (tqex_tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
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
        const uint64_t *vwords = (s_seg.valid_kind == TQEX_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            if (rel >= local_count) continue;
            const uint32_t lr = local_start + rel;
            if (!tqex_tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) continue;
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
                                       TqexTcrColumnView *dst_out, int32_t device_id,
                                       hipStream_t stream) {
    HybridSegPlanHost plan(device_id);
    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedTcrBuf b_data(device_id), b_val(device_id), b_flags(device_id), b_eres(device_id);
    uint32_t h_flags[2]{0u, 0u};
    StreamSyncGuard guard(stream);

    if (!BuildHybridSegPlanHost(src, vnative, row_count, false, device_id, stream, plan)) {
        return 1; // fallback sentinel
    }
    guard.dirty = true;
    if (!b_data.Alloc(row_count * sizeof(int64_t)) ||
        !b_val.Alloc(valid_words * sizeof(uint64_t)) || !b_flags.Alloc(8u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 8u, stream)) ||
        HipFail(hipMemsetAsync(b_val.ptr, 0, valid_words * sizeof(uint64_t), stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_flags = b_flags.As<uint32_t>();

    if (!plan.h_ld.empty()) {
        if (!b_eres.Alloc(static_cast<uint64_t>(plan.ld_total_entries) * sizeof(int64_t))) {
            return TQEX_STRING_ERR_DEVICE_ALLOC;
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
            b_data.As<int64_t>(), b_val.As<uint64_t>(), d_flags);
    }
    if (!plan.h_fsst.empty()) {
        const dim3 g_fs =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_fsst.size()), plan.fsst_max_rows);
        HybridFsstI64Kernel<EvalOp><<<g_fs, kBlockThreads, 0, stream>>>(
            src, plan.d_fsst, static_cast<uint32_t>(plan.h_fsst.size()), args,
            b_data.As<int64_t>(), b_val.As<uint64_t>(), d_flags);
    }
    if (!plan.h_uncomp.empty()) {
        const dim3 g_uc =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_uncomp.size()), plan.uncomp_max_rows);
        HybridUncompI64Kernel<EvalOp><<<g_uc, kBlockThreads, 0, stream>>>(
            src, plan.d_uncomp, static_cast<uint32_t>(plan.h_uncomp.size()), args,
            b_data.As<int64_t>(), b_val.As<uint64_t>(), d_flags);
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
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (h_flags[1] != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    dst_out->dtype = TQEX_TCR_I64;
    dst_out->storage_kind = TQEX_TCR_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = row_count * sizeof(int64_t);
    dst_out->data = b_data.Release();
    if (h_flags[0] != 0u || !plan.h_null.empty()) {
        dst_out->valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TQEX_STRING_OK;
}

template <typename EvalOp>
inline int32_t RunHybridVNativeBoolHost(const ExtStrInputDev &src,
                                        const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                        typename EvalOp::HostArgs args, uint64_t row_count,
                                        TqexTcrColumnView *dst_out, int32_t device_id,
                                        hipStream_t stream) {
    HybridSegPlanHost plan(device_id);
    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedTcrBuf b_data(device_id), b_val(device_id), b_flags(device_id), b_eres(device_id);
    uint32_t h_flags[2]{0u, 0u};
    StreamSyncGuard guard(stream);

    if (!BuildHybridSegPlanHost(src, vnative, row_count, false, device_id, stream, plan)) {
        return 1; // fallback sentinel
    }
    guard.dirty = true;
    if (!b_data.Alloc(row_count) || !b_val.Alloc(valid_words * sizeof(uint64_t)) ||
        !b_flags.Alloc(8u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 8u, stream)) ||
        HipFail(hipMemsetAsync(b_val.ptr, 0, valid_words * sizeof(uint64_t), stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_flags = b_flags.As<uint32_t>();

    if (!plan.h_ld.empty()) {
        if (!b_eres.Alloc(static_cast<uint64_t>(plan.ld_total_entries))) {
            return TQEX_STRING_ERR_DEVICE_ALLOC;
        }
        HybridLdEvalBoolKernel<EvalOp>
            <<<GridBlocksFor(plan.ld_total_entries), kBlockThreads, 0, stream>>>(
                src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                static_cast<uint32_t>(plan.h_ld.size()), plan.ld_total_entries, args,
                b_eres.As<uint8_t>());
        const dim3 g_ld =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
        HybridLdBroadcastBoolKernel<<<g_ld, kBlockThreads, 0, stream>>>(
            src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_eres.As<uint8_t>(),
            b_data.As<uint8_t>(), b_val.As<uint64_t>(), d_flags);
    }
    if (!plan.h_fsst.empty()) {
        const dim3 g_fs =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_fsst.size()), plan.fsst_max_rows);
        HybridFsstBoolKernel<EvalOp><<<g_fs, kBlockThreads, 0, stream>>>(
            src, plan.d_fsst, static_cast<uint32_t>(plan.h_fsst.size()), args,
            b_data.As<uint8_t>(), b_val.As<uint64_t>(), d_flags);
    }
    if (!plan.h_uncomp.empty()) {
        const dim3 g_uc =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_uncomp.size()), plan.uncomp_max_rows);
        HybridUncompBoolKernel<EvalOp><<<g_uc, kBlockThreads, 0, stream>>>(
            src, plan.d_uncomp, static_cast<uint32_t>(plan.h_uncomp.size()), args,
            b_data.As<uint8_t>(), b_val.As<uint64_t>(), d_flags);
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
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (h_flags[1] != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    dst_out->dtype = TQEX_TCR_BOOL;
    dst_out->storage_kind = TQEX_TCR_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = row_count;
    dst_out->data = b_data.Release();
    if (h_flags[0] != 0u || !plan.h_null.empty()) {
        dst_out->valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TQEX_STRING_OK;
}

template <typename EvalOp>
inline int32_t RunHybridVNativeVarcharHost(
    const ExtStrInputDev &src, const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
    typename EvalOp::HostArgs args, uint64_t row_count, TqexTcrColumnView *dst_out,
    int32_t device_id, hipStream_t stream) {
    HybridSegPlanHost plan(device_id);
    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedTcrBuf b_off(device_id), b_len(device_id), b_val(device_id), b_data(device_id),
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
            !HipFail(tqex_tcr_prim::InclusiveSum(nullptr, escan_bytes, b_elen.As<uint32_t>(),
                                                 b_eoff.As<uint32_t>() + 1, n_ent, stream)) &&
            b_escan.Alloc(escan_bytes)) {
            const uint32_t egrid = GridBlocksFor(n_ent);
            HybridLdMeasureVarcharKernel<EvalOp><<<egrid, kBlockThreads, 0, stream>>>(
                src, plan.d_ld, plan.d_ld_entry_base, plan.d_local_weights,
                static_cast<uint32_t>(plan.h_ld.size()), n_ent, args, b_elen.As<uint32_t>(),
                b_eerr.As<uint8_t>(), b_etotal.As<unsigned long long>());
            if (!HipFail(hipGetLastError()) &&
                !HipFail(tqex_tcr_prim::InclusiveSum(b_escan.ptr, escan_bytes,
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
                            return TQEX_STRING_ERR_KERNEL_LAUNCH;
                        }
                    }
                }
            } else {
                return TQEX_STRING_ERR_KERNEL_LAUNCH;
            }
        }
    }

    if (!b_off.Alloc((row_count + 1ULL) * sizeof(uint32_t)) ||
        !b_len.Alloc(row_count * sizeof(uint32_t)) ||
        !b_val.Alloc(valid_words * sizeof(uint64_t)) || !b_meta.Alloc(16u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_meta.ptr, 0, 16u, stream)) ||
        HipFail(hipMemsetAsync(b_off.ptr, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(b_val.ptr, 0, valid_words * sizeof(uint64_t), stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_flags = b_meta.As<uint32_t>();
    auto *d_total = reinterpret_cast<unsigned long long *>(d_flags + 2);

    size_t scan_tmp_bytes = 0u;
    if (HipFail(tqex_tcr_prim::InclusiveSum(nullptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1,
                                            static_cast<size_t>(row_count), stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (!b_scan_tmp.Alloc(scan_tmp_bytes)) return TQEX_STRING_ERR_DEVICE_ALLOC;

    if (!plan.h_ld.empty()) {
        const dim3 g_ld =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_ld.size()), plan.ld_max_rows);
        if (use_ld_dict) {
            HybridLdBroadcastVarcharMeasureKernel<<<g_ld, kBlockThreads, 0, stream>>>(
                src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), b_elen.As<uint32_t>(),
                b_eerr.As<uint8_t>(), b_len.As<uint32_t>(), b_val.As<uint64_t>(), d_flags, d_total);
        } else {
            HybridUncompMeasureVarcharKernel<EvalOp><<<g_ld, kBlockThreads, 0, stream>>>(
                src, plan.d_ld, static_cast<uint32_t>(plan.h_ld.size()), args, b_len.As<uint32_t>(),
                b_val.As<uint64_t>(), d_flags, d_total);
        }
    }
    if (!plan.h_fsst.empty()) {
        const dim3 g_fs =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_fsst.size()), plan.fsst_max_rows);
        HybridFsstMeasureVarcharKernel<EvalOp><<<g_fs, kBlockThreads, 0, stream>>>(
            src, plan.d_fsst, static_cast<uint32_t>(plan.h_fsst.size()), args, b_len.As<uint32_t>(),
            b_val.As<uint64_t>(), d_flags, d_total);
    }
    if (!plan.h_uncomp.empty()) {
        const dim3 g_uc =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_uncomp.size()), plan.uncomp_max_rows);
        HybridUncompMeasureVarcharKernel<EvalOp><<<g_uc, kBlockThreads, 0, stream>>>(
            src, plan.d_uncomp, static_cast<uint32_t>(plan.h_uncomp.size()), args,
            b_len.As<uint32_t>(), b_val.As<uint64_t>(), d_flags, d_total);
    }
    if (!plan.h_null.empty()) {
        const dim3 g_nl =
            HybridBucketGrid(static_cast<uint32_t>(plan.h_null.size()), plan.null_max_rows);
        HybridFillNullSlicesKernel<uint32_t><<<g_nl, kBlockThreads, 0, stream>>>(
            plan.d_null, static_cast<uint32_t>(plan.h_null.size()), b_len.As<uint32_t>());
    }

    if (HipFail(hipGetLastError()) ||
        HipFail(tqex_tcr_prim::InclusiveSum(b_scan_tmp.ptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1,
                                            static_cast<size_t>(row_count), stream)) ||
        HipFail(hipMemcpyAsync(&h_meta, b_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if ((h_meta.flags[1] & kHybridErrUnsup) != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    if ((h_meta.flags[1] & kHybridErrOvf) != 0u) return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_bytes);
    if (total_bytes > kMaxExtOutBytes) return TQEX_STRING_ERR_BUFFER_TOO_SMALL;

    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TQEX_STRING_ERR_DEVICE_ALLOC;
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
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    guard.dirty = false;
    dst_out->dtype = TQEX_TCR_VARCHAR;
    dst_out->storage_kind = TQEX_TCR_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    dst_out->data = b_data.Release();
    dst_out->offsets = static_cast<uint32_t *>(b_off.Release());
    dst_out->lengths = static_cast<uint32_t *>(b_len.Release());
    if (h_meta.flags[0] != 0u || !plan.h_null.empty()) {
        dst_out->valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TQEX_STRING_OK;
}

} // namespace tqex_string_ext
