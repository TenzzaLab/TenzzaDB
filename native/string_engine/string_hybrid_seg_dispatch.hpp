// SPDX-License-Identifier: Apache-2.0
// Per-segment hybrid LocalDict + SMEM-FSST + Uncompressed + All-Null GPU string dispatch.
// Shared by string_dict_ops.hpp (fused chains) and string_regexp_replace.hpp (regex ops).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero warp-size assumptions).
#pragma once

#include "runtime/gpu_device_profile.hpp"
#include "string_engine/string_extended_ops_common.hpp"
#include "string_engine/string_regex_lit_prefilter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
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
    bool all_valid_no_nulls = false;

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
                                   HybridSegPlanHost &out,
                                   uint64_t max_ld_entries = (1ULL << 24)) {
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
            if (ratio_ok && ld_entries_acc + nent <= max_ld_entries) {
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
    bool all_valid = (!vnative->has_null && vnative->null_rows == 0ULL && out.h_null.empty());
    if (all_valid) {
        auto check_all_valid = [&](const std::vector<HybridSegSlice> &slices) {
            for (const auto &sl : slices) {
                const auto &sg = vnative->h_segs[sl.seg_idx];
                if (sg.valid_kind != tqex_gpu_store::TQEX_VALID_ALL_VALID || sg.seg_has_null != 0u) {
                    all_valid = false;
                    return;
                }
            }
        };
        check_all_valid(out.h_ld);
        if (all_valid) check_all_valid(out.h_fsst);
        if (all_valid) check_all_valid(out.h_uncomp);
    }
    out.all_valid_no_nulls = all_valid;
    out.active = true;
    return true;
}

// Race-free validity bitmask writer for arbitrary (possibly unaligned) segment slices.
// Caller MUST pre-zero dst_valid on stream before launching hybrid bucket kernels.
__device__ __forceinline__ void HybridCopyBytesFastDev(uint8_t *dst, const uint8_t *src,
                                                       uint32_t len) {
    uint32_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        __builtin_memcpy(&w, src + i, 8u);
        __builtin_memcpy(dst + i, &w, 8u);
        i += 8u;
    }
    if (i + 4u <= len) {
        uint32_t w = 0u;
        __builtin_memcpy(&w, src + i, 4u);
        __builtin_memcpy(dst + i, &w, 4u);
        i += 4u;
    }
    while (i < len) {
        dst[i] = src[i];
        ++i;
    }
}

__device__ __forceinline__ void PackSliceValidBits(uint8_t s_valid[kBlockThreads], uint8_t vf,
                                                   uint64_t out_base, uint32_t local_off,
                                                   uint32_t local_count, uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = (local_off + tid < local_count) ? vf : 0u;
    __syncthreads();
    if (true) {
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

struct HybridSwarByteTile {
    uint32_t slice_idx = 0u;
    uint32_t start = 0u;
    uint32_t count = 0u;
    uint32_t _pad = 0u;
};

constexpr uint32_t kHybridSwarByteTileSize = 131072u;

__device__ __forceinline__ void HybridSwarMarkLdHitDev(
    const VarcharNativeSegDesc &seg, const uint32_t *idx_buf, const uint32_t *d_local_weights,
    uint32_t entry_base, uint32_t gpos, uint32_t span_len, uint8_t *d_entry_cand) {
    const uint32_t rev = seg.bytes_len - gpos;
    uint32_t lo = 1u;
    uint32_t hi = seg.num_entries;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (idx_buf[mid] < rev) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < seg.num_entries && lo != seg.empty_code) {
        const uint32_t end_off = idx_buf[lo];
        const uint32_t prev_off = idx_buf[lo - 1u];
        if (end_off <= seg.bytes_len && end_off >= rev && rev >= prev_off &&
            (rev - prev_off) >= span_len) {
            if (d_local_weights == nullptr || d_local_weights[seg.weights_off + lo] != 0u) {
                const uint32_t slot = entry_base + lo;
                if (d_entry_cand[slot] == 0u) d_entry_cand[slot] = 1u;
            }
        }
    }
}

__device__ __forceinline__ void HybridSwarMarkUncompHitDev(
    const VarcharNativeSegDesc &seg, const HybridSegSlice &sl, const uint32_t *idx_buf,
    uint32_t gpos, uint32_t span_len, uint8_t *dst_bool) {
    if (seg.row_count == 0u) return;
    if (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
        const uint32_t rev = seg.bytes_len - gpos;
        uint32_t lo = 0u;
        uint32_t hi = seg.row_count;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (idx_buf[mid] < rev) lo = mid + 1u;
            else hi = mid;
        }
        if (lo < seg.row_count) {
            const uint32_t end_off = idx_buf[lo];
            const uint32_t prev_off = (lo > 0u) ? idx_buf[lo - 1u] : 0u;
            if (end_off <= seg.bytes_len && end_off >= rev && rev >= prev_off &&
                (rev - prev_off) >= span_len && lo >= sl.local_start &&
                lo - sl.local_start < sl.local_count) {
                const uint64_t out_row = sl.out_row_base + static_cast<uint64_t>(lo - sl.local_start);
                if (dst_bool[out_row] == 0u) dst_bool[out_row] = 1u;
            }
        }
        return;
    }
    // TQEX_VNATIVE_SEG_FALLBACK_FLAT (forward offsets idx_buf[row]..idx_buf[row + 1])
    uint32_t lo = 1u;
    uint32_t hi = seg.row_count + 1u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (idx_buf[mid] <= gpos) lo = mid + 1u;
        else hi = mid;
    }
    if (lo > 0u && lo <= seg.row_count) {
        const uint32_t row = lo - 1u;
        const uint32_t b0 = idx_buf[row];
        const uint32_t b1 = idx_buf[row + 1u];
        if (b1 <= seg.bytes_len && b0 <= gpos && gpos + span_len <= b1 && row >= sl.local_start &&
            row - sl.local_start < sl.local_count) {
            const uint64_t out_row = sl.out_row_base + static_cast<uint64_t>(row - sl.local_start);
            if (dst_bool[out_row] == 0u) dst_bool[out_row] = 1u;
        }
    }
}

template <bool CaseInsensitive, typename MarkFn>
__device__ __forceinline__ void HybridSwarScanVec16Dev(
    uint4 vec, uint32_t next_x, bool has_next, int64_t vec_seg_byte, uint32_t tile_start,
    uint32_t tile_end, uint32_t max_lit_start, const uint8_t *seg_bytes, const uint8_t *s_pat,
    uint32_t m, uint64_t splat0, uint64_t splat1, uint64_t splat2, uint64_t splat3,
    uint32_t alpha_mask, MarkFn mark_fn) {
    const uint64_t wa = (static_cast<uint64_t>(vec.y) << 32u) | static_cast<uint64_t>(vec.x);
    const uint64_t wb = (static_cast<uint64_t>(vec.w) << 32u) | static_cast<uint64_t>(vec.z);

    if constexpr (CaseInsensitive) {
        uint64_t ua = ReqLitSwarEqZeroMask(wa ^ 0xC5C5C5C5C5C5C5C5ULL) |
                      ReqLitSwarEqZeroMask(wa ^ 0xE2E2E2E2E2E2E2E2ULL);
        while (ua != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(ua)) - 1);
            ua &= (ua - 1ULL);
            const int64_t rp = vec_seg_byte + static_cast<int64_t>(bit >> 3u);
            if (rp >= static_cast<int64_t>(tile_start) && rp < static_cast<int64_t>(tile_end)) {
                mark_fn(static_cast<uint32_t>(rp), 1u);
            }
        }
        uint64_t ub = ReqLitSwarEqZeroMask(wb ^ 0xC5C5C5C5C5C5C5C5ULL) |
                      ReqLitSwarEqZeroMask(wb ^ 0xE2E2E2E2E2E2E2E2ULL);
        while (ub != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(ub)) - 1);
            ub &= (ub - 1ULL);
            const int64_t rp = vec_seg_byte + 8LL + static_cast<int64_t>(bit >> 3u);
            if (rp >= static_cast<int64_t>(tile_start) && rp < static_cast<int64_t>(tile_end)) {
                mark_fn(static_cast<uint32_t>(rp), 1u);
            }
        }
    }

    uint64_t ha = ReqLitSwarByteEq64<CaseInsensitive>(wa, splat0, alpha_mask, 0u);
    uint64_t hb = ReqLitSwarByteEq64<CaseInsensitive>(wb, splat0, alpha_mask, 0u);
    const uint64_t wa1 = (wa >> 8u) | (wb << 56u);
    ha &= ReqLitSwarByteEq64<CaseInsensitive>(wa1, splat1, alpha_mask, 1u);
    const uint64_t wb1 =
        has_next ? ((wb >> 8u) | (static_cast<uint64_t>(next_x) << 56u)) : (wb >> 8u);
    uint64_t mb1 = ReqLitSwarByteEq64<CaseInsensitive>(wb1, splat1, alpha_mask, 1u);
    if (!has_next) mb1 |= 0x8000000000000000ULL;
    hb &= mb1;

    if (ha != 0ULL) {
        if (m >= 3u) {
            ha &= ReqLitSwarByteEq64<CaseInsensitive>((wa >> 16u) | (wb << 48u), splat2,
                                                      alpha_mask, 2u);
        }
        if (ha != 0ULL && m >= 4u) {
            ha &= ReqLitSwarByteEq64<CaseInsensitive>((wa >> 24u) | (wb << 40u), splat3,
                                                      alpha_mask, 3u);
        }
        while (ha != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(ha)) - 1);
            ha &= (ha - 1ULL);
            const int64_t rp = vec_seg_byte + static_cast<int64_t>(bit >> 3u);
            if (rp >= static_cast<int64_t>(tile_start) && rp < static_cast<int64_t>(max_lit_start)) {
                const uint32_t gpos = static_cast<uint32_t>(rp);
                if (ReqLitBytesMatchAtDev<CaseInsensitive>(seg_bytes, gpos, s_pat, m)) {
                    mark_fn(gpos, m);
                }
            }
        }
    }
    if (hb != 0ULL) {
        if (m >= 3u) {
            const uint64_t wb2 =
                has_next ? ((wb >> 16u) | (static_cast<uint64_t>(next_x) << 48u)) : (wb >> 16u);
            uint64_t mb2 = ReqLitSwarByteEq64<CaseInsensitive>(wb2, splat2, alpha_mask, 2u);
            if (!has_next) mb2 |= 0x8080000000000000ULL;
            hb &= mb2;
        }
        if (hb != 0ULL && m >= 4u) {
            const uint64_t wb3 =
                has_next ? ((wb >> 24u) | (static_cast<uint64_t>(next_x) << 40u)) : (wb >> 24u);
            uint64_t mb3 = ReqLitSwarByteEq64<CaseInsensitive>(wb3, splat3, alpha_mask, 3u);
            if (!has_next) mb3 |= 0x8080800000000000ULL;
            hb &= mb3;
        }
        while (hb != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(hb)) - 1);
            hb &= (hb - 1ULL);
            const int64_t rp = vec_seg_byte + 8LL + static_cast<int64_t>(bit >> 3u);
            if (rp >= static_cast<int64_t>(tile_start) && rp < static_cast<int64_t>(max_lit_start)) {
                const uint32_t gpos = static_cast<uint32_t>(rp);
                if (ReqLitBytesMatchAtDev<CaseInsensitive>(seg_bytes, gpos, s_pat, m)) {
                    mark_fn(gpos, m);
                }
            }
        }
    }
}

// High-bandwidth portable coalesced uint4 + 4-byte 64-bit SWAR mandatory-literal pre-filter
// across LocalDict dictionary bytes (IsLd=true) or Uncomp/Flat segment bytes (IsLd=false).
// Zero warp shuffles or warp-size assumptions (wave32/wave64 ROCm & CUDA portable).
template <bool IsLd, bool CaseInsensitive>
__global__ void HybridSwarPrefilterKernel(ExtStrInputDev src,
                                          const HybridSegSlice *__restrict__ d_slices,
                                          const HybridSwarByteTile *__restrict__ d_tiles,
                                          uint32_t num_tiles,
                                          const uint32_t *__restrict__ d_local_weights,
                                          RegexReqLit req, uint8_t *__restrict__ d_cand_out) {
    __shared__ uint8_t s_pat[kRegexReqLitMaxLen];
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    const uint32_t tid = threadIdx.x;
    const uint32_t m = static_cast<uint32_t>(req.len);
    if (tid < m && tid < kRegexReqLitMaxLen) s_pat[tid] = req.bytes[tid];
    __syncthreads();
    if (m < kRegexReqLitMinLen || m > kRegexReqLitMaxLen || !src.d_bytes || !src.d_offsets) return;

    const uint8_t b0 = s_pat[0];
    const uint8_t b1 = s_pat[1];
    const uint8_t b2 = (m >= 3u) ? s_pat[2] : 0u;
    const uint8_t b3 = (m >= 4u) ? s_pat[3] : 0u;
    const uint64_t splat0 = static_cast<uint64_t>(b0) * 0x0101010101010101ULL;
    const uint64_t splat1 = static_cast<uint64_t>(b1) * 0x0101010101010101ULL;
    const uint64_t splat2 = static_cast<uint64_t>(b2) * 0x0101010101010101ULL;
    const uint64_t splat3 = static_cast<uint64_t>(b3) * 0x0101010101010101ULL;
    uint32_t alpha_mask = 0u;
    if constexpr (CaseInsensitive) {
        if (b0 >= 'a' && b0 <= 'z') alpha_mask |= 1u;
        if (b1 >= 'a' && b1 <= 'z') alpha_mask |= 2u;
        if (m >= 3u && b2 >= 'a' && b2 <= 'z') alpha_mask |= 4u;
        if (m >= 4u && b3 >= 'a' && b3 <= 'z') alpha_mask |= 8u;
    }
    const uint8_t *__restrict__ g_bytes = src.d_bytes;
    const bool base_aligned16 = ((reinterpret_cast<uintptr_t>(g_bytes) & 15u) == 0u);

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const HybridSwarByteTile tile = d_tiles[t];
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_slices[tile.slice_idx];
            s_seg = src.d_segs[s_sl.seg_idx];
        }
        __syncthreads();
        if (tile.count == 0u || s_seg.bytes_len == 0u) continue;
        if (!CaseInsensitive && s_seg.bytes_len < m) continue;
        const uint32_t max_lit_start =
            (s_seg.bytes_len >= m) ? (s_seg.bytes_len - m + 1u) : 0u;
        const uint32_t scan_limit = CaseInsensitive ? s_seg.bytes_len : max_lit_start;
        if (tile.start >= scan_limit) continue;
        const uint32_t tile_end =
            (tile.count < scan_limit - tile.start) ? (tile.start + tile.count) : scan_limit;
        const uint32_t eff_lit_end = (tile_end < max_lit_start) ? tile_end : max_lit_start;

        const uint8_t *__restrict__ seg_bytes = g_bytes + s_seg.bytes_off;
        const uint32_t *__restrict__ idx_buf = src.d_offsets + s_seg.idx_off;
        auto mark_hit = [&](uint32_t gpos, uint32_t span_len) {
            if constexpr (IsLd) {
                HybridSwarMarkLdHitDev(s_seg, idx_buf, d_local_weights, s_sl.entry_base, gpos,
                                       span_len, d_cand_out);
            } else {
                HybridSwarMarkUncompHitDev(s_seg, s_sl, idx_buf, gpos, span_len, d_cand_out);
            }
        };
        auto scan_scalar_range = [&](uint64_t r_lo, uint64_t r_hi) {
            for (uint64_t abs_p = r_lo + tid; abs_p < r_hi; abs_p += kBlockThreads) {
                const uint32_t gpos = static_cast<uint32_t>(abs_p - s_seg.bytes_off);
                const uint8_t raw = seg_bytes[gpos];
                if constexpr (CaseInsensitive) {
                    if (raw == 0xC5u || raw == 0xE2u) {
                        mark_hit(gpos, 1u);
                        continue;
                    }
                }
                if (gpos < eff_lit_end) {
                    const uint8_t ch0 = CaseInsensitive ? ReqLitAsciiLower(raw) : raw;
                    if (ch0 == b0 && ReqLitBytesMatchAtDev<CaseInsensitive>(seg_bytes, gpos, s_pat, m)) {
                        mark_hit(gpos, m);
                    }
                }
            }
        };

        const uint64_t abs_start = s_seg.bytes_off + static_cast<uint64_t>(tile.start);
        const uint64_t abs_end = s_seg.bytes_off + static_cast<uint64_t>(tile_end);
        const uint64_t abs_seg_end = s_seg.bytes_off + static_cast<uint64_t>(s_seg.bytes_len);
        if (base_aligned16) {
            const uint64_t vec_start = (abs_start + 15ULL) & ~15ULL;
            const uint64_t vec_safe_end = abs_seg_end & ~15ULL;
            const uint64_t vec_stop =
                (abs_end <= vec_safe_end) ? ((abs_end + 15ULL) & ~15ULL) : vec_safe_end;
            if (vec_stop > vec_start) {
                if (vec_start > abs_start) {
                    scan_scalar_range(abs_start, (vec_start < abs_end) ? vec_start : abs_end);
                }
                const uint32_t n_vecs = static_cast<uint32_t>((vec_stop - vec_start) >> 4u);
                const uint4 *__restrict__ src_v =
                    reinterpret_cast<const uint4 *>(g_bytes + vec_start);
                const int64_t vec_seg_base =
                    static_cast<int64_t>(vec_start) - static_cast<int64_t>(s_seg.bytes_off);
                for (uint32_t vi = tid; vi < n_vecs; vi += kBlockThreads) {
                    const uint4 v0 = src_v[vi];
                    const bool has_next = (vi + 1u < n_vecs);
                    const uint32_t next_x = has_next ? src_v[vi + 1u].x : 0u;
                    HybridSwarScanVec16Dev<CaseInsensitive>(
                        v0, next_x, has_next, vec_seg_base + (static_cast<int64_t>(vi) << 4u),
                        tile.start, tile_end, eff_lit_end, seg_bytes, s_pat, m, splat0, splat1,
                        splat2, splat3, alpha_mask, mark_hit);
                }
                if (vec_stop < abs_end) scan_scalar_range(vec_stop, abs_end);
                continue;
            }
        }
        scan_scalar_range(abs_start, abs_end);
    }
}

// Vectorized 16-byte uint4 candidate compaction: skips all-zero 16B words and all-zero 4 KiB
// chunks with zero global atomics, emitting compact matching entry IDs via portable SMEM scan.
__global__ void HybridCompactCandEidsKernel(const uint8_t *__restrict__ d_flags_in,
                                            uint32_t total_entries,
                                            uint32_t *__restrict__ d_cand_eids,
                                            uint32_t *__restrict__ d_cand_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_any, s_gbase;
    const uint32_t tid = threadIdx.x;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_flags_in) & 15u) == 0u);
    constexpr uint64_t kChunkBytes = static_cast<uint64_t>(kBlockThreads) * 16ULL;
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * kChunkBytes;
    for (uint64_t base64 = static_cast<uint64_t>(blockIdx.x) * kChunkBytes;
         base64 < static_cast<uint64_t>(total_entries); base64 += step) {
        const uint64_t eid0_64 = base64 + static_cast<uint64_t>(tid) * 16ULL;
        uint32_t ws[4]{0u, 0u, 0u, 0u};
        uint32_t cnt = 0u;
        if (eid0_64 < static_cast<uint64_t>(total_entries)) {
            const uint32_t eid0 = static_cast<uint32_t>(eid0_64);
            const uint32_t rem = total_entries - eid0;
            if (aligned16 && rem >= 16u) {
                const uint4 v = reinterpret_cast<const uint4 *>(d_flags_in)[eid0 >> 4u];
                ws[0] = v.x; ws[1] = v.y; ws[2] = v.z; ws[3] = v.w;
            } else {
                const uint32_t n = (rem < 16u) ? rem : 16u;
                for (uint32_t j = 0u; j < n; ++j) {
                    if (d_flags_in[eid0 + j] != 0u) ws[j >> 2u] |= (1u << ((j & 3u) * 8u));
                }
            }
            if ((ws[0] | ws[1] | ws[2] | ws[3]) != 0u) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t w = ws[k];
                    if (w != 0u) {
                        cnt += ((w & 0x000000FFu) != 0u ? 1u : 0u) +
                               ((w & 0x0000FF00u) != 0u ? 1u : 0u) +
                               ((w & 0x00FF0000u) != 0u ? 1u : 0u) +
                               ((w & 0xFF000000u) != 0u ? 1u : 0u);
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0u) s_any = 0u;
        __syncthreads();
        if (cnt != 0u) atomicOr(&s_any, 1u);
        __syncthreads();
        if (s_any == 0u) continue;

        s_scan[tid] = cnt;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        if (tid == kBlockThreads - 1u) {
            const uint32_t total = s_scan[tid];
            s_gbase = (total != 0u) ? atomicAdd(d_cand_cnt, total) : 0u;
        }
        __syncthreads();
        if (cnt != 0u) {
            uint32_t out_pos = s_gbase + s_scan[tid] - cnt;
            const uint32_t eid0 = static_cast<uint32_t>(eid0_64);
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t w = ws[k];
                if (w != 0u) {
                    const uint32_t eb = eid0 + k * 4u;
                    if ((w & 0x000000FFu) != 0u) d_cand_eids[out_pos++] = eb;
                    if ((w & 0x0000FF00u) != 0u) d_cand_eids[out_pos++] = eb + 1u;
                    if ((w & 0x00FF0000u) != 0u) d_cand_eids[out_pos++] = eb + 2u;
                    if ((w & 0xFF000000u) != 0u) d_cand_eids[out_pos++] = eb + 3u;
                }
            }
        }
    }
}

template <typename EvalOp>
__global__ void HybridLdEvalBoolCompactKernel(
    ExtStrInputDev src, const HybridSegSlice *__restrict__ d_ld,
    const uint32_t *__restrict__ d_ld_entry_base, const uint32_t *__restrict__ d_local_weights,
    uint32_t num_ld, const uint32_t *__restrict__ d_cand_eids, uint32_t cand_cnt,
    typename EvalOp::HostArgs args, uint8_t *__restrict__ d_entry_res) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint32_t s_ebase, s_eend;
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    for (uint32_t base = blockIdx.x * kBlockThreads; base < cand_cnt;
         base += gridDim.x * kBlockThreads) {
        __syncthreads();
        if (tid == 0u) {
            const uint32_t e0 = d_cand_eids[base];
            uint32_t lo = 0u, hi = num_ld;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (d_ld_entry_base[mid] <= e0) lo = mid;
                else hi = mid;
            }
            s_ebase = d_ld_entry_base[lo];
            s_eend = d_ld_entry_base[lo + 1u];
            s_seg = src.d_segs[d_ld[lo].seg_idx];
        }
        __syncthreads();
        const uint32_t idx = base + tid;
        if (idx < cand_cnt) {
            const uint32_t ceid = d_cand_eids[idx];
            const uint8_t *ptr = nullptr;
            uint32_t len = 0u;
            const bool ok =
                (ceid >= s_ebase && ceid < s_eend)
                    ? ReadHybridLdEntryWithSegDev(src, s_seg, d_local_weights, ceid - s_ebase,
                                                  ptr, len)
                    : ReadHybridLdEntryDev(src, d_ld, d_ld_entry_base, d_local_weights, num_ld,
                                           ceid, ptr, len);
            if (ok) {
                bool u = false;
                const bool hit = EvalOp::EvalBool(s_op, ptr, len, u);
                d_entry_res[ceid] = u ? kHybridEntryUnsupBool : (hit ? 1u : 0u);
            } else {
                d_entry_res[ceid] = 0u;
            }
        }
    }
}

template <typename EvalOp>
__global__ void HybridUncompBoolCandidatesKernel(ExtStrInputDev src,
                                                 const HybridSegSlice *__restrict__ d_uncomp,
                                                 uint32_t num_uncomp,
                                                 typename EvalOp::HostArgs args,
                                                 RegexReqLit req_lit,
                                                 uint8_t *__restrict__ dst_bool,
                                                 uint64_t *__restrict__ dst_valid,
                                                 uint32_t *__restrict__ d_flags) {
    __shared__ typename EvalOp::Shared s_op;
    __shared__ HybridSegSlice s_sl;
    __shared__ VarcharNativeSegDesc s_seg;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint32_t s_cands[kBlockThreads * 2u];
    __shared__ uint32_t s_n;
    EvalOp::LoadShared(args, s_op);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint32_t si = blockIdx.y; si < num_uncomp; si += gridDim.y) {
        __syncthreads();
        if (tid == 0u) {
            s_sl = d_uncomp[si];
            s_seg = src.d_segs[s_sl.seg_idx];
            s_n = 0u;
        }
        __syncthreads();
        const uint32_t local_count = s_sl.local_count;
        const uint32_t local_start = s_sl.local_start;
        const uint64_t out_base = s_sl.out_row_base;
        const bool is_ld_ovf = (s_seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT);
        const uint64_t *vwords = (s_seg.valid_kind == TQEX_VALID_BITMASK && src.d_valid_bits)
                                     ? (src.d_valid_bits + (s_seg.valid_off >> 3u))
                                     : nullptr;
        auto flush_cands = [&](uint32_t cur_n, uint32_t take) {
            if (tid < take) {
                const uint32_t crel = s_cands[tid];
                const uint64_t abs_row =
                    s_seg.row_start + static_cast<uint64_t>(local_start + crel);
                const uint64_t out_row = out_base + static_cast<uint64_t>(crel);
                ExtStrRowRawOrFsst sp{};
                if (ReadVNativeRowWithSegDev(src, s_seg, abs_row, sp)) {
                    bool u = false;
                    const bool hit = EvalOp::EvalBool(s_op, sp.ptr, sp.len, u);
                    if (u) l_unsup = 1u;
                    dst_bool[out_row] = hit ? 1u : 0u;
                } else {
                    dst_bool[out_row] = 0u;
                }
            }
            __syncthreads();
            const uint32_t rem = cur_n - take;
            if (rem > 0u) {
                if (tid < rem) s_cands[tid] = s_cands[take + tid];
                __syncthreads();
            }
            if (tid == 0u) s_n = rem;
            __syncthreads();
        };
        const uint32_t stride = gridDim.x * kBlockThreads;
        for (uint32_t off = blockIdx.x * kBlockThreads; off < local_count; off += stride) {
            const uint32_t rel = off + tid;
            uint8_t vf = 0u;
            if (is_ld_ovf) {
                if (rel < local_count) {
                    const uint64_t abs_row =
                        s_seg.row_start + static_cast<uint64_t>(local_start + rel);
                    const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                    ExtStrRowRawOrFsst sp{};
                    if (ReadVNativeRowWithSegDev(src, s_seg, abs_row, sp)) {
                        vf = 1u;
                        bool u = false;
                        const bool hit = ContainsReqLitDev(sp.ptr, sp.len, req_lit) &&
                                         EvalOp::EvalBool(s_op, sp.ptr, sp.len, u);
                        if (u) l_unsup = 1u;
                        dst_bool[out_row] = hit ? 1u : 0u;
                    } else {
                        dst_bool[out_row] = 0u;
                        l_null = 1u;
                    }
                }
                PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
            } else {
                if (rel < local_count) {
                    const uint32_t lr = local_start + rel;
                    const uint64_t out_row = out_base + static_cast<uint64_t>(rel);
                    if (tqex_tl::ValidityBitIsValid(s_seg.valid_kind, vwords, lr)) {
                        vf = 1u;
                        if (dst_bool[out_row] != 0u) {
                            const uint32_t pos = atomicAdd(&s_n, 1u);
                            s_cands[pos] = rel;
                        }
                    } else {
                        dst_bool[out_row] = 0u;
                        l_null = 1u;
                    }
                }
                __syncthreads();
                const uint32_t cur_n = s_n;
                __syncthreads();
                if (cur_n >= kBlockThreads) flush_cands(cur_n, kBlockThreads);
                PackSliceValidBits(s_valid, vf, out_base, off, local_count, dst_valid);
            }
        }
        if (!is_ld_ovf) {
            const uint32_t tail_n = s_n;
            __syncthreads();
            if (tail_n > 0u) flush_cands(tail_n, tail_n);
        }
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}

template <typename EvalOp>
__global__ void HybridLdEvalBoolKernel(ExtStrInputDev src,
                                       const HybridSegSlice *__restrict__ d_ld,
                                       const uint32_t *__restrict__ d_ld_entry_base,
                                       const uint32_t *__restrict__ d_local_weights,
                                       uint32_t num_ld, uint32_t total_entries,
                                       typename EvalOp::HostArgs args, RegexReqLit req_lit,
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
                const bool hit = ContainsReqLitDev(ptr, len, req_lit) &&
                                 EvalOp::EvalBool(s_op, ptr, len, u);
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

template <typename EvalOp>
__global__ void HybridUncompBoolKernel(ExtStrInputDev src,
                                       const HybridSegSlice *__restrict__ d_uncomp,
                                       uint32_t num_uncomp, typename EvalOp::HostArgs args,
                                       RegexReqLit req_lit,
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
                    const bool hit = ContainsReqLitDev(sp.ptr, sp.len, req_lit) &&
                                     EvalOp::EvalBool(s_op, sp.ptr, sp.len, u);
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
        (!plan.all_valid_no_nulls && !b_val.Alloc(valid_words * sizeof(uint64_t))) ||
        !b_flags.Alloc(8u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 8u, stream)) ||
        (!plan.all_valid_no_nulls &&
         HipFail(hipMemsetAsync(b_val.ptr, 0, valid_words * sizeof(uint64_t), stream)))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_flags = b_flags.As<uint32_t>();
    auto *d_val = plan.all_valid_no_nulls ? nullptr : b_val.As<uint64_t>();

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
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (h_flags[1] != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    dst_out->dtype = TQEX_TCR_I64;
    dst_out->storage_kind = TQEX_TCR_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = row_count * sizeof(int64_t);
    dst_out->data = b_data.Release();
    if (!plan.all_valid_no_nulls && (h_flags[0] != 0u || !plan.h_null.empty())) {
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
    ScopedTcrBuf b_data(device_id), b_val(device_id), b_flags(device_id), b_eres(device_id),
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
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 12u, stream)) ||
        (!plan.all_valid_no_nulls &&
         HipFail(hipMemsetAsync(b_val.ptr, 0, valid_words * sizeof(uint64_t), stream)))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_flags = b_flags.As<uint32_t>();
    auto *d_cand_cnt = d_flags + 2;
    auto *d_val = plan.all_valid_no_nulls ? nullptr : b_val.As<uint64_t>();

    if (use_swar_prefilter && !plan.h_uncomp.empty()) {
        if (HipFail(hipMemsetAsync(b_data.ptr, 0, row_count, stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    auto build_byte_tiles = [&](const std::vector<HybridSegSlice> &slices, bool is_ld_bucket,
                                std::vector<HybridSwarByteTile> &tiles_out) {
        tiles_out.clear();
        const uint32_t min_bytes = (req_lit.icase != 0u) ? 1u : static_cast<uint32_t>(req_lit.len);
        for (uint32_t si = 0u; si < static_cast<uint32_t>(slices.size()); ++si) {
            const auto &seg = vnative->h_segs[slices[si].seg_idx];
            if (!is_ld_bucket && seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) continue;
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
            return TQEX_STRING_ERR_DEVICE_ALLOC;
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
                            return TQEX_STRING_ERR_KERNEL_LAUNCH;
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
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (h_flags[1] != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    dst_out->dtype = TQEX_TCR_BOOL;
    dst_out->storage_kind = TQEX_TCR_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = row_count;
    dst_out->data = b_data.Release();
    if (!plan.all_valid_no_nulls && (h_flags[0] != 0u || !plan.h_null.empty())) {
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
        (!plan.all_valid_no_nulls && !b_val.Alloc(valid_words * sizeof(uint64_t))) ||
        !b_meta.Alloc(16u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_meta.ptr, 0, 16u, stream)) ||
        HipFail(hipMemsetAsync(b_off.ptr, 0, sizeof(uint32_t), stream)) ||
        (!plan.all_valid_no_nulls &&
         HipFail(hipMemsetAsync(b_val.ptr, 0, valid_words * sizeof(uint64_t), stream)))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_flags = b_meta.As<uint32_t>();
    auto *d_total = reinterpret_cast<unsigned long long *>(d_flags + 2);
    auto *d_val = plan.all_valid_no_nulls ? nullptr : b_val.As<uint64_t>();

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
    if (!plan.all_valid_no_nulls && (h_meta.flags[0] != 0u || !plan.h_null.empty())) {
        dst_out->valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TQEX_STRING_OK;
}

} // namespace tqex_string_ext
