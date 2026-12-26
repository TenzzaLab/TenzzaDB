// SPDX-License-Identifier: Apache-2.0
// Unified O(|dict|) LocalDict / GlobalDict pushdown engine and fused zero-intermediate
// GPU string chain evaluator (CUDA & AMD ROCm HIP portable, wave32/wave64 safe).
// Supports:
//   - O(|dict|) evaluation for TENZZA_COL_VARCHAR_DICT and all-LOCAL_DICT TENZZA_COL_VARCHAR_NATIVE_COMP
//     across BOOL, I64, and VARCHAR transforms (REPLACE, SPLIT_PART, REGEXP, single-col CONCAT,
//     fused zero-intermediate chains, and StoreRef slice transforms).
//   - Fused single-pass LENGTH/STRLEN(TRIM/REPLACE/SUBSTR/LOWER/UPPER),
//     LOWER/UPPER(s) [NOT] LIKE pat (full Unicode), LOWER/UPPER/LEFT(TRIM(s)), TRIM(LOWER/UPPER(s)),
//     and contiguous StoreRef slice transforms without raw Gather unpack.
#pragma once

#include "runtime/gpu_device_profile.hpp"
#include "storage/block_fsst_sym_cache.hpp"
#include "string/string_extended_ops_common.hpp"
#ifndef TENZZA_DICT_TRANSFORMS_CORE_ONLY
#include "string/string_fsst_smem_helpers.hpp"
#include "string/string_hybrid_seg_dispatch.hpp"
#include "string/string_literal_replace.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace tenzza::string::ext {

constexpr int32_t kDictPushdownFallback = 1; // Internal non-error sentinel: use row kernel

struct DictPushdownDev {
    uint8_t is_global_dict = 0u; // 1 = TENZZA_COL_VARCHAR_DICT, 0 = all-LOCAL_DICT/DICT_FSST VNative
    uint8_t has_dict_fsst = 0u;
    uint8_t _pad[2]{};
    uint32_t total_entries = 0u;
    uint32_t seg_lo = 0u; // Inclusive segment range for LOCAL_DICT/DICT_FSST slice
    uint32_t seg_hi = 0u; // Exclusive segment range for LOCAL_DICT/DICT_FSST slice
    // Global dict pointers (entry 0 == "", entries 1..num_unique)
    const uint8_t *d_dict_bytes = nullptr;
    const uint32_t *d_dict_off = nullptr;
    const uint32_t *d_dict_len = nullptr;
    const uint32_t *d_row_codes = nullptr;
    // LocalDict / DICT_FSST pointers (entries mapped via d_seg_entry_base[seg_idx - seg_lo] + code)
    const VarcharNativeSegDesc *d_segs = nullptr;
    const uint32_t *d_seg_entry_base = nullptr; // size (seg_hi - seg_lo + 1)
    const uint32_t *d_idx = nullptr;
    const uint8_t *d_bytes = nullptr;
    const uint8_t *d_packed = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    const uint64_t *d_dict_valid_bits = nullptr;
    const int32_t *d_indexed_row_ids = nullptr;
    const uint32_t *d_local_weights = nullptr;
    const uint64_t *d_fsst_syms = nullptr;
    const uint8_t *d_fsst_slens = nullptr;
    uint64_t row_offset = 0ULL;
};

struct DictPushdownHost {
    bool eligible = false;
    DictPushdownDev dev{};
    std::vector<uint32_t> h_seg_entry_base;
    ScopedDeviceBuf d_seg_entry_base_buf;
    explicit DictPushdownHost(int32_t dev_id = 0) : d_seg_entry_base_buf(dev_id) {}
};

struct FlatByteCursor {
    const uint8_t *ptr = nullptr;
    uint32_t len = 0u;
    uint32_t pos = 0u;
    __device__ __forceinline__ bool Next(uint8_t &byte) {
        if (pos >= len) return false;
        byte = ptr[pos++];
        return true;
    }
};

struct FsstByteCursor {
    const uint8_t *ptr = nullptr;
    uint32_t len = 0u;
    const uint64_t *syms = nullptr;
    const uint8_t *slens = nullptr;
    ExtFsstCursor cur{};
    __device__ __forceinline__ bool Next(uint8_t &byte) {
        return cur.NextByte(ptr, len, syms, slens, byte);
    }
};

inline size_t MaxDictMaterializeBytes(int32_t device_id) {
    const auto prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const size_t cap_by_vram =
        (prof.total_vram_bytes > 0u) ? (prof.total_vram_bytes / 32u) : (128ULL << 20);
    const size_t hard_cap =
        (prof.total_vram_bytes >= (20ULL << 30))
            ? (768ULL << 20)
            : ((prof.total_vram_bytes >= (16ULL << 30)) ? (512ULL << 20) : (256ULL << 20));
    return std::min<size_t>(hard_cap, std::max<size_t>(16ULL << 20, cap_by_vram));
}

// Prepares O(|dict|) dictionary pushdown for TENZZA_COL_VARCHAR_DICT or LOCAL_DICT/DICT_FSST VNative.
// `strict_ratio_2x` requires total_entries * 2 <= eff_rows (for VARCHAR output materialization);
// for BOOL/I64 outputs, any total_entries < eff_rows is profitable.
inline bool PrepareDictPushdownHost(const ExtStrInputDev &src,
                                    const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                    const std::shared_ptr<GpuVarcharDictCol> &vdict,
                                    uint64_t eff_rows, bool strict_ratio_2x,
                                    int32_t device_id, hipStream_t stream,
                                    DictPushdownHost &out, bool allow_dict_fsst = true) {
    out = DictPushdownHost(device_id);
    if (eff_rows == 0ULL) return false;

    auto ratio_ok = [&](uint64_t entries) -> bool {
        if (entries == 0ULL) return false;
        if (strict_ratio_2x) return entries * 2ULL <= eff_rows && entries <= (1ULL << 25);
        return entries < eff_rows && entries <= (1ULL << 25);
    };

    if (src.kind == kInGlobalDict && vdict) {
        const uint64_t entries = static_cast<uint64_t>(vdict->num_unique) + 1ULL;
        if (!ratio_ok(entries)) return false;
        out.dev.is_global_dict = 1u;
        out.dev.total_entries = static_cast<uint32_t>(entries);
        out.dev.d_dict_bytes = vdict->d_dict_bytes;
        out.dev.d_dict_off = vdict->d_dict_off;
        out.dev.d_dict_len = vdict->d_dict_len;
        out.dev.d_row_codes = vdict->d_row_codes;
        out.dev.row_offset = src.row_offset;
        out.eligible = true;
        return true;
    }

    if (src.kind == kInTransientDict) {
        const uint64_t entries = static_cast<uint64_t>(src.num_segs_or_unique);
        if (!ratio_ok(entries)) return false;
        out.dev.is_global_dict = 2u;
        out.dev.total_entries = static_cast<uint32_t>(entries);
        out.dev.d_dict_bytes = src.d_bytes;
        out.dev.d_dict_off = src.d_offsets;
        out.dev.d_dict_len = src.d_lengths;
        out.dev.d_row_codes = src.d_codes;
        out.dev.d_valid_bits = src.d_valid_bits;
        out.dev.d_dict_valid_bits = src.d_dict_valid_bits;
        out.dev.d_indexed_row_ids = src.d_indexed_row_ids;
        out.dev.row_offset = src.row_offset;
        out.eligible = true;
        return true;
    }

    if ((src.kind == kInVNativeNoFsst || src.kind == kInVNativeFsst) && vnative &&
        vnative->num_segs > 0u && vnative->h_segs.size() == vnative->num_segs) {
        const uint64_t r_start = src.row_offset;
        const uint64_t r_end = src.row_offset + eff_rows;
        uint32_t seg_lo = 0u;
        uint32_t seg_hi = vnative->num_segs;
        while (seg_lo < vnative->num_segs &&
               vnative->h_segs[seg_lo].row_start +
                       static_cast<uint64_t>(vnative->h_segs[seg_lo].row_count) <=
                   r_start) {
            ++seg_lo;
        }
        seg_hi = seg_lo;
        uint64_t total_entries = 0ULL;
        bool has_df = false;
        while (seg_hi < vnative->num_segs && vnative->h_segs[seg_hi].row_start < r_end) {
            const auto &seg = vnative->h_segs[seg_hi];
            if (!tenzza::storage::IsDecodableDictSeg(
                    seg, vnative->d_fsst_syms, vnative->d_fsst_slens, allow_dict_fsst)) {
                return false;
            }
            if (tenzza::storage::IsDictFsstSeg(seg)) has_df = true;
            total_entries += static_cast<uint64_t>(seg.num_entries);
            if (total_entries > (1ULL << 25)) return false;
            ++seg_hi;
        }
        if (seg_lo >= seg_hi || !ratio_ok(total_entries)) return false;

        const uint32_t nsegs = seg_hi - seg_lo;
        out.h_seg_entry_base.resize(static_cast<size_t>(nsegs) + 1u, 0u);
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < nsegs; ++i) {
            out.h_seg_entry_base[i] = acc;
            acc += vnative->h_segs[seg_lo + i].num_entries;
        }
        out.h_seg_entry_base[nsegs] = acc;

        if (!out.d_seg_entry_base_buf.Alloc(
                out.h_seg_entry_base.size() * sizeof(uint32_t))) {
            return false;
        }
        if (HipFail(hipMemcpyAsync(out.d_seg_entry_base_buf.ptr, out.h_seg_entry_base.data(),
                                   out.h_seg_entry_base.size() * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return false;
        }
        out.dev.is_global_dict = 0u;
        out.dev.has_dict_fsst = has_df ? 1u : 0u;
        out.dev.total_entries = acc;
        out.dev.seg_lo = seg_lo;
        out.dev.seg_hi = seg_hi;
        out.dev.d_segs = vnative->d_segs;
        out.dev.d_seg_entry_base = out.d_seg_entry_base_buf.As<uint32_t>();
        out.dev.d_idx = vnative->d_idx;
        out.dev.d_bytes = vnative->d_bytes;
        out.dev.d_packed = vnative->d_packed;
        out.dev.d_valid_bits = vnative->d_valid_bits;
        out.dev.d_local_weights = vnative->d_local_weights;
        out.dev.d_fsst_syms = vnative->d_fsst_syms;
        out.dev.d_fsst_slens = vnative->d_fsst_slens;
        out.dev.row_offset = src.row_offset;
        out.eligible = true;
        return true;
    }
    return false;
}

// Reads dictionary entry `eid` (0..total_entries-1). Returns false iff entry represents NULL.
__device__ __forceinline__ bool ReadDictEntryDev(const DictPushdownDev &dp, uint32_t eid,
                                                 const uint8_t *&ptr_out, uint32_t &len_out) {
    ptr_out = nullptr;
    len_out = 0u;
    if (dp.is_global_dict == 1u) {
        if (eid == 0u || eid >= dp.total_entries) return true; // entry 0 is valid ""
        len_out = dp.d_dict_len[eid];
        ptr_out = (len_out > 0u) ? (dp.d_dict_bytes + dp.d_dict_off[eid]) : nullptr;
        return true;
    }
    if (dp.is_global_dict == 2u) {
        if (eid >= dp.total_entries ||
            !tenzza::runtime::prim::BitmaskRowValid(dp.d_dict_valid_bits, eid)) {
            return false;
        }
        const uint32_t off = dp.d_dict_off[eid];
        len_out = dp.d_dict_len ? dp.d_dict_len[eid] : (dp.d_dict_off[eid + 1u] - off);
        ptr_out = (len_out > 0u && dp.d_dict_bytes) ? (dp.d_dict_bytes + off) : nullptr;
        return true;
    }
    const uint32_t nsegs = dp.seg_hi - dp.seg_lo;
    uint32_t lo = 0u;
    uint32_t hi = nsegs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (dp.d_seg_entry_base[mid] <= eid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const uint32_t code = eid - dp.d_seg_entry_base[lo];
    const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
        dp.d_segs[dp.seg_lo + lo], nullptr, dp.d_idx, dp.d_bytes, dp.d_local_weights);
    if (sv.IsNullCode(code) || sv.IsUnreferenced(code)) return false;
    const auto sp = sv.ReadEntryRaw(code);
    if (sp.is_null) return false;
    ptr_out = sp.ptr;
    len_out = sp.len;
    return true;
}

// Reads dictionary entry `eid` (0..total_entries-1) as raw or FSST span. Returns false iff NULL.
__device__ __forceinline__ bool ReadDictEntrySpanDev(const DictPushdownDev &dp, uint32_t eid,
                                                     ExtStrRowRawOrFsst &sp_out) {
    sp_out = ExtStrRowRawOrFsst{};
    if (dp.is_global_dict != 0u) {
        return ReadDictEntryDev(dp, eid, sp_out.ptr, sp_out.len);
    }
    const uint32_t nsegs = dp.seg_hi - dp.seg_lo;
    uint32_t lo = 0u;
    uint32_t hi = nsegs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (dp.d_seg_entry_base[mid] <= eid) lo = mid;
        else hi = mid;
    }
    const uint32_t code = eid - dp.d_seg_entry_base[lo];
    const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
        dp.d_segs[dp.seg_lo + lo], nullptr, dp.d_idx, dp.d_bytes, dp.d_local_weights, nullptr,
        dp.d_fsst_syms, dp.d_fsst_slens);
    if (sv.IsNullCode(code) || sv.IsUnreferenced(code)) return false;
    const auto sp = sv.ReadEntryRaw(code);
    if (sp.is_null) return false;
    sp_out.ptr = sp.ptr;
    sp_out.len = sp.len;
    if (sp.is_fsst != 0u) {
        sp_out.is_fsst = true;
        sp_out.fsst_syms = sv.FsstSyms();
        sp_out.fsst_slens = sv.FsstSlens();
    }
    return true;
}

// Maps output row `row` (0..eff_rows-1) to its dictionary entry index `eid_out`.
// Returns false iff the row is SQL NULL. Uses block-cached segment descriptor on LOCAL_DICT.
__device__ __forceinline__ bool LookupRowDictEntryDev(const DictPushdownDev &dp, uint64_t row,
                                                      const BlockVNativeSegCache *cache_opt,
                                                      uint32_t &eid_out) {
    eid_out = 0u;
    const uint64_t abs_row = dp.row_offset + row;
    if (dp.is_global_dict == 1u) {
        const uint32_t code = dp.d_row_codes[abs_row];
        if (code == 0xFFFFFFFFu) return false;
        eid_out = (code < dp.total_entries) ? code : 0u;
        return true;
    }
    if (dp.is_global_dict == 2u) {
        uint64_t src_r = abs_row;
        if (dp.d_indexed_row_ids != nullptr) {
            const int32_t mapped = dp.d_indexed_row_ids[abs_row];
            if (mapped < 0) return false;
            src_r = static_cast<uint64_t>(mapped);
        }
        if (!tenzza::runtime::prim::BitmaskRowValid(dp.d_valid_bits, src_r)) return false;
        const uint32_t code = dp.d_row_codes[src_r];
        if (code == 0xFFFFFFFFu || code >= dp.total_entries ||
            !tenzza::runtime::prim::BitmaskRowValid(dp.d_dict_valid_bits, code)) {
            return false;
        }
        eid_out = code;
        return true;
    }
    uint32_t seg_idx = 0xFFFFFFFFu;
    VarcharNativeSegDesc seg{};
    if (cache_opt != nullptr && cache_opt->uniform != 0u) {
        seg_idx = cache_opt->seg_idx;
        seg = cache_opt->seg;
    } else {
        const uint32_t rel = FindVNativeSegDev(dp.d_segs + dp.seg_lo, dp.seg_hi - dp.seg_lo, abs_row);
        if (rel == 0xFFFFFFFFu) return false;
        seg_idx = dp.seg_lo + rel;
        seg = dp.d_segs[seg_idx];
    }
    const uint32_t local_r = static_cast<uint32_t>(abs_row - seg.row_start);
    const uint64_t *vwords = (seg.valid_kind == TENZZA_VALID_BITMASK && dp.d_valid_bits)
                                 ? (dp.d_valid_bits + (seg.valid_off >> 3u))
                                 : nullptr;
    if (!tenzza::tl::ValidityBitIsValid(seg.valid_kind, vwords, local_r)) return false;
    const uint8_t *seg_packed = dp.d_packed ? (dp.d_packed + seg.packed_off) : nullptr;
    const uint32_t code = tenzza::tl::UnpackBitpackedU32(seg_packed, local_r, seg.bit_width);
    if (code == 0u || code >= seg.num_entries) return false;
    eid_out = dp.d_seg_entry_base[seg_idx - dp.seg_lo] + code;
    return true;
}

__device__ __forceinline__ void LoadDictBlockSegCache(const DictPushdownDev &dp,
                                                      uint64_t block_row, uint64_t total_rows,
                                                      BlockVNativeSegCache &s_cache) {
    __syncthreads();
    if (dp.is_global_dict == 0u && block_row < total_rows) {
        if (threadIdx.x == 0u) {
            const uint64_t r0 = dp.row_offset + block_row;
            const uint64_t bend =
                (block_row + kBlockThreads < total_rows) ? (block_row + kBlockThreads) : total_rows;
            const uint64_t r_last = dp.row_offset + bend - 1ULL;
            const uint32_t rel =
                FindVNativeSegDev(dp.d_segs + dp.seg_lo, dp.seg_hi - dp.seg_lo, r0);
            if (rel != 0xFFFFFFFFu) {
                const uint32_t si = dp.seg_lo + rel;
                const VarcharNativeSegDesc seg = dp.d_segs[si];
                if (r_last < seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                    s_cache.seg = seg;
                    s_cache.seg_idx = si;
                    s_cache.uniform = 1u;
                } else {
                    s_cache.seg_idx = 0xFFFFFFFFu;
                    s_cache.uniform = 0u;
                }
            } else {
                s_cache.seg_idx = 0xFFFFFFFFu;
                s_cache.uniform = 0u;
            }
        }
    } else if (threadIdx.x == 0u) {
        s_cache.seg_idx = 0xFFFFFFFFu;
        s_cache.uniform = 0u;
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Generic O(|dict|) Templated Unary Fixed-Width Pushdown (VNative/Dict/FSST)
// ---------------------------------------------------------------------------

template <int kUnused = 0>
__global__ void DictPopcountMaskKernel(const uint64_t *__restrict__ d_mask, uint64_t nrows,
                                       unsigned long long *__restrict__ d_out) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t nw = (nrows + 63ULL) >> 6u;
    const uint64_t rem = nrows & 63ULL;
    const uint64_t last_m = (rem == 0ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
    uint64_t acc = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; w < nw; w += stride) {
        uint64_t word = d_mask[w];
        if (w + 1ULL == nw) word &= last_m;
        acc += static_cast<uint64_t>(__popcll(word));
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] > 0ULL) atomicAdd(d_out, static_cast<unsigned long long>(s_sum[0]));
}

constexpr uint8_t kDictEntryStateOvf = 0x40u; // Entry FSST > fast stack cap; re-eval via side-list
constexpr uint64_t kDictOvfBatchMaxBytes = 64ULL << 20;

template <typename OutT, typename EntryFn>
__global__ void DictEvalUnaryFixedKernel(DictPushdownDev dp, EntryFn fn,
                                         OutT *__restrict__ d_entry_vals,
                                         uint8_t *__restrict__ d_entry_state,
                                         uint32_t *__restrict__ d_ovf_count) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_seg_uniform;
    __shared__ uint32_t s_seg_base;
    __shared__ VarcharNativeSegDesc s_seg_desc;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    const uint32_t tid = threadIdx.x;
    const uint32_t n = dp.total_entries;
    const uint32_t stride = gridDim.x * kBlockThreads;
    const bool check_fsst = (dp.is_global_dict == 0u && dp.has_dict_fsst != 0u);
    const uint32_t nsegs = dp.seg_hi - dp.seg_lo;
    uint32_t l_ovf = 0u;
    for (uint32_t br = blockIdx.x * kBlockThreads; br < n; br += stride) {
        if (check_fsst) {
            __syncthreads();
            if (tid == 0u) {
                uint32_t lo = 0u, hi = nsegs;
                while (lo + 1u < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (dp.d_seg_entry_base[mid] <= br) lo = mid;
                    else hi = mid;
                }
                const uint32_t bend = (br + kBlockThreads < n) ? (br + kBlockThreads) : n;
                const VarcharNativeSegDesc seg = dp.d_segs[dp.seg_lo + lo];
                if (bend <= dp.d_seg_entry_base[lo + 1u] &&
                    tenzza::storage::IsDictFsstSeg(seg) && seg.has_symtable) {
                    s_seg_uniform = 1u;
                    s_seg_base = dp.d_seg_entry_base[lo];
                    s_seg_desc = seg;
                } else {
                    s_seg_uniform = 0u;
                }
            }
            __syncthreads();
            if (s_seg_uniform != 0u) {
                s_fsst.Load(dp.d_fsst_syms, dp.d_fsst_slens, s_seg_desc.fsst_seg_id,
                            loaded_fsst_seg);
            }
        }
        const uint32_t eid = br + tid;
        if (eid < n) {
            ExtStrRowRawOrFsst sp{};
            bool has_val = false;
            if (check_fsst && s_seg_uniform != 0u) {
                const uint32_t code = eid - s_seg_base;
                const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
                    s_seg_desc, nullptr, dp.d_idx, dp.d_bytes, dp.d_local_weights, nullptr,
                    dp.d_fsst_syms, dp.d_fsst_slens);
                if (!sv.IsNullCode(code) && !sv.IsUnreferenced(code)) {
                    const auto rsp = sv.ReadEntryRaw(code);
                    if (!rsp.is_null) {
                        sp.ptr = rsp.ptr;
                        sp.len = rsp.len;
                        if (rsp.is_fsst != 0u) {
                            sp.is_fsst = 1u;
                            sp.fsst_syms = s_fsst.sym;
                            sp.fsst_slens = s_fsst.slen;
                        }
                        has_val = true;
                    }
                }
            } else {
                has_val = ReadDictEntrySpanDev(dp, eid, sp);
            }
            OutT out_v{};
            uint8_t state = 0u;
            if (has_val) {
                uint8_t err_m = 0u;
                const bool ok = fn(sp, out_v, err_m);
                if ((err_m & kDictEntryStateOvf) != 0u) {
                    state = kDictEntryStateOvf;
                    ++l_ovf;
                } else {
                    state = static_cast<uint8_t>((ok ? 0x80u : 0u) | (err_m & 0x3Fu));
                }
            }
            d_entry_vals[eid] = out_v;
            d_entry_state[eid] = state;
        }
    }
    if (l_ovf != 0u) atomicAdd(d_ovf_count, l_ovf);
}

template <int kUnused = 0>
__global__ void DictCollectOvfEidsKernel(DictPushdownDev dp,
                                         const uint8_t *__restrict__ d_entry_state,
                                         uint32_t *__restrict__ d_ovf_eids,
                                         uint32_t *__restrict__ d_ovf_lens,
                                         uint32_t *__restrict__ d_ovf_pos, uint32_t max_ovf) {
    const uint32_t n = dp.total_entries;
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n; eid += stride) {
        if (d_entry_state[eid] != kDictEntryStateOvf) continue;
        const uint32_t slot = atomicAdd(d_ovf_pos, 1u);
        if (slot < max_ovf) {
            ExtStrRowRawOrFsst sp{};
            uint32_t dlen = 0u;
            if (ReadDictEntrySpanDev(dp, eid, sp)) {
                const uint64_t l64 =
                    (sp.is_fsst != 0u) ? ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens)
                                       : static_cast<uint64_t>(sp.len);
                dlen = (l64 < kMaxU32) ? static_cast<uint32_t>(l64) : 0xFFFFFFFFu;
            }
            d_ovf_eids[slot] = eid;
            d_ovf_lens[slot] = dlen;
        }
    }
}

template <typename OutT, typename EntryFn>
__global__ void DictEvalOvfBatchKernel(DictPushdownDev dp, EntryFn fn,
                                       const uint32_t *__restrict__ d_batch_eids,
                                       const uint64_t *__restrict__ d_batch_offs,
                                       const uint32_t *__restrict__ d_batch_lens,
                                       uint32_t batch_count, uint8_t *__restrict__ d_batch_buf,
                                       OutT *__restrict__ d_entry_vals,
                                       uint8_t *__restrict__ d_entry_state) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t idx = blockIdx.x * kBlockThreads + threadIdx.x; idx < batch_count; idx += stride) {
        const uint32_t eid = d_batch_eids[idx];
        const uint32_t dlen = d_batch_lens[idx];
        if (dlen == 0xFFFFFFFFu) {
            d_entry_vals[eid] = OutT{};
            d_entry_state[eid] = static_cast<uint8_t>(kExtFlagUnsup & 0x3Fu);
            continue;
        }
        ExtStrRowRawOrFsst sp{};
        OutT out_v{};
        uint8_t state = 0u;
        if (ReadDictEntrySpanDev(dp, eid, sp)) {
            uint8_t err_m = 0u;
            bool ok = false;
            if (sp.is_fsst != 0u) {
                uint8_t *dst = d_batch_buf + d_batch_offs[idx];
                const uint32_t dec_n =
                    (dlen > 0u)
                        ? tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len, sp.fsst_syms,
                                                       sp.fsst_slens, dst, 0u)
                        : 0u;
                ExtStrRowRawOrFsst flat_sp{};
                flat_sp.ptr = (dec_n > 0u) ? dst : nullptr;
                flat_sp.len = dec_n;
                flat_sp.is_fsst = 0u;
                ok = fn(flat_sp, out_v, err_m);
            } else {
                ok = fn(sp, out_v, err_m);
            }
            state = static_cast<uint8_t>((ok ? 0x80u : 0u) | (err_m & 0x3Fu));
        }
        d_entry_vals[eid] = out_v;
        d_entry_state[eid] = state;
    }
}

template <typename OutT>
__global__ void DictBroadcastUnaryFixedKernel(DictPushdownDev dp,
                                              const OutT *__restrict__ d_entry_vals,
                                              const uint8_t *__restrict__ d_entry_state,
                                              const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                              OutT *__restrict__ dst_out,
                                              uint64_t *__restrict__ dst_valid,
                                              uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        LoadDictBlockSegCache(dp, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            uint32_t eid = 0u;
            if (!active || !LookupRowDictEntryDev(dp, row, &s_cache, eid)) {
                dst_out[row] = OutT{};
                l_null = 1u;
            } else {
                const uint8_t st = d_entry_state[eid];
                const uint8_t em = static_cast<uint8_t>(st & 0x7Fu);
                if (em != 0u) l_err |= em;
                if ((st & 0x80u) != 0u) {
                    vf = 1u;
                    dst_out[row] = d_entry_vals[eid];
                } else {
                    dst_out[row] = OutT{};
                    l_null = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
}

// Evaluates any unary VARCHAR -> fixed-width/bool op in O(|dict|) on LOCAL_DICT / DICT_FSST /
// GlobalDict / TransientDict when profitable and within VRAM budget. Supports 2-pass long-entry
// FSST spillover via `kDictEntryStateOvf` so >512B dict entries never abort to 100M flat.
// Returns kDictPushdownFallback if ineligible. On TENZZA_STRING_OK, sets `err_flags_out`;
// populates `dst_out` iff err_flags_out == 0.
template <typename OutT, typename EntryFn>
inline int32_t TryEvalUnaryFixedOpOnVNativeDict(
    const ExtStrInputDev &src, const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
    const std::shared_ptr<GpuVarcharDictCol> &vdict, const uint64_t *d_fb, uint64_t nrows,
    EntryFn entry_fn, uint32_t &err_flags_out, TenzzaColumnView *dst_out, int32_t device_id,
    hipStream_t stream_opt = nullptr) {
    err_flags_out = 0u;
    if (nrows == 0ULL || src.row_count != nrows) return kDictPushdownFallback;

    DefaultStreamFence fence;
    tenzza::runtime::arena_pool::ExecSlotLease sc;
    hipStream_t stream = stream_opt;
    if (stream == nullptr) {
        sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return kDictPushdownFallback;
        }
        stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    DictPushdownHost dph(device_id);
    ScopedDeviceBuf b_evals(device_id), b_estate(device_id), b_meta(device_id), b_data(device_id),
        b_valid(device_id);
    StreamSyncGuard guard(stream);
    if (!PrepareDictPushdownHost(src, vnative, vdict, nrows, false, device_id, stream, dph, true)) {
        return kDictPushdownFallback;
    }
    const uint32_t n_ent = dph.dev.total_entries;
    const uint64_t dict_bytes = static_cast<uint64_t>(n_ent) * (sizeof(OutT) + sizeof(uint8_t));
    if (dict_bytes > MaxDictMaterializeBytes(device_id)) {
        guard.dirty = true;
        return kDictPushdownFallback;
    }
    if (!b_meta.Alloc(16u)) {
        guard.dirty = true;
        return kDictPushdownFallback;
    }
    guard.dirty = true;
    if (d_fb != nullptr && n_ent > 131072u) {
        if (HipFail(hipMemsetAsync(b_meta.ptr, 0, sizeof(unsigned long long), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t nw = static_cast<uint32_t>(NumBitmaskWords(nrows));
        DictPopcountMaskKernel<0><<<GridBlocksFor(nw), kBlockThreads, 0, stream>>>(
            d_fb, nrows, b_meta.As<unsigned long long>());
        unsigned long long h_act = 0ULL;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&h_act, b_meta.ptr, sizeof(h_act), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if (static_cast<uint64_t>(n_ent) >= static_cast<uint64_t>(h_act)) {
            return kDictPushdownFallback;
        }
    }
    if (!b_evals.Alloc(static_cast<uint64_t>(n_ent) * sizeof(OutT)) ||
        !b_estate.Alloc(static_cast<uint64_t>(n_ent)) ||
        !b_data.Alloc(nrows * sizeof(OutT)) ||
        !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
        return kDictPushdownFallback;
    }
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(b_meta.ptr, 0, 16u, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_meta_u32 = b_meta.As<uint32_t>();
    DictEvalUnaryFixedKernel<OutT, EntryFn><<<GridBlocksFor(n_ent), kBlockThreads, 0, stream>>>(
        dph.dev, entry_fn, b_evals.As<OutT>(), b_estate.As<uint8_t>(), d_meta_u32 + 2);
    uint32_t h_ovf = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_ovf, d_meta_u32 + 2, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if (h_ovf > 0u) {
        const uint32_t ovf_n = h_ovf;
        ScopedDeviceBuf b_ovf_eids(device_id), b_ovf_lens(device_id), b_ovf_pos(device_id),
            b_batch_offs(device_id), b_batch_buf(device_id);
        StreamSyncGuard ovf_guard(stream);
        if (!b_ovf_eids.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint32_t)) ||
            !b_ovf_lens.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint32_t)) ||
            !b_ovf_pos.Alloc(sizeof(uint32_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        ovf_guard.dirty = true;
        if (HipFail(hipMemsetAsync(b_ovf_pos.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        DictCollectOvfEidsKernel<0><<<GridBlocksFor(n_ent), kBlockThreads, 0, stream>>>(
            dph.dev, b_estate.As<uint8_t>(), b_ovf_eids.As<uint32_t>(), b_ovf_lens.As<uint32_t>(),
            b_ovf_pos.As<uint32_t>(), ovf_n);
        std::vector<uint32_t> h_ovf_lens(ovf_n, 0u);
        uint32_t h_collected = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_ovf_lens.data(), b_ovf_lens.ptr,
                                   static_cast<size_t>(ovf_n) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&h_collected, b_ovf_pos.ptr, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        ovf_guard.dirty = false;
        const uint32_t eff_n = (h_collected < ovf_n) ? h_collected : ovf_n;
        struct OvfBatch {
            uint32_t lo;
            uint32_t cnt;
            uint64_t bytes;
        };
        std::vector<OvfBatch> batches;
        uint64_t max_batch_bytes = 0ULL;
        uint32_t max_batch_cnt = 0u;
        for (uint32_t i = 0u; i < eff_n;) {
            uint32_t j = i;
            uint64_t acc = 0ULL;
            while (j < eff_n) {
                const uint32_t L = (h_ovf_lens[j] == 0xFFFFFFFFu) ? 0u : h_ovf_lens[j];
                if (j > i && acc + L > kDictOvfBatchMaxBytes) break;
                acc += L;
                ++j;
            }
            const uint32_t cnt = j - i;
            batches.push_back(OvfBatch{i, cnt, acc});
            if (acc > max_batch_bytes) max_batch_bytes = acc;
            if (cnt > max_batch_cnt) max_batch_cnt = cnt;
            i = j;
        }
        if (max_batch_cnt > 0u) {
            if (!b_batch_offs.Alloc(static_cast<uint64_t>(max_batch_cnt) * sizeof(uint64_t)) ||
                (max_batch_bytes > 0ULL && !b_batch_buf.Alloc(max_batch_bytes))) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }
            std::vector<uint64_t> h_offs(max_batch_cnt, 0ULL);
            for (const auto &bt : batches) {
                uint64_t off = 0ULL;
                for (uint32_t k = 0u; k < bt.cnt; ++k) {
                    h_offs[k] = off;
                    const uint32_t L = h_ovf_lens[bt.lo + k];
                    if (L != 0xFFFFFFFFu) off += L;
                }
                ovf_guard.dirty = true;
                if (HipFail(hipMemcpyAsync(b_batch_offs.ptr, h_offs.data(),
                                           static_cast<size_t>(bt.cnt) * sizeof(uint64_t),
                                           hipMemcpyHostToDevice, stream))) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
                DictEvalOvfBatchKernel<OutT, EntryFn>
                    <<<GridBlocksFor(bt.cnt), kBlockThreads, 0, stream>>>(
                        dph.dev, entry_fn, b_ovf_eids.As<uint32_t>() + bt.lo,
                        b_batch_offs.As<uint64_t>(), b_ovf_lens.As<uint32_t>() + bt.lo, bt.cnt,
                        b_batch_buf.As<uint8_t>(), b_evals.As<OutT>(), b_estate.As<uint8_t>());
                if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
                ovf_guard.dirty = false;
            }
        }
    }

    guard.dirty = true;
    DictBroadcastUnaryFixedKernel<OutT><<<GridBlocksFor(nrows), kBlockThreads, 0, stream>>>(
        dph.dev, b_evals.As<OutT>(), b_estate.As<uint8_t>(), d_fb, nrows, b_data.As<OutT>(),
        b_valid.As<uint64_t>(), d_meta_u32);
    uint32_t h_flags[2] = {0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_flags, b_meta.ptr, sizeof(h_flags), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    err_flags_out = h_flags[1] & 0x3Fu;
    if (err_flags_out == 0u) {
        dst_out->d_data = b_data.Release();
        if (h_flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
    }
    return TENZZA_STRING_OK;
}

template <int kUnused = 0>
__global__ void DictBroadcastVarcharMeasureCoreKernel(
    DictPushdownDev dp, const uint32_t *__restrict__ d_entry_len,
    const uint8_t *__restrict__ d_entry_err, const uint64_t *__restrict__ d_fb, uint64_t row_count,
    uint32_t *__restrict__ d_row_len, uint32_t *__restrict__ dst_offsets,
    uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_flags,
    unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t l_bytes = 0ULL;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadDictBlockSegCache(dp, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active =
                (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            uint32_t eid = 0u;
            if (active && LookupRowDictEntryDev(dp, row, &s_cache, eid)) {
                vf = 1u;
                if (d_entry_err != nullptr) {
                    const uint8_t e = d_entry_err[eid];
                    if (e != 0u) l_err |= e;
                }
                const uint32_t rlen = d_entry_len[eid];
                d_row_len[row] = rlen;
                l_bytes += rlen;
            } else {
                d_row_len[row] = 0u;
                l_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <int kUnused = 0>
__global__ void DictBroadcastVarcharCopyCoreKernel(
    DictPushdownDev dp, const uint8_t *__restrict__ d_entry_bytes,
    const uint32_t *__restrict__ d_entry_off, const uint32_t *__restrict__ d_entry_len,
    const uint64_t *__restrict__ d_fb, uint64_t row_count, const uint32_t *__restrict__ dst_offsets,
    uint8_t *__restrict__ dst_bytes) {
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadDictBlockSegCache(dp, br, row_count, s_cache);
        const uint64_t row = br + tid;
        if (row >= row_count) continue;
        if (d_fb != nullptr && !tenzza::runtime::prim::BitmaskRowValid(d_fb, row)) continue;
        uint32_t eid = 0u;
        if (!LookupRowDictEntryDev(dp, row, &s_cache, eid)) continue;
        const uint32_t rlen = d_entry_len[eid];
        if (rlen == 0u) continue;
        CopyBytesSimple(dst_bytes + dst_offsets[row], d_entry_bytes + d_entry_off[eid], rlen);
    }
}

inline int32_t BroadcastDictVarcharCoreOutput(const DictPushdownDev &dp,
                                              const uint8_t *d_entry_bytes,
                                              const uint32_t *d_entry_off,
                                              const uint32_t *d_entry_len, const uint64_t *d_fb,
                                              uint64_t row_count, TenzzaColumnView *dst_out,
                                              int32_t device_id, hipStream_t stream,
                                              const uint8_t *d_entry_err = nullptr,
                                              uint32_t *err_flags_out = nullptr) {
    if (err_flags_out != nullptr) *err_flags_out = 0u;
    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedDeviceBuf b_off(device_id), b_len(device_id), b_val(device_id), b_data(device_id),
        b_scan_tmp(device_id), b_meta(device_id);
    struct MetaPod {
        uint32_t flags[2];
        unsigned long long total_bytes;
    } h_meta{};
    StreamSyncGuard guard(stream);
    if (!b_off.Alloc((row_count + 1ULL) * sizeof(uint32_t)) ||
        !b_len.Alloc(row_count * sizeof(uint32_t)) ||
        !b_val.Alloc(valid_words * sizeof(uint64_t)) || !b_meta.Alloc(16u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(b_meta.ptr, 0, 16u, stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    auto *d_flags = b_meta.As<uint32_t>();
    auto *d_total = reinterpret_cast<unsigned long long *>(d_flags + 2);
    size_t scan_tmp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                                    b_off.As<uint32_t>() + 1,
                                                    static_cast<size_t>(row_count), stream)) ||
        !b_scan_tmp.Alloc(scan_tmp_bytes)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    const uint32_t grid = GridBlocksFor(row_count);
    DictBroadcastVarcharMeasureCoreKernel<0><<<grid, kBlockThreads, 0, stream>>>(
        dp, d_entry_len, d_entry_err, d_fb, row_count, b_len.As<uint32_t>(), b_off.As<uint32_t>(),
        b_val.As<uint64_t>(), d_flags, d_total);
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(b_scan_tmp.ptr, scan_tmp_bytes,
                                                    b_len.As<uint32_t>(), b_off.As<uint32_t>() + 1,
                                                    static_cast<size_t>(row_count), stream)) ||
        HipFail(hipMemcpyAsync(&h_meta, b_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (err_flags_out != nullptr) *err_flags_out = h_meta.flags[1];
    if (h_meta.flags[1] != 0u) return TENZZA_STRING_OK;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_bytes);
    if (total_bytes > kMaxExtOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        DictBroadcastVarcharCopyCoreKernel<0><<<grid, kBlockThreads, 0, stream>>>(
            dp, d_entry_bytes, d_entry_off, d_entry_len, d_fb, row_count, b_off.As<uint32_t>(),
            b_data.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    dst_out->dtype = TENZZA_DTYPE_VARCHAR;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_off.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_len.Release());
    if (h_meta.flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TENZZA_STRING_OK;
}

#ifndef TENZZA_DICT_TRANSFORMS_CORE_ONLY

// ---------------------------------------------------------------------------
// Generic O(|dict|) Broadcast Kernels (BOOL, I64, VARCHAR)
// ---------------------------------------------------------------------------

__global__ void DictBroadcastBoolKernel(DictPushdownDev dp,
                                        const uint8_t *__restrict__ d_entry_res,
                                        uint64_t row_count, uint8_t *__restrict__ dst_bool,
                                        uint64_t *__restrict__ dst_valid,
                                        uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadDictBlockSegCache(dp, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            uint32_t eid = 0u;
            if (LookupRowDictEntryDev(dp, row, &s_cache, eid)) {
                vf = 1u;
                const uint8_t v = d_entry_res[eid];
                if (v > 1u) {
                    l_unsup = 1u;
                    dst_bool[row] = 0u;
                } else {
                    dst_bool[row] = v;
                }
            } else {
                dst_bool[row] = 0u;
                l_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void DictBroadcastI64Kernel(DictPushdownDev dp,
                                       const int64_t *__restrict__ d_entry_res,
                                       uint64_t row_count, int64_t *__restrict__ dst_i64,
                                       uint64_t *__restrict__ dst_valid,
                                       uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadDictBlockSegCache(dp, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            uint32_t eid = 0u;
            if (LookupRowDictEntryDev(dp, row, &s_cache, eid)) {
                vf = 1u;
                const int64_t v = d_entry_res[eid];
                if (v < 0LL) {
                    l_unsup = 1u;
                    dst_i64[row] = 0LL;
                } else {
                    dst_i64[row] = v;
                }
            } else {
                dst_i64[row] = 0LL;
                l_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void DictBroadcastVarcharMeasureKernel(DictPushdownDev dp,
                                                  const uint32_t *__restrict__ d_entry_len,
                                                  const uint8_t *__restrict__ d_entry_err,
                                                  uint64_t row_count,
                                                  uint32_t *__restrict__ d_row_len,
                                                  uint32_t *__restrict__ dst_offsets,
                                                  uint64_t *__restrict__ dst_valid,
                                                  uint32_t *__restrict__ d_flags,
                                                  unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t l_bytes = 0ULL;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadDictBlockSegCache(dp, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            uint32_t eid = 0u;
            if (LookupRowDictEntryDev(dp, row, &s_cache, eid)) {
                vf = 1u;
                if (d_entry_err != nullptr) {
                    const uint8_t e = d_entry_err[eid];
                    if (e != 0u) l_err |= e;
                }
                const uint32_t rlen = d_entry_len[eid];
                d_row_len[row] = rlen;
                l_bytes += rlen;
            } else {
                d_row_len[row] = 0u;
                l_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

__global__ void DictBroadcastVarcharCopyKernel(DictPushdownDev dp,
                                               const uint8_t *__restrict__ d_entry_bytes,
                                               const uint32_t *__restrict__ d_entry_off,
                                               const uint32_t *__restrict__ d_entry_len,
                                               uint64_t row_count,
                                               const uint32_t *__restrict__ dst_offsets,
                                               uint8_t *__restrict__ dst_bytes) {
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadDictBlockSegCache(dp, br, row_count, s_cache);
        const uint64_t row = br + tid;
        if (row >= row_count) continue;
        uint32_t eid = 0u;
        if (!LookupRowDictEntryDev(dp, row, &s_cache, eid)) continue;
        const uint32_t rlen = d_entry_len[eid];
        if (rlen == 0u) continue;
        HybridCopyBytesFastDev(dst_bytes + dst_offsets[row], d_entry_bytes + d_entry_off[eid], rlen);
    }
}

// ---------------------------------------------------------------------------
// O(|dict|) Entry Kernels for REPLACE, SPLIT_PART, and Single-Col + Const CONCAT
// ---------------------------------------------------------------------------

__global__ void DictReplaceMeasureKernel(DictPushdownDev dp, uint8_t mode,
                                         const uint8_t *__restrict__ d_from, uint32_t from_len,
                                         const uint8_t *__restrict__ d_to, uint32_t to_len,
                                         uint32_t *__restrict__ d_entry_len,
                                         uint8_t *__restrict__ d_entry_err,
                                         uint32_t *__restrict__ d_entry_off,
                                         unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_entry_off[0] = 0u;
    uint64_t l_bytes = 0ULL;
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + tid; eid < n;
         eid += gridDim.x * kBlockThreads) {
        ExtStrRowRawOrFsst sp{};
        if (ReadDictEntrySpanDev(dp, eid, sp)) {
            uint32_t out_len = 0u;
            bool ok = true;
            if (sp.is_fsst) {
                if (mode == TENZZA_REPLACE_ALL) {
                    bool unsup = false;
                    ok = MeasureReplaceFsstDev<false>(sp, d_from, from_len, to_len, out_len, unsup);
                    if (unsup) ok = false;
                } else {
                    FsstByteCursor cur{sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, {}};
                    ok = ReplaceLiteral<false>(cur, mode, d_from, from_len, d_to, to_len, nullptr,
                                               out_len);
                }
            } else if (mode == TENZZA_REPLACE_ALL) {
                const uint8_t *ptr = sp.ptr;
                const uint32_t len = sp.len;
                uint64_t acc = 0ULL;
                if (from_len == 0u || len < from_len) {
                    acc = len;
                } else {
                    const uint8_t f0 = d_from[0];
                    uint32_t pos = 0u;
                    while (pos + from_len <= len) {
                        if (ptr[pos] == f0 &&
                            (from_len == 1u || BytesEqDev(ptr + pos, d_from, from_len))) {
                            acc += to_len;
                            pos += from_len;
                        } else {
                            ++acc;
                            ++pos;
                        }
                    }
                    acc += (len - pos);
                }
                if (acc > kMaxU32) {
                    ok = false;
                } else {
                    out_len = static_cast<uint32_t>(acc);
                }
            } else {
                FlatByteCursor cur{sp.ptr, sp.len, 0u};
                ok = ReplaceLiteral<false>(cur, mode, d_from, from_len, d_to, to_len, nullptr,
                                           out_len);
            }
            if (!ok) {
                d_entry_err[eid] = kHybridErrOvf;
                d_entry_len[eid] = 0u;
            } else {
                d_entry_err[eid] = 0u;
                d_entry_len[eid] = out_len;
                l_bytes += out_len;
            }
        } else {
            d_entry_err[eid] = 0u;
            d_entry_len[eid] = 0u;
        }
    }
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

__global__ void DictReplaceWriteKernel(DictPushdownDev dp, uint8_t mode,
                                       const uint8_t *__restrict__ d_from, uint32_t from_len,
                                       const uint8_t *__restrict__ d_to, uint32_t to_len,
                                       const uint8_t *__restrict__ d_entry_err,
                                       const uint32_t *__restrict__ d_entry_off,
                                       uint8_t *__restrict__ d_entry_bytes) {
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n;
         eid += gridDim.x * kBlockThreads) {
        if (d_entry_err != nullptr && d_entry_err[eid] != 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadDictEntrySpanDev(dp, eid, sp)) continue;
        uint8_t *dst = d_entry_bytes + d_entry_off[eid];
        if (sp.is_fsst) {
            if (mode == TENZZA_REPLACE_ALL) {
                CopyReplaceFsstDev<false>(dst, sp, d_from, from_len, d_to, to_len);
            } else {
                FsstByteCursor cur{sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, {}};
                uint32_t written = 0u;
                (void)ReplaceLiteral<true>(cur, mode, d_from, from_len, d_to, to_len, dst, written);
            }
        } else if (mode == TENZZA_REPLACE_ALL) {
            const uint8_t *ptr = sp.ptr;
            const uint32_t len = sp.len;
            if (from_len == 0u || len < from_len) {
                if (len > 0u) CopyBytesSimple(dst, ptr, len);
            } else {
                const uint8_t f0 = d_from[0];
                uint32_t pos = 0u;
                uint32_t out_p = 0u;
                while (pos + from_len <= len) {
                    if (ptr[pos] == f0 &&
                        (from_len == 1u || BytesEqDev(ptr + pos, d_from, from_len))) {
                        if (to_len > 0u) CopyBytesSimple(dst + out_p, d_to, to_len);
                        out_p += to_len;
                        pos += from_len;
                    } else {
                        dst[out_p++] = ptr[pos++];
                    }
                }
                if (pos < len) CopyBytesSimple(dst + out_p, ptr + pos, len - pos);
            }
        } else {
            FlatByteCursor cur{sp.ptr, sp.len, 0u};
            uint32_t written = 0u;
            (void)ReplaceLiteral<true>(cur, mode, d_from, from_len, d_to, to_len, dst, written);
        }
    }
}

__global__ void DictSplitPartMeasureKernel(DictPushdownDev dp,
                                           const uint8_t *__restrict__ d_delim, uint32_t delim_len,
                                           int64_t part_idx, uint32_t *__restrict__ d_entry_len,
                                           uint8_t *__restrict__ d_entry_err,
                                           uint32_t *__restrict__ d_entry_off,
                                           uint32_t *__restrict__ d_entry_rel,
                                           unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_entry_off[0] = 0u;
    uint64_t l_bytes = 0ULL;
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + tid; eid < n;
         eid += gridDim.x * kBlockThreads) {
        ExtStrRowRawOrFsst sp{};
        uint32_t rel = 0u;
        uint32_t olen = 0u;
        uint8_t err = 0u;
        if (ReadDictEntrySpanDev(dp, eid, sp)) {
            if (sp.is_fsst) {
                bool unsup = false;
                bool ovf = false;
                ComputeSplitPartFsstDev<false>(sp, d_delim, delim_len, part_idx, rel, olen, unsup,
                                               ovf);
                if (unsup) {
                    err |= kHybridErrUnsup;
                    olen = 0u;
                }
                if (ovf) {
                    err |= kHybridErrOvf;
                    olen = 0u;
                }
            } else {
                ComputeSplitPartSpanDev(sp.ptr, sp.len, d_delim, delim_len, part_idx, rel, olen);
            }
        }
        d_entry_err[eid] = err;
        d_entry_rel[eid] = rel;
        d_entry_len[eid] = olen;
        l_bytes += olen;
    }
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

__global__ void DictSplitPartWriteKernel(DictPushdownDev dp,
                                         const uint8_t *__restrict__ d_entry_err,
                                         const uint32_t *__restrict__ d_entry_rel,
                                         const uint32_t *__restrict__ d_entry_len,
                                         const uint32_t *__restrict__ d_entry_off,
                                         uint8_t *__restrict__ d_entry_bytes) {
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n;
         eid += gridDim.x * kBlockThreads) {
        if (d_entry_err != nullptr && d_entry_err[eid] != 0u) continue;
        const uint32_t olen = d_entry_len[eid];
        if (olen == 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadDictEntrySpanDev(dp, eid, sp)) continue;
        uint8_t *dst = d_entry_bytes + d_entry_off[eid];
        if (sp.is_fsst) {
            ExtFsstDecodeSliceTo(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, d_entry_rel[eid],
                                 olen, dst);
        } else {
            CopyBytesSimple(dst, sp.ptr + d_entry_rel[eid], olen);
        }
    }
}

// Single-dict-column + constant prefix/suffix CONCAT O(|dict|) kernels
__global__ void DictConstConcatMeasureKernel(DictPushdownDev dp, uint32_t pfx_len, uint32_t sfx_len,
                                             uint8_t null_propagates,
                                             uint32_t *__restrict__ d_entry_len,
                                             uint8_t *__restrict__ d_entry_err,
                                             uint32_t *__restrict__ d_entry_off,
                                             unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_entry_off[0] = 0u;
    uint64_t l_bytes = 0ULL;
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + tid; eid < n;
         eid += gridDim.x * kBlockThreads) {
        ExtStrRowRawOrFsst sp{};
        if (ReadDictEntrySpanDev(dp, eid, sp)) {
            const uint64_t slen =
                sp.is_fsst ? ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens) : sp.len;
            const uint64_t acc = static_cast<uint64_t>(pfx_len) + slen + sfx_len;
            if (acc > kMaxU32) {
                d_entry_err[eid] = kHybridErrOvf;
                d_entry_len[eid] = 0u;
            } else {
                d_entry_err[eid] = 0u;
                d_entry_len[eid] = static_cast<uint32_t>(acc);
                l_bytes += acc;
            }
        } else {
            d_entry_err[eid] = 0u;
            d_entry_len[eid] = 0u;
        }
    }
    (void)null_propagates;
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

__global__ void DictConstConcatWriteKernel(DictPushdownDev dp,
                                           const uint8_t *__restrict__ d_pfx, uint32_t pfx_len,
                                           const uint8_t *__restrict__ d_sfx, uint32_t sfx_len,
                                           const uint8_t *__restrict__ d_entry_err,
                                           const uint32_t *__restrict__ d_entry_off,
                                           uint8_t *__restrict__ d_entry_bytes) {
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n;
         eid += gridDim.x * kBlockThreads) {
        if (d_entry_err != nullptr && d_entry_err[eid] != 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadDictEntrySpanDev(dp, eid, sp)) continue;
        uint8_t *dst = d_entry_bytes + d_entry_off[eid];
        uint32_t wp = 0u;
        if (pfx_len > 0u) {
            CopyBytesSimple(dst + wp, d_pfx, pfx_len);
            wp += pfx_len;
        }
        if (sp.len > 0u) {
            wp += CopyExtStrRowSpanDev(sp, dst + wp);
        }
        if (sfx_len > 0u) {
            CopyBytesSimple(dst + wp, d_sfx, sfx_len);
        }
    }
}

// Broadcasts materialized dictionary VARCHAR outputs (d_entry_bytes, d_entry_off, d_entry_len)
// to final flat output column `dst_out` (self-allocated on device).
inline int32_t BroadcastDictVarcharOutput(const DictPushdownDev &dp,
                                          const uint8_t *d_entry_bytes,
                                          const uint32_t *d_entry_off,
                                          const uint32_t *d_entry_len,
                                          uint64_t row_count, TenzzaColumnView *dst_out,
                                          int32_t device_id, hipStream_t stream,
                                          const uint8_t *d_entry_err = nullptr) {
    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedDeviceBuf b_off(device_id), b_len(device_id), b_val(device_id), b_data(device_id),
        b_scan_tmp(device_id), b_meta(device_id);
    struct MetaPod {
        uint32_t flags[2];
        unsigned long long total_bytes;
    } h_meta{};
    StreamSyncGuard guard(stream);
    if (!b_off.Alloc((row_count + 1ULL) * sizeof(uint32_t)) ||
        !b_len.Alloc(row_count * sizeof(uint32_t)) ||
        !b_val.Alloc(valid_words * sizeof(uint64_t)) ||
        !b_meta.Alloc(16u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(b_meta.ptr, 0, 16u, stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    auto *d_flags = b_meta.As<uint32_t>();
    auto *d_total = reinterpret_cast<unsigned long long *>(d_flags + 2);

    size_t scan_tmp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1, static_cast<size_t>(row_count),
                                            stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (!b_scan_tmp.Alloc(scan_tmp_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    const uint32_t grid = GridBlocksFor(row_count);
    DictBroadcastVarcharMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
        dp, d_entry_len, d_entry_err, row_count, b_len.As<uint32_t>(), b_off.As<uint32_t>(),
        b_val.As<uint64_t>(), d_flags, d_total);

    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(b_scan_tmp.ptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1, static_cast<size_t>(row_count),
                                            stream)) ||
        HipFail(hipMemcpyAsync(&h_meta, b_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((h_meta.flags[1] & kHybridErrUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((h_meta.flags[1] & kHybridErrOvf) != 0u) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_bytes);
    if (total_bytes > kMaxExtOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;

    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        guard.dirty = true;
        DictBroadcastVarcharCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
            dp, d_entry_bytes, d_entry_off, d_entry_len, row_count, b_off.As<uint32_t>(),
            b_data.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }

    dst_out->dtype = TENZZA_DTYPE_VARCHAR;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_off.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_len.Release());
    if (h_meta.flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TENZZA_STRING_OK;
}

// Tries O(|dict|) dictionary pushdown for REPLACE or SPLIT_PART.
// Returns kDictPushdownFallback (> 0) if ineligible or dict output exceeds budget.
inline int32_t TryRunDictReplaceSplitHost(const ExtStrInputDev &src,
                                          const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                          const std::shared_ptr<GpuVarcharDictCol> &vdict,
                                          uint8_t op_mode, const char *h_arg1, uint32_t arg1_len,
                                          const char *h_arg2_or_null, uint32_t arg2_len,
                                          int64_t split_part_index, uint64_t rows,
                                          TenzzaColumnView *dst_out, int32_t device_id) {
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                   kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return kDictPushdownFallback;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    DictPushdownHost dph(device_id);
    ScopedDeviceBuf b_arg1(device_id), b_arg2(device_id), b_elen(device_id), b_eerr(device_id),
        b_eoff(device_id), b_erel(device_id), b_etotal(device_id), b_escan(device_id),
        b_ebytes(device_id);
    unsigned long long h_etotal = 0ULL;
    StreamSyncGuard guard(stream);

    const bool replace = (op_mode != TENZZA_SPLIT_PART);
    const bool allow_df =
        (!replace && arg1_len <= kFsstStreamMatchMax) ||
        (replace && (op_mode != TENZZA_REPLACE_ALL || arg1_len <= kFsstStreamMatchMax));
    if (!PrepareDictPushdownHost(src, vnative, vdict, rows, true, device_id, stream, dph,
                                 allow_df)) {
        return kDictPushdownFallback;
    }
    guard.dirty = true;
    const uint32_t n_ent = dph.dev.total_entries;
    if ((arg1_len > 0u && !b_arg1.Alloc(arg1_len)) ||
        (replace && arg2_len > 0u && !b_arg2.Alloc(arg2_len)) ||
        !b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) ||
        !b_eerr.Alloc(static_cast<uint64_t>(n_ent)) ||
        !b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) ||
        (!replace && !b_erel.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t))) ||
        !b_etotal.Alloc(sizeof(unsigned long long))) {
        return kDictPushdownFallback;
    }
    if (HipFail(hipMemsetAsync(b_etotal.ptr, 0, sizeof(unsigned long long), stream)) ||
        (arg1_len > 0u &&
         HipFail(hipMemcpyAsync(b_arg1.ptr, h_arg1, arg1_len, hipMemcpyHostToDevice, stream))) ||
        (replace && arg2_len > 0u &&
         HipFail(hipMemcpyAsync(b_arg2.ptr, h_arg2_or_null, arg2_len, hipMemcpyHostToDevice,
                                stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_etotal = b_etotal.As<unsigned long long>();
    size_t escan_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, escan_bytes, b_elen.As<uint32_t>(),
                                            b_eoff.As<uint32_t>() + 1, n_ent, stream)) ||
        !b_escan.Alloc(escan_bytes)) {
        return kDictPushdownFallback;
    }
    const uint32_t egrid = GridBlocksFor(n_ent);
    if (replace) {
        DictReplaceMeasureKernel<<<egrid, kBlockThreads, 0, stream>>>(
            dph.dev, op_mode, b_arg1.As<uint8_t>(), arg1_len, b_arg2.As<uint8_t>(), arg2_len,
            b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(), d_etotal);
    } else {
        DictSplitPartMeasureKernel<<<egrid, kBlockThreads, 0, stream>>>(
            dph.dev, b_arg1.As<uint8_t>(), arg1_len, split_part_index, b_elen.As<uint32_t>(),
            b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(), b_erel.As<uint32_t>(), d_etotal);
    }
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(b_escan.ptr, escan_bytes, b_elen.As<uint32_t>(),
                                            b_eoff.As<uint32_t>() + 1, n_ent, stream)) ||
        HipFail(hipMemcpyAsync(&h_etotal, d_etotal, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    const uint64_t dict_bytes = static_cast<uint64_t>(h_etotal);
    if (dict_bytes > MaxDictMaterializeBytes(device_id) || dict_bytes > kMaxExtOutBytes) {
        return kDictPushdownFallback;
    }
    if (dict_bytes > 0ULL) {
        if (!b_ebytes.Alloc(dict_bytes)) return kDictPushdownFallback;
        guard.dirty = true;
        if (replace) {
            DictReplaceWriteKernel<<<egrid, kBlockThreads, 0, stream>>>(
                dph.dev, op_mode, b_arg1.As<uint8_t>(), arg1_len, b_arg2.As<uint8_t>(), arg2_len,
                b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(), b_ebytes.As<uint8_t>());
        } else {
            DictSplitPartWriteKernel<<<egrid, kBlockThreads, 0, stream>>>(
                dph.dev, b_eerr.As<uint8_t>(), b_erel.As<uint32_t>(), b_elen.As<uint32_t>(),
                b_eoff.As<uint32_t>(), b_ebytes.As<uint8_t>());
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    return BroadcastDictVarcharOutput(dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                      b_elen.As<uint32_t>(), rows, dst_out, device_id, stream,
                                      b_eerr.As<uint8_t>());
}

// Tries O(|dict|) pushdown for single dict/LocalDict column concatenated with constant prefix/suffix
// (mode == 1 `||` with NULL propagation when there is 1 non-constant dict column and 1+ 1-row flat
// non-null constant string args on left/right).
inline int32_t TryRunDictSingleColConcatHost(
    const TenzzaColumnView *inputs, const std::vector<ExtStrInputDev> &h_inputs,
    const std::vector<std::shared_ptr<GpuVarcharNativeCompCol>> &vnatives,
    const std::vector<std::shared_ptr<GpuVarcharDictCol>> &vdicts, uint32_t num_inputs,
    uint8_t mode, uint64_t total_rows, TenzzaColumnView *dst_out, int32_t device_id) {
    if (mode != 1u || num_inputs < 2u || total_rows <= 1ULL) return kDictPushdownFallback;
    int32_t dict_arg = -1;
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        if (h_inputs[i].row_count == total_rows) {
            if (dict_arg >= 0) return kDictPushdownFallback;
            dict_arg = static_cast<int32_t>(i);
        } else if (h_inputs[i].kind != kInFlat || h_inputs[i].row_count != 1ULL ||
                   inputs[i].has_nulls != 0u || h_inputs[i].byte_count > 4096ULL) {
            return kDictPushdownFallback;
        }
    }
    if (dict_arg < 0) return kDictPushdownFallback;
    const uint32_t di = static_cast<uint32_t>(dict_arg);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                   kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return kDictPushdownFallback;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    DictPushdownHost dph(device_id);
    std::vector<uint8_t> h_pfx;
    std::vector<uint8_t> h_sfx;
    ScopedDeviceBuf b_pfx(device_id), b_sfx(device_id), b_elen(device_id), b_eerr(device_id),
        b_eoff(device_id), b_etotal(device_id), b_escan(device_id), b_ebytes(device_id);
    unsigned long long h_etotal = 0ULL;
    uint64_t h_vw = 0ULL;
    uint32_t h_offs[2]{0u, 0u};
    StreamSyncGuard guard(stream);

    if (!PrepareDictPushdownHost(h_inputs[di], vnatives[di], vdicts[di], total_rows, true,
                                 device_id, stream, dph, true)) {
        return kDictPushdownFallback;
    }
    guard.dirty = true;

    auto read_const1 = [&](const ExtStrInputDev &in, std::vector<uint8_t> &dst) -> bool {
        if (in.d_valid_bits) {
            h_vw = 0ULL;
            if (HipFail(hipMemcpyAsync(&h_vw, in.d_valid_bits, sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return false;
            }
            if ((h_vw & 1ULL) == 0ULL) return false;
        }
        h_offs[0] = 0u;
        h_offs[1] = 0u;
        if (HipFail(hipMemcpyAsync(h_offs, in.d_offsets, sizeof(h_offs), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return false;
        }
        const uint32_t clen = (h_offs[1] >= h_offs[0]) ? (h_offs[1] - h_offs[0]) : 0u;
        if (clen > 4096u) return false;
        if (clen > 0u) {
            const size_t old_sz = dst.size();
            dst.resize(old_sz + clen);
            if (HipFail(hipMemcpyAsync(dst.data() + old_sz, in.d_bytes + h_offs[0], clen,
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return false;
            }
        }
        return true;
    };
    for (uint32_t i = 0u; i < di; ++i) {
        if (!read_const1(h_inputs[i], h_pfx)) return kDictPushdownFallback;
    }
    for (uint32_t i = di + 1u; i < num_inputs; ++i) {
        if (!read_const1(h_inputs[i], h_sfx)) return kDictPushdownFallback;
    }

    const uint32_t n_ent = dph.dev.total_entries;
    const uint32_t pfx_len = static_cast<uint32_t>(h_pfx.size());
    const uint32_t sfx_len = static_cast<uint32_t>(h_sfx.size());
    if ((pfx_len > 0u && !b_pfx.Alloc(pfx_len)) || (sfx_len > 0u && !b_sfx.Alloc(sfx_len)) ||
        !b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) ||
        !b_eerr.Alloc(static_cast<uint64_t>(n_ent)) ||
        !b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) ||
        !b_etotal.Alloc(sizeof(unsigned long long))) {
        return kDictPushdownFallback;
    }
    if (HipFail(hipMemsetAsync(b_etotal.ptr, 0, sizeof(unsigned long long), stream)) ||
        (pfx_len > 0u &&
         HipFail(hipMemcpyAsync(b_pfx.ptr, h_pfx.data(), pfx_len, hipMemcpyHostToDevice,
                                stream))) ||
        (sfx_len > 0u &&
         HipFail(hipMemcpyAsync(b_sfx.ptr, h_sfx.data(), sfx_len, hipMemcpyHostToDevice,
                                stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_etotal = b_etotal.As<unsigned long long>();
    size_t escan_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, escan_bytes, b_elen.As<uint32_t>(),
                                            b_eoff.As<uint32_t>() + 1, n_ent, stream)) ||
        !b_escan.Alloc(escan_bytes)) {
        return kDictPushdownFallback;
    }
    const uint32_t egrid = GridBlocksFor(n_ent);
    DictConstConcatMeasureKernel<<<egrid, kBlockThreads, 0, stream>>>(
        dph.dev, pfx_len, sfx_len, 1u, b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(),
        b_eoff.As<uint32_t>(), d_etotal);
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(b_escan.ptr, escan_bytes, b_elen.As<uint32_t>(),
                                            b_eoff.As<uint32_t>() + 1, n_ent, stream)) ||
        HipFail(hipMemcpyAsync(&h_etotal, d_etotal, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    const uint64_t dict_bytes = static_cast<uint64_t>(h_etotal);
    if (dict_bytes > MaxDictMaterializeBytes(device_id) || dict_bytes > kMaxExtOutBytes) {
        return kDictPushdownFallback;
    }
    if (dict_bytes > 0ULL) {
        if (!b_ebytes.Alloc(dict_bytes)) return kDictPushdownFallback;
        guard.dirty = true;
        DictConstConcatWriteKernel<<<egrid, kBlockThreads, 0, stream>>>(
            dph.dev, b_pfx.As<uint8_t>(), pfx_len, b_sfx.As<uint8_t>(), sfx_len,
            b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(), b_ebytes.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    return BroadcastDictVarcharOutput(dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                      b_elen.As<uint32_t>(), total_rows, dst_out, device_id,
                                      stream, b_eerr.As<uint8_t>());
}

#endif // !TENZZA_DICT_TRANSFORMS_CORE_ONLY

} // namespace tenzza::string::ext
