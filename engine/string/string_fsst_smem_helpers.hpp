// SPDX-License-Identifier: Apache-2.0
// Compact SMEM FSST symbol-table cache and 256-byte fast-path / __noinline__ cold-path
// decompression helpers for O(|dict|) and row-level GPU string kernels.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero warp-size assumptions).
#pragma once

#include "storage/block_fsst_sym_cache.hpp"
#include "string/string_hybrid_seg_core.hpp"

#include <cstdint>

namespace tenzza::string::ext {

constexpr uint32_t kDictFsstFastStackBytes = 256u;

template <typename Fn>
__device__ __noinline__ void EvalFsstLongColdDev(const uint8_t *cptr, uint32_t clen,
                                                 const uint64_t *sym, const uint8_t *slen,
                                                 Fn &&fn, bool &unsup_out) {
    uint8_t dec[kFsstStackBufBytes];
    uint32_t dl = 0u;
    if (FsstDecompressBoundedDev(cptr, clen, sym, slen, dec, kFsstStackBufBytes, dl)) {
        fn(dec, dl);
    } else {
        unsup_out = true;
    }
}

template <bool AllowFsst, typename Fn>
__device__ __forceinline__ void WithFsstFastOrColdDev(const uint8_t *ptr, uint32_t len,
                                                      bool is_fsst, const uint64_t *sym,
                                                      const uint8_t *slen, Fn &&fn,
                                                      bool &unsup_out) {
    if (!is_fsst) {
        fn(ptr, len);
    } else if constexpr (AllowFsst) {
        uint8_t dec[kDictFsstFastStackBytes];
        uint32_t dl = 0u;
        if (FsstDecompressBoundedDev(ptr, len, sym, slen, dec, kDictFsstFastStackBytes, dl)) {
            fn(dec, dl);
        } else {
            EvalFsstLongColdDev(ptr, len, sym, slen, fn, unsup_out);
        }
    } else {
        unsup_out = true;
    }
}

struct DictBlockFsstSmem {
    tenzza::storage::BlockFsstSymCache cache;
    alignas(VarcharNativeSegDesc) uint8_t seg_storage[sizeof(VarcharNativeSegDesc)];
    uint32_t ebase;
    uint32_t same_seg;
    uint32_t loaded_fsst_seg;
    __device__ __forceinline__ VarcharNativeSegDesc &seg() {
        return *reinterpret_cast<VarcharNativeSegDesc *>(seg_storage);
    }
    __device__ __forceinline__ const VarcharNativeSegDesc &seg() const {
        return *reinterpret_cast<const VarcharNativeSegDesc *>(seg_storage);
    }
};

template <bool AllowFsst, typename DictDevT>
__device__ __forceinline__ void InitDictBlockFsstSmem(DictBlockFsstSmem &s) {
    if constexpr (AllowFsst) {
        if (threadIdx.x == 0u) {
            s.same_seg = 0u;
            s.ebase = 0u;
            s.loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
        }
        __syncthreads();
    } else {
        (void)s;
    }
}

// Block-cooperative check for uniform segment across [base, min(base + kBlockThreads, n)).
// Loads the DICT_FSST symbol table into SMEM once per segment change with race-free barriers.
template <bool AllowFsst, typename DictDevT>
__device__ __forceinline__ void LoadDictBlockFsstSmem(const DictDevT &dp, uint32_t base,
                                                      uint32_t total_entries,
                                                      DictBlockFsstSmem &s) {
    if constexpr (!AllowFsst) {
        (void)dp;
        (void)base;
        (void)total_entries;
        (void)s;
        return;
    } else {
        const uint32_t tid = threadIdx.x;
        __syncthreads();
        if (tid == 0u) {
            if (dp.is_global_dict == 0u && dp.seg_hi > dp.seg_lo && base < total_entries) {
                const uint32_t nsegs = dp.seg_hi - dp.seg_lo;
                uint32_t lo = 0u;
                uint32_t hi = nsegs;
                while (lo + 1u < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (dp.d_seg_entry_base[mid] <= base) lo = mid;
                    else hi = mid;
                }
                const uint32_t end_e = (total_entries - base < kBlockThreads)
                                           ? total_entries
                                           : (base + kBlockThreads);
                if (end_e <= dp.d_seg_entry_base[lo + 1u]) {
                    s.same_seg = 1u;
                    s.ebase = dp.d_seg_entry_base[lo];
                    s.seg() = dp.d_segs[dp.seg_lo + lo];
                } else {
                    s.same_seg = 0u;
                }
            } else {
                s.same_seg = 0u;
            }
        }
        __syncthreads();
        if (s.same_seg != 0u &&
            tenzza::storage::HasDictFsstSymtable(s.seg(), dp.d_fsst_syms, dp.d_fsst_slens)) {
            uint32_t reg_loaded = s.loaded_fsst_seg;
            if (s.cache.Load(dp.d_fsst_syms, dp.d_fsst_slens, s.seg().fsst_seg_id, reg_loaded)) {
                if (tid == 0u) s.loaded_fsst_seg = reg_loaded;
                __syncthreads();
            }
        }
    }
}

template <bool AllowFsst, typename DictDevT>
__device__ __forceinline__ bool ReadDictEntrySpanCachedDev(const DictDevT &dp, uint32_t eid,
                                                           const DictBlockFsstSmem &s,
                                                           ExtStrRowRawOrFsst &sp_out) {
    if constexpr (AllowFsst) {
        if (s.same_seg != 0u) {
            sp_out = ExtStrRowRawOrFsst{};
            const uint32_t code = eid - s.ebase;
            const auto sv = tenzza::storage::VNativeDictSegView::FromSeg(
                s.seg(), nullptr, dp.d_idx, dp.d_bytes, dp.d_local_weights, nullptr,
                dp.d_fsst_syms, dp.d_fsst_slens);
            if (sv.IsNullCode(code) || sv.IsUnreferenced(code)) return false;
            const auto sp = sv.ReadEntryRaw(code);
            if (sp.is_null) return false;
            sp_out.ptr = sp.ptr;
            sp_out.len = sp.len;
            if (sp.is_fsst != 0u) {
                const bool use_smem =
                    (s.loaded_fsst_seg < tenzza::storage::BlockFsstSymCache::kClearedSeg &&
                     s.loaded_fsst_seg == sv.fsst_seg_id);
                sp_out.is_fsst = true;
                sp_out.fsst_syms = sv.FsstSyms(use_smem ? &s.cache : nullptr);
                sp_out.fsst_slens = sv.FsstSlens(use_smem ? &s.cache : nullptr);
            }
            return true;
        }
    } else {
        (void)s;
    }
    return ReadDictEntrySpanDev(dp, eid, sp_out);
}

} // namespace tenzza::string::ext
