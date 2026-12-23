// SPDX-License-Identifier: Apache-2.0
// O(|dict|) fused string chain kernels supporting GlobalDict, LOCAL_DICT, and DICT_FSST.
// Included by engine/string/string_dict_ops.hpp inside namespace tenzza::string::ext.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe).
#pragma once

namespace tenzza::string::ext {

template <bool AllowFsst>
__global__ void FusedChainDictI64Kernel(DictPushdownDev dp, FusedChainDevParams pr,
                                        int64_t *__restrict__ d_entry_res) {
    __shared__ std::conditional_t<AllowFsst, DictBlockFsstSmem, uint32_t> s_fsst_raw;
    if constexpr (AllowFsst) InitDictBlockFsstSmem<AllowFsst, DictPushdownDev>(s_fsst_raw);
    const uint32_t n = dp.total_entries;
    for (uint32_t base = blockIdx.x * kBlockThreads; base < n; base += gridDim.x * kBlockThreads) {
        if constexpr (AllowFsst) {
            LoadDictBlockFsstSmem<AllowFsst>(dp, base, n, s_fsst_raw);
        }
        const uint32_t eid = base + threadIdx.x;
        if (eid >= n) continue;
        ExtStrRowRawOrFsst sp{};
        const bool ok = [&]() {
            if constexpr (AllowFsst) {
                return ReadDictEntrySpanCachedDev<true>(dp, eid, s_fsst_raw, sp);
            } else {
                return ReadDictEntrySpanDev(dp, eid, sp);
            }
        }();
        if (ok) {
            bool u = false;
            int64_t v = 0LL;
            WithFsstFastOrColdDev<AllowFsst>(
                sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens,
                [&](const uint8_t *bp, uint32_t bl) {
                    v = EvalFusedChainI64SpanDev(pr, bp, bl, u);
                },
                u);
            d_entry_res[eid] = u ? kHybridEntryUnsupI64 : v;
        } else {
            d_entry_res[eid] = 0LL;
        }
    }
}

template <bool AllowFsst>
__global__ void FusedChainDictBoolKernel(DictPushdownDev dp, FusedChainDevParams pr,
                                         uint8_t *__restrict__ d_entry_res) {
    __shared__ std::conditional_t<AllowFsst, DictBlockFsstSmem, uint32_t> s_fsst_raw;
    if constexpr (AllowFsst) InitDictBlockFsstSmem<AllowFsst, DictPushdownDev>(s_fsst_raw);
    const uint32_t n = dp.total_entries;
    for (uint32_t base = blockIdx.x * kBlockThreads; base < n; base += gridDim.x * kBlockThreads) {
        if constexpr (AllowFsst) {
            LoadDictBlockFsstSmem<AllowFsst>(dp, base, n, s_fsst_raw);
        }
        const uint32_t eid = base + threadIdx.x;
        if (eid >= n) continue;
        ExtStrRowRawOrFsst sp{};
        const bool ok = [&]() {
            if constexpr (AllowFsst) {
                return ReadDictEntrySpanCachedDev<true>(dp, eid, s_fsst_raw, sp);
            } else {
                return ReadDictEntrySpanDev(dp, eid, sp);
            }
        }();
        if (ok) {
            bool u = false;
            bool hit = false;
            WithFsstFastOrColdDev<AllowFsst>(
                sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens,
                [&](const uint8_t *bp, uint32_t bl) {
                    hit = EvalFusedChainBoolSpanDev(pr, bp, bl, u);
                },
                u);
            d_entry_res[eid] = u ? kHybridEntryUnsupBool : (hit ? 1u : 0u);
        } else {
            d_entry_res[eid] = 0u;
        }
    }
}

template <bool AllowFsst>
__global__ void FusedChainDictVarcharMeasureKernel(DictPushdownDev dp, FusedChainDevParams pr,
                                                   uint32_t *__restrict__ d_entry_len,
                                                   uint8_t *__restrict__ d_entry_err,
                                                   uint32_t *__restrict__ d_entry_off,
                                                   unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ std::conditional_t<AllowFsst, DictBlockFsstSmem, uint32_t> s_fsst_raw;
    if constexpr (AllowFsst) InitDictBlockFsstSmem<AllowFsst, DictPushdownDev>(s_fsst_raw);
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_entry_off[0] = 0u;
    uint64_t l_bytes = 0ULL;
    const uint32_t n = dp.total_entries;
    for (uint32_t base = blockIdx.x * kBlockThreads; base < n; base += gridDim.x * kBlockThreads) {
        if constexpr (AllowFsst) {
            LoadDictBlockFsstSmem<AllowFsst>(dp, base, n, s_fsst_raw);
        }
        const uint32_t eid = base + tid;
        if (eid >= n) continue;
        ExtStrRowRawOrFsst sp{};
        const bool ok = [&]() {
            if constexpr (AllowFsst) {
                return ReadDictEntrySpanCachedDev<true>(dp, eid, s_fsst_raw, sp);
            } else {
                return ReadDictEntrySpanDev(dp, eid, sp);
            }
        }();
        if (ok) {
            uint32_t olen = 0u;
            bool unsup = false;
            bool ovf = false;
            WithFsstFastOrColdDev<AllowFsst>(
                sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens,
                [&](const uint8_t *bp, uint32_t bl) {
                    (void)EvalFusedChainVarcharSpanDev<false>(pr, bp, bl, nullptr, olen, unsup,
                                                              ovf);
                },
                unsup);
            const uint8_t err = (unsup ? kHybridErrUnsup : 0u) | (ovf ? kHybridErrOvf : 0u);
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

template <bool AllowFsst>
__global__ void FusedChainDictVarcharWriteKernel(DictPushdownDev dp, FusedChainDevParams pr,
                                                 const uint8_t *__restrict__ d_entry_err,
                                                 const uint32_t *__restrict__ d_entry_off,
                                                 uint8_t *__restrict__ d_entry_bytes) {
    __shared__ std::conditional_t<AllowFsst, DictBlockFsstSmem, uint32_t> s_fsst_raw;
    if constexpr (AllowFsst) InitDictBlockFsstSmem<AllowFsst, DictPushdownDev>(s_fsst_raw);
    const uint32_t n = dp.total_entries;
    for (uint32_t base = blockIdx.x * kBlockThreads; base < n; base += gridDim.x * kBlockThreads) {
        if constexpr (AllowFsst) {
            LoadDictBlockFsstSmem<AllowFsst>(dp, base, n, s_fsst_raw);
        }
        const uint32_t eid = base + threadIdx.x;
        if (eid >= n) continue;
        if (d_entry_err != nullptr && d_entry_err[eid] != 0u) continue;
        const uint32_t e0 = d_entry_off[eid];
        const uint32_t klen = d_entry_off[eid + 1u] - e0;
        if (klen == 0u) continue;
        ExtStrRowRawOrFsst sp{};
        const bool ok = [&]() {
            if constexpr (AllowFsst) {
                return ReadDictEntrySpanCachedDev<true>(dp, eid, s_fsst_raw, sp);
            } else {
                return ReadDictEntrySpanDev(dp, eid, sp);
            }
        }();
        if (!ok) continue;
        uint32_t olen = 0u;
        bool unsup = false;
        bool ovf = false;
        WithFsstFastOrColdDev<AllowFsst>(
            sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens,
            [&](const uint8_t *bp, uint32_t bl) {
                (void)EvalFusedChainVarcharSpanDev<true>(pr, bp, bl, d_entry_bytes + e0, olen,
                                                         unsup, ovf, klen);
            },
            unsup);
    }
}

} // namespace tenzza::string::ext
