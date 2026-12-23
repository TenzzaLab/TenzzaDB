// SPDX-License-Identifier: Apache-2.0
// O(|dict|) REGEXP_MATCHES, REGEXP_EXTRACT, and REGEXP_REPLACE kernels supporting
// GlobalDict, LOCAL_DICT, and DICT_FSST dictionary segments.
// Included by engine/string/string_regexp_replace.hpp.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe).
#pragma once

namespace tenzza::string::ext {

struct RegexExtractHybridOp {
    using HostArgs = const RegexProgramDev *;
    struct Shared {
        RegexProgramDev prog;
    };
    static __device__ __forceinline__ void LoadShared(HostArgs d_prog, Shared &s) {
        LoadRegexProgToShared(d_prog, s.prog);
    }
    static __device__ __forceinline__ void EvalVarcharMeasure(const Shared &s, const uint8_t *p,
                                                              uint32_t len, uint32_t &out_len,
                                                              bool &unsup, bool &ovf) {
        uint32_t rel = 0u;
        ovf = false;
        EvalRegexExtractDev(s.prog, p, len, rel, out_len, unsup);
    }
    static __device__ __forceinline__ void EvalVarcharWrite(const Shared &s, const uint8_t *p,
                                                            uint32_t len, uint8_t *dst) {
        uint32_t rel = 0u;
        uint32_t olen = 0u;
        bool unsup = false;
        EvalRegexExtractDev(s.prog, p, len, rel, olen, unsup);
        if (!unsup && olen > 0u && p != nullptr) {
            CopyBytesSimple(dst, p + rel, olen);
        }
    }
};

template <bool AllowFsst>
__global__ void RegexBoolDictEntryKernel(DictPushdownDev dp,
                                         const RegexProgramDev *__restrict__ d_prog,
                                         uint8_t *__restrict__ d_entry_match) {
    __shared__ RegexProgramDev s_prog;
    __shared__ std::conditional_t<AllowFsst, DictBlockFsstSmem, uint32_t> s_fsst_raw;
    LoadRegexProgToShared(d_prog, s_prog);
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
                [&](const uint8_t *bp, uint32_t bl) { hit = EvalRegexBoolDev(s_prog, bp, bl, u); },
                u);
            d_entry_match[eid] = u ? kHybridEntryUnsupBool : (hit ? 1u : 0u);
        } else {
            d_entry_match[eid] = 0u;
        }
    }
}

template <bool AllowFsst>
__global__ void RegexExtractDictMeasureKernel(DictPushdownDev dp,
                                              const RegexProgramDev *__restrict__ d_prog,
                                              uint32_t *__restrict__ d_entry_rel,
                                              uint32_t *__restrict__ d_entry_len,
                                              uint8_t *__restrict__ d_entry_err,
                                              uint32_t *__restrict__ d_entry_off,
                                              unsigned long long *__restrict__ d_total_bytes) {
    __shared__ RegexProgramDev s_prog;
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ std::conditional_t<AllowFsst, DictBlockFsstSmem, uint32_t> s_fsst_raw;
    LoadRegexProgToShared(d_prog, s_prog);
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
        uint32_t rel = 0u;
        uint32_t olen = 0u;
        uint8_t err = 0u;
        const bool ok = [&]() {
            if constexpr (AllowFsst) {
                return ReadDictEntrySpanCachedDev<true>(dp, eid, s_fsst_raw, sp);
            } else {
                return ReadDictEntrySpanDev(dp, eid, sp);
            }
        }();
        if (ok) {
            bool u = false;
            WithFsstFastOrColdDev<AllowFsst>(
                sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens,
                [&](const uint8_t *bp, uint32_t bl) {
                    EvalRegexExtractDev(s_prog, bp, bl, rel, olen, u);
                },
                u);
            if (u) {
                err = kHybridErrUnsup;
                olen = 0u;
            }
        }
        d_entry_rel[eid] = rel;
        d_entry_len[eid] = olen;
        d_entry_err[eid] = err;
        l_bytes += olen;
    }
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <bool AllowFsst>
__global__ void RegexExtractDictWriteKernel(DictPushdownDev dp,
                                            const uint32_t *__restrict__ d_entry_rel,
                                            const uint32_t *__restrict__ d_entry_len,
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
        const uint32_t olen = d_entry_len[eid];
        if (olen == 0u) continue;
        ExtStrRowRawOrFsst sp{};
        const bool ok = [&]() {
            if constexpr (AllowFsst) {
                return ReadDictEntrySpanCachedDev<true>(dp, eid, s_fsst_raw, sp);
            } else {
                return ReadDictEntrySpanDev(dp, eid, sp);
            }
        }();
        if (!ok) continue;
        uint8_t *dst = d_entry_bytes + d_entry_off[eid];
        const uint32_t rel = d_entry_rel[eid];
        bool u = false;
        WithFsstFastOrColdDev<AllowFsst>(
            sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens,
            [&](const uint8_t *bp, uint32_t bl) {
                if (rel <= bl && olen <= bl - rel) CopyBytesSimple(dst, bp + rel, olen);
            },
            u);
    }
}

template <bool AllowFsst, bool CountUtf8, uint32_t MaxSlots>
__global__ void RegexReplaceDictI64Kernel(DictPushdownDev dp,
                                          const RegexProgramDev *__restrict__ d_prog,
                                          const RegexRewriteDev *__restrict__ d_rew,
                                          int64_t *__restrict__ d_entry_res) {
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    __shared__ std::conditional_t<AllowFsst, DictBlockFsstSmem, uint32_t> s_fsst_raw;
    LoadRegexProgAndRew(d_prog, d_rew, s_prog, s_rew);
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
            WithExtStrBytesDev<AllowFsst>(
                sp,
                [&](const uint8_t *bp, uint32_t bl) {
                    v = EvalRegexReplaceLenDev<CountUtf8, MaxSlots>(s_prog, s_rew, bp, bl, u);
                },
                u);
            d_entry_res[eid] = u ? kHybridEntryUnsupI64 : v;
        } else {
            d_entry_res[eid] = 0LL;
        }
    }
}

template <bool AllowFsst, uint32_t MaxSlots>
__global__ void RegexReplaceDictMeasureKernel(DictPushdownDev dp,
                                              const RegexProgramDev *__restrict__ d_prog,
                                              const RegexRewriteDev *__restrict__ d_rew,
                                              uint32_t *__restrict__ d_entry_len,
                                              uint8_t *__restrict__ d_entry_err,
                                              uint32_t *__restrict__ d_entry_off,
                                              unsigned long long *__restrict__ d_total_bytes) {
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ std::conditional_t<AllowFsst, DictBlockFsstSmem, uint32_t> s_fsst_raw;
    LoadRegexProgAndRew(d_prog, d_rew, s_prog, s_rew);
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
        uint32_t olen = 0u;
        uint8_t err = 0u;
        const bool ok = [&]() {
            if constexpr (AllowFsst) {
                return ReadDictEntrySpanCachedDev<true>(dp, eid, s_fsst_raw, sp);
            } else {
                return ReadDictEntrySpanDev(dp, eid, sp);
            }
        }();
        if (ok) {
            bool unsup = false;
            bool ovf = false;
            WithExtStrBytesDev<AllowFsst>(
                sp,
                [&](const uint8_t *bp, uint32_t bl) {
                    (void)EvalRegexReplaceSpanDev<false, MaxSlots>(s_prog, s_rew, bp, bl, nullptr,
                                                                   olen, unsup, ovf);
                },
                unsup);
            err = (unsup ? kHybridErrUnsup : 0u) | (ovf ? kHybridErrOvf : 0u);
            if (err != 0u) olen = 0u;
        }
        d_entry_err[eid] = err;
        d_entry_len[eid] = olen;
        l_bytes += olen;
    }
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <bool AllowFsst, uint32_t MaxSlots>
__global__ void RegexReplaceDictWriteKernel(DictPushdownDev dp,
                                            const RegexProgramDev *__restrict__ d_prog,
                                            const RegexRewriteDev *__restrict__ d_rew,
                                            const uint8_t *__restrict__ d_entry_err,
                                            const uint32_t *__restrict__ d_entry_off,
                                            uint8_t *__restrict__ d_entry_bytes) {
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    __shared__ std::conditional_t<AllowFsst, DictBlockFsstSmem, uint32_t> s_fsst_raw;
    LoadRegexProgAndRew(d_prog, d_rew, s_prog, s_rew);
    if constexpr (AllowFsst) InitDictBlockFsstSmem<AllowFsst, DictPushdownDev>(s_fsst_raw);
    const uint32_t n = dp.total_entries;
    for (uint32_t base = blockIdx.x * kBlockThreads; base < n; base += gridDim.x * kBlockThreads) {
        if constexpr (AllowFsst) {
            LoadDictBlockFsstSmem<AllowFsst>(dp, base, n, s_fsst_raw);
        }
        const uint32_t eid = base + threadIdx.x;
        if (eid >= n) continue;
        if (d_entry_err != nullptr && d_entry_err[eid] != 0u) continue;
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
        uint8_t *dst = d_entry_bytes + d_entry_off[eid];
        WithExtStrBytesDev<AllowFsst>(
            sp,
            [&](const uint8_t *bp, uint32_t bl) {
                (void)EvalRegexReplaceSpanDev<true, MaxSlots>(s_prog, s_rew, bp, bl, dst, olen,
                                                              unsup, ovf);
            },
            unsup);
    }
}

} // namespace tenzza::string::ext
