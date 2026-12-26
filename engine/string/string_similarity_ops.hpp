// SPDX-License-Identifier: Apache-2.0
// GPU String Similarity Operators: HAMMING / MISMATCHES, JACCARD, JARO_SIMILARITY,
// and JARO_WINKLER_SIMILARITY (CUDA & AMD ROCm HIP portable).
// Note: edit distance (levenshtein) is intentionally omitted to preserve CPU calibration sentinel.
#pragma once

#include "string/string_extended_ops_common.hpp"
#include "runtime/duckdb_semantics.hpp"

namespace tenzza::string::ext {
namespace r8_similarity {

constexpr uint32_t kSimHamming = 0u;
constexpr uint32_t kSimJaccard = 1u;
constexpr uint32_t kSimJaro = 2u;
constexpr uint32_t kSimJaroWinkler = 3u;
constexpr uint32_t kSimFlagInvalidInput = 8u; // Maps to InvalidInputException

__device__ __forceinline__ int64_t EvalHammingDev(const uint8_t *a, uint32_t la,
                                                  const uint8_t *b, uint32_t lb, bool &bad) {
    if (la == 0u || la != lb) {
        bad = true;
        return 0LL;
    }
    int64_t diff = 0LL;
    for (uint32_t i = 0u; i < la; ++i) {
        if (a[i] != b[i]) ++diff;
    }
    return diff;
}

__device__ __forceinline__ double EvalJaccardDev(const uint8_t *a, uint32_t la,
                                                 const uint8_t *b, uint32_t lb, bool &bad) {
    if (la == 0u || lb == 0u) {
        bad = true;
        return 0.0;
    }
    uint64_t ma[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t mb[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    for (uint32_t i = 0u; i < la; ++i) ma[a[i] >> 6u] |= (1ULL << (a[i] & 63u));
    for (uint32_t i = 0u; i < lb; ++i) mb[b[i] >> 6u] |= (1ULL << (b[i] & 63u));
    uint32_t inter = 0u, uni = 0u;
    for (uint32_t w = 0u; w < 4u; ++w) {
        inter += static_cast<uint32_t>(__popcll(ma[w] & mb[w]));
        uni += static_cast<uint32_t>(__popcll(ma[w] | mb[w]));
    }
    return (uni == 0u) ? 0.0 : (static_cast<double>(inter) / static_cast<double>(uni));
}

// Exact DuckDB / rapidfuzz byte-level Jaro & Jaro-Winkler similarity.
// Fast inline 64B stack bitsets for <=512B; cold noinline 256B bitsets for 513..2048B
// (matching kDynFsstStackBuf = 2048u so occupancy on short strings stays maximal).
template <uint32_t kMaxWords>
__device__ __forceinline__ double EvalJaroCoreImpl(const uint8_t *s1, uint32_t l1,
                                                   const uint8_t *s2, uint32_t l2,
                                                   bool winkler, double cutoff) {
    const uint32_t max_len = (l1 > l2) ? l1 : l2;
    const uint32_t bound = (max_len >= 2u) ? (max_len / 2u - 1u) : 0u;

    uint64_t f1[kMaxWords];
    uint64_t f2[kMaxWords];
    const uint32_t w1 = (l1 + 63u) >> 6u;
    const uint32_t w2 = (l2 + 63u) >> 6u;
    for (uint32_t w = 0u; w < w1; ++w) f1[w] = 0ULL;
    for (uint32_t w = 0u; w < w2; ++w) f2[w] = 0ULL;

    uint64_t s2_has[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    if constexpr (kMaxWords > 8u) {
        for (uint32_t j = 0u; j < l2; ++j) {
            const uint8_t c2 = s2[j];
            s2_has[c2 >> 6u] |= (1ULL << (c2 & 63u));
        }
    }

    uint32_t matches = 0u;
    for (uint32_t i = 0u; i < l1; ++i) {
        const uint8_t ch = s1[i];
        if constexpr (kMaxWords > 8u) {
            if (((s2_has[ch >> 6u] >> (ch & 63u)) & 1ULL) == 0ULL) continue;
        }
        const uint32_t lo = (i > bound) ? (i - bound) : 0u;
        const uint32_t hi = (i + bound + 1u < l2) ? (i + bound + 1u) : l2;
        for (uint32_t j = lo; j < hi; ++j) {
            if (((f2[j >> 6u] >> (j & 63u)) & 1ULL) == 0ULL && s2[j] == ch) {
                f1[i >> 6u] |= (1ULL << (i & 63u));
                f2[j >> 6u] |= (1ULL << (j & 63u));
                ++matches;
                break;
            }
        }
    }
    if (matches == 0u) return 0.0;

    uint32_t half_trans = 0u;
    uint32_t k = 0u;
    for (uint32_t i = 0u; i < l1; ++i) {
        if (((f1[i >> 6u] >> (i & 63u)) & 1ULL) == 0ULL) continue;
        while (((f2[k >> 6u] >> (k & 63u)) & 1ULL) == 0ULL) ++k;
        if (s1[i] != s2[k]) ++half_trans;
        ++k;
    }
    const double dm = static_cast<double>(matches);
    const double trans = static_cast<double>(half_trans / 2u);
    double sim = ((dm / static_cast<double>(l1)) + (dm / static_cast<double>(l2)) +
                  ((dm - trans) / dm)) /
                 3.0;
    if (winkler && sim > 0.7) {
        uint32_t prefix = 0u;
        const uint32_t max_p = (l1 < l2 ? l1 : l2) < 4u ? (l1 < l2 ? l1 : l2) : 4u;
        while (prefix < max_p && s1[prefix] == s2[prefix]) ++prefix;
        sim += static_cast<double>(prefix) * 0.1 * (1.0 - sim);
    }
    return (sim >= cutoff) ? sim : 0.0;
}

__device__ __noinline__ double EvalJaroLongDev(const uint8_t *s1, uint32_t l1,
                                               const uint8_t *s2, uint32_t l2,
                                               bool winkler, double cutoff) {
    return EvalJaroCoreImpl<32u>(s1, l1, s2, l2, winkler, cutoff);
}

__device__ __forceinline__ double EvalJaroCoreDev(const uint8_t *s1, uint32_t l1,
                                                  const uint8_t *s2, uint32_t l2,
                                                  bool winkler, double cutoff, bool &unsup) {
    if (l1 == 0u || l2 == 0u) return 0.0;
    if (l1 > 2048u || l2 > 2048u) {
        unsup = true;
        return 0.0;
    }
    // Check exact equality fast path (matches rapidfuzz: returns 1.0 if cutoff <= 1.0).
    if (l1 == l2) {
        bool eq = true;
        for (uint32_t i = 0u; i < l1; ++i) {
            if (s1[i] != s2[i]) { eq = false; break; }
        }
        if (eq) return (1.0 >= cutoff) ? 1.0 : 0.0;
    }
    if (l1 <= 512u && l2 <= 512u) {
        return EvalJaroCoreImpl<8u>(s1, l1, s2, l2, winkler, cutoff);
    }
    return EvalJaroLongDev(s1, l1, s2, l2, winkler, cutoff);
}

template <bool AnyFsst>
__global__ void SimilarityKernel(ExtStrInputDev s0, ExtStrInputDev s1,
                                 const double *__restrict__ cutoff_data,
                                 const uint64_t *__restrict__ cutoff_valid, uint64_t cutoff_rows,
                                 uint32_t sim_op, const uint64_t *__restrict__ d_fb,
                                 uint64_t row_count, void *__restrict__ dst_out,
                                 uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp0{}, sp1{};
            bool cut_ok = true;
            double cutoff = 0.0;
            if (cutoff_data != nullptr) {
                const uint64_t cr = (cutoff_rows == 1ULL) ? 0ULL : row;
                if (!tenzza::runtime::prim::BitmaskRowValid(cutoff_valid, cr)) cut_ok = false;
                else cutoff = cutoff_data[cr];
            }
            if (!active || !cut_ok || !ReadExtStrRowSpanCachedDev(s0, row, nullptr, sp0) ||
                !ReadExtStrRowSpanCachedDev(s1, row, nullptr, sp1)) {
                l_null = 1u;
                if (sim_op == kSimHamming) static_cast<int64_t *>(dst_out)[row] = 0LL;
                else static_cast<double *>(dst_out)[row] = 0.0;
            } else {
                uint8_t b0[AnyFsst ? kDynFsstStackBuf : 1u];
                uint8_t b1[AnyFsst ? kDynFsstStackBuf : 1u];
                const uint8_t *p0 = nullptr, *p1 = nullptr;
                uint32_t l0 = 0u, l1 = 0u;
                if (!DecodeRawOrFsstToBufDev(sp0, AnyFsst ? b0 : nullptr,
                                             AnyFsst ? kDynFsstStackBuf : 0u, p0, l0) ||
                    !DecodeRawOrFsstToBufDev(sp1, AnyFsst ? b1 : nullptr,
                                             AnyFsst ? kDynFsstStackBuf : 0u, p1, l1)) {
                    l_err |= kExtFlagUnsup;
                    l_null = 1u;
                } else {
                    vf = 1u;
                    if (sim_op == kSimHamming) {
                        bool bad = false;
                        const int64_t v = EvalHammingDev(p0, l0, p1, l1, bad);
                        if (bad) l_err |= kSimFlagInvalidInput;
                        static_cast<int64_t *>(dst_out)[row] = v;
                    } else if (sim_op == kSimJaccard) {
                        bool bad = false;
                        const double v = EvalJaccardDev(p0, l0, p1, l1, bad);
                        if (bad) l_err |= kSimFlagInvalidInput;
                        static_cast<double *>(dst_out)[row] = v;
                    } else {
                        bool unsup = false;
                        const double v = EvalJaroCoreDev(p0, l0, p1, l1, sim_op == kSimJaroWinkler,
                                                         cutoff, unsup);
                        if (unsup) l_err |= kExtFlagUnsup;
                        static_cast<double *>(dst_out)[row] = v;
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

inline int32_t EvalSimilarityOpsHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                     uint32_t sim_op, uint8_t sep_is_null,
                                     TenzzaColumnView *dst_out, int32_t device_id) {
    if (!inputs || num_inputs == 0u || sim_op > kSimJaroWinkler) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    if (op_in != 2u && !(op_in == 3u && (sim_op == kSimJaro || sim_op == kSimJaroWinkler))) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    const int32_t out_dt = (sim_op == kSimHamming) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_F64;
    ResetOutView(dst_out, out_dt);

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    ExtStrInputDev s0{}, s1{};
    int32_t rc = ResolveStringInput(inputs[0], s0, pinned);
    if (rc != TENZZA_STRING_OK) return rc;
    rc = ResolveStringInput(inputs[1], s1, pinned);
    if (rc != TENZZA_STRING_OK) return rc;

    const double *cut_data = nullptr;
    const uint64_t *cut_valid = nullptr;
    uint64_t cut_rows = 0ULL;
    if (op_in == 3u) {
        if (inputs[2].storage_kind != TENZZA_STORAGE_FLAT || inputs[2].dtype != TENZZA_DTYPE_F64) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        cut_data = static_cast<const double *>(inputs[2].d_data);
        cut_valid = inputs[2].d_valid_bits;
        cut_rows = inputs[2].row_count;
    }

    uint64_t nrows = s0.row_count;
    if (s1.row_count > nrows) nrows = s1.row_count;
    if (op_in == 3u && cut_rows > nrows) nrows = cut_rows;
    if (has_fv && fr > nrows) nrows = fr;
    if (s0.row_count == 0ULL || s1.row_count == 0ULL || (op_in == 3u && cut_rows == 0ULL) ||
        nrows == 0ULL) {
        return TENZZA_STRING_OK;
    }

    ScopedDeviceBuf b_data(device_id), b_valid(device_id);
    if (!b_data.Alloc(nrows * sizeof(int64_t)) ||
        !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(nrows);
    const bool any_fsst = (s0.kind == kInVNativeFsst) || (s1.kind == kInVNativeFsst);
    if (any_fsst) {
        SimilarityKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            s0, s1, cut_data, cut_valid, cut_rows, sim_op, d_fb, nrows, b_data.ptr,
            b_valid.As<uint64_t>(), d_meta->flags);
    } else {
        SimilarityKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            s0, s1, cut_data, cut_valid, cut_rows, sim_op, d_fb, nrows, b_data.ptr,
            b_valid.As<uint64_t>(), d_meta->flags);
    }
    auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((hm->flags[1] & kSimFlagInvalidInput) != 0u) {
        dst_out->has_nulls = 3u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    dst_out->d_data = b_data.Release();
    if (hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    return TENZZA_STRING_OK;
}

} // namespace r8_similarity
} // namespace tenzza::string::ext
