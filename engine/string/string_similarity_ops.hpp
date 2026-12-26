// SPDX-License-Identifier: Apache-2.0
// GPU String Similarity Operators: HAMMING / MISMATCHES, JACCARD, JARO_SIMILARITY,
// and JARO_WINKLER_SIMILARITY (CUDA & AMD ROCm HIP portable).
// Note: edit distance (levenshtein) is intentionally omitted to preserve CPU calibration sentinel.
#pragma once

#include "string/string_extended_ops_common.hpp"
#define TENZZA_DICT_TRANSFORMS_CORE_ONLY 1
#include "string/string_dict_transforms.hpp"
#undef TENZZA_DICT_TRANSFORMS_CORE_ONLY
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
// Fast inline 64B stack bitsets for <=512B; cold noinline 256B bitsets for 513..2048B;
// dynamic global scratch bitsets (`EvalJaroDynBufDev`) for arbitrary >2048B strings.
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

__device__ __noinline__ double EvalJaroDynBufDev(const uint8_t *s1, uint32_t l1,
                                                 const uint8_t *s2, uint32_t l2,
                                                 bool winkler, double cutoff,
                                                 uint64_t *f1, uint64_t *f2) {
    if (l1 == 0u || l2 == 0u) return 0.0;
    if (l1 == l2) {
        bool eq = true;
        for (uint32_t i = 0u; i < l1; ++i) {
            if (s1[i] != s2[i]) { eq = false; break; }
        }
        if (eq) return (1.0 >= cutoff) ? 1.0 : 0.0;
    }
    const uint32_t max_len = (l1 > l2) ? l1 : l2;
    const uint32_t bound = (max_len >= 2u) ? (max_len / 2u - 1u) : 0u;
    const uint32_t w1 = (l1 + 63u) >> 6u;
    const uint32_t w2 = (l2 + 63u) >> 6u;
    for (uint32_t w = 0u; w < w1; ++w) f1[w] = 0ULL;
    for (uint32_t w = 0u; w < w2; ++w) f2[w] = 0ULL;

    uint64_t s2_has[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    for (uint32_t j = 0u; j < l2; ++j) {
        const uint8_t c2 = s2[j];
        s2_has[c2 >> 6u] |= (1ULL << (c2 & 63u));
    }

    uint32_t matches = 0u;
    for (uint32_t i = 0u; i < l1; ++i) {
        const uint8_t ch = s1[i];
        if (((s2_has[ch >> 6u] >> (ch & 63u)) & 1ULL) == 0ULL) continue;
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
                                                  bool winkler, double cutoff, bool &ovf) {
    if (l1 == 0u || l2 == 0u) return 0.0;
    if (l1 > 2048u || l2 > 2048u) {
        ovf = true;
        return 0.0;
    }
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

__device__ __forceinline__ double EvalJaroBitParShortDev(
    const uint8_t *s1, uint32_t l1, const uint8_t *s2, uint32_t l2,
    const uint64_t *s2_char_mask, bool winkler, double cutoff) {
    if (l1 == 0u || l2 == 0u) return 0.0;
    if (l1 == l2) {
        bool eq = true;
        for (uint32_t i = 0u; i < l1; ++i) {
            if (s1[i] != s2[i]) { eq = false; break; }
        }
        if (eq) return (1.0 >= cutoff) ? 1.0 : 0.0;
    }
    const uint32_t max_len = (l1 > l2) ? l1 : l2;
    const uint32_t bound = (max_len >= 2u) ? (max_len / 2u - 1u) : 0u;
    const uint32_t i_lim = (bound + l2 < l1) ? (bound + l2) : l1;
    const uint64_t full_l2_mask = (l2 == 64u) ? ~0ULL : ((1ULL << l2) - 1ULL);
    uint64_t f1_0 = 0ULL, f1_1 = 0ULL, f1_2 = 0ULL, f1_3 = 0ULL;
    uint64_t f2 = 0ULL;
    uint32_t matches = 0u;
    for (uint32_t i = 0u; i < i_lim; ++i) {
        const uint64_t avail_all = s2_char_mask[s1[i]] & ~f2;
        if (avail_all == 0ULL) continue;
        const uint32_t lo = (i > bound) ? (i - bound) : 0u;
        const uint32_t hi = (i + bound + 1u < l2) ? (i + bound + 1u) : l2;
        const uint64_t hi_mask = (hi == 64u) ? ~0ULL : ((1ULL << hi) - 1ULL);
        const uint64_t avail = avail_all & hi_mask & ((~0ULL) << lo);
        if (avail != 0ULL) {
            const uint32_t j = static_cast<uint32_t>(__ffsll(static_cast<long long>(avail)) - 1);
            f2 |= (1ULL << j);
            const uint64_t bi = 1ULL << (i & 63u);
            if (i < 64u) f1_0 |= bi;
            else if (i < 128u) f1_1 |= bi;
            else if (i < 192u) f1_2 |= bi;
            else f1_3 |= bi;
            ++matches;
            if (f2 == full_l2_mask) break;
        }
    }
    if (matches == 0u) return 0.0;

    uint32_t half_trans = 0u;
    uint64_t rem2 = f2;
    uint64_t f1_words[4] = {f1_0, f1_1, f1_2, f1_3};
    #pragma unroll
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        uint64_t bits = f1_words[wi];
        const uint32_t base = wi << 6u;
        while (bits != 0ULL) {
            const uint32_t bi = static_cast<uint32_t>(__ffsll(static_cast<long long>(bits)) - 1);
            bits &= (bits - 1ULL);
            const uint32_t k = static_cast<uint32_t>(__ffsll(static_cast<long long>(rem2)) - 1);
            rem2 &= (rem2 - 1ULL);
            if (s1[base + bi] != s2[k]) ++half_trans;
        }
    }
    const double dm = static_cast<double>(matches);
    const double trans = static_cast<double>(half_trans / 2u);
    double sim = ((dm / static_cast<double>(l1)) + (dm / static_cast<double>(l2)) +
                  ((dm - trans) / dm)) /
                 3.0;
    if (winkler && sim > 0.7) {
        uint32_t prefix = 0u;
        const uint32_t min_l = (l1 < l2) ? l1 : l2;
        const uint32_t max_p = (min_l < 4u) ? min_l : 4u;
        while (prefix < max_p && s1[prefix] == s2[prefix]) ++prefix;
        sim += static_cast<double>(prefix) * 0.1 * (1.0 - sim);
    }
    return (sim >= cutoff) ? sim : 0.0;
}

__device__ __forceinline__ void InitJaroMasks(const uint8_t *literal, uint32_t length,
                                               uint8_t *bytes, uint64_t *masks) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t code = tid; code < 256u; code += kBlockThreads) masks[code] = 0ULL;
    if (tid < length) bytes[tid] = literal[tid];
    __syncthreads();
    if (tid == 0u) {
        for (uint32_t pos = 0u; pos < length; ++pos) masks[bytes[pos]] |= 1ULL << pos;
    }
    __syncthreads();
}

__global__ void DictEvalJaroShortConstKernel(DictPushdownDev dp,
                                             const uint8_t *__restrict__ d_const,
                                             uint32_t const_len, bool winkler, double cutoff,
                                             double *__restrict__ d_entry_vals,
                                             uint8_t *__restrict__ d_entry_state,
                                             uint32_t *__restrict__ d_ovf_count) {
    __shared__ uint64_t s_char_mask[256];
    __shared__ uint8_t s_const[64];
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_seg_uniform;
    __shared__ uint32_t s_seg_base;
    __shared__ VarcharNativeSegDesc s_seg_desc;
    const uint32_t tid = threadIdx.x;
    InitJaroMasks(d_const, const_len, s_const, s_char_mask);

    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    const uint32_t n = dp.total_entries;
    const uint32_t n_tiles = (n + kBlockThreads - 1u) / kBlockThreads;
    const uint32_t tpb = (n_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t tile_lo = blockIdx.x * tpb;
    const uint32_t tile_hi = (tile_lo + tpb < n_tiles) ? (tile_lo + tpb) : n_tiles;
    const bool check_fsst = (dp.is_global_dict == 0u && dp.has_dict_fsst != 0u);
    const uint32_t nsegs = dp.seg_hi - dp.seg_lo;
    uint32_t l_ovf = 0u;
    for (uint32_t tile = tile_lo; tile < tile_hi; ++tile) {
        const uint32_t br = tile * kBlockThreads;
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
            double out_v = 0.0;
            uint8_t state = 0u;
            if (has_val) {
                uint8_t sbuf[256];
                const uint8_t *eptr = nullptr;
                uint32_t elen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, sbuf, 256u, eptr, elen) || elen > 256u) {
                    state = kDictEntryStateOvf;
                    ++l_ovf;
                } else {
                    out_v = EvalJaroBitParShortDev(eptr, elen, s_const, const_len, s_char_mask,
                                                   winkler, cutoff);
                    state = 0x80u;
                }
            }
            d_entry_vals[eid] = out_v;
            d_entry_state[eid] = state;
        }
    }
    if (l_ovf != 0u) atomicAdd(d_ovf_count, l_ovf);
}

__global__ void DictEvalJaroShortConstOvfKernel(
    DictPushdownDev dp, const uint8_t *literal, uint32_t length, bool winkler, double cutoff,
    const uint32_t *eids, const uint32_t *lengths, const uint32_t *collected, uint32_t capacity,
    double *values, uint8_t *states) {
    __shared__ uint64_t masks[256];
    __shared__ uint8_t bytes[64];
    InitJaroMasks(literal, length, bytes, masks);
    const uint32_t count = *collected < capacity ? *collected : capacity;
    const uint64_t full = ~0ULL >> (64u - length);
    for (uint32_t idx = blockIdx.x * kBlockThreads + threadIdx.x; idx < count;
         idx += gridDim.x * kBlockThreads) {
        const uint32_t eid = eids[idx], decoded = lengths[idx];
        ExtStrRowRawOrFsst span{};
        values[eid] = 0.0;
        states[eid] = static_cast<uint8_t>(kExtFlagUnsup & 0x3Fu);
        if (decoded == 0xFFFFFFFFu || decoded <= 256u) continue;
        if (!ReadDictEntrySpanDev(dp, eid, span)) {
            states[eid] = 0u;
            continue;
        }
        const uint32_t bound = decoded / 2u - 1u;
        ExtFsstCursor cursor{};
        uint8_t matched[64];
        uint32_t matches = 0u, prefix = 0u;
        uint64_t used = 0ULL;
        bool valid = true;
        for (uint32_t pos = 0u; pos < bound + length; ++pos) {
            uint8_t byte;
            if (span.is_fsst != 0u) {
                if (!cursor.NextByte(span.ptr, span.len, span.fsst_syms, span.fsst_slens, byte)) {
                    valid = false;
                    break;
                }
            } else {
                byte = span.ptr[pos];
            }
            if (pos == prefix && pos < 4u && pos < length && byte == bytes[pos]) ++prefix;
            const uint32_t lower = pos > bound ? pos - bound : 0u;
            const uint64_t available = masks[byte] & ~used & (~0ULL << lower);
            if (available == 0ULL) continue;
            used |= available & (0ULL - available);
            matched[matches++] = byte;
            if (used == full) break;
        }
        if (!valid) continue;
        states[eid] = 0x80u;
        if (matches == 0u) continue;
        uint32_t mismatches = 0u;
        for (uint32_t rank = 0u; rank < matches; ++rank) {
            const int pos = __ffsll(static_cast<long long>(used)) - 1;
            mismatches += matched[rank] != bytes[pos];
            used &= used - 1ULL;
        }
        const double common = static_cast<double>(matches);
        double score = (common / decoded + common / length + (common - mismatches / 2u) / common) / 3.0;
        if (winkler && score > 0.7) score += static_cast<double>(prefix) * 0.1 * (1.0 - score);
        values[eid] = score >= cutoff ? score : 0.0;
    }
}

// ---------------------------------------------------------------------------
// O(|dict|) Dict-Domain Pushdown + 2-Pass >2048B Dynamic Scratch Spillover
// ---------------------------------------------------------------------------

template <typename OutT>
struct SimilarityDictFastOp {
    const uint8_t *d_const;
    uint32_t const_len;
    uint32_t sim_op;
    uint8_t const_is_second;
    double cutoff;

    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, OutT &out_v,
                                               uint8_t &err_m) const {
        uint8_t sbuf[512];
        const uint8_t *eptr = nullptr;
        uint32_t elen = 0u;
        if (!DecodeRawOrFsstToBufDev(sp, sbuf, 512u, eptr, elen)) {
            err_m |= kDictEntryStateOvf;
            return false;
        }
        const uint8_t *p0 = const_is_second ? eptr : d_const;
        const uint32_t l0 = const_is_second ? elen : const_len;
        const uint8_t *p1 = const_is_second ? d_const : eptr;
        const uint32_t l1 = const_is_second ? const_len : elen;
        if constexpr (std::is_same_v<OutT, int64_t>) {
            bool bad = false;
            out_v = EvalHammingDev(p0, l0, p1, l1, bad);
            if (bad) err_m |= static_cast<uint8_t>(kSimFlagInvalidInput);
            return true;
        } else {
            if (sim_op == kSimJaccard) {
                bool bad = false;
                out_v = EvalJaccardDev(p0, l0, p1, l1, bad);
                if (bad) err_m |= static_cast<uint8_t>(kSimFlagInvalidInput);
                return true;
            }
            bool ovf = false;
            out_v = EvalJaroCoreDev(p0, l0, p1, l1, sim_op == kSimJaroWinkler, cutoff, ovf);
            if (ovf) {
                err_m |= kDictEntryStateOvf;
                return false;
            }
            return true;
        }
    }
};

template <typename OutT>
__global__ void DictEvalSimilarityOvfBatchKernel(
    DictPushdownDev dp, const uint8_t *__restrict__ d_const, uint32_t const_len, uint32_t sim_op,
    uint8_t const_is_second, double cutoff, const uint32_t *__restrict__ d_batch_eids,
    const uint64_t *__restrict__ d_str_offs, const uint32_t *__restrict__ d_str_lens,
    const uint64_t *__restrict__ d_bs_word_offs, uint32_t batch_count,
    uint8_t *__restrict__ d_str_buf, uint64_t *__restrict__ d_bs_buf,
    OutT *__restrict__ d_entry_vals, uint8_t *__restrict__ d_entry_state) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t idx = blockIdx.x * kBlockThreads + threadIdx.x; idx < batch_count;
         idx += stride) {
        const uint32_t eid = d_batch_eids[idx];
        const uint32_t dlen = d_str_lens[idx];
        if (dlen == 0xFFFFFFFFu) {
            d_entry_vals[eid] = OutT{};
            d_entry_state[eid] = static_cast<uint8_t>(kExtFlagUnsup & 0x3Fu);
            continue;
        }
        ExtStrRowRawOrFsst sp{};
        OutT out_v{};
        uint8_t state = 0u;
        if (ReadDictEntrySpanDev(dp, eid, sp)) {
            const uint8_t *eptr = sp.ptr;
            uint32_t elen = sp.len;
            if (sp.is_fsst != 0u) {
                uint8_t *dst = d_str_buf + d_str_offs[idx];
                elen = (dlen > 0u) ? tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len, sp.fsst_syms,
                                                                  sp.fsst_slens, dst, 0u)
                                   : 0u;
                eptr = (elen > 0u) ? dst : nullptr;
            }
            const uint8_t *p0 = const_is_second ? eptr : d_const;
            const uint32_t l0 = const_is_second ? elen : const_len;
            const uint8_t *p1 = const_is_second ? d_const : eptr;
            const uint32_t l1 = const_is_second ? const_len : elen;
            uint8_t err_m = 0u;
            if constexpr (std::is_same_v<OutT, int64_t>) {
                bool bad = false;
                out_v = EvalHammingDev(p0, l0, p1, l1, bad);
                if (bad) err_m |= static_cast<uint8_t>(kSimFlagInvalidInput);
            } else if (sim_op == kSimJaccard) {
                bool bad = false;
                out_v = EvalJaccardDev(p0, l0, p1, l1, bad);
                if (bad) err_m |= static_cast<uint8_t>(kSimFlagInvalidInput);
            } else {
                const uint32_t w0 = (l0 + 63u) >> 6u;
                uint64_t *f1 = d_bs_buf + d_bs_word_offs[idx];
                uint64_t *f2 = f1 + w0;
                out_v = EvalJaroDynBufDev(p0, l0, p1, l1, sim_op == kSimJaroWinkler, cutoff, f1, f2);
            }
            state = static_cast<uint8_t>(0x80u | (err_m & 0x3Fu));
        }
        d_entry_vals[eid] = out_v;
        d_entry_state[eid] = state;
    }
}

template <typename OutT>
inline int32_t TryRunDictSimilarityTyped(
    const ExtStrInputDev &var_src, const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
    const std::shared_ptr<GpuVarcharDictCol> &vdict, const uint8_t *d_const, uint32_t const_len,
    uint32_t sim_op, uint8_t const_is_second, double cutoff, const uint64_t *d_fb, uint64_t nrows,
    TenzzaColumnView *dst_out, int32_t device_id) {
    if (nrows == 0ULL || var_src.row_count != nrows) return kDictPushdownFallback;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) return kDictPushdownFallback;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    DictPushdownHost dph(device_id);
    ScopedDeviceBuf b_evals(device_id), b_estate(device_id), b_meta(device_id), b_data(device_id),
        b_valid(device_id);
    StreamSyncGuard guard(stream);
    if (!PrepareDictPushdownHost(var_src, vnative, vdict, nrows, false, device_id, stream, dph,
                                 true)) {
        return kDictPushdownFallback;
    }
    const uint32_t n_ent = dph.dev.total_entries;
    const uint64_t dict_bytes = static_cast<uint64_t>(n_ent) * (sizeof(OutT) + sizeof(uint8_t));
    if (dict_bytes > MaxDictMaterializeBytes(device_id) || !b_meta.Alloc(16u)) {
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
    const bool short_jaro = std::is_same_v<OutT, double> &&
        (sim_op == kSimJaro || sim_op == kSimJaroWinkler) &&
        const_len > 0u && const_len <= 64u && d_const != nullptr;
    if constexpr (std::is_same_v<OutT, double>) {
        if (short_jaro) {
            DictEvalJaroShortConstKernel<<<GridBlocksFor(n_ent), kBlockThreads, 0, stream>>>(
                dph.dev, d_const, const_len, sim_op == kSimJaroWinkler, cutoff,
                b_evals.As<double>(), b_estate.As<uint8_t>(), d_meta_u32 + 2);
        } else {
            SimilarityDictFastOp<OutT> fast_op{d_const, const_len, sim_op, const_is_second, cutoff};
            DictEvalUnaryFixedKernel<OutT, SimilarityDictFastOp<OutT>>
                <<<GridBlocksFor(n_ent), kBlockThreads, 0, stream>>>(
                    dph.dev, fast_op, b_evals.As<OutT>(), b_estate.As<uint8_t>(), d_meta_u32 + 2);
        }
    } else {
        SimilarityDictFastOp<OutT> fast_op{d_const, const_len, sim_op, const_is_second, cutoff};
        DictEvalUnaryFixedKernel<OutT, SimilarityDictFastOp<OutT>>
            <<<GridBlocksFor(n_ent), kBlockThreads, 0, stream>>>(
                dph.dev, fast_op, b_evals.As<OutT>(), b_estate.As<uint8_t>(), d_meta_u32 + 2);
    }
    uint32_t h_ovf = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_ovf, d_meta_u32 + 2, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    const uint32_t ovf_n = h_ovf;
    ScopedDeviceBuf b_eids(device_id), b_lens(device_id), b_pos(device_id);
    StreamSyncGuard collect_guard(stream);
    if (ovf_n > 0u) {
        if (!b_eids.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint32_t)) ||
            !b_lens.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint32_t)) ||
            !b_pos.Alloc(sizeof(uint32_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        collect_guard.dirty = true;
        if (HipFail(hipMemsetAsync(b_pos.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        DictCollectOvfEidsKernel<0><<<GridBlocksFor(n_ent), kBlockThreads, 0, stream>>>(
            dph.dev, b_estate.As<uint8_t>(), b_eids.As<uint32_t>(), b_lens.As<uint32_t>(),
            b_pos.As<uint32_t>(), ovf_n);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (short_jaro) {
            DictEvalJaroShortConstOvfKernel<<<GridBlocksFor(ovf_n), kBlockThreads, 0, stream>>>(
                dph.dev, d_const, const_len, sim_op == kSimJaroWinkler, cutoff,
                b_eids.As<uint32_t>(), b_lens.As<uint32_t>(), b_pos.As<uint32_t>(), ovf_n,
                b_evals.As<double>(), b_estate.As<uint8_t>());
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }
    if (ovf_n > 0u && !short_jaro) {
        ScopedDeviceBuf b_soffs(device_id), b_boffs(device_id), b_sbuf(device_id), b_bsbuf(device_id);
        StreamSyncGuard ovf_guard(stream);
        std::vector<uint32_t> h_lens(ovf_n, 0u);
        uint32_t h_got = 0u;
        if (HipFail(hipMemcpyAsync(h_lens.data(), b_lens.ptr,
                                   static_cast<size_t>(ovf_n) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&h_got, b_pos.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        collect_guard.dirty = false;
        const uint32_t eff_n = (h_got < ovf_n) ? h_got : ovf_n;
        const bool is_jaro = (sim_op == kSimJaro || sim_op == kSimJaroWinkler);
        const uint64_t const_words = (static_cast<uint64_t>(const_len) + 63ULL) >> 6u;
        struct SimBatch { uint32_t lo, cnt; uint64_t sbytes, bwords; };
        std::vector<SimBatch> batches;
        uint64_t max_sb = 0ULL, max_bw = 0ULL;
        uint32_t max_cnt = 0u;
        for (uint32_t i = 0u; i < eff_n;) {
            uint32_t j = i;
            uint64_t sb = 0ULL, bw = 0ULL;
            while (j < eff_n) {
                const uint32_t L = (h_lens[j] == 0xFFFFFFFFu) ? 0u : h_lens[j];
                const uint64_t ew = is_jaro ? (((static_cast<uint64_t>(L) + 63ULL) >> 6u) + const_words) : 0ULL;
                if (j > i && (sb + L + (bw + ew) * sizeof(uint64_t)) > kDictOvfBatchMaxBytes) break;
                sb += L; bw += ew; ++j;
            }
            const uint32_t cnt = j - i;
            batches.push_back(SimBatch{i, cnt, sb, bw});
            if (sb > max_sb) max_sb = sb;
            if (bw > max_bw) max_bw = bw;
            if (cnt > max_cnt) max_cnt = cnt;
            i = j;
        }
        if (max_cnt > 0u) {
            if (!b_soffs.Alloc(static_cast<uint64_t>(max_cnt) * sizeof(uint64_t)) ||
                !b_boffs.Alloc(static_cast<uint64_t>(max_cnt) * sizeof(uint64_t)) ||
                (max_sb > 0ULL && !b_sbuf.Alloc(max_sb)) ||
                (max_bw > 0ULL && !b_bsbuf.Alloc(max_bw * sizeof(uint64_t)))) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }
            std::vector<uint64_t> h_so(max_cnt, 0ULL), h_bo(max_cnt, 0ULL);
            for (const auto &bt : batches) {
                uint64_t so = 0ULL, bo = 0ULL;
                for (uint32_t k = 0u; k < bt.cnt; ++k) {
                    h_so[k] = so;
                    h_bo[k] = bo;
                    const uint32_t L = h_lens[bt.lo + k];
                    if (L != 0xFFFFFFFFu) {
                        so += L;
                        if (is_jaro) bo += ((static_cast<uint64_t>(L) + 63ULL) >> 6u) + const_words;
                    }
                }
                ovf_guard.dirty = true;
                if (HipFail(hipMemcpyAsync(b_soffs.ptr, h_so.data(),
                                           static_cast<size_t>(bt.cnt) * sizeof(uint64_t),
                                           hipMemcpyHostToDevice, stream)) ||
                    HipFail(hipMemcpyAsync(b_boffs.ptr, h_bo.data(),
                                           static_cast<size_t>(bt.cnt) * sizeof(uint64_t),
                                           hipMemcpyHostToDevice, stream))) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
                DictEvalSimilarityOvfBatchKernel<OutT>
                    <<<GridBlocksFor(bt.cnt), kBlockThreads, 0, stream>>>(
                        dph.dev, d_const, const_len, sim_op, const_is_second, cutoff,
                        b_eids.As<uint32_t>() + bt.lo, b_soffs.As<uint64_t>(),
                        b_lens.As<uint32_t>() + bt.lo, b_boffs.As<uint64_t>(), bt.cnt,
                        b_sbuf.As<uint8_t>(), b_bsbuf.As<uint64_t>(), b_evals.As<OutT>(),
                        b_estate.As<uint8_t>());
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

    collect_guard.dirty = false;
    const uint32_t ferr = h_flags[1] & 0x3Fu;
    if ((ferr & kSimFlagInvalidInput) != 0u) {
        dst_out->has_nulls = 3u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((ferr & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    dst_out->d_data = b_data.Release();
    if (h_flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    return TENZZA_STRING_OK;
}

// ---------------------------------------------------------------------------
// Flat / Two-Column Row Kernels + 2-Pass Dynamic Scratch Spillover (0 host leaks)
// ---------------------------------------------------------------------------

template <bool AnyFsst>
__global__ void SimilarityKernel(ExtStrInputDev s0, ExtStrInputDev s1,
                                 const double *__restrict__ cutoff_data,
                                 const uint64_t *__restrict__ cutoff_valid, uint64_t cutoff_rows,
                                 uint32_t sim_op, const uint64_t *__restrict__ d_fb,
                                 uint64_t row_count, void *__restrict__ dst_out,
                                 uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_flags,
                                 uint32_t *__restrict__ d_ovf_count) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u, l_ovf = 0u;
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
                    ++l_ovf;
                    if (sim_op == kSimHamming) static_cast<int64_t *>(dst_out)[row] = 0LL;
                    else static_cast<double *>(dst_out)[row] = 0.0;
                } else if (sim_op == kSimHamming) {
                    vf = 1u;
                    bool bad = false;
                    const int64_t v = EvalHammingDev(p0, l0, p1, l1, bad);
                    if (bad) l_err |= kSimFlagInvalidInput;
                    static_cast<int64_t *>(dst_out)[row] = v;
                } else if (sim_op == kSimJaccard) {
                    vf = 1u;
                    bool bad = false;
                    const double v = EvalJaccardDev(p0, l0, p1, l1, bad);
                    if (bad) l_err |= kSimFlagInvalidInput;
                    static_cast<double *>(dst_out)[row] = v;
                } else {
                    bool ovf = false;
                    const double v = EvalJaroCoreDev(p0, l0, p1, l1, sim_op == kSimJaroWinkler,
                                                     cutoff, ovf);
                    if (ovf) {
                        ++l_ovf;
                        static_cast<double *>(dst_out)[row] = 0.0;
                    } else {
                        vf = 1u;
                        static_cast<double *>(dst_out)[row] = v;
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
    if (l_ovf) atomicAdd(d_ovf_count, l_ovf);
}

__global__ void SimilarityCollectOvfRowsKernel(ExtStrInputDev s0, ExtStrInputDev s1,
                                               const uint64_t *__restrict__ cutoff_valid,
                                               uint64_t cutoff_rows, bool has_cutoff,
                                               uint32_t sim_op, const uint64_t *__restrict__ d_fb,
                                               uint64_t row_count,
                                               const uint64_t *__restrict__ dst_valid,
                                               uint64_t *__restrict__ d_ovf_rows,
                                               uint32_t *__restrict__ d_ovf_l0,
                                               uint32_t *__restrict__ d_ovf_l1,
                                               uint32_t *__restrict__ d_ovf_pos, uint32_t max_ovf) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         row < row_count; row += stride) {
        if (tenzza::runtime::prim::BitmaskRowValid(dst_valid, row)) continue;
        if (d_fb != nullptr && !tenzza::runtime::prim::BitmaskRowValid(d_fb, row)) continue;
        if (has_cutoff) {
            const uint64_t cr = (cutoff_rows == 1ULL) ? 0ULL : row;
            if (!tenzza::runtime::prim::BitmaskRowValid(cutoff_valid, cr)) continue;
        }
        ExtStrRowRawOrFsst sp0{}, sp1{};
        if (!ReadExtStrRowSpanCachedDev(s0, row, nullptr, sp0) ||
            !ReadExtStrRowSpanCachedDev(s1, row, nullptr, sp1)) {
            continue;
        }
        const uint64_t len0 =
            (sp0.is_fsst != 0u) ? ExtFsstMeasureLen64(sp0.ptr, sp0.len, sp0.fsst_slens)
                                : static_cast<uint64_t>(sp0.len);
        const uint64_t len1 =
            (sp1.is_fsst != 0u) ? ExtFsstMeasureLen64(sp1.ptr, sp1.len, sp1.fsst_slens)
                                : static_cast<uint64_t>(sp1.len);
        const bool is_jaro = (sim_op == kSimJaro || sim_op == kSimJaroWinkler);
        const bool needed = (sp0.is_fsst != 0u && len0 > kDynFsstStackBuf) ||
                            (sp1.is_fsst != 0u && len1 > kDynFsstStackBuf) ||
                            (is_jaro && (len0 > 2048ULL || len1 > 2048ULL));
        if (!needed) continue;
        const uint32_t slot = atomicAdd(d_ovf_pos, 1u);
        if (slot < max_ovf) {
            d_ovf_rows[slot] = row;
            d_ovf_l0[slot] = (len0 < kMaxU32) ? static_cast<uint32_t>(len0) : 0xFFFFFFFFu;
            d_ovf_l1[slot] = (len1 < kMaxU32) ? static_cast<uint32_t>(len1) : 0xFFFFFFFFu;
        }
    }
}

__global__ void SimilarityEvalOvfRowsBatchKernel(
    ExtStrInputDev s0, ExtStrInputDev s1, const double *__restrict__ cutoff_data,
    uint64_t cutoff_rows, uint32_t sim_op, const uint64_t *__restrict__ d_batch_rows,
    const uint64_t *__restrict__ d_s0_offs, const uint32_t *__restrict__ d_l0,
    const uint64_t *__restrict__ d_s1_offs, const uint32_t *__restrict__ d_l1,
    const uint64_t *__restrict__ d_bs_offs, uint32_t batch_count, uint8_t *__restrict__ d_str_buf,
    uint64_t *__restrict__ d_bs_buf, void *__restrict__ dst_out,
    uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_flags) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    uint32_t l_err = 0u;
    for (uint32_t idx = blockIdx.x * kBlockThreads + threadIdx.x; idx < batch_count;
         idx += stride) {
        const uint64_t row = d_batch_rows[idx];
        const uint32_t len0 = d_l0[idx];
        const uint32_t len1 = d_l1[idx];
        if (len0 == 0xFFFFFFFFu || len1 == 0xFFFFFFFFu) {
            l_err |= kExtFlagUnsup;
            continue;
        }
        ExtStrRowRawOrFsst sp0{}, sp1{};
        if (!ReadExtStrRowSpanCachedDev(s0, row, nullptr, sp0) ||
            !ReadExtStrRowSpanCachedDev(s1, row, nullptr, sp1)) {
            continue;
        }
        const uint8_t *p0 = sp0.ptr;
        uint32_t l0 = sp0.len;
        if (sp0.is_fsst != 0u) {
            uint8_t *dst0 = d_str_buf + d_s0_offs[idx];
            l0 = (len0 > 0u) ? tenzza::tl::FsstDecompressTo(sp0.ptr, 0u, sp0.len, sp0.fsst_syms,
                                                            sp0.fsst_slens, dst0, 0u)
                             : 0u;
            p0 = (l0 > 0u) ? dst0 : nullptr;
        }
        const uint8_t *p1 = sp1.ptr;
        uint32_t l1 = sp1.len;
        if (sp1.is_fsst != 0u) {
            uint8_t *dst1 = d_str_buf + d_s1_offs[idx];
            l1 = (len1 > 0u) ? tenzza::tl::FsstDecompressTo(sp1.ptr, 0u, sp1.len, sp1.fsst_syms,
                                                            sp1.fsst_slens, dst1, 0u)
                             : 0u;
            p1 = (l1 > 0u) ? dst1 : nullptr;
        }
        double cutoff = 0.0;
        if (cutoff_data != nullptr) {
            cutoff = cutoff_data[(cutoff_rows == 1ULL) ? 0ULL : row];
        }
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
            const uint32_t w0 = (l0 + 63u) >> 6u;
            uint64_t *f1 = d_bs_buf + d_bs_offs[idx];
            uint64_t *f2 = f1 + w0;
            static_cast<double *>(dst_out)[row] =
                EvalJaroDynBufDev(p0, l0, p1, l1, sim_op == kSimJaroWinkler, cutoff, f1, f2);
        }
        atomicOr(reinterpret_cast<unsigned long long *>(&dst_valid[row >> 6u]),
                 static_cast<unsigned long long>(1ULL << (row & 63ULL)));
    }
    if (l_err) atomicOr(&d_flags[1], l_err);
}

__global__ void CheckFlatUniformConstKernel(const uint8_t *__restrict__ d_bytes,
                                            const uint32_t *__restrict__ d_offs,
                                            const uint32_t *__restrict__ d_lens,
                                            const uint64_t *__restrict__ d_valid, uint64_t nrows,
                                            uint32_t clen, uint32_t *__restrict__ d_mismatch) {
    __shared__ uint8_t s_ref[64];
    const uint32_t tid = threadIdx.x;
    if (tid < clen) s_ref[tid] = d_bytes[d_offs[0] + tid];
    __syncthreads();
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; r < nrows;
         r += stride) {
        if (d_valid != nullptr && !tenzza::runtime::prim::BitmaskRowValid(d_valid, r)) {
            atomicOr(d_mismatch, 1u);
            return;
        }
        const uint32_t off = d_offs[r];
        const uint32_t len = d_lens ? d_lens[r] : (d_offs[r + 1ULL] - off);
        if (len != clen) {
            atomicOr(d_mismatch, 1u);
            return;
        }
        const uint8_t *p = d_bytes + off;
        for (uint32_t i = 0u; i < clen; ++i) {
            if (p[i] != s_ref[i]) {
                atomicOr(d_mismatch, 1u);
                return;
            }
        }
    }
}

inline bool TryExtractUniformConstStrHost(const ExtStrInputDev &csrc, uint64_t nrows,
                                          int32_t device_id, const uint8_t *&d_cptr_out,
                                          uint32_t &clen_out) {
    d_cptr_out = nullptr;
    clen_out = 0u;
    if (csrc.kind != kInFlat || csrc.row_offset != 0ULL || csrc.d_offsets == nullptr) {
        return false;
    }
    auto read_row0_span = [&](uint32_t &off0_out, uint32_t &len0_out) -> bool {
        if (csrc.d_lengths != nullptr) {
            return !HipFail(hipMemcpy(&off0_out, csrc.d_offsets, sizeof(uint32_t),
                                      hipMemcpyDeviceToHost)) &&
                   !HipFail(hipMemcpy(&len0_out, csrc.d_lengths, sizeof(uint32_t),
                                      hipMemcpyDeviceToHost));
        }
        uint32_t h_offs[2] = {0u, 0u};
        if (HipFail(hipMemcpy(h_offs, csrc.d_offsets, sizeof(h_offs), hipMemcpyDeviceToHost))) {
            return false;
        }
        off0_out = h_offs[0];
        len0_out = (h_offs[1] >= h_offs[0]) ? (h_offs[1] - h_offs[0]) : 0u;
        return true;
    };
    if (csrc.row_count == 1ULL) {
        if (csrc.d_valid_bits != nullptr) {
            uint64_t vw = 0ULL;
            if (HipFail(hipMemcpy(&vw, csrc.d_valid_bits, sizeof(uint64_t), hipMemcpyDeviceToHost)) ||
                (vw & 1ULL) == 0ULL) {
                return false;
            }
        }
        uint32_t off0 = 0u, len0 = 0u;
        if (!read_row0_span(off0, len0)) return false;
        clen_out = len0;
        d_cptr_out = (len0 > 0u && csrc.d_bytes) ? (csrc.d_bytes + off0) : nullptr;
        return true;
    }
    if (csrc.row_count == nrows && nrows > 1ULL && csrc.d_bytes != nullptr) {
        uint32_t off0 = 0u, clen = 0u;
        if (!read_row0_span(off0, clen)) return false;
        if (clen == 0u || clen > 64u ||
            csrc.byte_count != nrows * static_cast<uint64_t>(clen)) {
            return false;
        }
        ScopedDeviceBuf b_mm(device_id);
        if (!b_mm.Alloc(sizeof(uint32_t))) return false;
        if (HipFail(hipMemset(b_mm.ptr, 0, sizeof(uint32_t)))) return false;
        CheckFlatUniformConstKernel<<<GridBlocksFor(nrows), kBlockThreads>>>(
            csrc.d_bytes, csrc.d_offsets, csrc.d_lengths, csrc.d_valid_bits, nrows, clen,
            b_mm.As<uint32_t>());
        uint32_t h_mm = 1u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpy(&h_mm, b_mm.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost)) ||
            h_mm != 0u) {
            return false;
        }
        clen_out = clen;
        d_cptr_out = csrc.d_bytes + off0;
        return true;
    }
    return false;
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
    std::shared_ptr<GpuVarcharNativeCompCol> vn0, vn1;
    std::shared_ptr<GpuVarcharDictCol> vd0, vd1;
    ExtStrInputDev s0{}, s1{};
    int32_t rc = ResolveStringInput(inputs[0], s0, pinned, &vn0, &vd0);
    if (rc != TENZZA_STRING_OK) return rc;
    rc = ResolveStringInput(inputs[1], s1, pinned, &vn1, &vd1);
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

    // Fast path: O(|dict|) pushdown when one string operand is a constant (1-row flat OR
    // MakeConstantColumnOnGpu uniform-replicated flat) and the other is dictionary-encoded.
    const bool s0_dict_cand = (s0.row_count == nrows && (vn0 != nullptr || vd0 != nullptr || s0.kind == kInTransientDict));
    const bool s1_dict_cand = (s1.row_count == nrows && (vn1 != nullptr || vd1 != nullptr || s1.kind == kInTransientDict));
    const bool try_s1_const = (s0_dict_cand && s1.kind == kInFlat && (s1.row_count == 1ULL || s1.row_count == nrows));
    const bool try_s0_const = (!try_s1_const && s1_dict_cand && s0.kind == kInFlat && (s0.row_count == 1ULL || s0.row_count == nrows));
    if ((try_s1_const || try_s0_const) && (op_in == 2u || cut_rows == 1ULL)) {
        const ExtStrInputDev &csrc = try_s1_const ? s1 : s0;
        const ExtStrInputDev &vsrc = try_s1_const ? s0 : s1;
        const auto &vn = try_s1_const ? vn0 : vn1;
        const auto &vd = try_s1_const ? vd0 : vd1;
        bool const_ok = true;
        double h_cut = 0.0;
        if (op_in == 3u) {
            if (cut_valid != nullptr) {
                uint64_t vw = 0ULL;
                if (HipFail(hipMemcpy(&vw, cut_valid, sizeof(uint64_t), hipMemcpyDeviceToHost)) ||
                    (vw & 1ULL) == 0ULL) {
                    const_ok = false;
                }
            }
            if (const_ok && cut_data != nullptr &&
                HipFail(hipMemcpy(&h_cut, cut_data, sizeof(double), hipMemcpyDeviceToHost))) {
                const_ok = false;
            }
        }
        const uint8_t *d_cptr = nullptr;
        uint32_t clen = 0u;
        if (const_ok && TryExtractUniformConstStrHost(csrc, nrows, device_id, d_cptr, clen)) {
            const int32_t drc_dict =
                (sim_op == kSimHamming)
                    ? TryRunDictSimilarityTyped<int64_t>(vsrc, vn, vd, d_cptr, clen, sim_op,
                                                         try_s1_const ? 1u : 0u, h_cut, d_fb, nrows,
                                                         dst_out, device_id)
                    : TryRunDictSimilarityTyped<double>(vsrc, vn, vd, d_cptr, clen, sim_op,
                                                        try_s1_const ? 1u : 0u, h_cut, d_fb, nrows,
                                                        dst_out, device_id);
            if (drc_dict != kDictPushdownFallback) return drc_dict;
        }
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
    auto *d_meta = ba.Alloc<uint32_t>(4u);
    if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 4u, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(nrows);
    const bool any_fsst = (s0.kind == kInVNativeFsst) || (s1.kind == kInVNativeFsst);
    if (any_fsst) {
        SimilarityKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            s0, s1, cut_data, cut_valid, cut_rows, sim_op, d_fb, nrows, b_data.ptr,
            b_valid.As<uint64_t>(), d_meta, d_meta + 2);
    } else {
        SimilarityKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            s0, s1, cut_data, cut_valid, cut_rows, sim_op, d_fb, nrows, b_data.ptr,
            b_valid.As<uint64_t>(), d_meta, d_meta + 2);
    }
    uint32_t h_meta[4] = {0u, 0u, 0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(h_meta), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if (h_meta[2] > 0u) {
        const uint32_t ovf_n = h_meta[2];
        ScopedDeviceBuf b_rows(device_id), b_l0(device_id), b_l1(device_id), b_pos(device_id),
            b_s0o(device_id), b_s1o(device_id), b_bso(device_id), b_sbuf(device_id),
            b_bsbuf(device_id);
        StreamSyncGuard ovf_guard(stream);
        if (!b_rows.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint64_t)) ||
            !b_l0.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint32_t)) ||
            !b_l1.Alloc(static_cast<uint64_t>(ovf_n) * sizeof(uint32_t)) ||
            !b_pos.Alloc(sizeof(uint32_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        ovf_guard.dirty = true;
        if (HipFail(hipMemsetAsync(b_pos.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        SimilarityCollectOvfRowsKernel<<<grid, kBlockThreads, 0, stream>>>(
            s0, s1, cut_valid, cut_rows, cut_data != nullptr, sim_op, d_fb, nrows,
            b_valid.As<uint64_t>(), b_rows.As<uint64_t>(), b_l0.As<uint32_t>(),
            b_l1.As<uint32_t>(), b_pos.As<uint32_t>(), ovf_n);
        std::vector<uint32_t> h_l0(ovf_n, 0u), h_l1(ovf_n, 0u);
        uint32_t h_got = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_l0.data(), b_l0.ptr,
                                   static_cast<size_t>(ovf_n) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(h_l1.data(), b_l1.ptr,
                                   static_cast<size_t>(ovf_n) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&h_got, b_pos.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        ovf_guard.dirty = false;
        const uint32_t eff_n = (h_got < ovf_n) ? h_got : ovf_n;
        const bool is_jaro = (sim_op == kSimJaro || sim_op == kSimJaroWinkler);
        struct RowBatch { uint32_t lo, cnt; uint64_t sbytes, bwords; };
        std::vector<RowBatch> batches;
        uint64_t max_sb = 0ULL, max_bw = 0ULL;
        uint32_t max_cnt = 0u;
        for (uint32_t i = 0u; i < eff_n;) {
            uint32_t j = i;
            uint64_t sb = 0ULL, bw = 0ULL;
            while (j < eff_n) {
                const uint32_t l0 = (h_l0[j] == 0xFFFFFFFFu) ? 0u : h_l0[j];
                const uint32_t l1 = (h_l1[j] == 0xFFFFFFFFu) ? 0u : h_l1[j];
                const uint64_t esb = static_cast<uint64_t>(l0) + static_cast<uint64_t>(l1);
                const uint64_t ebw = is_jaro ? (((static_cast<uint64_t>(l0) + 63ULL) >> 6u) +
                                                ((static_cast<uint64_t>(l1) + 63ULL) >> 6u))
                                             : 0ULL;
                if (j > i && (sb + esb + (bw + ebw) * sizeof(uint64_t)) > kDictOvfBatchMaxBytes) {
                    break;
                }
                sb += esb; bw += ebw; ++j;
            }
            const uint32_t cnt = j - i;
            batches.push_back(RowBatch{i, cnt, sb, bw});
            if (sb > max_sb) max_sb = sb;
            if (bw > max_bw) max_bw = bw;
            if (cnt > max_cnt) max_cnt = cnt;
            i = j;
        }
        if (max_cnt > 0u) {
            if (!b_s0o.Alloc(static_cast<uint64_t>(max_cnt) * sizeof(uint64_t)) ||
                !b_s1o.Alloc(static_cast<uint64_t>(max_cnt) * sizeof(uint64_t)) ||
                !b_bso.Alloc(static_cast<uint64_t>(max_cnt) * sizeof(uint64_t)) ||
                (max_sb > 0ULL && !b_sbuf.Alloc(max_sb)) ||
                (max_bw > 0ULL && !b_bsbuf.Alloc(max_bw * sizeof(uint64_t)))) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }
            std::vector<uint64_t> h_s0o(max_cnt, 0ULL), h_s1o(max_cnt, 0ULL), h_bso(max_cnt, 0ULL);
            for (const auto &bt : batches) {
                uint64_t so = 0ULL, bo = 0ULL;
                for (uint32_t k = 0u; k < bt.cnt; ++k) {
                    const uint32_t l0 = h_l0[bt.lo + k];
                    const uint32_t l1 = h_l1[bt.lo + k];
                    h_s0o[k] = so;
                    if (l0 != 0xFFFFFFFFu) so += l0;
                    h_s1o[k] = so;
                    if (l1 != 0xFFFFFFFFu) so += l1;
                    h_bso[k] = bo;
                    if (is_jaro && l0 != 0xFFFFFFFFu && l1 != 0xFFFFFFFFu) {
                        bo += ((static_cast<uint64_t>(l0) + 63ULL) >> 6u) +
                              ((static_cast<uint64_t>(l1) + 63ULL) >> 6u);
                    }
                }
                ovf_guard.dirty = true;
                if (HipFail(hipMemcpyAsync(b_s0o.ptr, h_s0o.data(),
                                           static_cast<size_t>(bt.cnt) * sizeof(uint64_t),
                                           hipMemcpyHostToDevice, stream)) ||
                    HipFail(hipMemcpyAsync(b_s1o.ptr, h_s1o.data(),
                                           static_cast<size_t>(bt.cnt) * sizeof(uint64_t),
                                           hipMemcpyHostToDevice, stream)) ||
                    HipFail(hipMemcpyAsync(b_bso.ptr, h_bso.data(),
                                           static_cast<size_t>(bt.cnt) * sizeof(uint64_t),
                                           hipMemcpyHostToDevice, stream))) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
                SimilarityEvalOvfRowsBatchKernel<<<GridBlocksFor(bt.cnt), kBlockThreads, 0, stream>>>(
                    s0, s1, cut_data, cut_rows, sim_op, b_rows.As<uint64_t>() + bt.lo,
                    b_s0o.As<uint64_t>(), b_l0.As<uint32_t>() + bt.lo, b_s1o.As<uint64_t>(),
                    b_l1.As<uint32_t>() + bt.lo, b_bso.As<uint64_t>(), bt.cnt, b_sbuf.As<uint8_t>(),
                    b_bsbuf.As<uint64_t>(), b_data.ptr, b_valid.As<uint64_t>(), d_meta);
                if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                }
                ovf_guard.dirty = false;
            }
            ovf_guard.dirty = true;
            if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(uint32_t) * 2u,
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            ovf_guard.dirty = false;
        }
    }

    if ((h_meta[1] & kSimFlagInvalidInput) != 0u) {
        dst_out->has_nulls = 3u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((h_meta[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    dst_out->d_data = b_data.Release();
    if (h_meta[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    return TENZZA_STRING_OK;
}

} // namespace r8_similarity
} // namespace tenzza::string::ext
