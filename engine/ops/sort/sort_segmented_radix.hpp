// SPDX-License-Identifier: Apache-2.0
// Batched Segmented Radix Sort with Per-Segment LCP Skip for >12B shared-prefix
// VARCHAR tie-resolution in multi-key GPU sort (German, Flat, TransientDict, and
// Flex VNative including FSST). Portable across NVIDIA CUDA and AMD ROCm HIP.
#pragma once

#include "ops/sort/sort_internal.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "string/german_string.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tenzza::sort {
namespace seg_radix {

constexpr uint32_t kMaxSegRadixRounds = 12u;
constexpr uint32_t kLcpProbeMaxBytes = 256u;

inline uint32_t BitWidthU32Host(uint32_t x) {
    uint32_t bits = 0u;
    while (x > 0u) {
        x >>= 1u;
        ++bits;
    }
    return bits == 0u ? 1u : bits;
}

struct FsstByteStream {
    const uint8_t *ptr;
    const uint64_t *sym;
    const uint8_t *slen;
    uint32_t comp_len;
    uint32_t comp_pos;
    uint64_t word;
    uint32_t word_rem;

    __device__ __forceinline__ void InitAndSkip(const uint8_t *p, uint32_t clen,
                                                const uint64_t *s, const uint8_t *sl,
                                                uint32_t skip_bytes) {
        ptr = p;
        sym = s;
        slen = sl;
        comp_len = clen;
        comp_pos = 0u;
        word = 0ULL;
        word_rem = 0u;
        uint32_t pos = 0u;
        while (comp_pos < comp_len && pos < skip_bytes) {
            const uint8_t c = ptr[comp_pos];
            if (c == 255u) {
                if (comp_pos + 1u < comp_len) ++pos;
                comp_pos += 2u;
            } else {
                const uint32_t L = static_cast<uint32_t>(slen[c]);
                ++comp_pos;
                if (pos + L <= skip_bytes) {
                    pos += L;
                } else {
                    const uint32_t drop = skip_bytes - pos;
                    word = sym[c] >> (drop << 3u);
                    word_rem = L - drop;
                    pos = skip_bytes;
                }
            }
        }
    }

    __device__ __forceinline__ bool Next(uint8_t &out) {
        while (word_rem == 0u) {
            if (comp_pos >= comp_len) return false;
            const uint8_t c = ptr[comp_pos++];
            if (c == 255u) {
                if (comp_pos >= comp_len) return false;
                out = ptr[comp_pos++];
                return true;
            }
            word = sym[c];
            word_rem = static_cast<uint32_t>(slen[c]);
        }
        out = static_cast<uint8_t>(word & 0xFFULL);
        word >>= 8u;
        --word_rem;
        return true;
    }
};

struct SortStrSpan {
    const uint8_t *ptr;
    const uint64_t *sym;
    const uint8_t *slen;
    uint32_t len;
    uint8_t is_null;
    uint8_t is_fsst;
    uint8_t is_inline;
    uint8_t _pad;
    uint8_t inl[12];
};

__device__ __forceinline__ SortStrSpan ReadSortStrSpanDev(
    const SortKeyColDev &col, const tenzza::string::german::TenzzaGermanStr16 *gview,
    uint32_t slot, TopKKeyCursor *cur) {
    SortStrSpan out{};
    if (gview != nullptr) {
        const auto g = tenzza::string::german::LoadGermanStr16(gview, slot);
        if (tenzza::string::german::GermanStrIsNull(g)) {
            out.is_null = 1u;
            return out;
        }
        out.len = g.len;
        if (g.len <= tenzza::string::german::kGermanStrInlineMax) {
            out.is_inline = 1u;
            out.inl[0] = g.prefix[0];
            out.inl[1] = g.prefix[1];
            out.inl[2] = g.prefix[2];
            out.inl[3] = g.prefix[3];
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) out.inl[4u + k] = g.u.inl_tail[k];
            out.ptr = out.inl;
        } else {
            out.ptr = g.u.ptr;
        }
        return out;
    }
    const uint32_t row = ResolveSlotRow(col, slot);
    if (col.is_flex_str != 0u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = ReadFlexStrRowWithCursor(col.flex_str, row, cur, sym, slen);
        out.is_null = sp.is_null;
        out.is_fsst = sp.is_fsst;
        out.ptr = sp.ptr;
        out.len = sp.len;
        out.sym = sym;
        out.slen = slen;
        return out;
    }
    if (!RowValidCol(col, slot, row, cur)) {
        out.is_null = 1u;
        return out;
    }
    ResolveVarcharSpan(col, row, out.ptr, out.len);
    return out;
}

// Order-preserving 7-byte big-endian + length-tag (1..9) encoding for binary-collated VARCHAR.
// Mathematically exact even with embedded 0x00 bytes; tag == 9 iff remaining length >= 8.
__device__ __forceinline__ uint64_t EncodeSortVarcharSlice64Dev(
    const SortKeyColDev &col, const tenzza::string::german::TenzzaGermanStr16 *gview,
    uint32_t slot, uint32_t byte_off, bool descending, bool nulls_last, TopKKeyCursor *cur) {
    const SortStrSpan sp = ReadSortStrSpanDev(col, gview, slot, cur);
    if (sp.is_null != 0u) {
        return nulls_last ? 0xFFFFFFFFFFFFFFFFULL : 0x0000000000000000ULL;
    }
    uint64_t pref = 0ULL;
    uint32_t out_len = 0u;
    if (sp.is_fsst == 0u) {
        const uint32_t rem = (sp.len > byte_off) ? (sp.len - byte_off) : 0u;
        const uint32_t take = (rem < 7u) ? rem : 7u;
        const uint8_t *base = sp.is_inline ? sp.inl : sp.ptr;
        for (uint32_t j = 0u; j < take; ++j) {
            pref |= static_cast<uint64_t>(base[byte_off + j]) << (56u - (j << 3u));
        }
        out_len = (rem < 8u) ? rem : 8u;
    } else {
        FsstByteStream bs{};
        bs.InitAndSkip(sp.ptr, sp.len, sp.sym, sp.slen, byte_off);
        uint8_t ch = 0u;
        while (out_len < 8u && bs.Next(ch)) {
            if (out_len < 7u) {
                pref |= static_cast<uint64_t>(ch) << (56u - (out_len << 3u));
            }
            ++out_len;
        }
    }
    const uint64_t asc_code = pref | static_cast<uint64_t>(out_len + 1u);
    return descending ? ~asc_code : asc_code;
}

__device__ __forceinline__ bool HasSliceMoreBytesDev(uint64_t code, bool descending) {
    if (code == 0x0000000000000000ULL || code == 0xFFFFFFFFFFFFFFFFULL) return false;
    const uint64_t asc = descending ? ~code : code;
    return (asc & 0xFFULL) == 9ULL;
}

__device__ __forceinline__ uint32_t ComputeLcpBetweenSlotsDev(
    const SortKeyColDev &col, const tenzza::string::german::TenzzaGermanStr16 *gview,
    uint32_t slot_a, uint32_t slot_b, uint32_t off0, uint32_t max_probe, TopKKeyCursor *cur) {
    const SortStrSpan sa = ReadSortStrSpanDev(col, gview, slot_a, cur);
    const SortStrSpan sb = ReadSortStrSpanDev(col, gview, slot_b, cur);
    if (sa.is_null != 0u || sb.is_null != 0u) return off0;
    if (sa.is_fsst == 0u && sb.is_fsst == 0u) {
        const uint32_t min_len = (sa.len < sb.len) ? sa.len : sb.len;
        if (min_len <= off0) return off0;
        const uint32_t cap = off0 + max_probe;
        const uint32_t stop = (min_len < cap) ? min_len : cap;
        const uint8_t *pa = sa.is_inline ? sa.inl : sa.ptr;
        const uint8_t *pb = sb.is_inline ? sb.inl : sb.ptr;
        uint32_t p = off0;
        while (p + 8u <= stop) {
            uint64_t wa = 0ULL, wb = 0ULL;
            __builtin_memcpy(&wa, pa + p, 8u);
            __builtin_memcpy(&wb, pb + p, 8u);
            const uint64_t diff = wa ^ wb;
            if (diff != 0ULL) {
                const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(diff)) - 1);
                return p + (bit >> 3u);
            }
            p += 8u;
        }
        while (p < stop && pa[p] == pb[p]) ++p;
        return p;
    }
    FsstByteStream bsa{}, bsb{};
    const uint8_t *pa_raw = sa.is_inline ? sa.inl : sa.ptr;
    const uint8_t *pb_raw = sb.is_inline ? sb.inl : sb.ptr;
    if (sa.is_fsst != 0u) bsa.InitAndSkip(sa.ptr, sa.len, sa.sym, sa.slen, off0);
    if (sb.is_fsst != 0u) bsb.InitAndSkip(sb.ptr, sb.len, sb.sym, sb.slen, off0);
    uint32_t p = off0;
    const uint32_t stop = off0 + max_probe;
    while (p < stop) {
        uint8_t ca = 0u, cb = 0u;
        bool oka = false, okb = false;
        if (sa.is_fsst != 0u) {
            oka = bsa.Next(ca);
        } else if (p < sa.len) {
            ca = pa_raw[p];
            oka = true;
        }
        if (sb.is_fsst != 0u) {
            okb = bsb.Next(cb);
        } else if (p < sb.len) {
            cb = pb_raw[p];
            okb = true;
        }
        if (!oka || !okb || ca != cb) break;
        ++p;
    }
    return p;
}

__global__ void PackGiantRunsKernel(const uint32_t *d_cur, const uint32_t *d_run_gs,
                                    const uint32_t *d_run_offs, uint32_t num_runs, uint32_t total_m,
                                    uint32_t init_off, uint32_t *d_act_slots, uint32_t *d_act_pos,
                                    uint32_t *d_seg_id, uint32_t *d_seg_start,
                                    uint32_t *d_seg_off) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < total_m; i += stride) {
        uint32_t lo = 0u, hi = num_runs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (d_run_offs[mid] <= static_cast<uint32_t>(i)) lo = mid;
            else hi = mid;
        }
        const uint32_t pos = d_run_gs[lo] + (static_cast<uint32_t>(i) - d_run_offs[lo]);
        d_act_pos[i] = pos;
        d_act_slots[i] = d_cur[pos];
        d_seg_id[i] = lo;
    }
    for (uint64_t s = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         s < num_runs; s += stride) {
        d_seg_start[s] = d_run_offs[s];
        d_seg_off[s] = init_off;
    }
}

__global__ void InitSegLcpKernel(uint32_t *d_seg_lcp, uint32_t num_segs) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t s = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         s < num_segs; s += stride) {
        d_seg_lcp[s] = 0xFFFFFFFFu;
    }
}

__global__ void ProbeSegLcpKernel(SortKeyColDev vcol,
                                  const tenzza::string::german::TenzzaGermanStr16 *gview,
                                  const uint32_t *d_act_slots, const uint32_t *d_seg_id,
                                  const uint32_t *d_seg_start, const uint32_t *d_seg_off,
                                  uint32_t active_m, uint32_t *d_seg_lcp) {
    __shared__ uint32_t s_min[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    TopKKeyCursor cur{};
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < active_m;
         base += block_stride) {
        const uint32_t last_idx =
            (base + kBlockThreads <= active_m) ? static_cast<uint32_t>(base + kBlockThreads - 1ULL)
                                               : (active_m - 1u);
        const uint32_t seg_lo = d_seg_id[base];
        const uint32_t seg_hi = d_seg_id[last_idx];
        const uint64_t i = base + tid;
        if (seg_lo == seg_hi) {
            uint32_t local_lcp = 0xFFFFFFFFu;
            const uint32_t rep_idx = d_seg_start[seg_lo];
            const uint32_t off0 = d_seg_off[seg_lo];
            const uint32_t cur_best = d_seg_lcp[seg_lo];
            const uint32_t diff = (cur_best > off0) ? (cur_best - off0) : 0u;
            const uint32_t probe_cap =
                (cur_best == 0xFFFFFFFFu || diff > kLcpProbeMaxBytes) ? kLcpProbeMaxBytes : diff;
            if (probe_cap > 0u && i < active_m && static_cast<uint32_t>(i) != rep_idx) {
                local_lcp = ComputeLcpBetweenSlotsDev(
                    vcol, gview, d_act_slots[rep_idx], d_act_slots[i], off0, probe_cap, &cur);
            }
            s_min[tid] = local_lcp;
            __syncthreads();
            for (uint32_t step = kBlockThreads >> 1u; step > 0u; step >>= 1u) {
                if (tid < step) {
                    const uint32_t v = s_min[tid + step];
                    if (v < s_min[tid]) s_min[tid] = v;
                }
                __syncthreads();
            }
            if (tid == 0u && s_min[0] < d_seg_lcp[seg_lo]) {
                atomicMin(&d_seg_lcp[seg_lo], s_min[0]);
            }
            __syncthreads();
        } else if (i < active_m) {
            const uint32_t s = d_seg_id[i];
            const uint32_t rep_idx = d_seg_start[s];
            if (static_cast<uint32_t>(i) != rep_idx) {
                const uint32_t off0 = d_seg_off[s];
                const uint32_t cur_best = d_seg_lcp[s];
                const uint32_t diff = (cur_best > off0) ? (cur_best - off0) : 0u;
                const uint32_t probe_cap =
                    (cur_best == 0xFFFFFFFFu || diff > kLcpProbeMaxBytes) ? kLcpProbeMaxBytes
                                                                          : diff;
                if (probe_cap > 0u) {
                    const uint32_t lcp = ComputeLcpBetweenSlotsDev(
                        vcol, gview, d_act_slots[rep_idx], d_act_slots[i], off0, probe_cap, &cur);
                    if (lcp < d_seg_lcp[s]) atomicMin(&d_seg_lcp[s], lcp);
                }
            }
        }
    }
}

__global__ void ApplySegLcpKernel(const uint32_t *d_seg_lcp, uint32_t *d_seg_off,
                                  uint32_t num_segs) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t s = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         s < num_segs; s += stride) {
        const uint32_t lcp = d_seg_lcp[s];
        if (lcp != 0xFFFFFFFFu && lcp > d_seg_off[s]) {
            d_seg_off[s] = lcp;
        }
    }
}

__global__ void ExtractSliceKeysAndPermKernel(
    SortKeyColDev vcol, const tenzza::string::german::TenzzaGermanStr16 *gview,
    const uint32_t *d_act_slots, const uint32_t *d_seg_id, const uint32_t *d_seg_off,
    uint32_t active_m, uint64_t *d_keys_out, uint32_t *d_perm_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool desc = (vcol.descending != 0u);
    const bool nlast = (vcol.nulls_last != 0u);
    TopKKeyCursor cur{};
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < active_m; i += stride) {
        const uint32_t s = d_seg_id[i];
        d_keys_out[i] = EncodeSortVarcharSlice64Dev(vcol, gview, d_act_slots[i], d_seg_off[s],
                                                    desc, nlast, &cur);
        d_perm_out[i] = static_cast<uint32_t>(i);
    }
}

__global__ void ScatterSingleSegRoundKernel(const uint32_t *d_act_slots_in,
                                            const uint32_t *d_act_pos, const uint32_t *d_perm1,
                                            uint32_t active_m, uint32_t *d_act_slots_out,
                                            uint32_t *d_cur) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         j < active_m; j += stride) {
        const uint32_t sl = d_act_slots_in[d_perm1[j]];
        d_act_slots_out[j] = sl;
        d_cur[d_act_pos[j]] = sl;
    }
}

__global__ void GatherSegForPass2Kernel(const uint32_t *d_seg_id, const uint32_t *d_perm1,
                                        uint32_t active_m, uint32_t *d_seg_p2, uint32_t *d_idx) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         j < active_m; j += stride) {
        d_seg_p2[j] = d_seg_id[d_perm1[j]];
        d_idx[j] = static_cast<uint32_t>(j);
    }
}

__global__ void ScatterMultiSegRoundKernel(
    const uint32_t *d_act_slots_in, const uint32_t *d_act_pos, const uint32_t *d_perm1,
    const uint32_t *d_idx2, const uint64_t *d_keys_sorted, const uint32_t *d_seg_sorted,
    uint32_t active_m, uint32_t *d_act_slots_out, uint64_t *d_keys_final, uint32_t *d_seg_id_out,
    uint32_t *d_cur) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         j < active_m; j += stride) {
        const uint32_t p2 = d_idx2[j];
        const uint32_t sl = d_act_slots_in[d_perm1[p2]];
        d_act_slots_out[j] = sl;
        d_cur[d_act_pos[j]] = sl;
        d_keys_final[j] = d_keys_sorted[p2];
        d_seg_id_out[j] = d_seg_sorted[j];
    }
}

__global__ void MarkTiedPackKernel(const uint64_t *d_keys_final, const uint32_t *d_seg_id,
                                   uint32_t active_m, uint8_t descending, uint64_t *d_pack) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool desc = (descending != 0u);
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         j < active_m; j += stride) {
        const uint64_t k = d_keys_final[j];
        const bool more = HasSliceMoreBytesDev(k, desc);
        const uint32_t s = d_seg_id[j];
        const bool ep = more && (j > 0ULL) && (d_seg_id[j - 1ULL] == s) &&
                        (d_keys_final[j - 1ULL] == k);
        const bool en = more && (j + 1ULL < active_m) && (d_seg_id[j + 1ULL] == s) &&
                        (d_keys_final[j + 1ULL] == k);
        const uint64_t keep = (ep || en) ? 1ULL : 0ULL;
        const uint64_t head = (!ep && en) ? 1ULL : 0ULL;
        d_pack[j] = (head << 32u) | keep;
    }
}

__global__ void CompactTiedRoundKernel(
    const uint64_t *d_pack_sum, const uint32_t *d_act_slots_in, const uint32_t *d_act_pos_in,
    const uint32_t *d_seg_id_in, const uint32_t *d_seg_off_in, uint32_t active_m,
    uint32_t *d_act_slots_out, uint32_t *d_act_pos_out, uint32_t *d_seg_id_out,
    uint32_t *d_seg_start_out, uint32_t *d_seg_off_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         j < active_m; j += stride) {
        const uint64_t cur_p = d_pack_sum[j];
        const uint64_t prev_p = (j > 0ULL) ? d_pack_sum[j - 1ULL] : 0ULL;
        const uint32_t keep = static_cast<uint32_t>((cur_p - prev_p) & 0xFFFFFFFFULL);
        if (keep == 0u) continue;
        const uint32_t head = static_cast<uint32_t>((cur_p >> 32u) - (prev_p >> 32u));
        const uint32_t dst = static_cast<uint32_t>(cur_p & 0xFFFFFFFFULL) - 1u;
        const uint32_t nseg = static_cast<uint32_t>(cur_p >> 32u) - 1u;
        d_act_slots_out[dst] = d_act_slots_in[j];
        d_act_pos_out[dst] = d_act_pos_in[j];
        d_seg_id_out[dst] = nseg;
        if (head != 0u) {
            d_seg_start_out[nseg] = dst;
            d_seg_off_out[nseg] = d_seg_off_in[d_seg_id_in[j]] + 7u;
        }
    }
}

__global__ void ExtractResidualRangesKernel(const uint32_t *d_seg_start, const uint32_t *d_act_pos,
                                            uint32_t num_segs, uint32_t active_m,
                                            uint32_t *d_res_gs, uint32_t *d_res_len) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t s = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         s < num_segs; s += stride) {
        const uint32_t s0 = d_seg_start[s];
        const uint32_t s1 = (s + 1ULL < num_segs) ? d_seg_start[s + 1ULL] : active_m;
        d_res_gs[s] = d_act_pos[s0];
        d_res_len[s] = s1 - s0;
    }
}

template <typename CompareOp, typename EnsureTmpFn>
inline int32_t ResolveGiantRunsBatchedRadix(
    uint32_t *d_cur, uint32_t *d_nxt, uint64_t *d_rad_in, uint64_t *d_rad_out,
    const std::vector<uint32_t> &h_gs, const std::vector<uint32_t> &h_ge,
    const SortKeyColDev &vcol, const tenzza::string::german::TenzzaGermanStr16 *gview,
    uint32_t init_byte_off, uint64_t sort_n, int32_t device_id, CompareOp cmp,
    EnsureTmpFn &&ensure_tmp, hipStream_t stream) {
    std::vector<uint32_t> run_gs;
    std::vector<uint32_t> run_offs;
    run_gs.reserve(h_gs.size());
    run_offs.reserve(h_gs.size() + 1u);
    uint64_t total_m64 = 0ULL;
    for (size_t i = 0u; i < h_gs.size(); ++i) {
        if (h_ge[i] <= h_gs[i]) continue;
        const uint32_t len = h_ge[i] - h_gs[i];
        if (len <= 1u) continue;
        run_offs.push_back(static_cast<uint32_t>(total_m64));
        run_gs.push_back(h_gs[i]);
        total_m64 += static_cast<uint64_t>(len);
    }
    if (total_m64 == 0ULL || run_gs.empty()) return TENZZA_SORT_OK;
    if (total_m64 > sort_n) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    run_offs.push_back(static_cast<uint32_t>(total_m64));

    const uint32_t total_m = static_cast<uint32_t>(total_m64);
    const uint32_t init_s = static_cast<uint32_t>(run_gs.size());
    const uint32_t seg_cap = std::max<uint32_t>(init_s, (total_m / 2u) + 2u);

    auto run_merge_fallback = [&](const std::vector<uint32_t> &f_gs,
                                  const std::vector<uint32_t> &f_len) -> int32_t {
        for (size_t i = 0u; i < f_gs.size(); ++i) {
            if (f_len[i] <= 1u) continue;
            size_t need_m = 0u, use_cap = 0u;
            void *use_tmp = nullptr;
            if (HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, need_m, d_cur + f_gs[i],
                                                              d_nxt + f_gs[i], f_len[i], cmp,
                                                              stream))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
            if (!ensure_tmp(need_m, use_tmp, use_cap)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
            size_t exec_m = use_cap;
            if (HipFail(tenzza::runtime::prim::MergeSortPairs(use_tmp, exec_m, d_cur + f_gs[i],
                                                              d_nxt + f_gs[i], f_len[i], cmp,
                                                              stream))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
        }
        return TENZZA_SORT_OK;
    };

    // Query primitive temporary sizes upfront.
    size_t t_r64 = 0u, t_r32 = 0u, t_scan = 0u;
    int ks_d = 0, vs_d = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            nullptr, t_r64, static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), ks_d, vs_d,
            total_m, false, 0u, 64u, stream)) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            nullptr, t_r32, static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), ks_d, vs_d,
            total_m, false, 0u, 32u, stream)) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(
            nullptr, t_scan, static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            total_m, stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    const size_t prim_need = std::max({t_r64, t_r32, t_scan, kScratchAlign});

    // Compute single StreamScopedDeviceBuf layout (d_rad_in / d_rad_out reused for uint64 keys).
    size_t aux_bytes = 0u;
    auto add_arr = [&](size_t cnt, size_t elem) -> bool {
        size_t raw = 0u;
        if (MulOverflow(cnt, elem, &raw)) return false;
        const size_t al = AlignUp(raw == 0u ? kScratchAlign : raw);
        return !AddOverflow(aux_bytes, al, &aux_bytes);
    };
    if (!add_arr(total_m, sizeof(uint32_t)) || // act_slots_0
        !add_arr(total_m, sizeof(uint32_t)) || // act_slots_1
        !add_arr(total_m, sizeof(uint32_t)) || // act_pos_0
        !add_arr(total_m, sizeof(uint32_t)) || // act_pos_1
        !add_arr(total_m, sizeof(uint32_t)) || // seg_id_0
        !add_arr(total_m, sizeof(uint32_t)) || // seg_id_1
        !add_arr(total_m, sizeof(uint32_t)) || // perm_0
        !add_arr(total_m, sizeof(uint32_t)) || // perm_1
        !add_arr(total_m, sizeof(uint32_t)) || // idx_0
        !add_arr(total_m, sizeof(uint32_t)) || // idx_1
        !add_arr(total_m, sizeof(uint32_t)) || // seg_p2_0
        !add_arr(total_m, sizeof(uint32_t)) || // seg_p2_1
        !add_arr(total_m, sizeof(uint64_t)) || // pack_sum
        !add_arr(seg_cap, sizeof(uint32_t)) || // seg_start_0
        !add_arr(seg_cap, sizeof(uint32_t)) || // seg_start_1
        !add_arr(seg_cap, sizeof(uint32_t)) || // seg_off_0
        !add_arr(seg_cap, sizeof(uint32_t)) || // seg_off_1
        !add_arr(seg_cap, sizeof(uint32_t)) || // seg_lcp
        !add_arr(init_s + 1u, sizeof(uint32_t)) || // run_offs
        !add_arr(init_s, sizeof(uint32_t))) {      // run_gs
        std::vector<uint32_t> flens(run_gs.size());
        for (size_t i = 0u; i < run_gs.size(); ++i) flens[i] = run_offs[i + 1u] - run_offs[i];
        return run_merge_fallback(run_gs, flens);
    }

    uint64_t total_vram = 0ULL;
    const uint64_t eff_free =
        tenzza::runtime::QueryEffectiveFreeVramBytes(device_id, nullptr, &total_vram);
    if (eff_free == 0ULL || aux_bytes + prim_need > eff_free / 2ULL) {
        std::vector<uint32_t> flens(run_gs.size());
        for (size_t i = 0u; i < run_gs.size(); ++i) flens[i] = run_offs[i + 1u] - run_offs[i];
        return run_merge_fallback(run_gs, flens);
    }

    void *prim_tmp = nullptr;
    size_t prim_cap = 0u;
    if (!ensure_tmp(prim_need, prim_tmp, prim_cap)) {
        std::vector<uint32_t> flens(run_gs.size());
        for (size_t i = 0u; i < run_gs.size(); ++i) flens[i] = run_offs[i + 1u] - run_offs[i];
        return run_merge_fallback(run_gs, flens);
    }

    tenzza::runtime::StreamScopedDeviceBuf aux_buf(device_id, stream);
    if (!aux_buf.Alloc(aux_bytes, device_id, stream)) {
        std::vector<uint32_t> flens(run_gs.size());
        for (size_t i = 0u; i < run_gs.size(); ++i) flens[i] = run_offs[i + 1u] - run_offs[i];
        return run_merge_fallback(run_gs, flens);
    }

    BumpAlloc ba(aux_buf.As<uint8_t>(), aux_bytes);
    uint32_t *act_slots[2] = {ba.Alloc<uint32_t>(total_m), ba.Alloc<uint32_t>(total_m)};
    uint32_t *act_pos[2]   = {ba.Alloc<uint32_t>(total_m), ba.Alloc<uint32_t>(total_m)};
    uint32_t *seg_id[2]    = {ba.Alloc<uint32_t>(total_m), ba.Alloc<uint32_t>(total_m)};
    uint32_t *d_perm_0     = ba.Alloc<uint32_t>(total_m);
    uint32_t *d_perm_1     = ba.Alloc<uint32_t>(total_m);
    uint32_t *d_idx_0      = ba.Alloc<uint32_t>(total_m);
    uint32_t *d_idx_1      = ba.Alloc<uint32_t>(total_m);
    uint32_t *d_seg_p2_0   = ba.Alloc<uint32_t>(total_m);
    uint32_t *d_seg_p2_1   = ba.Alloc<uint32_t>(total_m);
    uint64_t *d_pack       = ba.Alloc<uint64_t>(total_m);
    uint32_t *seg_start[2] = {ba.Alloc<uint32_t>(seg_cap), ba.Alloc<uint32_t>(seg_cap)};
    uint32_t *seg_off[2]   = {ba.Alloc<uint32_t>(seg_cap), ba.Alloc<uint32_t>(seg_cap)};
    uint32_t *d_seg_lcp    = ba.Alloc<uint32_t>(seg_cap);
    uint32_t *d_run_offs   = ba.Alloc<uint32_t>(init_s + 1u);
    uint32_t *d_run_gs     = ba.Alloc<uint32_t>(init_s);
    if (!act_slots[0] || !act_slots[1] || !act_pos[0] || !act_pos[1] || !seg_id[0] || !seg_id[1] ||
        !d_perm_0 || !d_perm_1 || !d_idx_0 || !d_idx_1 || !d_seg_p2_0 || !d_seg_p2_1 || !d_pack ||
        !seg_start[0] || !seg_start[1] || !seg_off[0] || !seg_off[1] || !d_seg_lcp ||
        !d_run_offs || !d_run_gs) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemcpyAsync(d_run_offs, run_offs.data(), (init_s + 1u) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_run_gs, run_gs.data(), init_s * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }

    int sel = 0;
    PackGiantRunsKernel<<<GridBlocksFor(total_m), kBlockThreads, 0, stream>>>(
        d_cur, d_run_gs, d_run_offs, init_s, total_m, init_byte_off,
        act_slots[0], act_pos[0], seg_id[0], seg_start[0], seg_off[0]);
    if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

    uint32_t active_m = total_m;
    uint32_t active_s = init_s;

    for (uint32_t round = 0u; round < kMaxSegRadixRounds && active_m > 0u; ++round) {
        const uint32_t grid_m = GridBlocksFor(active_m);
        const uint32_t grid_s = GridBlocksFor(active_s);

        // Step A: Per-segment LCP skip (skips up to 256B shared prefix in one coalesced pass).
        InitSegLcpKernel<<<grid_s, kBlockThreads, 0, stream>>>(d_seg_lcp, active_s);
        ProbeSegLcpKernel<<<grid_m, kBlockThreads, 0, stream>>>(
            vcol, gview, act_slots[sel], seg_id[sel], seg_start[sel], seg_off[sel], active_m,
            d_seg_lcp);
        ApplySegLcpKernel<<<grid_s, kBlockThreads, 0, stream>>>(d_seg_lcp, seg_off[sel], active_s);
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        // Step B: Extract 64-bit order-preserving 7B+len_tag keys & sort stably.
        ExtractSliceKeysAndPermKernel<<<grid_m, kBlockThreads, 0, stream>>>(
            vcol, gview, act_slots[sel], seg_id[sel], seg_off[sel], active_m, d_rad_in, d_perm_0);
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        int ksel = 0, vsel = 0;
        size_t exec_t = prim_cap;
        if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
                prim_tmp, exec_t, d_rad_in, d_rad_out, d_perm_0, d_perm_1, ksel, vsel,
                static_cast<size_t>(active_m), false, 0u, 64u, stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        uint64_t *d_keys_sorted = ksel ? d_rad_out : d_rad_in;
        uint64_t *d_keys_other  = ksel ? d_rad_in : d_rad_out;
        const uint32_t *d_perm1 = vsel ? d_perm_1 : d_perm_0;

        // Step C: Restore segment boundaries (only when active_s > 1) and scatter to d_cur.
        uint32_t *d_slots_sorted = act_slots[sel ^ 1];
        uint64_t *d_keys_final = d_keys_sorted;
        if (active_s == 1u) {
            ScatterSingleSegRoundKernel<<<grid_m, kBlockThreads, 0, stream>>>(
                act_slots[sel], act_pos[sel], d_perm1, active_m, d_slots_sorted, d_cur);
        } else {
            GatherSegForPass2Kernel<<<grid_m, kBlockThreads, 0, stream>>>(
                seg_id[sel], d_perm1, active_m, d_seg_p2_0, d_idx_0);
            if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            const uint32_t sbits = BitWidthU32Host(active_s - 1u);
            int sksel = 0, sdsel = 0;
            exec_t = prim_cap;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
                    prim_tmp, exec_t, d_seg_p2_0, d_seg_p2_1, d_idx_0, d_idx_1, sksel, sdsel,
                    static_cast<size_t>(active_m), false, 0u, sbits, stream))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
            const uint32_t *d_seg_sorted = sksel ? d_seg_p2_1 : d_seg_p2_0;
            const uint32_t *d_idx2       = sdsel ? d_idx_1 : d_idx_0;
            d_keys_final = d_keys_other;
            ScatterMultiSegRoundKernel<<<grid_m, kBlockThreads, 0, stream>>>(
                act_slots[sel], act_pos[sel], d_perm1, d_idx2, d_keys_sorted, d_seg_sorted,
                active_m, d_slots_sorted, d_keys_final, seg_id[sel], d_cur);
        }
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        // Step D: Mark still-tied elements (rem >= 8 AND equal neighbor in same segment) & compact.
        MarkTiedPackKernel<<<grid_m, kBlockThreads, 0, stream>>>(
            d_keys_final, seg_id[sel], active_m, vcol.descending, d_pack);
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        exec_t = prim_cap;
        if (HipFail(tenzza::runtime::prim::InclusiveSum(
                prim_tmp, exec_t, d_pack, d_pack, static_cast<size_t>(active_m), stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        uint64_t last_pack = 0ULL;
        if (HipFail(hipMemcpyAsync(&last_pack, d_pack + (active_m - 1u), sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        const uint32_t next_m = static_cast<uint32_t>(last_pack & 0xFFFFFFFFULL);
        const uint32_t next_s = static_cast<uint32_t>(last_pack >> 32u);
        if (next_m == 0u || next_s == 0u) {
            active_m = 0u;
            active_s = 0u;
            break;
        }

        // Compact still-tied rows into the opposite buffer (act_slots[sel] receives compacted output
        // from d_slots_sorted == act_slots[sel ^ 1], while pos/seg/start/off toggle to sel ^ 1).
        CompactTiedRoundKernel<<<grid_m, kBlockThreads, 0, stream>>>(
            d_pack, d_slots_sorted, act_pos[sel], seg_id[sel], seg_off[sel], active_m,
            act_slots[sel], act_pos[sel ^ 1], seg_id[sel ^ 1], seg_start[sel ^ 1],
            seg_off[sel ^ 1]);
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        std::swap(act_slots[0], act_slots[1]);
        sel ^= 1;
        active_m = next_m;
        active_s = next_s;
    }

    // Step E: Clean MergeSortPairs fallback only for any residual massive-string ties.
    if (active_m > 0u && active_s > 0u) {
        ExtractResidualRangesKernel<<<GridBlocksFor(active_s), kBlockThreads, 0, stream>>>(
            seg_start[sel], act_pos[sel], active_s, active_m, d_seg_lcp, seg_off[sel]);
        std::vector<uint32_t> h_res_gs(active_s), h_res_len(active_s);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_res_gs.data(), d_seg_lcp, active_s * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(h_res_len.data(), seg_off[sel], active_s * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        return run_merge_fallback(h_res_gs, h_res_len);
    }
    return TENZZA_SORT_OK;
}

// ---------------------------------------------------------------------------
// Non-German (Flat / Flex / FSST) 3-Tier Tie Resolver using Batched Segmented Radix
// ---------------------------------------------------------------------------

template <typename CompareOp>
__device__ __forceinline__ bool SameFlexPrefixRun(const SortKeyColDev *keys,
                                                  const CompareOp &cmp, uint32_t lk,
                                                  uint32_t slot_a, uint32_t slot_b,
                                                  uint8_t check_prefix12) {
    const SortKeyColDev &vcol = keys[lk];
    const uint32_t ra = ResolveSlotRow(vcol, slot_a), rb = ResolveSlotRow(vcol, slot_b);
    if (!RowValidCol(vcol, slot_a, ra) || !RowValidCol(vcol, slot_b, rb)) return false;
    const uint64_t pa = vcol.radix257_keys[slot_a] & kRadix257Mask57;
    const uint64_t pb = vcol.radix257_keys[slot_b] & kRadix257Mask57;
    if (pa != pb || (pa % kRadix257Base) == 0ULL) return false;
    if (check_prefix12 != 0u) {
        const uint8_t *ba = nullptr, *bb = nullptr;
        uint32_t la = 0u, lb = 0u;
        if (vcol.is_flex_str != 0u) {
            const uint64_t *sym_a = nullptr, *sym_b = nullptr;
            const uint8_t *slen_a = nullptr, *slen_b = nullptr;
            const auto sa = tenzza::storage::internal::ReadFlexStrRowDev(vcol.flex_str, ra, sym_a, slen_a);
            const auto sb = tenzza::storage::internal::ReadFlexStrRowDev(vcol.flex_str, rb, sym_b, slen_b);
            if (!sa.is_fsst && !sb.is_fsst) {
                if (sa.len < 12u || sb.len < 12u) return false;
                for (uint32_t i = kRadix257Bytes; i < 12u; ++i) {
                    if (sa.ptr[i] != sb.ptr[i]) return false;
                }
            }
        } else {
            ResolveVarcharSpan(vcol, ra, ba, la);
            ResolveVarcharSpan(vcol, rb, bb, lb);
            if (la < 12u || lb < 12u) return false;
            for (uint32_t i = kRadix257Bytes; i < 12u; ++i) {
                if (ba[i] != bb[i]) return false;
            }
        }
    }
    for (uint32_t k = 0u; k < lk; ++k) {
        const SortKeyColDev &col = keys[k];
        const uint32_t r0 = ResolveSlotRow(col, slot_a), r1 = ResolveSlotRow(col, slot_b);
        const bool va = RowValidCol(col, slot_a, r0), vb = RowValidCol(col, slot_b, r1);
        if (va != vb || (va && cmp.CompareKeyValue(col, slot_a, slot_b, r0, r1) != 0)) return false;
    }
    return true;
}

template <typename CompareOp>
__global__ void ResolveFlexSmallRunsKernel(
    const uint32_t *d_in, uint32_t *d_out, uint64_t sort_n, uint64_t slice_begin, uint64_t slice_end,
    const SortKeyColDev *d_keys, uint32_t lk, uint8_t check_prefix12, CompareOp cmp,
    uint32_t *d_large_s, uint32_t *d_large_e, uint32_t *d_s_cnt, uint32_t *d_e_cnt,
    uint32_t max_large) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t *r257 = d_keys[lk].radix257_keys;
    const uint64_t need_flag = (check_prefix12 != 0u) ? kFlexGt12Flag : kFlexLongFlag;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < sort_n;
         i += stride) {
        const uint32_t cur_s = d_in[i];
        const bool sp = (i > 0ULL) && SameFlexPrefixRun(d_keys, cmp, lk, d_in[i - 1ULL], cur_s, check_prefix12);
        const bool sn = (i + 1ULL < sort_n) && SameFlexPrefixRun(d_keys, cmp, lk, cur_s, d_in[i + 1ULL], check_prefix12);
        if (!sp && sn) {
            uint32_t buf[kSmallRunMaxLen];
            buf[0] = cur_s;
            bool any_long = (r257[cur_s] & need_flag) != 0ULL;
            uint32_t len = 1u;
            while (len <= kSmallRunMaxLen && i + len < sort_n) {
                const uint32_t nxt = d_in[i + len];
                if (!SameFlexPrefixRun(d_keys, cmp, lk, cur_s, nxt, check_prefix12)) break;
                if (len < kSmallRunMaxLen) {
                    buf[len] = nxt;
                    if ((r257[nxt] & need_flag) != 0ULL) any_long = true;
                }
                ++len;
            }
            if (len <= kSmallRunMaxLen) {
                if (any_long && i + len > slice_begin && i < slice_end) {
                    for (uint32_t a = 1u; a < len; ++a) {
                        const uint32_t ks = buf[a];
                        uint32_t b = a;
                        while (b > 0u && cmp(ks, buf[b - 1u])) { buf[b] = buf[b - 1u]; --b; }
                        buf[b] = ks;
                    }
                    for (uint32_t a = 0u; a < len; ++a) d_out[i + a] = buf[a];
                }
            } else {
                const uint32_t pos = atomicAdd(d_s_cnt, 1u);
                if (pos < max_large) d_large_s[pos] = static_cast<uint32_t>(i);
            }
        }
        if (sp && !sn) {
            uint32_t back = 1u;
            while (back <= kSmallRunMaxLen && i >= back &&
                   SameFlexPrefixRun(d_keys, cmp, lk, d_in[i - back], cur_s, check_prefix12)) {
                ++back;
            }
            if (back > kSmallRunMaxLen) {
                const uint32_t pos = atomicAdd(d_e_cnt, 1u);
                if (pos < max_large) d_large_e[pos] = static_cast<uint32_t>(i + 1ULL);
            }
        }
    }
}

template <typename CompareOp>
__global__ void SortFlexMediumRunsBitonicKernel(
    uint32_t *d_slots, const uint32_t *d_starts, const uint32_t *d_ends, uint32_t num_runs,
    uint64_t slice_begin, uint64_t slice_end, const uint64_t *r257_lk, uint64_t need_flag,
    CompareOp cmp, uint32_t *d_giant_s, uint32_t *d_giant_e, uint32_t *d_giant_cnt,
    uint32_t max_giants) {
    __shared__ uint32_t s_slots[kMedRunMaxLen];
    __shared__ uint32_t s_any_long;
    const uint32_t tid = threadIdx.x;
    for (uint32_t r = blockIdx.x; r < num_runs; r += gridDim.x) {
        const uint32_t s = d_starts[r], e = d_ends[r];
        if (e <= s || e <= slice_begin || s >= slice_end) continue;
        const uint32_t len = e - s;
        if (len > kMedRunMaxLen) {
            if (tid == 0u) {
                const uint32_t pos = atomicAdd(d_giant_cnt, 1u);
                if (pos < max_giants) { d_giant_s[pos] = s; d_giant_e[pos] = e; }
            }
            continue;
        }
        uint32_t P = 64u;
        while (P < len) P <<= 1u;
        if (tid == 0u) s_any_long = 0u;
        __syncthreads();
        uint32_t l_long = 0u;
        for (uint32_t i = tid; i < P; i += kBlockThreads) {
            if (i < len) {
                const uint32_t sl = d_slots[s + i];
                s_slots[i] = sl;
                if ((r257_lk[sl] & need_flag) != 0ULL) l_long = 1u;
            } else {
                s_slots[i] = 0xFFFFFFFFu;
            }
        }
        if (l_long != 0u) atomicOr(&s_any_long, 1u);
        __syncthreads();
        if (s_any_long == 0u) continue;
        for (uint32_t k = 2u; k <= P; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint32_t i = tid; i < P; i += kBlockThreads) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const uint32_t a = s_slots[i], b = s_slots[ixj];
                        auto less_s = [&](uint32_t x, uint32_t y) -> bool {
                            if (x == 0xFFFFFFFFu) return false;
                            if (y == 0xFFFFFFFFu) return true;
                            return cmp(x, y);
                        };
                        if (((i & k) == 0u) ? less_s(b, a) : less_s(a, b)) {
                            s_slots[i] = b;
                            s_slots[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (uint32_t i = tid; i < len; i += kBlockThreads) d_slots[s + i] = s_slots[i];
        __syncthreads();
    }
}

inline int32_t ResolveFlexLongVarcharBatchedFullSort(
    uint32_t *&d_cur, uint32_t *&d_nxt, uint64_t *d_rad_in, uint64_t *d_rad_out, void *d_temp,
    size_t temp_alloc, uint32_t *d_aux_flags, uint8_t *h_meta, const SortKeyColDev *keys_host,
    SortKeyColDev *d_keys_desc, uint32_t num_keys, const uint32_t *h_has_long_per_key,
    uint64_t sort_n, uint64_t slice_begin, uint64_t slice_end, int32_t device_id,
    MultiKeyRowCompare cmp, hipStream_t stream, const uint32_t *h_suffix12_done) {
    const size_t keys_bytes = num_keys * sizeof(SortKeyColDev);
    std::memcpy(h_meta, keys_host, keys_bytes);
    if (HipFail(hipMemcpyAsync(d_keys_desc, h_meta, keys_bytes, hipMemcpyHostToDevice, stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    const uint32_t max_large = static_cast<uint32_t>(sort_n / (kSmallRunMaxLen + 1u) + 2u);
    const uint32_t max_giants = static_cast<uint32_t>(sort_n / (kMedRunMaxLen + 1u) + 2u);
    uint32_t *d_large_s = reinterpret_cast<uint32_t *>(d_rad_in);
    uint32_t *d_large_e = d_large_s + max_large;
    uint32_t *d_sorted_s = reinterpret_cast<uint32_t *>(d_rad_out);
    uint32_t *d_sorted_e = d_sorted_s + max_large;
    uint32_t *d_giant_s = d_large_s;
    uint32_t *d_giant_e = d_large_s + max_giants;
    auto *h_cnts = reinterpret_cast<uint32_t *>(h_meta + AlignUp(keys_bytes, 64u));
    const uint32_t grid = GridBlocksFor(sort_n);

    ScopedSortDevBufs giant_bufs;
    void *d_giant_temp = nullptr;
    size_t giant_temp_cap = 0u;
    auto ensure_tmp = [&](size_t need, void *&ptr_out, size_t &cap_out) -> bool {
        if (need <= temp_alloc) { ptr_out = d_temp; cap_out = temp_alloc; return true; }
        if (need > giant_temp_cap) {
            d_giant_temp = giant_bufs.AllocBytes(AlignUp(need));
            if (!d_giant_temp) return false;
            giant_temp_cap = AlignUp(need);
        }
        ptr_out = d_giant_temp; cap_out = giant_temp_cap;
        return true;
    };
    auto d2h_sync = [&](void *dst, const void *src, size_t bytes) -> bool {
        return !HipFail(hipGetLastError()) &&
               !HipFail(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream)) &&
               !HipFail(hipStreamSynchronize(stream));
    };

    for (uint32_t lk = 0u; lk < num_keys; ++lk) {
        if (h_has_long_per_key[lk] == 0u) continue;
        const uint8_t p12 = (h_suffix12_done != nullptr && h_suffix12_done[lk] != 0u) ? 1u : 0u;
        const uint64_t need_flag = (p12 != 0u) ? kFlexGt12Flag : kFlexLongFlag;
        if (HipFail(hipMemcpyAsync(d_nxt, d_cur, static_cast<size_t>(sort_n) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_aux_flags, 0, sizeof(uint32_t) * 4u, stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        ResolveFlexSmallRunsKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_cur, d_nxt, sort_n, slice_begin, slice_end, d_keys_desc, lk, p12, cmp, d_large_s,
            d_large_e, d_aux_flags + 0, d_aux_flags + 1, max_large);
        if (!d2h_sync(h_cnts, d_aux_flags, sizeof(uint32_t) * 2u)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        std::swap(d_cur, d_nxt);
        const uint32_t n_large = h_cnts[0];
        if (n_large == 0u) continue;
        if (n_large != h_cnts[1] || n_large > max_large) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        size_t need_rk = 0u, rk_cap = 0u;
        void *rk_tmp = nullptr;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(nullptr, need_rk, d_large_s, d_sorted_s,
                                                         n_large, false, stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        if (!ensure_tmp(need_rk, rk_tmp, rk_cap)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
        size_t es = rk_cap, ee = rk_cap;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(rk_tmp, es, d_large_s, d_sorted_s, n_large,
                                                         false, stream)) ||
            HipFail(tenzza::runtime::prim::RadixSortKeys(rk_tmp, ee, d_large_e, d_sorted_e, n_large,
                                                         false, stream)) ||
            HipFail(hipMemsetAsync(d_aux_flags + 2, 0, sizeof(uint32_t), stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }

        SortFlexMediumRunsBitonicKernel<<<std::min<uint32_t>(n_large, 4096u), kBlockThreads, 0, stream>>>(
            d_cur, d_sorted_s, d_sorted_e, n_large, slice_begin, slice_end,
            keys_host[lk].radix257_keys, need_flag, cmp, d_giant_s, d_giant_e, d_aux_flags + 2,
            max_giants);
        if (!d2h_sync(h_cnts, d_aux_flags + 2, sizeof(uint32_t))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        const uint32_t n_giants = h_cnts[0];
        if (n_giants == 0u) continue;
        if (n_giants > max_giants) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        std::vector<uint32_t> h_gs(n_giants), h_ge(n_giants);
        const size_t g_bytes = static_cast<size_t>(n_giants) * sizeof(uint32_t);
        if (HipFail(hipMemcpyAsync(h_gs.data(), d_giant_s, g_bytes, hipMemcpyDeviceToHost, stream)) ||
            !d2h_sync(h_ge.data(), d_giant_e, g_bytes)) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }

        const uint32_t init_off = (p12 != 0u) ? tenzza::string::german::kGermanStrInlineMax
                                              : kRadix257Bytes;
        const int32_t grc = ResolveGiantRunsBatchedRadix(
            d_cur, d_nxt, d_rad_in, d_rad_out, h_gs, h_ge, keys_host[lk], nullptr, init_off,
            sort_n, device_id, cmp, ensure_tmp, stream);
        if (grc != TENZZA_SORT_OK) return grc;
    }
    return TENZZA_SORT_OK;
}

} // namespace seg_radix
} // namespace tenzza::sort
