// SPDX-License-Identifier: Apache-2.0
// Universal hardware-adaptive L2-partitioned GPU COUNT(DISTINCT) engine:
//   - Tier-0b: Filtered (G == 1) & Small-G (2 <= G <= 64) LocalDict active-entry dedup
//   - Single-scatter P-way L2-resident batched hash-distinct for arbitrary G >= 1 & all types:
//       Mode 0: Packed 64-bit (G == 1 fixed64/dict/vlen, G > 1 packed (gid<<32 | val32/dict/vlen))
//       Mode 1: G > 1 64-bit fixed (I64/U64/F64) via wait-free acquire/release hash sets
//       Mode 2: I128 (G == 1 and G > 1) via wait-free acquire/release hash sets
//       Mode 3: General VARCHAR (flat/FSST/VNative) via exact 128-bit fingerprint + byte verify
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).
#pragma once

#include "kernels/grouped_agg/grouped_agg_internal.hpp"

namespace tqex_gagg {
namespace {

constexpr uint32_t kFastDistMinParts = 16u;
constexpr uint32_t kFastDistMaxParts = 512u;
constexpr uint32_t kFastDistMaxHistBlocks = 1024u;
constexpr uint32_t kLocalDictNonLdFlag = 0x80000000u;

inline bool FastDistSyncStream(hipStream_t stream) {
    return !HipFail(hipStreamSynchronize(stream));
}

// ---------------------------------------------------------------------------
// Exact Encoding-Invariant 128-bit Streaming VARCHAR Fingerprint
// ---------------------------------------------------------------------------

struct StreamHash128 {
    uint64_t s0 = 0x243F6A8885A308D3ULL;
    uint64_t s1 = 0x9E3779B97F4A7C15ULL;
    uint64_t pending = 0ULL;
    uint32_t pbytes = 0u;
    uint32_t total_len = 0u;

    __device__ inline void MixWord(uint64_t w) {
        s0 = SplitMix64(s0 ^ w);
        s1 = SplitMix64(s1 ^ (w * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL));
    }

    __device__ inline void PushByte(uint8_t b) {
        pending |= static_cast<uint64_t>(b) << (pbytes * 8u);
        ++pbytes;
        ++total_len;
        if (pbytes == 8u) {
            MixWord(pending);
            pending = 0ULL;
            pbytes = 0u;
        }
    }

    __device__ inline void PushBytes(const uint8_t *p, uint32_t n) {
        uint32_t i = 0u;
        while (i < n && pbytes != 0u) PushByte(p[i++]);
        while (i + 8u <= n) {
            uint64_t w = 0ULL;
            if ((reinterpret_cast<uintptr_t>(p + i) & 7u) == 0u) {
                w = *reinterpret_cast<const uint64_t *>(p + i);
            } else {
#pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    w |= static_cast<uint64_t>(p[i + k]) << (k * 8u);
                }
            }
            MixWord(w);
            i += 8u;
            total_len += 8u;
        }
        while (i < n) PushByte(p[i++]);
    }

    __device__ inline void Finish(uint64_t &h_a, uint64_t &h_b) const {
        uint64_t a = s0;
        uint64_t b = s1;
        if (pbytes != 0u) {
            a = SplitMix64(a ^ pending);
            b = SplitMix64(b ^ (pending * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL));
        }
        const uint64_t lmix = static_cast<uint64_t>(total_len) * 0xD1B54A32D192ED03ULL;
        h_a = SplitMix64(a ^ lmix ^ (b >> 17u));
        h_b = SplitMix64(b ^ (lmix * 0x94D049BB133111EBULL) ^ (a << 13u));
        if (h_a == 0ULL && h_b == 0ULL) h_a = 1ULL;
    }
};

__device__ inline bool HashVarcharRow128Dev(const GaggDeviceCol &col, uint32_t row, uint64_t &h_a,
                                            uint64_t &h_b) {
    if (col.is_flex_varchar != 0u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp =
            tqex_gpu_store_internal::ReadFlexStrRowDev(col.d_flex->flex, row, sym, slen);
        if (sp.is_null != 0u) return false;
        StreamHash128 h{};
        if (sp.is_fsst == 0u) {
            if (sp.len > 0u) h.PushBytes(sp.ptr, sp.len);
        } else {
            for (uint32_t i = 0u; i < sp.len;) {
                const uint8_t c = sp.ptr[i];
                if (c == 255u) {
                    if (i + 1u < sp.len) {
                        h.PushByte(sp.ptr[i + 1u]);
                        i += 2u;
                    } else {
                        break;
                    }
                } else {
                    const uint32_t L = static_cast<uint32_t>(slen[c]);
                    uint64_t w = sym[c];
                    for (uint32_t k = 0u; k < L; ++k) {
                        h.PushByte(static_cast<uint8_t>(w & 0xFFu));
                        w >>= 8u;
                    }
                    ++i;
                }
            }
        }
        h.Finish(h_a, h_b);
        return true;
    }
    if (!ColRowValid(col, row)) return false;
    const uint8_t *ptr = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, ptr, len);
    StreamHash128 h{};
    if (len > 0u) h.PushBytes(ptr, len);
    h.Finish(h_a, h_b);
    return true;
}

// Fast ephemeral-dict-aware Mode-3 fingerprint (64-bit encoding-invariant hash + exact decoded
// byte length). Reuses precomputed d_ephemeral_dict_h64 on LocalDict segments in O(1) without
// reading string bytes, and computes the bit-exact FastHashBytes64Exact / FsstHashBytes64WithLen
// hash on FSST / flat segments of the same column.
__device__ inline bool HashVarcharRowFastMode3Dev(const GaggDeviceCol &col, uint32_t row,
                                                  uint64_t &k0_out, uint64_t &k1_out,
                                                  uint32_t &seg_hint) {
    if (col.is_flex_varchar == 1u && col.d_flex != nullptr &&
        col.d_flex->flex.d_row_ids == nullptr &&
        col.d_flex->d_ephemeral_dict_h64 != nullptr) {
        const auto &fref = *col.d_flex;
        const auto &vn = fref.flex.vn;
        uint32_t r_in_seg = 0u;
        uint32_t seg_idx = seg_hint;
        if (seg_idx < vn.num_segs) {
            const auto &hs = vn.d_segs[seg_idx];
            if (static_cast<uint64_t>(row) >= hs.row_start &&
                static_cast<uint64_t>(row) < hs.row_start + static_cast<uint64_t>(hs.row_count)) {
                r_in_seg = static_cast<uint32_t>(static_cast<uint64_t>(row) - hs.row_start);
            } else {
                seg_idx = tqex_gpu_store_internal::FindVNativeSegDev(vn, row, r_in_seg);
                seg_hint = seg_idx;
            }
        } else {
            seg_idx = tqex_gpu_store_internal::FindVNativeSegDev(vn, row, r_in_seg);
            seg_hint = seg_idx;
        }
        if (seg_idx == 0xFFFFFFFFu) return false;
        if (seg_idx < fref.ephemeral_num_segs) {
            const uint32_t seg_base = fref.d_ephemeral_seg_dict_base[seg_idx];
            if (seg_base != 0xFFFFFFFFu) {
                uint32_t code = 0u;
                bool is_null = true;
                if (TryReadVNativeLocalDictFromSeg(vn, seg_idx, r_in_seg, code, is_null)) {
                    if (is_null) return false;
                    k0_out = fref.d_ephemeral_dict_h64[seg_base + code];
                    const auto sp = ReadVNativeLocalDictSpanByCode(vn, seg_idx, code);
                    k1_out = static_cast<uint64_t>(sp.len);
                    return true;
                }
            }
        }
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp =
            tqex_gpu_store_internal::ReadVNativeSegRowDev(vn, seg_idx, r_in_seg, sym, slen);
        if (sp.is_null != 0u) return false;
        if (sp.is_fsst == 0u) {
            k0_out = (sp.len == 0u) ? 0xBF58476D1CE4E5B9ULL : FastHashBytes64Exact(sp.ptr, sp.len);
            k1_out = static_cast<uint64_t>(sp.len);
            return true;
        }
        const uint32_t dlen = tqex_tl::FsstMeasureLen(sp.ptr, 0u, sp.len, slen);
        k0_out = (dlen == 0u) ? 0xBF58476D1CE4E5B9ULL
                              : tqex_tl::FsstHashBytes64WithLen(sp.ptr, 0u, sp.len, sym, slen, dlen);
        k1_out = static_cast<uint64_t>(dlen);
        return true;
    }
    return HashVarcharRow128Dev(col, row, k0_out, k1_out);
}

// Fast Mode-3 byte-exact equality with O(1) same-segment LocalDict code match and length guard
// before any FSST decode or full byte comparison.
__device__ inline bool FastDistVarcharRowsEqual(const GaggDeviceCol &col, uint32_t row_a,
                                                uint32_t row_b) {
    if (row_a == row_b) return true;
    if (col.is_flex_varchar == 0u) {
        const uint8_t *pa = nullptr;
        const uint8_t *pb = nullptr;
        uint32_t la = 0u;
        uint32_t lb = 0u;
        GetVarcharSpan(col, row_a, pa, la);
        GetVarcharSpan(col, row_b, pb, lb);
        if (la != lb) return false;
        return la == 0u || tqex_gpu_store_internal::BytesEqUnaligned(pa, pb, la);
    }
    if (col.is_flex_varchar == 1u && col.d_flex != nullptr &&
        col.d_flex->flex.d_row_ids == nullptr &&
        col.d_flex->d_ephemeral_dict_h64 != nullptr) {
        const auto &vn = col.d_flex->flex.vn;
        uint32_t ra = 0u;
        uint32_t rb = 0u;
        const uint32_t seg_a = tqex_gpu_store_internal::FindVNativeSegDev(vn, row_a, ra);
        const uint32_t seg_b = tqex_gpu_store_internal::FindVNativeSegDev(vn, row_b, rb);
        if (seg_a == 0xFFFFFFFFu || seg_b == 0xFFFFFFFFu) return seg_a == seg_b;
        if (seg_a == seg_b) {
            uint32_t ca = 0u;
            uint32_t cb = 0u;
            bool na = false;
            bool nb = false;
            if (TryReadVNativeLocalDictFromSeg(vn, seg_a, ra, ca, na) &&
                TryReadVNativeLocalDictFromSeg(vn, seg_b, rb, cb, nb)) {
                if (na != nb) return false;
                if (na || ca == cb) return true;
                const auto sp_a = ReadVNativeLocalDictSpanByCode(vn, seg_a, ca);
                const auto sp_b = ReadVNativeLocalDictSpanByCode(vn, seg_b, cb);
                if (sp_a.len != sp_b.len) return false;
                return sp_a.len == 0u ||
                       tqex_gpu_store_internal::BytesEqUnaligned(sp_a.ptr, sp_b.ptr, sp_a.len);
            }
        }
        const uint64_t *sym_a = nullptr;
        const uint8_t *slen_a = nullptr;
        const uint64_t *sym_b = nullptr;
        const uint8_t *slen_b = nullptr;
        const auto sp_a = tqex_gpu_store_internal::ReadVNativeSegRowDev(vn, seg_a, ra, sym_a, slen_a);
        const auto sp_b = tqex_gpu_store_internal::ReadVNativeSegRowDev(vn, seg_b, rb, sym_b, slen_b);
        if (sp_a.is_null != sp_b.is_null) return false;
        if (sp_a.is_null != 0u) return true;
        if (sp_a.is_fsst == 0u && sp_b.is_fsst == 0u) {
            if (sp_a.len != sp_b.len) return false;
            return sp_a.len == 0u ||
                   tqex_gpu_store_internal::BytesEqUnaligned(sp_a.ptr, sp_b.ptr, sp_a.len);
        }
        const uint32_t la =
            (sp_a.is_fsst != 0u) ? tqex_tl::FsstMeasureLen(sp_a.ptr, 0u, sp_a.len, slen_a) : sp_a.len;
        const uint32_t lb =
            (sp_b.is_fsst != 0u) ? tqex_tl::FsstMeasureLen(sp_b.ptr, 0u, sp_b.len, slen_b) : sp_b.len;
        if (la != lb) return false;
        if (la == 0u) return true;
        return tqex_tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b) == 0;
    }
    return VarcharRowsEqual(col, row_a, row_b);
}

// ---------------------------------------------------------------------------
// Tier-0b: Filtered (G == 1) & Small-G (2 <= G <= 64) LocalDict Active-Entry Dedup
// ---------------------------------------------------------------------------

template <bool kMultiGroup>
__global__ void DistinctMarkLocalDictActiveKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_ld_prefix,
    const uint64_t *global_filter, const uint64_t *local_filter,
    const uint32_t *d_row_ids_or_null, const uint32_t *d_row_gids_or_null, uint64_t num_rows,
    uint32_t num_groups, uint32_t *d_active_bits, uint64_t *d_entry_gmask) {
    (void)num_groups;
    (void)d_active_bits;
    (void)d_entry_gmask;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    uint32_t cur_s = 0xFFFFFFFFu;
    uint64_t cur_rs = 0ULL;
    uint64_t cur_re = 0ULL;
    uint32_t cur_pfx = 0u;

    uint32_t prev_eid = 0xFFFFFFFFu;
    uint64_t prev_mask = 0ULL;

    auto flush_prev = [&]() {
        if (prev_eid == 0xFFFFFFFFu) return;
        if constexpr (kMultiGroup) {
            if (prev_mask != 0ULL) {
                const uint64_t cur =
                    *reinterpret_cast<const volatile uint64_t *>(&d_entry_gmask[prev_eid]);
                if ((cur & prev_mask) != prev_mask) {
                    AtomicOrU64(&d_entry_gmask[prev_eid], prev_mask);
                }
            }
        } else {
            const uint32_t word_idx = prev_eid >> 5u;
            const uint32_t bit = 1u << (prev_eid & 31u);
            if ((*reinterpret_cast<const volatile uint32_t *>(&d_active_bits[word_idx]) & bit) ==
                0u) {
                atomicOr(&d_active_bits[word_idx], bit);
            }
        }
        prev_eid = 0xFFFFFFFFu;
        prev_mask = 0ULL;
    };

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t gid = d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u;
        if constexpr (kMultiGroup) {
            if (gid >= num_groups) continue;
        } else {
            if (gid == kInvalidGroupId) continue;
        }
        const uint32_t r =
            d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, local_filter, r)) continue;

        uint32_t s = cur_s;
        uint32_t row_in_seg = 0u;
        if (s != 0xFFFFFFFFu && static_cast<uint64_t>(r) >= cur_rs &&
            static_cast<uint64_t>(r) < cur_re) {
            row_in_seg = static_cast<uint32_t>(static_cast<uint64_t>(r) - cur_rs);
        } else {
            s = tqex_gpu_store_internal::FindVNativeSegDev(vn, r, row_in_seg);
            if (s == 0xFFFFFFFFu) continue;
            cur_s = s;
            cur_rs = vn.d_segs[s].row_start;
            cur_re = cur_rs + static_cast<uint64_t>(vn.d_segs[s].row_count);
            cur_pfx = d_ld_prefix[s];
        }
        uint32_t code = 0u;
        bool is_null = true;
        if (!TryReadVNativeLocalDictFromSeg(vn, s, row_in_seg, code, is_null) || is_null) {
            continue;
        }
        const uint32_t eid = cur_pfx + code;
        const uint64_t gbit = kMultiGroup ? (1ULL << gid) : 1ULL;
        if (eid == prev_eid) {
            prev_mask |= gbit;
        } else {
            flush_prev();
            prev_eid = eid;
            prev_mask = gbit;
        }
    }
    flush_prev();
}

__device__ inline uint32_t FindLocalDictSegForEid(const uint32_t *d_ld_prefix, uint32_t num_segs,
                                                  uint32_t eid) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_ld_prefix[mid] <= eid) lo = mid;
        else hi = mid;
    }
    return lo;
}

template <bool kMultiGroup>
__global__ void DistinctDedupLocalDictActiveKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_ld_prefix, uint32_t num_segs,
    uint32_t total_entries, const uint32_t *d_active_bits, const uint64_t *d_entry_gmask,
    uint64_t *d_entries, uint64_t *d_slot_gmask, uint64_t cap_mask, uint64_t max_probe,
    uint64_t *d_counts_out, uint64_t *d_empty_gmask, uint32_t *d_ctrl) {
    (void)d_active_bits;
    (void)d_entry_gmask;
    (void)d_slot_gmask;
    (void)d_counts_out;
    (void)d_empty_gmask;

    __shared__ uint64_t s_cnt[kMultiGroup ? 1u : kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t entry_begin = 0ULL;
    uint64_t entry_end = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin, entry_end);

    uint64_t local_new = 0ULL;
    uint32_t cur_s = 0xFFFFFFFFu;
    uint32_t cur_base = 0u;
    uint32_t cur_end = 0u;
    uint32_t cur_num_entries = 0u;
    uint32_t cur_empty_code = 0xFFFFFFFFu;
    uint32_t cur_bytes_len = 0u;
    const uint32_t *cur_idx_buf = nullptr;
    const uint8_t *cur_seg_bytes = nullptr;
    uint32_t iter = 0u;

    for (uint64_t e64 = entry_begin + tid; e64 < entry_end; e64 += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]) != 0u) {
            break;
        }
        const uint32_t eid = static_cast<uint32_t>(e64);
        uint64_t gmask = 0ULL;
        if constexpr (kMultiGroup) {
            gmask = d_entry_gmask[eid];
            if (gmask == 0ULL) continue;
        } else {
            if (((d_active_bits[eid >> 5u] >> (eid & 31u)) & 1u) == 0u) continue;
        }

        if (cur_s == 0xFFFFFFFFu || eid < cur_base || eid >= cur_end) {
            const uint32_t s =
                (cur_s != 0xFFFFFFFFu && cur_s + 1u < num_segs && eid >= cur_end &&
                 eid < d_ld_prefix[cur_s + 2u])
                    ? (cur_s + 1u)
                    : FindLocalDictSegForEid(d_ld_prefix, num_segs, eid);
            cur_s = s;
            cur_base = d_ld_prefix[s];
            cur_end = d_ld_prefix[s + 1u];
            const auto &seg = vn.d_segs[s];
            cur_num_entries = seg.num_entries;
            cur_empty_code = seg.empty_code;
            cur_bytes_len = seg.bytes_len;
            cur_idx_buf = vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr;
            cur_seg_bytes = vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr;
        }
        const uint32_t code = eid - cur_base;
        if (code == 0u || code >= cur_num_entries) continue;

        const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
            code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf, cur_seg_bytes);
        if (sp.is_null != 0u) continue;
        if (sp.len == 0u) {
            if constexpr (kMultiGroup) {
                AtomicOrU64(d_empty_gmask, gmask);
            } else {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_ctrl[1]) == 0u) {
                    if (atomicCAS(&d_ctrl[1], 0u, 1u) == 0u) ++local_new;
                }
            }
            continue;
        }

        const uint64_t h64 = FastHashBytes64Exact(sp.ptr, sp.len);
        const uint32_t tag32 = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag32) << 32u) | static_cast<uint64_t>(eid);

        uint64_t sl = h64 & cap_mask;
        bool done = false;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            uint64_t cur = AtomicLoadAcquireU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    if constexpr (kMultiGroup) {
                        AtomicOrU64(&d_slot_gmask[sl], gmask);
                    } else {
                        ++local_new;
                    }
                    done = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                const uint32_t ceid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                bool eq = (ceid == eid);
                if (!eq) {
                    const uint32_t cs =
                        (ceid >= cur_base && ceid < cur_end)
                            ? cur_s
                            : FindLocalDictSegForEid(d_ld_prefix, num_segs, ceid);
                    const auto csp = ReadVNativeLocalDictSpanByCode(vn, cs, ceid - d_ld_prefix[cs]);
                    if (csp.is_null == 0u && csp.len == sp.len &&
                        tqex_gpu_store_internal::BytesEqUnaligned(csp.ptr, sp.ptr, sp.len)) {
                        eq = true;
                    }
                }
                if (eq) {
                    if constexpr (kMultiGroup) {
                        const uint64_t cur_m =
                            *reinterpret_cast<const volatile uint64_t *>(&d_slot_gmask[sl]);
                        if ((cur_m & gmask) != gmask) AtomicOrU64(&d_slot_gmask[sl], gmask);
                    }
                    done = true;
                    break;
                }
            }
            sl = (sl + 1ULL) & cap_mask;
        }
        if (!done) {
            atomicOr(&d_ctrl[0], 1u);
            break;
        }
    }

    if constexpr (!kMultiGroup) {
        s_cnt[tid] = local_new;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_cnt[tid] += s_cnt[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_cnt[0] != 0ULL &&
            *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]) == 0u) {
            AtomicAddU64(&d_counts_out[0], s_cnt[0]);
        }
    }
}

__global__ void DistinctAccumGmaskCountsKernel(const uint64_t *d_slot_gmask, uint64_t ht_cap,
                                               const uint64_t *d_empty_gmask, uint32_t num_groups,
                                               uint64_t *d_counts_out) {
    __shared__ uint64_t s_cnt[64];
    const uint32_t tid = threadIdx.x;
    if (tid < 64u) s_cnt[tid] = 0ULL;
    __syncthreads();

    uint64_t sl_begin = 0ULL;
    uint64_t sl_end = 0ULL;
    ComputeBlockRowChunk(ht_cap, sl_begin, sl_end);
    for (uint64_t sl = sl_begin + tid; sl < sl_end; sl += kBlockThreads) {
        uint64_t m = d_slot_gmask[sl];
        while (m != 0ULL) {
            const uint32_t g = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
            m &= (m - 1ULL);
            if (g < num_groups) AtomicAddU64(&s_cnt[g], 1ULL);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        uint64_t em = *d_empty_gmask;
        while (em != 0ULL) {
            const uint32_t g = static_cast<uint32_t>(__ffsll(static_cast<long long>(em)) - 1);
            em &= (em - 1ULL);
            if (g < num_groups) AtomicAddU64(&s_cnt[g], 1ULL);
        }
    }
    __syncthreads();
    if (tid < num_groups && s_cnt[tid] != 0ULL) {
        AtomicAddU64(&d_counts_out[tid], s_cnt[tid]);
    }
}

template <bool kMultiGroup>
__global__ void DistinctInsertNonLdRowsKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_ld_prefix, uint32_t num_segs,
    const uint64_t *global_filter, const uint64_t *local_filter, const uint32_t *d_row_ids_or_null,
    const uint32_t *d_row_gids_or_null, const uint32_t *d_non_ld_segs, uint32_t num_non_ld_segs,
    uint64_t num_rows, uint32_t num_groups, uint64_t *d_entries, uint64_t *d_slot_gmask,
    uint64_t cap_mask, uint64_t max_probe, uint64_t *d_counts_out, uint64_t *d_empty_gmask,
    uint32_t *d_ctrl) {
    (void)d_slot_gmask;
    (void)d_counts_out;
    (void)d_empty_gmask;
    __shared__ uint64_t s_cnt[kMultiGroup ? 1u : kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t local_new = 0ULL;
    uint32_t iter = 0u;

    auto process_row = [&](uint32_t seg_idx, uint32_t r_in_seg, uint32_t r, uint32_t gid) -> bool {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp =
            tqex_gpu_store_internal::ReadVNativeSegRowDev(vn, seg_idx, r_in_seg, sym, slen);
        if (sp.is_null != 0u) return true;
        const uint64_t gmask = kMultiGroup ? (1ULL << gid) : 0ULL;
        const uint32_t dlen =
            (sp.is_fsst != 0u) ? tqex_tl::FsstMeasureLen(sp.ptr, 0u, sp.len, slen) : sp.len;
        if (dlen == 0u) {
            if constexpr (kMultiGroup) {
                AtomicOrU64(d_empty_gmask, gmask);
            } else {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_ctrl[1]) == 0u) {
                    if (atomicCAS(&d_ctrl[1], 0u, 1u) == 0u) ++local_new;
                }
            }
            return true;
        }
        const uint64_t h64 =
            (sp.is_fsst != 0u) ? tqex_tl::FsstHashBytes64WithLen(sp.ptr, 0u, sp.len, sym, slen, dlen)
                               : FastHashBytes64Exact(sp.ptr, sp.len);
        const uint32_t tag32 = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag32) << 32u) |
                                 static_cast<uint64_t>(kLocalDictNonLdFlag | r);

        uint64_t sl = h64 & cap_mask;
        bool done = false;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            uint64_t cur = AtomicLoadAcquireU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    if constexpr (kMultiGroup) {
                        AtomicOrU64(&d_slot_gmask[sl], gmask);
                    } else {
                        ++local_new;
                    }
                    done = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                const uint32_t clow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                bool eq = false;
                if ((clow & kLocalDictNonLdFlag) == 0u) {
                    const uint32_t cs = FindLocalDictSegForEid(d_ld_prefix, num_segs, clow);
                    const auto csp = ReadVNativeLocalDictSpanByCode(vn, cs, clow - d_ld_prefix[cs]);
                    if (csp.is_null == 0u && csp.len == dlen) {
                        if (sp.is_fsst == 0u) {
                            eq = tqex_gpu_store_internal::BytesEqUnaligned(csp.ptr, sp.ptr, dlen);
                        } else {
                            eq = (tqex_tl::FsstCompareRow(sp, sym, slen, csp, nullptr, nullptr) == 0);
                        }
                    }
                } else {
                    const uint32_t crow = clow & ~kLocalDictNonLdFlag;
                    if (crow == r) {
                        eq = true;
                    } else {
                        uint32_t cr_in_seg = 0u;
                        const uint32_t cseg =
                            tqex_gpu_store_internal::FindVNativeSegDev(vn, crow, cr_in_seg);
                        if (cseg != 0xFFFFFFFFu) {
                            const uint64_t *csym = nullptr;
                            const uint8_t *cslen = nullptr;
                            const auto csp = tqex_gpu_store_internal::ReadVNativeSegRowDev(
                                vn, cseg, cr_in_seg, csym, cslen);
                            if (csp.is_null == 0u) {
                                const uint32_t cdlen =
                                    (csp.is_fsst != 0u)
                                        ? tqex_tl::FsstMeasureLen(csp.ptr, 0u, csp.len, cslen)
                                        : csp.len;
                                if (cdlen == dlen) {
                                    if (sp.is_fsst == 0u && csp.is_fsst == 0u) {
                                        eq = tqex_gpu_store_internal::BytesEqUnaligned(
                                            csp.ptr, sp.ptr, dlen);
                                    } else {
                                        eq = (tqex_tl::FsstCompareRow(sp, sym, slen, csp, csym,
                                                                      cslen) == 0);
                                    }
                                }
                            }
                        }
                    }
                }
                if (eq) {
                    if constexpr (kMultiGroup) {
                        const uint64_t cur_m =
                            *reinterpret_cast<const volatile uint64_t *>(&d_slot_gmask[sl]);
                        if ((cur_m & gmask) != gmask) AtomicOrU64(&d_slot_gmask[sl], gmask);
                    }
                    done = true;
                    break;
                }
            }
            sl = (sl + 1ULL) & cap_mask;
        }
        if (!done) {
            atomicOr(&d_ctrl[0], 1u);
            return false;
        }
        return true;
    };

    if (d_row_ids_or_null == nullptr && d_non_ld_segs != nullptr) {
        for (uint32_t ni = 0u; ni < num_non_ld_segs; ++ni) {
            if (*reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]) != 0u) break;
            const uint32_t s = d_non_ld_segs[ni];
            const auto &seg = vn.d_segs[s];
            const uint64_t rs = seg.row_start;
            const uint64_t rc = static_cast<uint64_t>(seg.row_count);
            if (rs >= num_rows || rc == 0ULL) continue;
            const uint64_t eff_rc = (rs + rc > num_rows) ? (num_rows - rs) : rc;
            uint64_t lb = 0ULL;
            uint64_t le = 0ULL;
            ComputeBlockRowChunk(eff_rc, lb, le);
            for (uint64_t off = lb + tid; off < le; off += kBlockThreads, ++iter) {
                if ((iter & 15u) == 0u &&
                    *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]) != 0u) {
                    break;
                }
                const uint64_t r64 = rs + off;
                const uint32_t gid =
                    d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[r64]) : 0u;
                if constexpr (kMultiGroup) {
                    if (gid >= num_groups) continue;
                } else if (gid == kInvalidGroupId) {
                    continue;
                }
                const uint32_t r = static_cast<uint32_t>(r64);
                if (!RowPassesFilter(global_filter, local_filter, r)) continue;
                if (!process_row(s, static_cast<uint32_t>(off), r, gid)) break;
            }
        }
    } else {
        uint64_t row_begin = 0ULL;
        uint64_t row_end = 0ULL;
        ComputeBlockRowChunk(num_rows, row_begin, row_end);
        for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads, ++iter) {
            if ((iter & 15u) == 0u &&
                *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]) != 0u) {
                break;
            }
            const uint32_t gid =
                d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u;
            if constexpr (kMultiGroup) {
                if (gid >= num_groups) continue;
            } else if (gid == kInvalidGroupId) {
                continue;
            }
            const uint32_t r =
                d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
            if (!RowPassesFilter(global_filter, local_filter, r)) continue;
            uint32_t r_in_seg = 0u;
            const uint32_t s = tqex_gpu_store_internal::FindVNativeSegDev(vn, r, r_in_seg);
            if (s == 0xFFFFFFFFu) continue;
            if (vn.d_segs[s].encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT) continue;
            if (!process_row(s, r_in_seg, r, gid)) break;
        }
    }

    if constexpr (!kMultiGroup) {
        s_cnt[tid] = local_new;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_cnt[tid] += s_cnt[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_cnt[0] != 0ULL &&
            *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]) == 0u) {
            AtomicAddU64(&d_counts_out[0], s_cnt[0]);
        }
    }
}

inline int32_t TryRunLocalDictBitsetDistinct(hipStream_t stream, uint8_t *h_meta,
                                             const GaggAggDesc &agg,
                                             const uint64_t *d_global_filter,
                                             const uint32_t *d_row_ids_or_null,
                                             const uint32_t *d_row_gids, uint64_t num_rows,
                                             uint64_t num_groups, uint64_t *d_distinct_counts_out,
                                             ScratchBudgetTracker &tracker, bool &done_out) {
    done_out = false;
    if (num_groups == 0ULL || num_groups > 64ULL || num_rows == 0ULL) return TQEX_GAGG_OK;
    if (agg.distinct_tier_hint == TQEX_GAGG_DISTINCT_SORT_DEDUP ||
        agg.val_transform != TQEX_GAGG_VAL_IDENTITY || agg.val_col.is_flex_varchar != 1u ||
        agg.host_vnative == nullptr || agg.host_vnative->num_segs == 0u ||
        agg.host_vnative->h_segs.size() != agg.host_vnative->num_segs) {
        return TQEX_GAGG_OK;
    }

    const auto *vn = agg.host_vnative;
    uint64_t total_entries = 0ULL;
    uint64_t non_ld_rows = 0ULL;
    std::vector<uint32_t> h_ld_prefix;
    std::vector<uint32_t> h_non_ld_segs;
    h_ld_prefix.reserve(static_cast<size_t>(vn->num_segs) + 1u);
    h_ld_prefix.push_back(0u);
    for (uint32_t s = 0u; s < vn->num_segs; ++s) {
        const auto &seg = vn->h_segs[s];
        if (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT) {
            if (total_entries > 0x7FFFFFFFULL - static_cast<uint64_t>(seg.num_entries)) {
                return TQEX_GAGG_OK;
            }
            total_entries += static_cast<uint64_t>(seg.num_entries);
        } else {
            non_ld_rows += static_cast<uint64_t>(seg.row_count);
            h_non_ld_segs.push_back(s);
        }
        h_ld_prefix.push_back(static_cast<uint32_t>(total_entries));
    }
    const bool has_non_ld = !h_non_ld_segs.empty();
    if (total_entries == 0ULL) {
        if (!has_non_ld) done_out = true;
        return TQEX_GAGG_OK;
    }
    if (has_non_ld && (num_rows >= 0x80000000ULL || non_ld_rows * 2ULL >= num_rows)) {
        return TQEX_GAGG_OK;
    }
    const bool multi_g = (num_groups > 1ULL);
    const uint64_t est_items =
        total_entries + (has_non_ld ? std::min<uint64_t>(non_ld_rows, 16777216ULL) : 0ULL);
    if (total_entries > 67108864ULL || est_items > 67108864ULL) return TQEX_GAGG_OK;
    if ((total_entries + non_ld_rows) * 2ULL >= num_rows && num_rows >= 262144ULL) {
        return TQEX_GAGG_OK;
    }

    const auto &prof = tqex_hw::GetGpuDeviceProfile(-1);
    size_t free_b = 0u;
    size_t total_b = 0u;
    uint64_t scratch_cap =
        (prof.total_vram_bytes > 0ULL) ? (prof.total_vram_bytes / 2ULL) : (2ULL << 30);
    if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u) {
        scratch_cap = prof.ScratchSoftCapBytes(static_cast<uint64_t>(free_b));
    }
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        scratch_cap = std::min<uint64_t>(scratch_cap, rem);
    }

    const size_t pfx_bytes = h_ld_prefix.size() * sizeof(uint32_t);
    const size_t nld_bytes = has_non_ld ? (h_non_ld_segs.size() * sizeof(uint32_t)) : 0u;
    const size_t mark_bytes =
        multi_g ? (static_cast<size_t>(total_entries) * sizeof(uint64_t))
                : (static_cast<size_t>((total_entries + 31ULL) >> 5u) * sizeof(uint32_t));
    const size_t slot_bytes = multi_g ? (2u * sizeof(uint64_t)) : sizeof(uint64_t);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(256ULL, est_items * 2ULL));
    const uint64_t max_ld_cap =
        std::min<uint64_t>(67108864ULL, NextPow2(std::max<uint64_t>(256ULL, est_items * 4ULL)));
    const uint64_t fixed_need = static_cast<uint64_t>(mark_bytes) + AlignUp(pfx_bytes) +
                                AlignUp(nld_bytes) + 8192ULL;
    while (ht_cap > 256ULL &&
           (fixed_need + ht_cap * slot_bytes > scratch_cap ||
            (tracker.budget_bytes > 0ULL &&
             !tracker.CanReserve(fixed_need + ht_cap * slot_bytes)))) {
        ht_cap >>= 1u;
    }
    if (fixed_need + ht_cap * slot_bytes > scratch_cap ||
        (tracker.budget_bytes > 0ULL && !tracker.CanReserve(fixed_need + ht_cap * slot_bytes))) {
        return TQEX_GAGG_OK;
    }

    DeviceBuf d_ld_prefix;
    DeviceBuf d_non_ld_segs;
    DeviceBuf d_mark;
    DeviceBuf d_ctrl;
    DeviceBuf d_empty_gmask;
    if (!d_ld_prefix.Alloc(pfx_bytes, &tracker) || !d_mark.Alloc(mark_bytes, &tracker) ||
        !d_ctrl.Alloc(sizeof(uint32_t) * 2u, &tracker) ||
        (has_non_ld && !d_non_ld_segs.Alloc(nld_bytes, &tracker)) ||
        (multi_g && !d_empty_gmask.Alloc(sizeof(uint64_t), &tracker))) {
        return TQEX_GAGG_OK;
    }
    if (!StageH2DAsync(d_ld_prefix.ptr, h_ld_prefix.data(), pfx_bytes, stream) ||
        (has_non_ld && !StageH2DAsync(d_non_ld_segs.ptr, h_non_ld_segs.data(), nld_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_mark.ptr, 0, mark_bytes, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const auto vn_view = tqex_gpu_store_internal::MakeVNativeColView(*vn);
    const uint32_t mgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    const uint64_t *lfilt = agg.has_filter ? agg.filter_bits : nullptr;
    if (multi_g) {
        DistinctMarkLocalDictActiveKernel<true><<<mgrid, kBlockThreads, 0, stream>>>(
            vn_view, d_ld_prefix.As<uint32_t>(), d_global_filter, lfilt, d_row_ids_or_null,
            d_row_gids, num_rows, static_cast<uint32_t>(num_groups), nullptr,
            d_mark.As<uint64_t>());
    } else {
        DistinctMarkLocalDictActiveKernel<false><<<mgrid, kBlockThreads, 0, stream>>>(
            vn_view, d_ld_prefix.As<uint32_t>(), d_global_filter, lfilt, d_row_ids_or_null,
            d_row_gids, num_rows, 1u, d_mark.As<uint32_t>(), nullptr);
    }
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const uint32_t dgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries)));
    const uint32_t nld_grid = std::min<uint32_t>(
        kInsertMaxBlocks,
        std::max<uint32_t>(1u, GridBlocksFor(d_row_ids_or_null
                                                 ? num_rows
                                                 : std::max<uint64_t>(1ULL, non_ld_rows))));
    DeviceBuf d_entries;
    DeviceBuf d_slot_gmask;
    while (ht_cap <= max_ld_cap && fixed_need + ht_cap * slot_bytes <= scratch_cap &&
           (tracker.budget_bytes == 0ULL || tracker.CanReserve(ht_cap * slot_bytes + 4096ULL))) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) break;
        if (multi_g &&
            !d_slot_gmask.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
            d_entries.Reset();
            break;
        }
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                   static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream)) ||
            HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                   static_cast<size_t>(num_groups) * sizeof(uint64_t), stream)) ||
            (multi_g &&
             (HipFail(hipMemsetAsync(d_slot_gmask.ptr, 0,
                                     static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
              HipFail(hipMemsetAsync(d_empty_gmask.ptr, 0, sizeof(uint64_t), stream))))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }

        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        if (multi_g) {
            DistinctDedupLocalDictActiveKernel<true><<<dgrid, kBlockThreads, 0, stream>>>(
                vn_view, d_ld_prefix.As<uint32_t>(), vn->num_segs,
                static_cast<uint32_t>(total_entries), nullptr, d_mark.As<uint64_t>(),
                d_entries.As<uint64_t>(), d_slot_gmask.As<uint64_t>(), ht_cap - 1ULL, max_probe,
                d_distinct_counts_out, d_empty_gmask.As<uint64_t>(), d_ctrl.As<uint32_t>());
            if (has_non_ld && !HipFail(hipGetLastError())) {
                DistinctInsertNonLdRowsKernel<true><<<nld_grid, kBlockThreads, 0, stream>>>(
                    vn_view, d_ld_prefix.As<uint32_t>(), vn->num_segs, d_global_filter, lfilt,
                    d_row_ids_or_null, d_row_gids, d_non_ld_segs.As<uint32_t>(),
                    static_cast<uint32_t>(h_non_ld_segs.size()), num_rows,
                    static_cast<uint32_t>(num_groups), d_entries.As<uint64_t>(),
                    d_slot_gmask.As<uint64_t>(), ht_cap - 1ULL, max_probe, d_distinct_counts_out,
                    d_empty_gmask.As<uint64_t>(), d_ctrl.As<uint32_t>());
            }
        } else {
            DistinctDedupLocalDictActiveKernel<false><<<dgrid, kBlockThreads, 0, stream>>>(
                vn_view, d_ld_prefix.As<uint32_t>(), vn->num_segs,
                static_cast<uint32_t>(total_entries), d_mark.As<uint32_t>(), nullptr,
                d_entries.As<uint64_t>(), nullptr, ht_cap - 1ULL, max_probe, d_distinct_counts_out,
                nullptr, d_ctrl.As<uint32_t>());
            if (has_non_ld && !HipFail(hipGetLastError())) {
                DistinctInsertNonLdRowsKernel<false><<<nld_grid, kBlockThreads, 0, stream>>>(
                    vn_view, d_ld_prefix.As<uint32_t>(), vn->num_segs, d_global_filter, lfilt,
                    d_row_ids_or_null, d_row_gids, d_non_ld_segs.As<uint32_t>(),
                    static_cast<uint32_t>(h_non_ld_segs.size()), num_rows, 1u,
                    d_entries.As<uint64_t>(), nullptr, ht_cap - 1ULL, max_probe,
                    d_distinct_counts_out, nullptr, d_ctrl.As<uint32_t>());
            }
        }
        uint32_t ovf = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            !FastDistSyncStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&ovf, h_meta, sizeof(uint32_t));
        if (ovf == 0u) {
            if (multi_g) {
                const uint32_t agrid = std::min<uint32_t>(
                    kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(ht_cap)));
                DistinctAccumGmaskCountsKernel<<<agrid, kBlockThreads, 0, stream>>>(
                    d_slot_gmask.As<uint64_t>(), ht_cap, d_empty_gmask.As<uint64_t>(),
                    static_cast<uint32_t>(num_groups), d_distinct_counts_out);
                if (HipFail(hipGetLastError()) || !FastDistSyncStream(stream)) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
            }
            done_out = true;
            return TQEX_GAGG_OK;
        }
        d_entries.Reset();
        d_slot_gmask.Reset();
        const uint64_t next_cap = ht_cap << 1u;
        if (next_cap <= ht_cap) break;
        ht_cap = next_cap;
    }
    if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                               static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// Universal Single-Scatter P-Way L2-Partitioned Hash-Distinct Kernels
// ---------------------------------------------------------------------------

// Mode 0: Packed 64-bit (G==1 fixed64/dict/vlen OR G>1 (gid<<32 | val32/dict/vlen))
// Mode 1: G > 1 64-bit fixed (I64/U64/F64)
// Mode 2: I128 (G == 1 or G > 1)
// Mode 3: General VARCHAR (flat/FSST/VNative, G == 1 or G > 1) via 128-bit fingerprint + verify
template <int kMode, bool kSingleGroup>
__device__ inline bool ExtractFastDistinctItem(const GaggAggDesc &ad, uint32_t r, uint32_t gid,
                                               uint64_t &k0_out, uint64_t &k1_out,
                                               uint64_t &h64_out, uint32_t &seg_hint) {
    const GaggDeviceCol &col = ad.val_col;
    k1_out = 0ULL;
    if constexpr (kMode == 0) {
        if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            const int64_t vlen = LoadVarcharTransformedLenDevWithHint(col, r, seg_hint);
            if (vlen < 0LL) return false;
            const uint64_t u = static_cast<uint64_t>(vlen);
            k0_out = kSingleGroup ? u : ((static_cast<uint64_t>(gid) << 32u) | (u & 0xFFFFFFFFULL));
        } else if (col.is_flex_varchar == 2u) {
            const uint32_t code = NormFlexDictCode(col.d_flex->flex, r);
            if (code == 0xFFFFFFFFu) return false;
            k0_out = kSingleGroup ? static_cast<uint64_t>(code)
                                  : ((static_cast<uint64_t>(gid) << 32u) | static_cast<uint64_t>(code));
        } else {
            if (!ColRowValidFixed(col, r)) return false;
            const uint64_t ord = EncodeTotalOrderKey64Fixed(col, r);
            k0_out = kSingleGroup ? ord
                                  : ((static_cast<uint64_t>(gid) << 32u) | (ord & 0xFFFFFFFFULL));
        }
        h64_out = SplitMix64(k0_out);
        if (h64_out == 0ULL) h64_out = 1ULL;
        return true;
    } else if constexpr (kMode == 1) {
        if (!ColRowValidFixed(col, r)) return false;
        k0_out = EncodeTotalOrderKey64Fixed(col, r);
        h64_out = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), SplitMix64(k0_out));
        if (h64_out == 0ULL) h64_out = 1ULL;
        return true;
    } else if constexpr (kMode == 2) {
        if (!ColRowValidFixed(col, r)) return false;
        const auto sv = LoadNumericAsI128Fixed(col, r);
        k0_out = sv.lo;
        k1_out = static_cast<uint64_t>(sv.hi);
        uint64_t h = CombineHash64(SplitMix64(k0_out), SplitMix64(k1_out));
        if constexpr (!kSingleGroup) h = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), h);
        if (h == 0ULL) h = 1ULL;
        h64_out = h;
        return true;
    } else {
        uint64_t ha = 0ULL;
        uint64_t hb = 0ULL;
        if (!HashVarcharRowFastMode3Dev(col, r, ha, hb, seg_hint)) return false;
        k0_out = ha;
        k1_out = hb;
        uint64_t h = ha;
        if constexpr (!kSingleGroup) h = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), ha);
        if (h == 0ULL) h = 1ULL;
        h64_out = h;
        return true;
    }
}

template <int kMode, bool kSingleGroup>
__global__ void FastDistHistogramKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                        const uint32_t *d_row_ids_or_null,
                                        const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                        uint32_t num_groups, uint32_t num_parts,
                                        uint32_t super_mask, uint32_t super_id,
                                        uint32_t *d_block_hist) {
    __shared__ uint32_t s_hist[kFastDistMaxParts];
    const uint32_t tid = threadIdx.x;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_hist[p] = 0u;
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint32_t p_mask = num_parts - 1u;
    const uint64_t *lfilt = ad.has_filter ? ad.filter_bits : nullptr;
    uint32_t seg_hint = 0xFFFFFFFFu;

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint32_t gid =
            kSingleGroup ? 0u : (d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u);
        if constexpr (!kSingleGroup) {
            if (gid >= num_groups) continue;
        } else if (d_row_gids_or_null != nullptr) {
            if (StreamLoadU32(&d_row_gids_or_null[i]) == kInvalidGroupId) continue;
        }
        const uint32_t r =
            d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, lfilt, r)) continue;
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        uint64_t h64 = 0ULL;
        if (!ExtractFastDistinctItem<kMode, kSingleGroup>(ad, r, gid, k0, k1, h64, seg_hint)) {
            continue;
        }
        if (super_mask != 0u && (static_cast<uint32_t>(h64 >> 48u) & super_mask) != super_id) {
            continue;
        }
        const uint32_t p = static_cast<uint32_t>((h64 >> 55u) & p_mask);
        atomicAdd(&s_hist[p], 1u);
    }
    __syncthreads();
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        d_block_hist[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x] =
            s_hist[p];
    }
}

__global__ void FastDistExtractPartOffsetsKernel(const uint32_t *d_block_off, uint32_t num_parts,
                                                 uint32_t num_blocks, uint32_t *d_part_off) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p <= num_parts) {
        d_part_off[p] = d_block_off[static_cast<uint64_t>(p) * static_cast<uint64_t>(num_blocks)];
    }
}

template <int kMode, bool kSingleGroup>
__global__ void FastDistScatterKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                      const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                      uint32_t num_groups, uint32_t num_parts, uint32_t super_mask,
                                      uint32_t super_id, const uint32_t *d_block_off,
                                      uint64_t *d_out_k0, uint64_t *d_out_k1, uint32_t *d_out_gid,
                                      uint32_t *d_out_row) {
    constexpr bool kHasK1 = (kMode == 2 || kMode == 3);
    constexpr bool kHasGid = (!kSingleGroup && kMode != 0);
    constexpr bool kHasRow = (kMode == 3);
    constexpr uint32_t kItemsPerThread = kHasK1 ? 2u : 4u;
    constexpr uint32_t kTileRows = kBlockThreads * kItemsPerThread;
    (void)d_out_k1;
    (void)d_out_gid;
    (void)d_out_row;

    __shared__ uint32_t s_cur[kFastDistMaxParts];
    __shared__ uint32_t s_tile_cnt[kFastDistMaxParts];
    __shared__ uint32_t s_tile_off[kFastDistMaxParts + 1u];
    __shared__ uint32_t s_gbase[kFastDistMaxParts];
    __shared__ uint64_t s_buf_k0[kTileRows];
    __shared__ uint64_t s_buf_k1[kHasK1 ? kTileRows : 1u];
    __shared__ uint32_t s_buf_gid[kHasGid ? kTileRows : 1u];
    __shared__ uint32_t s_buf_row[kHasRow ? kTileRows : 1u];
    __shared__ uint16_t s_buf_part[kTileRows];

    const uint32_t tid = threadIdx.x;
    const uint32_t p_mask = num_parts - 1u;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        s_cur[p] =
            d_block_off[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x];
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t *lfilt = ad.has_filter ? ad.filter_bits : nullptr;
    uint32_t seg_hint = 0xFFFFFFFFu;

    for (uint64_t base = row_begin; base < row_end; base += kTileRows) {
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_tile_cnt[p] = 0u;
        __syncthreads();

        uint64_t rk0[kItemsPerThread];
        uint64_t rk1[kItemsPerThread];
        uint32_t rgid[kItemsPerThread];
        uint32_t rrow[kItemsPerThread];
        uint32_t rloc[kItemsPerThread];
        uint16_t rpart[kItemsPerThread];
        uint8_t rvalid[kItemsPerThread];

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            rvalid[t] = 0u;
            const uint64_t idx = base + static_cast<uint64_t>(t) * kBlockThreads + tid;
            if (idx < row_end) {
                const uint32_t gid =
                    kSingleGroup ? 0u
                                 : (d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[idx]) : 0u);
                bool ok = true;
                if constexpr (!kSingleGroup) {
                    if (gid >= num_groups) ok = false;
                } else if (d_row_gids_or_null != nullptr) {
                    if (StreamLoadU32(&d_row_gids_or_null[idx]) == kInvalidGroupId) ok = false;
                }
                if (ok) {
                    const uint32_t r = d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[idx])
                                                         : static_cast<uint32_t>(idx);
                    if (RowPassesFilter(global_filter, lfilt, r)) {
                        uint64_t k0 = 0ULL;
                        uint64_t k1 = 0ULL;
                        uint64_t h64 = 0ULL;
                        if (ExtractFastDistinctItem<kMode, kSingleGroup>(ad, r, gid, k0, k1, h64,
                                                                         seg_hint)) {
                            if (super_mask == 0u ||
                                (static_cast<uint32_t>(h64 >> 48u) & super_mask) == super_id) {
                                const uint32_t p = static_cast<uint32_t>((h64 >> 55u) & p_mask);
                                rk0[t] = k0;
                                rk1[t] = k1;
                                rgid[t] = gid;
                                rrow[t] = r;
                                rpart[t] = static_cast<uint16_t>(p);
                                rloc[t] = atomicAdd(&s_tile_cnt[p], 1u);
                                rvalid[t] = 1u;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t off = 0u;
            for (uint32_t p = 0u; p < num_parts; ++p) {
                const uint32_t c = s_tile_cnt[p];
                s_tile_off[p] = off;
                s_gbase[p] = s_cur[p];
                s_cur[p] += c;
                off += c;
            }
            s_tile_off[num_parts] = off;
        }
        __syncthreads();

        const uint32_t tile_valid = s_tile_off[num_parts];
        if (tile_valid == 0u) continue;

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            if (rvalid[t] != 0u) {
                const uint32_t p = rpart[t];
                const uint32_t pos = s_tile_off[p] + rloc[t];
                s_buf_k0[pos] = rk0[t];
                if constexpr (kHasK1) s_buf_k1[pos] = rk1[t];
                if constexpr (kHasGid) s_buf_gid[pos] = rgid[t];
                if constexpr (kHasRow) s_buf_row[pos] = rrow[t];
                s_buf_part[pos] = static_cast<uint16_t>(p);
            }
        }
        __syncthreads();

        for (uint32_t j = tid; j < tile_valid; j += kBlockThreads) {
            const uint32_t p = s_buf_part[j];
            const uint32_t dst = s_gbase[p] + (j - s_tile_off[p]);
            d_out_k0[dst] = s_buf_k0[j];
            if constexpr (kHasK1) d_out_k1[dst] = s_buf_k1[j];
            if constexpr (kHasGid) d_out_gid[dst] = s_buf_gid[j];
            if constexpr (kHasRow) d_out_row[dst] = s_buf_row[j];
        }
        __syncthreads();
    }
}

template <int kMode, bool kSingleGroup>
__launch_bounds__(256, 4)
__global__ void FastDistBatchDedupKernel(
    GaggDeviceCol col, const uint64_t *d_part_k0, const uint64_t *d_part_k1,
    const uint32_t *d_part_gid, const uint32_t *d_part_row, const uint32_t *d_part_off,
    uint32_t part_start, uint32_t num_groups, uint64_t *d_batch_main, uint64_t *d_batch_v0,
    uint64_t *d_batch_v1, uint32_t *d_batch_srow, uint32_t *d_batch_sent, uint64_t part_ht_cap,
    uint64_t max_probe, uint64_t *d_counts_out, uint32_t *d_overflow) {
    (void)col;
    (void)d_part_k1;
    (void)d_part_gid;
    (void)d_part_row;
    (void)d_batch_v0;
    (void)d_batch_v1;
    (void)d_batch_srow;
    (void)d_batch_sent;

    const uint32_t b = blockIdx.y;
    const uint32_t p = part_start + b;
    const uint32_t p_begin = d_part_off[p];
    const uint32_t p_end = d_part_off[p + 1u];
    const uint64_t np = static_cast<uint64_t>(p_end - p_begin);
    if (np == 0ULL) return;

    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_gid[kSingleGroup ? 1u : kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const bool direct_smem = !kSingleGroup && (num_groups <= kBlockThreads);
    s_cnt[tid] = 0ULL;
    if constexpr (!kSingleGroup) s_gid[tid] = kInvalidGroupId;
    __syncthreads();

    const uint64_t base_off = static_cast<uint64_t>(b) * part_ht_cap;
    uint64_t *d_main = d_batch_main + base_off;
    uint64_t *d_v0 = (kMode != 0) ? (d_batch_v0 + base_off) : nullptr;
    uint64_t *d_v1 = (kMode == 2 || kMode == 3) ? (d_batch_v1 + base_off) : nullptr;
    uint32_t *d_srow = (kMode == 3 && !kSingleGroup) ? (d_batch_srow + base_off) : nullptr;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(np, row_begin, row_end);

    const uint64_t cap_mask = part_ht_cap - 1ULL;
    uint64_t local_single_new = 0ULL;
    uint32_t prev_out_gid = kInvalidGroupId;
    uint64_t prev_out_cnt = 0ULL;

    auto flush_gid_cnt = [&](uint32_t g, uint64_t c) {
        if (c == 0ULL) return;
        if (direct_smem) {
            AtomicAddU64(&s_cnt[g], c);
        } else {
            const uint32_t cs = (g ^ (g >> 8u)) & (kBlockThreads - 1u);
            uint32_t cg = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (cg == kInvalidGroupId) {
                const uint32_t pg = atomicCAS(&s_gid[cs], kInvalidGroupId, g);
                cg = (pg == kInvalidGroupId) ? g : pg;
            }
            if (cg == g) AtomicAddU64(&s_cnt[cs], c);
            else AtomicAddU64(&d_counts_out[g], c);
        }
    };
    auto emit_unique = [&](uint32_t g) {
        if constexpr (kSingleGroup) {
            ++local_single_new;
        } else if (g == prev_out_gid) {
            ++prev_out_cnt;
        } else {
            flush_gid_cnt(prev_out_gid, prev_out_cnt);
            prev_out_gid = g;
            prev_out_cnt = 1ULL;
        }
    };

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_gid = 0u;
    uint32_t prev_row = kEmptyRowId;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t li = row_begin + tid; li < row_end; li += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) {
            aborted = true;
            break;
        }
        const uint64_t gi = static_cast<uint64_t>(p_begin) + li;
        const uint64_t k0 = StreamLoadU64(&d_part_k0[gi]);
        const uint64_t k1 = (kMode == 2 || kMode == 3) ? StreamLoadU64(&d_part_k1[gi]) : 0ULL;
        const uint32_t gid =
            kSingleGroup ? 0u
                         : ((kMode == 0) ? static_cast<uint32_t>(k0 >> 32u)
                                         : StreamLoadU32(&d_part_gid[gi]));
        const uint32_t r = (kMode == 3) ? StreamLoadU32(&d_part_row[gi]) : 0u;

        if (has_prev && k0 == prev_k0 && (kMode < 2 || k1 == prev_k1) &&
            (kSingleGroup || kMode == 0 || gid == prev_gid)) {
            if constexpr (kMode != 3) {
                continue;
            } else if (r == prev_row || FastDistVarcharRowsEqual(col, prev_row, r)) {
                continue;
            }
        }
        has_prev = true;
        prev_k0 = k0;
        prev_k1 = k1;
        prev_gid = gid;
        prev_row = r;

        if constexpr (kMode == 0) {
            if (k0 == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_batch_sent[b]) == 0u) {
                    if (atomicCAS(&d_batch_sent[b], 0u, 1u) == 0u) emit_unique(gid);
                }
                continue;
            }
            uint64_t sl = SplitMix64(k0) & cap_mask;
            bool ok = false;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                const uint64_t cur = d_main[sl];
                if (cur == k0) {
                    ok = true;
                    break;
                }
                if (cur == kEmptyInlineKey) {
                    const uint64_t prev = AtomicCasU64(&d_main[sl], kEmptyInlineKey, k0);
                    if (prev == kEmptyInlineKey) {
                        emit_unique(gid);
                        ok = true;
                        break;
                    }
                    if (prev == k0) {
                        ok = true;
                        break;
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (!ok) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
        } else {
            uint64_t h64 = 0ULL;
            if constexpr (kMode == 1) {
                h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), SplitMix64(k0));
            } else if constexpr (kMode == 2) {
                h64 = CombineHash64(SplitMix64(k0), SplitMix64(k1));
                if constexpr (!kSingleGroup) {
                    h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), h64);
                }
            } else {
                h64 = k0;
                if constexpr (!kSingleGroup) {
                    h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), h64);
                }
            }
            if (h64 == 0ULL) h64 = 1ULL;
            const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
            const uint64_t desired_pending =
                (static_cast<uint64_t>(tag31) << 33u) |
                static_cast<uint64_t>(static_cast<uint32_t>(gi));
            const uint32_t ready_low = (kMode == 3 && kSingleGroup) ? r : gid;
            const uint64_t desired_ready =
                (static_cast<uint64_t>(tag31) << 33u) | (1ULL << 32u) |
                static_cast<uint64_t>(ready_low);

            uint64_t sl = h64 & cap_mask;
            bool ok = false;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t cur = AtomicLoadAcquireU64(&d_main[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_main[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_v0[sl] = k0;
                        if constexpr (kMode == 2 || kMode == 3) d_v1[sl] = k1;
                        if constexpr (kMode == 3 && !kSingleGroup) d_srow[sl] = r;
                        AtomicStoreReleaseU64(&d_main[sl], desired_ready);
                        emit_unique(gid);
                        ok = true;
                        break;
                    }
                    cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_main[sl])
                                                           : prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    const bool is_ready = (((cur >> 32u) & 1ULL) != 0ULL);
                    if (is_ready) {
                        const uint32_t clow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        if constexpr (kMode == 1) {
                            if (clow == gid &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_v0[sl]) == k0) {
                                ok = true;
                                break;
                            }
                        } else if constexpr (kMode == 2) {
                            if ((kSingleGroup || clow == gid) &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_v0[sl]) == k0 &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_v1[sl]) == k1) {
                                ok = true;
                                break;
                            }
                        } else {
                            if ((kSingleGroup || clow == gid) &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_v0[sl]) == k0 &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_v1[sl]) == k1) {
                                const uint32_t srow =
                                    kSingleGroup
                                        ? clow
                                        : *reinterpret_cast<const volatile uint32_t *>(&d_srow[sl]);
                                if (srow == r || FastDistVarcharRowsEqual(col, srow, r)) {
                                    ok = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        const uint32_t cgi = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        if constexpr (kMode == 1) {
                            if (d_part_gid[cgi] == gid && d_part_k0[cgi] == k0) {
                                ok = true;
                                break;
                            }
                        } else if constexpr (kMode == 2) {
                            if ((kSingleGroup || d_part_gid[cgi] == gid) &&
                                d_part_k0[cgi] == k0 && d_part_k1[cgi] == k1) {
                                ok = true;
                                break;
                            }
                        } else {
                            if ((kSingleGroup || d_part_gid[cgi] == gid) &&
                                d_part_k0[cgi] == k0 && d_part_k1[cgi] == k1) {
                                const uint32_t srow = d_part_row[cgi];
                                if (srow == r || FastDistVarcharRowsEqual(col, srow, r)) {
                                    ok = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (!ok) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
        }
    }

    if constexpr (!kSingleGroup) {
        if (!aborted) flush_gid_cnt(prev_out_gid, prev_out_cnt);
    } else {
        s_cnt[tid] = aborted ? 0ULL : local_single_new;
    }
    __syncthreads();

    if (*reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) return;
    if constexpr (kSingleGroup) {
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_cnt[tid] += s_cnt[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(&d_counts_out[0], s_cnt[0]);
    } else if (direct_smem) {
        if (tid < num_groups && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[tid], s_cnt[tid]);
    } else {
        const uint32_t g = s_gid[tid];
        if (g != kInvalidGroupId && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[g], s_cnt[tid]);
    }
}

// ---------------------------------------------------------------------------
// Host Orchestrator: Universal Single-Scatter P-Way L2-Partitioned Distinct
// ---------------------------------------------------------------------------

inline int32_t TryRunFastPartitionedDistinct(hipStream_t stream, uint8_t *h_meta,
                                             const GaggAggDesc &ad,
                                             const uint64_t *d_global_filter,
                                             const uint32_t *d_row_ids_or_null,
                                             const uint32_t *d_row_gids, uint64_t num_rows,
                                             uint64_t num_groups, uint64_t *d_counts_out,
                                             ScratchBudgetTracker &tracker, bool &done_out) {
    done_out = false;
    if (ad.distinct_tier_hint == TQEX_GAGG_DISTINCT_SORT_DEDUP || num_groups == 0ULL ||
        num_groups > kInvalidGroupId || num_rows < 16384ULL || num_rows >= kInvalidGroupId) {
        return TQEX_GAGG_OK;
    }

    const GaggDeviceCol &col = ad.val_col;
    const bool single_g = (num_groups == 1ULL);
    int mode = -1;
    if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
        mode = 0;
    } else if (col.is_flex_varchar == 2u) {
        mode = 0;
    } else if (col.dtype == TQEX_TCR_VARCHAR) {
        mode = 3;
    } else if (col.dtype == TQEX_TCR_I128) {
        if (col.is_flex_varchar != 0u || col.data == nullptr) return TQEX_GAGG_OK;
        mode = 2;
    } else if (col.is_flex_varchar == 0u && col.data != nullptr &&
               IsFixed64EncodableDType(col.dtype)) {
        mode = (single_g || CanPackDistinctValAsU32(col)) ? 0 : 1;
    } else {
        return TQEX_GAGG_OK;
    }

    const auto &prof = tqex_hw::GetGpuDeviceProfile(-1);
    const uint64_t l2_target = prof.L2PartitionTargetBytes();
    const uint32_t sm_cnt = std::max<uint32_t>(1u, prof.multiprocessor_count);

    size_t free_b = 0u;
    size_t total_b = 0u;
    uint64_t scratch_cap =
        (prof.total_vram_bytes > 0ULL) ? (prof.total_vram_bytes / 2ULL) : (2ULL << 30);
    if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u) {
        scratch_cap = prof.ScratchSoftCapBytes(static_cast<uint64_t>(free_b));
    }
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        scratch_cap = std::min<uint64_t>(scratch_cap, rem);
    }

    const bool has_k1 = (mode == 2 || mode == 3);
    const bool has_gid = (!single_g && mode != 0);
    const bool has_row = (mode == 3);
    const uint64_t item_bytes =
        sizeof(uint64_t) + (has_k1 ? sizeof(uint64_t) : 0ULL) +
        (has_gid ? sizeof(uint32_t) : 0ULL) + (has_row ? sizeof(uint32_t) : 0ULL);
    const uint64_t slot_bytes =
        (mode == 0) ? sizeof(uint64_t)
                    : ((mode == 1) ? (2ULL * sizeof(uint64_t))
                                   : ((mode == 2) ? (3ULL * sizeof(uint64_t))
                                                  : (3ULL * sizeof(uint64_t) +
                                                     (single_g ? 0ULL : sizeof(uint32_t)))));

    // Choose super-pass count S (1 on normal VRAM; 2..16 under tight VRAM budget).
    uint32_t num_super = 1u;
    while (num_super < 16u &&
           ((num_rows + num_super - 1ULL) / num_super) * item_bytes + (32ULL << 20) >
               (scratch_cap * 3ULL) / 4ULL) {
        num_super <<= 1u;
    }
    const uint64_t est_super_rows = (num_rows + num_super - 1ULL) / num_super;
    if (est_super_rows * item_bytes + (8ULL << 20) > scratch_cap ||
        (tracker.budget_bytes > 0ULL &&
         !tracker.CanReserve(est_super_rows * item_bytes + (8ULL << 20)))) {
        return TQEX_GAGG_OK;
    }

    // Choose dynamic partition count P in [16..512] so each partition's HT fits inside
    // l2_target / 4, enabling batch_cnt >= 4..8 concurrent L2-resident partitions per batch!
    uint32_t num_parts = kFastDistMinParts;
    const uint32_t max_parts_for_n =
        (est_super_rows >= 16000000ULL) ? kFastDistMaxParts
                                        : ((est_super_rows >= 2000000ULL) ? 256u : 128u);
    while (num_parts < max_parts_for_n) {
        const uint64_t est_np =
            std::max<uint64_t>(128ULL, (est_super_rows + num_parts - 1ULL) / num_parts);
        const uint64_t est_cap = NextPow2(est_np);
        if (est_cap * slot_bytes <= std::max<uint64_t>(l2_target / 4ULL, 512ULL << 10)) break;
        num_parts <<= 1u;
    }

    const uint32_t hist_blocks = std::min<uint32_t>(
        kFastDistMaxHistBlocks,
        std::min<uint32_t>(sm_cnt * 8u, std::max<uint32_t>(1u, GridBlocksFor(num_rows))));
    const size_t hist_len = static_cast<size_t>(num_parts) * static_cast<size_t>(hist_blocks);
    size_t scan_tmp = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(
            nullptr, scan_tmp, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), hist_len + 1u, nullptr))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    DeviceBuf d_part_off;
    DeviceBuf d_overflow;
    if (!d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker) ||
        !d_overflow.Alloc(sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_OK;
    }

    if (HipFail(hipMemsetAsync(d_counts_out, 0,
                               static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    auto dispatch_ms = [&](auto &&fn) {
        if (mode == 0) {
            if (single_g) fn(std::integral_constant<int, 0>{}, std::true_type{});
            else fn(std::integral_constant<int, 0>{}, std::false_type{});
        } else if (mode == 1) {
            fn(std::integral_constant<int, 1>{}, std::false_type{});
        } else if (mode == 2) {
            if (single_g) fn(std::integral_constant<int, 2>{}, std::true_type{});
            else fn(std::integral_constant<int, 2>{}, std::false_type{});
        } else {
            if (single_g) fn(std::integral_constant<int, 3>{}, std::true_type{});
            else fn(std::integral_constant<int, 3>{}, std::false_type{});
        }
    };
    auto dispatch_hist = [&](uint32_t super_mask, uint32_t super_id, uint32_t *d_hist) {
        dispatch_ms([&](auto mt, auto st) {
            FastDistHistogramKernel<decltype(mt)::value, decltype(st)::value>
                <<<hist_blocks, kBlockThreads, 0, stream>>>(
                    ad, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                    static_cast<uint32_t>(num_groups), num_parts, super_mask, super_id, d_hist);
        });
    };
    auto dispatch_scatter = [&](uint32_t super_mask, uint32_t super_id, const uint32_t *d_boff,
                                uint64_t *pk0, uint64_t *pk1, uint32_t *pgid, uint32_t *prow) {
        dispatch_ms([&](auto mt, auto st) {
            FastDistScatterKernel<decltype(mt)::value, decltype(st)::value>
                <<<hist_blocks, kBlockThreads, 0, stream>>>(
                    ad, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                    static_cast<uint32_t>(num_groups), num_parts, super_mask, super_id, d_boff,
                    pk0, pk1, pgid, prow);
        });
    };
    auto dispatch_dedup = [&](dim3 bgrid, const uint64_t *pk0, const uint64_t *pk1,
                              const uint32_t *pgid, const uint32_t *prow, uint32_t p_start,
                              uint64_t *bmain, uint64_t *bv0, uint64_t *bv1, uint32_t *bsrow,
                              uint32_t *bsent, uint64_t part_ht_cap, uint64_t max_probe) {
        dispatch_ms([&](auto mt, auto st) {
            FastDistBatchDedupKernel<decltype(mt)::value, decltype(st)::value>
                <<<bgrid, kBlockThreads, 0, stream>>>(
                    col, pk0, pk1, pgid, prow, d_part_off.As<uint32_t>(), p_start,
                    static_cast<uint32_t>(num_groups), bmain, bv0, bv1, bsrow, bsent, part_ht_cap,
                    max_probe, d_counts_out, d_overflow.As<uint32_t>());
        });
    };

    std::vector<uint32_t> h_part_off(num_parts + 1u, 0u);
    const uint32_t super_mask = num_super - 1u;

    for (uint32_t super_id = 0u; super_id < num_super; ++super_id) {
        DeviceBuf d_part_k0;
        DeviceBuf d_part_k1;
        DeviceBuf d_part_gid;
        DeviceBuf d_part_row;
        uint32_t total_passing = 0u;
        {
            DeviceBuf d_hist;
            DeviceBuf d_boff;
            DeviceBuf d_scan_tmp;
            if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
                !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
                !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker)) {
                (void)hipMemsetAsync(d_counts_out, 0,
                                     static_cast<size_t>(num_groups) * sizeof(uint64_t), stream);
                return TQEX_GAGG_OK;
            }
            if (HipFail(hipMemsetAsync(d_hist.As<uint32_t>() + hist_len, 0, sizeof(uint32_t),
                                       stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            dispatch_hist(super_mask, super_id, d_hist.As<uint32_t>());
            size_t st = d_scan_tmp.bytes;
            if (HipFail(hipGetLastError()) ||
                HipFail(tqex_tcr_prim::ExclusiveSum(d_scan_tmp.ptr, st, d_hist.As<uint32_t>(),
                                                    d_boff.As<uint32_t>(), hist_len + 1u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            FastDistExtractPartOffsetsKernel<<<(num_parts + 256u) / 256u, 256u, 0, stream>>>(
                d_boff.As<uint32_t>(), num_parts, hist_blocks, d_part_off.As<uint32_t>());
            const size_t poff_bytes = (num_parts + 1u) * sizeof(uint32_t);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_part_off.ptr, poff_bytes, hipMemcpyDeviceToHost,
                                       stream)) ||
                !FastDistSyncStream(stream)) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(h_part_off.data(), h_meta, poff_bytes);
            total_passing = h_part_off[num_parts];
            if (total_passing == 0u) continue;

            d_hist.Reset();
            d_scan_tmp.Reset();

            const size_t tp = static_cast<size_t>(total_passing);
            if (!d_part_k0.Alloc(tp * sizeof(uint64_t), &tracker) ||
                (has_k1 && !d_part_k1.Alloc(tp * sizeof(uint64_t), &tracker)) ||
                (has_gid && !d_part_gid.Alloc(tp * sizeof(uint32_t), &tracker)) ||
                (has_row && !d_part_row.Alloc(tp * sizeof(uint32_t), &tracker))) {
                (void)hipMemsetAsync(d_counts_out, 0,
                                     static_cast<size_t>(num_groups) * sizeof(uint64_t), stream);
                return TQEX_GAGG_OK;
            }
            dispatch_scatter(super_mask, super_id, d_boff.As<uint32_t>(), d_part_k0.As<uint64_t>(),
                             has_k1 ? d_part_k1.As<uint64_t>() : nullptr,
                             has_gid ? d_part_gid.As<uint32_t>() : nullptr,
                             has_row ? d_part_row.As<uint32_t>() : nullptr);
            if (HipFail(hipGetLastError()) || !FastDistSyncStream(stream)) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }

        uint32_t max_np = 0u;
        for (uint32_t p = 0u; p < num_parts; ++p) {
            const uint32_t np = h_part_off[p + 1u] - h_part_off[p];
            if (np > max_np) max_np = np;
        }
        const uint64_t max_ht_cap =
            NextPow2(std::max<uint64_t>(256ULL, static_cast<uint64_t>(max_np) * 2ULL));
        const uint64_t avg_np = std::max<uint64_t>(128ULL, total_passing / num_parts);
        // Compute largest power-of-two capacity <= l2_target / 4 so batch_cnt >= 4..8!
        uint64_t l2_quad_cap = 256ULL;
        const uint64_t l2_part_budget = std::max<uint64_t>(l2_target / 4ULL, 512ULL << 10);
        while ((l2_quad_cap << 1u) * slot_bytes <= l2_part_budget && l2_quad_cap < max_ht_cap) {
            l2_quad_cap <<= 1u;
        }
        uint64_t part_ht_cap = max_ht_cap;
        if (num_super == 1u) {
            // Start with an L2-friendly capacity targeting batch_cnt >= 4..8; on rare high-NDV
            // overflow we double cleanly up to max_ht_cap (up to 4 attempts).
            const uint64_t est_start =
                (mode == 3)
                    ? NextPow2(std::max<uint64_t>(256ULL, avg_np / 2ULL))
                    : NextPow2(std::max<uint64_t>(256ULL, avg_np));
            part_ht_cap = std::min<uint64_t>(max_ht_cap, std::min<uint64_t>(est_start, l2_quad_cap));
            if (part_ht_cap < 256ULL) part_ht_cap = 256ULL;
        } else if (max_np > 1048576u) {
            part_ht_cap = std::min<uint64_t>(max_ht_cap, NextPow2(avg_np * 2ULL));
        }

        // Backup counts before super_id retry only if super_id > 0 is needed; for single super-pass
        // zeroing d_counts_out on retry is trivial and exact.
        bool super_ok = false;
        const uint32_t max_attempts = (num_super == 1u) ? 4u : 2u;
        for (uint32_t attempt = 0u; attempt < max_attempts; ++attempt) {
            const uint64_t per_part_ws = part_ht_cap * slot_bytes;
            if (per_part_ws > scratch_cap / 2ULL) break;
            uint32_t batch_cnt = 1u;
            while ((batch_cnt << 1u) <= num_parts &&
                   static_cast<uint64_t>(batch_cnt << 1u) * per_part_ws <= l2_target) {
                batch_cnt <<= 1u;
            }
            while (batch_cnt > 1u &&
                   (static_cast<uint64_t>(batch_cnt) * per_part_ws > scratch_cap / 2ULL ||
                    (tracker.budget_bytes > 0ULL &&
                     !tracker.CanReserve(static_cast<uint64_t>(batch_cnt) * per_part_ws + 4096ULL)))) {
                batch_cnt >>= 1u;
            }
            const uint64_t total_slots = static_cast<uint64_t>(batch_cnt) * part_ht_cap;
            DeviceBuf d_bmain;
            DeviceBuf d_bv0;
            DeviceBuf d_bv1;
            DeviceBuf d_bsrow;
            DeviceBuf d_bsent;
            if (!d_bmain.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker) ||
                (mode != 0 &&
                 !d_bv0.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker)) ||
                ((mode == 2 || mode == 3) &&
                 !d_bv1.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker)) ||
                (mode == 3 && !single_g &&
                 !d_bsrow.Alloc(static_cast<size_t>(total_slots) * sizeof(uint32_t), &tracker)) ||
                (mode == 0 &&
                 !d_bsent.Alloc(static_cast<size_t>(batch_cnt) * sizeof(uint32_t), &tracker))) {
                break;
            }
            if (HipFail(hipMemsetAsync(d_overflow.ptr, 0, sizeof(uint32_t), stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (attempt > 0u) {
                if (num_super > 1u) break; // Never clobber earlier super-pass counts; fall back.
                if (HipFail(hipMemsetAsync(d_counts_out, 0,
                                           static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
            }

            const uint64_t max_probe =
                (part_ht_cap >= max_ht_cap) ? part_ht_cap : std::min<uint64_t>(part_ht_cap, 256ULL);
            const uint32_t blocks_per_part = std::max<uint32_t>(
                1u, std::min<uint32_t>(
                        (sm_cnt * 4u + batch_cnt - 1u) / batch_cnt,
                        std::max<uint32_t>(1u, GridBlocksFor(std::max<uint32_t>(1u, max_np)))));

            for (uint32_t p_start = 0u; p_start < num_parts; p_start += batch_cnt) {
                const uint32_t cur_b = std::min<uint32_t>(batch_cnt, num_parts - p_start);
                const uint64_t cur_slots = static_cast<uint64_t>(cur_b) * part_ht_cap;
                if (HipFail(hipMemsetAsync(d_bmain.ptr, 0xFF,
                                           static_cast<size_t>(cur_slots) * sizeof(uint64_t),
                                           stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                if (mode == 0 &&
                    HipFail(hipMemsetAsync(d_bsent.ptr, 0, static_cast<size_t>(cur_b) * sizeof(uint32_t),
                                           stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                const dim3 bgrid(blocks_per_part, cur_b, 1u);
                dispatch_dedup(bgrid, d_part_k0.As<uint64_t>(),
                               has_k1 ? d_part_k1.As<uint64_t>() : nullptr,
                               has_gid ? d_part_gid.As<uint32_t>() : nullptr,
                               has_row ? d_part_row.As<uint32_t>() : nullptr, p_start,
                               d_bmain.As<uint64_t>(), d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                               d_bv1.ptr ? d_bv1.As<uint64_t>() : nullptr,
                               d_bsrow.ptr ? d_bsrow.As<uint32_t>() : nullptr,
                               d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, part_ht_cap,
                               max_probe);
                if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            uint32_t ovf = 0u;
            if (HipFail(hipMemcpyAsync(h_meta, d_overflow.ptr, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !FastDistSyncStream(stream)) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&ovf, h_meta, sizeof(uint32_t));
            if (ovf == 0u) {
                super_ok = true;
                break;
            }
            if (part_ht_cap >= max_ht_cap) break;
            const uint64_t doubled = part_ht_cap << 1u;
            part_ht_cap = (doubled > part_ht_cap && doubled < max_ht_cap && attempt + 2u < max_attempts)
                              ? doubled
                              : max_ht_cap;
        }

        if (!super_ok) {
            if (HipFail(hipMemsetAsync(d_counts_out, 0,
                                       static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            return TQEX_GAGG_OK;
        }
    }

    done_out = true;
    return TQEX_GAGG_OK;
}

} // namespace
} // namespace tqex_gagg
