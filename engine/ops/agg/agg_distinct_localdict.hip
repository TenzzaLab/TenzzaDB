// SPDX-License-Identifier: Apache-2.0
// Tier-0b Filtered (G == 1) & Small-G (2 <= G <= 64) LocalDict Active-Entry COUNT(DISTINCT).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).

#include "ops/agg/agg_distinct_hash_helpers.hpp"

namespace tenzza::agg {
namespace {

// ---------------------------------------------------------------------------
// Tier-0b: Filtered (G == 1) & Small-G (2 <= G <= 64) LocalDict Active-Entry Dedup
// ---------------------------------------------------------------------------

template <bool kMultiGroup>
__global__ void DistinctMarkLocalDictActiveKernel(
    tenzza::storage::internal::VNativeColView vn, const uint32_t *d_ld_prefix,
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
    uint32_t cur_pfx_end = 0u;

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
            s = tenzza::storage::internal::FindVNativeSegDev(vn, r, row_in_seg);
            if (s == 0xFFFFFFFFu) continue;
            cur_s = s;
            cur_rs = vn.d_segs[s].row_start;
            cur_re = cur_rs + static_cast<uint64_t>(vn.d_segs[s].row_count);
            cur_pfx = d_ld_prefix[s];
            cur_pfx_end = d_ld_prefix[s + 1u];
        }
        if (cur_pfx >= cur_pfx_end) continue;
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
    tenzza::storage::internal::VNativeColView vn, const uint32_t *d_ld_prefix, uint32_t num_segs,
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
    bool cur_is_df = false;
    const uint32_t *cur_idx_buf = nullptr;
    const uint8_t *cur_seg_bytes = nullptr;
    const uint64_t *cur_sym = nullptr;
    const uint8_t *cur_slen = nullptr;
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
            cur_is_df =
                tenzza::storage::HasDictFsstSymtable(seg, vn.d_fsst_syms, vn.d_fsst_slens);
            if (cur_is_df) {
                const uint64_t fbase = static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL;
                cur_sym = vn.d_fsst_syms + fbase;
                cur_slen = vn.d_fsst_slens + fbase;
            } else {
                cur_sym = nullptr;
                cur_slen = nullptr;
            }
        }
        const uint32_t code = eid - cur_base;
        if (code == 0u || code >= cur_num_entries) continue;

        auto sp = tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
            code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf, cur_seg_bytes,
            cur_is_df);
        if (sp.is_null != 0u) continue;
        const bool is_fsst = (sp.is_fsst != 0u);
        const uint32_t dlen =
            is_fsst ? tenzza::tl::FsstMeasureLen(sp.ptr, 0u, sp.len, cur_slen) : sp.len;
        if (dlen == 0u) {
            if constexpr (kMultiGroup) {
                AtomicOrU64(d_empty_gmask, gmask);
            } else {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_ctrl[1]) == 0u) {
                    if (atomicCAS(&d_ctrl[1], 0u, 1u) == 0u) ++local_new;
                }
            }
            continue;
        }

        const uint64_t h64 =
            is_fsst ? tenzza::tl::FsstHashBytes64WithLen(sp.ptr, 0u, sp.len, cur_sym, cur_slen, dlen)
                    : FastHashBytes64Exact(sp.ptr, sp.len);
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
                    const uint64_t *csym = nullptr;
                    const uint8_t *cslen = nullptr;
                    const auto csp = ReadVNativeDictSpanByCodeWithSym(
                        vn, cs, ceid - d_ld_prefix[cs], csym, cslen);
                    if (csp.is_null == 0u) {
                        if (sp.is_fsst == 0u && csp.is_fsst == 0u) {
                            if (csp.len == dlen &&
                                tenzza::storage::internal::BytesEqUnaligned(csp.ptr, sp.ptr, dlen)) {
                                eq = true;
                            }
                        } else {
                            const uint32_t cdlen =
                                (csp.is_fsst != 0u)
                                    ? tenzza::tl::FsstMeasureLen(csp.ptr, 0u, csp.len, cslen)
                                    : csp.len;
                            if (cdlen == dlen &&
                                tenzza::tl::FsstCompareRow(sp, is_fsst ? cur_sym : nullptr,
                                                           is_fsst ? cur_slen : nullptr, csp, csym,
                                                           cslen) == 0) {
                                eq = true;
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

__global__ void DistinctPopcountBitsKernel(const uint32_t *__restrict__ d_bits, uint32_t num_words,
                                           uint64_t *d_counts_out) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t b0 = 0ULL, b1 = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(num_words), b0, b1);
    uint64_t loc = 0ULL;
    for (uint64_t w = b0 + tid; w < b1; w += kBlockThreads) {
        uint32_t v = StreamLoadU32(&d_bits[w]);
        if (w == 0ULL) v &= ~1u; // exclude code 0 (NULL) defensively
        loc += static_cast<uint64_t>(__popc(v));
    }
    s_cnt[tid] = loc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(d_counts_out, s_cnt[0]);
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
    if (d_empty_gmask != nullptr && blockIdx.x == 0u && tid == 0u) {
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
    tenzza::storage::internal::VNativeColView vn, const uint32_t *d_ld_prefix, uint32_t num_segs,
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
            tenzza::storage::internal::ReadVNativeSegRowDev(vn, seg_idx, r_in_seg, sym, slen);
        if (sp.is_null != 0u) return true;
        const uint64_t gmask = kMultiGroup ? (1ULL << gid) : 0ULL;
        const uint32_t dlen =
            (sp.is_fsst != 0u) ? tenzza::tl::FsstMeasureLen(sp.ptr, 0u, sp.len, slen) : sp.len;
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
            (sp.is_fsst != 0u) ? tenzza::tl::FsstHashBytes64WithLen(sp.ptr, 0u, sp.len, sym, slen, dlen)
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
                    const uint64_t *csym = nullptr;
                    const uint8_t *cslen = nullptr;
                    const auto csp = ReadVNativeDictSpanByCodeWithSym(
                        vn, cs, clow - d_ld_prefix[cs], csym, cslen);
                    if (csp.is_null == 0u) {
                        const uint32_t cdlen =
                            (csp.is_fsst != 0u)
                                ? tenzza::tl::FsstMeasureLen(csp.ptr, 0u, csp.len, cslen)
                                : csp.len;
                        if (cdlen == dlen) {
                            if (sp.is_fsst == 0u && csp.is_fsst == 0u) {
                                eq = tenzza::storage::internal::BytesEqUnaligned(csp.ptr, sp.ptr,
                                                                                 dlen);
                            } else {
                                eq = (tenzza::tl::FsstCompareRow(sp, sym, slen, csp, csym, cslen) ==
                                      0);
                            }
                        }
                    }
                } else {
                    const uint32_t crow = clow & ~kLocalDictNonLdFlag;
                    if (crow == r) {
                        eq = true;
                    } else {
                        uint32_t cr_in_seg = 0u;
                        const uint32_t cseg =
                            tenzza::storage::internal::FindVNativeSegDev(vn, crow, cr_in_seg);
                        if (cseg != 0xFFFFFFFFu) {
                            const uint64_t *csym = nullptr;
                            const uint8_t *cslen = nullptr;
                            const auto csp = tenzza::storage::internal::ReadVNativeSegRowDev(
                                vn, cseg, cr_in_seg, csym, cslen);
                            if (csp.is_null == 0u) {
                                const uint32_t cdlen =
                                    (csp.is_fsst != 0u)
                                        ? tenzza::tl::FsstMeasureLen(csp.ptr, 0u, csp.len, cslen)
                                        : csp.len;
                                if (cdlen == dlen) {
                                    if (sp.is_fsst == 0u && csp.is_fsst == 0u) {
                                        eq = tenzza::storage::internal::BytesEqUnaligned(
                                            csp.ptr, sp.ptr, dlen);
                                    } else {
                                        eq = (tenzza::tl::FsstCompareRow(sp, sym, slen, csp, csym,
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
            const uint32_t s = tenzza::storage::internal::FindVNativeSegDev(vn, r, r_in_seg);
            if (s == 0xFFFFFFFFu) continue;
            if (d_ld_prefix[s] < d_ld_prefix[s + 1u]) continue;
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

// ---------------------------------------------------------------------------
// L2-Resident Batched LocalDict Entry Dedup & Exact Canonical-ID Builder
// ---------------------------------------------------------------------------
// Mode 0: G==1 active bits; Mode 1: 2<=G<=64 64-bit gmask; Mode 2: wait-free canon IDs
constexpr uint32_t kLdPartMaxParts = 128u;



struct LdPartSegCur {
    uint32_t s = 0xFFFFFFFFu, base = 0u, end = 0u, num = 0u, empty = 0xFFFFFFFFu, blen = 0u;
    uint32_t eph_base = 0xFFFFFFFFu;
    bool is_df = false;
    const uint32_t *idx = nullptr;
    const uint8_t *bytes = nullptr;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;

    __device__ inline bool ReadHash(const tenzza::storage::internal::VNativeColView &vn,
                                    const uint32_t *d_ld_prefix, uint32_t num_segs,
                                    const uint64_t *d_eph_h64, const uint32_t *d_eph_seg_base,
                                    uint32_t eph_num_segs, uint32_t eid, bool need_len,
                                    uint64_t &h64_out, uint32_t &len_out, bool &is_empty_out) {
        is_empty_out = false;
        len_out = 0u;
        if (s == 0xFFFFFFFFu || eid < base || eid >= end) {
            s = (s != 0xFFFFFFFFu && s + 1u < num_segs && eid >= end && eid < d_ld_prefix[s + 2u])
                    ? (s + 1u) : FindLocalDictSegForEid(d_ld_prefix, num_segs, eid);
            base = d_ld_prefix[s]; end = d_ld_prefix[s + 1u];
            const auto &seg = vn.d_segs[s];
            num = seg.num_entries; empty = seg.empty_code; blen = seg.bytes_len;
            idx = vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr;
            bytes = vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr;
            eph_base = (d_eph_h64 != nullptr && s < eph_num_segs) ? d_eph_seg_base[s] : 0xFFFFFFFFu;
            is_df = tenzza::storage::HasDictFsstSymtable(seg, vn.d_fsst_syms, vn.d_fsst_slens);
            if (is_df) {
                const uint64_t fbase = static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL;
                sym = vn.d_fsst_syms + fbase;
                slen = vn.d_fsst_slens + fbase;
            } else {
                sym = nullptr;
                slen = nullptr;
            }
        }
        const uint32_t code = eid - base;
        if (code == 0u || code >= num) return false;
        if (code == empty) { is_empty_out = true; return true; }
        if (eph_base != 0xFFFFFFFFu && !need_len) { h64_out = d_eph_h64[eph_base + code]; return true; }
        const auto sp = tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
            code, num, empty, blen, idx, bytes, is_df);
        if (sp.is_null != 0u) return false;
        if (sp.len == 0u) { is_empty_out = true; return true; }
        if (sp.is_fsst != 0u) {
            const uint32_t dlen = tenzza::tl::FsstMeasureLen(sp.ptr, 0u, sp.len, slen);
            if (dlen == 0u) { is_empty_out = true; return true; }
            len_out = dlen;
            h64_out = (eph_base != 0xFFFFFFFFu)
                          ? d_eph_h64[eph_base + code]
                          : tenzza::tl::FsstHashBytes64WithLen(sp.ptr, 0u, sp.len, sym, slen, dlen);
            return true;
        }
        len_out = sp.len;
        h64_out = (eph_base != 0xFFFFFFFFu) ? d_eph_h64[eph_base + code] : FastHashBytes64Exact(sp.ptr, sp.len);
        return true;
    }
};

__device__ inline bool LdPartEntriesEqual(const tenzza::storage::internal::VNativeColView &vn,
                                          const uint32_t *d_ld_prefix, uint32_t num_segs,
                                          uint32_t ea, uint32_t eb) {
    if (ea == eb) return true;
    const bool an = ((ea & kLocalDictNonLdFlag) != 0u);
    const bool bn = ((eb & kLocalDictNonLdFlag) != 0u);
    const uint64_t *syma = nullptr, *symb = nullptr;
    const uint8_t *slena = nullptr, *slenb = nullptr;
    auto load_one = [&](uint32_t e, bool is_nld, const uint64_t *&sym, const uint8_t *&sl) {
        if (!is_nld) {
            const uint32_t s = FindLocalDictSegForEid(d_ld_prefix, num_segs, e);
            return ReadVNativeDictSpanByCodeWithSym(vn, s, e - d_ld_prefix[s], sym, sl);
        }
        uint32_t rseg = 0u;
        const uint32_t s =
            tenzza::storage::internal::FindVNativeSegDev(vn, e & ~kLocalDictNonLdFlag, rseg);
        if (s == 0xFFFFFFFFu) {
            tenzza::tl::VarcharNativeRowSpan z{}; z.is_null = 1u; return z;
        }
        return tenzza::storage::internal::ReadVNativeSegRowDev(vn, s, rseg, sym, sl);
    };
    const auto spa = load_one(ea, an, syma, slena);
    const auto spb = load_one(eb, bn, symb, slenb);
    if (spa.is_null != 0u || spb.is_null != 0u) return false;
    if (spa.is_fsst == 0u && spb.is_fsst == 0u) {
        return spa.len == spb.len &&
               (spa.len == 0u || tenzza::storage::internal::BytesEqUnaligned(spa.ptr, spb.ptr, spa.len));
    }
    const uint32_t la = (spa.is_fsst != 0u) ? tenzza::tl::FsstMeasureLen(spa.ptr, 0u, spa.len, slena) : spa.len;
    const uint32_t lb = (spb.is_fsst != 0u) ? tenzza::tl::FsstMeasureLen(spb.ptr, 0u, spb.len, slenb) : spb.len;
    return la == lb && (la == 0u || tenzza::tl::FsstCompareRow(spa, syma, slena, spb, symb, slenb) == 0);
}

template <int kMode, bool kIsScatter>
__global__ void LdPartHistScatterKernel(
    tenzza::storage::internal::VNativeColView vn, const uint32_t *d_ld_prefix, uint32_t num_segs,
    uint32_t total_entries, const uint32_t *d_active_bits, const uint64_t *d_entry_gmask,
    const GaggFlexVarcharRef *d_flex, uint32_t num_parts, uint32_t total_hist_cols,
    uint32_t *d_block_hist, const uint32_t *d_block_off, uint64_t *d_out_h0, uint32_t *d_out_eid,
    uint64_t *d_out_gmask, uint32_t *d_out_len, uint64_t *d_empty_gmask, uint32_t *d_ctrl,
    uint64_t *d_ld_canon_len) {
    (void)d_active_bits; (void)d_entry_gmask; (void)d_out_gmask; (void)d_out_len;
    (void)d_empty_gmask; (void)d_ctrl; (void)d_ld_canon_len; (void)d_block_hist; (void)d_block_off;
    const uint64_t *d_eph_h64 = (d_flex != nullptr) ? d_flex->d_ephemeral_dict_h64 : nullptr;
    const uint32_t *d_eph_seg_base = (d_eph_h64 != nullptr) ? d_flex->d_ephemeral_seg_dict_base : nullptr;
    const uint32_t eph_num_segs = (d_eph_h64 != nullptr) ? d_flex->ephemeral_num_segs : 0u;
    constexpr uint32_t kItems = 2u;
    constexpr uint32_t kTile = kBlockThreads * kItems;
    __shared__ uint32_t s_cur[kLdPartMaxParts];
    __shared__ uint32_t s_cnt[kIsScatter ? kLdPartMaxParts : 1u];
    __shared__ uint32_t s_off[kIsScatter ? (kLdPartMaxParts + 1u) : 1u];
    __shared__ uint32_t s_gbase[kIsScatter ? kLdPartMaxParts : 1u];
    __shared__ uint64_t s_h0[kIsScatter ? kTile : 1u];
    __shared__ uint32_t s_eid[kIsScatter ? kTile : 1u];
    __shared__ uint64_t s_gm[(kIsScatter && kMode == 1) ? kTile : 1u];
    __shared__ uint32_t s_len[(kIsScatter && kMode == 2) ? kTile : 1u];
    __shared__ uint8_t s_part[kIsScatter ? kTile : 1u];
    const uint32_t tid = threadIdx.x, p_mask = num_parts - 1u;
    if (tid < num_parts) {
        s_cur[tid] = kIsScatter ? d_block_off[static_cast<uint64_t>(tid) * total_hist_cols + blockIdx.x] : 0u;
    }
    __syncthreads();
    uint64_t eb = 0ULL, ee = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), eb, ee);
    LdPartSegCur cur{};
    if constexpr (!kIsScatter) {
        for (uint64_t e64 = eb + tid; e64 < ee; e64 += kBlockThreads) {
            const uint32_t eid = static_cast<uint32_t>(e64);
            uint64_t gmask = 0ULL;
            if constexpr (kMode == 1) { gmask = d_entry_gmask[eid]; if (gmask == 0ULL) continue; }
            else if constexpr (kMode == 0) { if (((d_active_bits[eid >> 5u] >> (eid & 31u)) & 1u) == 0u) continue; }
            uint64_t h64 = 0ULL; uint32_t slen = 0u; bool is_emp = false;
            if (!cur.ReadHash(vn, d_ld_prefix, num_segs, d_eph_h64, d_eph_seg_base, eph_num_segs,
                              eid, false, h64, slen, is_emp)) continue;
            if (is_emp) {
                if constexpr (kMode == 1) AtomicOrU64(d_empty_gmask, gmask);
                else if constexpr (kMode == 0) atomicOr(&d_ctrl[1], 1u);
                else d_ld_canon_len[eid] = (1ULL << 32u);
                continue;
            }
            atomicAdd(&s_cur[static_cast<uint32_t>((h64 >> 56u) & p_mask)], 1u);
        }
        __syncthreads();
        if (tid < num_parts) d_block_hist[static_cast<uint64_t>(tid) * total_hist_cols + blockIdx.x] = s_cur[tid];
        return;
    } else {
        for (uint64_t base = eb; base < ee; base += kTile) {
            if (tid < num_parts) s_cnt[tid] = 0u;
            __syncthreads();
            uint64_t rh0[kItems], rgm[kItems];
            uint32_t reid[kItems], rlen[kItems], rloc[kItems];
            uint8_t rpart[kItems], rval[kItems];
#pragma unroll
            for (uint32_t t = 0u; t < kItems; ++t) {
                rval[t] = 0u;
                const uint64_t e64 = base + static_cast<uint64_t>(t) * kBlockThreads + tid;
                if (e64 >= ee) continue;
                const uint32_t eid = static_cast<uint32_t>(e64);
                uint64_t gmask = 0ULL;
                if constexpr (kMode == 1) { gmask = d_entry_gmask[eid]; if (gmask == 0ULL) continue; }
                else if constexpr (kMode == 0) { if (((d_active_bits[eid >> 5u] >> (eid & 31u)) & 1u) == 0u) continue; }
                uint64_t h64 = 0ULL; uint32_t slen = 0u; bool is_emp = false;
                if (!cur.ReadHash(vn, d_ld_prefix, num_segs, d_eph_h64, d_eph_seg_base, eph_num_segs,
                                  eid, (kMode == 2), h64, slen, is_emp) || is_emp) continue;
                const uint32_t p = static_cast<uint32_t>((h64 >> 56u) & p_mask);
                rh0[t] = h64; reid[t] = eid; rgm[t] = gmask; rlen[t] = slen;
                rpart[t] = static_cast<uint8_t>(p);
                rloc[t] = atomicAdd(&s_cnt[p], 1u);
                rval[t] = 1u;
            }
            __syncthreads();
        if (tid == 0u) {
            uint32_t off = 0u;
            for (uint32_t p = 0u; p < num_parts; ++p) {
                const uint32_t c = s_cnt[p];
                s_off[p] = off; s_gbase[p] = s_cur[p]; s_cur[p] += c; off += c;
            }
            s_off[num_parts] = off;
        }
        __syncthreads();
        const uint32_t tv = s_off[num_parts];
        if (tv == 0u) continue;
#pragma unroll
        for (uint32_t t = 0u; t < kItems; ++t) {
            if (rval[t] == 0u) continue;
            const uint32_t pos = s_off[rpart[t]] + rloc[t];
            s_h0[pos] = rh0[t]; s_eid[pos] = reid[t]; s_part[pos] = rpart[t];
            if constexpr (kMode == 1) s_gm[pos] = rgm[t];
            if constexpr (kMode == 2) s_len[pos] = rlen[t];
        }
        __syncthreads();
        for (uint32_t j = tid; j < tv; j += kBlockThreads) {
            const uint32_t p = s_part[j], dst = s_gbase[p] + (j - s_off[p]);
            d_out_h0[dst] = s_h0[j]; d_out_eid[dst] = s_eid[j];
            if constexpr (kMode == 1) d_out_gmask[dst] = s_gm[j];
            if constexpr (kMode == 2) d_out_len[dst] = s_len[j];
        }
        __syncthreads();
        }
    }
}

template <bool kMultiGroup>
__global__ void LdNonLdPartHistScatterKernel(
    tenzza::storage::internal::VNativeColView vn, const uint64_t *global_filter,
    const uint64_t *local_filter, const uint32_t *d_row_ids_or_null,
    const uint32_t *d_row_gids_or_null, uint64_t num_rows, uint32_t num_groups, uint32_t num_parts,
    uint32_t hist_col_off, uint32_t total_hist_cols, uint32_t is_scatter, uint32_t *d_block_hist,
    const uint32_t *d_block_off, uint64_t *d_out_h0, uint32_t *d_out_eid, uint64_t *d_out_gmask,
    uint64_t *d_empty_gmask, uint32_t *d_ctrl) {
    (void)d_out_gmask; (void)d_empty_gmask; (void)d_ctrl;
    __shared__ uint32_t s_arr[kLdPartMaxParts];
    const uint32_t tid = threadIdx.x;
    const uint32_t p_mask = num_parts - 1u;
    if (tid < num_parts) {
        s_arr[tid] = is_scatter ? d_block_off[static_cast<uint64_t>(tid) * total_hist_cols +
                                              hist_col_off + blockIdx.x]
                                : 0u;
    }
    __syncthreads();
    uint64_t rb = 0ULL, re = 0ULL;
    ComputeBlockRowChunk(num_rows, rb, re);
    for (uint64_t i = rb + tid; i < re; i += kBlockThreads) {
        const uint32_t gid =
            kMultiGroup ? (d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u) : 0u;
        if constexpr (kMultiGroup) { if (gid >= num_groups) continue; }
        else if (d_row_gids_or_null != nullptr && StreamLoadU32(&d_row_gids_or_null[i]) == kInvalidGroupId) continue;
        const uint32_t r = d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, local_filter, r)) continue;
        uint32_t r_in_seg = 0u;
        const uint32_t seg_idx = tenzza::storage::internal::FindVNativeSegDev(vn, r, r_in_seg);
        if (seg_idx == 0xFFFFFFFFu) continue;
        const auto &seg_cur = vn.d_segs[seg_idx];
        const bool is_dict_seg =
            tenzza::storage::IsDecodableDictSeg(seg_cur, vn.d_fsst_syms, vn.d_fsst_slens);
        if (is_dict_seg) continue;
        const uint64_t *sym = nullptr; const uint8_t *slen = nullptr;
        const auto sp = tenzza::storage::internal::ReadVNativeSegRowDev(vn, seg_idx, r_in_seg, sym, slen);
        if (sp.is_null != 0u) continue;
        const uint32_t dlen =
            (sp.is_fsst != 0u) ? tenzza::tl::FsstMeasureLen(sp.ptr, 0u, sp.len, slen) : sp.len;
        if (dlen == 0u) {
            if (!is_scatter) {
                if constexpr (kMultiGroup) AtomicOrU64(d_empty_gmask, 1ULL << gid);
                else atomicOr(&d_ctrl[1], 1u);
            }
            continue;
        }
        const uint64_t h64 = (sp.is_fsst != 0u)
                                 ? tenzza::tl::FsstHashBytes64WithLen(sp.ptr, 0u, sp.len, sym, slen, dlen)
                                 : FastHashBytes64Exact(sp.ptr, sp.len);
        const uint32_t p = static_cast<uint32_t>((h64 >> 56u) & p_mask);
        if (!is_scatter) { atomicAdd(&s_arr[p], 1u); }
        else {
            const uint32_t dst = atomicAdd(&s_arr[p], 1u);
            d_out_h0[dst] = h64;
            d_out_eid[dst] = kLocalDictNonLdFlag | r;
            if constexpr (kMultiGroup) d_out_gmask[dst] = 1ULL << gid;
        }
    }
    __syncthreads();
    if (d_block_hist != nullptr && !is_scatter && tid < num_parts) {
        d_block_hist[static_cast<uint64_t>(tid) * total_hist_cols + hist_col_off + blockIdx.x] = s_arr[tid];
    }
}

template <int kMode>
__launch_bounds__(256, 4)
__global__ void LdPartBatchDedupKernel(
    tenzza::storage::internal::VNativeColView vn, const uint32_t *d_ld_prefix, uint32_t num_segs,
    const uint64_t *d_part_h0, const uint32_t *d_part_eid, const uint64_t *d_part_gmask,
    const uint32_t *d_part_len, const uint32_t *d_part_off, uint32_t part_start,
    uint64_t *d_batch_main, uint64_t *d_batch_gmask, uint64_t part_ht_cap, uint64_t max_probe,
    uint64_t *d_counts_out, uint64_t *d_ld_canon_len, uint32_t *d_ctrl) {
    (void)d_part_gmask; (void)d_part_len; (void)d_batch_gmask;
    (void)d_counts_out; (void)d_ld_canon_len;
    const uint32_t b = blockIdx.y, p = part_start + b;
    const uint32_t pb = d_part_off[p], pe = d_part_off[p + 1u];
    const uint64_t np = static_cast<uint64_t>(pe - pb);
    if (np == 0ULL) return;
    __shared__ uint64_t s_cnt[(kMode == 0) ? kBlockThreads : 1u];
    const uint32_t tid = threadIdx.x;
    uint64_t *d_main = d_batch_main + static_cast<uint64_t>(b) * part_ht_cap;
    uint64_t *d_gm = (kMode == 1) ? (d_batch_gmask + static_cast<uint64_t>(b) * part_ht_cap) : nullptr;
    const uint64_t cap_mask = part_ht_cap - 1ULL;
    uint64_t rb = 0ULL, re = 0ULL;
    ComputeBlockRowChunk(np, rb, re);
    uint64_t local_new = 0ULL;
    for (uint64_t li = rb + tid, iter = 0ULL; li < re; li += kBlockThreads, ++iter) {
        if ((iter & 15ULL) == 0ULL &&
            *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]) != 0u) break;
        const uint64_t gi = static_cast<uint64_t>(pb) + li, h64 = StreamLoadU64(&d_part_h0[gi]);
        const uint32_t eid = StreamLoadU32(&d_part_eid[gi]), tag32 = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t gmask = (kMode == 1) ? StreamLoadU64(&d_part_gmask[gi]) : 0ULL;
        const uint32_t my_len = (kMode == 2) ? StreamLoadU32(&d_part_len[gi]) : 0u;
        const uint64_t desired = (static_cast<uint64_t>(tag32) << 32u) | static_cast<uint64_t>(eid);
        uint64_t sl = h64 & cap_mask;
        bool ok = false;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            uint64_t cur = AtomicLoadAcquireU64(&d_main[sl]);
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_main[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    if constexpr (kMode == 0) ++local_new;
                    else if constexpr (kMode == 1) AtomicOrU64(&d_gm[sl], gmask);
                    else d_ld_canon_len[eid] = (static_cast<uint64_t>(eid + 2u) << 32u) | my_len;
                    ok = true; break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                const uint32_t ceid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                if (LdPartEntriesEqual(vn, d_ld_prefix, num_segs, ceid, eid)) {
                    if constexpr (kMode == 1) {
                        if ((*reinterpret_cast<const volatile uint64_t *>(&d_gm[sl]) & gmask) != gmask) {
                            AtomicOrU64(&d_gm[sl], gmask);
                        }
                    } else if constexpr (kMode == 2) {
                        d_ld_canon_len[eid] = (static_cast<uint64_t>(ceid + 2u) << 32u) | my_len;
                    }
                    ok = true; break;
                }
            }
            sl = (sl + 1ULL) & cap_mask;
        }
        if (!ok) { atomicOr(&d_ctrl[0], 1u); break; }
    }
    if constexpr (kMode == 0) {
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

template <int kMode>
inline int32_t RunLdPartitionedDedupImpl(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
    const tenzza::storage::internal::VNativeColView &vn_view, const uint32_t *d_ld_prefix,
    uint32_t num_segs, uint32_t total_entries, const uint32_t *d_active_bits,
    const uint64_t *d_entry_gmask, const uint64_t *d_global_filter, const uint64_t *lfilt,
    const uint32_t *d_row_ids_or_null, const uint32_t *d_row_gids, uint32_t num_non_ld_segs,
    uint64_t num_rows, uint64_t num_groups, uint64_t scratch_cap, uint64_t *d_counts_out,
    uint64_t *d_empty_gmask, uint32_t *d_ctrl, uint64_t *d_ld_canon_len,
    ScratchBudgetTracker &tracker, bool &ok_out) {
    ok_out = false;
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(-1);
    const uint64_t l2_target = prof.L2PartitionTargetBytes();
    const uint32_t sm_cnt = std::max<uint32_t>(1u, prof.multiprocessor_count);
    const uint32_t num_parts = (total_entries >= 4000000u) ? 128u : 64u;
    const uint32_t ld_blocks = std::min<uint32_t>(
        256u, std::min<uint32_t>(sm_cnt * 4u, std::max<uint32_t>(1u, GridBlocksFor(total_entries))));
    const bool has_nld = (kMode != 2 && num_non_ld_segs > 0u);
    const uint32_t nld_blocks =
        has_nld ? std::min<uint32_t>(256u, std::max<uint32_t>(1u, GridBlocksFor(num_rows))) : 0u;
    const uint32_t total_hcols = ld_blocks + nld_blocks;
    const size_t hist_len = static_cast<size_t>(num_parts) * total_hcols;
    const GaggFlexVarcharRef *d_flex = agg.val_col.d_flex;

    size_t scan_tmp = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_tmp, static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), hist_len + 1u, nullptr)))
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    DeviceBuf d_hist, d_boff, d_scan_tmp, d_part_off;
    if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
        !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
        !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker) ||
        !d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker)) return TENZZA_AGG_OK;
    if (HipFail(hipMemsetAsync(d_hist.As<uint32_t>() + hist_len, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_ctrl, 0, sizeof(uint32_t) * 2u, stream)) ||
        (kMode == 1 && HipFail(hipMemsetAsync(d_empty_gmask, 0, sizeof(uint64_t), stream))))
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    LdPartHistScatterKernel<kMode, false><<<ld_blocks, kBlockThreads, 0, stream>>>(
        vn_view, d_ld_prefix, num_segs, total_entries, d_active_bits, d_entry_gmask, d_flex,
        num_parts, total_hcols, d_hist.As<uint32_t>(), nullptr, nullptr, nullptr, nullptr, nullptr,
        d_empty_gmask, d_ctrl, d_ld_canon_len);
    if (has_nld) {
        LdNonLdPartHistScatterKernel<(kMode == 1)><<<nld_blocks, kBlockThreads, 0, stream>>>(
            vn_view, d_global_filter, lfilt, d_row_ids_or_null, d_row_gids, num_rows,
            static_cast<uint32_t>(num_groups), num_parts, ld_blocks, total_hcols, 0u,
            d_hist.As<uint32_t>(), nullptr, nullptr, nullptr, nullptr, d_empty_gmask, d_ctrl);
    }
    size_t st = d_scan_tmp.bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp.ptr, st, d_hist.As<uint32_t>(),
                                            d_boff.As<uint32_t>(), hist_len + 1u, stream)))
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    LaunchFastDistExtractPartOffsets(stream, 1u, d_boff.As<uint32_t>(), num_parts, total_hcols,
                                     d_part_off.As<uint32_t>());
    std::vector<uint32_t> h_poff(num_parts + 1u, 0u);
    uint32_t h_ctrl0[2] = {0u, 0u};
    const size_t poff_bytes = (num_parts + 1u) * sizeof(uint32_t);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_part_off.ptr, poff_bytes, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(h_meta + poff_bytes, d_ctrl, sizeof(h_ctrl0), hipMemcpyDeviceToHost, stream)) ||
        !FastDistSyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    std::memcpy(h_poff.data(), h_meta, poff_bytes);
    std::memcpy(h_ctrl0, h_meta + poff_bytes, sizeof(h_ctrl0));
    const uint32_t total_active = h_poff[num_parts];
    d_hist.Reset(); d_scan_tmp.Reset();

    if (total_active == 0u) {
        if constexpr (kMode == 0) {
            if (h_ctrl0[1] != 0u) {
                const uint64_t one = 1ULL;
                if (!StageH2DAsync(d_counts_out, &one, sizeof(uint64_t), stream) || !FastDistSyncStream(stream))
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        } else if constexpr (kMode == 1) {
            DistinctAccumGmaskCountsKernel<<<1u, kBlockThreads, 0, stream>>>(
                d_empty_gmask, 0ULL, d_empty_gmask, static_cast<uint32_t>(num_groups), d_counts_out);
            if (HipFail(hipGetLastError()) || !FastDistSyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        ok_out = true; return TENZZA_AGG_OK;
    }

    const size_t ta = static_cast<size_t>(total_active);
    const size_t item_b = sizeof(uint64_t) + sizeof(uint32_t) +
                          ((kMode == 1) ? sizeof(uint64_t) : ((kMode == 2) ? sizeof(uint32_t) : 0u));
    if (static_cast<uint64_t>(ta) * item_b + (8ULL << 20) > scratch_cap ||
        (tracker.budget_bytes > 0ULL && !tracker.CanReserve(static_cast<uint64_t>(ta) * item_b + (8ULL << 20))))
        return TENZZA_AGG_OK;
    DeviceBuf d_ph0, d_peid, d_pgm, d_plen, d_bmain, d_bgm;
    StreamSyncGuard ld_guard;
    if (!d_ph0.Alloc(ta * sizeof(uint64_t), &tracker) || !d_peid.Alloc(ta * sizeof(uint32_t), &tracker) ||
        (kMode == 1 && !d_pgm.Alloc(ta * sizeof(uint64_t), &tracker)) ||
        (kMode == 2 && !d_plen.Alloc(ta * sizeof(uint32_t), &tracker))) return TENZZA_AGG_OK;
    ld_guard.Arm(stream);

    LdPartHistScatterKernel<kMode, true><<<ld_blocks, kBlockThreads, 0, stream>>>(
        vn_view, d_ld_prefix, num_segs, total_entries, d_active_bits, d_entry_gmask, d_flex,
        num_parts, total_hcols, nullptr, d_boff.As<uint32_t>(), d_ph0.As<uint64_t>(),
        d_peid.As<uint32_t>(), d_pgm.ptr ? d_pgm.As<uint64_t>() : nullptr,
        d_plen.ptr ? d_plen.As<uint32_t>() : nullptr, nullptr, d_ctrl, d_ld_canon_len);
    if (has_nld) {
        LdNonLdPartHistScatterKernel<(kMode == 1)><<<nld_blocks, kBlockThreads, 0, stream>>>(
            vn_view, d_global_filter, lfilt, d_row_ids_or_null, d_row_gids, num_rows,
            static_cast<uint32_t>(num_groups), num_parts, ld_blocks, total_hcols, 1u, nullptr,
            d_boff.As<uint32_t>(), d_ph0.As<uint64_t>(), d_peid.As<uint32_t>(),
            d_pgm.ptr ? d_pgm.As<uint64_t>() : nullptr, nullptr, d_ctrl);
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    uint32_t max_np = 0u;
    for (uint32_t p = 0u; p < num_parts; ++p) max_np = std::max<uint32_t>(max_np, h_poff[p + 1u] - h_poff[p]);
    const uint64_t slot_b = (kMode == 1) ? (2ULL * sizeof(uint64_t)) : sizeof(uint64_t);
    const uint64_t max_cap = NextPow2(std::max<uint64_t>(256ULL, static_cast<uint64_t>(max_np) * 2ULL));
    const uint64_t avg_np = std::max<uint64_t>(128ULL, static_cast<uint64_t>(total_active) / num_parts);
    const uint64_t l2_quad = std::max<uint64_t>(l2_target / 4ULL, 512ULL << 10);
    uint64_t l2_cap = 256ULL;
    while ((l2_cap << 1u) * slot_b <= l2_quad && l2_cap < max_cap) l2_cap <<= 1u;
    uint64_t part_cap = std::max<uint64_t>(256ULL, std::min<uint64_t>(max_cap, std::min<uint64_t>(NextPow2(avg_np), l2_cap)));

    for (uint32_t attempt = 0u; attempt < 4u; ++attempt) {
        const uint64_t per_part_ws = part_cap * slot_b;
        uint32_t batch_cnt = 1u;
        while ((batch_cnt << 1u) <= num_parts && static_cast<uint64_t>(batch_cnt << 1u) * per_part_ws <= l2_target) batch_cnt <<= 1u;
        while (batch_cnt > 1u &&
               (static_cast<uint64_t>(batch_cnt) * per_part_ws > scratch_cap / 2ULL ||
                (tracker.budget_bytes > 0ULL && !tracker.CanReserve(static_cast<uint64_t>(batch_cnt) * per_part_ws + 4096ULL))))
            batch_cnt >>= 1u;
        const uint64_t total_slots = static_cast<uint64_t>(batch_cnt) * part_cap;
        d_bmain.Reset(); d_bgm.Reset();
        if (!d_bmain.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker) ||
            (kMode == 1 && !d_bgm.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker))) break;
        if (HipFail(hipMemsetAsync(d_ctrl, 0, sizeof(uint32_t), stream)) ||
            (kMode != 2 && HipFail(hipMemsetAsync(d_counts_out, 0, static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))))
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        const uint64_t max_probe = (part_cap >= max_cap) ? part_cap : std::min<uint64_t>(part_cap, 256ULL);
        const uint32_t bpp = std::max<uint32_t>(
            1u, std::min<uint32_t>((sm_cnt * 4u + batch_cnt - 1u) / batch_cnt,
                                   std::max<uint32_t>(1u, GridBlocksFor(std::max<uint32_t>(1u, max_np)))));
        for (uint32_t ps = 0u; ps < num_parts; ps += batch_cnt) {
            const uint32_t cur_b = std::min<uint32_t>(batch_cnt, num_parts - ps);
            const uint64_t cur_slots = static_cast<uint64_t>(cur_b) * part_cap;
            if (HipFail(hipMemsetAsync(d_bmain.ptr, 0xFF, static_cast<size_t>(cur_slots) * sizeof(uint64_t), stream)) ||
                (kMode == 1 && HipFail(hipMemsetAsync(d_bgm.ptr, 0, static_cast<size_t>(cur_slots) * sizeof(uint64_t), stream))))
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            LdPartBatchDedupKernel<kMode><<<dim3(bpp, cur_b, 1u), kBlockThreads, 0, stream>>>(
                vn_view, d_ld_prefix, num_segs, d_ph0.As<uint64_t>(), d_peid.As<uint32_t>(),
                d_pgm.ptr ? d_pgm.As<uint64_t>() : nullptr, d_plen.ptr ? d_plen.As<uint32_t>() : nullptr,
                d_part_off.As<uint32_t>(), ps, d_bmain.As<uint64_t>(),
                d_bgm.ptr ? d_bgm.As<uint64_t>() : nullptr, part_cap, max_probe, d_counts_out,
                d_ld_canon_len, d_ctrl);
            if constexpr (kMode == 1) {
                const uint32_t agrid = std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(cur_slots)));
                DistinctAccumGmaskCountsKernel<<<agrid, kBlockThreads, 0, stream>>>(
                    d_bgm.As<uint64_t>(), cur_slots, (ps == 0u) ? d_empty_gmask : nullptr,
                    static_cast<uint32_t>(num_groups), d_counts_out);
            }
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        uint32_t ovf = 0u;
        if (HipFail(hipMemcpyAsync(h_meta, d_ctrl, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
            !FastDistSyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        std::memcpy(&ovf, h_meta, sizeof(uint32_t));
        if (ovf == 0u) {
            if constexpr (kMode == 0) {
                if (h_ctrl0[1] != 0u) {
                    uint64_t c0 = 0ULL;
                    if (HipFail(hipMemcpyAsync(h_meta, d_counts_out, sizeof(uint64_t), hipMemcpyDeviceToHost, stream)) ||
                        !FastDistSyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    std::memcpy(&c0, h_meta, sizeof(uint64_t));
                    ++c0;
                    if (!StageH2DAsync(d_counts_out, &c0, sizeof(uint64_t), stream) || !FastDistSyncStream(stream))
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
            ld_guard.Disarm(); ok_out = true; return TENZZA_AGG_OK;
        }
        if (part_cap >= max_cap) break;
        part_cap = (attempt >= 2u) ? max_cap : std::min<uint64_t>(max_cap, part_cap << 1u);
    }
    return TENZZA_AGG_OK;
}

__global__ void DistinctSingleSegDfMultiGroupHashKernel(
    tenzza::storage::internal::VNativeColView vn, const uint64_t *global_filter,
    const uint64_t *local_filter, const uint32_t *d_row_ids_or_null,
    const uint32_t *d_row_gids_or_null, uint64_t num_rows, uint32_t num_groups,
    uint64_t *d_ht, uint64_t cap_mask, uint64_t max_probe, uint64_t *d_counts_out,
    uint32_t *d_ovf) {
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const auto seg = vn.d_segs[0];
    const auto sv = tenzza::storage::VNativeDictSegView::FromColView(vn, seg);
    uint64_t prev_key = 0ULL;
    uint32_t iter = 0u;
    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 31u) == 0u && *reinterpret_cast<const volatile uint32_t *>(d_ovf) != 0u) return;
        const uint32_t gid = d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u;
        if (gid >= num_groups) continue;
        const uint32_t r =
            d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, local_filter, r)) continue;
        uint32_t code = 0u;
        if (!sv.ReadCode(r, code) || code == 0u) continue;
        const uint64_t key = (static_cast<uint64_t>(gid) << 32u) | static_cast<uint64_t>(code);
        if (key == prev_key) continue;
        prev_key = key;
        uint64_t sl = SplitMix64(key) & cap_mask;
        bool ok = false;
        for (uint64_t p = 0ULL; p < max_probe; ++p) {
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&d_ht[sl]);
            if (cur == key) {
                ok = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t prev = AtomicCasU64(&d_ht[sl], 0ULL, key);
                if (prev == 0ULL) {
                    AtomicAddU64(&d_counts_out[gid], 1ULL);
                    ok = true;
                    break;
                }
                if (prev == key) {
                    ok = true;
                    break;
                }
            }
            sl = (sl + 1ULL) & cap_mask;
        }
        if (!ok) {
            atomicOr(d_ovf, 1u);
            return;
        }
    }
}

} // namespace

int32_t RunLdPartitionedDedupCanon(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
    const tenzza::storage::internal::VNativeColView &vn_view, const uint32_t *d_ld_prefix,
    uint32_t num_segs, uint32_t total_entries, uint64_t num_rows, uint64_t scratch_cap,
    uint32_t *d_ctrl, uint64_t *d_ld_canon_len, ScratchBudgetTracker &tracker, bool &ok_out) {
    return RunLdPartitionedDedupImpl<2>(
        stream, h_meta, agg, vn_view, d_ld_prefix, num_segs, total_entries, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, 0u, num_rows, 1ULL, scratch_cap, nullptr, nullptr,
        d_ctrl, d_ld_canon_len, tracker, ok_out);
}

int32_t TryRunLocalDictBitsetDistinct(hipStream_t stream, uint8_t *h_meta,
                                             const GaggAggDesc &agg,
                                             const uint64_t *d_global_filter,
                                             const uint32_t *d_row_ids_or_null,
                                             const uint32_t *d_row_gids, uint64_t num_rows,
                                             uint64_t num_groups, uint64_t *d_distinct_counts_out,
                                             ScratchBudgetTracker &tracker, bool &done_out) {
    done_out = false;
    if (num_groups == 0ULL || num_rows == 0ULL) return TENZZA_AGG_OK;
    if (agg.distinct_tier_hint == TENZZA_AGG_DISTINCT_SORT_DEDUP ||
        agg.val_transform != TENZZA_AGG_VAL_IDENTITY || agg.val_col.is_flex_varchar != 1u ||
        agg.host_vnative == nullptr || agg.host_vnative->num_segs == 0u ||
        agg.host_vnative->h_segs.size() != agg.host_vnative->num_segs) {
        return TENZZA_AGG_OK;
    }

    const auto *vn = agg.host_vnative;
    const bool is_single_unique_df = tenzza::storage::IsSingleSegDictFsst(*vn);
    if (num_groups > 64ULL) {
        if (!is_single_unique_df || num_groups > 0xFFFFFFFFULL || vn->h_segs[0].num_entries <= 1u) {
            return TENZZA_AGG_OK;
        }
        int32_t cur_dev = 0;
        if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev < 0) {
            (void)hipGetLastError();
            cur_dev = 0;
        }
        const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
        uint64_t eff_free = 0ULL;
        uint64_t scratch_cap = ComputeAggEffectiveFreeVram(cur_dev, prof, eff_free);
        if (eff_free == 0ULL) scratch_cap = 0ULL;
        if (tracker.budget_bytes > 0ULL) {
            const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                     ? (tracker.budget_bytes - tracker.current_bytes)
                                     : 0ULL;
            scratch_cap = std::min<uint64_t>(scratch_cap, rem);
        }
        const uint64_t est_pairs =
            std::min<uint64_t>(num_rows, std::max<uint64_t>(vn->h_segs[0].num_entries, num_groups));
        const uint64_t max_ht_cap = 134217728ULL;
        uint64_t ht_cap = std::clamp<uint64_t>(NextPow2(est_pairs * 2ULL), 1024ULL, max_ht_cap);
        while (ht_cap > 1024ULL &&
               (ht_cap * sizeof(uint64_t) + 4096ULL > scratch_cap ||
                (tracker.budget_bytes > 0ULL &&
                 !tracker.CanReserve(ht_cap * sizeof(uint64_t) + 4096ULL)))) {
            ht_cap >>= 1u;
        }
        if (ht_cap * sizeof(uint64_t) + 4096ULL > scratch_cap ||
            (tracker.budget_bytes > 0ULL &&
             !tracker.CanReserve(ht_cap * sizeof(uint64_t) + 4096ULL))) {
            return TENZZA_AGG_OK;
        }
        const auto vn_view = tenzza::storage::internal::MakeVNativeColView(*vn);
        const uint64_t *lfilt = agg.has_filter ? agg.filter_bits : nullptr;
        const uint32_t grid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
        DeviceBuf d_ovf;
        if (!d_ovf.Alloc(sizeof(uint32_t), &tracker)) return TENZZA_AGG_OK;
        bool launched_any = false;
        for (uint32_t attempt = 0u; attempt < 3u; ++attempt) {
            const uint64_t need_b = ht_cap * sizeof(uint64_t);
            if (need_b + 4096ULL > scratch_cap ||
                (tracker.budget_bytes > 0ULL && !tracker.CanReserve(need_b))) {
                break;
            }
            DeviceBuf d_ht;
            if (!d_ht.Alloc(static_cast<size_t>(need_b), &tracker)) break;
            if (HipFail(hipMemsetAsync(d_ht.ptr, 0, static_cast<size_t>(need_b), stream)) ||
                HipFail(hipMemsetAsync(d_ovf.ptr, 0, sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                       static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                       stream))) {
                (void)FastDistSyncStream(stream);
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            launched_any = true;
            const bool is_last_try = (ht_cap >= max_ht_cap) || (attempt == 2u);
            const uint64_t max_probe =
                is_last_try ? std::min<uint64_t>(512ULL, ht_cap)
                            : std::min<uint64_t>(256ULL, ht_cap);
            DistinctSingleSegDfMultiGroupHashKernel<<<grid, kBlockThreads, 0, stream>>>(
                vn_view, d_global_filter, lfilt, d_row_ids_or_null, d_row_gids, num_rows,
                static_cast<uint32_t>(num_groups), d_ht.As<uint64_t>(), ht_cap - 1ULL, max_probe,
                d_distinct_counts_out, d_ovf.As<uint32_t>());
            uint32_t h_ovf = 1u;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_ovf.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                       stream)) ||
                !FastDistSyncStream(stream)) {
                (void)FastDistSyncStream(stream);
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&h_ovf, h_meta, sizeof(uint32_t));
            if (h_ovf == 0u) {
                done_out = true;
                return TENZZA_AGG_OK;
            }
            if (ht_cap >= max_ht_cap) break;
            ht_cap = std::min<uint64_t>(max_ht_cap, ht_cap << 1u);
        }
        if (launched_any &&
            HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                   static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        return TENZZA_AGG_OK;
    }
    uint64_t total_entries = 0ULL;
    uint64_t non_ld_rows = 0ULL;
    std::vector<uint32_t> h_ld_prefix;
    std::vector<uint32_t> h_non_ld_segs;
    h_ld_prefix.reserve(static_cast<size_t>(vn->num_segs) + 1u);
    h_ld_prefix.push_back(0u);
    for (uint32_t s = 0u; s < vn->num_segs; ++s) {
        const auto &seg = vn->h_segs[s];
        const bool is_dict_seg =
            tenzza::storage::IsDecodableDictSeg(seg, vn->d_fsst_syms, vn->d_fsst_slens);
        if (is_dict_seg || is_single_unique_df) {
            if (total_entries > 0x7FFFFFFFULL - static_cast<uint64_t>(seg.num_entries)) {
                return TENZZA_AGG_OK;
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
        return TENZZA_AGG_OK;
    }
    if (has_non_ld && (num_rows >= 0x80000000ULL || non_ld_rows * 2ULL >= num_rows)) {
        return TENZZA_AGG_OK;
    }
    const bool multi_g = (num_groups > 1ULL);
    const uint64_t est_items =
        total_entries + (has_non_ld ? std::min<uint64_t>(non_ld_rows, 16777216ULL) : 0ULL);
    if (total_entries > 67108864ULL || est_items > 67108864ULL) return TENZZA_AGG_OK;
    if (!is_single_unique_df && (total_entries + non_ld_rows) * 2ULL >= num_rows &&
        num_rows >= 262144ULL) {
        return TENZZA_AGG_OK;
    }

    int32_t cur_dev = 0;
    if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev < 0) {
        (void)hipGetLastError();
        cur_dev = 0;
    }
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
    uint64_t eff_free = 0ULL;
    uint64_t scratch_cap = ComputeAggEffectiveFreeVram(cur_dev, prof, eff_free);
    if (eff_free == 0ULL) scratch_cap = 0ULL;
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
    if (is_single_unique_df) {
        if (fixed_need > scratch_cap ||
            (tracker.budget_bytes > 0ULL && !tracker.CanReserve(fixed_need))) {
            return TENZZA_AGG_OK;
        }
    } else {
        while (ht_cap > 256ULL &&
               (fixed_need + ht_cap * slot_bytes > scratch_cap ||
                (tracker.budget_bytes > 0ULL &&
                 !tracker.CanReserve(fixed_need + ht_cap * slot_bytes)))) {
            ht_cap >>= 1u;
        }
        if (fixed_need + ht_cap * slot_bytes > scratch_cap ||
            (tracker.budget_bytes > 0ULL && !tracker.CanReserve(fixed_need + ht_cap * slot_bytes))) {
            return TENZZA_AGG_OK;
        }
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
        return TENZZA_AGG_OK;
    }
    if (!StageH2DAsync(d_ld_prefix.ptr, h_ld_prefix.data(), pfx_bytes, stream) ||
        (has_non_ld && !StageH2DAsync(d_non_ld_segs.ptr, h_non_ld_segs.data(), nld_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_mark.ptr, 0, mark_bytes, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const auto vn_view = tenzza::storage::internal::MakeVNativeColView(*vn);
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
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    // Single-segment DICT_FSST has 1-to-1 globally unique non-NULL codes [1..num_entries-1]:
    // count active codes directly without any string hashing or hash-table deduplication!
    if (is_single_unique_df) {
        if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                   static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (total_entries > 1ULL) {
            if (multi_g) {
                const uint32_t agrid = std::min<uint32_t>(
                    kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries - 1ULL)));
                DistinctAccumGmaskCountsKernel<<<agrid, kBlockThreads, 0, stream>>>(
                    d_mark.As<uint64_t>() + 1, total_entries - 1ULL, nullptr,
                    static_cast<uint32_t>(num_groups), d_distinct_counts_out);
            } else {
                const uint32_t num_words = static_cast<uint32_t>((total_entries + 31ULL) >> 5u);
                const uint32_t pgrid = std::min<uint32_t>(
                    kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_words)));
                DistinctPopcountBitsKernel<<<pgrid, kBlockThreads, 0, stream>>>(
                    d_mark.As<uint32_t>(), num_words, d_distinct_counts_out);
            }
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (!FastDistSyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        done_out = true;
        return TENZZA_AGG_OK;
    }

    if (ht_cap * slot_bytes > prof.L2PartitionTargetBytes() * 2ULL && total_entries >= 262144ULL) {
        bool part_ok = false;
        const uint32_t te32 = static_cast<uint32_t>(total_entries);
        const uint32_t nld_n = static_cast<uint32_t>(h_non_ld_segs.size());
        const int32_t prc = multi_g
            ? RunLdPartitionedDedupImpl<1>(stream, h_meta, agg, vn_view, d_ld_prefix.As<uint32_t>(),
                vn->num_segs, te32, nullptr, d_mark.As<uint64_t>(), d_global_filter, lfilt,
                d_row_ids_or_null, d_row_gids, nld_n, num_rows, num_groups, scratch_cap,
                d_distinct_counts_out, d_empty_gmask.As<uint64_t>(), d_ctrl.As<uint32_t>(), nullptr,
                tracker, part_ok)
            : RunLdPartitionedDedupImpl<0>(stream, h_meta, agg, vn_view, d_ld_prefix.As<uint32_t>(),
                vn->num_segs, te32, d_mark.As<uint32_t>(), nullptr, d_global_filter, lfilt,
                d_row_ids_or_null, d_row_gids, nld_n, num_rows, 1ULL, scratch_cap,
                d_distinct_counts_out, nullptr, d_ctrl.As<uint32_t>(), nullptr, tracker, part_ok);
        if (prc != TENZZA_AGG_OK) return prc;
        if (part_ok) { done_out = true; return TENZZA_AGG_OK; }
    }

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
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
            done_out = true;
            return TENZZA_AGG_OK;
        }
        d_entries.Reset();
        d_slot_gmask.Reset();
        const uint64_t next_cap = ht_cap << 1u;
        if (next_cap <= ht_cap) break;
        ht_cap = next_cap;
    }
    if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                               static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_AGG_OK;
}

} // namespace tenzza::agg
