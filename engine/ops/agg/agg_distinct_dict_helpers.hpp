// SPDX-License-Identifier: Apache-2.0
// FSST-aware LocalDict + DICT_FSST dictionary entry deduplication helpers for
// GPU COUNT(DISTINCT). Included by engine/ops/agg/agg_distinct_tiers.hip.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

namespace tenzza::agg {

__device__ inline bool DistinctDictSpansEqualDev(const tenzza::tl::VarcharNativeRowSpan &spa,
                                                 const uint64_t *syma, const uint8_t *slena,
                                                 uint32_t dlen_a,
                                                 const tenzza::tl::VarcharNativeRowSpan &spb,
                                                 const uint64_t *symb, const uint8_t *slenb) {
    if (spa.is_null != 0u || spb.is_null != 0u) return false;
    if (spa.is_fsst == 0u && spb.is_fsst == 0u) {
        return spb.len == dlen_a &&
               (dlen_a == 0u || tenzza::storage::internal::BytesEqUnaligned(spa.ptr, spb.ptr, dlen_a));
    }
    const uint32_t dlen_b =
        (spb.is_fsst != 0u) ? tenzza::tl::FsstMeasureLen(spb.ptr, 0u, spb.len, slenb) : spb.len;
    if (dlen_b != dlen_a) return false;
    return (dlen_a == 0u) || (tenzza::tl::FsstCompareRow(spa, syma, slena, spb, symb, slenb) == 0);
}

// Tier-0 multi-segment LocalDict + DICT_FSST ungrouped COUNT(DISTINCT) directly over
// dictionary entries (code 1..num_entries-1 with d_local_weights > 0).
__global__ void DistinctLocalDictEntriesKernel(
    tenzza::storage::internal::VNativeColView vn, const uint32_t *d_local_weights,
    const uint32_t *d_ld_prefix, uint32_t num_segs, uint32_t total_entries, uint64_t *d_entries,
    uint64_t cap_mask, uint64_t max_probe, uint64_t *d_counts_out, uint32_t *d_ctrl) {
    // d_ctrl[0] = need_grow flag, d_ctrl[1] = empty-string "" seen flag
    __shared__ uint64_t s_cnt[kBlockThreads];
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
    uint64_t cur_weights_off = 0ULL;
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
        if (cur_s == 0xFFFFFFFFu || eid < cur_base || eid >= cur_end) {
            uint32_t s = 0u;
            if (cur_s != 0xFFFFFFFFu && cur_s + 1u < num_segs && eid >= cur_end &&
                eid < d_ld_prefix[cur_s + 2u]) {
                s = cur_s + 1u;
            } else {
                uint32_t lo = 0u;
                uint32_t hi = num_segs;
                while (lo + 1u < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (d_ld_prefix[mid] <= eid) lo = mid;
                    else hi = mid;
                }
                s = lo;
            }
            cur_s = s;
            cur_base = d_ld_prefix[s];
            cur_end = d_ld_prefix[s + 1u];
            const auto &seg = vn.d_segs[s];
            cur_num_entries = seg.num_entries;
            cur_empty_code = seg.empty_code;
            cur_bytes_len = seg.bytes_len;
            cur_weights_off = seg.weights_off;
            cur_idx_buf = vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr;
            cur_seg_bytes = vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr;
            cur_is_df = (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && seg.has_symtable != 0u &&
                         vn.d_fsst_syms != nullptr && vn.d_fsst_slens != nullptr);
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
        if (code == 0u || code >= cur_num_entries) continue; // code 0 is NULL
        if (d_local_weights[cur_weights_off + code] == 0u) continue; // unreferenced entry

        auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
            code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf, cur_seg_bytes);
        if (sp.is_null != 0u) continue;
        const bool is_fsst = cur_is_df && (sp.len > 0u);
        if (is_fsst) sp.is_fsst = 1u;
        const uint32_t dlen =
            is_fsst ? tenzza::tl::FsstMeasureLen(sp.ptr, 0u, sp.len, cur_slen) : sp.len;
        if (dlen == 0u) {
            if (*reinterpret_cast<const volatile uint32_t *>(&d_ctrl[1]) == 0u) {
                if (atomicCAS(&d_ctrl[1], 0u, 1u) == 0u) ++local_new;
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
            uint64_t cur = d_entries[sl];
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    ++local_new;
                    done = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                const uint32_t ceid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                if (ceid == eid) {
                    done = true;
                    break;
                }
                uint32_t cs = cur_s;
                if (ceid < cur_base || ceid >= cur_end) {
                    uint32_t lo = 0u;
                    uint32_t hi = num_segs;
                    while (lo + 1u < hi) {
                        const uint32_t mid = lo + ((hi - lo) >> 1u);
                        if (d_ld_prefix[mid] <= ceid) lo = mid;
                        else hi = mid;
                    }
                    cs = lo;
                }
                const uint32_t ccode = ceid - d_ld_prefix[cs];
                const uint64_t *csym = nullptr;
                const uint8_t *cslen = nullptr;
                const auto csp = ReadVNativeDictSpanByCodeWithSym(vn, cs, ccode, csym, cslen);
                if (DistinctDictSpansEqualDev(sp, is_fsst ? cur_sym : nullptr,
                                              is_fsst ? cur_slen : nullptr, dlen, csp, csym,
                                              cslen)) {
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

    s_cnt[tid] = local_new;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(&d_counts_out[0], s_cnt[0]);
}

} // namespace tenzza::agg
