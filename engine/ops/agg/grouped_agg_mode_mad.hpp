// SPDX-License-Identifier: Apache-2.0
// The quantile ranking and interpolation changes are licensed under LicenseRef-MITNAR-1.0.
// Pure native GPU Ungrouped Histogram-Select, Packed-Sort, Counting-Scatter,
// and Unified Multi-Quantile Batch Host Drivers.
// 100% AMD ROCm HIP + NVIDIA CUDA portable (pure __syncthreads(), wave32/wave64 safe).
#pragma once

#include "ops/agg/grouped_agg_quantile.hpp"

namespace tenzza::agg {
namespace {

// ---------------------------------------------------------------------------
// Ungrouped (G == 1) O(N) Multi-Quantile Radix Histogram-Select Host Driver
// ---------------------------------------------------------------------------

struct HistRankTarget {
    uint32_t rank;
    uint64_t prefix;
    uint32_t rank_offset;
    uint32_t bucket_cnt;
    uint64_t resolved_key;
    bool resolved;
};

inline int32_t EvalUngroupedNumericQuantilesHistSelect(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids_or_null, uint64_t num_rows,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker) {
    const uint64_t *agg_filter = ad.has_filter ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

    uint32_t initial_bits = 64u;
    switch (ad.val_col.dtype) {
    case TENZZA_DTYPE_BOOL:
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:   initial_bits = 8u; break;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:  initial_bits = 16u; break;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:  initial_bits = 32u; break;
    default:            initial_bits = 64u; break;
    }
    const uint32_t shift0 = (initial_bits > 11u) ? (initial_bits - 11u) : 0u;

    DeviceBuf d_pass0(stream), d_ref_hist(stream);
    if (!d_pass0.Alloc(sizeof(QuantileHistPass0Out), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    StreamSyncGuard sync_guard;
    sync_guard.Arm(stream);

    QuantileHistPass0Out init_p0{};
    init_p0.cnt = 0ULL;
    init_p0.min_key = ~0ULL;
    init_p0.max_key = 0ULL;
    if (HipFail(hipMemsetAsync(d_pass0.ptr, 0, sizeof(QuantileHistPass0Out), stream)) ||
        !StageH2DAsync(d_pass0.ptr, &init_p0, sizeof(uint64_t) * 3u, stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    ExtQuantileHistPass0Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, aggs.global_filter, agg_filter, d_row_gids_or_null, num_rows, shift0,
        d_pass0.As<QuantileHistPass0Out>());

    QuantileHistPass0Out h_p0{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_p0, d_pass0.ptr, sizeof(QuantileHistPass0Out),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (h_p0.cnt == 0ULL) {
        sync_guard.Disarm();
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t idx = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, 1ULL, &destinations[idx], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[idx] = true;
        }
        return TENZZA_AGG_OK;
    }

    const uint32_t vcnt = static_cast<uint32_t>(h_p0.cnt);
    std::vector<HistRankTarget> targets;
    targets.reserve(static_cast<size_t>(q_count) * 2u);
    uint32_t q_lo_t[TENZZA_AGG_MAX_AGGS]{};
    uint32_t q_hi_t[TENZZA_AGG_MAX_AGGS]{};
    double q_frac[TENZZA_AGG_MAX_AGGS]{};

    auto add_target = [&](uint32_t rank) -> uint32_t {
        for (uint32_t t = 0u; t < static_cast<uint32_t>(targets.size()); ++t) {
            if (targets[t].rank == rank) return t;
        }
        targets.push_back(HistRankTarget{rank, 0ULL, 0u, vcnt, 0ULL, false});
        return static_cast<uint32_t>(targets.size() - 1u);
    };

    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        if (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_DISC) {
            const uint32_t r0 = tenzza::common::quantile::Index(vcnt, es);
            const uint32_t t0 = add_target(r0);
            q_lo_t[qi] = t0;
            q_hi_t[qi] = t0;
            q_frac[qi] = 0.0;
        } else {
            uint32_t lo_i = 0u;
            uint32_t hi_i = 0u;
            double frac = 0.0;
            ComputeQuantileContBounds(vcnt, es.quantile_q, es.quantile_desc, lo_i, hi_i, frac);
            q_lo_t[qi] = add_target(lo_i);
            q_hi_t[qi] = add_target(hi_i);
            q_frac[qi] = frac;
        }
    }

    uint32_t cur_shift = shift0;
    uint64_t cur_prefix_mask = (shift0 >= 64u) ? 0ULL : (~0ULL << shift0);

    if (h_p0.min_key == h_p0.max_key) {
        for (auto &t : targets) {
            t.resolved_key = h_p0.min_key;
            t.resolved = true;
        }
    } else {
        // Check if all elements share leading bits below shift0 (e.g. narrow range inside I64/F64).
        const uint32_t diff_bits = QuantileHighestBitPos64(h_p0.min_key ^ h_p0.max_key);
        if (shift0 >= diff_bits) {
            cur_shift = diff_bits;
            cur_prefix_mask = (diff_bits >= 64u) ? 0ULL : (~0ULL << diff_bits);
            const uint64_t common_prefix = h_p0.min_key & cur_prefix_mask;
            for (auto &t : targets) {
                t.prefix = common_prefix;
                t.rank_offset = 0u;
                t.bucket_cnt = vcnt;
            }
        } else {
            // Resolve Pass-0 histogram buckets for every target.
            for (auto &t : targets) {
                uint32_t acc = 0u;
                for (uint32_t b = 0u; b < kQuantileHistBins11; ++b) {
                    const uint32_t c = h_p0.hist[b];
                    if (c == 0u) continue;
                    if (t.rank < acc + c) {
                        t.prefix = static_cast<uint64_t>(b) << shift0;
                        t.rank_offset = acc;
                        t.bucket_cnt = c;
                        if (shift0 == 0u) {
                            t.resolved_key = t.prefix;
                            t.resolved = true;
                        }
                        break;
                    }
                    acc += c;
                }
            }
        }
    }

    // Refine remaining unresolved targets via O(N) radix histogram passes until either
    // cur_shift == 0 OR total active candidates <= kQuantileEarlyCompactMax (65,536).
    while (cur_shift > 0u) {
        // Deduplicate unresolved prefixes and compute total candidate rows.
        std::vector<uint64_t> uniq_pref;
        std::vector<uint32_t> uniq_cnt;
        uint64_t total_cands = 0ULL;
        for (const auto &t : targets) {
            if (t.resolved) continue;
            bool found = false;
            for (size_t u = 0u; u < uniq_pref.size(); ++u) {
                if (uniq_pref[u] == t.prefix) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                uniq_pref.push_back(t.prefix);
                uniq_cnt.push_back(t.bucket_cnt);
                total_cands += static_cast<uint64_t>(t.bucket_cnt);
            }
        }
        if (uniq_pref.empty()) break;

        if (total_cands <= static_cast<uint64_t>(kQuantileEarlyCompactMax)) {
            // Early exit: compact ONLY the <= 65,536 matching keys and radix-sort in L2!
            std::sort(uniq_pref.begin(), uniq_pref.end());
            QuantileCompactSet cset{};
            cset.count = static_cast<uint32_t>(uniq_pref.size());
            cset.prefix_mask = cur_prefix_mask;
            std::vector<uint32_t> pref_start(uniq_pref.size(), 0u);
            uint32_t run_off = 0u;
            for (size_t u = 0u; u < uniq_pref.size(); ++u) {
                cset.prefixes[u] = uniq_pref[u];
                pref_start[u] = run_off;
                uint32_t cnt_u = 0u;
                for (const auto &t : targets) {
                    if (!t.resolved && t.prefix == uniq_pref[u]) {
                        cnt_u = t.bucket_cnt;
                        break;
                    }
                }
                run_off += cnt_u;
            }
            const uint32_t cap = run_off;
            DeviceBuf d_cands(stream), d_sorted(stream), d_cnt(stream), d_sort_tmp(stream);
            size_t stmp_bytes = 0u;
            int ksel = 0;
            if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer(
                    nullptr, stmp_bytes, static_cast<uint64_t *>(nullptr),
                    static_cast<uint64_t *>(nullptr), ksel, cap, false, 0u, 64u, nullptr))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (!d_cands.Alloc(static_cast<size_t>(cap) * sizeof(uint64_t), &tracker) ||
                !d_sorted.Alloc(static_cast<size_t>(cap) * sizeof(uint64_t), &tracker) ||
                !d_cnt.Alloc(sizeof(uint32_t), &tracker) ||
                !d_sort_tmp.Alloc(std::max<size_t>(kScratchAlign, stmp_bytes), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            ExtQuantileCompactCandidatesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, aggs.global_filter, agg_filter, d_row_gids_or_null, num_rows, cset,
                d_cands.As<uint64_t>(), cap, d_cnt.As<uint32_t>());
            size_t run_tmp = d_sort_tmp.bytes;
            ksel = 0;
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer(
                    d_sort_tmp.ptr, run_tmp, d_cands.As<uint64_t>(), d_sorted.As<uint64_t>(), ksel,
                    cap, false, 0u, 64u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const void *d_sorted_ptr = (ksel == 0) ? d_cands.ptr : d_sorted.ptr;
            std::vector<uint64_t> h_sorted(cap);
            if (HipFail(hipMemcpyAsync(h_sorted.data(), d_sorted_ptr,
                                       static_cast<size_t>(cap) * sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            for (auto &t : targets) {
                if (t.resolved) continue;
                size_t u = 0u;
                while (u < uniq_pref.size() && uniq_pref[u] != t.prefix) ++u;
                const uint32_t idx = pref_start[u] + (t.rank - t.rank_offset);
                t.resolved_key = h_sorted[idx];
                t.resolved = true;
            }
            break;
        }

        // Histogram refinement pass: 11-bit (2048-bin) if 1 unique prefix, else 8-bit (256-bin) per prefix.
        if (uniq_pref.size() == 1u) {
            const uint32_t step_bits = (cur_shift > 11u) ? 11u : cur_shift;
            const uint32_t next_shift = cur_shift - step_bits;
            const uint32_t num_bins = 1u << step_bits;
            const uint32_t bin_mask = num_bins - 1u;
            const size_t hbytes = static_cast<size_t>(num_bins) * sizeof(uint32_t);
            if (d_ref_hist.bytes < hbytes && !d_ref_hist.Alloc(hbytes, &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemsetAsync(d_ref_hist.ptr, 0, hbytes, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            ExtQuantileHistRefine11Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, aggs.global_filter, agg_filter, d_row_gids_or_null, num_rows,
                cur_prefix_mask, uniq_pref[0], next_shift, bin_mask, d_ref_hist.As<uint32_t>());
            std::vector<uint32_t> h_hist(num_bins);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_hist.data(), d_ref_hist.ptr, hbytes,
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            for (auto &t : targets) {
                if (t.resolved) continue;
                uint32_t acc = t.rank_offset;
                for (uint32_t b = 0u; b < num_bins; ++b) {
                    const uint32_t c = h_hist[b];
                    if (c == 0u) continue;
                    if (t.rank < acc + c) {
                        t.prefix |= (static_cast<uint64_t>(b) << next_shift);
                        t.rank_offset = acc;
                        t.bucket_cnt = c;
                        if (next_shift == 0u) {
                            t.resolved_key = t.prefix;
                            t.resolved = true;
                        }
                        break;
                    }
                    acc += c;
                }
            }
            cur_shift = next_shift;
            cur_prefix_mask = (cur_shift >= 64u) ? 0ULL : (~0ULL << cur_shift);
        } else {
            const uint32_t step_bits = (cur_shift > 8u) ? 8u : cur_shift;
            const uint32_t next_shift = cur_shift - step_bits;
            const uint32_t num_bins = 1u << step_bits;
            const uint32_t bin_mask = num_bins - 1u;

            // Process up to 16 active prefixes per pass (<= 16 KiB SMEM).
            std::vector<uint8_t> target_updated(targets.size(), 0u);
            for (size_t base_u = 0u; base_u < uniq_pref.size();
                 base_u += kQuantileMaxMultiPrefix) {
                const uint32_t chunk_u = static_cast<uint32_t>(
                    std::min<size_t>(kQuantileMaxMultiPrefix, uniq_pref.size() - base_u));
                QuantilePrefixSet pset{};
                pset.count = chunk_u;
                pset.prefix_mask = cur_prefix_mask;
                for (uint32_t u = 0u; u < chunk_u; ++u) pset.prefixes[u] = uniq_pref[base_u + u];

                const size_t hbytes =
                    static_cast<size_t>(chunk_u) * static_cast<size_t>(num_bins) * sizeof(uint32_t);
                if (d_ref_hist.bytes < hbytes && !d_ref_hist.Alloc(hbytes, &tracker)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
                if (HipFail(hipMemsetAsync(d_ref_hist.ptr, 0, hbytes, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                ExtQuantileHistRefineMulti8Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    ad.val_col, aggs.global_filter, agg_filter, d_row_gids_or_null, num_rows, pset,
                    next_shift, bin_mask, d_ref_hist.As<uint32_t>());
                std::vector<uint32_t> h_hists(static_cast<size_t>(chunk_u) * num_bins);
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(h_hists.data(), d_ref_hist.ptr, hbytes,
                                           hipMemcpyDeviceToHost, stream)) ||
                    !SyncExtStream(stream)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                for (size_t ti = 0u; ti < targets.size(); ++ti) {
                    auto &t = targets[ti];
                    if (t.resolved || target_updated[ti] != 0u) continue;
                    int32_t match_u = -1;
                    for (uint32_t u = 0u; u < chunk_u; ++u) {
                        if (t.prefix == pset.prefixes[u]) {
                            match_u = static_cast<int32_t>(u);
                            break;
                        }
                    }
                    if (match_u < 0) continue;
                    target_updated[ti] = 1u;
                    const uint32_t *hist_u =
                        h_hists.data() + static_cast<size_t>(match_u) * num_bins;
                    uint32_t acc = t.rank_offset;
                    for (uint32_t b = 0u; b < num_bins; ++b) {
                        const uint32_t c = hist_u[b];
                        if (c == 0u) continue;
                        if (t.rank < acc + c) {
                            t.prefix |= (static_cast<uint64_t>(b) << next_shift);
                            t.rank_offset = acc;
                            t.bucket_cnt = c;
                            if (next_shift == 0u) {
                                t.resolved_key = t.prefix;
                                t.resolved = true;
                            }
                            break;
                        }
                        acc += c;
                    }
                }
            }
            cur_shift = next_shift;
            cur_prefix_mask = (cur_shift >= 64u) ? 0ULL : (~0ULL << cur_shift);
        }
    }

    // Write ALL Q exact outputs on device in 1 tiny 1-block kernel (exact DuckDB decode/interp).
    UngroupedQuantileWriteBatch wbatch{};
    wbatch.count = q_count;
    wbatch.src_dtype = ad.val_col.dtype;
    bool check_date = false;
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        TenzzaColumnView &dst = destinations[orig];
        check_date |= tenzza::common::quantile::IsDate(ext_specs[orig]);
        wbatch.items[qi] = UngroupedQuantileWriteItem{
            dst.d_data,
            dst.d_valid_bits,
            dst.dtype,
            (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? uint8_t{1u} : uint8_t{0u},
            ext_specs[orig],
            targets[q_lo_t[qi]].resolved_key,
            targets[q_hi_t[qi]].resolved_key,
            q_frac[qi]};
    }
    // The pass-zero histogram is dead once all target ranks are known.
    auto *status = d_pass0.As<uint32_t>();
    if (check_date && HipFail(hipMemsetAsync(status, 0, sizeof(uint32_t), stream)))
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    ExtWriteUngroupedQuantilesKernel<<<1u, 32u, 0, stream>>>(wbatch, status);
    if (HipFail(hipGetLastError()) ||
        (check_date && HipFail(hipMemcpyAsync(h_meta, status, sizeof(uint32_t), hipMemcpyDeviceToHost, stream))) ||
        !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    sync_guard.Disarm();
    if (check_date) {
        uint32_t flag = 0u;
        std::memcpy(&flag, h_meta, sizeof(flag));
        if (flag & kInvalidDateEndpoint) return TENZZA_AGG_ERR_INVALID_ARG;
    }

    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        destinations[orig].row_count = 1ULL;
        destinations[orig].has_nulls = 0u;
        finished[orig] = true;
    }
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// Fast Single-Sort Packed Composite-Key Quantiles for Multi-Group (G > 64)
// ---------------------------------------------------------------------------

template <typename KeyT>
inline hipError_t QuantileRadixSortKeysBits(void *d_temp, size_t &temp_bytes,
                                            const KeyT *d_keys_in, KeyT *d_keys_out,
                                            size_t num_items, unsigned int end_bit,
                                            hipStream_t stream) {
    int ksel = 0;
    KeyT *keys_0 = const_cast<KeyT *>(d_keys_in);
    const hipError_t rc = tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer(
        d_temp, temp_bytes, keys_0, d_keys_out, ksel, num_items, false, 0u, end_bit, stream);
    if (d_temp != nullptr && rc == hipSuccess && num_items > 0u && ksel == 0 &&
        d_keys_out != nullptr && keys_0 != nullptr && d_keys_out != keys_0) {
        return hipMemcpyAsync(d_keys_out, keys_0, num_items * sizeof(KeyT),
                              hipMemcpyDeviceToDevice, stream);
    }
    return rc;
}

template <typename PackedT, uint32_t kValShift>
__launch_bounds__(256, 4)
__global__ void ExtPackCompositeQuantileKeysKernel(GaggDeviceCol val_col,
                                                   const uint64_t *agg_filter,
                                                   const uint32_t *d_row_gids, uint64_t num_rows,
                                                   uint32_t num_groups, PackedT *d_out,
                                                   uint32_t *d_cnt) {
    constexpr uint64_t kValMask = (kValShift == 16u) ? 0xFFFFULL : 0xFFFFFFFFULL;
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;

    const uint32_t tid = threadIdx.x;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        const uint64_t r = base + tid;
        uint32_t keep = 0u;
        PackedT pk = 0;
        if (r < row_end) {
            const uint32_t gid = StreamLoadU32(&d_row_gids[r]);
            if (gid < num_groups && (agg_filter == nullptr || RowIsValid(agg_filter, r)) &&
                ColRowValidFixed(val_col, r)) {
                const uint64_t ord = EncodeSignPreservingOrderKey64Fixed(val_col, r) & kValMask;
                pk = (static_cast<PackedT>(gid) << kValShift) | static_cast<PackedT>(ord);
                keep = 1u;
            }
        }
        const uint32_t pos = BlockCompactAlloc256(keep, d_cnt, s_scan, s_chunk, s_base);
        if (keep != 0u) d_out[pos] = pk;
    }
}

template <typename PackedT, uint32_t kValShift>
__global__ void ExtFindPackedGroupRangesKernel(const PackedT *d_sorted, uint32_t vcnt,
                                               uint32_t *d_grp_start, uint32_t *d_grp_end) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<uint64_t>(vcnt); i += stride) {
        const uint32_t g = static_cast<uint32_t>(d_sorted[i] >> kValShift);
        if (i == 0ULL || g != static_cast<uint32_t>(d_sorted[i - 1ULL] >> kValShift)) {
            d_grp_start[g] = static_cast<uint32_t>(i);
        }
        if (i + 1ULL == static_cast<uint64_t>(vcnt) ||
            g != static_cast<uint32_t>(d_sorted[i + 1ULL] >> kValShift)) {
            d_grp_end[g] = static_cast<uint32_t>(i + 1ULL);
        }
    }
}

template <typename PackedT, uint32_t kValShift>
__global__ void ExtFinalizeQuantilePackedKernel(const PackedT *d_sorted,
                                                const uint32_t *d_grp_start,
                                                const uint32_t *d_grp_end, uint64_t out_groups,
                                                int32_t src_dtype, uint8_t is_cont, TenzzaAggExtSpec spec, void *dst_data, int32_t dst_dtype,
                                                uint64_t *dst_valid, uint32_t *d_any_null) {
    constexpr uint64_t kValMask = (kValShift == 16u) ? 0xFFFFULL : 0xFFFFFFFFULL;
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const uint32_t start = d_grp_start[g];
            const uint32_t end = d_grp_end[g];
            const uint32_t n = (end > start) ? (end - start) : 0u;
            if (n == 0u) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
            } else if (is_cont == 0u) {
                const uint32_t idx = tenzza::common::quantile::Index(n, spec);
                const uint64_t k = static_cast<uint64_t>(d_sorted[start + idx]) & kValMask;
                WriteDecodedValueConverted(dst_data, dst_dtype, g, src_dtype, k);
                vf = 1u;
            } else {
                uint32_t lo_i = 0u, hi_i = 0u;
                double frac = 0.0;
                ComputeQuantileContBounds(n, spec.quantile_q, spec.quantile_desc, lo_i, hi_i, frac);
                const uint64_t k_lo = static_cast<uint64_t>(d_sorted[start + lo_i]) & kValMask;
                const uint64_t k_hi = static_cast<uint64_t>(d_sorted[start + hi_i]) & kValMask;
                WriteQuantileCont64(dst_data, dst_dtype, g, src_dtype, k_lo, k_hi, frac,
                                    spec, d_any_null);
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

template <typename PackedT, uint32_t kValShift>
inline int32_t TryEvalGroupedQuantilesPackedSort(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids, uint64_t num_rows, uint64_t out_groups,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker,
    bool &handled_out) {
    handled_out = false;
    if (num_rows == 0ULL || num_rows > 0xFFFFFFFFULL || out_groups <= 64ULL) return TENZZA_AGG_OK;
    const unsigned int end_bit = std::min<unsigned int>(
        static_cast<unsigned int>(sizeof(PackedT) * 8u),
        kValShift + static_cast<unsigned int>(QuantileBitsForCount(out_groups)));

    size_t rtmp_est = 0u;
    int ksel_est = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<PackedT>(
            nullptr, rtmp_est, static_cast<PackedT *>(nullptr), static_cast<PackedT *>(nullptr),
            ksel_est, static_cast<size_t>(num_rows), false, 0u, end_bit, nullptr))) {
        return TENZZA_AGG_OK;
    }
    const uint64_t need_bytes = static_cast<uint64_t>(num_rows) * sizeof(PackedT) * 2ULL +
                                static_cast<uint64_t>(rtmp_est) +
                                out_groups * 2ULL * sizeof(uint32_t) + (16ULL << 20);
    int32_t cur_dev = 0;
    if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev < 0) {
        (void)hipGetLastError();
        cur_dev = 0;
    }
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
    uint64_t eff_free = 0ULL;
    (void)ComputeAggEffectiveFreeVram(cur_dev, prof, eff_free);
    const uint64_t min_res = std::min<uint64_t>(prof.ScratchReserveBytes(), 512ULL << 20);
    uint64_t soft_cap = (eff_free > min_res) ? (eff_free - min_res) : 0ULL;
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        soft_cap = std::min<uint64_t>(soft_cap, rem);
    }
    if (need_bytes > soft_cap || (tracker.budget_bytes > 0ULL && !tracker.CanReserve(need_bytes))) {
        return TENZZA_AGG_OK;
    }

    DeviceBuf d_in(stream), d_cnt(stream), d_out(stream), d_rtmp(stream), d_grp_start(stream),
        d_grp_end(stream), d_any_nulls(stream);
    StreamSyncGuard sync_guard;
    if (!d_in.Alloc(static_cast<size_t>(num_rows) * sizeof(PackedT), &tracker) ||
        !d_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }
    sync_guard.Arm(stream);

    if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint64_t *agg_filter = ad.has_filter ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    ExtPackCompositeQuantileKeysKernel<PackedT, kValShift><<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, agg_filter, d_row_gids, num_rows, static_cast<uint32_t>(out_groups),
        d_in.As<PackedT>(), d_cnt.As<uint32_t>());
    uint32_t vcnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
    d_cnt.Reset();

    if (vcnt == 0u) {
        sync_guard.Disarm();
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, out_groups, &destinations[orig], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[orig] = true;
        }
        handled_out = true;
        return TENZZA_AGG_OK;
    }

    size_t rtmp_bytes = 0u;
    int ksel = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<PackedT>(
            nullptr, rtmp_bytes, static_cast<PackedT *>(nullptr), static_cast<PackedT *>(nullptr),
            ksel, static_cast<size_t>(vcnt), false, 0u, end_bit, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const size_t g = static_cast<size_t>(out_groups);
    if (!d_out.Alloc(static_cast<size_t>(vcnt) * sizeof(PackedT), &tracker) ||
        !d_rtmp.Alloc(std::max<size_t>(kScratchAlign, rtmp_bytes), &tracker) ||
        !d_grp_start.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_grp_end.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }
    size_t run_rtmp = d_rtmp.bytes;
    ksel = 0;
    if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<PackedT>(
            d_rtmp.ptr, run_rtmp, d_in.As<PackedT>(), d_out.As<PackedT>(), ksel,
            static_cast<size_t>(vcnt), false, 0u, end_bit, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const PackedT *d_sorted_packed = (ksel == 0) ? d_in.As<PackedT>() : d_out.As<PackedT>();
    if (HipFail(hipMemsetAsync(d_grp_start.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_grp_end.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t fgrid = std::max<uint32_t>(1u, GridBlocksFor(vcnt));
    ExtFindPackedGroupRangesKernel<PackedT, kValShift><<<fgrid, kBlockThreads, 0, stream>>>(
        d_sorted_packed, vcnt, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        TenzzaColumnView &dst = destinations[orig];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        ExtFinalizeQuantilePackedKernel<PackedT, kValShift><<<ggrid, kBlockThreads, 0, stream>>>(
            d_sorted_packed, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(), out_groups,
            ad.val_col.dtype, is_cont, es, dst.d_data, dst.dtype,
            dst.d_valid_bits, d_any_nulls.As<uint32_t>() + qi);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint32_t h_nulls[TENZZA_AGG_MAX_AGGS]{};
    if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                               static_cast<size_t>(q_count) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(h_nulls, h_meta, static_cast<size_t>(q_count) * sizeof(uint32_t));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        destinations[orig].row_count = out_groups;
        if (h_nulls[qi] & kInvalidDateEndpoint) return TENZZA_AGG_ERR_INVALID_ARG;
        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
        finished[orig] = true;
    }
    handled_out = true;
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// Grouped (G > 1) 1-Pass Counting-Scatter + SMEM Bitonic / Async Radix Driver
// ---------------------------------------------------------------------------

template <typename KeyT, uint32_t kSmemLimit>
inline int32_t EvalGroupedNumericQuantilesCountingScatter(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids, uint64_t num_rows, uint64_t out_groups,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker) {
    if (d_row_gids != nullptr && out_groups > 64ULL && num_rows > 0ULL &&
        num_rows <= 0xFFFFFFFFULL) {
        const int32_t vdt = ad.val_col.dtype;
        const bool fits_u16 = (vdt == TENZZA_DTYPE_BOOL || vdt == TENZZA_DTYPE_I8 || vdt == TENZZA_DTYPE_U8 ||
                               vdt == TENZZA_DTYPE_I16 || vdt == TENZZA_DTYPE_U16);
        bool packed_handled = false;
        int32_t prc = TENZZA_AGG_OK;
        if (fits_u16 && out_groups <= 65536ULL) {
            prc = TryEvalGroupedQuantilesPackedSort<uint32_t, 16u>(
                stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids, num_rows,
                out_groups, destinations, finished, tracker, packed_handled);
        } else if (Is32BitOrNarrowerDType(vdt) && out_groups <= 0xFFFFFFULL) {
            prc = TryEvalGroupedQuantilesPackedSort<uint64_t, 32u>(
                stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids, num_rows,
                out_groups, destinations, finished, tracker, packed_handled);
        }
        if (prc != TENZZA_AGG_OK || packed_handled) return prc;
    }

    const uint64_t *agg_filter = ad.has_filter ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    const size_t g = static_cast<size_t>(out_groups);

    size_t scan_tmp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_tmp_bytes,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), g, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    DeviceBuf d_grp_cnt(stream), d_grp_start(stream), d_grp_cursor(stream), d_scan_tmp(stream),
        d_stats(stream), d_keys(stream), d_any_nulls(stream);
    if (!d_grp_cnt.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_grp_start.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_grp_cursor.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp_bytes), &tracker) ||
        !d_stats.Alloc(sizeof(QuantileGroupStats), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    StreamSyncGuard sync_guard;
    sync_guard.Arm(stream);

    if (HipFail(hipMemsetAsync(d_grp_cnt.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_stats.ptr, 0, sizeof(QuantileGroupStats), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Pass 1: Count valid rows per gid with SMEM combiner.
    ExtQuantileCountByGidKernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, agg_filter, d_row_gids, num_rows, out_groups, d_grp_cnt.As<uint32_t>());
    size_t run_scan_tmp = d_scan_tmp.bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp.ptr, run_scan_tmp, d_grp_cnt.As<uint32_t>(),
                                            d_grp_start.As<uint32_t>(), g, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    ExtQuantileGroupStatsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        d_grp_cnt.As<uint32_t>(), d_grp_start.As<uint32_t>(), out_groups, kSmemLimit,
        d_grp_cursor.As<uint32_t>(), d_stats.As<QuantileGroupStats>());

    QuantileGroupStats stats{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_stats.ptr, sizeof(stats), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&stats, h_meta, sizeof(stats));
    d_scan_tmp.Reset();

    if (stats.total_vcnt == 0u) {
        sync_guard.Disarm();
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, out_groups, &destinations[orig], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[orig] = true;
        }
        return TENZZA_AGG_OK;
    }

    // Pass 3: 1-pass scatter into contiguous per-group slices d_keys[0..total_vcnt-1].
    if (!d_keys.Alloc(static_cast<size_t>(stats.total_vcnt) * sizeof(KeyT), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (out_groups <= static_cast<uint64_t>(kQuantileGroupCombSlots)) {
        ExtQuantileScatterSmallGKernel<KeyT><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids, num_rows, static_cast<uint32_t>(out_groups),
            d_grp_cursor.As<uint32_t>(), d_keys.As<KeyT>());
    } else {
        ExtQuantileScatterGeneralKernel<KeyT><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids, num_rows, out_groups, d_grp_cursor.As<uint32_t>(),
            d_keys.As<KeyT>());
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    d_grp_cursor.Reset();

    // Pass 4A: Sort all groups with len <= kSmemLimit in-place via SMEM bitonic sort.
    if (stats.num_large_groups < out_groups) {
        const uint32_t bgrid =
            static_cast<uint32_t>(std::min<uint64_t>(kMaxGridBlocks, out_groups));
        ExtQuantileBitonicSortGroupsKernel<KeyT, kSmemLimit>
            <<<bgrid, kBlockThreads, 0, stream>>>(
                d_keys.As<KeyT>(), d_grp_start.As<uint32_t>(), d_grp_cnt.As<uint32_t>(),
                out_groups);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Pass 4B: Sort any large groups (len > kSmemLimit).
    if (stats.num_large_groups > 0u) {
        if (stats.num_large_groups <= kQuantileMaxAsyncLargeGroups) {
            // Async per-group RadixSortKeys using ONE reusable slice buffer (zero host syncs between groups!).
            DeviceBuf d_large_desc(stream), d_large_cnt(stream);
            if (!d_large_desc.Alloc(
                    static_cast<size_t>(stats.num_large_groups) * sizeof(LargeGroupDesc),
                    &tracker) ||
                !d_large_cnt.Alloc(sizeof(uint32_t), &tracker) ||
                HipFail(hipMemsetAsync(d_large_cnt.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            ExtCollectLargeGroupsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                d_grp_start.As<uint32_t>(), d_grp_cnt.As<uint32_t>(), out_groups, kSmemLimit,
                d_large_desc.As<LargeGroupDesc>(), stats.num_large_groups,
                d_large_cnt.As<uint32_t>());
            std::vector<LargeGroupDesc> h_large(stats.num_large_groups);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_large.data(), d_large_desc.ptr,
                                       h_large.size() * sizeof(LargeGroupDesc),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            d_large_desc.Reset();
            d_large_cnt.Reset();

            constexpr unsigned int kKeyBits = static_cast<unsigned int>(sizeof(KeyT) * 8u);
            size_t rtmp_bytes = 0u;
            int ksel_est = 0;
            if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<KeyT>(
                    nullptr, rtmp_bytes, static_cast<KeyT *>(nullptr), static_cast<KeyT *>(nullptr),
                    ksel_est, stats.max_grp_cnt, false, 0u, kKeyBits, nullptr))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            DeviceBuf d_slice_out(stream), d_rtmp(stream);
            if (!d_slice_out.Alloc(static_cast<size_t>(stats.max_grp_cnt) * sizeof(KeyT),
                                   &tracker) ||
                !d_rtmp.Alloc(std::max<size_t>(kScratchAlign, rtmp_bytes), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            for (const auto &lg : h_large) {
                size_t run_rtmp = d_rtmp.bytes;
                int ksel = 0;
                KeyT *slice_ptr = d_keys.As<KeyT>() + lg.start;
                if (HipFail(tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer<KeyT>(
                        d_rtmp.ptr, run_rtmp, slice_ptr, d_slice_out.As<KeyT>(), ksel, lg.len,
                        false, 0u, kKeyBits, stream)) ||
                    (ksel != 0 &&
                     HipFail(hipMemcpyAsync(slice_ptr, d_slice_out.ptr,
                                            static_cast<size_t>(lg.len) * sizeof(KeyT),
                                            hipMemcpyDeviceToDevice, stream)))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        } else {
            // Many large groups (> 512): sort ONLY large-group rows via RadixSortPairs + narrow gid pass.
            const size_t lr = static_cast<size_t>(stats.large_rows);
            const unsigned int gid_end_bit =
                static_cast<unsigned int>(QuantileBitsForCount(out_groups));
            constexpr unsigned int kKeyBits = static_cast<unsigned int>(sizeof(KeyT) * 8u);
            size_t t1 = 0u;
            size_t t2 = 0u;
            int ksel1 = 0, vsel1 = 0, ksel2 = 0, vsel2 = 0;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<KeyT, uint32_t>(
                    nullptr, t1, static_cast<KeyT *>(nullptr), static_cast<KeyT *>(nullptr),
                    static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), ksel1,
                    vsel1, lr, false, 0u, kKeyBits, nullptr)) ||
                HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint32_t, KeyT>(
                    nullptr, t2, static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                    static_cast<KeyT *>(nullptr), static_cast<KeyT *>(nullptr), ksel2, vsel2, lr,
                    false, 0u, gid_end_bit, nullptr))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            DeviceBuf d_lg_gids_a(stream), d_lg_gids_b(stream), d_lg_keys_a(stream),
                d_lg_keys_b(stream), d_rtmp(stream), d_cur(stream), d_lbase(stream);
            if (!d_lg_gids_a.Alloc(lr * sizeof(uint32_t), &tracker) ||
                !d_lg_gids_b.Alloc(lr * sizeof(uint32_t), &tracker) ||
                !d_lg_keys_a.Alloc(lr * sizeof(KeyT), &tracker) ||
                !d_lg_keys_b.Alloc(lr * sizeof(KeyT), &tracker) ||
                !d_rtmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker) ||
                !d_cur.Alloc(sizeof(uint32_t), &tracker) ||
                !d_lbase.Alloc(g * sizeof(uint32_t), &tracker) ||
                HipFail(hipMemsetAsync(d_cur.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            const uint32_t bgrid =
                static_cast<uint32_t>(std::min<uint64_t>(kMaxGridBlocks, out_groups));
            ExtPackLargeGroupRowsKernel<KeyT><<<bgrid, kBlockThreads, 0, stream>>>(
                d_keys.As<KeyT>(), d_grp_start.As<uint32_t>(), d_grp_cnt.As<uint32_t>(), out_groups,
                kSmemLimit, d_lg_gids_a.As<uint32_t>(), d_lg_keys_a.As<KeyT>(),
                d_cur.As<uint32_t>());
            size_t s1 = d_rtmp.bytes;
            ksel1 = 0;
            vsel1 = 0;
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<KeyT, uint32_t>(
                    d_rtmp.ptr, s1, d_lg_keys_a.As<KeyT>(), d_lg_keys_b.As<KeyT>(),
                    d_lg_gids_a.As<uint32_t>(), d_lg_gids_b.As<uint32_t>(), ksel1, vsel1, lr, false,
                    0u, kKeyBits, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            size_t s2 = d_rtmp.bytes;
            ksel2 = vsel1;
            vsel2 = ksel1;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint32_t, KeyT>(
                    d_rtmp.ptr, s2, d_lg_gids_a.As<uint32_t>(), d_lg_gids_b.As<uint32_t>(),
                    d_lg_keys_a.As<KeyT>(), d_lg_keys_b.As<KeyT>(), ksel2, vsel2, lr, false, 0u,
                    gid_end_bit, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t *d_sorted_lg_gids =
                (ksel2 == 0) ? d_lg_gids_a.As<uint32_t>() : d_lg_gids_b.As<uint32_t>();
            const KeyT *d_sorted_lg_keys =
                (vsel2 == 0) ? d_lg_keys_a.As<KeyT>() : d_lg_keys_b.As<KeyT>();
            const uint32_t lgrid = std::max<uint32_t>(1u, GridBlocksFor(lr));
            ExtFindLargeGroupBaseKernel<<<lgrid, kBlockThreads, 0, stream>>>(
                d_sorted_lg_gids, stats.large_rows, d_lbase.As<uint32_t>());
            ExtScatterSortedLargeRowsKernel<KeyT><<<lgrid, kBlockThreads, 0, stream>>>(
                d_sorted_lg_gids, d_sorted_lg_keys, stats.large_rows, d_grp_start.As<uint32_t>(),
                d_lbase.As<uint32_t>(), d_keys.As<KeyT>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }

    // Pass 5: Finalize ALL Q quantiles sharing this input with ONE batched null readback!
    if (!d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        TenzzaColumnView &dst = destinations[orig];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        ExtFinalizeQuantileGroupedKernel<KeyT><<<ggrid, kBlockThreads, 0, stream>>>(
            d_keys.As<KeyT>(), d_grp_start.As<uint32_t>(), d_grp_cnt.As<uint32_t>(), out_groups,
            ad.val_col.dtype, is_cont, es, dst.d_data, dst.dtype,
            dst.d_valid_bits, d_any_nulls.As<uint32_t>() + qi);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    uint32_t h_nulls[TENZZA_AGG_MAX_AGGS]{};
    if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                               static_cast<size_t>(q_count) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(h_nulls, h_meta, static_cast<size_t>(q_count) * sizeof(uint32_t));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        destinations[orig].row_count = out_groups;
        if (h_nulls[qi] & kInvalidDateEndpoint) return TENZZA_AGG_ERR_INVALID_ARG;
        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
        finished[orig] = true;
    }
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg

#include "ops/agg/grouped_agg_quantile_hist.hpp"
#include "ops/agg/grouped_agg_quantile_float.hpp"

namespace tenzza::agg {
namespace {

// ---------------------------------------------------------------------------
// Unified Multi-Quantile Batch Entrypoint (Numeric Fixed, I128, VARCHAR)
// ---------------------------------------------------------------------------

inline bool SameQuantileInputCol(const GaggDeviceCol &a, const GaggDeviceCol &b) {
    if (a.dtype != b.dtype || a.row_count != b.row_count || a.has_nulls != b.has_nulls ||
        a.valid_is_u8 != b.valid_is_u8 || a.valid_bits != b.valid_bits ||
        a.valid_u8 != b.valid_u8 || a.val_transform != b.val_transform) {
        return false;
    }
    if (a.dtype == TENZZA_DTYPE_VARCHAR) {
        return a.is_flex_varchar == b.is_flex_varchar && a.data == b.data &&
               a.offsets == b.offsets && a.d_flex == b.d_flex;
    }
    return SameResolvedFixedColumn(a, b);
}

// Only very high-scale DECIMAL fractions can overflow n*10^scale. Count
// exactly the participating rows for each group before resolving those ranks.
__global__ void CheckDiscScaleKernel(GaggDeviceCol values, const uint64_t *global_filter,
                                     const uint64_t *agg_filter, const uint32_t *gids,
                                     uint64_t rows, uint32_t limit, uint32_t *counts,
                                     uint32_t *overflow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < rows; r += stride) {
        const uint32_t g = gids ? gids[r] : 0u;
        if (g == kInvalidGroupId || (!gids && global_filter && !RowIsValid(global_filter, r)) ||
            (agg_filter && !RowIsValid(agg_filter, r)) || !ColRowValid(values, r)) continue;
        if (atomicAdd(counts + g, 1u) == limit - 1u) atomicExch(overflow, 1u);
    }
}

inline int32_t EvalQuantileBatch(hipStream_t stream, uint8_t *h_meta, const GaggAggSet &aggs,
                                 const TenzzaAggExtSpec *ext_specs, uint32_t first,
                                 const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                 uint64_t out_groups, TenzzaColumnView *destinations,
                                 bool *finished, ScratchBudgetTracker &tracker) {
    const GaggAggDesc &ad = aggs.aggs[first];
    const bool is_varchar = (ad.val_col.dtype == TENZZA_DTYPE_VARCHAR);
    const bool is_i128 = (ad.val_col.dtype == TENZZA_DTYPE_I128);
    const bool is_float =
        (ad.val_col.dtype == TENZZA_DTYPE_F32 || ad.val_col.dtype == TENZZA_DTYPE_F64);

    uint32_t q_indices[TENZZA_AGG_MAX_AGGS]{};
    uint32_t q_count = 0u;
    for (uint32_t j = first; j < aggs.num_aggs; ++j) {
        if (j != first) {
            if (finished[j]) continue;
            const GaggAggDesc &other = aggs.aggs[j];
            if (other.agg_op != TENZZA_AGG_OP_QUANTILE_CONT &&
                other.agg_op != TENZZA_AGG_OP_QUANTILE_DISC) {
                continue;
            }
            if (ad.has_filter != other.has_filter || ad.filter_bits != other.filter_bits ||
                !SameQuantileInputCol(ad.val_col, other.val_col)) {
                continue;
            }
            if (is_float && (ext_specs[first].quantile_desc != ext_specs[j].quantile_desc ||
                             tenzza::common::quantile::IsWindowFrame(ext_specs[first]) !=
                             tenzza::common::quantile::IsWindowFrame(ext_specs[j]))) {
                continue;
            }
        }
        if (!is_varchar && !destinations[j].d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        q_indices[q_count++] = j;
    }

    if (num_rows == 0ULL) {
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, out_groups, &destinations[orig], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[orig] = true;
        }
        return TENZZA_AGG_OK;
    }

    uint64_t limit = uint64_t(1) << 32u;
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t index = q_indices[qi];
        if (aggs.aggs[index].agg_op == TENZZA_AGG_OP_QUANTILE_DISC)
            limit = std::min(limit, tenzza::common::quantile::FirstOverflowCount(ext_specs[index]));
    }
    if (num_rows >= limit && out_groups) {
        DeviceBuf counters(stream);
        const size_t bytes = (static_cast<size_t>(out_groups) + 1u) * sizeof(uint32_t);
        if (!counters.Alloc(bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        StreamSyncGuard guard;
        guard.Arm(stream);
        if (HipFail(hipMemsetAsync(counters.ptr, 0, bytes, stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        uint32_t *overflow = counters.As<uint32_t>() + out_groups;
        CheckDiscScaleKernel<<<GridBlocksFor(num_rows), kBlockThreads, 0, stream>>>(
            ad.val_col, aggs.global_filter, ad.has_filter ? ad.filter_bits : nullptr, d_row_gids_or_null,
            num_rows, static_cast<uint32_t>(limit), counters.As<uint32_t>(), overflow);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, overflow, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
            !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        guard.Disarm();
        uint32_t failed = 0;
        std::memcpy(&failed, h_meta, sizeof(failed));
        if (failed) return TENZZA_AGG_ERR_OVERFLOW;
    }

    if (is_float) {
        return EvalFloatQuantileBatch(stream, h_meta, ad, ext_specs, q_indices, q_count, aggs,
                                      d_row_gids_or_null, num_rows, out_groups, destinations,
                                      finished, tracker);
    }

    // Fast paths for numeric fixed <= 64-bit integer/bool columns (I8..I64, U8..U64, BOOL).
    if (!is_i128 && !is_varchar) {
        if (out_groups == 1ULL) {
            return EvalUngroupedNumericQuantilesHistSelect(
                stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids_or_null,
                num_rows, destinations, finished, tracker);
        }
        if (d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
        if (out_groups >= 2ULL && out_groups <= static_cast<uint64_t>(kGroupedQHistMaxGroups)) {
            const int32_t hrc =
                Is32BitOrNarrowerDType(ad.val_col.dtype)
                    ? EvalGroupedSmallGNumericQuantilesHistSelect<uint32_t>(
                          stream, h_meta, ad, ext_specs, q_indices, q_count, aggs,
                          d_row_gids_or_null, num_rows, out_groups, destinations, finished, tracker)
                    : EvalGroupedSmallGNumericQuantilesHistSelect<uint64_t>(
                          stream, h_meta, ad, ext_specs, q_indices, q_count, aggs,
                          d_row_gids_or_null, num_rows, out_groups, destinations, finished, tracker);
            if (hrc != kQuantileHistFallback) return hrc;
        }
        if (Is32BitOrNarrowerDType(ad.val_col.dtype)) {
            return EvalGroupedNumericQuantilesCountingScatter<uint32_t, kQuantileSmemLimitU32>(
                stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids_or_null,
                num_rows, out_groups, destinations, finished, tracker);
        }
        if (out_groups > 64ULL && out_groups <= 65535ULL) {
            bool d64_handled = false;
            const int32_t drc = TryEvalGroupedQuantilesDirect64Sort(
                stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids_or_null,
                num_rows, out_groups, destinations, finished, tracker, d64_handled);
            if (drc != TENZZA_AGG_OK || d64_handled) return drc;
        }
        return EvalGroupedNumericQuantilesCountingScatter<uint64_t, kQuantileSmemLimitU64>(
            stream, h_meta, ad, ext_specs, q_indices, q_count, aggs, d_row_gids_or_null, num_rows,
            out_groups, destinations, finished, tracker);
    }

    // Shared compaction + sort path for I128 and VARCHAR quantiles (shares 1 sort across all Q!).
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    DeviceBuf d_cnt_dev(stream), d_in_gids(stream), d_in_rows(stream);
    if (!d_cnt_dev.Alloc(sizeof(uint32_t), &tracker) ||
        !d_in_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        !d_in_rows.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_cnt_dev.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    ExtCompactValidRowsIdKernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, aggs.global_filter, ad.has_filter ? ad.filter_bits : nullptr,
        d_row_gids_or_null, num_rows, d_in_gids.As<uint32_t>(), d_in_rows.As<uint32_t>(),
        d_cnt_dev.As<uint32_t>());
    uint32_t vcnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_cnt_dev.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
    if (vcnt == 0u) {
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, out_groups, &destinations[orig], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[orig] = true;
        }
        return TENZZA_AGG_OK;
    }

    DeviceBuf d_sorted_gids(stream), d_sorted_rows(stream);
    const int32_t src =
        is_i128
            ? SortRowsByGidAndI128(stream, ad.val_col, vcnt, out_groups, d_in_gids.As<uint32_t>(),
                                   d_in_rows.As<uint32_t>(), d_sorted_gids, d_sorted_rows, tracker)
            : SortRowsByGidAndVarchar(stream, ad.val_col, vcnt, d_in_gids.As<uint32_t>(),
                                      d_in_rows.As<uint32_t>(), d_sorted_gids, d_sorted_rows,
                                      tracker);
    if (src != TENZZA_AGG_OK) return src;
    d_in_gids.Reset();
    d_in_rows.Reset();

    DeviceBuf d_grp_start(stream), d_grp_end(stream);
    if (out_groups > 1ULL) {
        if (!d_grp_start.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
            !d_grp_end.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
            HipFail(hipMemsetAsync(d_grp_start.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_grp_end.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        ExtFindGroupRangesKernel<<<std::max<uint32_t>(1u, GridBlocksFor(vcnt)), kBlockThreads, 0,
                                   stream>>>(
            d_sorted_gids.As<uint32_t>(), vcnt, d_grp_start.As<uint32_t>(),
            d_grp_end.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    const uint32_t *d_gs = (out_groups > 1ULL) ? d_grp_start.As<uint32_t>() : nullptr;
    const uint32_t *d_ge = (out_groups > 1ULL) ? d_grp_end.As<uint32_t>() : nullptr;

    if (is_varchar) {
        DeviceBuf d_pick_rows(stream);
        if (!d_pick_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const auto &es = ext_specs[orig];
            ExtSelectQuantileVarcharRowKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                d_sorted_rows.As<uint32_t>(), d_gs, d_ge, vcnt, out_groups, es, d_pick_rows.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            const int32_t grc = GatherSingleColumnByRowIds(
                stream, h_meta, ad.val_col, d_pick_rows.As<uint32_t>(), out_groups,
                &destinations[orig], tracker);
            if (grc != TENZZA_AGG_OK) return grc;
            finished[orig] = true;
        }
        return TENZZA_AGG_OK;
    }

    // One overflow flag follows the per-quantile nulls in the existing status transfer.
    const size_t status_bytes = (static_cast<size_t>(q_count) + 1u) * sizeof(uint32_t);
    DeviceBuf d_any_nulls(stream);
    if (!d_any_nulls.Alloc(status_bytes, &tracker) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, status_bytes,
                               stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        TenzzaColumnView &dst = destinations[orig];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        ExtFinalizeQuantile128Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_sorted_rows.As<uint32_t>(), d_gs, d_ge, vcnt, out_groups, is_cont,
            es, dst.d_data, dst.dtype, dst.d_valid_bits,
            d_any_nulls.As<uint32_t>() + qi, d_any_nulls.As<uint32_t>() + q_count);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint32_t h_nulls[TENZZA_AGG_MAX_AGGS + 1u]{};
    if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                               status_bytes,
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_nulls, h_meta, status_bytes);
    if (h_nulls[q_count]) return TENZZA_AGG_ERR_OVERFLOW;
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        destinations[orig].row_count = out_groups;
        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
        finished[orig] = true;
    }
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg
