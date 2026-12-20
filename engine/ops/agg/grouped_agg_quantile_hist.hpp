// SPDX-License-Identifier: Apache-2.0
// Grouped Small-G (2 <= G <= 64) O(N) Radix Histogram-Select Quantiles.
// Eliminates O(N) full-table counting-scatter + 100M radix sort by computing
// per-group 256-bin top-byte histograms, jumping directly over identical leading
// bits on skewed/narrow distributions via per-bucket [min, max], and sorting only
// the surviving target bucket candidates (~256x data reduction).
// 100% AMD ROCm HIP + NVIDIA CUDA portable (pure __syncthreads(), wave32/wave64 safe).
#pragma once

namespace tenzza::agg {
namespace {

constexpr uint32_t kGroupedQHistMaxGroups = 64u;
constexpr uint32_t kGroupedQHistSmemMaxGroups = 24u;
constexpr uint32_t kGroupedQHistMaxLiveBkts = 256u;
constexpr uint32_t kGroupedQHistMaxZoomSlots = 128u;
constexpr uint32_t kGroupedQHistSmemMaxZoom = 32u;
constexpr uint32_t kGroupedQHistZoomSingleThresh = 1048576u;
constexpr uint32_t kGroupedQHistZoomTotalThresh = 4194304u;
constexpr uint32_t kGroupedQHistMaxCandRows = 8388608u;
constexpr int32_t kQuantileHistFallback = 1;

struct GroupedQHistZoomDesc {
    uint64_t prefix_mask;
    uint64_t prefix_val;
    uint32_t shift;
    uint32_t gid;
};

struct GroupedQHistCompactSpec {
    uint32_t num_bkts;
    uint16_t grp_bkt_begin[kGroupedQHistMaxGroups];
    uint16_t grp_bkt_end[kGroupedQHistMaxGroups];
    uint64_t bkt_mask[kGroupedQHistMaxLiveBkts];
    uint64_t bkt_val[kGroupedQHistMaxLiveBkts];
};

struct GroupedQHistFinalItem {
    uint64_t lo_key;
    uint64_t hi_key;
    double frac;
    uint32_t lo_cand_idx;
    uint32_t hi_cand_idx;
    uint8_t is_null;
    uint8_t is_cont;
    uint8_t lo_direct;
    uint8_t hi_direct;
};

struct GroupedQHistDstDesc {
    void *data;
    uint64_t *valid;
    int32_t dtype;
};

template <bool kUseSmem>
__global__ void ExtQuantileGroupedHistPass1Kernel(GaggDeviceCol val_col,
                                                  const uint64_t *agg_filter,
                                                  const uint32_t *d_row_gids, uint64_t num_rows,
                                                  uint32_t num_groups, uint32_t shift,
                                                  uint32_t *d_hist, uint64_t *d_gmin,
                                                  uint64_t *d_gmax) {
    __shared__ uint32_t s_hist[kUseSmem ? (kGroupedQHistSmemMaxGroups * 256u) : 1u];
    __shared__ uint64_t s_gmin[kGroupedQHistMaxGroups];
    __shared__ uint64_t s_gmax[kGroupedQHistMaxGroups];

    const uint32_t tid = threadIdx.x;
    if constexpr (kUseSmem) {
        const uint32_t total_bins = num_groups * 256u;
        for (uint32_t i = tid; i < total_bins; i += kBlockThreads) s_hist[i] = 0u;
    }
    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        s_gmin[g] = 0xFFFFFFFFFFFFFFFFULL;
        s_gmax[g] = 0ULL;
    }
    __syncthreads();

    uint32_t run_key = 0xFFFFFFFFu;
    uint32_t run_cnt = 0u;
    uint32_t run_gid = kInvalidGroupId;
    uint64_t r_min = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t r_max = 0ULL;
    bool r_has_mm = false;

    auto flush_bin = [&]() {
        if (run_cnt == 0u) return;
        if constexpr (kUseSmem) {
            atomicAdd(&s_hist[run_key], run_cnt);
        } else {
            atomicAdd(&d_hist[run_key], run_cnt);
        }
        run_cnt = 0u;
    };
    auto flush_mm = [&]() {
        if (!r_has_mm) return;
        if (r_min < *reinterpret_cast<const volatile uint64_t *>(&s_gmin[run_gid])) {
            AtomicMinU64(&s_gmin[run_gid], r_min);
        }
        if (r_max > *reinterpret_cast<const volatile uint64_t *>(&s_gmax[run_gid])) {
            AtomicMaxU64(&s_gmax[run_gid], r_max);
        }
        r_has_mm = false;
    };

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || gid >= num_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const uint64_t k = EncodeTotalOrderKey64Fixed(val_col, r);
        const uint32_t bin = static_cast<uint32_t>((k >> shift) & 0xFFULL);
        const uint32_t hk = (gid << 8u) | bin;
        if (hk == run_key) {
            ++run_cnt;
        } else {
            flush_bin();
            run_key = hk;
            run_cnt = 1u;
        }
        if (gid == run_gid && r_has_mm) {
            if (k < r_min) r_min = k;
            if (k > r_max) r_max = k;
        } else {
            flush_mm();
            run_gid = gid;
            r_min = k;
            r_max = k;
            r_has_mm = true;
        }
    }
    flush_bin();
    flush_mm();
    __syncthreads();

    if constexpr (kUseSmem) {
        const uint32_t total_bins = num_groups * 256u;
        for (uint32_t i = tid; i < total_bins; i += kBlockThreads) {
            const uint32_t c = s_hist[i];
            if (c != 0u) atomicAdd(&d_hist[i], c);
        }
    }
    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        if (s_gmin[g] <= s_gmax[g]) {
            AtomicMinU64(&d_gmin[g], s_gmin[g]);
            AtomicMaxU64(&d_gmax[g], s_gmax[g]);
        }
    }
}

template <bool kUseSmem>
__global__ void ExtQuantileGroupedZoomKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                             const uint32_t *d_row_gids, uint64_t num_rows,
                                             uint32_t num_groups, const uint16_t *d_grp_z_begin,
                                             const uint16_t *d_grp_z_end,
                                             const GroupedQHistZoomDesc *d_zdesc,
                                             uint32_t num_zoom, uint32_t *d_zhist,
                                             uint64_t *d_zmin, uint64_t *d_zmax) {
    extern __shared__ uint32_t s_zhist_dyn[];
    __shared__ uint16_t s_zbegin[kGroupedQHistMaxGroups];
    __shared__ uint16_t s_zend[kGroupedQHistMaxGroups];
    __shared__ uint64_t s_zmask[kGroupedQHistMaxZoomSlots];
    __shared__ uint64_t s_zval[kGroupedQHistMaxZoomSlots];
    __shared__ uint32_t s_zshift[kGroupedQHistMaxZoomSlots];
    __shared__ uint64_t s_zmin[kGroupedQHistMaxZoomSlots];
    __shared__ uint64_t s_zmax[kGroupedQHistMaxZoomSlots];

    const uint32_t tid = threadIdx.x;
    if constexpr (kUseSmem) {
        const uint32_t total_bins = num_zoom * 256u;
        for (uint32_t i = tid; i < total_bins; i += kBlockThreads) s_zhist_dyn[i] = 0u;
    }
    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        s_zbegin[g] = d_grp_z_begin[g];
        s_zend[g] = d_grp_z_end[g];
    }
    for (uint32_t z = tid; z < num_zoom; z += kBlockThreads) {
        s_zmask[z] = d_zdesc[z].prefix_mask;
        s_zval[z] = d_zdesc[z].prefix_val;
        s_zshift[z] = d_zdesc[z].shift;
        s_zmin[z] = 0xFFFFFFFFFFFFFFFFULL;
        s_zmax[z] = 0ULL;
    }
    __syncthreads();

    uint32_t run_key = 0xFFFFFFFFu;
    uint32_t run_cnt = 0u;
    uint32_t run_z = 0xFFFFFFFFu;
    uint64_t r_min = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t r_max = 0ULL;
    bool r_has_mm = false;

    auto flush_bin = [&]() {
        if (run_cnt == 0u) return;
        if constexpr (kUseSmem) {
            atomicAdd(&s_zhist_dyn[run_key], run_cnt);
        } else {
            atomicAdd(&d_zhist[run_key], run_cnt);
        }
        run_cnt = 0u;
    };
    auto flush_mm = [&]() {
        if (!r_has_mm) return;
        if (r_min < *reinterpret_cast<const volatile uint64_t *>(&s_zmin[run_z])) {
            AtomicMinU64(&s_zmin[run_z], r_min);
        }
        if (r_max > *reinterpret_cast<const volatile uint64_t *>(&s_zmax[run_z])) {
            AtomicMaxU64(&s_zmax[run_z], r_max);
        }
        r_has_mm = false;
    };

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || gid >= num_groups) continue;
        const uint32_t zb = s_zbegin[gid];
        const uint32_t ze = s_zend[gid];
        if (zb >= ze) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const uint64_t k = EncodeTotalOrderKey64Fixed(val_col, r);
        for (uint32_t z = zb; z < ze; ++z) {
            if ((k & s_zmask[z]) == s_zval[z]) {
                const uint32_t sub = static_cast<uint32_t>((k >> s_zshift[z]) & 0xFFULL);
                const uint32_t hk = (z << 8u) | sub;
                if (hk == run_key) {
                    ++run_cnt;
                } else {
                    flush_bin();
                    run_key = hk;
                    run_cnt = 1u;
                }
                if (z == run_z && r_has_mm) {
                    if (k < r_min) r_min = k;
                    if (k > r_max) r_max = k;
                } else {
                    flush_mm();
                    run_z = z;
                    r_min = k;
                    r_max = k;
                    r_has_mm = true;
                }
                break;
            }
        }
    }
    flush_bin();
    flush_mm();
    __syncthreads();

    if constexpr (kUseSmem) {
        const uint32_t total_bins = num_zoom * 256u;
        for (uint32_t i = tid; i < total_bins; i += kBlockThreads) {
            const uint32_t c = s_zhist_dyn[i];
            if (c != 0u) atomicAdd(&d_zhist[i], c);
        }
    }
    for (uint32_t z = tid; z < num_zoom; z += kBlockThreads) {
        if (s_zmin[z] <= s_zmax[z]) {
            AtomicMinU64(&d_zmin[z], s_zmin[z]);
            AtomicMaxU64(&d_zmax[z], s_zmax[z]);
        }
    }
}

template <typename KeyT>
__global__ void ExtQuantileGroupedCompactCandKernel(GaggDeviceCol val_col,
                                                    const uint64_t *agg_filter,
                                                    const uint32_t *d_row_gids, uint64_t num_rows,
                                                    uint32_t num_groups,
                                                    const GroupedQHistCompactSpec *d_spec,
                                                    uint32_t *d_bkt_cursor, KeyT *d_cand_keys,
                                                    uint32_t *d_cand_bkt) {
    __shared__ uint16_t s_begin[kGroupedQHistMaxGroups];
    __shared__ uint16_t s_end[kGroupedQHistMaxGroups];
    __shared__ uint64_t s_mask[kGroupedQHistMaxLiveBkts];
    __shared__ uint64_t s_val[kGroupedQHistMaxLiveBkts];

    const uint32_t tid = threadIdx.x;
    const uint32_t num_bkts = d_spec->num_bkts;
    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        s_begin[g] = d_spec->grp_bkt_begin[g];
        s_end[g] = d_spec->grp_bkt_end[g];
    }
    for (uint32_t b = tid; b < num_bkts; b += kBlockThreads) {
        s_mask[b] = d_spec->bkt_mask[b];
        s_val[b] = d_spec->bkt_val[b];
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || gid >= num_groups) continue;
        const uint32_t bb = s_begin[gid];
        const uint32_t be = s_end[gid];
        if (bb >= be) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;
        const uint64_t k = EncodeTotalOrderKey64Fixed(val_col, r);
        for (uint32_t b = bb; b < be; ++b) {
            if ((k & s_mask[b]) == s_val[b]) {
                const uint32_t pos = atomicAdd(&d_bkt_cursor[b], 1u);
                d_cand_keys[pos] = static_cast<KeyT>(k);
                d_cand_bkt[pos] = b;
                break;
            }
        }
    }
}

template <typename KeyT>
__global__ void ExtQuantileGroupedHistFinalizeKernel(const KeyT *d_sorted_keys,
                                                     const GroupedQHistFinalItem *d_items,
                                                     uint32_t num_groups, int32_t src_dtype,
                                                     GroupedQHistDstDesc dst,
                                                     uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint8_t vf = 0u;
    if (tid < num_groups) {
        const GroupedQHistFinalItem it = d_items[tid];
        if (it.is_null != 0u) {
            ZeroSingleDstSlot(dst.data, dst.dtype, tid);
        } else {
            const uint64_t k_lo = it.lo_direct
                                      ? it.lo_key
                                      : static_cast<uint64_t>(d_sorted_keys[it.lo_cand_idx]);
            if (it.is_cont == 0u) {
                WriteDecodedValueConverted(dst.data, dst.dtype, tid, src_dtype, k_lo);
            } else {
                const uint64_t k_hi = it.hi_direct
                                          ? it.hi_key
                                          : static_cast<uint64_t>(d_sorted_keys[it.hi_cand_idx]);
                WriteQuantileCont64(dst.data, dst.dtype, tid, src_dtype, k_lo, k_hi, it.frac);
            }
            vf = 1u;
        }
    }
    PackBlockValidBits(s_valid, vf, 0ULL, static_cast<uint64_t>(num_groups), dst.valid, d_any_null);
}

template <typename KeyT>
inline int32_t EvalGroupedSmallGNumericQuantilesHistSelect(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids, uint64_t num_rows, uint64_t out_groups,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker) {
    if (out_groups < 2ULL || out_groups > static_cast<uint64_t>(kGroupedQHistMaxGroups) ||
        q_count == 0u) {
        return kQuantileHistFallback;
    }
    const uint32_t ng = static_cast<uint32_t>(out_groups);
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
    const uint32_t shift0 = (initial_bits > 8u) ? (initial_bits - 8u) : 0u;
    const uint64_t top_mask = (shift0 > 0u) ? (0xFFULL << shift0) : 0xFFULL;

    DeviceBuf d_hist;
    DeviceBuf d_gmin;
    DeviceBuf d_gmax;
    const size_t hist_bytes = static_cast<size_t>(ng) * 256u * sizeof(uint32_t);
    const size_t mm_bytes = static_cast<size_t>(ng) * sizeof(uint64_t);
    if (!d_hist.Alloc(hist_bytes, &tracker) || !d_gmin.Alloc(mm_bytes, &tracker) ||
        !d_gmax.Alloc(mm_bytes, &tracker)) {
        return kQuantileHistFallback;
    }
    StreamSyncGuard sync_guard;
    sync_guard.Arm(stream);

    if (HipFail(hipMemsetAsync(d_hist.ptr, 0, hist_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_gmin.ptr, 0xFF, mm_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_gmax.ptr, 0, mm_bytes, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (ng <= kGroupedQHistSmemMaxGroups) {
        ExtQuantileGroupedHistPass1Kernel<true><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids, num_rows, ng, shift0, d_hist.As<uint32_t>(),
            d_gmin.As<uint64_t>(), d_gmax.As<uint64_t>());
    } else {
        ExtQuantileGroupedHistPass1Kernel<false><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids, num_rows, ng, shift0, d_hist.As<uint32_t>(),
            d_gmin.As<uint64_t>(), d_gmax.As<uint64_t>());
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    std::vector<uint32_t> h_hist(static_cast<size_t>(ng) * 256u, 0u);
    std::vector<uint64_t> h_gmin(ng, ~0ULL);
    std::vector<uint64_t> h_gmax(ng, 0ULL);
    if (HipFail(hipMemcpyAsync(h_hist.data(), d_hist.ptr, hist_bytes, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(h_gmin.data(), d_gmin.ptr, mm_bytes, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(h_gmax.data(), d_gmax.ptr, mm_bytes, hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    d_hist.Reset();
    d_gmin.Reset();
    d_gmax.Reset();

    struct LiveBucket {
        uint32_t gid;
        uint64_t mask;
        uint64_t val;
        uint32_t count;
        uint32_t shift; // bit position of last resolved byte
        uint64_t bmin;
        uint64_t bmax;
        bool has_exact_mm;
        bool resolved;
        uint64_t exact_key;
    };
    struct TargetRef {
        int32_t bkt_idx = -1; // -1 if null or direct resolved
        uint32_t rank_in_bkt = 0u;
        uint64_t direct_key = 0ULL;
        bool resolved = false;
    };

    std::vector<LiveBucket> bkts;
    bkts.reserve(static_cast<size_t>(ng) * 4u);
    std::vector<TargetRef> lo_refs(static_cast<size_t>(q_count) * ng);
    std::vector<TargetRef> hi_refs(static_cast<size_t>(q_count) * ng);
    std::vector<double> q_fracs(static_cast<size_t>(q_count) * ng, 0.0);
    std::vector<uint8_t> grp_empty(ng, 0u);

    auto find_or_add_bkt = [&](uint32_t g, uint64_t mask, uint64_t val, uint32_t cnt, uint32_t sh,
                               uint64_t bmin, uint64_t bmax, bool exact_mm) -> int32_t {
        for (size_t i = 0; i < bkts.size(); ++i) {
            if (bkts[i].gid == g && bkts[i].mask == mask && bkts[i].val == val) {
                return static_cast<int32_t>(i);
            }
        }
        LiveBucket lb{};
        lb.gid = g;
        lb.mask = mask;
        lb.val = val;
        lb.count = cnt;
        lb.shift = sh;
        lb.bmin = bmin;
        lb.bmax = bmax;
        lb.has_exact_mm = exact_mm;
        lb.resolved = (sh == 0u) || (exact_mm && bmin == bmax);
        lb.exact_key = (exact_mm && bmin == bmax) ? bmin : val;
        bkts.push_back(lb);
        return static_cast<int32_t>(bkts.size() - 1u);
    };

    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t *gh = h_hist.data() + static_cast<size_t>(g) * 256u;
        uint32_t prefix[257];
        prefix[0] = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) prefix[b + 1u] = prefix[b] + gh[b];
        const uint32_t n = prefix[256];
        if (n == 0u) {
            grp_empty[g] = 1u;
            continue;
        }
        const bool grp_const = (h_gmin[g] == h_gmax[g]);
        const bool single_bin = [&]() {
            uint32_t nz = 0u;
            for (uint32_t b = 0u; b < 256u; ++b) nz += (gh[b] != 0u) ? 1u : 0u;
            return nz == 1u;
        }();
        auto locate_rank = [&](uint32_t rank) -> TargetRef {
            TargetRef tr{};
            if (grp_const) {
                tr.bkt_idx = -1;
                tr.rank_in_bkt = 0u;
                tr.direct_key = h_gmin[g];
                tr.resolved = true;
                return tr;
            }
            uint32_t lo = 0u;
            uint32_t hi = 256u;
            while (lo + 1u < hi) {
                const uint32_t mid = (lo + hi) >> 1u;
                if (prefix[mid] <= rank) lo = mid;
                else hi = mid;
            }
            const uint32_t b = lo;
            const uint32_t off = rank - prefix[b];
            const uint64_t bval = static_cast<uint64_t>(b) << shift0;
            if (shift0 == 0u) {
                tr.bkt_idx = -1;
                tr.rank_in_bkt = 0u;
                tr.direct_key = bval;
                tr.resolved = true;
                return tr;
            }
            tr.bkt_idx = find_or_add_bkt(g, top_mask, bval, gh[b], shift0,
                                         single_bin ? h_gmin[g] : bval,
                                         single_bin ? h_gmax[g] : (bval | ((1ULL << shift0) - 1ULL)),
                                         single_bin);
            tr.rank_in_bkt = off;
            tr.direct_key = bkts[static_cast<size_t>(tr.bkt_idx)].exact_key;
            tr.resolved = bkts[static_cast<size_t>(tr.bkt_idx)].resolved;
            return tr;
        };

        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const auto &es = ext_specs[orig];
            const bool is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT);
            const size_t idx = static_cast<size_t>(qi) * ng + g;
            if (!is_cont) {
                const uint32_t ridx = ComputeQuantileDiscIndex(n, es.quantile_q, es.quantile_desc);
                lo_refs[idx] = locate_rank(ridx);
                hi_refs[idx] = lo_refs[idx];
                q_fracs[idx] = 0.0;
            } else {
                uint32_t lo_i = 0u;
                uint32_t hi_i = 0u;
                double frac = 0.0;
                ComputeQuantileContBounds(n, es.quantile_q, es.quantile_desc, lo_i, hi_i, frac);
                lo_refs[idx] = locate_rank(lo_i);
                hi_refs[idx] = (hi_i == lo_i) ? lo_refs[idx] : locate_rank(hi_i);
                q_fracs[idx] = frac;
            }
        }
    }

    // Iterative 8-bit zoom passes whenever any live bucket is oversized (handles skewed
    // distributions, narrow timestamp ranges, and small integers stored in I64).
    for (uint32_t pass = 0u; pass < 3u; ++pass) {
        uint64_t total_live = 0ULL;
        uint32_t max_live = 0u;
        uint32_t unresolved_cnt = 0u;
        bool all_terminal_8 = true;
        for (const auto &lb : bkts) {
            if (!lb.resolved && lb.shift > 0u) {
                total_live += lb.count;
                if (lb.count > max_live) max_live = lb.count;
                ++unresolved_cnt;
                if (lb.shift != 8u) all_terminal_8 = false;
            }
        }
        const bool do_terminal_smem =
            (unresolved_cnt > 0u && unresolved_cnt <= kGroupedQHistSmemMaxZoom &&
             all_terminal_8 && total_live > 65536u);
        if (!do_terminal_smem && max_live <= kGroupedQHistZoomSingleThresh &&
            total_live <= kGroupedQHistZoomTotalThresh) {
            break;
        }

        std::vector<uint32_t> zoom_bkt_ids;
        std::vector<GroupedQHistZoomDesc> h_zdesc;
        std::vector<uint16_t> h_zbeg(ng, 0u);
        std::vector<uint16_t> h_zend(ng, 0u);
        for (uint32_t g = 0u; g < ng; ++g) {
            h_zbeg[g] = static_cast<uint16_t>(h_zdesc.size());
            for (size_t bi = 0; bi < bkts.size(); ++bi) {
                const auto &lb = bkts[bi];
                if (lb.gid != g || lb.resolved || lb.shift == 0u) continue;
                // For terminal 1-byte remaining buckets (e.g. 16-bit ints after Pass 1), a single
                // SMEM zoom pass resolves targets directly with zero candidate compaction/sort.
                const bool terminal_smem_zoom =
                    (lb.shift == 8u && total_live > 65536u &&
                     h_zdesc.size() < kGroupedQHistSmemMaxZoom);
                const bool need_zoom =
                    terminal_smem_zoom ||
                    (lb.count > kGroupedQHistZoomSingleThresh) ||
                    (total_live > kGroupedQHistZoomTotalThresh && lb.count > 65536u);
                if (!need_zoom) continue;
                if (h_zdesc.size() >= kGroupedQHistMaxZoomSlots) break;
                uint32_t zshift = (lb.shift >= 8u) ? (lb.shift - 8u) : 0u;
                uint64_t zmask = lb.mask;
                uint64_t zval = lb.val;
                if (lb.has_exact_mm && lb.bmin < lb.bmax) {
                    const uint32_t diff_bits = QuantileHighestBitPos64(lb.bmin ^ lb.bmax);
                    zshift = (diff_bits > 8u) ? (diff_bits - 8u) : 0u;
                    const uint32_t top_keep = zshift + 8u;
                    zmask = lb.mask | ((top_keep >= 64u) ? 0ULL : (~0ULL << top_keep));
                    zval = lb.bmin & zmask;
                }
                GroupedQHistZoomDesc zd{};
                zd.prefix_mask = zmask;
                zd.prefix_val = zval;
                zd.shift = zshift;
                zd.gid = g;
                h_zdesc.push_back(zd);
                zoom_bkt_ids.push_back(static_cast<uint32_t>(bi));
            }
            h_zend[g] = static_cast<uint16_t>(h_zdesc.size());
        }
        if (h_zdesc.empty()) break;

        const uint32_t num_zoom = static_cast<uint32_t>(h_zdesc.size());
        DeviceBuf d_zbeg, d_zend, d_zdesc, d_zhist, d_zmin, d_zmax;
        const size_t zhist_bytes = static_cast<size_t>(num_zoom) * 256u * sizeof(uint32_t);
        const size_t zmm_bytes = static_cast<size_t>(num_zoom) * sizeof(uint64_t);
        if (!d_zbeg.Alloc(ng * sizeof(uint16_t), &tracker) ||
            !d_zend.Alloc(ng * sizeof(uint16_t), &tracker) ||
            !d_zdesc.Alloc(num_zoom * sizeof(GroupedQHistZoomDesc), &tracker) ||
            !d_zhist.Alloc(zhist_bytes, &tracker) || !d_zmin.Alloc(zmm_bytes, &tracker) ||
            !d_zmax.Alloc(zmm_bytes, &tracker)) {
            return kQuantileHistFallback;
        }
        if (HipFail(hipMemcpyAsync(d_zbeg.ptr, h_zbeg.data(), ng * sizeof(uint16_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_zend.ptr, h_zend.data(), ng * sizeof(uint16_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_zdesc.ptr, h_zdesc.data(),
                                   num_zoom * sizeof(GroupedQHistZoomDesc), hipMemcpyHostToDevice,
                                   stream)) ||
            HipFail(hipMemsetAsync(d_zhist.ptr, 0, zhist_bytes, stream)) ||
            HipFail(hipMemsetAsync(d_zmin.ptr, 0xFF, zmm_bytes, stream)) ||
            HipFail(hipMemsetAsync(d_zmax.ptr, 0, zmm_bytes, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        if (num_zoom <= kGroupedQHistSmemMaxZoom) {
            const size_t zsmem = static_cast<size_t>(num_zoom) * 256u * sizeof(uint32_t);
            ExtQuantileGroupedZoomKernel<true><<<rgrid, kBlockThreads, zsmem, stream>>>(
                ad.val_col, agg_filter, d_row_gids, num_rows, ng, d_zbeg.As<uint16_t>(),
                d_zend.As<uint16_t>(), d_zdesc.As<GroupedQHistZoomDesc>(), num_zoom,
                d_zhist.As<uint32_t>(), d_zmin.As<uint64_t>(), d_zmax.As<uint64_t>());
        } else {
            ExtQuantileGroupedZoomKernel<false><<<rgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, agg_filter, d_row_gids, num_rows, ng, d_zbeg.As<uint16_t>(),
                d_zend.As<uint16_t>(), d_zdesc.As<GroupedQHistZoomDesc>(), num_zoom,
                d_zhist.As<uint32_t>(), d_zmin.As<uint64_t>(), d_zmax.As<uint64_t>());
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        std::vector<uint32_t> h_zhist(static_cast<size_t>(num_zoom) * 256u, 0u);
        std::vector<uint64_t> h_zmin(num_zoom, ~0ULL);
        std::vector<uint64_t> h_zmax(num_zoom, 0ULL);
        if (HipFail(hipMemcpyAsync(h_zhist.data(), d_zhist.ptr, zhist_bytes, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipMemcpyAsync(h_zmin.data(), d_zmin.ptr, zmm_bytes, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipMemcpyAsync(h_zmax.data(), d_zmax.ptr, zmm_bytes, hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncExtStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        std::vector<int32_t> bkt_to_z(bkts.size(), -1);
        for (uint32_t z = 0u; z < num_zoom; ++z) bkt_to_z[zoom_bkt_ids[z]] = static_cast<int32_t>(z);

        std::vector<std::vector<uint32_t>> zprefix(num_zoom, std::vector<uint32_t>(257u, 0u));
        std::vector<uint8_t> z_single_bin(num_zoom, 0u);
        for (uint32_t z = 0u; z < num_zoom; ++z) {
            const uint32_t *zh = h_zhist.data() + static_cast<size_t>(z) * 256u;
            uint32_t nz = 0u;
            for (uint32_t b = 0u; b < 256u; ++b) {
                zprefix[z][b + 1u] = zprefix[z][b] + zh[b];
                nz += (zh[b] != 0u) ? 1u : 0u;
            }
            z_single_bin[z] = (nz == 1u) ? 1u : 0u;
            if (h_zmin[z] == h_zmax[z]) {
                bkts[zoom_bkt_ids[z]].resolved = true;
                bkts[zoom_bkt_ids[z]].exact_key = h_zmin[z];
            }
        }

        auto update_ref = [&](TargetRef &tr) {
            if (tr.resolved || tr.bkt_idx < 0 ||
                static_cast<size_t>(tr.bkt_idx) >= bkt_to_z.size()) {
                return;
            }
            const int32_t z = bkt_to_z[static_cast<size_t>(tr.bkt_idx)];
            if (z < 0) return;
            const uint32_t uz = static_cast<uint32_t>(z);
            if (h_zmin[uz] == h_zmax[uz]) {
                tr.resolved = true;
                tr.direct_key = h_zmin[uz];
                tr.bkt_idx = -1;
                return;
            }
            const auto &zp = zprefix[uz];
            uint32_t lo = 0u;
            uint32_t hi = 256u;
            while (lo + 1u < hi) {
                const uint32_t mid = (lo + hi) >> 1u;
                if (zp[mid] <= tr.rank_in_bkt) lo = mid;
                else hi = mid;
            }
            const uint32_t sub = lo;
            const uint32_t new_off = tr.rank_in_bkt - zp[sub];
            const auto &zd = h_zdesc[uz];
            const uint64_t new_mask = zd.prefix_mask | (0xFFULL << zd.shift);
            const uint64_t new_val = zd.prefix_val | (static_cast<uint64_t>(sub) << zd.shift);
            if (zd.shift == 0u) {
                tr.resolved = true;
                tr.direct_key = new_val;
                tr.bkt_idx = -1;
                return;
            }
            const uint32_t sub_cnt = zp[sub + 1u] - zp[sub];
            const bool exact_mm = (z_single_bin[uz] != 0u);
            const int32_t nb =
                find_or_add_bkt(zd.gid, new_mask, new_val, sub_cnt, zd.shift,
                                exact_mm ? h_zmin[uz] : new_val,
                                exact_mm ? h_zmax[uz] : (new_val | ((1ULL << zd.shift) - 1ULL)),
                                exact_mm);
            tr.bkt_idx = nb;
            tr.rank_in_bkt = new_off;
            tr.resolved = bkts[static_cast<size_t>(nb)].resolved;
            tr.direct_key = bkts[static_cast<size_t>(nb)].exact_key;
        };

        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            for (uint32_t g = 0u; g < ng; ++g) {
                if (grp_empty[g] != 0u) continue;
                const size_t idx = static_cast<size_t>(qi) * ng + g;
                update_ref(lo_refs[idx]);
                update_ref(hi_refs[idx]);
            }
        }

        // Retire old zoomed parent buckets so they are not counted as live.
        for (uint32_t z = 0u; z < num_zoom; ++z) {
            bkts[zoom_bkt_ids[z]].resolved = true;
        }
    }

    // Collect surviving unresolved live buckets grouped by gid for O(1) compaction.
    std::vector<int32_t> old_to_compact(bkts.size(), -1);
    std::vector<uint32_t> compact_bkt_cnt;
    std::vector<uint32_t> compact_bkt_off;
    GroupedQHistCompactSpec h_spec{};
    uint64_t total_cand = 0ULL;

    // Identify which buckets are actually still referenced by any unresolved TargetRef.
    std::vector<uint8_t> bkt_used(bkts.size(), 0u);
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        for (uint32_t g = 0u; g < ng; ++g) {
            if (grp_empty[g] != 0u) continue;
            const size_t idx = static_cast<size_t>(qi) * ng + g;
            const auto &lr = lo_refs[idx];
            if (!lr.resolved && lr.bkt_idx >= 0 &&
                static_cast<size_t>(lr.bkt_idx) < bkts.size()) {
                bkt_used[static_cast<size_t>(lr.bkt_idx)] = 1u;
            }
            const auto &hr = hi_refs[idx];
            if (!hr.resolved && hr.bkt_idx >= 0 &&
                static_cast<size_t>(hr.bkt_idx) < bkts.size()) {
                bkt_used[static_cast<size_t>(hr.bkt_idx)] = 1u;
            }
        }
    }

    for (uint32_t g = 0u; g < ng; ++g) {
        h_spec.grp_bkt_begin[g] = static_cast<uint16_t>(h_spec.num_bkts);
        for (size_t bi = 0; bi < bkts.size(); ++bi) {
            if (!bkt_used[bi] || bkts[bi].gid != g || bkts[bi].resolved) continue;
            if (h_spec.num_bkts >= kGroupedQHistMaxLiveBkts) return kQuantileHistFallback;
            const uint32_t cb = h_spec.num_bkts++;
            old_to_compact[bi] = static_cast<int32_t>(cb);
            h_spec.bkt_mask[cb] = bkts[bi].mask;
            h_spec.bkt_val[cb] = bkts[bi].val;
            compact_bkt_off.push_back(static_cast<uint32_t>(total_cand));
            compact_bkt_cnt.push_back(bkts[bi].count);
            total_cand += bkts[bi].count;
        }
        h_spec.grp_bkt_end[g] = static_cast<uint16_t>(h_spec.num_bkts);
    }

    if (total_cand > static_cast<uint64_t>(kGroupedQHistMaxCandRows)) {
        return kQuantileHistFallback;
    }

    DeviceBuf d_sorted_keys;
    if (total_cand > 0ULL) {
        const uint32_t tc = static_cast<uint32_t>(total_cand);
        const uint32_t nb = h_spec.num_bkts;
        DeviceBuf d_spec, d_bkt_cur, d_keys_a, d_keys_b, d_bkt_a, d_bkt_b, d_rtmp;
        if (!d_spec.Alloc(sizeof(GroupedQHistCompactSpec), &tracker) ||
            !d_bkt_cur.Alloc(nb * sizeof(uint32_t), &tracker) ||
            !d_keys_a.Alloc(static_cast<size_t>(tc) * sizeof(KeyT), &tracker) ||
            !d_keys_b.Alloc(static_cast<size_t>(tc) * sizeof(KeyT), &tracker) ||
            !d_bkt_a.Alloc(static_cast<size_t>(tc) * sizeof(uint32_t), &tracker) ||
            !d_bkt_b.Alloc(static_cast<size_t>(tc) * sizeof(uint32_t), &tracker)) {
            return kQuantileHistFallback;
        }
        if (HipFail(hipMemcpyAsync(d_spec.ptr, &h_spec, sizeof(GroupedQHistCompactSpec),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_bkt_cur.ptr, compact_bkt_off.data(), nb * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        ExtQuantileGroupedCompactCandKernel<KeyT><<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, agg_filter, d_row_gids, num_rows, ng,
            d_spec.As<GroupedQHistCompactSpec>(), d_bkt_cur.As<uint32_t>(), d_keys_a.As<KeyT>(),
            d_bkt_a.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        size_t tmp1 = 0;
        size_t tmp2 = 0;
        const uint32_t bkt_end_bit = QuantileBitsForCount(nb);
        if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                nullptr, tmp1, d_keys_a.As<KeyT>(), d_keys_b.As<KeyT>(), d_bkt_a.As<uint32_t>(),
                d_bkt_b.As<uint32_t>(), tc, false, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (nb > 1u &&
            HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                nullptr, tmp2, d_bkt_b.As<uint32_t>(), d_bkt_a.As<uint32_t>(), d_keys_b.As<KeyT>(),
                d_keys_a.As<KeyT>(), tc, false, bkt_end_bit, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const size_t tmp_bytes = std::max<size_t>(16u, std::max(tmp1, tmp2));
        if (!d_rtmp.Alloc(tmp_bytes, &tracker)) return kQuantileHistFallback;
        size_t s1 = d_rtmp.bytes;
        if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                d_rtmp.ptr, s1, d_keys_a.As<KeyT>(), d_keys_b.As<KeyT>(), d_bkt_a.As<uint32_t>(),
                d_bkt_b.As<uint32_t>(), tc, false, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (nb > 1u) {
            size_t s2 = d_rtmp.bytes;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                    d_rtmp.ptr, s2, d_bkt_b.As<uint32_t>(), d_bkt_a.As<uint32_t>(),
                    d_keys_b.As<KeyT>(), d_keys_a.As<KeyT>(), tc, false, bkt_end_bit, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            d_sorted_keys = std::move(d_keys_a);
        } else {
            d_sorted_keys = std::move(d_keys_b);
        }
    }

    // Build finalize descriptors for all q_count quantiles and write in one batched upload.
    std::vector<GroupedQHistFinalItem> h_items(static_cast<size_t>(q_count) * ng);
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        for (uint32_t g = 0u; g < ng; ++g) {
            const size_t idx = static_cast<size_t>(qi) * ng + g;
            GroupedQHistFinalItem &it = h_items[idx];
            it = GroupedQHistFinalItem{};
            it.is_cont = is_cont;
            if (grp_empty[g] != 0u) {
                it.is_null = 1u;
                continue;
            }
            const auto &lr = lo_refs[idx];
            if (lr.resolved) {
                it.lo_direct = 1u;
                it.lo_key = lr.direct_key;
            } else {
                if (lr.bkt_idx < 0 ||
                    static_cast<size_t>(lr.bkt_idx) >= old_to_compact.size() ||
                    old_to_compact[static_cast<size_t>(lr.bkt_idx)] < 0) {
                    return kQuantileHistFallback;
                }
                const uint32_t cb =
                    static_cast<uint32_t>(old_to_compact[static_cast<size_t>(lr.bkt_idx)]);
                it.lo_direct = 0u;
                it.lo_cand_idx = compact_bkt_off[cb] + lr.rank_in_bkt;
            }
            if (is_cont != 0u) {
                const auto &hr = hi_refs[idx];
                if (hr.resolved) {
                    it.hi_direct = 1u;
                    it.hi_key = hr.direct_key;
                } else {
                    if (hr.bkt_idx < 0 ||
                        static_cast<size_t>(hr.bkt_idx) >= old_to_compact.size() ||
                        old_to_compact[static_cast<size_t>(hr.bkt_idx)] < 0) {
                        return kQuantileHistFallback;
                    }
                    const uint32_t cb =
                        static_cast<uint32_t>(old_to_compact[static_cast<size_t>(hr.bkt_idx)]);
                    it.hi_direct = 0u;
                    it.hi_cand_idx = compact_bkt_off[cb] + hr.rank_in_bkt;
                }
                it.frac = q_fracs[idx];
            }
        }
    }

    DeviceBuf d_items;
    DeviceBuf d_any_nulls;
    const size_t items_bytes = h_items.size() * sizeof(GroupedQHistFinalItem);
    if (!d_items.Alloc(items_bytes, &tracker) ||
        !d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker)) {
        return kQuantileHistFallback;
    }
    if (HipFail(hipMemcpyAsync(d_items.ptr, h_items.data(), items_bytes, hipMemcpyHostToDevice,
                               stream)) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        TenzzaColumnView &dst = destinations[orig];
        GroupedQHistDstDesc dd{dst.d_data, dst.d_valid_bits, dst.dtype};
        ExtQuantileGroupedHistFinalizeKernel<KeyT><<<1u, kBlockThreads, 0, stream>>>(
            d_sorted_keys.As<KeyT>(), d_items.As<GroupedQHistFinalItem>() + static_cast<size_t>(qi) * ng,
            ng, ad.val_col.dtype, dd, d_any_nulls.As<uint32_t>() + qi);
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
        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
        finished[orig] = true;
    }
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// Direct 64-bit Value + uint16_t GID 2-Step Radix Sort for Medium-G (65..65535)
// Eliminates CountingScatter's random scatter + large-group repack + scatter-back
// passes while cutting gid sort payload in half (2 bytes vs 4 bytes) and using
// ~1.2 GB less VRAM than CountingScatter on 100M-row 64-bit inputs.
// ---------------------------------------------------------------------------

__launch_bounds__(256, 4)
__global__ void ExtPackValidGid16Key64Kernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                             const uint32_t *d_row_gids, uint64_t num_rows,
                                             uint32_t num_groups, uint64_t *d_keys_out,
                                             uint16_t *d_gids_out, uint32_t *d_cnt) {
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
        uint64_t ord = 0ULL;
        uint16_t g16 = 0u;
        if (r < row_end) {
            const uint32_t gid = StreamLoadU32(&d_row_gids[r]);
            if (gid < num_groups && (agg_filter == nullptr || RowIsValid(agg_filter, r)) &&
                ColRowValidFixed(val_col, r)) {
                ord = EncodeTotalOrderKey64Fixed(val_col, r);
                g16 = static_cast<uint16_t>(gid);
                keep = 1u;
            }
        }
        const uint32_t pos = BlockCompactAlloc256(keep, d_cnt, s_scan, s_chunk, s_base);
        if (keep != 0u) {
            d_keys_out[pos] = ord;
            d_gids_out[pos] = g16;
        }
    }
}

__global__ void ExtFindU16GroupRangesKernel(const uint16_t *d_sorted_gids, uint32_t vcnt,
                                            uint32_t *d_grp_start, uint32_t *d_grp_end) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<uint64_t>(vcnt); i += stride) {
        const uint32_t g = static_cast<uint32_t>(d_sorted_gids[i]);
        if (i == 0ULL || g != static_cast<uint32_t>(d_sorted_gids[i - 1ULL])) {
            d_grp_start[g] = static_cast<uint32_t>(i);
        }
        if (i + 1ULL == static_cast<uint64_t>(vcnt) ||
            g != static_cast<uint32_t>(d_sorted_gids[i + 1ULL])) {
            d_grp_end[g] = static_cast<uint32_t>(i + 1ULL);
        }
    }
}

__global__ void ExtFinalizeQuantileSorted64Kernel(const uint64_t *d_sorted_keys,
                                                  const uint32_t *d_grp_start,
                                                  const uint32_t *d_grp_end, uint64_t out_groups,
                                                  int32_t src_dtype, uint8_t is_cont, double q,
                                                  uint8_t desc, void *dst_data, int32_t dst_dtype,
                                                  uint64_t *dst_valid, uint32_t *d_any_null) {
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
                const uint32_t idx = ComputeQuantileDiscIndex(n, q, desc);
                WriteDecodedValueConverted(dst_data, dst_dtype, g, src_dtype,
                                           d_sorted_keys[start + idx]);
                vf = 1u;
            } else {
                uint32_t lo_i = 0u;
                uint32_t hi_i = 0u;
                double frac = 0.0;
                ComputeQuantileContBounds(n, q, desc, lo_i, hi_i, frac);
                WriteQuantileCont64(dst_data, dst_dtype, g, src_dtype, d_sorted_keys[start + lo_i],
                                    d_sorted_keys[start + hi_i], frac);
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

inline int32_t TryEvalGroupedQuantilesDirect64Sort(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
    const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices, uint32_t q_count,
    const GaggAggSet &aggs, const uint32_t *d_row_gids, uint64_t num_rows, uint64_t out_groups,
    TenzzaColumnView *destinations, bool *finished, ScratchBudgetTracker &tracker,
    bool &handled_out) {
    handled_out = false;
    if (d_row_gids == nullptr || num_rows == 0ULL || num_rows > 0xFFFFFFFFULL ||
        out_groups <= 64ULL || out_groups > 65535ULL || num_rows < out_groups * 512ULL) {
        return TENZZA_AGG_OK;
    }

    const unsigned int gid_end_bit = static_cast<unsigned int>(QuantileBitsForCount(out_groups));
    size_t t1_est = 0u;
    size_t t2_est = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(
            nullptr, t1_est, static_cast<const uint64_t *>(nullptr),
            static_cast<uint64_t *>(nullptr), static_cast<const uint16_t *>(nullptr),
            static_cast<uint16_t *>(nullptr), static_cast<size_t>(num_rows), false, nullptr)) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBits(
            nullptr, t2_est, static_cast<const uint16_t *>(nullptr),
            static_cast<uint16_t *>(nullptr), static_cast<const uint64_t *>(nullptr),
            static_cast<uint64_t *>(nullptr), static_cast<size_t>(num_rows), false, gid_end_bit,
            nullptr))) {
        return TENZZA_AGG_OK;
    }
    const uint64_t need_bytes =
        static_cast<uint64_t>(num_rows) * (sizeof(uint64_t) + sizeof(uint16_t)) * 2ULL +
        static_cast<uint64_t>(std::max(t1_est, t2_est)) + out_groups * 2ULL * sizeof(uint32_t) +
        (16ULL << 20);
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(-1);
    size_t free_b = 0u;
    size_t total_b = 0u;
    uint64_t soft_cap = (prof.total_vram_bytes > 0ULL) ? (prof.total_vram_bytes / 2ULL)
                                                       : (2ULL << 30);
    if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u) {
        const uint64_t min_res = std::min<uint64_t>(prof.ScratchReserveBytes(), 512ULL << 20);
        soft_cap = (static_cast<uint64_t>(free_b) > min_res)
                       ? (static_cast<uint64_t>(free_b) - min_res)
                       : 0ULL;
    }
    if (need_bytes > soft_cap || (tracker.budget_bytes > 0ULL && !tracker.CanReserve(need_bytes))) {
        return TENZZA_AGG_OK;
    }

    DeviceBuf d_keys_a, d_gids_a, d_cnt, d_keys_b, d_gids_b, d_rtmp, d_grp_start, d_grp_end,
        d_any_nulls;
    StreamSyncGuard sync_guard;
    if (!d_keys_a.Alloc(static_cast<size_t>(num_rows) * sizeof(uint64_t), &tracker) ||
        !d_gids_a.Alloc(static_cast<size_t>(num_rows) * sizeof(uint16_t), &tracker) ||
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
    ExtPackValidGid16Key64Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, agg_filter, d_row_gids, num_rows, static_cast<uint32_t>(out_groups),
        d_keys_a.As<uint64_t>(), d_gids_a.As<uint16_t>(), d_cnt.As<uint32_t>());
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

    const size_t vn = static_cast<size_t>(vcnt);
    size_t t1 = 0u;
    size_t t2 = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(
            nullptr, t1, d_keys_a.As<uint64_t>(), static_cast<uint64_t *>(nullptr),
            d_gids_a.As<uint16_t>(), static_cast<uint16_t *>(nullptr), vn, false, nullptr)) ||
        HipFail(tenzza::runtime::prim::RadixSortPairsBits(
            nullptr, t2, static_cast<const uint16_t *>(nullptr), static_cast<uint16_t *>(nullptr),
            static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr), vn, false,
            gid_end_bit, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const size_t g = static_cast<size_t>(out_groups);
    if (!d_keys_b.Alloc(vn * sizeof(uint64_t), &tracker) ||
        !d_gids_b.Alloc(vn * sizeof(uint16_t), &tracker) ||
        !d_rtmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker) ||
        !d_grp_start.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_grp_end.Alloc(g * sizeof(uint32_t), &tracker) ||
        !d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }

    size_t s1 = d_rtmp.bytes;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(
            d_rtmp.ptr, s1, d_keys_a.As<uint64_t>(), d_keys_b.As<uint64_t>(),
            d_gids_a.As<uint16_t>(), d_gids_b.As<uint16_t>(), vn, false, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    size_t s2 = d_rtmp.bytes;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBits(
            d_rtmp.ptr, s2, d_gids_b.As<uint16_t>(), d_gids_a.As<uint16_t>(),
            d_keys_b.As<uint64_t>(), d_keys_a.As<uint64_t>(), vn, false, gid_end_bit, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipMemsetAsync(d_grp_start.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_grp_end.ptr, 0, g * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t fgrid = std::max<uint32_t>(1u, GridBlocksFor(vcnt));
    ExtFindU16GroupRangesKernel<<<fgrid, kBlockThreads, 0, stream>>>(
        d_gids_a.As<uint16_t>(), vcnt, d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        TenzzaColumnView &dst = destinations[orig];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        ExtFinalizeQuantileSorted64Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_keys_a.As<uint64_t>(), d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(),
            out_groups, ad.val_col.dtype, is_cont, es.quantile_q, es.quantile_desc, dst.d_data,
            dst.dtype, dst.d_valid_bits, d_any_nulls.As<uint32_t>() + qi);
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
        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
        finished[orig] = true;
    }
    handled_out = true;
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg
