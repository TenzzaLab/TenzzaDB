// SPDX-License-Identifier: Apache-2.0
// Resident GPU grouped fixed multi-agg host orchestrator (ResGroupedFixedMultiAgg)
// and C ABI export tenzza_agg_res_fixed_multi.

#include "ops/agg/agg_res_fixed_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"

namespace tenzza::storage::internal {
using namespace res_multi_agg;

namespace {

// ============================================================================
// 8. Host Helpers: ZoneMap Pruning, Domain Detection, Pass 2 Driver
// ============================================================================
static void SelectActiveMultiBlocks(uint64_t row_count, int num_filters,
                                    const TenzzaResAggFilter *filters,
                                    const GpuFixedCol *const *filt_cols,
                                    std::vector<uint32_t> &out_active_blks) {
    const uint32_t num_blocks = static_cast<uint32_t>((row_count + 65535ULL) / 65536ULL);
    out_active_blks.clear();
    out_active_blks.reserve(num_blocks);
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        bool keep = true;
        for (int f = 0; f < num_filters; ++f) {
            const GpuFixedCol &c = *filt_cols[f];
            const TenzzaResAggFilter &fl = filters[f];
            if (fl.pred_op == TENZZA_MA_PRED_IS_NULL) {
                if (!c.has_null) {
                    keep = false;
                    break;
                }
                continue;
            }
            if (b >= c.h_blk_min.size() || b >= c.h_blk_max.size()) continue;
            const int64_t bmin = c.h_blk_min[b];
            const int64_t bmax = c.h_blk_max[b];
            if (bmin > bmax) {
                // Entire 64K block is NULL: IS_NOT_NULL and all comparisons fail.
                keep = false;
                break;
            }
            if (fl.pred_op == TENZZA_MA_PRED_IS_NOT_NULL) continue;
            const int64_t v = fl.val;
            switch (fl.pred_op) {
            case TENZZA_MA_PRED_EQ:
                if (v < bmin || v > bmax) keep = false;
                break;
            case TENZZA_MA_PRED_NE:
                if (bmin == v && bmax == v) keep = false;
                break;
            case TENZZA_MA_PRED_LT:
                if (bmin >= v) keep = false;
                break;
            case TENZZA_MA_PRED_LE:
                if (bmin > v) keep = false;
                break;
            case TENZZA_MA_PRED_GT:
                if (bmax <= v) keep = false;
                break;
            case TENZZA_MA_PRED_GE:
                if (bmax < v) keep = false;
                break;
            default:
                break;
            }
            if (!keep) break;
        }
        if (keep) out_active_blks.push_back(b);
    }
}

static bool TryGetSmallKeyDomain(const TenzzaResAggKey &k, const GpuFixedCol &col,
                                 int64_t &out_base, uint32_t &out_span) {
    switch (k.transform) {
    case TENZZA_MA_KEY_TS_HOUR:
        out_base = 0LL;
        out_span = 24u;
        return true;
    case TENZZA_MA_KEY_TS_MINUTE:
        out_base = 0LL;
        out_span = 60u;
        return true;
    case TENZZA_MA_KEY_DATE_DAY:
        out_base = 1LL;
        out_span = 31u;
        return true;
    case TENZZA_MA_KEY_DATE_MONTH:
        out_base = 1LL;
        out_span = 12u;
        return true;
    case TENZZA_MA_KEY_COND_NE:
    case TENZZA_MA_KEY_COND_EQ:
    case TENZZA_MA_KEY_COND_GT:
    case TENZZA_MA_KEY_COND_GE:
    case TENZZA_MA_KEY_COND_LT:
    case TENZZA_MA_KEY_COND_LE:
        out_base = 0LL;
        out_span = 2u;
        return true;
    case TENZZA_MA_KEY_DATE_YEAR: {
        if (col.max_val < col.min_val) {
            out_base = 0LL;
            out_span = 1u;
            return true;
        }
        if (col.min_val < -100000000000LL || col.max_val > 100000000000LL) return false;
        int64_t y0 = 0, m0 = 0, d0 = 0, y1 = 0, m1 = 0, d1 = 0;
        CivilFromDays(col.min_val, y0, m0, d0);
        CivilFromDays(col.max_val, y1, m1, d1);
        if (y1 >= y0) {
            const uint64_t diff = static_cast<uint64_t>(y1) - static_cast<uint64_t>(y0);
            if (diff < static_cast<uint64_t>(kDirectMaxSlots)) {
                out_base = y0;
                out_span = static_cast<uint32_t>(diff + 1ULL);
                return true;
            }
        }
        return false;
    }
    case TENZZA_MA_KEY_IDENTITY: {
        if (col.max_val < col.min_val) {
            out_base = 0LL;
            out_span = 1u;
            return true;
        }
        const uint64_t diff =
            static_cast<uint64_t>(col.max_val) - static_cast<uint64_t>(col.min_val);
        if (diff < static_cast<uint64_t>(kDirectMaxSlots)) {
            out_base = col.min_val;
            out_span = static_cast<uint32_t>(diff + 1ULL);
            return true;
        }
        return false;
    }
    default:
        return false;
    }
}

static void WriteEmptyAggOutputs(int num_aggs, int max_out,
                                 uint64_t *out_agg_lo, int64_t *out_agg_hi,
                                 int64_t *out_agg_cnt) {
    const size_t stride = static_cast<size_t>(max_out);
    for (int a = 0; a < num_aggs; ++a) {
        const size_t idx = static_cast<size_t>(a) * stride;
        out_agg_lo[idx] = 0ULL;
        if (out_agg_hi) out_agg_hi[idx] = 0LL;
        out_agg_cnt[idx] = 0LL;
    }
}

// Run Pass 2 for all arbitrary-domain COUNT(DISTINCT) aggregates.
// Uses unused scratch tail after `scratch_tail` when it fits, otherwise RAII ScopedDevBuf.
template <bool IsDirect>
static int RunGroupedArbDistinctPass2(
    tenzza::runtime::arena_pool::ExecSlotLease &sc, uint8_t *scratch_tail, size_t scratch_tail_bytes,
    const DevBlockDomain &dom, const DevFilterPack &fp, const DevKeyPack &kp,
    const DevDirectKeyDesc &dk, const DevAggPack &ap,
    const uint64_t *d_ht, uint32_t ht_mask,
    const uint32_t *d_slot_gid,
    uint32_t G, uint64_t total_matched_rows,
    const uint64_t *h_group_rows_opt,
    uint64_t *out_agg_lo, int64_t *out_agg_hi, int64_t *out_agg_cnt,
    int max_out) {
    hipStream_t stream = sc.stream();
    const uint32_t grid = BlockDomainGrid(dom);
    const size_t out_stride = static_cast<size_t>(max_out);

    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (!ai.is_arb_distinct) continue;

        uint64_t *dst_lo = out_agg_lo + static_cast<size_t>(a) * out_stride;
        int64_t *dst_hi = out_agg_hi ? (out_agg_hi + static_cast<size_t>(a) * out_stride) : nullptr;
        int64_t *dst_cnt = out_agg_cnt + static_cast<size_t>(a) * out_stride;

        bool solved = false;

        // Fast sub-path: L2-resident inline per-group hash sets when G <= 256
        if (G <= kInlineDistMaxGroups && h_group_rows_opt != nullptr) {
            std::vector<uint32_t> sub_off(G, 0u);
            std::vector<uint32_t> sub_cap(G, 0u);
            for (int mode = 0; mode < 2 && !solved; ++mode) {
                uint64_t total_sub = 0ULL;
                bool fits = true;
                for (uint32_t g = 0u; g < G; ++g) {
                    const uint64_t gr = h_group_rows_opt[g];
                    uint64_t est = (mode == 0)
                                       ? ((gr <= 8192ULL) ? (gr * 2ULL)
                                                          : std::max<uint64_t>(16384ULL, (gr + 3ULL) / 4ULL))
                                       : (gr * 2ULL);
                    est = std::max<uint64_t>(64ULL, est);
                    est = (est + 63ULL) & ~63ULL;
                    if (est > kInlineDistMaxPerGroup || total_sub + est > kInlineDistMaxTotalSlots) {
                        fits = false;
                        break;
                    }
                    sub_off[g] = static_cast<uint32_t>(total_sub);
                    sub_cap[g] = static_cast<uint32_t>(est);
                    total_sub += est;
                }
                if (!fits) break;

                const size_t need =
                    Align256(size_t(G) * sizeof(uint32_t)) * 3u + // sub_off, sub_cap, zero_seen
                    Align256(size_t(G) * sizeof(uint64_t)) +      // dist_cnt
                    Align256(size_t(total_sub) * sizeof(uint64_t)) +
                    Align256(sizeof(uint32_t));
                ScopedDevBuf owned;
                uint8_t *base = nullptr;
                if (need <= scratch_tail_bytes) {
                    base = scratch_tail;
                } else {
                    if (!owned.Alloc(need, stream)) break;
                    base = static_cast<uint8_t *>(owned.ptr);
                }

                BumpAlloc ba(base, need);
                uint32_t *d_sub_off = ba.Alloc<uint32_t>(G);
                uint32_t *d_sub_cap = ba.Alloc<uint32_t>(G);
                uint32_t *d_zero = ba.Alloc<uint32_t>(G);
                uint64_t *d_dcnt = ba.Alloc<uint64_t>(G);
                uint32_t *d_retry = ba.Alloc<uint32_t>(1);
                uint64_t *d_vsets = ba.Alloc<uint64_t>(total_sub);

                if (tenzza::runtime::StageH2DAsync(d_sub_off, sub_off.data(),
                                                   size_t(G) * sizeof(uint32_t), 0, stream) !=
                        TENZZA_PRIM_OK ||
                    tenzza::runtime::StageH2DAsync(d_sub_cap, sub_cap.data(),
                                                   size_t(G) * sizeof(uint32_t), 0, stream) !=
                        TENZZA_PRIM_OK ||
                    hipMemsetAsync(d_zero, 0, size_t(G) * sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_dcnt, 0, size_t(G) * sizeof(uint64_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_vsets, 0, size_t(total_sub) * sizeof(uint64_t), stream) !=
                        hipSuccess) {
                    return -1;
                }

                LaunchGroupedInlineDistinct(
                    IsDirect, grid, stream, dom, fp, kp, dk, d_ht, ht_mask, d_slot_gid,
                    ai.d_data, ai.width, ai.d_valid,
                    d_sub_off, d_sub_cap, G, d_vsets, d_dcnt, d_zero, d_retry);

                const size_t hneed = Align256(size_t(G) * sizeof(uint64_t)) +
                                     Align256(size_t(G) * sizeof(uint32_t)) + 256u;
                if (hneed > sc.h_meta_cap() && !sc.Ensure(0u, hneed)) return -2;
                uint64_t *h_dcnt = reinterpret_cast<uint64_t *>(sc.h_meta());
                uint32_t *h_zero =
                    reinterpret_cast<uint32_t *>(sc.h_meta() + Align256(size_t(G) * sizeof(uint64_t)));
                uint32_t *h_retry = reinterpret_cast<uint32_t *>(
                    sc.h_meta() + Align256(size_t(G) * sizeof(uint64_t)) +
                    Align256(size_t(G) * sizeof(uint32_t)));
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_dcnt, d_dcnt, size_t(G) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_zero, d_zero, size_t(G) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (*h_retry == 0u) {
                    for (uint32_t g = 0u; g < G; ++g) {
                        const uint64_t dc = h_dcnt[g] + (h_zero[g] ? 1ULL : 0ULL);
                        dst_lo[g] = dc;
                        if (dst_hi) dst_hi[g] = 0LL;
                        dst_cnt[g] = static_cast<int64_t>(dc);
                    }
                    solved = true;
                }
            }
        }

        // General sub-path: tagged lock-free owner-row (gid, val) dedup hash table
        if (!solved) {
            const uint64_t est = std::max<uint64_t>(4096ULL, total_matched_rows * 2ULL);
            uint64_t dcap = std::min<uint64_t>(NextPow2U64(est), 1ULL << 22);
            const uint64_t kMaxDistCap = 1ULL << 27; // up to 128M slots (1 GiB)

            while (dcap <= kMaxDistCap && !solved) {
                const size_t need =
                    Align256(size_t(G) * sizeof(uint64_t)) +
                    Align256(size_t(dcap) * sizeof(uint64_t)) +
                    Align256(sizeof(uint32_t));
                ScopedDevBuf owned;
                uint8_t *base = nullptr;
                if (need <= scratch_tail_bytes) {
                    base = scratch_tail;
                } else {
                    if (!owned.Alloc(need, stream)) return -2;
                    base = static_cast<uint8_t *>(owned.ptr);
                }

                BumpAlloc ba(base, need);
                uint64_t *d_dcnt = ba.Alloc<uint64_t>(G);
                uint32_t *d_retry = ba.Alloc<uint32_t>(1);
                uint64_t *d_dist_ht = ba.Alloc<uint64_t>(dcap);

                if (hipMemsetAsync(d_dcnt, 0, size_t(G) * sizeof(uint64_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_dist_ht, 0, size_t(dcap) * sizeof(uint64_t), stream) !=
                        hipSuccess) {
                    return -1;
                }

                LaunchGroupedTaggedDistinct(
                    IsDirect, grid, stream, dom, fp, kp, dk, d_ht, ht_mask, d_slot_gid,
                    ai.d_data, ai.width, ai.d_valid,
                    d_dist_ht, static_cast<uint32_t>(dcap - 1ULL), d_dcnt, d_retry);

                uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (*h_retry == 0u) {
                    if (hipMemcpyAsync(dst_lo, d_dcnt, size_t(G) * sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return -1;
                    }
                    for (uint32_t g = 0u; g < G; ++g) {
                        if (dst_hi) dst_hi[g] = 0LL;
                        dst_cnt[g] = static_cast<int64_t>(dst_lo[g]);
                    }
                    solved = true;
                } else {
                    if (dcap == kMaxDistCap) break;
                    dcap = std::min<uint64_t>(dcap << 2u, kMaxDistCap);
                }
            }
            if (!solved) return -2;
        }
    }
    return 0;
}

} // namespace

// ============================================================================
// 9. Public Entry Point: ResGroupedFixedMultiAgg
// ============================================================================
int ResGroupedFixedMultiAgg(
    uint64_t table_hash, uint64_t row_count,
    const TenzzaResAggFilter *filters, int num_filters,
    const TenzzaResAggKey *keys, int num_keys,
    const TenzzaResAggSpec *aggs, int num_aggs,
    int64_t *out_keys, uint8_t *out_key_nulls,
    uint64_t *out_agg_lo, int64_t *out_agg_hi, int64_t *out_agg_cnt,
    int max_out, int *out_num_groups) {
    if (!out_num_groups || row_count == 0ULL || max_out < 0) return -1;
    *out_num_groups = 0;

    if (num_filters < 0 || num_filters > TENZZA_RES_MULTI_AGG_MAX_FILTERS) return -1;
    if (num_keys < 0 || num_keys > TENZZA_RES_MULTI_AGG_MAX_KEYS) return -1;
    if (num_aggs < 0 || num_aggs > TENZZA_RES_MULTI_AGG_MAX_AGGS) return -1;
    if (num_filters > 0 && !filters) return -1;
    if (num_keys > 0 && !keys) return -1;
    if (num_aggs > 0 && !aggs) return -1;
    if (num_keys > 0 && max_out > 0 && (!out_keys || !out_key_nulls)) return -1;
    if (num_aggs > 0 && max_out > 0 && (!out_agg_lo || !out_agg_cnt)) return -1;

    if (row_count >= 0xFFFFFFFEULL) return -2;
    if (num_keys == 0 && max_out < 1) return -2;

    // Validate opcodes and require out_agg_hi when 128-bit SUM/AVG is requested.
    bool needs_agg_hi = false;
    for (int f = 0; f < num_filters; ++f) {
        if (filters[f].pred_op < TENZZA_MA_PRED_EQ || filters[f].pred_op > TENZZA_MA_PRED_IS_NOT_NULL) {
            return -1;
        }
    }
    for (int k = 0; k < num_keys; ++k) {
        if (keys[k].transform < TENZZA_MA_KEY_IDENTITY || keys[k].transform > TENZZA_MA_KEY_COND_LE) {
            return -1;
        }
    }
    for (int a = 0; a < num_aggs; ++a) {
        const int32_t kind = aggs[a].kind;
        if (kind < TENZZA_MA_AGG_COUNT_STAR || kind > TENZZA_MA_AGG_COUNT_DISTINCT_I64) return -1;
        if (kind == TENZZA_MA_AGG_SUM_I64 || kind == TENZZA_MA_AGG_AVG_I64) needs_agg_hi = true;
        if (kind == TENZZA_MA_AGG_SUM_COND_COUNT) {
            if (aggs[a].aux_op < TENZZA_MA_PRED_EQ || aggs[a].aux_op > TENZZA_MA_PRED_GE) return -1;
        } else if (kind == TENZZA_MA_AGG_MIN_I64 || kind == TENZZA_MA_AGG_MAX_I64) {
            if (aggs[a].aux_op < TENZZA_MA_KEY_IDENTITY || aggs[a].aux_op > TENZZA_MA_KEY_COND_LE) return -1;
        }
    }
    if (needs_agg_hi && max_out > 0 && !out_agg_hi) return -1;

    // Collect and resolve all referenced resident TENZZA_COL_FIXED / TENZZA_COL_FIXED_COMP columns.
    // Under tight VRAM budgets where ShouldUseFixedCompTileStreaming triggers, run a zero-flat
    // 2M-row UnpackFixedCompTile streaming pass for ungrouped and bounded-span direct grouped aggs.
    std::unordered_map<uint32_t, std::shared_ptr<GpuColEntry>> entry_map;
    auto fetch_entry = [&](uint32_t col_id) -> std::shared_ptr<GpuColEntry> {
        auto it = entry_map.find(col_id);
        if (it != entry_map.end()) return it->second;
        auto e = Store().Find({table_hash, row_count, col_id, 0u});
        if (!e) return nullptr;
        if ((e->layout == TENZZA_COL_FIXED && e->fixed) ||
            (e->layout == TENZZA_COL_FIXED_COMP && e->fixed_comp)) {
            entry_map.emplace(col_id, e);
            return e;
        }
        return nullptr;
    };

    bool any_tile_stream = false;
    for (int f = 0; f < num_filters; ++f) {
        auto e = fetch_entry(filters[f].col_id);
        if (!e) return -2;
        if (e->layout == TENZZA_COL_FIXED_COMP && !Store().GetLazyFlat(e) &&
            ShouldUseFixedCompTileStreaming(*e->fixed_comp)) {
            any_tile_stream = true;
        }
    }
    for (int k = 0; k < num_keys; ++k) {
        auto e = fetch_entry(keys[k].col_id);
        if (!e) return -2;
        if (e->layout == TENZZA_COL_FIXED_COMP && !Store().GetLazyFlat(e) &&
            ShouldUseFixedCompTileStreaming(*e->fixed_comp)) {
            any_tile_stream = true;
        }
    }
    for (int a = 0; a < num_aggs; ++a) {
        if (aggs[a].kind == TENZZA_MA_AGG_COUNT_STAR) continue;
        auto e = fetch_entry(aggs[a].col_id);
        if (!e) return -2;
        if (e->layout == TENZZA_COL_FIXED_COMP && !Store().GetLazyFlat(e) &&
            ShouldUseFixedCompTileStreaming(*e->fixed_comp)) {
            any_tile_stream = true;
        }
    }

    // Tight-VRAM 2M-row UnpackFixedCompTile streaming path (zero full-column flat allocation!)
    if (any_tile_stream) {
        auto make_meta_stub = [](const std::shared_ptr<GpuColEntry> &e) -> GpuFixedCol {
            GpuFixedCol stub{};
            if (e->layout == TENZZA_COL_FIXED && e->fixed) {
                stub.rows = e->fixed->rows;
                stub.width = e->fixed->width;
                stub.has_null = e->fixed->has_null;
                stub.min_val = e->fixed->min_val;
                stub.max_val = e->fixed->max_val;
            } else {
                const auto &fc = *e->fixed_comp;
                stub.rows = fc.total_rows;
                stub.width = FixedCompAutoNarrowWidth(fc);
                stub.has_null = fc.has_null;
                stub.min_val = fc.has_minmax ? fc.min_val : INT64_MIN;
                stub.max_val = fc.has_minmax ? fc.max_val : INT64_MAX;
            }
            return stub;
        };

        DevAggPack tap{};
        tap.num_aggs = static_cast<uint32_t>(num_aggs);
        bool t_has_arb_distinct = false;
        bool t_has_minmax = false;
        for (int a = 0; a < num_aggs; ++a) {
            DevAggItem &ai = tap.items[a];
            ai.kind = aggs[a].kind;
            ai.aux_op = aggs[a].aux_op;
            ai.aux_val = aggs[a].aux_val;
            ai.lo_idx = -1;
            ai.hi_idx = -1;
            ai.cnt_idx = -1;
            if (aggs[a].kind == TENZZA_MA_AGG_COUNT_STAR) continue;
            const auto &e = entry_map[aggs[a].col_id];
            const GpuFixedCol stub = make_meta_stub(e);
            ai.width = stub.width;
            ai.zmin = stub.min_val;
            switch (aggs[a].kind) {
            case TENZZA_MA_AGG_COUNT_NONNULL:
                if (stub.has_null) ai.lo_idx = static_cast<int8_t>(tap.num_lo++);
                break;
            case TENZZA_MA_AGG_SUM_I64:
            case TENZZA_MA_AGG_AVG_I64:
                ai.lo_idx = static_cast<int8_t>(tap.num_lo++);
                ai.hi_idx = static_cast<int8_t>(tap.num_hi++);
                if (stub.has_null) ai.cnt_idx = static_cast<int8_t>(tap.num_cnt++);
                break;
            case TENZZA_MA_AGG_MIN_I64:
            case TENZZA_MA_AGG_MAX_I64:
                ai.lo_idx = static_cast<int8_t>(tap.num_lo++);
                if (stub.has_null) ai.cnt_idx = static_cast<int8_t>(tap.num_cnt++);
                t_has_minmax = true;
                break;
            case TENZZA_MA_AGG_SUM_COND_COUNT:
                ai.lo_idx = static_cast<int8_t>(tap.num_lo++);
                break;
            case TENZZA_MA_AGG_COUNT_DISTINCT_I64: {
                const bool have_mm =
                    (e->layout == TENZZA_COL_FIXED) || (e->fixed_comp && e->fixed_comp->has_minmax);
                const bool small_dom =
                    have_mm && (stub.max_val >= stub.min_val) &&
                    ((static_cast<uint64_t>(stub.max_val) - static_cast<uint64_t>(stub.min_val)) <
                     64ULL);
                if (small_dom) {
                    ai.is_small_distinct = 1u;
                    ai.lo_idx = static_cast<int8_t>(tap.num_lo++);
                } else {
                    ai.is_arb_distinct = 1u;
                    t_has_arb_distinct = true;
                }
                break;
            }
            default:
                break;
            }
        }

        DevDirectKeyDesc tdk{};
        bool t_use_direct = false;
        if (num_keys == 1) {
            const auto &ek0 = entry_map[keys[0].col_id];
            const bool have_mm0 =
                (ek0->layout == TENZZA_COL_FIXED) || (ek0->fixed_comp && ek0->fixed_comp->has_minmax);
            const GpuFixedCol s0 = make_meta_stub(ek0);
            int64_t b0 = 0LL;
            uint32_t sp0 = 0u;
            if ((have_mm0 || keys[0].transform != TENZZA_MA_KEY_IDENTITY) &&
                TryGetSmallKeyDomain(keys[0], s0, b0, sp0)) {
                const uint32_t slots0 = sp0 + (s0.has_null ? 1u : 0u);
                if (slots0 >= 1u && slots0 <= kDirectMaxSlots) {
                    tdk.num_keys = 1u;
                    tdk.total_slots = slots0;
                    tdk.base[0] = b0;
                    tdk.span[0] = sp0;
                    tdk.stride[0] = 1u;
                    t_use_direct = true;
                }
            }
        } else if (num_keys == 2) {
            const auto &ek0 = entry_map[keys[0].col_id];
            const auto &ek1 = entry_map[keys[1].col_id];
            const bool have_mm0 =
                (ek0->layout == TENZZA_COL_FIXED) || (ek0->fixed_comp && ek0->fixed_comp->has_minmax);
            const bool have_mm1 =
                (ek1->layout == TENZZA_COL_FIXED) || (ek1->fixed_comp && ek1->fixed_comp->has_minmax);
            const GpuFixedCol s0 = make_meta_stub(ek0);
            const GpuFixedCol s1 = make_meta_stub(ek1);
            int64_t b0 = 0LL, b1 = 0LL;
            uint32_t sp0 = 0u, sp1 = 0u;
            if ((have_mm0 || keys[0].transform != TENZZA_MA_KEY_IDENTITY) &&
                (have_mm1 || keys[1].transform != TENZZA_MA_KEY_IDENTITY) &&
                TryGetSmallKeyDomain(keys[0], s0, b0, sp0) &&
                TryGetSmallKeyDomain(keys[1], s1, b1, sp1)) {
                const uint32_t slots0 = sp0 + (s0.has_null ? 1u : 0u);
                const uint32_t slots1 = sp1 + (s1.has_null ? 1u : 0u);
                const uint64_t prod = static_cast<uint64_t>(slots0) * static_cast<uint64_t>(slots1);
                if (prod >= 1ULL && prod <= static_cast<uint64_t>(kDirectMaxSlots)) {
                    tdk.num_keys = 2u;
                    tdk.total_slots = static_cast<uint32_t>(prod);
                    tdk.base[0] = b0;
                    tdk.span[0] = sp0;
                    tdk.stride[0] = slots1;
                    tdk.base[1] = b1;
                    tdk.span[1] = sp1;
                    tdk.stride[1] = 1u;
                    t_use_direct = true;
                }
            }
        }

        if (!t_has_arb_distinct && (num_keys == 0 || t_use_direct)) {
            constexpr uint32_t kTileRows = 1u << 21; // 2M rows per tile
            constexpr uint32_t kTileBlks = kTileRows / 65536u;

            struct TileColSlot {
                uint32_t col_id = 0u;
                std::shared_ptr<GpuColEntry> entry;
                uint8_t dst_w = 8u;
                bool is_comp = false;
                void *d_tile_data = nullptr;
                uint8_t *d_tile_valid = nullptr;
            };
            std::vector<TileColSlot> tcols;
            std::unordered_map<uint32_t, size_t> col_to_slot;
            tcols.reserve(entry_map.size());
            size_t tile_buf_bytes = Align256(size_t(kTileBlks) * sizeof(uint32_t));
            for (const auto &kv : entry_map) {
                TileColSlot tc;
                tc.col_id = kv.first;
                tc.entry = kv.second;
                tc.is_comp = (kv.second->layout == TENZZA_COL_FIXED_COMP && kv.second->fixed_comp);
                if (tc.is_comp) {
                    tc.dst_w = FixedCompAutoNarrowWidth(*kv.second->fixed_comp);
                    tile_buf_bytes += Align256(size_t(kTileRows) * tc.dst_w);
                    if (kv.second->fixed_comp->has_null) {
                        tile_buf_bytes += Align256(size_t(kTileRows));
                    }
                } else {
                    tc.dst_w = kv.second->fixed->width;
                }
                col_to_slot.emplace(kv.first, tcols.size());
                tcols.push_back(std::move(tc));
            }

            const uint32_t S = (num_keys == 0) ? 1u : tdk.total_slots;
            size_t acc_bytes = 4096u;
            if (num_keys == 0) {
                acc_bytes += Align256(sizeof(uint64_t)) +
                             Align256(TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(uint64_t)) * 3u;
            } else {
                acc_bytes += Align256(size_t(S) * sizeof(uint64_t)) +
                             Align256(size_t(tap.num_lo) * size_t(S) * sizeof(uint64_t)) +
                             Align256(size_t(tap.num_hi) * size_t(S) * sizeof(int64_t)) +
                             Align256(size_t(tap.num_cnt) * size_t(S) * sizeof(uint64_t)) +
                             Align256(size_t(S) * sizeof(uint32_t)) +
                             Align256(size_t(num_aggs) * size_t(S) * sizeof(uint64_t)) * 3u;
            }

            const size_t tile_hmeta =
                (num_keys == 0) ? 4096u : (Align256(size_t(S) * sizeof(uint64_t)) + 4096u);
            auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::HEAVY,
                                                           tile_buf_bytes + acc_bytes);
            if (!sc || !sc.Ensure(tile_buf_bytes + acc_bytes, tile_hmeta)) return -2;
            hipStream_t stream = sc.stream();

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_tile_blks = ba.Alloc<uint32_t>(kTileBlks);
            for (auto &tc : tcols) {
                if (tc.is_comp) {
                    tc.d_tile_data = ba.Alloc<uint8_t>(size_t(kTileRows) * tc.dst_w);
                    if (tc.entry->fixed_comp->has_null) {
                        tc.d_tile_valid = ba.Alloc<uint8_t>(kTileRows);
                    }
                }
            }
            uint32_t h_tblks[kTileBlks];
            for (uint32_t b = 0u; b < kTileBlks; ++b) h_tblks[b] = b;
            if (hipMemcpyAsync(d_tile_blks, h_tblks, sizeof(h_tblks), hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                return -1;
            }

            DevFilterPack tfp{};
            tfp.num_filters = static_cast<uint32_t>(num_filters);
            for (int f = 0; f < num_filters; ++f) {
                tfp.items[f].val = filters[f].val;
                tfp.items[f].pred_op = filters[f].pred_op;
                tfp.items[f].width = tcols[col_to_slot[filters[f].col_id]].dst_w;
            }
            DevKeyPack tkp{};
            tkp.num_keys = static_cast<uint32_t>(num_keys);
            for (int k = 0; k < num_keys; ++k) {
                tkp.items[k].cmp_val = keys[k].cmp_val;
                tkp.items[k].transform = keys[k].transform;
                tkp.items[k].width = tcols[col_to_slot[keys[k].col_id]].dst_w;
            }

            auto bind_tile_ptrs = [&](uint64_t tile_start) {
                auto get_ptrs = [&](uint32_t cid, const void *&dd, const uint8_t *&dv) {
                    const auto &tc = tcols[col_to_slot[cid]];
                    if (tc.is_comp) {
                        dd = tc.d_tile_data;
                        dv = tc.d_tile_valid;
                    } else {
                        const auto &fc = *tc.entry->fixed;
                        dd = static_cast<const uint8_t *>(fc.d_data) +
                             static_cast<size_t>(tile_start) * fc.width;
                        dv = fc.d_valid ? (fc.d_valid + tile_start) : nullptr;
                    }
                };
                for (int f = 0; f < num_filters; ++f) {
                    get_ptrs(filters[f].col_id, tfp.items[f].d_data, tfp.items[f].d_valid);
                }
                for (int k = 0; k < num_keys; ++k) {
                    get_ptrs(keys[k].col_id, tkp.items[k].d_data, tkp.items[k].d_valid);
                }
                for (int a = 0; a < num_aggs; ++a) {
                    if (aggs[a].kind == TENZZA_MA_AGG_COUNT_STAR) continue;
                    get_ptrs(aggs[a].col_id, tap.items[a].d_data, tap.items[a].d_valid);
                }
            };

            if (num_keys == 0) {
                uint64_t *d_matched_rows = ba.Alloc<uint64_t>(1);
                uint64_t *d_out_lo = ba.Alloc<uint64_t>(TENZZA_RES_MULTI_AGG_MAX_AGGS);
                int64_t *d_out_hi = ba.Alloc<int64_t>(TENZZA_RES_MULTI_AGG_MAX_AGGS);
                uint64_t *d_out_cnt = ba.Alloc<uint64_t>(TENZZA_RES_MULTI_AGG_MAX_AGGS);

                uint64_t h_init_lo[TENZZA_RES_MULTI_AGG_MAX_AGGS]{};
                for (int a = 0; a < num_aggs; ++a) {
                    if (aggs[a].kind == TENZZA_MA_AGG_MIN_I64) {
                        h_init_lo[a] = static_cast<uint64_t>(INT64_MAX);
                    } else if (aggs[a].kind == TENZZA_MA_AGG_MAX_I64) {
                        h_init_lo[a] = static_cast<uint64_t>(INT64_MIN);
                    }
                }
                if (hipMemsetAsync(d_matched_rows, 0, sizeof(uint64_t), stream) != hipSuccess ||
                    hipMemcpyAsync(d_out_lo, h_init_lo, sizeof(h_init_lo), hipMemcpyHostToDevice,
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_out_hi, 0, TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(int64_t),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_out_cnt, 0, TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                                   stream) != hipSuccess) {
                    return -1;
                }

                for (uint64_t t0 = 0ULL; t0 < row_count; t0 += kTileRows) {
                    const uint32_t trows = static_cast<uint32_t>(
                        std::min<uint64_t>(kTileRows, row_count - t0));
                    for (auto &tc : tcols) {
                        if (tc.is_comp) {
                            if (UnpackFixedCompTile(*tc.entry->fixed_comp, t0, trows, tc.dst_w,
                                                    tc.d_tile_data, tc.d_tile_valid, stream) != 0) {
                                return -1;
                            }
                        }
                    }
                    bind_tile_ptrs(t0);
                    const uint32_t nblks = (trows + 65535u) / 65536u;
                    const DevBlockDomain tdom = MakeMultiBlockDomain(d_tile_blks, nblks, trows);
                    LaunchUngroupedMultiAgg(BlockDomainGrid(tdom), stream,
                        tdom, tfp, tap, d_matched_rows, d_out_lo, d_out_hi, d_out_cnt);
                    if (hipGetLastError() != hipSuccess) return -1;
                }

                uint64_t *h_meta_u64 = reinterpret_cast<uint64_t *>(sc.h_meta());
                uint64_t *h_lo = h_meta_u64 + 1;
                int64_t *h_hi = reinterpret_cast<int64_t *>(h_lo + TENZZA_RES_MULTI_AGG_MAX_AGGS);
                uint64_t *h_cnt = reinterpret_cast<uint64_t *>(h_hi + TENZZA_RES_MULTI_AGG_MAX_AGGS);
                if (hipMemcpyAsync(h_meta_u64, d_matched_rows, sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_lo, d_out_lo, TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_hi, d_out_hi, TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_cnt, d_out_cnt, TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }

                const uint64_t matched = h_meta_u64[0];
                const size_t out_stride = static_cast<size_t>(max_out);
                if (matched == 0ULL) {
                    WriteEmptyAggOutputs(num_aggs, max_out, out_agg_lo, out_agg_hi, out_agg_cnt);
                    *out_num_groups = 1;
                    return 0;
                }
                for (int a = 0; a < num_aggs; ++a) {
                    const DevAggItem &ai = tap.items[a];
                    const size_t idx = static_cast<size_t>(a) * out_stride;
                    if (out_agg_hi) out_agg_hi[idx] = 0LL;
                    switch (ai.kind) {
                    case TENZZA_MA_AGG_COUNT_STAR:
                        out_agg_lo[idx] = matched;
                        out_agg_cnt[idx] = static_cast<int64_t>(matched);
                        break;
                    case TENZZA_MA_AGG_COUNT_NONNULL: {
                        const uint64_t c = (ai.lo_idx >= 0) ? h_lo[a] : matched;
                        out_agg_lo[idx] = c;
                        out_agg_cnt[idx] = static_cast<int64_t>(c);
                        break;
                    }
                    case TENZZA_MA_AGG_SUM_I64:
                    case TENZZA_MA_AGG_AVG_I64:
                        out_agg_cnt[idx] = static_cast<int64_t>(h_cnt[a]);
                        if (h_cnt[a] > 0ULL) {
                            out_agg_lo[idx] = h_lo[a];
                            if (out_agg_hi) out_agg_hi[idx] = h_hi[a];
                        } else {
                            out_agg_lo[idx] = 0ULL;
                            if (out_agg_hi) out_agg_hi[idx] = 0LL;
                        }
                        break;
                    case TENZZA_MA_AGG_MIN_I64:
                    case TENZZA_MA_AGG_MAX_I64:
                        out_agg_cnt[idx] = static_cast<int64_t>(h_cnt[a]);
                        out_agg_lo[idx] = (h_cnt[a] > 0ULL) ? h_lo[a] : 0ULL;
                        break;
                    case TENZZA_MA_AGG_SUM_COND_COUNT:
                        out_agg_lo[idx] = h_lo[a];
                        out_agg_cnt[idx] = static_cast<int64_t>(matched);
                        break;
                    case TENZZA_MA_AGG_COUNT_DISTINCT_I64: {
                        const uint64_t pop = static_cast<uint64_t>(PopcountU64Host(h_lo[a]));
                        out_agg_lo[idx] = pop;
                        out_agg_cnt[idx] = static_cast<int64_t>(pop);
                        break;
                    }
                    default:
                        break;
                    }
                }
                *out_num_groups = 1;
                return 0;
            } else {
                // Direct-Indexed Grouped 2M-row Tile-Streaming Path
                uint64_t *d_rows = ba.Alloc<uint64_t>(S);
                uint64_t *d_lo_all =
                    tap.num_lo ? ba.Alloc<uint64_t>(size_t(tap.num_lo) * S) : nullptr;
                int64_t *d_hi_all =
                    tap.num_hi ? ba.Alloc<int64_t>(size_t(tap.num_hi) * S) : nullptr;
                uint64_t *d_cnt_all =
                    tap.num_cnt ? ba.Alloc<uint64_t>(size_t(tap.num_cnt) * S) : nullptr;
                uint32_t *d_active_slots = ba.Alloc<uint32_t>(S);
                uint64_t *d_out_lo = num_aggs ? ba.Alloc<uint64_t>(size_t(num_aggs) * S) : nullptr;
                int64_t *d_out_hi = num_aggs ? ba.Alloc<int64_t>(size_t(num_aggs) * S) : nullptr;
                int64_t *d_out_cnt = num_aggs ? ba.Alloc<int64_t>(size_t(num_aggs) * S) : nullptr;

                if (hipMemsetAsync(d_rows, 0, size_t(S) * sizeof(uint64_t), stream) != hipSuccess ||
                    (d_lo_all &&
                     hipMemsetAsync(d_lo_all, 0, size_t(tap.num_lo) * S * sizeof(uint64_t),
                                    stream) != hipSuccess) ||
                    (d_hi_all &&
                     hipMemsetAsync(d_hi_all, 0, size_t(tap.num_hi) * S * sizeof(int64_t),
                                    stream) != hipSuccess) ||
                    (d_cnt_all &&
                     hipMemsetAsync(d_cnt_all, 0, size_t(tap.num_cnt) * S * sizeof(uint64_t),
                                    stream) != hipSuccess)) {
                    return -1;
                }
                if (t_has_minmax) {
                    const uint32_t iblks = std::min<uint32_t>((S + 255u) / 256u, 1024u);
                    LaunchInitAggPlanes(iblks, stream, tap, S, d_lo_all);
                }

                for (uint64_t t0 = 0ULL; t0 < row_count; t0 += kTileRows) {
                    const uint32_t trows = static_cast<uint32_t>(
                        std::min<uint64_t>(kTileRows, row_count - t0));
                    for (auto &tc : tcols) {
                        if (tc.is_comp) {
                            if (UnpackFixedCompTile(*tc.entry->fixed_comp, t0, trows, tc.dst_w,
                                                    tc.d_tile_data, tc.d_tile_valid, stream) != 0) {
                                return -1;
                            }
                        }
                    }
                    bind_tile_ptrs(t0);
                    const uint32_t nblks = (trows + 65535u) / 65536u;
                    const DevBlockDomain tdom = MakeMultiBlockDomain(d_tile_blks, nblks, trows);
                    const uint32_t grid = BlockDomainGrid(tdom);
                    const size_t smem_bytes =
                        (1u + tap.num_lo + tap.num_hi + tap.num_cnt) * size_t(S) *
                        sizeof(uint64_t);
                    if (S <= kDirectSmemMaxSlots && smem_bytes <= kDirectSmemMaxBytes) {
                        LaunchDirectSmemMultiAgg(grid, smem_bytes, stream,
                            tdom, tfp, tkp, tdk, tap, d_rows, d_lo_all, d_hi_all, d_cnt_all);
                    } else {
                        LaunchDirectGlobalMultiAgg(grid, stream,
                            tdom, tfp, tkp, tdk, tap, d_rows, d_lo_all, d_hi_all, d_cnt_all);
                    }
                    if (hipGetLastError() != hipSuccess) return -1;
                }

                uint64_t *h_rows = reinterpret_cast<uint64_t *>(sc.h_meta());
                if (hipMemcpyAsync(h_rows, d_rows, size_t(S) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                std::vector<uint32_t> active_slots;
                active_slots.reserve(std::min<uint32_t>(S, 1024u));
                for (uint32_t s = 0u; s < S; ++s) {
                    if (h_rows[s] > 0ULL) active_slots.push_back(s);
                }
                const uint32_t G = static_cast<uint32_t>(active_slots.size());
                if (G == 0u) {
                    *out_num_groups = 0;
                    return 0;
                }
                if (G > static_cast<uint32_t>(max_out)) return -2;

                const size_t out_stride = static_cast<size_t>(max_out);
                for (uint32_t g = 0u; g < G; ++g) {
                    const uint32_t s = active_slots[g];
                    if (num_keys == 1) {
                        if (s == tdk.span[0]) {
                            out_keys[g] = 0LL;
                            out_key_nulls[g] = 1u;
                        } else {
                            out_keys[g] =
                                static_cast<int64_t>(static_cast<uint64_t>(tdk.base[0]) + s);
                            out_key_nulls[g] = 0u;
                        }
                    } else {
                        const uint32_t s0 = s / tdk.stride[0];
                        const uint32_t s1 = s % tdk.stride[0];
                        if (s0 == tdk.span[0]) {
                            out_keys[g] = 0LL;
                            out_key_nulls[g] = 1u;
                        } else {
                            out_keys[g] =
                                static_cast<int64_t>(static_cast<uint64_t>(tdk.base[0]) + s0);
                            out_key_nulls[g] = 0u;
                        }
                        if (s1 == tdk.span[1]) {
                            out_keys[out_stride + g] = 0LL;
                            out_key_nulls[out_stride + g] = 1u;
                        } else {
                            out_keys[out_stride + g] =
                                static_cast<int64_t>(static_cast<uint64_t>(tdk.base[1]) + s1);
                            out_key_nulls[out_stride + g] = 0u;
                        }
                    }
                }

                if (num_aggs > 0) {
                    if (tenzza::runtime::StageH2DAsync(d_active_slots, active_slots.data(),
                                                       size_t(G) * sizeof(uint32_t), 0,
                                                       stream) != TENZZA_PRIM_OK) {
                        return -1;
                    }
                    const uint32_t gblks = (G + 255u) / 256u;
                    LaunchDirectGatherAggs(gblks, stream,
                        d_active_slots, G, S, tap, d_rows, d_lo_all, d_hi_all, d_cnt_all,
                        d_out_lo, d_out_hi, d_out_cnt);
                    if (hipGetLastError() != hipSuccess) return -1;
                    for (int a = 0; a < num_aggs; ++a) {
                        const size_t src_off = static_cast<size_t>(a) * G;
                        const size_t dst_off = static_cast<size_t>(a) * out_stride;
                        if (hipMemcpyAsync(out_agg_lo + dst_off, d_out_lo + src_off,
                                           size_t(G) * sizeof(uint64_t), hipMemcpyDeviceToHost,
                                           stream) != hipSuccess ||
                            hipMemcpyAsync(out_agg_cnt + dst_off, d_out_cnt + src_off,
                                           size_t(G) * sizeof(int64_t), hipMemcpyDeviceToHost,
                                           stream) != hipSuccess) {
                            return -1;
                        }
                        if (out_agg_hi) {
                            if (hipMemcpyAsync(out_agg_hi + dst_off, d_out_hi + src_off,
                                               size_t(G) * sizeof(int64_t), hipMemcpyDeviceToHost,
                                               stream) != hipSuccess) {
                                return -1;
                            }
                        }
                    }
                    if (hipStreamSynchronize(stream) != hipSuccess) return -1;
                }
                *out_num_groups = static_cast<int>(G);
                return 0;
            }
        }
    }

    // Standard Tier-B path: resolve all referenced TENZZA_COL_FIXED / TENZZA_COL_FIXED_COMP columns via
    // ResolveFixedColView (keeping both entries and materialized flat views pinned across sync).
    std::unordered_map<uint32_t, std::shared_ptr<GpuFixedCol>> resolved_flat;
    auto resolve_fixed = [&](uint32_t col_id) -> const GpuFixedCol * {
        auto it = resolved_flat.find(col_id);
        if (it != resolved_flat.end()) return it->second.get();
        auto e = fetch_entry(col_id);
        if (!e) return nullptr;
        auto flat = ResolveFixedColView({table_hash, row_count, col_id, 0u}, e, nullptr);
        if (!flat) return nullptr;
        const GpuFixedCol *p = flat.get();
        resolved_flat.emplace(col_id, std::move(flat));
        return p;
    };

    const GpuFixedCol *filt_cols[TENZZA_RES_MULTI_AGG_MAX_FILTERS]{};
    const GpuFixedCol *key_cols[TENZZA_RES_MULTI_AGG_MAX_KEYS]{};

    DevFilterPack fp{};
    fp.num_filters = static_cast<uint32_t>(num_filters);
    for (int f = 0; f < num_filters; ++f) {
        const GpuFixedCol *c = resolve_fixed(filters[f].col_id);
        if (!c) return -2;
        filt_cols[f] = c;
        fp.items[f].d_data = c->d_data;
        fp.items[f].d_valid = c->d_valid;
        fp.items[f].val = filters[f].val;
        fp.items[f].pred_op = filters[f].pred_op;
        fp.items[f].width = c->width;
    }

    DevKeyPack kp{};
    kp.num_keys = static_cast<uint32_t>(num_keys);
    for (int k = 0; k < num_keys; ++k) {
        const GpuFixedCol *c = resolve_fixed(keys[k].col_id);
        if (!c) return -2;
        key_cols[k] = c;
        kp.items[k].d_data = c->d_data;
        kp.items[k].d_valid = c->d_valid;
        kp.items[k].cmp_val = keys[k].cmp_val;
        kp.items[k].transform = keys[k].transform;
        kp.items[k].width = c->width;
    }

    DevAggPack ap{};
    ap.num_aggs = static_cast<uint32_t>(num_aggs);
    bool has_arb_distinct = false;
    bool has_minmax = false;
    for (int a = 0; a < num_aggs; ++a) {
        DevAggItem &ai = ap.items[a];
        ai.kind = aggs[a].kind;
        ai.aux_op = aggs[a].aux_op;
        ai.aux_val = aggs[a].aux_val;
        ai.lo_idx = -1;
        ai.hi_idx = -1;
        ai.cnt_idx = -1;

        if (aggs[a].kind == TENZZA_MA_AGG_COUNT_STAR) {
            continue;
        }
        const GpuFixedCol *c = resolve_fixed(aggs[a].col_id);
        if (!c) return -2;
        ai.d_data = c->d_data;
        ai.d_valid = c->d_valid;
        ai.width = c->width;
        ai.zmin = c->min_val;

        switch (aggs[a].kind) {
        case TENZZA_MA_AGG_COUNT_NONNULL:
            if (c->has_null) ai.lo_idx = static_cast<int8_t>(ap.num_lo++);
            break;
        case TENZZA_MA_AGG_SUM_I64:
        case TENZZA_MA_AGG_AVG_I64:
            ai.lo_idx = static_cast<int8_t>(ap.num_lo++);
            ai.hi_idx = static_cast<int8_t>(ap.num_hi++);
            if (c->has_null) ai.cnt_idx = static_cast<int8_t>(ap.num_cnt++);
            break;
        case TENZZA_MA_AGG_MIN_I64:
        case TENZZA_MA_AGG_MAX_I64:
            ai.lo_idx = static_cast<int8_t>(ap.num_lo++);
            if (c->has_null) ai.cnt_idx = static_cast<int8_t>(ap.num_cnt++);
            has_minmax = true;
            break;
        case TENZZA_MA_AGG_SUM_COND_COUNT:
            ai.lo_idx = static_cast<int8_t>(ap.num_lo++);
            break;
        case TENZZA_MA_AGG_COUNT_DISTINCT_I64: {
            const bool small_dom =
                (c->max_val >= c->min_val) &&
                ((static_cast<uint64_t>(c->max_val) - static_cast<uint64_t>(c->min_val)) < 64ULL);
            if (small_dom) {
                ai.is_small_distinct = 1u;
                ai.lo_idx = static_cast<int8_t>(ap.num_lo++);
            } else {
                ai.is_arb_distinct = 1u;
                has_arb_distinct = true;
            }
            break;
        }
        default:
            break;
        }
    }

    // Host-side 64K-row ZoneMap block pruning across all filters
    std::vector<uint32_t> active_blks;
    SelectActiveMultiBlocks(row_count, num_filters, filters, filt_cols, active_blks);
    if (active_blks.empty()) {
        if (num_keys == 0) {
            WriteEmptyAggOutputs(num_aggs, max_out, out_agg_lo, out_agg_hi, out_agg_cnt);
            *out_num_groups = 1;
        } else {
            *out_num_groups = 0;
        }
        return 0;
    }

    const uint32_t num_active_blks = static_cast<uint32_t>(active_blks.size());
    const uint64_t active_row_ub =
        std::min<uint64_t>(row_count, static_cast<uint64_t>(num_active_blks) * 65536ULL);

    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::HEAVY, 0u);
    if (!sc) return -2;

    // =========================================================================
    // PATH 1: Ungrouped Multi-Agg (num_keys == 0)
    // =========================================================================
    if (num_keys == 0) {
        const size_t base_need =
            Align256(size_t(num_active_blks) * sizeof(uint32_t)) +
            Align256(sizeof(uint64_t)) +
            Align256(TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(uint64_t)) * 3u +
            4096u;
        if (!sc.Ensure(base_need)) return -2;
        hipStream_t stream = sc.stream();

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_active_blks = ba.Alloc<uint32_t>(num_active_blks);
        uint64_t *d_matched_rows = ba.Alloc<uint64_t>(1);
        uint64_t *d_out_lo = ba.Alloc<uint64_t>(TENZZA_RES_MULTI_AGG_MAX_AGGS);
        int64_t *d_out_hi = ba.Alloc<int64_t>(TENZZA_RES_MULTI_AGG_MAX_AGGS);
        uint64_t *d_out_cnt = ba.Alloc<uint64_t>(TENZZA_RES_MULTI_AGG_MAX_AGGS);

        uint64_t h_init_lo[TENZZA_RES_MULTI_AGG_MAX_AGGS]{};
        for (int a = 0; a < num_aggs; ++a) {
            if (aggs[a].kind == TENZZA_MA_AGG_MIN_I64) {
                h_init_lo[a] = static_cast<uint64_t>(INT64_MAX);
            } else if (aggs[a].kind == TENZZA_MA_AGG_MAX_I64) {
                h_init_lo[a] = static_cast<uint64_t>(INT64_MIN);
            }
        }

        if (hipMemcpyAsync(d_active_blks, active_blks.data(),
                           size_t(num_active_blks) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_matched_rows, 0, sizeof(uint64_t), stream) != hipSuccess ||
            hipMemcpyAsync(d_out_lo, h_init_lo, sizeof(h_init_lo),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_out_hi, 0, TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(int64_t),
                           stream) != hipSuccess ||
            hipMemsetAsync(d_out_cnt, 0, TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                           stream) != hipSuccess) {
            return -1;
        }

        const DevBlockDomain dom = MakeMultiBlockDomain(d_active_blks, num_active_blks, row_count);
        const uint32_t grid = BlockDomainGrid(dom);
        LaunchUngroupedMultiAgg(grid, stream,
            dom, fp, ap, d_matched_rows, d_out_lo, d_out_hi, d_out_cnt);

        uint64_t *h_meta_u64 = reinterpret_cast<uint64_t *>(sc.h_meta());
        uint64_t *h_lo = h_meta_u64 + 1;
        int64_t *h_hi = reinterpret_cast<int64_t *>(h_lo + TENZZA_RES_MULTI_AGG_MAX_AGGS);
        uint64_t *h_cnt = reinterpret_cast<uint64_t *>(h_hi + TENZZA_RES_MULTI_AGG_MAX_AGGS);

        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_meta_u64, d_matched_rows, sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_lo, d_out_lo, TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_hi, d_out_hi, TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(int64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_cnt, d_out_cnt, TENZZA_RES_MULTI_AGG_MAX_AGGS * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }

        const uint64_t matched = h_meta_u64[0];
        const size_t out_stride = static_cast<size_t>(max_out);
        if (matched == 0ULL) {
            WriteEmptyAggOutputs(num_aggs, max_out, out_agg_lo, out_agg_hi, out_agg_cnt);
            *out_num_groups = 1;
            return 0;
        }

        for (int a = 0; a < num_aggs; ++a) {
            const DevAggItem &ai = ap.items[a];
            const size_t idx = static_cast<size_t>(a) * out_stride;
            if (out_agg_hi) out_agg_hi[idx] = 0LL;
            switch (ai.kind) {
            case TENZZA_MA_AGG_COUNT_STAR:
                out_agg_lo[idx] = matched;
                out_agg_cnt[idx] = static_cast<int64_t>(matched);
                break;
            case TENZZA_MA_AGG_COUNT_NONNULL: {
                const uint64_t c = (ai.lo_idx >= 0) ? h_lo[a] : matched;
                out_agg_lo[idx] = c;
                out_agg_cnt[idx] = static_cast<int64_t>(c);
                break;
            }
            case TENZZA_MA_AGG_SUM_I64:
            case TENZZA_MA_AGG_AVG_I64:
                out_agg_cnt[idx] = static_cast<int64_t>(h_cnt[a]);
                if (h_cnt[a] > 0ULL) {
                    out_agg_lo[idx] = h_lo[a];
                    if (out_agg_hi) out_agg_hi[idx] = h_hi[a];
                } else {
                    out_agg_lo[idx] = 0ULL;
                    if (out_agg_hi) out_agg_hi[idx] = 0LL;
                }
                break;
            case TENZZA_MA_AGG_MIN_I64:
            case TENZZA_MA_AGG_MAX_I64:
                out_agg_cnt[idx] = static_cast<int64_t>(h_cnt[a]);
                out_agg_lo[idx] = (h_cnt[a] > 0ULL) ? h_lo[a] : 0ULL;
                break;
            case TENZZA_MA_AGG_SUM_COND_COUNT:
                out_agg_lo[idx] = h_lo[a];
                out_agg_cnt[idx] = static_cast<int64_t>(matched);
                break;
            case TENZZA_MA_AGG_COUNT_DISTINCT_I64:
                if (ai.is_small_distinct) {
                    const uint64_t pop = static_cast<uint64_t>(PopcountU64Host(h_lo[a]));
                    out_agg_lo[idx] = pop;
                    out_agg_cnt[idx] = static_cast<int64_t>(pop);
                } else {
                    out_agg_lo[idx] = 0ULL;
                    out_agg_cnt[idx] = 0LL;
                }
                break;
            default:
                break;
            }
        }

        // Pass 2 for arbitrary-domain ungrouped COUNT(DISTINCT)
        if (has_arb_distinct) {
            const size_t keep_bytes = Align256(size_t(num_active_blks) * sizeof(uint32_t));
            uint8_t *tail_ptr = sc.d_base() + keep_bytes;
            const size_t tail_cap = (sc.d_cap() > keep_bytes) ? (sc.d_cap() - keep_bytes) : 0u;

            for (int a = 0; a < num_aggs; ++a) {
                const DevAggItem &ai = ap.items[a];
                if (!ai.is_arb_distinct) continue;

                const uint64_t est = std::max<uint64_t>(4096ULL, matched * 2ULL);
                uint64_t dcap = std::min<uint64_t>(NextPow2U64(est), 1ULL << 20);
                constexpr uint64_t kMaxUngroupedDistCap = 1ULL << 26;
                bool solved = false;

                while (dcap <= kMaxUngroupedDistCap && !solved) {
                    const size_t need =
                        Align256(size_t(dcap) * sizeof(uint64_t)) +
                        Align256(sizeof(uint64_t)) +
                        Align256(sizeof(uint32_t)) * 2u;
                    ScopedDevBuf owned;
                    uint8_t *base = nullptr;
                    if (need <= tail_cap) {
                        base = tail_ptr;
                    } else {
                        if (!owned.Alloc(need, stream)) return -2;
                        base = static_cast<uint8_t *>(owned.ptr);
                    }
                    BumpAlloc dba(base, need);
                    uint64_t *d_cnt = dba.Alloc<uint64_t>(1);
                    uint32_t *d_zero = dba.Alloc<uint32_t>(1);
                    uint32_t *d_retry = dba.Alloc<uint32_t>(1);
                    uint64_t *d_tab = dba.Alloc<uint64_t>(dcap);

                    if (hipMemsetAsync(d_cnt, 0, sizeof(uint64_t), stream) != hipSuccess ||
                        hipMemsetAsync(d_zero, 0, sizeof(uint32_t), stream) != hipSuccess ||
                        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                        hipMemsetAsync(d_tab, 0, size_t(dcap) * sizeof(uint64_t), stream) !=
                            hipSuccess) {
                        return -1;
                    }

                    LaunchUngroupedDistinctI64(grid, stream,
                        dom, fp, ai.d_data, ai.width, ai.d_valid,
                        d_tab, static_cast<uint32_t>(dcap - 1ULL), d_cnt, d_zero, d_retry);

                    uint64_t *hm_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
                    uint32_t *hm_zero = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
                    uint32_t *hm_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 128u);
                    if (hipGetLastError() != hipSuccess ||
                        hipMemcpyAsync(hm_cnt, d_cnt, sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipMemcpyAsync(hm_zero, d_zero, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipMemcpyAsync(hm_retry, d_retry, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return -1;
                    }
                    if (*hm_retry == 0u) {
                        const uint64_t dc = *hm_cnt + (*hm_zero ? 1ULL : 0ULL);
                        const size_t idx = static_cast<size_t>(a) * out_stride;
                        out_agg_lo[idx] = dc;
                        if (out_agg_hi) out_agg_hi[idx] = 0LL;
                        out_agg_cnt[idx] = static_cast<int64_t>(dc);
                        solved = true;
                    } else {
                        if (dcap == kMaxUngroupedDistCap) break;
                        dcap = std::min<uint64_t>(dcap << 2u, kMaxUngroupedDistCap);
                    }
                }
                if (!solved) return -2;
            }
        }

        *out_num_groups = 1;
        return 0;
    }

    // =========================================================================
    // PATH 2: Direct-Indexed Grouped Path (small key domain: total_slots <= 65536)
    // =========================================================================
    DevDirectKeyDesc dk{};
    bool use_direct = false;
    {
        int64_t b0 = 0LL, b1 = 0LL;
        uint32_t sp0 = 0u, sp1 = 0u;
        if (num_keys == 1) {
            if (TryGetSmallKeyDomain(keys[0], *key_cols[0], b0, sp0)) {
                const uint32_t s0 = sp0 + (key_cols[0]->has_null ? 1u : 0u);
                if (s0 >= 1u && s0 <= kDirectMaxSlots) {
                    dk.num_keys = 1u;
                    dk.total_slots = s0;
                    dk.base[0] = b0;
                    dk.span[0] = sp0;
                    dk.stride[0] = 1u;
                    use_direct = true;
                }
            }
        } else if (num_keys == 2) {
            if (TryGetSmallKeyDomain(keys[0], *key_cols[0], b0, sp0) &&
                TryGetSmallKeyDomain(keys[1], *key_cols[1], b1, sp1)) {
                const uint32_t s0 = sp0 + (key_cols[0]->has_null ? 1u : 0u);
                const uint32_t s1 = sp1 + (key_cols[1]->has_null ? 1u : 0u);
                const uint64_t prod = static_cast<uint64_t>(s0) * static_cast<uint64_t>(s1);
                if (prod >= 1ULL && prod <= static_cast<uint64_t>(kDirectMaxSlots)) {
                    dk.num_keys = 2u;
                    dk.total_slots = static_cast<uint32_t>(prod);
                    dk.base[0] = b0;
                    dk.span[0] = sp0;
                    dk.stride[0] = s1;
                    dk.base[1] = b1;
                    dk.span[1] = sp1;
                    dk.stride[1] = 1u;
                    use_direct = true;
                }
            }
        }
    }

    if (use_direct) {
        const uint32_t S = dk.total_slots;
        const size_t keep_prefix =
            Align256(size_t(num_active_blks) * sizeof(uint32_t)) +
            (has_arb_distinct ? Align256(size_t(S) * sizeof(uint32_t)) : 0u);
        const size_t pass1_need =
            keep_prefix +
            Align256(size_t(S) * sizeof(uint64_t)) +                                 // d_rows
            Align256(size_t(ap.num_lo) * size_t(S) * sizeof(uint64_t)) +             // d_lo_all
            Align256(size_t(ap.num_hi) * size_t(S) * sizeof(int64_t)) +              // d_hi_all
            Align256(size_t(ap.num_cnt) * size_t(S) * sizeof(uint64_t)) +            // d_cnt_all
            Align256(size_t(S) * sizeof(uint32_t)) +                                 // d_active_slots
            Align256(size_t(num_aggs) * size_t(S) * sizeof(uint64_t)) * 3u +         // d_out_{lo,hi,cnt}
            4096u;
        if (!sc.Ensure(pass1_need)) return -2;
        hipStream_t stream = sc.stream();

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_active_blks = ba.Alloc<uint32_t>(num_active_blks);
        uint32_t *d_slot_gid = has_arb_distinct ? ba.Alloc<uint32_t>(S) : nullptr;
        uint8_t *pass2_tail = ba.cur;
        const size_t pass2_tail_bytes = static_cast<size_t>(ba.end - ba.cur);

        uint64_t *d_rows = ba.Alloc<uint64_t>(S);
        uint64_t *d_lo_all = ap.num_lo ? ba.Alloc<uint64_t>(size_t(ap.num_lo) * S) : nullptr;
        int64_t *d_hi_all = ap.num_hi ? ba.Alloc<int64_t>(size_t(ap.num_hi) * S) : nullptr;
        uint64_t *d_cnt_all = ap.num_cnt ? ba.Alloc<uint64_t>(size_t(ap.num_cnt) * S) : nullptr;
        uint32_t *d_active_slots = ba.Alloc<uint32_t>(S);
        uint64_t *d_out_lo = num_aggs ? ba.Alloc<uint64_t>(size_t(num_aggs) * S) : nullptr;
        int64_t *d_out_hi = num_aggs ? ba.Alloc<int64_t>(size_t(num_aggs) * S) : nullptr;
        int64_t *d_out_cnt = num_aggs ? ba.Alloc<int64_t>(size_t(num_aggs) * S) : nullptr;

        if (hipMemcpyAsync(d_active_blks, active_blks.data(),
                           size_t(num_active_blks) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_rows, 0, size_t(S) * sizeof(uint64_t), stream) != hipSuccess ||
            (d_lo_all &&
             hipMemsetAsync(d_lo_all, 0, size_t(ap.num_lo) * S * sizeof(uint64_t), stream) !=
                 hipSuccess) ||
            (d_hi_all &&
             hipMemsetAsync(d_hi_all, 0, size_t(ap.num_hi) * S * sizeof(int64_t), stream) !=
                 hipSuccess) ||
            (d_cnt_all &&
             hipMemsetAsync(d_cnt_all, 0, size_t(ap.num_cnt) * S * sizeof(uint64_t), stream) !=
                 hipSuccess)) {
            return -1;
        }
        if (has_minmax) {
            const uint32_t iblks = std::min<uint32_t>((S + 255u) / 256u, 1024u);
            LaunchInitAggPlanes(iblks, stream, ap, S, d_lo_all);
        }

        const DevBlockDomain dom = MakeMultiBlockDomain(d_active_blks, num_active_blks, row_count);
        const uint32_t grid = BlockDomainGrid(dom);

        const size_t smem_bytes =
            (1u + ap.num_lo + ap.num_hi + ap.num_cnt) * size_t(S) * sizeof(uint64_t);
        if (S <= kDirectSmemMaxSlots && smem_bytes <= kDirectSmemMaxBytes) {
            LaunchDirectSmemMultiAgg(grid, smem_bytes, stream,
                dom, fp, kp, dk, ap, d_rows, d_lo_all, d_hi_all, d_cnt_all);
        } else {
            LaunchDirectGlobalMultiAgg(grid, stream,
                dom, fp, kp, dk, ap, d_rows, d_lo_all, d_hi_all, d_cnt_all);
        }

        const size_t direct_hmeta = Align256(size_t(S) * sizeof(uint64_t)) + 4096u;
        if (direct_hmeta > sc.h_meta_cap() && !sc.Ensure(0u, direct_hmeta)) return -2;
        uint64_t *h_rows = reinterpret_cast<uint64_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_rows, d_rows, size_t(S) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }

        std::vector<uint32_t> active_slots;
        std::vector<uint64_t> h_group_rows;
        active_slots.reserve(std::min<uint32_t>(S, 1024u));
        uint64_t total_matched = 0ULL;
        for (uint32_t s = 0u; s < S; ++s) {
            if (h_rows[s] > 0ULL) {
                active_slots.push_back(s);
                h_group_rows.push_back(h_rows[s]);
                total_matched += h_rows[s];
            }
        }
        const uint32_t G = static_cast<uint32_t>(active_slots.size());
        if (G == 0u) {
            *out_num_groups = 0;
            return 0;
        }
        if (G > static_cast<uint32_t>(max_out)) return -2;

        // Decode keys directly on host into caller's column-major output buffers
        const size_t out_stride = static_cast<size_t>(max_out);
        for (uint32_t g = 0u; g < G; ++g) {
            const uint32_t s = active_slots[g];
            if (num_keys == 1) {
                if (s == dk.span[0]) {
                    out_keys[g] = 0LL;
                    out_key_nulls[g] = 1u;
                } else {
                    out_keys[g] = static_cast<int64_t>(static_cast<uint64_t>(dk.base[0]) + s);
                    out_key_nulls[g] = 0u;
                }
            } else {
                const uint32_t s0 = s / dk.stride[0];
                const uint32_t s1 = s % dk.stride[0];
                if (s0 == dk.span[0]) {
                    out_keys[g] = 0LL;
                    out_key_nulls[g] = 1u;
                } else {
                    out_keys[g] = static_cast<int64_t>(static_cast<uint64_t>(dk.base[0]) + s0);
                    out_key_nulls[g] = 0u;
                }
                if (s1 == dk.span[1]) {
                    out_keys[out_stride + g] = 0LL;
                    out_key_nulls[out_stride + g] = 1u;
                } else {
                    out_keys[out_stride + g] =
                        static_cast<int64_t>(static_cast<uint64_t>(dk.base[1]) + s1);
                    out_key_nulls[out_stride + g] = 0u;
                }
            }
        }

        // Gather & D2H all non-arbitrary-distinct aggregates
        if (num_aggs > 0) {
            if (tenzza::runtime::StageH2DAsync(d_active_slots, active_slots.data(),
                                               size_t(G) * sizeof(uint32_t), 0, stream) !=
                TENZZA_PRIM_OK) {
                return -1;
            }
            const uint32_t gblks = (G + 255u) / 256u;
            LaunchDirectGatherAggs(gblks, stream,
                d_active_slots, G, S, ap, d_rows, d_lo_all, d_hi_all, d_cnt_all,
                d_out_lo, d_out_hi, d_out_cnt);
            if (hipGetLastError() != hipSuccess) return -1;

            for (int a = 0; a < num_aggs; ++a) {
                if (ap.items[a].is_arb_distinct) continue;
                const size_t src_off = static_cast<size_t>(a) * G;
                const size_t dst_off = static_cast<size_t>(a) * out_stride;
                if (hipMemcpyAsync(out_agg_lo + dst_off, d_out_lo + src_off,
                                   size_t(G) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(out_agg_cnt + dst_off, d_out_cnt + src_off,
                                   size_t(G) * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
                if (out_agg_hi) {
                    if (hipMemcpyAsync(out_agg_hi + dst_off, d_out_hi + src_off,
                                       size_t(G) * sizeof(int64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess) {
                        return -1;
                    }
                }
            }
            if (hipStreamSynchronize(stream) != hipSuccess) return -1;
        }

        if (has_arb_distinct) {
            std::vector<uint32_t> h_slot_gid(S, 0xFFFFFFFFu);
            for (uint32_t g = 0u; g < G; ++g) h_slot_gid[active_slots[g]] = g;
            if (tenzza::runtime::StageH2DAsync(d_slot_gid, h_slot_gid.data(),
                                               size_t(S) * sizeof(uint32_t), 0, stream) !=
                TENZZA_PRIM_OK) {
                return -1;
            }
            const int rc2 = RunGroupedArbDistinctPass2<true>(
                sc, pass2_tail, pass2_tail_bytes, dom, fp, kp, dk, ap,
                nullptr, 0u, d_slot_gid, G, total_matched, h_group_rows.data(),
                out_agg_lo, out_agg_hi, out_agg_cnt, max_out);
            if (rc2 != 0) return rc2;
        }

        *out_num_groups = static_cast<int>(G);
        return 0;
    }

    // =========================================================================
    // PATH 3: General Adaptive Lock-Free Hash-Table Grouped Path
    // =========================================================================
    const uint64_t init_goal = std::min<uint64_t>(
        std::max<uint64_t>(4096ULL, active_row_ub * 2ULL), 1ULL << 20);
    const uint32_t init_cap = static_cast<uint32_t>(NextPow2U64(init_goal));

    std::vector<uint32_t> cap_ladder;
    cap_ladder.push_back(init_cap);
    const uint32_t ladder_steps[] = {1u << 20, 1u << 22, 1u << 24, 1u << 25, 1u << 26};
    for (uint32_t c : ladder_steps) {
        if (c > cap_ladder.back()) cap_ladder.push_back(c);
    }

    const size_t agg_slot_bytes =
        sizeof(uint64_t) * (1u + ap.num_lo + ap.num_hi + ap.num_cnt);
    const uint32_t max_out_u32 = static_cast<uint32_t>(max_out);
    const size_t out_stride = static_cast<size_t>(max_out);

    for (size_t ci = 0; ci < cap_ladder.size(); ++ci) {
        const uint32_t cap = cap_ladder[ci];
        const size_t single_pass_agg_bytes = size_t(cap) * agg_slot_bytes;
        const bool use_single_pass =
            (cap <= (1u << 25)) && (single_pass_agg_bytes <= kSinglePassMemBudgetBytes);

        if (use_single_pass) {
            const size_t keep_prefix =
                Align256(size_t(num_active_blks) * sizeof(uint32_t)) +
                Align256(size_t(cap) * sizeof(uint64_t)) +
                (has_arb_distinct ? Align256(size_t(cap) * sizeof(uint32_t)) : 0u);
            const size_t need =
                keep_prefix +
                Align256(size_t(cap) * sizeof(uint64_t)) +                            // d_rows
                Align256(size_t(ap.num_lo) * size_t(cap) * sizeof(uint64_t)) +        // d_lo_all
                Align256(size_t(ap.num_hi) * size_t(cap) * sizeof(int64_t)) +         // d_hi_all
                Align256(size_t(ap.num_cnt) * size_t(cap) * sizeof(uint64_t)) +       // d_cnt_all
                Align256(sizeof(uint32_t)) * 3u +
                4096u;
            if (!sc.Ensure(need)) return -2;
            hipStream_t stream = sc.stream();

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_active_blks = ba.Alloc<uint32_t>(num_active_blks);
            uint64_t *d_ht = ba.Alloc<uint64_t>(cap);
            uint32_t *d_slot_gid = has_arb_distinct ? ba.Alloc<uint32_t>(cap) : nullptr;
            uint8_t *pass2_tail = ba.cur;
            const size_t pass2_tail_bytes = static_cast<size_t>(ba.end - ba.cur);

            uint64_t *d_rows = ba.Alloc<uint64_t>(cap);
            uint64_t *d_lo_all = ap.num_lo ? ba.Alloc<uint64_t>(size_t(ap.num_lo) * cap) : nullptr;
            int64_t *d_hi_all = ap.num_hi ? ba.Alloc<int64_t>(size_t(ap.num_hi) * cap) : nullptr;
            uint64_t *d_cnt_all =
                ap.num_cnt ? ba.Alloc<uint64_t>(size_t(ap.num_cnt) * cap) : nullptr;
            uint32_t *d_num_groups = ba.Alloc<uint32_t>(1);
            uint32_t *d_overflow = ba.Alloc<uint32_t>(1);
            uint32_t *d_out_pos = ba.Alloc<uint32_t>(1);

            if (hipMemcpyAsync(d_active_blks, active_blks.data(),
                               size_t(num_active_blks) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemsetAsync(d_ht, 0, size_t(cap) * sizeof(uint64_t), stream) != hipSuccess ||
                hipMemsetAsync(d_rows, 0, size_t(cap) * sizeof(uint64_t), stream) != hipSuccess ||
                (d_lo_all &&
                 hipMemsetAsync(d_lo_all, 0, size_t(ap.num_lo) * cap * sizeof(uint64_t), stream) !=
                     hipSuccess) ||
                (d_hi_all &&
                 hipMemsetAsync(d_hi_all, 0, size_t(ap.num_hi) * cap * sizeof(int64_t), stream) !=
                     hipSuccess) ||
                (d_cnt_all &&
                 hipMemsetAsync(d_cnt_all, 0, size_t(ap.num_cnt) * cap * sizeof(uint64_t), stream) !=
                     hipSuccess) ||
                hipMemsetAsync(d_num_groups, 0, sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream) != hipSuccess) {
                return -1;
            }
            if (has_minmax) {
                const uint32_t iblks = std::min<uint32_t>((cap + 255u) / 256u, 2048u);
                LaunchInitAggPlanes(iblks, stream, ap, cap, d_lo_all);
            }

            const DevBlockDomain dom =
                MakeMultiBlockDomain(d_active_blks, num_active_blks, row_count);
            const uint32_t grid = BlockDomainGrid(dom);
            LaunchHashSinglePassMultiAgg(grid, stream,
                dom, fp, kp, ap, d_ht, cap, max_out_u32,
                d_rows, d_lo_all, d_hi_all, d_cnt_all, d_num_groups, d_overflow);

            uint32_t *h_ng = reinterpret_cast<uint32_t *>(sc.h_meta());
            uint32_t *h_ovf = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_ng, d_num_groups, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_ovf, d_overflow, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }

            if ((*h_ovf & 2u) != 0u || *h_ng > max_out_u32) return -2;
            if (*h_ovf != 0u) continue; // auto-retry larger cap

            const uint32_t G = *h_ng;
            if (G == 0u) {
                *out_num_groups = 0;
                return 0;
            }

            // Compact into dense G-length arrays (in remaining scratch or RAII buffer)
            const size_t compact_need =
                Align256(size_t(num_keys) * G * sizeof(int64_t)) +
                Align256(size_t(num_keys) * G * sizeof(uint8_t)) +
                Align256(size_t(num_aggs) * G * sizeof(uint64_t)) +
                Align256(size_t(ap.num_hi) * G * sizeof(int64_t)) +
                Align256(size_t(num_aggs) * G * sizeof(int64_t)) +
                (has_arb_distinct ? Align256(size_t(G) * sizeof(uint64_t)) : 0u);
            ScopedDevBuf owned_out;
            uint8_t *out_base = nullptr;
            if (size_t(ba.end - ba.cur) >= compact_need) {
                out_base = ba.cur;
            } else {
                if (!owned_out.Alloc(compact_need, stream)) return -2;
                out_base = static_cast<uint8_t *>(owned_out.ptr);
            }
            BumpAlloc oba(out_base, compact_need);
            int64_t *d_okeys = oba.Alloc<int64_t>(size_t(num_keys) * G);
            uint8_t *d_onulls = oba.Alloc<uint8_t>(size_t(num_keys) * G);
            uint64_t *d_olo = num_aggs ? oba.Alloc<uint64_t>(size_t(num_aggs) * G) : nullptr;
            int64_t *d_ohi = ap.num_hi ? oba.Alloc<int64_t>(size_t(ap.num_hi) * G) : nullptr;
            int64_t *d_ocnt = num_aggs ? oba.Alloc<int64_t>(size_t(num_aggs) * G) : nullptr;
            uint64_t *d_grows = has_arb_distinct ? oba.Alloc<uint64_t>(G) : nullptr;

            if (hipMemsetAsync(d_out_pos, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            const uint32_t cblks = std::min<uint32_t>((cap + 255u) / 256u, 2048u);
            LaunchHashCompactSlots(cblks, stream,
                d_ht, cap, G, kp, ap, d_rows, d_lo_all, d_hi_all, d_cnt_all,
                d_slot_gid, d_grows, d_okeys, d_onulls, d_olo, d_ohi, d_ocnt, d_out_pos);
            if (hipGetLastError() != hipSuccess) return -1;

            for (int k = 0; k < num_keys; ++k) {
                if (hipMemcpyAsync(out_keys + size_t(k) * out_stride, d_okeys + size_t(k) * G,
                                   size_t(G) * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(out_key_nulls + size_t(k) * out_stride,
                                   d_onulls + size_t(k) * G, size_t(G) * sizeof(uint8_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
            }
            for (int a = 0; a < num_aggs; ++a) {
                const DevAggItem &ai = ap.items[a];
                if (ai.is_arb_distinct) continue;
                const size_t src_off = static_cast<size_t>(a) * G;
                const size_t dst_off = static_cast<size_t>(a) * out_stride;
                if (hipMemcpyAsync(out_agg_lo + dst_off, d_olo + src_off,
                                   size_t(G) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(out_agg_cnt + dst_off, d_ocnt + src_off,
                                   size_t(G) * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
                if (out_agg_hi) {
                    if (ai.hi_idx >= 0) {
                        if (hipMemcpyAsync(out_agg_hi + dst_off,
                                           d_ohi + static_cast<size_t>(ai.hi_idx) * G,
                                           size_t(G) * sizeof(int64_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
                            return -1;
                        }
                    } else {
                        std::memset(out_agg_hi + dst_off, 0, size_t(G) * sizeof(int64_t));
                    }
                }
            }
            std::vector<uint64_t> h_group_rows;
            if (has_arb_distinct) {
                h_group_rows.resize(G);
                if (hipMemcpyAsync(h_group_rows.data(), d_grows, size_t(G) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
            }
            if (hipStreamSynchronize(stream) != hipSuccess) return -1;
            owned_out.Reset(); // free compact temp before Pass 2

            if (has_arb_distinct) {
                uint64_t total_matched = 0ULL;
                for (uint64_t gr : h_group_rows) total_matched += gr;
                const int rc2 = RunGroupedArbDistinctPass2<false>(
                    sc, pass2_tail, pass2_tail_bytes, dom, fp, kp, dk, ap,
                    d_ht, cap - 1u, d_slot_gid, G, total_matched, h_group_rows.data(),
                    out_agg_lo, out_agg_hi, out_agg_cnt, max_out);
                if (rc2 != 0) return rc2;
            }

            *out_num_groups = static_cast<int>(G);
            return 0;
        }

        // Method B (Two-Pass Compact): ultra-high-cardinality cap with compact G-sized agg storage
        {
            const size_t keep_prefix =
                Align256(size_t(num_active_blks) * sizeof(uint32_t)) +
                Align256(size_t(cap) * sizeof(uint64_t)) +
                Align256(size_t(cap) * sizeof(uint32_t));
            const size_t p1a_need = keep_prefix + Align256(sizeof(uint32_t)) * 3u + 4096u;
            if (!sc.Ensure(p1a_need)) return -2;
            hipStream_t stream = sc.stream();

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_active_blks = ba.Alloc<uint32_t>(num_active_blks);
            uint64_t *d_ht = ba.Alloc<uint64_t>(cap);
            uint32_t *d_slot_gid = ba.Alloc<uint32_t>(cap);
            uint8_t *tail_base = ba.cur;
            const size_t tail_bytes = static_cast<size_t>(ba.end - ba.cur);

            uint32_t *d_num_groups = ba.Alloc<uint32_t>(1);
            uint32_t *d_overflow = ba.Alloc<uint32_t>(1);
            uint32_t *d_out_pos = ba.Alloc<uint32_t>(1);

            if (hipMemcpyAsync(d_active_blks, active_blks.data(),
                               size_t(num_active_blks) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemsetAsync(d_ht, 0, size_t(cap) * sizeof(uint64_t), stream) != hipSuccess ||
                hipMemsetAsync(d_num_groups, 0, sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream) != hipSuccess) {
                return -1;
            }

            const DevBlockDomain dom =
                MakeMultiBlockDomain(d_active_blks, num_active_blks, row_count);
            const uint32_t grid = BlockDomainGrid(dom);
            LaunchHashDiscoverKeys(grid, stream,
                dom, fp, kp, d_ht, cap, max_out_u32, d_num_groups, d_overflow);

            uint32_t *h_ng = reinterpret_cast<uint32_t *>(sc.h_meta());
            uint32_t *h_ovf = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_ng, d_num_groups, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_ovf, d_overflow, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }

            if ((*h_ovf & 2u) != 0u || *h_ng > max_out_u32) return -2;
            if (*h_ovf != 0u) continue; // retry larger cap

            const uint32_t G = *h_ng;
            if (G == 0u) {
                *out_num_groups = 0;
                return 0;
            }

            // Pass 1B: Assign dense GIDs + extract keys
            const size_t key_buf_need =
                Align256(size_t(num_keys) * G * sizeof(int64_t)) +
                Align256(size_t(num_keys) * G * sizeof(uint8_t));
            ScopedDevBuf owned_keys;
            uint8_t *kb_ptr = nullptr;
            if (size_t(ba.end - ba.cur) >= key_buf_need) {
                kb_ptr = ba.cur;
            } else {
                if (!owned_keys.Alloc(key_buf_need, stream)) return -2;
                kb_ptr = static_cast<uint8_t *>(owned_keys.ptr);
            }
            BumpAlloc kba(kb_ptr, key_buf_need);
            int64_t *d_okeys = kba.Alloc<int64_t>(size_t(num_keys) * G);
            uint8_t *d_onulls = kba.Alloc<uint8_t>(size_t(num_keys) * G);

            if (hipMemsetAsync(d_out_pos, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            const uint32_t ablks = std::min<uint32_t>((cap + 255u) / 256u, 2048u);
            LaunchHashAssignGidAndKeys(ablks, stream,
                d_ht, cap, G, kp, d_slot_gid, d_okeys, d_onulls, d_out_pos);
            if (hipGetLastError() != hipSuccess) return -1;

            for (int k = 0; k < num_keys; ++k) {
                if (hipMemcpyAsync(out_keys + size_t(k) * out_stride, d_okeys + size_t(k) * G,
                                   size_t(G) * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(out_key_nulls + size_t(k) * out_stride,
                                   d_onulls + size_t(k) * G, size_t(G) * sizeof(uint8_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
            }
            if (hipStreamSynchronize(stream) != hipSuccess) return -1;
            owned_keys.Reset();

            // Pass 1C: Accumulate compact dense aggs of exact size G (in-place finalization -> minimal VRAM!)
            std::vector<uint64_t> h_group_rows;
            if (num_aggs > 0) {
                const size_t agg_need =
                    Align256(size_t(G) * sizeof(uint64_t)) +                      // d_rows
                    Align256(size_t(ap.num_lo) * G * sizeof(uint64_t)) +          // d_lo_all
                    Align256(size_t(ap.num_hi) * G * sizeof(int64_t)) +           // d_hi_all
                    Align256(size_t(ap.num_cnt) * G * sizeof(uint64_t));          // d_cnt_all
                ScopedDevBuf owned_aggs;
                uint8_t *ab_ptr = nullptr;
                if (tail_bytes >= agg_need) {
                    ab_ptr = tail_base;
                } else {
                    if (!owned_aggs.Alloc(agg_need, stream)) return -2;
                    ab_ptr = static_cast<uint8_t *>(owned_aggs.ptr);
                }
                BumpAlloc aba(ab_ptr, agg_need);
                uint64_t *d_rows = aba.Alloc<uint64_t>(G);
                uint64_t *d_lo_all = ap.num_lo ? aba.Alloc<uint64_t>(size_t(ap.num_lo) * G) : nullptr;
                int64_t *d_hi_all = ap.num_hi ? aba.Alloc<int64_t>(size_t(ap.num_hi) * G) : nullptr;
                uint64_t *d_cnt_all =
                    ap.num_cnt ? aba.Alloc<uint64_t>(size_t(ap.num_cnt) * G) : nullptr;

                if (hipMemsetAsync(d_rows, 0, size_t(G) * sizeof(uint64_t), stream) != hipSuccess ||
                    (d_lo_all &&
                     hipMemsetAsync(d_lo_all, 0, size_t(ap.num_lo) * G * sizeof(uint64_t),
                                    stream) != hipSuccess) ||
                    (d_hi_all &&
                     hipMemsetAsync(d_hi_all, 0, size_t(ap.num_hi) * G * sizeof(int64_t),
                                    stream) != hipSuccess) ||
                    (d_cnt_all &&
                     hipMemsetAsync(d_cnt_all, 0, size_t(ap.num_cnt) * G * sizeof(uint64_t),
                                    stream) != hipSuccess)) {
                    return -1;
                }
                if (has_minmax) {
                    const uint32_t iblks = std::min<uint32_t>((G + 255u) / 256u, 2048u);
                    LaunchInitAggPlanes(iblks, stream, ap, G, d_lo_all);
                }

                LaunchHashAccumByGid(grid, stream,
                    dom, fp, kp, ap, d_ht, cap, d_slot_gid, G,
                    d_rows, d_lo_all, d_hi_all, d_cnt_all);
                if (ap.num_lo > 0u) {
                    const uint32_t fblks = (G + 255u) / 256u;
                    LaunchDenseFinalizeInPlace(fblks, stream,
                        G, ap, d_lo_all, d_cnt_all);
                }
                if (hipGetLastError() != hipSuccess) return -1;

                for (int a = 0; a < num_aggs; ++a) {
                    const DevAggItem &ai = ap.items[a];
                    if (ai.is_arb_distinct) continue;
                    const size_t dst_off = static_cast<size_t>(a) * out_stride;
                    if (ai.lo_idx >= 0) {
                        if (hipMemcpyAsync(out_agg_lo + dst_off,
                                           d_lo_all + static_cast<size_t>(ai.lo_idx) * G,
                                           size_t(G) * sizeof(uint64_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
                            return -1;
                        }
                    }
                    if (out_agg_hi) {
                        if (ai.hi_idx >= 0) {
                            if (hipMemcpyAsync(out_agg_hi + dst_off,
                                               d_hi_all + static_cast<size_t>(ai.hi_idx) * G,
                                               size_t(G) * sizeof(int64_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess) {
                                return -1;
                            }
                        } else {
                            std::memset(out_agg_hi + dst_off, 0, size_t(G) * sizeof(int64_t));
                        }
                    }
                    if (ai.cnt_idx >= 0) {
                        if (hipMemcpyAsync(out_agg_cnt + dst_off,
                                           d_cnt_all + static_cast<size_t>(ai.cnt_idx) * G,
                                           size_t(G) * sizeof(int64_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
                            return -1;
                        }
                    }
                }
                // Issue h_group_rows D2H last right before sync so no fallible D2H can
                // unwind h_group_rows while DMA is in flight (reused for COUNT_STAR,
                // non-null counts, and Pass 2).
                h_group_rows.resize(G);
                if (hipMemcpyAsync(h_group_rows.data(), d_rows, size_t(G) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
                if (hipStreamSynchronize(stream) != hipSuccess) return -1;

                // Fill host-replicated planes (zero redundant PCIe traffic!)
                for (int a = 0; a < num_aggs; ++a) {
                    const DevAggItem &ai = ap.items[a];
                    if (ai.is_arb_distinct) continue;
                    const size_t dst_off = static_cast<size_t>(a) * out_stride;
                    if (ai.lo_idx < 0) {
                        // COUNT_STAR or non-null COUNT_NONNULL
                        std::memcpy(out_agg_lo + dst_off, h_group_rows.data(),
                                    size_t(G) * sizeof(uint64_t));
                        std::memcpy(out_agg_cnt + dst_off, h_group_rows.data(),
                                    size_t(G) * sizeof(int64_t));
                    } else if (ai.kind == TENZZA_MA_AGG_COUNT_NONNULL ||
                               (ai.kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64 && ai.is_small_distinct)) {
                        std::memcpy(out_agg_cnt + dst_off, out_agg_lo + dst_off,
                                    size_t(G) * sizeof(int64_t));
                    } else if (ai.cnt_idx < 0) {
                        // SUM/AVG/MIN/MAX without NULLs, or SUM_COND_COUNT
                        std::memcpy(out_agg_cnt + dst_off, h_group_rows.data(),
                                    size_t(G) * sizeof(int64_t));
                    }
                }
                owned_aggs.Reset();
            }

            if (has_arb_distinct) {
                uint64_t total_matched = 0ULL;
                for (uint64_t gr : h_group_rows) total_matched += gr;
                const int rc2 = RunGroupedArbDistinctPass2<false>(
                    sc, tail_base, tail_bytes, dom, fp, kp, dk, ap,
                    d_ht, cap - 1u, d_slot_gid, G, total_matched,
                    h_group_rows.empty() ? nullptr : h_group_rows.data(),
                    out_agg_lo, out_agg_hi, out_agg_cnt, max_out);
                if (rc2 != 0) return rc2;
            }

            *out_num_groups = static_cast<int>(G);
            return 0;
        }
    }

    return -2;
}

} // namespace tenzza::storage::internal

// ============================================================================
// Pure-C ABI Exports for Resident GPU Fixed-Column Aggregation Fast Paths
// (declared in engine/include/tenzza_agg_api.h)
// ============================================================================
extern "C" int32_t tenzza_agg_res_fixed_multi(
    uint64_t table_hash, uint64_t row_count,
    const TenzzaResAggFilter *filters, int32_t num_filters,
    const TenzzaResAggKey *keys, int32_t num_keys,
    const TenzzaResAggSpec *aggs, int32_t num_aggs,
    int64_t *out_keys, uint8_t *out_key_nulls,
    uint64_t *out_agg_lo, int64_t *out_agg_hi, int64_t *out_agg_cnt,
    int32_t max_out, int32_t *out_num_groups) {
    return tenzza::storage::internal::ResGroupedFixedMultiAgg(
        table_hash, row_count, filters, num_filters, keys, num_keys, aggs, num_aggs,
        out_keys, out_key_nulls, out_agg_lo, out_agg_hi, out_agg_cnt, max_out, out_num_groups);
}
