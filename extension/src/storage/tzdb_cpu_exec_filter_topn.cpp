// SPDX-License-Identifier: Apache-2.0
// Shape 3 filtered scan and Shape 4 fixed-key Top-K executors for the `.tzdb` CPU fast path.
// Strict -std=c++11; zero GPU library loads; zero NativePlan dependencies.
#include "storage/tzdb_cpu_exec_internal.hpp"

namespace duckdb {
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

namespace tzdb_cpu_detail {

// ============================================================================
// Shape 3: Selective / Point-Equality FILTERED_SCAN (with RLE/CONST/DICT Fast Path)
// ============================================================================

bool IsShape3FilteredEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                                     const TzdbCpuPlan &plan, bool gpu_ready,
                                     CpuPlanPruneHandoff &handoff) {
    if (plan.kind != TzdbCpuPlanKind::FILTERED_SCAN || !plan.scan ||
        !plan.scan->projection_ids.empty() || !plan.string_filters.empty() ||
        plan.string_case || plan.temporal_key_expr.active ||
        plan.filtered_output_sources.empty() ||
        plan.filtered_output_sources.size() != plan.types.size()) {
        return false;
    }
    const TzdbCpuScanSpec &scan = *plan.scan;
    for (size_t c = 0u; c < plan.filtered_output_sources.size(); ++c) {
        const idx_t src = plan.filtered_output_sources[c];
        if (src >= scan.column_ids.size() || src >= scan.output_types.size() ||
            scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != plan.types[c]) {
            return false;
        }
    }
    TzdbCpuPredSet pset;
    if (!TzdbCpuExtractAllPredicates(plan, false, 8u, pset)) return false;
    if (pset.fixed_preds.empty()) return false;

    // Require at least one equality/IN predicate (point lookup / selective filter)
    bool has_eq_or_in = false;
    std::vector<uint32_t> cols;
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        if (pset.fixed_preds[i].op == TENZZA_PRED_EQ ||
            pset.fixed_preds[i].op == TENZZA_PRED_IN) {
            has_eq_or_in = true;
        }
        cols.push_back(static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex()));
    }
    if (!has_eq_or_in) return false;

    const uint64_t total_col_comp = SumUniqueColCompressedBytes(tz, cols);
    if (!gpu_ready && total_col_comp <= kSmallUngroupedCompCap) {
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = false;
        return true;
    }

    RowGroupPruneResult pr;
    if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) return false;
    if (pr.surviving.empty()) {
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }
    if (pr.pruned_rgs == 0u) {
        if (gpu_ready && total_col_comp > kWarmCompCap) return false;
        if (!gpu_ready && total_col_comp > kRleUngroupedCompCap) return false;
    }

    const uint64_t stop_comp = gpu_ready ? kWarmCompCap : kRleUngroupedCompCap;
    const uint64_t stop_inner =
        gpu_ready ? kWarmInnerCap : std::numeric_limits<uint64_t>::max();
    uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
    bool exceeded = false;
    ComputeSurvivingColWork(tz, cols, pr.surviving, stop_comp, stop_inner, comp_bytes, inner_bytes,
                            rle_cnt, tot_chunks, exceeded);
    if (exceeded) return false;
    if (!gpu_ready) {
        const bool rle_dom = (tot_chunks > 0ULL && rle_cnt * 2ULL >= tot_chunks);
        const bool ok = (comp_bytes <= kSmallUngroupedCompCap) ||
                        (rle_dom && comp_bytes <= kRleUngroupedCompCap) ||
                        (pr.pruned_rgs > 0u && pr.surviving_rows <= kPrunedMaxRows &&
                         comp_bytes <= kPrunedGroupedCompCap);
        if (!ok) return false;
    }
    handoff.has_pred_set = true;
    handoff.pred_set = std::move(pset);
    handoff.has_prune = true;
    handoff.prune_result = std::move(pr);
    return true;
}


namespace {

// across 256-run blocks and lazily sums `rl` only when a matching run is actually found.
template <typename T, typename RowIdT>
static inline void FilterRleEqValueFirst(const uint8_t *rv, const uint8_t *rl, uint32_t num_runs,
                                         int64_t target_i64, RowIdT base_row,
                                         std::vector<RowIdT> &rids_out) {
    if (target_i64 < static_cast<int64_t>(std::numeric_limits<T>::min()) ||
        target_i64 > static_cast<int64_t>(std::numeric_limits<T>::max())) {
        return;
    }
    const T target = static_cast<T>(target_i64);
    uint32_t rl_pos = 0u;
    uint32_t row_off = 0u;
    static constexpr uint32_t kBlk = 256u;
    for (uint32_t blk = 0u; blk < num_runs; blk += kBlk) {
        const uint32_t end = (blk + kBlk < num_runs) ? (blk + kBlk) : num_runs;
        uint32_t any_hit = 0u;
        for (uint32_t r = blk; r < end; ++r) {
            T v = 0;
            std::memcpy(&v, rv + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            any_hit |= static_cast<uint32_t>(v == target);
        }
        if (any_hit == 0u) continue;
        for (uint32_t r = blk; r < end; ++r) {
            T v = 0;
            std::memcpy(&v, rv + static_cast<size_t>(r) * sizeof(T), sizeof(T));
            if (v != target) continue;
            while (rl_pos < r) {
                uint32_t skip_len = 0u;
                std::memcpy(&skip_len, rl + static_cast<size_t>(rl_pos) * 4u, 4u);
                row_off += skip_len;
                ++rl_pos;
            }
            uint32_t rlen = 0u;
            std::memcpy(&rlen, rl + static_cast<size_t>(r) * 4u, 4u);
            rl_pos = r + 1u;
            if (rlen > 0u) {
                const size_t old_sz = rids_out.size();
                const size_t new_sz = old_sz + rlen;
                if (new_sz > rids_out.capacity()) {
                    rids_out.reserve(std::max<size_t>(
                        rids_out.capacity() * 2u, std::max<size_t>(1024u, new_sz)));
                }
                rids_out.resize(new_sz);
                RowIdT *dst = rids_out.data() + old_sz;
                const RowIdT start_id = base_row + static_cast<RowIdT>(row_off);
                for (uint32_t k = 0u; k < rlen; ++k) {
                    dst[k] = start_id + static_cast<RowIdT>(k);
                }
                row_off += rlen;
            }
        }
    }
}

template <typename RowIdT>
static bool TryFilterSingleColCompressedImpl(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                             const uint8_t *inner, uint32_t inner_len,
                                             const TzdbCpuPredItem &pred, RowIdT base_row,
                                             std::vector<RowIdT> &rids_out) {
    if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u) {
        if (pred.op == kCpuPredIsNull) {
            rids_out.reserve(rids_out.size() + cd.row_count);
            for (uint32_t r = 0u; r < cd.row_count; ++r) {
                rids_out.push_back(base_row + static_cast<RowIdT>(r));
            }
        }
        return true;
    }
    if (cd.validity_mode != TZDB_VAL_ALL_VALID) return false;
    if (cd.inner_codec == TZDB_INNER_CONSTANT) {
        const uint32_t need = (sc.type_width == 16u) ? 16u : 8u;
        if (!inner || inner_len < need) return false;
        const int64_t v = ReadFixedElemAsI64(inner, sc.logical_type);
        if (EvalFixedPred(pred.op, pred.in_count, pred.vals, true, v)) {
            rids_out.reserve(rids_out.size() + cd.row_count);
            for (uint32_t r = 0u; r < cd.row_count; ++r) {
                rids_out.push_back(base_row + static_cast<RowIdT>(r));
            }
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_RLE) {
        if (!inner || inner_len < sizeof(TzdbInnerRleHeader)) return false;
        TzdbInnerRleHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t vp = tzdb_align_up_u32(hdr.num_runs * hdr.elem_bytes, 4u);
        const uint64_t need = static_cast<uint64_t>(sizeof(hdr)) + vp +
                              static_cast<uint64_t>(hdr.num_runs) * 4ULL;
        if (hdr.elem_bytes != sc.type_width || need > inner_len) return false;
        const uint8_t *rv = inner + sizeof(hdr);
        const uint8_t *rl = rv + vp;
        if (pred.op == TENZZA_PRED_EQ) {
            const int64_t target = pred.vals[0];
            bool dispatched = true;
            switch (sc.logical_type) {
            case TZDB_TYPE_BOOL:
            case TZDB_TYPE_UINT8:
                FilterRleEqValueFirst<uint8_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                       rids_out);
                break;
            case TZDB_TYPE_INT8:
                FilterRleEqValueFirst<int8_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                      rids_out);
                break;
            case TZDB_TYPE_INT16:
                FilterRleEqValueFirst<int16_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                       rids_out);
                break;
            case TZDB_TYPE_UINT16:
                FilterRleEqValueFirst<uint16_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                        rids_out);
                break;
            case TZDB_TYPE_INT32:
            case TZDB_TYPE_DATE:
                FilterRleEqValueFirst<int32_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                       rids_out);
                break;
            case TZDB_TYPE_UINT32:
                FilterRleEqValueFirst<uint32_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                        rids_out);
                break;
            case TZDB_TYPE_INT64:
            case TZDB_TYPE_TIMESTAMP:
            case TZDB_TYPE_TIMESTAMP_S:
            case TZDB_TYPE_TIMESTAMP_MS:
            case TZDB_TYPE_TIMESTAMP_NS:
                FilterRleEqValueFirst<int64_t, RowIdT>(rv, rl, hdr.num_runs, target, base_row,
                                                       rids_out);
                break;
            default:
                dispatched = false;
                break;
            }
            if (dispatched) return true;
        }
        uint32_t row_off = 0u;
        for (uint32_t r = 0u; r < hdr.num_runs; ++r) {
            const uint32_t rlen = tzdb_read_u32_le(rl + static_cast<size_t>(r) * 4u);
            const int64_t v = ReadFixedElemAsI64(rv + static_cast<size_t>(r) * hdr.elem_bytes,
                                                 sc.logical_type);
            if (EvalFixedPred(pred.op, pred.in_count, pred.vals, true, v)) {
                for (uint32_t k = 0u; k < rlen; ++k) {
                    rids_out.push_back(base_row + static_cast<RowIdT>(row_off + k));
                }
            }
            row_off += rlen;
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_RAW_FIXED && pred.op == TENZZA_PRED_EQ && inner &&
        inner_len >= sizeof(TzdbInnerRawFixedHeader)) {
        TzdbInnerRawFixedHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint64_t need =
            static_cast<uint64_t>(sizeof(hdr)) + static_cast<uint64_t>(n) * hdr.elem_bytes;
        if (hdr.num_rows == n && hdr.elem_bytes == sc.type_width && need <= inner_len) {
            const uint8_t *raw = inner + sizeof(hdr);
            const int64_t target = pred.vals[0];
            auto scan_raw = [&](uint32_t eb) -> bool {
                if (eb == 8u && (sc.logical_type == TZDB_TYPE_INT64 ||
                                 sc.logical_type == TZDB_TYPE_TIMESTAMP ||
                                 sc.logical_type == TZDB_TYPE_TIMESTAMP_S ||
                                 sc.logical_type == TZDB_TYPE_TIMESTAMP_MS ||
                                 sc.logical_type == TZDB_TYPE_TIMESTAMP_NS)) {
                    for (uint32_t r = 0u; r < n; ++r) {
                        int64_t v = 0LL;
                        std::memcpy(&v, raw + static_cast<size_t>(r) * 8u, 8u);
                        if (v == target) rids_out.push_back(base_row + static_cast<RowIdT>(r));
                    }
                    return true;
                }
                if (eb == 4u && (sc.logical_type == TZDB_TYPE_INT32 ||
                                 sc.logical_type == TZDB_TYPE_DATE)) {
                    if (target < std::numeric_limits<int32_t>::min() ||
                        target > std::numeric_limits<int32_t>::max()) {
                        return true;
                    }
                    const int32_t tv = static_cast<int32_t>(target);
                    for (uint32_t r = 0u; r < n; ++r) {
                        int32_t v = 0;
                        std::memcpy(&v, raw + static_cast<size_t>(r) * 4u, 4u);
                        if (v == tv) rids_out.push_back(base_row + static_cast<RowIdT>(r));
                    }
                    return true;
                }
                if (eb == 2u && sc.logical_type == TZDB_TYPE_INT16) {
                    if (target < std::numeric_limits<int16_t>::min() ||
                        target > std::numeric_limits<int16_t>::max()) {
                        return true;
                    }
                    const int16_t tv = static_cast<int16_t>(target);
                    for (uint32_t r = 0u; r < n; ++r) {
                        int16_t v = 0;
                        std::memcpy(&v, raw + static_cast<size_t>(r) * 2u, 2u);
                        if (v == tv) rids_out.push_back(base_row + static_cast<RowIdT>(r));
                    }
                    return true;
                }
                if (eb == 1u && (sc.logical_type == TZDB_TYPE_UINT8 ||
                                 sc.logical_type == TZDB_TYPE_BOOL)) {
                    if (target < 0LL || target > 255LL) return true;
                    const uint8_t tv = static_cast<uint8_t>(target);
                    for (uint32_t r = 0u; r < n; ++r) {
                        if (raw[r] == tv) rids_out.push_back(base_row + static_cast<RowIdT>(r));
                    }
                    return true;
                }
                return false;
            };
            if (scan_raw(hdr.elem_bytes)) return true;
        }
    }
    if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT && pred.op == TENZZA_PRED_EQ && inner &&
        inner_len >= sizeof(TzdbInnerByteSplitHeader)) {
        TzdbInnerByteSplitHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t n = cd.row_count;
        const uint64_t pbytes = static_cast<uint64_t>(hdr.active_bytes) * n;
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) == 0u && hdr.num_rows == n &&
            hdr.elem_bytes == sc.type_width && hdr.elem_bytes <= 8u && hdr.active_bytes > 0u &&
            hdr.active_bytes <= hdr.elem_bytes && sizeof(hdr) + pbytes <= inner_len) {
            const uint64_t scale_factor =
                ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL)
                    ? hdr.scale_factor
                    : 1ULL;
            uint8_t base_raw[8];
            std::memcpy(base_raw, &hdr.base_val, 8u);
            const int64_t base_v = ReadFixedElemAsI64(base_raw, sc.logical_type);
            if (pred.vals[0] < base_v) {
                return true; // Guaranteed 0 matches since unsigned delta >= 0.
            }
            const uint64_t diff_u =
                static_cast<uint64_t>(pred.vals[0]) - static_cast<uint64_t>(base_v);
            if (scale_factor > 1ULL && (diff_u % scale_factor) != 0ULL) {
                return true;
            }
            const uint64_t want_delta = (scale_factor > 1ULL) ? (diff_u / scale_factor) : diff_u;
            if (hdr.active_bytes < 8u && (want_delta >> (hdr.active_bytes * 8u)) != 0ULL) {
                return true;
            }
            uint8_t tb[8];
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                tb[b] = static_cast<uint8_t>((want_delta >> (b * 8u)) & 0xFFu);
            }
            const uint8_t *planes = inner + sizeof(hdr);
            const uint8_t *p0 = planes;
            const uint8_t t0 = tb[0];
            for (uint32_t r = 0u; r < n; ++r) {
                if (p0[r] != t0) continue;
                bool match = true;
                for (uint32_t b = 1u; b < hdr.active_bytes; ++b) {
                    if (planes[static_cast<size_t>(b) * n + r] != tb[b]) {
                        match = false;
                        break;
                    }
                }
                if (match) rids_out.push_back(base_row + static_cast<RowIdT>(r));
            }
            return true;
        }
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT && inner &&
        inner_len >= sizeof(TzdbInnerDictBsHeader)) {
        TzdbInnerDictBsHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t dbytes = tzdb_align_up_u32(hdr.num_dict * hdr.elem_bytes, 8u);
        if (hdr.elem_bytes != sc.type_width ||
            sizeof(hdr) + dbytes + static_cast<uint64_t>(hdr.code_bytes) * hdr.num_rows > inner_len) {
            return false;
        }
        const uint8_t *dvals = inner + sizeof(hdr);
        uint32_t match_cnt = 0u;
        uint32_t match_code = 0u;
        for (uint32_t d = 0u; d < hdr.num_dict; ++d) {
            const int64_t v = ReadFixedElemAsI64(dvals + static_cast<size_t>(d) * hdr.elem_bytes,
                                                 sc.logical_type);
            if (EvalFixedPred(pred.op, pred.in_count, pred.vals, true, v)) {
                match_code = d;
                ++match_cnt;
                if (match_cnt > 1u) break;
            }
        }
        if (match_cnt == 0u) return true; // Entire RG skipped in O(num_dict)!
        if (match_cnt == 1u && hdr.num_rows == cd.row_count) {
            const uint32_t n = cd.row_count;
            const uint8_t *cp = dvals + dbytes;
            if (hdr.code_bytes == 1u && match_code < 256u) {
                const uint8_t mc = static_cast<uint8_t>(match_code);
                for (uint32_t r = 0u; r < n; ++r) {
                    if (cp[r] == mc) rids_out.push_back(base_row + static_cast<RowIdT>(r));
                }
                return true;
            }
            if (hdr.code_bytes == 2u && match_code < 65536u) {
                const uint8_t lo = static_cast<uint8_t>(match_code & 0xFFu);
                const uint8_t hi = static_cast<uint8_t>((match_code >> 8u) & 0xFFu);
                const uint8_t *cp1 = cp + n;
                for (uint32_t r = 0u; r < n; ++r) {
                    if (cp[r] == lo && cp1[r] == hi) {
                        rids_out.push_back(base_row + static_cast<RowIdT>(r));
                    }
                }
                return true;
            }
        }
    }
    return false;
}

static bool TryFilterSingleColCompressed(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                         const uint8_t *inner, uint32_t inner_len,
                                         const TzdbCpuPredItem &pred,
                                         std::vector<uint64_t> &rids_out) {
    return TryFilterSingleColCompressedImpl<uint64_t>(cd, sc, inner, inner_len, pred, cd.row_start,
                                                      rids_out);
}


} // namespace

bool TryFilterSingleColCompressedLocal(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                              const uint8_t *inner, uint32_t inner_len,
                                              const TzdbCpuPredItem &pred,
                                              std::vector<uint32_t> &rids_out) {
    return TryFilterSingleColCompressedImpl<uint32_t>(cd, sc, inner, inner_len, pred, 0u, rids_out);
}

bool ExecuteShape3Filtered(ExecutionContext &context, DuckTableEntry &dt,
                                  const TzdbTableHandle &tz, const TzdbCpuPlan &plan,
                                  DataChunk &chunk, TzdbCpuSourceState &state,
                                  SourceResultType &out_res, CpuPlanPruneHandoff *handoff) {
    if (state.stage_materialized) {
        const size_t total =
            state.stage_output_columns.empty() ? 0u : state.stage_output_columns[0].size();
        if (state.stage_output_offset >= total) {
            chunk.SetCardinality(0);
            out_res = SourceResultType::FINISHED;
            return true;
        }
        const idx_t cnt =
            std::min<idx_t>(STANDARD_VECTOR_SIZE, total - state.stage_output_offset);
        chunk.SetCardinality(cnt);
        for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
            for (idx_t r = 0u; r < cnt; ++r) {
                chunk.SetValue(c, r,
                               state.stage_output_columns[c][state.stage_output_offset + r]);
            }
        }
        state.stage_output_offset += cnt;
        out_res = (state.stage_output_offset >= total) ? SourceResultType::FINISHED
                                                       : SourceResultType::HAVE_MORE_OUTPUT;
        return true;
    }

    const TzdbCpuScanSpec &scan = *plan.scan;
    TzdbCpuPredSet pset;
    if (handoff && handoff->has_pred_set) {
        pset = std::move(handoff->pred_set);
    } else if (!TzdbCpuExtractAllPredicates(plan, false, 8u, pset)) {
        return false;
    }
    if (pset.fixed_preds.empty()) {
        return false;
    }
    RowGroupPruneResult pr;
    if (handoff && handoff->has_prune) {
        pr = std::move(handoff->prune_result);
    } else if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) {
        return false;
    }
    if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));

    if (pr.surviving.empty()) {
        chunk.SetCardinality(0);
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
        if (state.hook_state_ref) {
            state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_point_select");
        }
        out_res = SourceResultType::FINISHED;
        return true;
    }

    std::vector<uint32_t> rg_ids;
    rg_ids.reserve(pr.surviving.size());
    for (size_t i = 0u; i < pr.surviving.size(); ++i) rg_ids.push_back(pr.surviving[i].rg_idx);

    std::vector<uint32_t> pred_cids(pset.fixed_preds.size(), 0u);
    std::vector<uint32_t> uniq_cols;
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        pred_cids[i] = static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex());
        uniq_cols.push_back(pred_cids[i]);
    }
    std::sort(uniq_cols.begin(), uniq_cols.end());
    uniq_cols.erase(std::unique(uniq_cols.begin(), uniq_cols.end()), uniq_cols.end());

    std::unordered_map<uint32_t, std::vector<std::shared_ptr<const std::vector<uint8_t>>>> col_inners;
    std::string err;
    for (size_t i = 0u; i < uniq_cols.size(); ++i) {
        if (!LoadInnerChunksBatch(tz, uniq_cols[i], rg_ids, col_inners[uniq_cols[i]], err)) {
            return false;
        }
    }

    const size_t nrg = rg_ids.size();
    std::vector<std::vector<uint64_t>> rg_rids(nrg);
    std::atomic<bool> failed(false);

    TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
        if (failed.load(std::memory_order_acquire)) return;
        const uint32_t rg = rg_ids[ri];
        const uint32_t nrows = tz.row_count(rg);
        if (nrows == 0u) return;

        if (pset.fixed_preds.size() == 1u) {
            const uint32_t pc = pred_cids[0];
            const TzdbChunkDesc &cd = tz.chunk(pc, rg);
            const TzdbColSchema &sc = tz.col_schema(pc);
            const auto &inptr = col_inners[pc][ri];
            if (TryFilterSingleColCompressed(cd, sc, inptr ? inptr->data() : nullptr,
                                             inptr ? static_cast<uint32_t>(inptr->size()) : 0u,
                                             pset.fixed_preds[0], rg_rids[ri])) {
                return;
            }
        }

        std::vector<uint32_t> active;
        for (size_t p = 0u; p < pset.fixed_preds.size(); ++p) {
            const uint32_t pc = pred_cids[p];
            std::vector<int64_t> pv;
            std::vector<uint64_t> pvb;
            bool av = false, an = false;
            std::string lerr;
            if (!DecodeFixedRgInnerToI64(tz, pc, rg, col_inners[pc][ri], pv, pvb, av, an, lerr)) {
                failed.store(true, std::memory_order_release);
                return;
            }
            const TzdbCpuPredItem &pi = pset.fixed_preds[p];
            if (p == 0u) {
                for (uint32_t r = 0u; r < nrows; ++r) {
                    const bool ok = !an && (av || BitValid(pvb.data(), r));
                    if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok, ok ? pv[r] : 0LL)) {
                        active.push_back(r);
                    }
                }
            } else {
                size_t w = 0u;
                for (size_t j = 0u; j < active.size(); ++j) {
                    const uint32_t r = active[j];
                    const bool ok = !an && (av || BitValid(pvb.data(), r));
                    if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok, ok ? pv[r] : 0LL)) {
                        active[w++] = r;
                    }
                }
                active.resize(w);
            }
            if (active.empty()) return;
        }
        const uint64_t base = tz.row_start(rg);
        rg_rids[ri].reserve(active.size());
        for (size_t j = 0u; j < active.size(); ++j) rg_rids[ri].push_back(base + active[j]);
    });
    if (failed.load(std::memory_order_acquire)) return false;

    std::vector<uint64_t> all_rids;
    for (size_t ri = 0u; ri < nrg; ++ri) {
        all_rids.insert(all_rids.end(), rg_rids[ri].begin(), rg_rids[ri].end());
    }

    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_point_select");
    }

    if (all_rids.empty()) {
        chunk.SetCardinality(0);
        out_res = SourceResultType::FINISHED;
        return true;
    }

    // Fast direct emission when all outputs equal a single TENZZA_PRED_EQ predicate column
    bool all_eq_const = (pset.fixed_preds.size() == 1u &&
                         pset.fixed_preds[0].op == TENZZA_PRED_EQ);
    if (all_eq_const) {
        for (size_t c = 0u; c < plan.filtered_output_sources.size(); ++c) {
            if (plan.filtered_output_sources[c] != pset.fixed_preds[0].scan_slot) {
                all_eq_const = false;
                break;
            }
        }
    }
    if (all_eq_const && all_rids.size() <= static_cast<size_t>(STANDARD_VECTOR_SIZE)) {
        chunk.SetCardinality(all_rids.size());
        for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
            const Value v = MakeTypedFixedValue(plan.types[c], pset.fixed_preds[0].vals[0]);
            for (idx_t r = 0u; r < all_rids.size(); ++r) chunk.SetValue(c, r, v);
        }
        out_res = SourceResultType::FINISHED;
        return true;
    }

    std::vector<uint32_t> out_cids;
    out_cids.reserve(plan.filtered_output_sources.size());
    for (size_t c = 0u; c < plan.filtered_output_sources.size(); ++c) {
        out_cids.push_back(static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[plan.filtered_output_sources[c]])
                .GetPrimaryIndex()));
    }

    if (all_rids.size() <= static_cast<size_t>(STANDARD_VECTOR_SIZE)) {
        if (!FetchTzdbRowsFast(context.client, tz, all_rids, out_cids, plan.types, chunk, err)) {
            return false;
        }
        out_res = SourceResultType::FINISHED;
        return true;
    }

    // Paginate > STANDARD_VECTOR_SIZE rows cleanly
    state.stage_output_columns.assign(chunk.ColumnCount(), vector<Value>());
    for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
        state.stage_output_columns[c].reserve(all_rids.size());
    }
    for (size_t pos = 0u; pos < all_rids.size(); pos += STANDARD_VECTOR_SIZE) {
        const size_t n = std::min<size_t>(STANDARD_VECTOR_SIZE, all_rids.size() - pos);
        std::vector<uint64_t> slice(all_rids.begin() + pos, all_rids.begin() + pos + n);
        DataChunk tmp;
        tmp.Initialize(context.client, plan.types);
        if (!FetchTzdbRowsFast(context.client, tz, slice, out_cids, plan.types, tmp, err)) {
            return false;
        }
        for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
            for (idx_t r = 0u; r < tmp.size(); ++r) {
                state.stage_output_columns[c].push_back(tmp.GetValue(c, r));
            }
        }
    }
    state.stage_materialized = true;
    state.stage_output_offset = 0u;
    const idx_t cnt = std::min<idx_t>(STANDARD_VECTOR_SIZE, all_rids.size());
    chunk.SetCardinality(cnt);
    for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
        for (idx_t r = 0u; r < cnt; ++r) {
            chunk.SetValue(c, r, state.stage_output_columns[c][r]);
        }
    }
    state.stage_output_offset = cnt;
    out_res = (state.stage_output_offset >= all_rids.size()) ? SourceResultType::FINISHED
                                                             : SourceResultType::HAVE_MORE_OUTPUT;
    return true;
}


namespace {

// ============================================================================
// Shape 4 & 5: ZoneMap Fixed-Key Top-K & Sorted-Dictionary VARCHAR Top-K
// ============================================================================

static bool ValidateOrderedOutputCols(DuckTableEntry &dt, const TzdbCpuPlan &plan,
                                      std::vector<uint32_t> &out_cids) {
    out_cids.clear();
    if (plan.ordered_late_materialized) {
        if (!plan.ordered_fetch_scan || !plan.ordered_fetch_scan->bind_data ||
            plan.ordered_fetch_output_sources.size() != plan.types.size()) {
            return false;
        }
        auto &ftbl = plan.ordered_fetch_scan->bind_data->Cast<TableScanBindData>().table;
        if (!ftbl.IsDuckTable() || &ftbl.Cast<DuckTableEntry>().GetStorage() != &dt.GetStorage()) {
            return false;
        }
        out_cids.reserve(plan.ordered_fetch_output_sources.size());
        for (size_t c = 0u; c < plan.ordered_fetch_output_sources.size(); ++c) {
            const idx_t src = plan.ordered_fetch_output_sources[c];
            if (src >= plan.ordered_fetch_scan->column_ids.size() ||
                src >= plan.ordered_fetch_scan->output_types.size() ||
                plan.ordered_fetch_scan->column_ids[src].IsVirtualColumn() ||
                plan.ordered_fetch_scan->output_types[src] != plan.types[c]) {
                return false;
            }
            out_cids.push_back(static_cast<uint32_t>(
                TzdbCpuResolveStorageIndex(dt, plan.ordered_fetch_scan->column_ids[src])
                    .GetPrimaryIndex()));
        }
        return true;
    }
    const TzdbCpuScanSpec &scan = *plan.scan;
    if (plan.ordered_output_sources.size() != plan.types.size()) return false;
    out_cids.reserve(plan.ordered_output_sources.size());
    for (size_t c = 0u; c < plan.ordered_output_sources.size(); ++c) {
        const idx_t src = plan.ordered_output_sources[c];
        if (src >= scan.column_ids.size() || src >= scan.output_types.size() ||
            scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != plan.types[c]) {
            return false;
        }
        out_cids.push_back(static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[src]).GetPrimaryIndex()));
    }
    return true;
}


} // namespace

bool IsShape4FixedTopKEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                                      const TzdbCpuPlan &plan, bool gpu_ready,
                                      CpuPlanPruneHandoff &handoff) {
    if (plan.kind != TzdbCpuPlanKind::ORDERED_FILTERED_SCAN || !plan.scan ||
        !plan.scan->projection_ids.empty() || plan.ordered_limit <= 0 ||
        plan.ordered_offset < 0 || plan.ordered_limit > 1024 ||
        plan.ordered_offset > 1024 - plan.ordered_limit ||
        plan.ordered_sort_keys.empty() || plan.ordered_sort_keys.size() > 2u ||
        plan.string_case || plan.temporal_key_expr.active) {
        return false;
    }
    const TzdbCpuScanSpec &scan = *plan.scan;
    for (size_t k = 0u; k < plan.ordered_sort_keys.size(); ++k) {
        const TzdbCpuOrderedSortKeySpec &ks = plan.ordered_sort_keys[k];
        if ((ks.order_type != 0 && ks.order_type != 1) ||
            (ks.null_order != 0 && ks.null_order != 1) ||
            ks.source_index >= scan.output_types.size() ||
            ks.source_index >= scan.column_ids.size() ||
            scan.column_ids[ks.source_index].IsVirtualColumn() ||
            scan.output_types[ks.source_index] != ks.type) {
            return false;
        }
        const bool is_str = (ks.type.id() == LogicalTypeId::VARCHAR &&
                             StringType::GetCollation(ks.type).empty());
        if (k == 0u) {
            if (!IsCpuSupportedFixedType(ks.type)) return false;
        } else {
            if (!is_str && !IsCpuSupportedFixedType(ks.type)) return false;
        }
    }
    std::vector<uint32_t> out_cids;
    if (!ValidateOrderedOutputCols(dt, plan, out_cids)) return false;

    TzdbCpuPredSet pset;
    if (!TzdbCpuExtractAllPredicates(plan, true, 4u, pset)) return false;

    const uint32_t k0_cidx = static_cast<uint32_t>(
        TzdbCpuResolveStorageIndex(dt, scan.column_ids[plan.ordered_sort_keys[0].source_index])
            .GetPrimaryIndex());
    const bool desc0 = (plan.ordered_sort_keys[0].order_type != 0);
    const bool nf0 = (plan.ordered_sort_keys[0].null_order != 0);
    const bool has_filters =
        !pset.fixed_preds.empty() || pset.has_like || pset.has_nonempty_str;

    if (gpu_ready) {
        std::vector<uint32_t> key_cols;
        key_cols.push_back(k0_cidx);
        if (plan.ordered_sort_keys.size() == 2u) {
            key_cols.push_back(static_cast<uint32_t>(
                TzdbCpuResolveStorageIndex(
                    dt, scan.column_ids[plan.ordered_sort_keys[1].source_index])
                    .GetPrimaryIndex()));
        }
        if (!has_filters) {
            const uint64_t total_key_comp = SumUniqueColCompressedBytes(tz, key_cols);
            if (total_key_comp <= kWarmCompCap) {
                uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
                bool exceeded_inner = false;
                ComputeAllRgsWork(tz, key_cols, kWarmInnerCap, inner_bytes, rle_cnt, tot_chunks,
                                  exceeded_inner);
                if (!exceeded_inner) {
                    handoff.has_pred_set = true;
                    handoff.pred_set = std::move(pset);
                    handoff.has_prune = false;
                    return true;
                }
            }
            // Provable single-batch early-termination check for unfiltered clustered Top-K:
            // only stay on CPU when the first <= 16 RGs strictly prune all remaining RGs and
            // fit within the warm sub-millisecond byte caps.
            struct WarmRgBound {
                uint32_t rg_idx;
                uint32_t row_count;
                uint64_t null_cnt;
                int64_t mn;
                int64_t mx;
                bool has_mm;
            };
            const uint32_t nrg = tz.rg_count();
            std::vector<WarmRgBound> bounds;
            bounds.reserve(nrg);
            for (uint32_t rg = 0u; rg < nrg; ++rg) {
                const uint32_t rc = tz.row_count(rg);
                if (rc == 0u) continue;
                const TzdbChunkDesc &cd = tz.chunk(k0_cidx, rg);
                bounds.push_back(WarmRgBound{
                    rg, rc, cd.zone_map.null_count, cd.zone_map.min_i64, cd.zone_map.max_i64,
                    cd.zone_map.has_min_max != 0u && !cd.zone_map.is_floating &&
                        !cd.zone_map.is_unsigned});
            }
            if (bounds.empty()) {
                handoff.has_pred_set = true;
                handoff.pred_set = std::move(pset);
                handoff.has_prune = false;
                return true;
            }
            std::sort(bounds.begin(), bounds.end(),
                      [&](const WarmRgBound &a, const WarmRgBound &b) {
                          if (nf0 && (a.null_cnt > 0ULL) != (b.null_cnt > 0ULL)) {
                              return a.null_cnt > 0ULL;
                          }
                          if (a.has_mm != b.has_mm) return !a.has_mm;
                          if (desc0 ? (a.mx != b.mx) : (a.mn != b.mn)) {
                              return desc0 ? (a.mx > b.mx) : (a.mn < b.mn);
                          }
                          return a.rg_idx < b.rg_idx;
                      });
            const size_t K = static_cast<size_t>(plan.ordered_limit + plan.ordered_offset);
            const size_t w1 = std::min<size_t>(16u, bounds.size());
            bool provably_terminates = (w1 == bounds.size());
            if (!provably_terminates) {
                const WarmRgBound &nxt = bounds[w1];
                uint64_t w1_nulls = 0ULL;
                uint64_t non_null_rows = 0ULL;
                bool prefix_has_mm = true;
                int64_t guar_cutoff = desc0 ? std::numeric_limits<int64_t>::max()
                                            : std::numeric_limits<int64_t>::min();
                for (size_t i = 0u; i < w1; ++i) {
                    w1_nulls += bounds[i].null_cnt;
                    if (nf0 && w1_nulls >= K && nxt.null_cnt == 0ULL) {
                        provably_terminates = true;
                        break;
                    }
                    if (!bounds[i].has_mm) {
                        prefix_has_mm = false;
                    } else if (prefix_has_mm) {
                        const uint64_t nn =
                            (bounds[i].row_count > bounds[i].null_cnt)
                                ? (static_cast<uint64_t>(bounds[i].row_count) - bounds[i].null_cnt)
                                : 0ULL;
                        if (nn > 0ULL) {
                            if (desc0) {
                                if (bounds[i].mn < guar_cutoff) guar_cutoff = bounds[i].mn;
                            } else {
                                if (bounds[i].mx > guar_cutoff) guar_cutoff = bounds[i].mx;
                            }
                            non_null_rows += nn;
                            if (non_null_rows >= K && nxt.has_mm &&
                                (!nf0 || nxt.null_cnt == 0ULL) &&
                                (desc0 ? (nxt.mx < guar_cutoff) : (nxt.mn > guar_cutoff))) {
                                provably_terminates = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (!provably_terminates) return false;
            std::vector<RowGroupInfo> w1_rgs;
            w1_rgs.reserve(w1);
            for (size_t i = 0u; i < w1; ++i) {
                RowGroupInfo ri;
                ri.rg_idx = bounds[i].rg_idx;
                ri.row_count = bounds[i].row_count;
                w1_rgs.push_back(ri);
            }
            uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
            bool exceeded = false;
            ComputeSurvivingColWork(tz, key_cols, w1_rgs, kWarmCompCap, kWarmInnerCap, comp_bytes,
                                    inner_bytes, rle_cnt, tot_chunks, exceeded);
            if (exceeded) return false;
            handoff.has_pred_set = true;
            handoff.pred_set = std::move(pset);
            handoff.has_prune = false;
            return true;
        }

        // Warm filtered Top-K: stay on CPU only if all surviving filter + sort columns fit
        // within the warm sub-millisecond budget.
        std::vector<uint32_t> scan_cols = key_cols;
        for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
            scan_cols.push_back(static_cast<uint32_t>(
                TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                    .GetPrimaryIndex()));
        }
        if (pset.has_nonempty_str) {
            scan_cols.push_back(static_cast<uint32_t>(
                TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.nonempty_str_slot])
                    .GetPrimaryIndex()));
        }
        if (pset.has_like) {
            scan_cols.push_back(static_cast<uint32_t>(
                TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.like_slot])
                    .GetPrimaryIndex()));
        }

        RowGroupPruneResult pr;
        if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) return false;
        if (pr.surviving.empty()) {
            handoff.has_pred_set = true;
            handoff.pred_set = std::move(pset);
            handoff.has_prune = true;
            handoff.prune_result = std::move(pr);
            return true;
        }
        if (pr.pruned_rgs == 0u && SumUniqueColCompressedBytes(tz, scan_cols) > kWarmCompCap) {
            return false;
        }
        uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
        bool exceeded = false;
        ComputeSurvivingColWork(tz, scan_cols, pr.surviving, kWarmCompCap, kWarmInnerCap,
                                comp_bytes, inner_bytes, rle_cnt, tot_chunks, exceeded);
        if (exceeded) return false;
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }

    // Cold-GPU avoidance mode (!gpu_ready): preserve full ZoneMap-guided Top-K coverage.
    RowGroupPruneResult pr;
    if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) return false;
    if (pr.surviving.empty() || pr.surviving_rows <= kPrunedMaxRows) {
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }
    // Unpruned full-table VARCHAR LIKE combined with wide multi-column late materialization
    // is memory-bandwidth bound on CPU and runs much faster on GPU.
    if (pr.surviving_rows > kPrunedMaxRows && pset.has_like && out_cids.size() > 16u) {
        return false;
    }

    // General ZoneMap clustering / early-termination selectivity check on primary sort key:
    struct RgBound {
        int64_t mn;
        int64_t mx;
        bool has_mm;
    };
    std::vector<RgBound> bounds;
    bounds.reserve(pr.surviving.size());
    for (size_t i = 0u; i < pr.surviving.size(); ++i) {
        const TzdbChunkDesc &cd = tz.chunk(k0_cidx, pr.surviving[i].rg_idx);
        bounds.push_back(RgBound{cd.zone_map.min_i64, cd.zone_map.max_i64,
                                 cd.zone_map.has_min_max != 0u && !cd.zone_map.is_floating &&
                                     !cd.zone_map.is_unsigned});
    }
    std::sort(bounds.begin(), bounds.end(), [&](const RgBound &a, const RgBound &b) {
        if (a.has_mm != b.has_mm) return !a.has_mm;
        return desc0 ? (a.mx > b.mx) : (a.mn < b.mn);
    });
    size_t valid_mm = 0u;
    int64_t global_min = std::numeric_limits<int64_t>::max();
    int64_t global_max = std::numeric_limits<int64_t>::min();
    for (size_t i = 0u; i < bounds.size(); ++i) {
        if (!bounds[i].has_mm) continue;
        ++valid_mm;
        if (bounds[i].mn < global_min) global_min = bounds[i].mn;
        if (bounds[i].mx > global_max) global_max = bounds[i].mx;
    }
    if (valid_mm * 10u < bounds.size() * 9u || global_max <= global_min) return false;
    const __int128 span = static_cast<__int128>(global_max) - static_cast<__int128>(global_min);
    const size_t mid = bounds.size() / 2u;
    if (!bounds[mid].has_mm) return false;
    // Span-relative median clustering test: admits clustered/semi-sorted key distributions where
    // early ZoneMap batches prune the vast majority of RGs, while rejecting uniform random keys.
    bool clustered = false;
    if (desc0) {
        const __int128 shift =
            static_cast<__int128>(global_max) - static_cast<__int128>(bounds[mid].mx);
        clustered = (shift * 10 >= span);
    } else {
        const __int128 shift =
            static_cast<__int128>(bounds[mid].mn) - static_cast<__int128>(global_min);
        clustered = (shift * 10 >= span);
    }
    if (!clustered) return false;
    handoff.has_pred_set = true;
    handoff.pred_set = std::move(pset);
    handoff.has_prune = true;
    handoff.prune_result = std::move(pr);
    return true;
}

bool ExecuteShape4FixedTopK(ExecutionContext &context, DuckTableEntry &dt,
                                   const TzdbTableHandle &tz, const TzdbCpuPlan &plan,
                                   DataChunk &chunk, TzdbCpuSourceState &state,
                                   CpuPlanPruneHandoff *handoff) {
    const TzdbCpuScanSpec &scan = *plan.scan;
    std::vector<uint32_t> out_cids;
    if (!ValidateOrderedOutputCols(dt, plan, out_cids)) return false;

    TzdbCpuPredSet pset;
    if (handoff && handoff->has_pred_set) {
        pset = std::move(handoff->pred_set);
    } else if (!TzdbCpuExtractAllPredicates(plan, true, 4u, pset)) {
        return false;
    }

    RowGroupPruneResult pr;
    if (handoff && handoff->has_prune) {
        pr = std::move(handoff->prune_result);
    } else if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) {
        return false;
    }
    if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));

    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_zonemap_topk");
    }

    if (pr.surviving.empty()) {
        chunk.SetCardinality(0);
        return true;
    }

    const size_t K = static_cast<size_t>(plan.ordered_limit + plan.ordered_offset);
    const uint32_t k0_cidx = static_cast<uint32_t>(
        TzdbCpuResolveStorageIndex(dt, scan.column_ids[plan.ordered_sort_keys[0].source_index])
            .GetPrimaryIndex());
    const bool desc0 = (plan.ordered_sort_keys[0].order_type != 0);
    const bool nf0 = (plan.ordered_sort_keys[0].null_order != 0);

    const bool has_k1 = (plan.ordered_sort_keys.size() == 2u);
    uint32_t k1_cidx = TENZZA_NO_COL;
    bool k1_is_str = false;
    bool desc1 = false;
    bool nf1 = false;
    if (has_k1) {
        k1_cidx = static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[plan.ordered_sort_keys[1].source_index])
                .GetPrimaryIndex());
        k1_is_str = (plan.ordered_sort_keys[1].type.id() == LogicalTypeId::VARCHAR);
        desc1 = (plan.ordered_sort_keys[1].order_type != 0);
        nf1 = (plan.ordered_sort_keys[1].null_order != 0);
    }

    std::vector<uint32_t> pred_cids(pset.fixed_preds.size(), 0u);
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        pred_cids[i] = static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex());
    }
    const uint32_t ne_cidx = pset.has_nonempty_str
                                 ? static_cast<uint32_t>(
                                       TzdbCpuResolveStorageIndex(
                                           dt, scan.column_ids[pset.nonempty_str_slot])
                                           .GetPrimaryIndex())
                                 : TENZZA_NO_COL;
    const uint32_t like_cidx = pset.has_like
                                   ? static_cast<uint32_t>(
                                         TzdbCpuResolveStorageIndex(
                                             dt, scan.column_ids[pset.like_slot])
                                             .GetPrimaryIndex())
                                   : TENZZA_NO_COL;

    struct RgPlan {
        uint32_t rg_idx;
        int64_t mn;
        int64_t mx;
        uint64_t null_cnt;
        bool has_mm;
    };
    std::vector<RgPlan> rgs;
    rgs.reserve(pr.surviving.size());
    for (size_t i = 0u; i < pr.surviving.size(); ++i) {
        const uint32_t rg = pr.surviving[i].rg_idx;
        const TzdbChunkDesc &cd = tz.chunk(k0_cidx, rg);
        rgs.push_back(RgPlan{rg, cd.zone_map.min_i64, cd.zone_map.max_i64, cd.zone_map.null_count,
                             cd.zone_map.has_min_max != 0u && !cd.zone_map.is_floating &&
                                 !cd.zone_map.is_unsigned});
    }
    std::sort(rgs.begin(), rgs.end(), [&](const RgPlan &a, const RgPlan &b) {
        if (nf0 && (a.null_cnt > 0ULL) != (b.null_cnt > 0ULL)) {
            return a.null_cnt > 0ULL;
        }
        if (a.has_mm != b.has_mm) return !a.has_mm;
        if (desc0 ? (a.mx != b.mx) : (a.mn != b.mn)) {
            return desc0 ? (a.mx > b.mx) : (a.mn < b.mn);
        }
        return a.rg_idx < b.rg_idx;
    });

    struct TopKRow {
        bool k0_null = false;
        int64_t k0_val = 0LL;
        bool k1_null = false;
        int64_t k1_ival = 0LL;
        std::string k1_sval;
        uint64_t rid = 0ULL;
    };

    auto better = [&](const TopKRow &a, const TopKRow &b) -> bool {
        if (a.k0_null != b.k0_null) return nf0 ? a.k0_null : !a.k0_null;
        if (!a.k0_null && a.k0_val != b.k0_val) {
            return desc0 ? (a.k0_val > b.k0_val) : (a.k0_val < b.k0_val);
        }
        if (has_k1) {
            if (a.k1_null != b.k1_null) return nf1 ? a.k1_null : !a.k1_null;
            if (!a.k1_null) {
                if (k1_is_str) {
                    const int c = CompareBytesLex(
                        reinterpret_cast<const uint8_t *>(a.k1_sval.data()),
                        static_cast<uint32_t>(a.k1_sval.size()),
                        reinterpret_cast<const uint8_t *>(b.k1_sval.data()),
                        static_cast<uint32_t>(b.k1_sval.size()));
                    if (c != 0) return desc1 ? (c > 0) : (c < 0);
                } else if (a.k1_ival != b.k1_ival) {
                    return desc1 ? (a.k1_ival > b.k1_ival) : (a.k1_ival < b.k1_ival);
                }
            }
        }
        return a.rid < b.rid;
    };

    // Columns loaded only for RGs surviving the k0 cutoff pass (excluding k0_cidx itself).
    std::unordered_set<uint32_t> always_other_cols;
    if (has_k1 && k1_cidx != k0_cidx) always_other_cols.insert(k1_cidx);
    if (ne_cidx != TENZZA_NO_COL && ne_cidx != k0_cidx) always_other_cols.insert(ne_cidx);
    if (like_cidx != TENZZA_NO_COL && like_cidx != k0_cidx) {
        always_other_cols.insert(like_cidx);
    }
    std::vector<uint32_t> other_cols;
    for (auto it = always_other_cols.begin(); it != always_other_cols.end(); ++it) {
        other_cols.push_back(*it);
    }
    for (size_t i = 0u; i < pred_cids.size(); ++i) {
        if (pred_cids[i] != k0_cidx) other_cols.push_back(pred_cids[i]);
    }
    std::sort(other_cols.begin(), other_cols.end());
    other_cols.erase(std::unique(other_cols.begin(), other_cols.end()), other_cols.end());

    struct RgK0State {
        std::vector<int64_t> vals;
        std::vector<uint64_t> vb;
        std::vector<uint32_t> cand;
        bool av;
        bool an;

        RgK0State() : av(false), an(false) {}
    };

    struct DecFixedLocal {
        std::vector<int64_t> vals;
        std::vector<uint64_t> vbits;
        bool all_valid;
        bool all_null;

        DecFixedLocal() : all_valid(false), all_null(false) {}
    };

    std::vector<TopKRow> global_top;
    global_top.reserve(K * 2u);

    size_t pos = 0u;
    size_t wave_sz = 16u;
    while (pos < rgs.size()) {
        // Sound ZoneMap early-termination check!
        bool has_cutoff = false;
        int64_t cutoff_k0 = 0LL;
        bool cutoff_is_null = false;
        if (global_top.size() >= K) {
            const TopKRow &worst = global_top[K - 1u];
            cutoff_is_null = worst.k0_null;
            cutoff_k0 = worst.k0_val;
            has_cutoff = !cutoff_is_null || nf0;
            if (has_cutoff && !cutoff_is_null) {
                const RgPlan &nxt = rgs[pos];
                const bool nxt_no_better_null = (!nf0 || nxt.null_cnt == 0ULL);
                if (nxt.has_mm && nxt_no_better_null &&
                    (desc0 ? (nxt.mx < cutoff_k0) : (nxt.mn > cutoff_k0))) {
                    AddStorageRgPruned(static_cast<int64_t>(rgs.size() - pos));
                    break;
                }
            } else if (cutoff_is_null && nf0) {
                if (rgs[pos].null_cnt == 0ULL) {
                    AddStorageRgPruned(static_cast<int64_t>(rgs.size() - pos));
                    break;
                }
            }
        }

        const size_t wend = std::min<size_t>(rgs.size(), pos + wave_sz);
        std::vector<uint32_t> batch_rgs;
        batch_rgs.reserve(wend - pos);
        for (size_t i = pos; i < wend; ++i) {
            // Also skip any individual RG inside the batch provably pruned by cutoff!
            if (has_cutoff && !cutoff_is_null && rgs[i].has_mm &&
                (!nf0 || rgs[i].null_cnt == 0ULL) &&
                (desc0 ? (rgs[i].mx < cutoff_k0) : (rgs[i].mn > cutoff_k0))) {
                AddStorageRgPruned(1LL);
                continue;
            }
            batch_rgs.push_back(rgs[i].rg_idx);
        }
        pos = wend;
        wave_sz = std::min<size_t>(64u, wave_sz * 2u);
        if (batch_rgs.empty()) continue;

        // Pass A (hot primary key): load ONLY k0_cidx and filter rows passing cutoff_k0.
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> k0_inners;
        std::string err;
        if (!LoadInnerChunksBatch(tz, k0_cidx, batch_rgs, k0_inners, err)) {
            return false;
        }

        std::vector<RgK0State> k0_states(batch_rgs.size());
        std::atomic<bool> failed(false);

        TzdbCpuPool::Instance().ParallelFor(batch_rgs.size(), [&](size_t bi) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = batch_rgs[bi];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;

            RgK0State &st = k0_states[bi];
            std::string lerr;
            if (!DecodeFixedRgInnerToI64(tz, k0_cidx, rg, k0_inners[bi], st.vals, st.vb, st.av,
                                         st.an, lerr)) {
                failed.store(true, std::memory_order_release);
                return;
            }

            if (has_cutoff && !cutoff_is_null) {
                for (uint32_t r = 0u; r < nrows; ++r) {
                    const bool ok = !st.an && (st.av || BitValid(st.vb.data(), r));
                    if (!ok) {
                        if (nf0) st.cand.push_back(r);
                    } else {
                        const int64_t v = st.vals[r];
                        if (desc0 ? (v >= cutoff_k0) : (v <= cutoff_k0)) {
                            st.cand.push_back(r);
                        }
                    }
                }
            } else if (cutoff_is_null && nf0) {
                if (!st.av) {
                    for (uint32_t r = 0u; r < nrows; ++r) {
                        if (st.an || !BitValid(st.vb.data(), r)) st.cand.push_back(r);
                    }
                }
            } else {
                st.cand.resize(nrows);
                for (uint32_t r = 0u; r < nrows; ++r) st.cand[r] = r;
            }

            // Apply any non-tautology fixed predicates on k0_cidx immediately.
            for (size_t p = 0u; p < pset.fixed_preds.size() && !st.cand.empty(); ++p) {
                if (pred_cids[p] != k0_cidx) continue;
                const TzdbCpuPredItem &pi = pset.fixed_preds[p];
                if (IsFixedPredAlwaysTrueForRg(tz.chunk(k0_cidx, rg), pi)) continue;
                const int64_t *vp = st.vals.data();
                const uint64_t *vb = st.vb.empty() ? nullptr : st.vb.data();
                size_t w = 0u;
                for (size_t j = 0u; j < st.cand.size(); ++j) {
                    const uint32_t r = st.cand[j];
                    const bool ok = !st.an && (st.av || BitValid(vb, r));
                    if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok, ok ? vp[r] : 0LL)) {
                        st.cand[w++] = r;
                    }
                }
                st.cand.resize(w);
            }
            if (st.cand.empty()) {
                st.vals.clear();
                st.vb.clear();
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        std::vector<size_t> active_bis;
        std::vector<uint32_t> active_rgs;
        active_bis.reserve(batch_rgs.size());
        active_rgs.reserve(batch_rgs.size());
        for (size_t bi = 0u; bi < batch_rgs.size(); ++bi) {
            if (!k0_states[bi].cand.empty()) {
                active_bis.push_back(bi);
                active_rgs.push_back(batch_rgs[bi]);
            }
        }
        if (active_bis.empty()) continue;

        // Pass B (cold secondary/filter columns): load ONLY for active_rgs, and skip
        // tautology-only chunks for predicate-only columns!
        std::unordered_map<uint32_t, std::vector<std::shared_ptr<const std::vector<uint8_t>>>>
            col_inners;
        for (size_t i = 0u; i < other_cols.size(); ++i) {
            const uint32_t cidx = other_cols[i];
            if (always_other_cols.find(cidx) != always_other_cols.end()) {
                if (!LoadInnerChunksBatch(tz, cidx, active_rgs, col_inners[cidx], err)) {
                    return false;
                }
            } else {
                auto &vec = col_inners[cidx];
                vec.assign(active_rgs.size(), std::shared_ptr<const std::vector<uint8_t>>());
                std::vector<uint32_t> need_rgs;
                std::vector<size_t> need_ai;
                need_rgs.reserve(active_rgs.size());
                need_ai.reserve(active_rgs.size());
                for (size_t ai = 0u; ai < active_rgs.size(); ++ai) {
                    const uint32_t rg = active_rgs[ai];
                    const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                    bool need = false;
                    for (size_t p = 0u; p < pset.fixed_preds.size(); ++p) {
                        if (pred_cids[p] != cidx) continue;
                        if (!IsFixedPredAlwaysTrueForRg(cd, pset.fixed_preds[p])) {
                            need = true;
                            break;
                        }
                    }
                    if (need) {
                        need_rgs.push_back(rg);
                        need_ai.push_back(ai);
                    }
                }
                if (!need_rgs.empty()) {
                    std::vector<std::shared_ptr<const std::vector<uint8_t>>> sub_inners;
                    if (!LoadInnerChunksBatch(tz, cidx, need_rgs, sub_inners, err)) {
                        return false;
                    }
                    for (size_t j = 0u; j < need_ai.size(); ++j) {
                        vec[need_ai[j]] = std::move(sub_inners[j]);
                    }
                }
            }
        }

        std::vector<std::vector<TopKRow>> rg_tops(active_bis.size());

        TzdbCpuPool::Instance().ParallelFor(active_bis.size(), [&](size_t ai) {
            if (failed.load(std::memory_order_acquire)) return;
            const size_t bi = active_bis[ai];
            const uint32_t rg = active_rgs[ai];
            RgK0State &st = k0_states[bi];
            std::vector<uint32_t> &cand = st.cand;
            std::string lerr;

            // 2. Apply remaining non-tautology fixed predicates
            std::unordered_map<uint32_t, DecFixedLocal> fixed_cache;
            auto get_fixed = [&](uint32_t cidx) -> const DecFixedLocal * {
                auto it = fixed_cache.find(cidx);
                if (it != fixed_cache.end()) return &it->second;
                DecFixedLocal df;
                if (!DecodeFixedRgInnerToI64(tz, cidx, rg, col_inners[cidx][ai], df.vals, df.vbits,
                                             df.all_valid, df.all_null, lerr)) {
                    failed.store(true, std::memory_order_release);
                    return nullptr;
                }
                auto ins = fixed_cache.emplace(cidx, std::move(df));
                return &ins.first->second;
            };

            for (size_t p = 0u; p < pset.fixed_preds.size() && !cand.empty(); ++p) {
                const uint32_t pc = pred_cids[p];
                if (pc == k0_cidx) continue;
                const TzdbCpuPredItem &pi = pset.fixed_preds[p];
                if (IsFixedPredAlwaysTrueForRg(tz.chunk(pc, rg), pi)) continue;
                const DecFixedLocal *df = get_fixed(pc);
                if (!df) return;
                const int64_t *vp = df->vals.data();
                const uint64_t *vb = df->vbits.empty() ? nullptr : df->vbits.data();
                size_t w = 0u;
                for (size_t j = 0u; j < cand.size(); ++j) {
                    const uint32_t r = cand[j];
                    const bool ok = !df->all_null && (df->all_valid || BitValid(vb, r));
                    if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok, ok ? vp[r] : 0LL)) {
                        cand[w++] = r;
                    }
                }
                cand.resize(w);
            }
            if (cand.empty()) return;

            // 3. Apply string predicates (dict-level LIKE / empty_code O(1) lookup!)
            std::unordered_map<uint32_t, DecodedVarcharRg> str_cache;
            auto get_str = [&](uint32_t cidx, bool need_offs) -> const DecodedVarcharRg * {
                auto it = str_cache.find(cidx);
                if (it != str_cache.end() &&
                    (!need_offs || !it->second.use_dict_sub || !it->second.dsv.dict_starts.empty())) {
                    return &it->second;
                }
                DecodedVarcharRg dv;
                if (!OpenVarcharRgInner(tz, cidx, rg, col_inners[cidx][ai], need_offs, dv, lerr)) {
                    failed.store(true, std::memory_order_release);
                    return nullptr;
                }
                str_cache[cidx] = std::move(dv);
                return &str_cache[cidx];
            };

            if (ne_cidx != TENZZA_NO_COL) {
                // Never decode front-coded dictionary strings just to test code != empty_code.
                const DecodedVarcharRg *dv = get_str(ne_cidx, false);
                if (!dv || dv->all_null) return;
                size_t w = 0u;
                if (dv->use_dict_sub) {
                    const uint32_t ec = dv->dsv.empty_code;
                    for (size_t j = 0u; j < cand.size(); ++j) {
                        const uint32_t r = cand[j];
                        const uint32_t c = dv->dsv.RowCode(r);
                        if (c != 0u && c != ec) cand[w++] = r;
                    }
                } else {
                    for (size_t j = 0u; j < cand.size(); ++j) {
                        const uint32_t r = cand[j];
                        const uint8_t *sp = nullptr;
                        uint32_t sl = 0u;
                        if (dv->RowStr(r, sp, sl) && sl > 0u) cand[w++] = r;
                    }
                }
                cand.resize(w);
                if (cand.empty()) return;
            }

            if (like_cidx != TENZZA_NO_COL) {
                const DecodedVarcharRg *dv = get_str(like_cidx, true);
                if (!dv || dv->all_null) return;
                const uint8_t *lit = pset.like_lit.empty() ? nullptr : pset.like_lit.data();
                const uint32_t llen = static_cast<uint32_t>(pset.like_lit.size());
                const bool neg = (pset.like_negate != 0);
                size_t w = 0u;
                if (dv->use_dict_sub) {
                    const uint32_t de = dv->dsv.dict_entries;
                    if (cand.size() * 4u < de) {
                        std::unordered_map<uint32_t, uint8_t> tested;
                        tested.reserve(cand.size());
                        for (size_t j = 0u; j < cand.size(); ++j) {
                            const uint32_t r = cand[j];
                            const uint32_t c = dv->dsv.RowCode(r);
                            if (c == 0u) continue;
                            auto it = tested.find(c);
                            uint8_t ok_m = 0u;
                            if (it != tested.end()) {
                                ok_m = it->second;
                            } else {
                                uint32_t sl = 0u;
                                const uint8_t *sp = dv->dsv.DictData(c, sl);
                                const bool m = ByteSubstrContains(sp, sl, lit, llen);
                                ok_m = (m != neg) ? 1u : 0u;
                                tested.emplace(c, ok_m);
                            }
                            if (ok_m) cand[w++] = r;
                        }
                    } else {
                        std::vector<uint8_t> dmatch(de, 0u);
                        for (uint32_t c = 1u; c < de; ++c) {
                            uint32_t sl = 0u;
                            const uint8_t *sp = dv->dsv.DictData(c, sl);
                            const bool m = ByteSubstrContains(sp, sl, lit, llen);
                            dmatch[c] = (m != neg) ? 1u : 0u;
                        }
                        for (size_t j = 0u; j < cand.size(); ++j) {
                            const uint32_t r = cand[j];
                            if (dmatch[dv->dsv.RowCode(r)]) cand[w++] = r;
                        }
                    }
                } else {
                    for (size_t j = 0u; j < cand.size(); ++j) {
                        const uint32_t r = cand[j];
                        const uint8_t *sp = nullptr;
                        uint32_t sl = 0u;
                        if (dv->RowStr(r, sp, sl)) {
                            const bool m = ByteSubstrContains(sp, sl, lit, llen);
                            if (m != neg) cand[w++] = r;
                        }
                    }
                }
                cand.resize(w);
                if (cand.empty()) return;
            }

            // 4. Maintain per-RG Top-K (open k1_is_str with need_offs=false and decode ONLY
            // individual 16-entry FC groups for rows reaching the Top-K heap!)
            const int64_t *k1_vals_ptr = nullptr;
            const uint64_t *k1_vb_ptr = nullptr;
            bool k1_av = false, k1_an = false;
            const DecodedVarcharRg *k1_dv = nullptr;
            if (has_k1) {
                if (k1_is_str) {
                    k1_dv = get_str(k1_cidx, false);
                    if (!k1_dv) return;
                } else if (k1_cidx == k0_cidx) {
                    k1_vals_ptr = st.vals.data();
                    k1_vb_ptr = st.vb.empty() ? nullptr : st.vb.data();
                    k1_av = st.av;
                    k1_an = st.an;
                } else {
                    const DecFixedLocal *df = get_fixed(k1_cidx);
                    if (!df) return;
                    k1_vals_ptr = df->vals.data();
                    k1_vb_ptr = df->vbits.empty() ? nullptr : df->vbits.data();
                    k1_av = df->all_valid;
                    k1_an = df->all_null;
                }
            }

            // Use a max-heap (worst element at front) of size <= K!
            std::vector<TopKRow> heap;
            heap.reserve(K + 1u);
            std::unordered_map<uint32_t, std::string> k1_fc_cache;
            const uint64_t rbase = tz.row_start(rg);
            for (size_t j = 0u; j < cand.size(); ++j) {
                const uint32_t r = cand[j];
                const bool r0_null = st.an || (!st.av && !BitValid(st.vb.data(), r));
                const int64_t r0_val = r0_null ? 0LL : st.vals[r];
                if (heap.size() == K) {
                    const TopKRow &w = heap.front();
                    if (r0_null != w.k0_null) {
                        if (!(nf0 ? r0_null : !r0_null)) continue;
                    } else if (!r0_null && r0_val != w.k0_val) {
                        if (!(desc0 ? (r0_val > w.k0_val) : (r0_val < w.k0_val))) continue;
                    }
                }
                TopKRow row;
                row.k0_null = r0_null;
                row.k0_val = r0_val;
                row.rid = rbase + r;
                if (has_k1) {
                    if (k1_is_str) {
                        if (k1_dv->all_null) {
                            row.k1_null = true;
                        } else if (k1_dv->use_dict_sub) {
                            const uint32_t code = k1_dv->dsv.RowCode(r);
                            if (code == 0u) {
                                row.k1_null = true;
                            } else if (!k1_dv->dsv.dict_starts.empty()) {
                                uint32_t sl = 0u;
                                const uint8_t *sp = k1_dv->dsv.DictData(code, sl);
                                row.k1_null = false;
                                if (sl > 0u) {
                                    row.k1_sval.assign(reinterpret_cast<const char *>(sp), sl);
                                }
                            } else if (k1_dv->dsv.ends_mode == 2u) {
                                auto cit = k1_fc_cache.find(code);
                                if (cit != k1_fc_cache.end()) {
                                    row.k1_null = false;
                                    row.k1_sval = cit->second;
                                } else if (k1_fc_cache.size() >= 256u &&
                                           k1_fc_cache.size() * 8u >= k1_dv->dsv.dict_entries) {
                                    // Many distinct codes tie on k0: materialize full dict once.
                                    k1_fc_cache.clear();
                                    k1_dv = get_str(k1_cidx, true);
                                    if (!k1_dv || !k1_dv->use_dict_sub ||
                                        k1_dv->dsv.dict_starts.empty()) {
                                        failed.store(true, std::memory_order_release);
                                        return;
                                    }
                                    uint32_t sl = 0u;
                                    const uint8_t *sp = k1_dv->dsv.DictData(code, sl);
                                    row.k1_null = false;
                                    if (sl > 0u) {
                                        row.k1_sval.assign(reinterpret_cast<const char *>(sp), sl);
                                    }
                                } else {
                                    const auto &k1_inptr = col_inners[k1_cidx][ai];
                                    std::string decoded_s;
                                    if (!k1_inptr ||
                                        !DecodeSingleFcDictEntry(
                                            k1_inptr->data(),
                                            static_cast<uint32_t>(k1_inptr->size()), code,
                                            decoded_s)) {
                                        failed.store(true, std::memory_order_release);
                                        return;
                                    }
                                    row.k1_null = false;
                                    row.k1_sval = decoded_s;
                                    k1_fc_cache.emplace(code, std::move(decoded_s));
                                }
                            } else {
                                // ends_mode == 0 or 1: lazily populate dict offsets once.
                                k1_dv = get_str(k1_cidx, true);
                                if (!k1_dv || !k1_dv->use_dict_sub ||
                                    k1_dv->dsv.dict_starts.empty()) {
                                    failed.store(true, std::memory_order_release);
                                    return;
                                }
                                uint32_t sl = 0u;
                                const uint8_t *sp = k1_dv->dsv.DictData(code, sl);
                                row.k1_null = false;
                                if (sl > 0u) {
                                    row.k1_sval.assign(reinterpret_cast<const char *>(sp), sl);
                                }
                            }
                        } else {
                            const uint8_t *sp = nullptr;
                            uint32_t sl = 0u;
                            if (k1_dv->RowStr(r, sp, sl)) {
                                row.k1_null = false;
                                row.k1_sval.assign(reinterpret_cast<const char *>(sp), sl);
                            } else {
                                row.k1_null = true;
                            }
                        }
                    } else {
                        row.k1_null = k1_an || (!k1_av && !BitValid(k1_vb_ptr, r));
                        row.k1_ival = row.k1_null ? 0LL : k1_vals_ptr[r];
                    }
                }
                if (heap.size() < K) {
                    heap.push_back(std::move(row));
                    std::push_heap(heap.begin(), heap.end(), better);
                } else if (better(row, heap.front())) {
                    std::pop_heap(heap.begin(), heap.end(), better);
                    heap.back() = std::move(row);
                    std::push_heap(heap.begin(), heap.end(), better);
                }
            }
            rg_tops[ai] = std::move(heap);
        });
        if (failed.load(std::memory_order_acquire)) return false;

        for (size_t ai = 0u; ai < rg_tops.size(); ++ai) {
            for (size_t j = 0u; j < rg_tops[ai].size(); ++j) {
                global_top.push_back(std::move(rg_tops[ai][j]));
            }
        }
        if (global_top.size() > K) {
            std::partial_sort(global_top.begin(), global_top.begin() + K, global_top.end(), better);
            global_top.resize(K);
        } else {
            std::sort(global_top.begin(), global_top.end(), better);
        }
    }

    const size_t off = static_cast<size_t>(plan.ordered_offset);
    if (global_top.size() <= off) {
        chunk.SetCardinality(0);
        return true;
    }
    const size_t emit_n = std::min<size_t>(static_cast<size_t>(plan.ordered_limit),
                                           global_top.size() - off);
    std::vector<uint64_t> win_rids;
    win_rids.reserve(emit_n);
    for (size_t i = 0u; i < emit_n; ++i) {
        win_rids.push_back(global_top[off + i].rid);
    }

    std::string err;
    return FetchTzdbRowsFast(context.client, tz, win_rids, out_cids, plan.types, chunk, err);
}


} // namespace tzdb_cpu_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
