// SPDX-License-Identifier: Apache-2.0
// Lean fail-safe CPU fallback executor for leaf multi-aggregate & Top-N subtrees
// using DuckDB DataTable::Scan (or companion .tzdb decode) + std::unordered_map.
// Schema-agnostic, strict -std=c++11.
#include "executor/subtree_multi_agg_internal.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/tzdb_duck_bridge.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace tenzza {

namespace {

using namespace subtree_multi_agg_detail;

int64_t ReadRawFixedI64(const uint8_t *vals, LogicalTypeId tid, uint32_t r) {
    switch (tid) {
    case LogicalTypeId::TINYINT: return static_cast<int64_t>(reinterpret_cast<const int8_t *>(vals)[r]);
    case LogicalTypeId::SMALLINT: return static_cast<int64_t>(reinterpret_cast<const int16_t *>(vals)[r]);
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: return static_cast<int64_t>(reinterpret_cast<const int32_t *>(vals)[r]);
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: return reinterpret_cast<const int64_t *>(vals)[r];
    case LogicalTypeId::UTINYINT: return static_cast<int64_t>(vals[r]);
    case LogicalTypeId::USMALLINT: return static_cast<int64_t>(reinterpret_cast<const uint16_t *>(vals)[r]);
    case LogicalTypeId::UINTEGER: return static_cast<int64_t>(reinterpret_cast<const uint32_t *>(vals)[r]);
    default: return 0LL;
    }
}

struct CpuGroupAcc {
    uint64_t rows;
    uint64_t lo[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    int64_t hi[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    int64_t cnt[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    std::vector<std::unordered_set<int64_t>> distincts;

    explicit CpuGroupAcc(size_t num_dist = 0u) : rows(0ULL), distincts(num_dist) {
        std::memset(lo, 0, sizeof(lo));
        std::memset(hi, 0, sizeof(hi));
        std::memset(cnt, 0, sizeof(cnt));
    }
};

void UpdateAcc(CpuGroupAcc &acc, const FragmentSubtreeMultiAggSpec &spec, const int *agg_dist_idx,
               const idx_t *agg_cidx, const int64_t *vals, const uint8_t *nulls) {
    ++acc.rows;
    for (size_t a = 0; a < spec.aggs.size(); ++a) {
        const auto &as = spec.aggs[a].gpu_agg;
        if (as.kind == TENZZA_MA_AGG_COUNT_STAR || nulls[agg_cidx[a]] != 0u) continue;
        const int64_t raw = vals[agg_cidx[a]];
        switch (as.kind) {
        case TENZZA_MA_AGG_COUNT_NONNULL: acc.lo[a]++; break;
        case TENZZA_MA_AGG_SUM_I64:
        case TENZZA_MA_AGG_AVG_I64: AddI128Host(acc.lo[a], acc.hi[a], raw); acc.cnt[a]++; break;
        case TENZZA_MA_AGG_MIN_I64:
        case TENZZA_MA_AGG_MAX_I64: {
            const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
            const bool better = (as.kind == TENZZA_MA_AGG_MIN_I64)
                                    ? (tv < static_cast<int64_t>(acc.lo[a]))
                                    : (tv > static_cast<int64_t>(acc.lo[a]));
            if (acc.cnt[a] == 0 || better) acc.lo[a] = static_cast<uint64_t>(tv);
            acc.cnt[a]++;
            break;
        }
        case TENZZA_MA_AGG_SUM_COND_COUNT:
            if (EvalPredHost(raw, as.aux_op, as.aux_val)) acc.lo[a]++;
            break;
        case TENZZA_MA_AGG_COUNT_DISTINCT_I64:
            acc.distincts[static_cast<size_t>(agg_dist_idx[a])].insert(raw);
            break;
        default: break;
        }
    }
}

void StoreAccIntoResult(const FragmentSubtreeMultiAggSpec &spec, const int *agg_dist_idx,
                        const CpuGroupAcc &acc, SubtreeMaterializedResult &res, size_t g, size_t stride) {
    for (size_t a = 0; a < spec.aggs.size(); ++a) {
        const size_t dst = a * stride + g;
        res.agg_hi_buf[dst] = 0LL;
        const int32_t kind = spec.aggs[a].gpu_agg.kind;
        if (kind == TENZZA_MA_AGG_COUNT_STAR) {
            res.agg_lo_buf[dst] = acc.rows;
            res.agg_cnt_buf[dst] = static_cast<int64_t>(acc.rows);
        } else if (kind == TENZZA_MA_AGG_COUNT_NONNULL || kind == TENZZA_MA_AGG_SUM_COND_COUNT) {
            res.agg_lo_buf[dst] = acc.lo[a];
            res.agg_cnt_buf[dst] = static_cast<int64_t>(kind == TENZZA_MA_AGG_SUM_COND_COUNT ? acc.rows : acc.lo[a]);
        } else if (kind == TENZZA_MA_AGG_SUM_I64 || kind == TENZZA_MA_AGG_AVG_I64 ||
                   kind == TENZZA_MA_AGG_MIN_I64 || kind == TENZZA_MA_AGG_MAX_I64) {
            res.agg_lo_buf[dst] = (acc.cnt[a] > 0) ? acc.lo[a] : 0ULL;
            if (kind == TENZZA_MA_AGG_SUM_I64 || kind == TENZZA_MA_AGG_AVG_I64)
                res.agg_hi_buf[dst] = (acc.cnt[a] > 0) ? acc.hi[a] : 0LL;
            res.agg_cnt_buf[dst] = acc.cnt[a];
        } else if (kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
            const uint64_t dc = static_cast<uint64_t>(acc.distincts[static_cast<size_t>(agg_dist_idx[a])].size());
            res.agg_lo_buf[dst] = dc; res.agg_cnt_buf[dst] = static_cast<int64_t>(dc);
        } else {
            res.agg_lo_buf[dst] = 0ULL; res.agg_cnt_buf[dst] = 0LL;
        }
    }
}

} // namespace

namespace subtree_multi_agg_detail {

void ExecuteCpuFallbackIntoCollection(ClientContext &ctx, DuckTableEntry &dt,
                                      const FragmentSubtreeMultiAggSpec &spec,
                                      ColumnDataCollection &out_collection) {
    const size_t req_nc = spec.required_cols.size();
    const size_t nf = spec.filters.size();
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();

    std::unordered_map<uint32_t, idx_t> oid_to_scan;
    vector<StorageIndex> scan_cols;
    vector<LogicalType> scan_types;
    for (size_t i = 0; i < req_nc; ++i) {
        oid_to_scan[spec.required_cols[i].storage_oid] = i;
        scan_cols.emplace_back(spec.required_cols[i].storage_oid);
        scan_types.push_back(spec.required_cols[i].logical_type);
    }
    vector<idx_t> filt_cidx(nf), key_cidx(nk), agg_cidx(na, 0);
    int agg_dist_idx[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    size_t num_dist = 0u;
    for (size_t f = 0; f < nf; ++f) filt_cidx[f] = oid_to_scan[spec.filters[f].col_id];
    for (size_t k = 0; k < nk; ++k) key_cidx[k] = oid_to_scan[spec.keys[k].gpu_key.col_id];
    for (size_t a = 0; a < na; ++a) {
        agg_dist_idx[a] = -1;
        const int32_t kind = spec.aggs[a].gpu_agg.kind;
        if (kind != TENZZA_MA_AGG_COUNT_STAR) agg_cidx[a] = oid_to_scan[spec.aggs[a].gpu_agg.col_id];
        if (kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64) agg_dist_idx[a] = static_cast<int>(num_dist++);
    }

    CpuGroupAcc ungrouped(nk == 0u ? num_dist : 0u);
    std::unordered_map<CpuGroupKey, CpuGroupAcc, CpuGroupKeyHash> groups;

    auto ingest_row = [&](const int64_t *vals, const uint8_t *nulls) {
        for (size_t f = 0; f < nf; ++f) {
            const idx_t ci = filt_cidx[f];
            const bool nu = (nulls[ci] != 0u);
            const int32_t op = spec.filters[f].pred_op;
            if (op == TENZZA_MA_PRED_IS_NULL) { if (!nu) return; continue; }
            if (op == TENZZA_MA_PRED_IS_NOT_NULL) { if (nu) return; continue; }
            if (nu || !EvalPredHost(vals[ci], op, spec.filters[f].val)) return;
        }
        if (nk == 0u) {
            UpdateAcc(ungrouped, spec, agg_dist_idx, agg_cidx.data(), vals, nulls);
            return;
        }
        CpuGroupKey gk;
        for (size_t k = 0; k < nk; ++k) {
            const idx_t ci = key_cidx[k];
            const bool nu = (nulls[ci] != 0u);
            const int64_t kv = nu ? 0LL : ApplyTransformHost(vals[ci], spec.keys[k].gpu_key.transform, spec.keys[k].gpu_key.cmp_val);
            const bool out_nu = nu && (spec.keys[k].wrapper_kind != SubtreeMultiAggKeyWrapperKind::CASE_MAP);
            if (k == 0u) { gk.k0 = kv; if (out_nu) gk.null_mask |= 1u; }
            else { gk.k1 = kv; if (out_nu) gk.null_mask |= 2u; }
        }
        auto it = groups.find(gk);
        if (it == groups.end()) it = groups.emplace(gk, CpuGroupAcc(num_dist)).first;
        UpdateAcc(it->second, spec, agg_dist_idx, agg_cidx.data(), vals, nulls);
    };

    std::vector<int64_t> rv(req_nc);
    std::vector<uint8_t> rn(req_nc);
    std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt);
    if (tz) {
        tenzza::SetStorageBackend("tzdb");
        tenzza::SetStorageIoTransport(tenzza::IoTransportKindToName(tz->transport_kind()));
        if (req_nc == 0u && nf == 0u && nk == 0u) {
            ungrouped.rows = tz->total_rows();
        } else {
            std::vector<std::vector<uint8_t>> cvals(req_nc);
            std::vector<std::vector<uint64_t>> cvbits(req_nc);
            std::vector<uint8_t> all_null(req_nc, 0u), all_valid(req_nc, 1u);
            for (uint32_t rg = 0u; rg < tz->rg_count(); ++rg) {
                if (ctx.interrupted) throw InterruptException();
                const uint32_t rg_rows = tz->row_count(rg);
                if (rg_rows == 0u) continue;
                for (size_t c = 0; c < req_nc; ++c) {
                    const uint32_t cidx = static_cast<uint32_t>(scan_cols[c].GetPrimaryIndex());
                    const TzdbChunkDesc &cd = tz->chunk(cidx, rg);
                    all_null[c] = (cd.validity_mode == TZDB_VAL_ALL_NULL) ? 1u : 0u;
                    all_valid[c] = (cd.validity_mode == TZDB_VAL_ALL_VALID) ? 1u : 0u;
                    if (all_null[c]) continue;
                    cvals[c].resize(static_cast<size_t>(rg_rows) * tz->col_schema(cidx).type_width);
                    uint64_t *vp = nullptr;
                    if (!all_valid[c]) { cvbits[c].assign((rg_rows + 63u) / 64u, 0ULL); vp = cvbits[c].data(); }
                    std::string err;
                    if (!tz->DecodeFixedRgCpu(cidx, rg, cvals[c].data(), vp, err, false, false)) {
                        throw InvalidInputException("subtree cpu fallback tzdb decode failed: %s", err.c_str());
                    }
                }
                for (uint32_t r = 0u; r < rg_rows; ++r) {
                    for (size_t c = 0; c < req_nc; ++c) {
                        const bool nu = all_null[c] || (!all_valid[c] && (((cvbits[c][r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL));
                        rn[c] = nu ? 1u : 0u;
                        rv[c] = nu ? 0LL : ReadRawFixedI64(cvals[c].data(), scan_types[c].id(), r);
                    }
                    ingest_row(rv.data(), rn.data());
                }
            }
        }
    } else {
        if (scan_cols.empty()) {
            const auto &c0 = dt.GetColumn(LogicalIndex(0));
            scan_cols.emplace_back(c0.StorageOid());
            scan_types.push_back(c0.GetType());
        }
        auto &tx = DuckTransaction::Get(ctx, dt.catalog);
        TableScanState st;
        dt.GetStorage().InitializeScan(ctx, tx, st, scan_cols, nullptr);
        DataChunk chunk;
        chunk.Initialize(ctx, scan_types);
        vector<UnifiedVectorFormat> fmts(req_nc);
        for (;;) {
            if (ctx.interrupted) throw InterruptException();
            chunk.Reset();
            dt.GetStorage().Scan(tx, chunk, st);
            const idx_t n = chunk.size();
            if (n == 0u) break;
            for (size_t c = 0; c < req_nc; ++c) chunk.data[c].ToUnifiedFormat(n, fmts[c]);
            for (idx_t r = 0; r < n; ++r) {
                for (size_t c = 0; c < req_nc; ++c) {
                    const auto j = fmts[c].sel->get_index(r);
                    const bool nu = !fmts[c].validity.RowIsValid(j);
                    rn[c] = nu ? 1u : 0u;
                    rv[c] = nu ? 0LL : ReadUnifiedFixedHost(fmts[c], scan_types[c].id(), j);
                }
                ingest_row(rv.data(), rn.data());
            }
        }
    }

    SubtreeMaterializedResult res;
    if (spec.is_topn_count) {
        std::vector<TenzzaFixedCountRow> all_rows;
        all_rows.reserve(groups.size());
        for (const auto &kv : groups) {
            TenzzaFixedCountRow row = {kv.first.k0, kv.second.rows, (kv.first.null_mask & 1u) ? 1 : 0, 0};
            all_rows.push_back(row);
        }
        res.is_topn_result = true;
        SliceTopNCountRows(all_rows, spec.topn_offset, spec.topn_limit, res.topn_rows);
        res.num_rows = res.topn_rows.size();
        MaterializeResultIntoCollection(ctx, spec, res, out_collection);
        return;
    }
    const size_t G = (nk == 0u) ? 1u : groups.size();
    if (G == 0u) return;
    res.num_rows = G; res.col_stride = G;
    if (nk > 0u) { res.keys_buf.reset(new int64_t[nk * G]); res.key_nulls_buf.reset(new uint8_t[nk * G]); }
    if (na > 0u) {
        res.agg_lo_buf.reset(new uint64_t[na * G]); res.agg_hi_buf.reset(new int64_t[na * G]);
        res.agg_cnt_buf.reset(new int64_t[na * G]);
    }
    if (nk == 0u) {
        if (na > 0u) StoreAccIntoResult(spec, agg_dist_idx, ungrouped, res, 0u, 1u);
    } else {
        size_t g = 0u;
        for (const auto &kv : groups) {
            res.keys_buf[g] = kv.first.k0; res.key_nulls_buf[g] = (kv.first.null_mask & 1u) ? 1u : 0u;
            if (nk == 2u) { res.keys_buf[G + g] = kv.first.k1; res.key_nulls_buf[G + g] = (kv.first.null_mask & 2u) ? 1u : 0u; }
            if (na > 0u) StoreAccIntoResult(spec, agg_dist_idx, kv.second, res, g, G);
            ++g;
        }
    }
    MaterializeResultIntoCollection(ctx, spec, res, out_collection);
}

} // namespace subtree_multi_agg_detail
} // namespace tenzza
} // namespace duckdb
