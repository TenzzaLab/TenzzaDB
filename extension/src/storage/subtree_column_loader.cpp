// SPDX-License-Identifier: Apache-2.0
// Thread-safe resident GPU fixed-width column loader (TENZZA_COL_FIXED_COMP +
// TENZZA_COL_FIXED) for leaf multi-aggregate & Top-N subtrees.
// Schema-agnostic, strict -std=c++11; ZERO executor/ or planner/ includes (SC-12).
#include "storage/subtree_column_loader.hpp"

#include "tenzza_optimizer_hook.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/gpu_upload_lock.hpp"
#include "storage/storage_workers.hpp"
#include "storage/table_cache_invalidation.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#ifdef TENZZA_PACKED_VARCHAR_130
#include "storage/duckdb_segment_reader.hpp"
#endif

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

template <class SrcT, class DstT>
void CopyFixedChunkTyped(const UnifiedVectorFormat &f, idx_t n, idx_t abs_row,
                         bool all_valid, uint8_t *raw_data, std::vector<uint8_t> &valid) {
    const SrcT *src = UnifiedVectorFormat::GetData<SrcT>(f);
    DstT *dst = reinterpret_cast<DstT *>(raw_data) + abs_row;
    if (std::is_same<SrcT, DstT>::value && all_valid && !f.sel->IsSet()) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(DstT));
        return;
    }
    for (idx_t i = 0; i < n; ++i) {
        const auto j = f.sel->get_index(i);
        const bool ok = all_valid || f.validity.RowIsValid(j);
        dst[i] = ok ? static_cast<DstT>(src[j]) : DstT(0);
        if (!ok) {
            valid[abs_row + i] = 0u;
        }
    }
}

} // namespace

namespace subtree_multi_agg_detail {

bool IsReadOnlyCheckpointedTableForSubtree(ClientContext &ctx, DuckTableEntry &dt) {
    if (dt.deleted || !dt.GetStorage().IsRoot()) {
        return false;
    }
    return IsTableCleanForGpuResidentCache(ctx, dt);
}

// Matches TenzzaGpuTableHash bit-for-bit so whole-query and subtree operators share VRAM columns.
uint64_t ComputeSubtreeGpuTableHash(DuckTableEntry &dt) {
    return ComputeVersionedGpuTableHash(dt);
}

bool EnsureSubtreeColumnsLoaded(ClientContext &ctx, DuckTableEntry &dt,
                                const vector<SubtreeMultiAggColRef> &cols,
                                const TenzzaColumnStoreAPI *store) {
    if (cols.empty()) {
        return true;
    }
    if (!store || !IsReadOnlyCheckpointedTableForSubtree(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = TenzzaGetTableTotalRows(ctx, dt);
    if (!total_rows || total_rows > (1ULL << 30)) {
        return false;
    }

    const uint64_t th = ComputeSubtreeGpuTableHash(dt);

    // Lock-free fast path: check if all required columns are already resident in VRAM.
    vector<SubtreeMultiAggColRef> missing;
    std::vector<uint32_t> missing_cidxs;
    std::unordered_set<uint32_t> seen_oids;
    missing.reserve(cols.size());
    missing_cidxs.reserve(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        const SubtreeMultiAggColRef &c = cols[i];
        if (!seen_oids.insert(c.storage_oid).second) {
            continue;
        }
        if (SignedUploadWidthBytes(c.logical_type.id()) == 0) {
            return false;
        }
        const TenzzaColKey key = {th, total_rows, c.storage_oid, 0u};
        const int32_t cur = store->has_col(key);
        if (IsResidentFixedLayout(cur)) {
            tenzza::SetStorageColLayout(cur);
            continue;
        }
        missing.push_back(c);
        missing_cidxs.push_back(c.storage_oid);
    }
    if (missing.empty()) {
        return true;
    }

    // Global lock ordering: upload_stripes[ascending] -> PinnedRingPool -> Scratch().mu -> Store().mu
    tenzza::ScopedGpuUploadStripes stripe_lock(th, missing_cidxs);

    vector<SubtreeMultiAggColRef> to_load;
    to_load.reserve(missing.size());
    for (size_t i = 0; i < missing.size(); ++i) {
        const SubtreeMultiAggColRef &c = missing[i];
        const TenzzaColKey key = {th, total_rows, c.storage_oid, 0u};
        const int32_t cur = store->has_col(key);
        if (IsResidentFixedLayout(cur)) {
            tenzza::SetStorageColLayout(cur);
            continue;
        }
        to_load.push_back(c);
    }
    if (to_load.empty()) {
        return true;
    }

    vector<SubtreeMultiAggColRef> fallback_cols;
    std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt);
    if (tz) {
        if (!store->upload_tzdb_fixed_col || tz->total_rows() != total_rows) {
            return false;
        }
        const uint32_t num_rgs = tz->rg_count();
        if (num_rgs == 0u) {
            return false;
        }
        const size_t nload = to_load.size();
        std::atomic<size_t> next_col(0u);
        std::atomic<bool> failed(false);
        const storage_workers::Team team(storage_workers::ForRows(ctx, total_rows), nload);
        tenzza::TenzzaStorageStatsState *parent_stats = tenzza::CurrentStorageStatsState();
        auto tz_worker_fn = [&](size_t) {
            tenzza::ScopedStorageStatsContext worker_stats_guard(parent_stats);
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) return;
                const size_t idx = next_col.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= nload) return;
                try {
                    const SubtreeMultiAggColRef &col = to_load[idx];
                    const uint32_t cidx = col.storage_oid;
                    if (cidx >= tz->num_cols()) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    const TzdbColSchema &sc = tz->col_schema(cidx);
                    if (sc.logical_type == TZDB_TYPE_VARCHAR || sc.type_width == 0u ||
                        sc.type_width > 8u) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    std::vector<TzdbFixedDecodeChunkDesc> descs(num_rgs);
                    bool any_null = false;
                    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
                        tz->FillGpuFixedChunkDesc(cidx, rg, descs[rg], false);
                        if (descs[rg].validity_mode != TZDB_VAL_ALL_VALID) any_null = true;
                    }
                    const TenzzaColKey key = {th, total_rows, cidx, 0u};
                    int up_rc = -1;
                    if (store->upload_tzdb_fixed_stream) {
                        struct SubWaveCtx {
                            const TzdbTableHandle *tz;
                            uint32_t cidx;
                        } wctx{tz.get(), cidx};
                        auto cb = [](void *pctx, uint32_t rb, uint32_t re, uint8_t *dst_p,
                                     size_t cap, TzdbFixedDecodeChunkDesc *wdescs,
                                     size_t *out_written) -> int {
                            auto *wc = static_cast<SubWaveCtx *>(pctx);
                            std::vector<uint64_t> offs;
                            std::vector<uint8_t> codecs;
                            std::vector<uint32_t> cbytes;
                            std::string lerr;
                            size_t wr = 0u;
                            if (!wc->tz->ReadColumnWaveIntoPinned(wc->cidx, rb, re, dst_p, cap,
                                                                  offs, codecs, cbytes, wr, lerr)) {
                                return -1;
                            }
                            const uint32_t wn = re - rb;
                            for (uint32_t k = 0u; k < wn; ++k) {
                                wdescs[k].src_offset = offs[k];
                                wdescs[k].outer_codec = codecs[k];
                                wdescs[k].compressed_bytes = cbytes[k];
                            }
                            if (out_written) *out_written = wr;
                            return 0;
                        };
                        up_rc = store->upload_tzdb_fixed_stream(
                            key, descs.data(), num_rgs, total_rows, any_null ? 1 : 0,
                            static_cast<int32_t>(sc.logical_type), cb, &wctx);
                    } else {
                        std::vector<uint8_t> raw_buf;
                        std::vector<uint64_t> chunk_offs;
                        std::vector<uint8_t> chunk_codecs;
                        std::vector<uint32_t> chunk_cbytes;
                        std::string err;
                        if (!tz->ReadColumnChunksForGpu(cidx, nullptr, 0u, raw_buf, chunk_offs,
                                                        chunk_codecs, chunk_cbytes, err) ||
                            chunk_offs.size() != static_cast<size_t>(num_rgs)) {
                            failed.store(true, std::memory_order_release);
                            return;
                        }
                        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
                            descs[rg].src_offset = chunk_offs[rg];
                            descs[rg].outer_codec = chunk_codecs[rg];
                            descs[rg].compressed_bytes = chunk_cbytes[rg];
                        }
                        up_rc = store->upload_tzdb_fixed_col(
                            key, descs.data(), num_rgs,
                            raw_buf.empty() ? nullptr : raw_buf.data(), raw_buf.size(), total_rows,
                            any_null ? 1 : 0, static_cast<int32_t>(sc.logical_type));
                    }
                    if (up_rc != 0) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    tenzza::SetStorageBackend("tzdb");
                    tenzza::SetStorageIoTransport(tenzza::IoTransportKindToName(tz->transport_kind()));
                    tenzza::SetStorageColLayout(TENZZA_COL_FIXED_COMP);
                    tenzza::AddStorageCompressedSegsLoaded(static_cast<int64_t>(num_rgs));
                } catch (...) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        };
        return storage_workers::Run(team, failed, tz_worker_fn);
    }
#ifdef TENZZA_PACKED_VARCHAR_130
    if (store->upload_fixed_comp && tenzza::IsReadOnlyCheckpointedTableForSegments(ctx, dt)) {
        const size_t nload = to_load.size();
        std::vector<uint8_t> comp_ok(nload, 0u);
        const storage_workers::Team team(storage_workers::ForRows(ctx, total_rows), nload);
        std::atomic<size_t> next_col(0u);
        tenzza::TenzzaStorageStatsState *parent_stats = tenzza::CurrentStorageStatsState();
        auto comp_worker_fn = [&](size_t) {
            tenzza::ScopedStorageStatsContext worker_stats_guard(parent_stats);
            for (;;) {
                const size_t idx = next_col.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= nload) {
                    return;
                }
                try {
                    const SubtreeMultiAggColRef &col = to_load[idx];
                    tenzza::FixedCompSegmentBatch batch;
                    if (tenzza::ReadPersistentFixedColumnSegments(
                            ctx, dt, StorageIndex(col.storage_oid), col.logical_type, batch) &&
                        !batch.segs.empty() && batch.total_rows == total_rows) {
                        const TenzzaColKey key = {th, total_rows, col.storage_oid, 0u};
                        if (store->upload_fixed_comp(
                                key, batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                                total_rows, static_cast<int32_t>(batch.src_width),
                                static_cast<int32_t>(batch.is_signed),
                                batch.has_null ? 1 : 0) == 0) {
                            tenzza::SetStorageColLayout(TENZZA_COL_FIXED_COMP);
                            tenzza::AddStorageCompressedSegsLoaded(
                                static_cast<int64_t>(batch.segs.size()));
                            comp_ok[idx] = 1u;
                        }
                    }
                } catch (...) {
                    comp_ok[idx] = 0u;
                }
            }
        };
        std::atomic<bool> launch_failed(false);
        if (!storage_workers::Run(team, launch_failed, comp_worker_fn)) return false;
        for (size_t idx = 0; idx < nload; ++idx) {
            if (!comp_ok[idx]) {
                tenzza::AddStorageRgScanFallback(1);
                fallback_cols.push_back(to_load[idx]);
            }
        }
    } else {
        tenzza::AddStorageRgScanFallback(static_cast<int64_t>(to_load.size()));
        fallback_cols = to_load;
    }
#else
    tenzza::AddStorageRgScanFallback(static_cast<int64_t>(to_load.size()));
    fallback_cols = to_load;
#endif

    if (fallback_cols.empty()) {
        return true;
    }

    const size_t nc = fallback_cols.size();
    vector<StorageIndex> scan_sis;
    vector<LogicalType> scan_types;
    vector<int32_t> dst_widths(nc, 0);
    // Uninitialized raw buffers let scan threads fault pages in parallel without single-thread memset.
    vector<std::unique_ptr<uint8_t[]>> raw_bufs(nc);
    vector<std::vector<uint8_t>> valid_bufs(nc);
    vector<std::unique_ptr<std::atomic<bool>>> has_nulls(nc);
    vector<std::unique_ptr<std::mutex>> valid_mus(nc);

    scan_sis.reserve(nc);
    scan_types.reserve(nc);
    for (size_t c = 0; c < nc; ++c) {
        dst_widths[c] = SignedUploadWidthBytes(fallback_cols[c].logical_type.id());
        if (dst_widths[c] == 0) {
            return false;
        }
        scan_sis.emplace_back(fallback_cols[c].storage_oid);
        scan_types.push_back(fallback_cols[c].logical_type);
        raw_bufs[c].reset(
            new uint8_t[static_cast<size_t>(total_rows) * static_cast<size_t>(dst_widths[c])]);
        has_nulls[c].reset(new std::atomic<bool>(false));
        valid_mus[c].reset(new std::mutex());
    }

    std::atomic<bool> failed(false);
    ParallelTableScanState parallel;
    dt.GetStorage().InitializeParallelScan(ctx, parallel);
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);

    auto worker_fn = [&]() {
        try {
            TableScanState st;
            st.Initialize(scan_sis, ctx, nullptr);
            DataChunk chunk;
            chunk.Initialize(ctx, scan_types);
            while (!failed.load(std::memory_order_relaxed)) {
                if (!dt.GetStorage().NextParallelScan(ctx, parallel, st)) {
                    break;
                }
                auto &ts = st.table_state;
                RowGroup *rg = ts.row_group;
                if (!rg || rg->GetCommittedRowCount() != rg->count) {
                    failed.store(true);
                    return;
                }
                idx_t abs_row = rg->start + ts.vector_index * STANDARD_VECTOR_SIZE;
                for (;;) {
                    chunk.Reset();
                    rg->Scan(tx, ts, chunk);
                    const idx_t n = chunk.size();
                    if (!n) {
                        break;
                    }
                    if (abs_row + n > total_rows) {
                        failed.store(true);
                        return;
                    }
                    for (size_t c = 0; c < nc; ++c) {
                        UnifiedVectorFormat f;
                        chunk.data[c].ToUnifiedFormat(n, f);
                        const bool all_valid = f.validity.AllValid();
                        if (!all_valid) {
                            std::lock_guard<std::mutex> lk(*valid_mus[c]);
                            if (valid_bufs[c].empty()) {
                                valid_bufs[c].assign(static_cast<size_t>(total_rows), 1u);
                            }
                            has_nulls[c]->store(true, std::memory_order_release);
                        }
                        uint8_t *dst = raw_bufs[c].get();
                        auto &vbuf = valid_bufs[c];
                        switch (scan_types[c].id()) {
                        case LogicalTypeId::TINYINT:
                            CopyFixedChunkTyped<int8_t, int8_t>(f, n, abs_row, all_valid, dst,
                                                                vbuf);
                            break;
                        case LogicalTypeId::UTINYINT:
                            CopyFixedChunkTyped<uint8_t, int16_t>(f, n, abs_row, all_valid, dst,
                                                                  vbuf);
                            break;
                        case LogicalTypeId::SMALLINT:
                            CopyFixedChunkTyped<int16_t, int16_t>(f, n, abs_row, all_valid, dst,
                                                                  vbuf);
                            break;
                        case LogicalTypeId::USMALLINT:
                            CopyFixedChunkTyped<uint16_t, int32_t>(f, n, abs_row, all_valid, dst,
                                                                   vbuf);
                            break;
                        case LogicalTypeId::INTEGER:
                        case LogicalTypeId::DATE:
                            CopyFixedChunkTyped<int32_t, int32_t>(f, n, abs_row, all_valid, dst,
                                                                  vbuf);
                            break;
                        case LogicalTypeId::UINTEGER:
                            CopyFixedChunkTyped<uint32_t, int64_t>(f, n, abs_row, all_valid, dst,
                                                                   vbuf);
                            break;
                        case LogicalTypeId::BIGINT:
                        case LogicalTypeId::TIMESTAMP:
                        case LogicalTypeId::TIMESTAMP_TZ:
                            CopyFixedChunkTyped<int64_t, int64_t>(f, n, abs_row, all_valid, dst,
                                                                  vbuf);
                            break;
                        default:
                            failed.store(true);
                            return;
                        }
                    }
                    abs_row += n;
                }
            }
        } catch (...) {
            failed.store(true);
        }
    };

    const size_t nw = storage_workers::ForRows(ctx, total_rows);
    if (!storage_workers::Run(nw, failed, [&](size_t) { worker_fn(); })) {
        return false;
    }

    for (size_t c = 0; c < nc; ++c) {
        const TenzzaColKey key = {th, total_rows, fallback_cols[c].storage_oid, 0u};
        const bool hn = has_nulls[c]->load(std::memory_order_acquire);
        if (store->upload_fixed(key, raw_bufs[c].get(), dst_widths[c],
                                hn ? valid_bufs[c].data() : nullptr,
                                total_rows, hn ? 1 : 0) != 0) {
            return false;
        }
        tenzza::SetStorageColLayout(TENZZA_COL_FIXED);
    }
    return true;
}

} // namespace subtree_multi_agg_detail
} // namespace tenzza
} // namespace duckdb
