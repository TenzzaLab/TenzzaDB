// SPDX-License-Identifier: Apache-2.0
// Parallel DuckDB -> GPU Resident Column Store loader (VARCHAR dict, flat, native-comp, sparse RG).
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"

#include "duckdb/common/bitpacking.hpp"
#include "duckdb/function/compression_function.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/table/column_segment_tree.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

namespace {

struct TzdbVarcharStreamWaveCtx {
    const TzdbTableHandle *tz;
    uint32_t cidx;
    PreReadTzdbWaveCache *pre;
};

static int TzdbVarcharWaveReadCallback(void *ctx, uint32_t rg_begin, uint32_t rg_end,
                                       uint8_t *dst_pinned_4k, size_t dst_cap,
                                       TzdbVarcharDecodeChunkDesc *wave_descs,
                                       size_t *out_bytes_written) {
    auto *wctx = static_cast<TzdbVarcharStreamWaveCtx *>(ctx);
    std::vector<uint64_t> offs;
    std::vector<uint8_t> codecs;
    std::vector<uint32_t> cbytes;
    std::string err;
    size_t written = 0u;
    if (!ServeTzdbWaveFromPreReadOrDisk(*wctx->tz, wctx->cidx, wctx->pre, rg_begin, rg_end,
                                        dst_pinned_4k, dst_cap, offs, codecs, cbytes, written,
                                        err)) {
        return -1;
    }
    const uint32_t wn = rg_end - rg_begin;
    for (uint32_t k = 0u; k < wn; ++k) {
        wave_descs[k].src_offset = offs[k];
        wave_descs[k].outer_codec = codecs[k];
        wave_descs[k].compressed_bytes = cbytes[k];
    }
    if (out_bytes_written) *out_bytes_written = written;
    return 0;
}

static bool UploadTzdbVarcharColumnUnlocked(const TzdbTableHandle &tz,
                                            const tqex_gpu_store::ColKey &key, uint32_t cidx,
                                            uint64_t total_rows,
                                            const tqex_gpu_store::GpuColumnStoreAPI *store) {
    return UploadTzdbVarcharColumnWithPreReadUnlocked(tz, key, cidx, total_rows, nullptr, store,
                                                      false);
}

static const size_t kColdTzdbVarcharPreReadMemBudgetBytes = 192ULL << 20;

} // namespace

bool UploadTzdbVarcharColumnWithPreReadUnlocked(const TzdbTableHandle &tz,
                                                const tqex_gpu_store::ColKey &key, uint32_t cidx,
                                                uint64_t total_rows, PreReadTzdbWaveCache *pre,
                                                const tqex_gpu_store::GpuColumnStoreAPI *store,
                                                bool allow_fallback) {
    if (!store || (!store->upload_tzdb_varchar_stream && !store->upload_tzdb_varchar_col) ||
        cidx >= tz.num_cols()) {
        return false;
    }
    const int32_t recheck = store->has_col(key);
    if (recheck == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
        if (pre) pre->Clear();
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(recheck);
        return true;
    }
    if (allow_fallback && (recheck == tqex_gpu_store::COL_VARCHAR_DICT ||
                           recheck == tqex_gpu_store::COL_VARCHAR_FLAT ||
                           recheck == tqex_gpu_store::COL_VARCHAR_COMP)) {
        if (pre) pre->Clear();
        tqex::SetStorageColLayout(recheck);
        return true;
    }
    const uint32_t num_rgs = tz.rg_count();
    if (num_rgs == 0u || tz.total_rows() != total_rows) {
        return false;
    }
    const TzdbColSchema &sc = tz.col_schema(cidx);
    if (sc.logical_type != TZDB_TYPE_VARCHAR) {
        return false;
    }
    std::vector<TzdbVarcharDecodeChunkDesc> descs(num_rgs);
    bool any_null = false;
    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        tz.FillGpuVarcharChunkDesc(cidx, rg, descs[rg]);
        if (descs[rg].validity_mode != TZDB_VAL_ALL_VALID) {
            any_null = true;
        }
    }
    int rc = -1;
    if (store->upload_tzdb_varchar_stream) {
        TzdbVarcharStreamWaveCtx wctx{&tz, cidx, pre};
        rc = store->upload_tzdb_varchar_stream(key, descs.data(), num_rgs, total_rows,
                                               any_null ? 1 : 0, TzdbVarcharWaveReadCallback,
                                               &wctx);
    } else {
        std::vector<uint8_t> raw_buf;
        std::vector<uint64_t> chunk_offs;
        std::vector<uint8_t> chunk_codecs;
        std::vector<uint32_t> chunk_cbytes;
        std::string err;
        if (!tz.ReadColumnChunksForGpu(cidx, nullptr, 0u, raw_buf, chunk_offs, chunk_codecs,
                                       chunk_cbytes, err) ||
            chunk_offs.size() != static_cast<size_t>(num_rgs)) {
            return false;
        }
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            descs[rg].src_offset = chunk_offs[rg];
            descs[rg].outer_codec = chunk_codecs[rg];
            descs[rg].compressed_bytes = chunk_cbytes[rg];
        }
        rc = store->upload_tzdb_varchar_col(
            key, descs.data(), num_rgs, raw_buf.empty() ? nullptr : raw_buf.data(), raw_buf.size(),
            total_rows, any_null ? 1 : 0);
    }
    if (pre) pre->Clear();
    if (rc != 0) {
        return false;
    }
    tqex::SetStorageBackend("tzdb");
    tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
    tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
    tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(num_rgs));
    return true;
}

bool EnsureGpuTzdbVarcharNativeCompColumn(const TzdbTableHandle &tz, uint64_t table_hash,
                                          uint32_t cidx,
                                          const tqex_gpu_store::GpuColumnStoreAPI *store);

bool EnsureGpuTzdbVarcharNativeCompColumnLazyStore(const TzdbTableHandle &tz, uint64_t table_hash,
                                                   uint32_t cidx) {
    const uint64_t total_rows = tz.total_rows();
    if (!TqexGpuStoreEnabled() || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        cidx >= tz.num_cols()) {
        return false;
    }
    if (NativeAggregateBackend::IsFastScanReadyNow()) {
        const auto *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
        return EnsureGpuTzdbVarcharNativeCompColumn(tz, table_hash, cidx, store);
    }
    if (!NativeAggregateBackend::HasFastGpuDeviceNode()) {
        return false;
    }
    if (tz.rg_count() == 0u || tz.col_schema(cidx).logical_type != TZDB_TYPE_VARCHAR) {
        return false;
    }

    // Strictly in-query bounded streaming overlap: pre-read prefix waves while GPU initializes,
    // stopping the instant GPU init completes, then feed into upload_tzdb_varchar_stream!
    NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
    PreReadTzdbWaveCache pre;
    PreReadTzdbColumnWavesWhileGpuInit(tz, cidx, total_rows,
                                       kColdTzdbVarcharPreReadMemBudgetBytes, pre);

    const auto *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store) {
        return false;
    }
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    return UploadTzdbVarcharColumnWithPreReadUnlocked(tz, key, cidx, total_rows, &pre, store,
                                                      false);
}

bool PrefetchTzdbVarcharColumnAndWaitGpu(const TzdbTableHandle &tz, uint64_t table_hash,
                                         uint32_t cidx,
                                         const tqex_gpu_store::GpuColumnStoreAPI **out_store) {
    if (out_store) {
        *out_store = nullptr;
    }
    const bool ok = EnsureGpuTzdbVarcharNativeCompColumnLazyStore(tz, table_hash, cidx);
    if (ok && out_store) {
        *out_store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    }
    return ok;
}

bool EnsureGpuTzdbVarcharNativeCompColumn(const TzdbTableHandle &tz, uint64_t table_hash,
                                          uint32_t cidx,
                                          const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store) {
        return EnsureGpuTzdbVarcharNativeCompColumnLazyStore(tz, table_hash, cidx);
    }
    const uint64_t total_rows = tz.total_rows();
    if (!TqexGpuStoreEnabled() || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        cidx >= tz.num_cols()) {
        return false;
    }
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    const int32_t recheck = store->has_col(key);
    if (recheck == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(recheck);
        return true;
    }
    return UploadTzdbVarcharColumnUnlocked(tz, key, cidx, total_rows, store);
}

bool EnsureGpuTzdbVarcharColumn(const TzdbTableHandle &tz, uint64_t table_hash, uint32_t cidx,
                                const tqex_gpu_store::GpuColumnStoreAPI *store) {
    const uint64_t total_rows = tz.total_rows();
    if (!store || !TqexGpuStoreEnabled() || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        cidx >= tz.num_cols()) {
        return false;
    }
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP || cur == tqex_gpu_store::COL_VARCHAR_DICT ||
        cur == tqex_gpu_store::COL_VARCHAR_FLAT || cur == tqex_gpu_store::COL_VARCHAR_COMP) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    const int32_t recheck = store->has_col(key);
    if (recheck == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
        recheck == tqex_gpu_store::COL_VARCHAR_DICT ||
        recheck == tqex_gpu_store::COL_VARCHAR_FLAT ||
        recheck == tqex_gpu_store::COL_VARCHAR_COMP) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(recheck);
        return true;
    }
    return UploadTzdbVarcharColumnUnlocked(tz, key, cidx, total_rows, store);
}

bool EnsureGpuVarcharColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt, uint64_t th,
                                           uint64_t total_rows, StorageIndex col_idx,
                                           unsigned workers,
                                           const tqex_gpu_store::GpuColumnStoreAPI *store) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur_layout = store->has_col(key);
    if (cur_layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
        cur_layout == tqex_gpu_store::COL_VARCHAR_DICT ||
        cur_layout == tqex_gpu_store::COL_VARCHAR_FLAT ||
        cur_layout == tqex_gpu_store::COL_VARCHAR_COMP) {
        tqex::SetStorageColLayout(cur_layout);
        return true;
    }

    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
        return UploadTzdbVarcharColumnUnlocked(*tz, key, cidx, total_rows, store);
    }

    const unsigned nw = std::max(1u, std::min(workers, 8u));

    // Try streaming GPU Global Dictionary (COL_VARCHAR_DICT) FIRST!
    // Interns strings directly on GPU in lock-free spin-free hash table; zero host CPU FSST decode,
    // zero giant host materialization buffers, and enables O(1) dictionary-coded resident GPU kernels.
    if (store->dict_builder_create && store->dict_builder_push_dict_seg &&
        store->dict_builder_push_fsst_seg && store->dict_builder_push_flat_rows &&
        store->dict_builder_mark_nulls && store->dict_builder_finish &&
        store->dict_builder_destroy) {
        void *builder = store->dict_builder_create(key, total_rows);
        if (builder) {
            ParallelTableScanState d_parallel;
            dt.GetStorage().InitializeParallelScan(ctx, d_parallel);
            auto &d_tx = DuckTransaction::Get(ctx, dt.catalog);
            const idx_t d_col_primary = col_idx.GetPrimaryIndex();
            std::atomic<bool> d_failed(false);

            auto dict_worker_fn = [&](unsigned) {
                try {
                    TableScanState st;
                    st.Initialize({col_idx}, ctx, nullptr);
                    DataChunk fb_chunk;
                    fb_chunk.Initialize(ctx, {LogicalType::VARCHAR});

                    std::vector<uint32_t> seg_codes;
                    std::vector<uint8_t> seg_dict_bytes;
                    std::vector<uint32_t> seg_dict_ends;
                    std::vector<uint32_t> fsst_lens;
                    std::vector<uint32_t> fsst_coffs;
                    std::vector<uint32_t> fsst_clens;
                    std::vector<uint32_t> fsst_rids;
                    std::vector<uint32_t> null_rids;

                    static const uint32_t kFbMaxRows = 65536u;
                    static const uint32_t kFbMaxBytes = 8u << 20;
                    std::vector<uint8_t> fb_bytes;
                    std::vector<uint32_t> fb_ends;
                    std::vector<uint32_t> fb_rids;
                    std::vector<uint32_t> fb_null_rids;
                    fb_ends.reserve(static_cast<size_t>(kFbMaxRows) + 1u);
                    fb_rids.reserve(static_cast<size_t>(kFbMaxRows));
                    fb_ends.push_back(0u);
                    uint64_t fb_empty = 0;

                    auto flush_fb = [&]() -> bool {
                        if (!fb_rids.empty()) {
                            if (store->dict_builder_push_flat_rows(
                                    builder,
                                    fb_bytes.empty() ? nullptr : fb_bytes.data(),
                                    static_cast<uint32_t>(fb_bytes.size()),
                                    fb_ends.data(), fb_rids.data(),
                                    static_cast<uint32_t>(fb_rids.size())) != 0) {
                                return false;
                            }
                            fb_bytes.clear();
                            fb_ends.clear();
                            fb_ends.push_back(0u);
                            fb_rids.clear();
                        }
                        if (!fb_null_rids.empty() || fb_empty > 0) {
                            if (store->dict_builder_mark_nulls(
                                    builder,
                                    fb_null_rids.empty() ? nullptr : fb_null_rids.data(),
                                    static_cast<uint32_t>(fb_null_rids.size()),
                                    fb_empty) != 0) {
                                return false;
                            }
                            fb_null_rids.clear();
                            fb_empty = 0;
                        }
                        return true;
                    };

                    while (!d_failed.load(std::memory_order_relaxed)) {
                        if (!dt.GetStorage().NextParallelScan(ctx, d_parallel, st)) break;
                        auto &ts = st.table_state;
                        RowGroup *rg = ts.row_group;
                        if (!rg || rg->GetCommittedRowCount() != rg->count) {
                            d_failed.store(true);
                            return;
                        }

                        auto &cs = ts.column_scans[0];
                        bool fast_rg = (cs.current != nullptr);
                        if (fast_rg) {
                            for (auto *s = cs.current; s; s = cs.segment_tree->GetNextSegment(s)) {
                                const auto ct = s->GetCompressionFunction().type;
                                if (!s->block || s->segment_type != ColumnSegmentType::PERSISTENT ||
                                    (ct != CompressionType::COMPRESSION_DICTIONARY &&
                                     ct != CompressionType::COMPRESSION_FSST)) {
                                    fast_rg = false;
                                    break;
                                }
                            }
                        }
                        PackedValidityReader vreader;
                        if (fast_rg && !vreader.Init(rg, d_col_primary, cs)) {
                            fast_rg = false;
                        }

                        if (!fast_rg) {
                            idx_t abs_r = rg->start;
                            for (;;) {
                                fb_chunk.Reset();
                                rg->Scan(d_tx, ts, fb_chunk);
                                const idx_t n = fb_chunk.size();
                                if (!n) break;
                                UnifiedVectorFormat f;
                                fb_chunk.data[0].ToUnifiedFormat(n, f);
                                const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                                const bool all_valid = f.validity.AllValid();
                                for (idx_t i = 0; i < n; ++i, ++abs_r) {
                                    const auto j = f.sel->get_index(i);
                                    if (!all_valid && !f.validity.RowIsValid(j)) {
                                        fb_null_rids.push_back(static_cast<uint32_t>(abs_r));
                                        continue;
                                    }
                                    const auto &sv = strs[j];
                                    const uint32_t len = static_cast<uint32_t>(sv.GetSize());
                                    if (len == 0u) {
                                        ++fb_empty;
                                        continue;
                                    }
                                    if (len > kFbMaxBytes) {
                                        if (!flush_fb()) {
                                            d_failed.store(true);
                                            return;
                                        }
                                        uint32_t one_ends[2] = {0u, len};
                                        uint32_t one_rid = static_cast<uint32_t>(abs_r);
                                        if (store->dict_builder_push_flat_rows(
                                                builder,
                                                reinterpret_cast<const uint8_t *>(sv.GetData()),
                                                len, one_ends, &one_rid, 1u) != 0) {
                                            d_failed.store(true);
                                            return;
                                        }
                                        continue;
                                    }
                                    if (fb_rids.size() >= kFbMaxRows ||
                                        fb_bytes.size() + len > kFbMaxBytes) {
                                        if (!flush_fb()) {
                                            d_failed.store(true);
                                            return;
                                        }
                                    }
                                    const uint8_t *p = reinterpret_cast<const uint8_t *>(sv.GetData());
                                    fb_bytes.insert(fb_bytes.end(), p, p + len);
                                    fb_ends.push_back(static_cast<uint32_t>(fb_bytes.size()));
                                    fb_rids.push_back(static_cast<uint32_t>(abs_r));
                                }
                            }
                            if (!flush_fb()) {
                                d_failed.store(true);
                                return;
                            }
                            continue;
                        }

                        // Fast persistent segment streaming path
                        for (auto *seg = cs.current; seg; seg = cs.segment_tree->GetNextSegment(seg)) {
                            if (d_failed.load(std::memory_order_relaxed)) return;
                            const auto ct = seg->GetCompressionFunction().type;
                            if (ct == CompressionType::COMPRESSION_DICTIONARY) {
                                PackedDictBlockView dv;
                                if (!dv.Pin(seg)) {
                                    d_failed.store(true);
                                    return;
                                }
                                const uint32_t seg_count = static_cast<uint32_t>(dv.seg_count);
                                const uint32_t seg_start = static_cast<uint32_t>(seg->start);
                                if (seg_count == 0u) continue;
                                if (dv.width == 0u) {
                                    // All code 0 => all NULL
                                    null_rids.resize(static_cast<size_t>(seg_count));
                                    for (uint32_t i = 0u; i < seg_count; ++i) {
                                        null_rids[i] = seg_start + i;
                                    }
                                    if (store->dict_builder_mark_nulls(
                                            builder, null_rids.data(), seg_count, 0ULL) != 0) {
                                        d_failed.store(true);
                                        return;
                                    }
                                    continue;
                                }
                                const idx_t aligned =
                                    BitpackingPrimitives::RoundUpToAlgorithmGroupSize(dv.seg_count);
                                if (seg_codes.size() < static_cast<size_t>(aligned)) {
                                    seg_codes.resize(static_cast<size_t>(aligned));
                                }
                                BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                    data_ptr_cast(seg_codes.data()),
                                    const_cast<data_ptr_t>(dv.packed_codes),
                                    aligned, dv.width);

                                seg_dict_ends.resize(static_cast<size_t>(dv.entries) + 1u);
                                seg_dict_bytes.clear();
                                if (seg_dict_bytes.capacity() < static_cast<size_t>(dv.dict_size)) {
                                    seg_dict_bytes.reserve(static_cast<size_t>(dv.dict_size));
                                }
                                seg_dict_ends[0] = 0u;
                                seg_dict_ends[1] = 0u; // entry 0 = NULL
                                for (uint32_t e = 1u; e < dv.entries; ++e) {
                                    if (e == dv.empty_code) {
                                        seg_dict_ends[e + 1u] = static_cast<uint32_t>(seg_dict_bytes.size());
                                        continue;
                                    }
                                    uint32_t slen = 0u;
                                    const uint8_t *sp = dv.StringPtr(e, slen);
                                    if (slen > 0u && sp) {
                                        seg_dict_bytes.insert(seg_dict_bytes.end(), sp, sp + slen);
                                    }
                                    seg_dict_ends[e + 1u] = static_cast<uint32_t>(seg_dict_bytes.size());
                                }
                                if (store->dict_builder_push_dict_seg(
                                        builder,
                                        seg_dict_bytes.empty() ? nullptr : seg_dict_bytes.data(),
                                        static_cast<uint32_t>(seg_dict_bytes.size()),
                                        seg_dict_ends.data(), dv.entries,
                                        seg_codes.data(), seg_start, seg_count,
                                        dv.empty_code) != 0) {
                                    d_failed.store(true);
                                    return;
                                }
                            } else {
                                // COMPRESSION_FSST segment: zero CPU decode, zero CPU string byte copy!
                                PackedFsstBlockView fv;
                                if (!fv.Pin(seg)) {
                                    d_failed.store(true);
                                    return;
                                }
                                const idx_t cnt = fv.seg_count;
                                const idx_t aligned =
                                    BitpackingPrimitives::RoundUpToAlgorithmGroupSize(cnt);
                                if (fsst_lens.size() < static_cast<size_t>(aligned)) {
                                    fsst_lens.resize(static_cast<size_t>(aligned));
                                }
                                if (fv.width == 0u) {
                                    std::memset(fsst_lens.data(), 0,
                                                static_cast<size_t>(cnt) * sizeof(uint32_t));
                                } else {
                                    BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                        data_ptr_cast(fsst_lens.data()),
                                        const_cast<data_ptr_t>(fv.packed_lens), aligned, fv.width);
                                }

                                null_rids.clear();
                                uint64_t seg_empty = 0;

                                if (!fv.has_symtable) {
                                    for (idx_t i = 0; i < cnt; ++i) {
                                        const idx_t abs_r = seg->start + i;
                                        if (!vreader.IsValid(abs_r)) {
                                            null_rids.push_back(static_cast<uint32_t>(abs_r));
                                        } else {
                                            ++seg_empty;
                                        }
                                    }
                                    if (!null_rids.empty() || seg_empty > 0) {
                                        if (store->dict_builder_mark_nulls(
                                                builder,
                                                null_rids.empty() ? nullptr : null_rids.data(),
                                                static_cast<uint32_t>(null_rids.size()),
                                                seg_empty) != 0) {
                                            d_failed.store(true);
                                            return;
                                        }
                                    }
                                    continue;
                                }

                                uint32_t seg_ne = 0;
                                uint32_t total_cbytes = 0;
                                for (idx_t i = 0; i < cnt; ++i) {
                                    if (fsst_lens[i] > 0u) {
                                        ++seg_ne;
                                        total_cbytes += fsst_lens[i];
                                    }
                                }
                                if (total_cbytes > fv.dict_size) {
                                    d_failed.store(true);
                                    return;
                                }

                                fsst_coffs.clear();
                                fsst_clens.clear();
                                fsst_rids.clear();
                                if (seg_ne > 0u) {
                                    if (fsst_coffs.capacity() < static_cast<size_t>(seg_ne)) {
                                        fsst_coffs.reserve(static_cast<size_t>(seg_ne));
                                        fsst_clens.reserve(static_cast<size_t>(seg_ne));
                                        fsst_rids.reserve(static_cast<size_t>(seg_ne));
                                    }
                                }

                                uint32_t run_end = 0;
                                for (idx_t i = 0; i < cnt; ++i) {
                                    const uint32_t clen = fsst_lens[i];
                                    const idx_t abs_r = seg->start + i;
                                    if (clen == 0u) {
                                        if (!vreader.IsValid(abs_r)) {
                                            null_rids.push_back(static_cast<uint32_t>(abs_r));
                                        } else {
                                            ++seg_empty;
                                        }
                                        continue;
                                    }
                                    run_end += clen;
                                    if (run_end > total_cbytes) {
                                        d_failed.store(true);
                                        return;
                                    }
                                    if (!vreader.all_valid_fast && !vreader.IsValid(abs_r)) {
                                        null_rids.push_back(static_cast<uint32_t>(abs_r));
                                        continue;
                                    }
                                    fsst_coffs.push_back(total_cbytes - run_end);
                                    fsst_clens.push_back(clen);
                                    fsst_rids.push_back(static_cast<uint32_t>(abs_r));
                                }

                                if (!fsst_rids.empty()) {
                                    const uint8_t *seg_cbytes = fv.base + fv.dict_end - total_cbytes;
                                    if (store->dict_builder_push_fsst_seg(
                                            builder, seg_cbytes, total_cbytes,
                                            fsst_coffs.data(), fsst_clens.data(),
                                            fsst_rids.data(),
                                            static_cast<uint32_t>(fsst_rids.size()),
                                            fv.sym_table, fv.sym_len) != 0) {
                                        d_failed.store(true);
                                        return;
                                    }
                                }
                                if (!null_rids.empty() || seg_empty > 0) {
                                    if (store->dict_builder_mark_nulls(
                                            builder,
                                            null_rids.empty() ? nullptr : null_rids.data(),
                                            static_cast<uint32_t>(null_rids.size()),
                                            seg_empty) != 0) {
                                        d_failed.store(true);
                                        return;
                                    }
                                }
                            }
                        }
                    }
                    if (!d_failed.load(std::memory_order_relaxed)) {
                        if (!flush_fb()) {
                            d_failed.store(true);
                        }
                    }
                } catch (...) {
                    d_failed.store(true);
                }
            };

            vector<std::thread> d_threads;
            for (unsigned w = 1; w < nw; ++w) d_threads.emplace_back(dict_worker_fn, w);
            dict_worker_fn(0);
            for (auto &t : d_threads) t.join();

            int finish_rc = 1;
            if (!d_failed.load()) {
                finish_rc = store->dict_builder_finish(builder);
            }
            store->dict_builder_destroy(builder);
            if (finish_rc == 0) {
                tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_DICT);
                return true;
            }
        }
    }

    // Fallback when global dictionary overflows (>3.9 GiB unique bytes or >33M uniques):
    // build COL_VARCHAR_FLAT or COL_VARCHAR_COMP.
    struct WorkerBuf {
        std::vector<uint8_t> dict_bytes;
        std::vector<uint32_t> dict_lens;
        std::vector<uint32_t> dict_weights;
        std::vector<uint32_t> dict_first_row; // only used if flat layout chosen

        std::vector<uint8_t> fsst_cbytes;
        std::vector<uint32_t> fsst_coffs;
        std::vector<uint32_t> fsst_clens;
        std::vector<uint32_t> fsst_row_ids;
        std::vector<uint32_t> fsst_row_seg;
        std::vector<uint64_t> fsst_sym_table;
        std::vector<uint8_t> fsst_sym_len;
        std::vector<uint32_t> fsst_blk_seg;
        std::vector<uint32_t> fsst_blk_rstart;
        std::vector<uint32_t> fsst_blk_rend;

        // Track row ranges owned by this worker for O(1) parallel rebasing of row_ref
        std::vector<std::pair<uint32_t, uint32_t>> row_ranges;
        uint64_t empty_rows = 0;
        uint64_t null_rows = 0;
        uint64_t raw_nonempty_bytes = 0;
        uint64_t nonempty_rows = 0;
        bool has_len_overflow = false;
    };
    std::vector<WorkerBuf> wbufs(nw);
    std::vector<uint16_t> row_len(size_t(total_rows), 0u);
    std::vector<uint32_t> row_ref(size_t(total_rows), 0xFFFFFFFFu);

    ParallelTableScanState parallel;
    dt.GetStorage().InitializeParallelScan(ctx, parallel);
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);
    const idx_t col_primary = col_idx.GetPrimaryIndex();
    std::atomic<bool> failed{false};

    auto worker_fn = [&](unsigned w) {
        try {
            auto &wb = wbufs[w];
            TableScanState st;
            st.Initialize({col_idx}, ctx, nullptr);
            DataChunk fb_chunk;
            fb_chunk.Initialize(ctx, {LogicalType::VARCHAR});
            std::vector<uint32_t> unpack_buf(STANDARD_VECTOR_SIZE + 64u);
            std::vector<uint32_t> fsst_lens;
            std::vector<uint32_t> dict_counts;
            std::vector<uint32_t> dict_map;

            while (!failed.load(std::memory_order_relaxed)) {
                if (!dt.GetStorage().NextParallelScan(ctx, parallel, st)) break;
                auto &ts = st.table_state;
                RowGroup *rg = ts.row_group;
                if (!rg || rg->GetCommittedRowCount() != rg->count) {
                    failed.store(true);
                    return;
                }
                const uint32_t rg_start = static_cast<uint32_t>(rg->start);
                const uint32_t rg_end = static_cast<uint32_t>(rg->start + rg->count);
                wb.row_ranges.emplace_back(rg_start, rg_end);

                auto &cs = ts.column_scans[0];
                bool fast_rg = (cs.current != nullptr);
                if (fast_rg) {
                    for (auto *s = cs.current; s; s = cs.segment_tree->GetNextSegment(s)) {
                        const auto ct = s->GetCompressionFunction().type;
                        if (!s->block || s->segment_type != ColumnSegmentType::PERSISTENT ||
                            (ct != CompressionType::COMPRESSION_DICTIONARY &&
                             ct != CompressionType::COMPRESSION_FSST)) {
                            fast_rg = false;
                            break;
                        }
                    }
                }
                PackedValidityReader vreader;
                if (fast_rg && !vreader.Init(rg, col_primary, cs)) {
                    fast_rg = false;
                }

                if (!fast_rg) {
                    idx_t abs_r = rg->start;
                    for (;;) {
                        fb_chunk.Reset();
                        rg->Scan(tx, ts, fb_chunk);
                        const idx_t n = fb_chunk.size();
                        if (!n) break;
                        UnifiedVectorFormat f;
                        fb_chunk.data[0].ToUnifiedFormat(n, f);
                        const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                        const bool all_valid = f.validity.AllValid();
                        for (idx_t i = 0; i < n; ++i, ++abs_r) {
                            const auto j = f.sel->get_index(i);
                            if (!all_valid && !f.validity.RowIsValid(j)) {
                                row_len[abs_r] = 0xFFFFu;
                                row_ref[abs_r] = 0xFFFFFFFFu;
                                wb.null_rows++;
                                continue;
                            }
                            const auto &sv = strs[j];
                            const uint32_t len = static_cast<uint32_t>(sv.GetSize());
                            if (len == 0u) {
                                row_len[abs_r] = 0u;
                                row_ref[abs_r] = 0xFFFFFFFFu;
                                wb.empty_rows++;
                                continue;
                            }
                            const uint32_t did = static_cast<uint32_t>(wb.dict_lens.size());
                            const uint8_t *p = reinterpret_cast<const uint8_t *>(sv.GetData());
                            wb.dict_bytes.insert(wb.dict_bytes.end(), p, p + len);
                            wb.dict_lens.push_back(len);
                            wb.dict_weights.push_back(1u);
                            wb.dict_first_row.push_back(static_cast<uint32_t>(abs_r));
                            row_len[abs_r] = (len >= 65534u) ? 0xFFFEu : static_cast<uint16_t>(len);
                            if (len >= 65534u) wb.has_len_overflow = true;
                            row_ref[abs_r] = did;
                            wb.raw_nonempty_bytes += len;
                            wb.nonempty_rows++;
                        }
                    }
                    continue;
                }

                // Fast persistent segment path
                for (auto *seg = cs.current; seg; seg = cs.segment_tree->GetNextSegment(seg)) {
                    if (failed.load(std::memory_order_relaxed)) return;
                    const auto ct = seg->GetCompressionFunction().type;
                    if (ct == CompressionType::COMPRESSION_DICTIONARY) {
                        PackedDictBlockView dv;
                        if (!dv.Pin(seg)) {
                            failed.store(true);
                            return;
                        }
                        dict_counts.assign(dv.entries, 0u);
                        dict_map.assign(dv.entries, 0xFFFFFFFFu);

                        // Pass 1: unpack codes, count multiplicities, record row_len & temp code
                        if (dv.width == 0u) {
                            // All code 0 => all NULL
                            for (idx_t i = 0; i < dv.seg_count; ++i) {
                                row_len[seg->start + i] = 0xFFFFu;
                                row_ref[seg->start + i] = 0xFFFFFFFFu;
                            }
                            wb.null_rows += dv.seg_count;
                            continue;
                        }
                        for (idx_t br = 0; br < dv.seg_count; br += STANDARD_VECTOR_SIZE) {
                            const idx_t n = std::min<idx_t>(STANDARD_VECTOR_SIZE, dv.seg_count - br);
                            const idx_t read = BitpackingPrimitives::RoundUpToAlgorithmGroupSize(n);
                            BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                data_ptr_cast(unpack_buf.data()),
                                const_cast<data_ptr_t>(dv.packed_codes + (br * dv.width) / 8u),
                                read, dv.width);
                            for (idx_t i = 0; i < n; ++i) {
                                const uint32_t code = unpack_buf[i];
                                if (code >= dv.entries) {
                                    failed.store(true);
                                    return;
                                }
                                dict_counts[code]++;
                                const idx_t abs_r = seg->start + br + i;
                                if (code == 0u) {
                                    row_len[abs_r] = 0xFFFFu;
                                    row_ref[abs_r] = 0xFFFFFFFFu;
                                } else if (code == dv.empty_code) {
                                    row_len[abs_r] = 0u;
                                    row_ref[abs_r] = 0xFFFFFFFFu;
                                } else {
                                    const uint32_t slen = dv.idx_buf[code] - dv.idx_buf[code - 1u];
                                    row_len[abs_r] = (slen >= 65534u) ? 0xFFFEu : static_cast<uint16_t>(slen);
                                    if (slen >= 65534u) wb.has_len_overflow = true;
                                    if (dict_map[code] == 0xFFFFFFFFu) {
                                        const uint32_t did = static_cast<uint32_t>(wb.dict_lens.size());
                                        dict_map[code] = did;
                                        uint32_t ltmp = 0;
                                        const uint8_t *sp = dv.StringPtr(code, ltmp);
                                        wb.dict_bytes.insert(wb.dict_bytes.end(), sp, sp + ltmp);
                                        wb.dict_lens.push_back(ltmp);
                                        wb.dict_weights.push_back(0u);
                                        wb.dict_first_row.push_back(static_cast<uint32_t>(abs_r));
                                    }
                                    row_ref[abs_r] = dict_map[code];
                                }
                            }
                        }
                        wb.null_rows += dict_counts[0];
                        if (dv.empty_code != UINT32_MAX) wb.empty_rows += dict_counts[dv.empty_code];
                        for (uint32_t code = 1u; code < dv.entries; ++code) {
                            const uint32_t cnt = dict_counts[code];
                            if (!cnt || code == dv.empty_code) continue;
                            const uint32_t did = dict_map[code];
                            wb.dict_weights[did] = cnt;
                            wb.raw_nonempty_bytes += uint64_t(cnt) * wb.dict_lens[did];
                            wb.nonempty_rows += cnt;
                        }
                    } else {
                        // COMPRESSION_FSST segment
                        PackedFsstBlockView fv;
                        if (!fv.Pin(seg)) {
                            failed.store(true);
                            return;
                        }
                        const idx_t cnt = fv.seg_count;
                        const idx_t aligned = BitpackingPrimitives::RoundUpToAlgorithmGroupSize(cnt);
                        if (fsst_lens.size() < aligned) fsst_lens.resize(aligned);
                        if (fv.width == 0u) {
                            std::memset(fsst_lens.data(), 0, cnt * sizeof(uint32_t));
                        } else {
                            BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                data_ptr_cast(fsst_lens.data()),
                                const_cast<data_ptr_t>(fv.packed_lens), aligned, fv.width);
                        }
                        if (!fv.has_symtable) {
                            for (idx_t i = 0; i < cnt; ++i) {
                                const idx_t abs_r = seg->start + i;
                                if (!vreader.IsValid(abs_r)) {
                                    row_len[abs_r] = 0xFFFFu;
                                    wb.null_rows++;
                                } else {
                                    row_len[abs_r] = 0u;
                                    wb.empty_rows++;
                                }
                                row_ref[abs_r] = 0xFFFFFFFFu;
                            }
                            continue;
                        }

                        // Count non-empty FSST rows in this segment first
                        uint32_t seg_ne = 0;
                        uint32_t total_cbytes = 0;
                        for (idx_t i = 0; i < cnt; ++i) {
                            if (fsst_lens[i] > 0u) {
                                ++seg_ne;
                                total_cbytes += fsst_lens[i];
                            }
                        }
                        if (seg_ne == 0u) {
                            for (idx_t i = 0; i < cnt; ++i) {
                                const idx_t abs_r = seg->start + i;
                                if (!vreader.IsValid(abs_r)) {
                                    row_len[abs_r] = 0xFFFFu;
                                    wb.null_rows++;
                                } else {
                                    row_len[abs_r] = 0u;
                                    wb.empty_rows++;
                                }
                                row_ref[abs_r] = 0xFFFFFFFFu;
                            }
                            continue;
                        }

                        const uint32_t seg_id = static_cast<uint32_t>(wb.fsst_sym_table.size() / 256u);
                        wb.fsst_sym_table.insert(wb.fsst_sym_table.end(), fv.sym_table, fv.sym_table + 256);
                        wb.fsst_sym_len.insert(wb.fsst_sym_len.end(), fv.sym_len, fv.sym_len + 256);

                        const uint32_t seg_row_base = static_cast<uint32_t>(wb.fsst_coffs.size());
                        const uint32_t cbyte_base = static_cast<uint32_t>(wb.fsst_cbytes.size());
                        uint32_t run_end = 0;
                        for (idx_t i = 0; i < cnt; ++i) {
                            const uint32_t clen = fsst_lens[i];
                            const idx_t abs_r = seg->start + i;
                            if (clen == 0u) {
                                if (!vreader.IsValid(abs_r)) {
                                    row_len[abs_r] = 0xFFFFu;
                                    wb.null_rows++;
                                } else {
                                    row_len[abs_r] = 0u;
                                    wb.empty_rows++;
                                }
                                row_ref[abs_r] = 0xFFFFFFFFu;
                                continue;
                            }
                            run_end += clen;
                            if (run_end > fv.dict_size) {
                                failed.store(true);
                                return;
                            }
                            const uint8_t *cp = fv.base + fv.dict_end - run_end;
                            const uint32_t dlen = TqexHostFsstMeasureLen(cp, clen, fv.sym_len);
                            row_len[abs_r] = (dlen >= 65534u) ? 0xFFFEu : static_cast<uint16_t>(dlen);
                            if (dlen >= 65534u) wb.has_len_overflow = true;

                            const uint32_t fidx = static_cast<uint32_t>(wb.fsst_coffs.size());
                            const uint32_t coff = static_cast<uint32_t>(wb.fsst_cbytes.size());
                            wb.fsst_cbytes.insert(wb.fsst_cbytes.end(), cp, cp + clen);
                            wb.fsst_coffs.push_back(coff);
                            wb.fsst_clens.push_back(clen);
                            wb.fsst_row_ids.push_back(static_cast<uint32_t>(abs_r));
                            wb.fsst_row_seg.push_back(seg_id);
                            row_ref[abs_r] = 0x80000000u | fidx;
                            wb.raw_nonempty_bytes += dlen;
                            wb.nonempty_rows++;
                        }
                        const uint32_t seg_row_end = static_cast<uint32_t>(wb.fsst_coffs.size());
                        for (uint32_t r = seg_row_base; r < seg_row_end; r += 256u) {
                            wb.fsst_blk_seg.push_back(seg_id);
                            wb.fsst_blk_rstart.push_back(r);
                            wb.fsst_blk_rend.push_back(std::min<uint32_t>(r + 256u, seg_row_end));
                        }
                        (void)cbyte_base;
                    }
                }
            }
        } catch (...) {
            failed.store(true);
        }
    };

    vector<std::thread> threads;
    for (unsigned w = 1; w < nw; ++w) threads.emplace_back(worker_fn, w);
    worker_fn(0);
    for (auto &t : threads) t.join();
    if (failed.load()) return false;

    uint64_t tot_raw = 0, tot_ne = 0, tot_empty = 0, tot_null = 0;
    bool any_overflow = false;
    for (unsigned w = 0; w < nw; ++w) {
        tot_raw += wbufs[w].raw_nonempty_bytes;
        tot_ne += wbufs[w].nonempty_rows;
        tot_empty += wbufs[w].empty_rows;
        tot_null += wbufs[w].null_rows;
        any_overflow = any_overflow || wbufs[w].has_len_overflow;
    }

    // Automatic general-purpose layout selection:
    //   <= 1.2 GiB total raw string bytes => STR_LAYOUT_FLAT (zero-copy direct VRAM access!)
    //   >  1.2 GiB total raw string bytes => STR_LAYOUT_COMPRESSED (Weighted Dict + GPU FSST!)
    constexpr uint64_t kFlatRawThreshold = 1200ULL << 20;
    if (tot_raw <= kFlatRawThreshold && tot_ne <= (1ULL << 30)) {
        // Compute per-worker flat prefix offsets
        std::vector<uint64_t> w_byte_off(nw + 1, 0), w_ne_off(nw + 1, 0);
        for (unsigned w = 0; w < nw; ++w) {
            w_byte_off[w + 1] = w_byte_off[w] + wbufs[w].raw_nonempty_bytes;
            w_ne_off[w + 1] = w_ne_off[w] + wbufs[w].nonempty_rows;
        }
        std::vector<uint8_t> flat_bytes(static_cast<size_t>(tot_raw));
        std::vector<uint32_t> flat_ends(static_cast<size_t>(tot_ne) + 1u, 0u);
        std::vector<uint32_t> flat_row_ids(static_cast<size_t>(tot_ne), 0u);

        auto build_flat = [&](unsigned w) {
            const auto &wb = wbufs[w];
            // Build local dict byte offsets
            std::vector<uint64_t> d_offs(wb.dict_lens.size() + 1u, 0u);
            for (size_t i = 0; i < wb.dict_lens.size(); ++i) d_offs[i + 1] = d_offs[i] + wb.dict_lens[i];

            uint64_t bpos = w_byte_off[w];
            uint64_t rpos = w_ne_off[w];
            for (const auto &rng : wb.row_ranges) {
                for (uint32_t r = rng.first; r < rng.second; ++r) {
                    const uint32_t ref = row_ref[r];
                    if (ref == 0xFFFFFFFFu) continue;
                    flat_ends[rpos] = static_cast<uint32_t>(bpos);
                    flat_row_ids[rpos] = r;
                    if ((ref & 0x80000000u) == 0u) {
                        const uint32_t len = wb.dict_lens[ref];
                        if (len) std::memcpy(flat_bytes.data() + bpos, wb.dict_bytes.data() + d_offs[ref], len);
                        bpos += len;
                    } else {
                        const uint32_t fi = ref & 0x7FFFFFFFu;
                        const uint32_t seg = wb.fsst_row_seg[fi];
                        const uint32_t dlen = TqexHostFsstDecode(
                            wb.fsst_cbytes.data() + wb.fsst_coffs[fi], wb.fsst_clens[fi],
                            wb.fsst_sym_table.data() + seg * 256u,
                            wb.fsst_sym_len.data() + seg * 256u,
                            flat_bytes.data() + bpos);
                        bpos += dlen;
                    }
                    ++rpos;
                }
            }
        };
        threads.clear();
        for (unsigned w = 1; w < nw; ++w) threads.emplace_back(build_flat, w);
        build_flat(0);
        for (auto &t : threads) t.join();
        flat_ends[tot_ne] = static_cast<uint32_t>(tot_raw);

        if (store->upload_varchar_flat(key, flat_bytes.data(), tot_raw, flat_ends.data(),
                                       flat_row_ids.data(), static_cast<uint32_t>(tot_ne),
                                       row_len.data(), total_rows, tot_empty, tot_null) != 0) {
            return false;
        }
        tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_FLAT);
        return true;
    }

    // Compressed Dict + Raw FSST layout for wide VARCHAR columns!
    std::vector<uint64_t> db_off(nw + 1, 0), de_off(nw + 1, 0);
    std::vector<uint64_t> fcb_off(nw + 1, 0), fr_off(nw + 1, 0), fseg_off(nw + 1, 0), fblk_off(nw + 1, 0);
    for (unsigned w = 0; w < nw; ++w) {
        const auto &wb = wbufs[w];
        db_off[w + 1] = db_off[w] + wb.dict_bytes.size();
        de_off[w + 1] = de_off[w] + wb.dict_lens.size();
        fcb_off[w + 1] = fcb_off[w] + wb.fsst_cbytes.size();
        fr_off[w + 1] = fr_off[w] + wb.fsst_coffs.size();
        fseg_off[w + 1] = fseg_off[w] + wb.fsst_sym_table.size() / 256u;
        fblk_off[w + 1] = fblk_off[w] + wb.fsst_blk_seg.size();
    }
    if (db_off[nw] >= (1ULL << 32) || fcb_off[nw] >= (1ULL << 32)) return false;

    std::vector<uint8_t> g_dict_bytes(static_cast<size_t>(db_off[nw]));
    std::vector<uint32_t> g_dict_ends(static_cast<size_t>(de_off[nw]) + 1u, 0u);
    std::vector<uint32_t> g_dict_weights(static_cast<size_t>(de_off[nw]), 0u);

    std::vector<uint8_t> g_fsst_cbytes(static_cast<size_t>(fcb_off[nw]));
    std::vector<uint32_t> g_fsst_coffs(static_cast<size_t>(fr_off[nw]));
    std::vector<uint32_t> g_fsst_clens(static_cast<size_t>(fr_off[nw]));
    std::vector<uint32_t> g_fsst_row_ids(static_cast<size_t>(fr_off[nw]));
    std::vector<uint32_t> g_fsst_row_seg(static_cast<size_t>(fr_off[nw]));
    std::vector<uint64_t> g_fsst_sym_table(static_cast<size_t>(fseg_off[nw]) * 256u);
    std::vector<uint8_t> g_fsst_sym_len(static_cast<size_t>(fseg_off[nw]) * 256u);
    std::vector<uint32_t> g_fsst_blk_seg(static_cast<size_t>(fblk_off[nw]));
    std::vector<uint32_t> g_fsst_blk_rstart(static_cast<size_t>(fblk_off[nw]));
    std::vector<uint32_t> g_fsst_blk_rend(static_cast<size_t>(fblk_off[nw]));

    auto merge_comp = [&](unsigned w) {
        const auto &wb = wbufs[w];
        if (!wb.dict_bytes.empty()) {
            std::memcpy(g_dict_bytes.data() + db_off[w], wb.dict_bytes.data(), wb.dict_bytes.size());
        }
        uint32_t cur_db = static_cast<uint32_t>(db_off[w]);
        for (size_t i = 0; i < wb.dict_lens.size(); ++i) {
            g_dict_ends[de_off[w] + i] = cur_db;
            g_dict_weights[de_off[w] + i] = wb.dict_weights[i];
            cur_db += wb.dict_lens[i];
        }
        if (!wb.fsst_cbytes.empty()) {
            std::memcpy(g_fsst_cbytes.data() + fcb_off[w], wb.fsst_cbytes.data(), wb.fsst_cbytes.size());
        }
        const uint32_t cb_add = static_cast<uint32_t>(fcb_off[w]);
        const uint32_t seg_add = static_cast<uint32_t>(fseg_off[w]);
        const uint32_t fr_add = static_cast<uint32_t>(fr_off[w]);
        for (size_t i = 0; i < wb.fsst_coffs.size(); ++i) {
            g_fsst_coffs[fr_add + i] = wb.fsst_coffs[i] + cb_add;
            g_fsst_clens[fr_add + i] = wb.fsst_clens[i];
            g_fsst_row_ids[fr_add + i] = wb.fsst_row_ids[i];
            g_fsst_row_seg[fr_add + i] = wb.fsst_row_seg[i] + seg_add;
        }
        if (!wb.fsst_sym_table.empty()) {
            std::memcpy(g_fsst_sym_table.data() + seg_add * 256u, wb.fsst_sym_table.data(),
                        wb.fsst_sym_table.size() * sizeof(uint64_t));
            std::memcpy(g_fsst_sym_len.data() + seg_add * 256u, wb.fsst_sym_len.data(),
                        wb.fsst_sym_len.size());
        }
        const uint32_t blk_add = static_cast<uint32_t>(fblk_off[w]);
        for (size_t i = 0; i < wb.fsst_blk_seg.size(); ++i) {
            g_fsst_blk_seg[blk_add + i] = wb.fsst_blk_seg[i] + seg_add;
            g_fsst_blk_rstart[blk_add + i] = wb.fsst_blk_rstart[i] + fr_add;
            g_fsst_blk_rend[blk_add + i] = wb.fsst_blk_rend[i] + fr_add;
        }
        // Rebase row_ref for all row groups owned by this worker
        const uint32_t de_add = static_cast<uint32_t>(de_off[w]);
        if (de_add > 0 || fr_add > 0) {
            for (const auto &rng : wb.row_ranges) {
                for (uint32_t r = rng.first; r < rng.second; ++r) {
                    const uint32_t ref = row_ref[r];
                    if (ref == 0xFFFFFFFFu) continue;
                    if ((ref & 0x80000000u) == 0u) row_ref[r] = ref + de_add;
                    else row_ref[r] = 0x80000000u | ((ref & 0x7FFFFFFFu) + fr_add);
                }
            }
        }
    };

    threads.clear();
    for (unsigned w = 1; w < nw; ++w) threads.emplace_back(merge_comp, w);
    merge_comp(0);
    for (auto &t : threads) t.join();
    g_dict_ends[de_off[nw]] = static_cast<uint32_t>(db_off[nw]);

    tqex_gpu_store::VarcharCompUpload up{};
    up.dict_bytes = g_dict_bytes.data();
    up.dict_nbytes = db_off[nw];
    up.dict_ends = g_dict_ends.data();
    up.dict_weights = g_dict_weights.data();
    up.num_dict_entries = static_cast<uint32_t>(de_off[nw]);
    up.fsst_cbytes = g_fsst_cbytes.data();
    up.fsst_cbytes_len = fcb_off[nw];
    up.fsst_coffs = g_fsst_coffs.data();
    up.fsst_clens = g_fsst_clens.data();
    up.fsst_row_ids = g_fsst_row_ids.data();
    up.fsst_row_seg = g_fsst_row_seg.data();
    up.fsst_sym_table = g_fsst_sym_table.data();
    up.fsst_sym_len = g_fsst_sym_len.data();
    up.fsst_blk_seg = g_fsst_blk_seg.data();
    up.fsst_blk_rstart = g_fsst_blk_rstart.data();
    up.fsst_blk_rend = g_fsst_blk_rend.data();
    up.num_fsst_rows = static_cast<uint32_t>(fr_off[nw]);
    up.num_fsst_segs = static_cast<uint32_t>(fseg_off[nw]);
    up.num_fsst_blocks = static_cast<uint32_t>(fblk_off[nw]);
    up.row_len = row_len.data();
    up.row_ref = row_ref.data();
    up.has_len_overflow = any_overflow ? 1 : 0;
    up.total_rows = total_rows;
    up.empty_rows = tot_empty;
    up.null_rows = tot_null;

    if (store->upload_varchar_comp(key, &up) != 0) {
        return false;
    }
    tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_COMP);
    return true;
}

bool EnsureGpuVarcharColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                   unsigned workers,
                                   const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) return false;
    const uint64_t total_rows = TqexGetTableTotalRows(ctx, dt);
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    const uint64_t th = TqexGpuTableHash(dt);
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur_layout = store->has_col(key);
    if (cur_layout == tqex_gpu_store::COL_VARCHAR_DICT ||
        cur_layout == tqex_gpu_store::COL_VARCHAR_FLAT ||
        cur_layout == tqex_gpu_store::COL_VARCHAR_COMP) {
        tqex::SetStorageColLayout(cur_layout);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(th, cidx);
    return EnsureGpuVarcharColumnUnlocked(ctx, dt, th, total_rows, col_idx, workers, store);
}

bool EnsureGpuVarcharNativeCompColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt,
                                                     uint64_t table_hash, uint64_t total_rows,
                                                     StorageIndex col_idx,
                                                     const tqex_gpu_store::GpuColumnStoreAPI *store,
                                                     bool allow_fallback, unsigned fallback_workers,
                                                     size_t read_threads) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur_locked = store->has_col(key);
    if (cur_locked == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
        tqex::SetStorageColLayout(cur_locked);
        return true;
    }
    if (allow_fallback && (cur_locked == tqex_gpu_store::COL_VARCHAR_DICT ||
                           cur_locked == tqex_gpu_store::COL_VARCHAR_FLAT ||
                           cur_locked == tqex_gpu_store::COL_VARCHAR_COMP)) {
        tqex::SetStorageColLayout(cur_locked);
        return true;
    }

    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
        return UploadTzdbVarcharColumnUnlocked(*tz, key, cidx, total_rows, store);
    }

    if (store->upload_varchar_native_comp) {
        tqex::VarcharNativeSegmentBatch batch;
        if (tqex::ReadPersistentVarcharColumnSegmentsParallel(ctx, dt, col_idx, batch, true,
                                                              read_threads) &&
            !batch.segs.empty() && batch.total_rows == total_rows) {
            if (store->upload_varchar_native_comp(
                    key, batch.segs.data(), static_cast<uint32_t>(batch.segs.size()), total_rows,
                    batch.has_null ? 1 : 0) == 0) {
                tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
                const uint64_t comp_segs = (batch.segs.size() >= batch.fallback_segments)
                                               ? (batch.segs.size() - batch.fallback_segments)
                                               : 0ULL;
                if (comp_segs > 0ULL) {
                    tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(comp_segs));
                }
                if (batch.fallback_segments > 0ULL) {
                    tqex::AddStorageRgScanFallback(static_cast<int64_t>(batch.fallback_segments));
                }
                return true;
            }
        }
    }

    tqex::AddStorageRgScanFallback(1);
    if (!allow_fallback) {
        return false;
    }
    return EnsureGpuVarcharColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx,
                                          fallback_workers, store);
}

bool EnsureGpuVarcharNativeCompColumn(ClientContext &ctx, DuckTableEntry &dt,
                                             uint64_t table_hash, uint64_t total_rows,
                                             StorageIndex col_idx,
                                             const tqex_gpu_store::GpuColumnStoreAPI *store,
                                             bool allow_fallback) {
    if (!TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    if (!store) {
        if (!NativeAggregateBackend::IsFastScanReadyNow()) {
            if (!NativeAggregateBackend::HasFastGpuDeviceNode()) {
                return false;
            }
            if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
                if (tz->total_rows() == total_rows) {
                    return EnsureGpuTzdbVarcharNativeCompColumnLazyStore(*tz, table_hash, cidx);
                }
            }
            NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
        }
        store = NativeAggregateBackend::FastGpuColumnStoreAPI();
        if (!store) {
            return false;
        }
    }
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
        tqex::SetStorageColLayout(cur);
        return true;
    }
    if (allow_fallback && (cur == tqex_gpu_store::COL_VARCHAR_DICT ||
                           cur == tqex_gpu_store::COL_VARCHAR_FLAT ||
                           cur == tqex_gpu_store::COL_VARCHAR_COMP)) {
        tqex::SetStorageColLayout(cur);
        return true;
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    const unsigned fb_workers = TqexGpuStoreWorkers(ctx, total_rows);
    return EnsureGpuVarcharNativeCompColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx, store,
                                                    allow_fallback, fb_workers, 20u);
}

bool EnsureGpuVarcharNativeCompColumn(ClientContext &ctx, DuckTableEntry &dt,
                                             StorageIndex col_idx,
                                             const tqex_gpu_store::GpuColumnStoreAPI *store,
                                             bool allow_fallback) {
    if (!TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = TqexGetTableTotalRows(ctx, dt);
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuVarcharNativeCompColumn(ctx, dt, TqexGpuTableHash(dt), total_rows, col_idx,
                                            store, allow_fallback);
}

size_t GpuVarcharConcurrentMemCap(ClientContext &ctx, DuckTableEntry &dt,
                                         uint64_t total_rows, size_t max_cols) {
    size_t cap = std::min<size_t>(4u, max_cols);
    if (tqex::CanUseDirectReadOnlyFileView(dt) || tqex::FindTzdbForDuckTable(ctx, dt)) {
        // DirectReadOnlyFileView maps persistent blocks read-only via POSIX mmap with 0 bytes
        // pinned in DuckDB BufferManager, so up to 4 concurrent column loaders are safe.
        return cap;
    }
    if (total_rows >= 20000000ULL) {
        const idx_t max_mem = BufferManager::GetBufferManager(ctx).GetMaxMemory();
        if (max_mem > 0) {
            const size_t mem_cap =
                std::max<size_t>(1u, static_cast<size_t>(max_mem / (5ULL << 30)));
            if (cap > mem_cap) {
                cap = mem_cap;
            }
        }
    }
    return cap;
}

bool EnsureGpuVarcharNativeCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                                              uint64_t table_hash, uint64_t total_rows,
                                              const std::vector<StorageIndex> &cols,
                                              const tqex_gpu_store::GpuColumnStoreAPI *store,
                                              bool allow_fallback) {
    if (cols.empty()) {
        return true;
    }
    if (!TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    if (!store) {
        if (!NativeAggregateBackend::IsFastScanReadyNow()) {
            if (!NativeAggregateBackend::HasFastGpuDeviceNode()) {
                return false;
            }
            if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
                if (tz->total_rows() == total_rows) {
                    std::vector<StorageIndex> uniq_cols;
                    std::vector<uint32_t> uniq_cidxs;
                    std::unordered_set<uint32_t> seen_u;
                    uniq_cols.reserve(cols.size());
                    uniq_cidxs.reserve(cols.size());
                    for (size_t i = 0; i < cols.size(); ++i) {
                        const uint32_t cidx = static_cast<uint32_t>(cols[i].GetPrimaryIndex());
                        if (seen_u.insert(cidx).second) {
                            uniq_cols.push_back(cols[i]);
                            uniq_cidxs.push_back(cidx);
                        }
                    }
                    if (uniq_cols.size() == 1u) {
                        return EnsureGpuTzdbVarcharNativeCompColumnLazyStore(*tz, table_hash,
                                                                             uniq_cidxs[0]);
                    }
                    NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
                    std::vector<PreReadTzdbWaveCache> pre_cols(uniq_cols.size());
                    uint64_t total_comp_bytes = 0ULL;
                    for (size_t i = 0; i < uniq_cidxs.size(); ++i) {
                        total_comp_bytes += tz->ColumnCompressedBytes(uniq_cidxs[i]);
                    }
                    // When loading multiple multi-hundred-MiB VARCHAR columns concurrently,
                    // parallel upload_tzdb_varchar_stream already saturates NVMe/PCIe/Zstd;
                    // skip unpinned pre-read slab copies to avoid extra host copy overhead.
                    if (total_comp_bytes <= (1536ULL << 20)) {
                        size_t pre_bytes = 0u;
                        for (size_t i = 0; i < uniq_cols.size(); ++i) {
                            if (NativeAggregateBackend::IsFastScanReadyNow() ||
                                pre_bytes >= kColdTzdbVarcharPreReadMemBudgetBytes) {
                                break;
                            }
                            PreReadTzdbColumnWavesWhileGpuInit(
                                *tz, uniq_cidxs[i], total_rows,
                                kColdTzdbVarcharPreReadMemBudgetBytes - pre_bytes, pre_cols[i]);
                            pre_bytes += pre_cols[i].total_bytes;
                        }
                    }
                    store = NativeAggregateBackend::FastGpuColumnStoreAPI();
                    if (!store) {
                        return false;
                    }
                    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, uniq_cidxs);
                    const size_t num_workers = std::min<size_t>(4u, uniq_cols.size());
                    std::atomic<size_t> next_idx(0u);
                    std::atomic<bool> failed(false);
                    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
                    auto cold_worker = [&]() {
                        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
                        try {
                            for (;;) {
                                if (failed.load(std::memory_order_relaxed)) {
                                    return;
                                }
                                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                                if (idx >= uniq_cols.size()) {
                                    return;
                                }
                                const uint32_t cidx = uniq_cidxs[idx];
                                const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
                                const bool ok = UploadTzdbVarcharColumnWithPreReadUnlocked(
                                    *tz, key, cidx, total_rows,
                                    pre_cols[idx].pre_end_rg > 0u ? &pre_cols[idx] : nullptr,
                                    store, allow_fallback);
                                if (!ok) {
                                    failed.store(true, std::memory_order_release);
                                    return;
                                }
                            }
                        } catch (...) {
                            failed.store(true, std::memory_order_release);
                        }
                    };
                    vector<std::thread> threads;
                    try {
                        for (size_t w = 1u; w < num_workers; ++w) {
                            threads.emplace_back(cold_worker);
                        }
                    } catch (...) {
                        failed.store(true, std::memory_order_release);
                        for (size_t w = 0u; w < threads.size(); ++w) {
                            if (threads[w].joinable()) {
                                threads[w].join();
                            }
                        }
                        return false;
                    }
                    cold_worker();
                    for (size_t w = 0u; w < threads.size(); ++w) {
                        if (threads[w].joinable()) {
                            threads[w].join();
                        }
                    }
                    return !failed.load(std::memory_order_acquire);
                }
            }
            NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
        }
        store = NativeAggregateBackend::FastGpuColumnStoreAPI();
        if (!store) {
            return false;
        }
    }

    std::vector<StorageIndex> missing;
    std::vector<uint32_t> missing_cidxs;
    std::unordered_set<uint32_t> seen;
    missing.reserve(cols.size());
    missing_cidxs.reserve(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(cols[i].GetPrimaryIndex());
        if (!seen.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        if (allow_fallback && (cur == tqex_gpu_store::COL_VARCHAR_DICT ||
                               cur == tqex_gpu_store::COL_VARCHAR_FLAT ||
                               cur == tqex_gpu_store::COL_VARCHAR_COMP)) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing.push_back(cols[i]);
        missing_cidxs.push_back(cidx);
    }
    if (missing.empty()) {
        return true;
    }
    if (missing.size() == 1u) {
        return EnsureGpuVarcharNativeCompColumn(ctx, dt, table_hash, total_rows, missing[0], store,
                                                allow_fallback);
    }

    // Acquire all required stripes once in ascending global order, then upload up to 4 string
    // columns concurrently (bounded by PinnedRingPool slots and BufferManager memory limit).
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, missing_cidxs);
    const size_t num_workers = GpuVarcharConcurrentMemCap(ctx, dt, total_rows, missing.size());
    const unsigned fb_workers = std::max<unsigned>(
        1u, TqexGpuStoreWorkers(ctx, total_rows) / static_cast<unsigned>(num_workers));
    const size_t read_threads =
        (num_workers <= 1u) ? 20u : std::max<size_t>(5u, (20u + num_workers - 1u) / num_workers);

    if (num_workers <= 1u) {
        for (size_t i = 0; i < missing.size(); ++i) {
            if (!EnsureGpuVarcharNativeCompColumnUnlocked(ctx, dt, table_hash, total_rows,
                                                          missing[i], store, allow_fallback,
                                                          fb_workers, 20u)) {
                return false;
            }
        }
        return true;
    }

    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&]() {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= missing.size()) {
                    return;
                }
                if (!EnsureGpuVarcharNativeCompColumnUnlocked(ctx, dt, table_hash, total_rows,
                                                              missing[idx], store, allow_fallback,
                                                              fb_workers, read_threads)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    vector<std::thread> threads;
    try {
        for (size_t w = 1u; w < num_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t w = 0u; w < threads.size(); ++w) {
            if (threads[w].joinable()) {
                threads[w].join();
            }
        }
        return false;
    }
    worker_fn();
    for (size_t w = 0u; w < threads.size(); ++w) {
        if (threads[w].joinable()) {
            threads[w].join();
        }
    }
    return !failed.load(std::memory_order_acquire);
}

bool EnsureGpuVarcharNativeCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                                              const std::vector<StorageIndex> &cols,
                                              const tqex_gpu_store::GpuColumnStoreAPI *store,
                                              bool allow_fallback) {
    if (cols.empty()) {
        return true;
    }
    if (!TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = TqexGetTableTotalRows(ctx, dt);
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuVarcharNativeCompColumns(ctx, dt, TqexGpuTableHash(dt), total_rows, cols, store,
                                             allow_fallback);
}

bool EnsureGpuSparseRgVarchar(ClientContext &ctx, RowGroupCollection &coll,
                                     uint64_t table_hash, uint64_t total_rows, StorageIndex col_idx,
                                     const std::vector<tqex::RowGroupInfo> &surviving,
                                     const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (surviving.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !store->has_sparse_rg ||
        !store->upload_sparse_rg_varchar || total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    bool any_missing = false;
    for (size_t i = 0; i < surviving.size(); ++i) {
        if (surviving[i].row_count == 0u) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, surviving[i].rg_idx) !=
            tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            any_missing = true;
            break;
        }
    }
    if (!any_missing) {
        tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
        return true;
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    std::vector<tqex::RowGroupInfo> missing_rgs;
    std::unordered_set<uint32_t> seen_rgs;
    missing_rgs.reserve(surviving.size());
    for (size_t i = 0; i < surviving.size(); ++i) {
        const tqex::RowGroupInfo &rg = surviving[i];
        if (rg.row_count == 0u || !seen_rgs.insert(rg.rg_idx).second) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, rg.rg_idx) ==
            tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            continue;
        }
        missing_rgs.push_back(rg);
    }
    if (missing_rgs.empty()) {
        tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
        return true;
    }

    if (missing_rgs.size() < 2u) {
        tqex::VarcharNativeSegmentBatch batch;
        for (size_t i = 0; i < missing_rgs.size(); ++i) {
            const tqex::RowGroupInfo &rg = missing_rgs[i];
            if (!tqex::ReadPersistentVarcharRowGroupByIdx(ctx, coll, rg.rg_idx, col_idx, true,
                                                          batch, true) ||
                batch.segs.empty() || batch.total_rows != rg.row_count) {
                tqex::AddStorageRgScanFallback(1);
                return false;
            }
            if (store->upload_sparse_rg_varchar(
                    table_hash, total_rows, cidx, rg.rg_idx, rg.row_start, rg.row_count,
                    batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                    batch.has_null ? 1 : 0) != 0) {
                return false;
            }
            tqex::AddStorageRgLoaded(1);
            const uint64_t comp_segs = (batch.segs.size() >= batch.fallback_segments)
                                           ? (batch.segs.size() - batch.fallback_segments)
                                           : 0ULL;
            if (comp_segs > 0ULL) {
                tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(comp_segs));
            }
            if (batch.fallback_segments > 0ULL) {
                tqex::AddStorageRgScanFallback(static_cast<int64_t>(batch.fallback_segments));
            }
        }
        tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
        return true;
    }

    const size_t num_workers = std::min<size_t>(12u, missing_rgs.size());
    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&]() {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            tqex::VarcharNativeSegmentBatch batch;
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= missing_rgs.size()) {
                    return;
                }
                const tqex::RowGroupInfo &rg = missing_rgs[idx];
                if (!tqex::ReadPersistentVarcharRowGroupByIdx(ctx, coll, rg.rg_idx, col_idx, true,
                                                              batch, true) ||
                    batch.segs.empty() || batch.total_rows != rg.row_count) {
                    tqex::AddStorageRgScanFallback(1);
                    failed.store(true, std::memory_order_release);
                    return;
                }
                if (store->upload_sparse_rg_varchar(
                        table_hash, total_rows, cidx, rg.rg_idx, rg.row_start, rg.row_count,
                        batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                        batch.has_null ? 1 : 0) != 0) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                tqex::AddStorageRgLoaded(1);
                const uint64_t comp_segs = (batch.segs.size() >= batch.fallback_segments)
                                               ? (batch.segs.size() - batch.fallback_segments)
                                               : 0ULL;
                if (comp_segs > 0ULL) {
                    tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(comp_segs));
                }
                if (batch.fallback_segments > 0ULL) {
                    tqex::AddStorageRgScanFallback(static_cast<int64_t>(batch.fallback_segments));
                }
                batch.Clear();
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    vector<std::thread> threads;
    try {
        for (size_t w = 1u; w < num_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t w = 0u; w < threads.size(); ++w) {
            if (threads[w].joinable()) {
                threads[w].join();
            }
        }
        return false;
    }
    worker_fn();
    for (size_t w = 0u; w < threads.size(); ++w) {
        if (threads[w].joinable()) {
            threads[w].join();
        }
    }
    if (failed.load(std::memory_order_acquire)) {
        return false;
    }
    tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
    return true;
}

bool EnsureGpuSparseRgVarchar(ClientContext &ctx, const tqex::RowGroupCollectionView &rg_view,
                              uint64_t table_hash, uint64_t total_rows, StorageIndex col_idx,
                              const std::vector<tqex::RowGroupInfo> &surviving,
                              const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (surviving.empty()) {
        return true;
    }
    if (!rg_view.IsTzdb()) {
        if (!rg_view.Collection()) {
            return false;
        }
        if (!store) {
            if (!NativeAggregateBackend::IsFastScanReadyNow() &&
                !NativeAggregateBackend::HasFastGpuDeviceNode()) {
                return false;
            }
            store = NativeAggregateBackend::FastGpuColumnStoreAPI();
        }
        return EnsureGpuSparseRgVarchar(ctx, *rg_view.Collection(), table_hash, total_rows, col_idx,
                                        surviving, store);
    }
    const TzdbTableHandle &tz = *rg_view.Tzdb();
    if (!TqexGpuStoreEnabled() || total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    if (cidx >= tz.num_cols() || tz.col_schema(cidx).logical_type != TZDB_TYPE_VARCHAR) {
        return false;
    }

    if (!store) {
        if (!NativeAggregateBackend::IsFastScanReadyNow()) {
            if (!NativeAggregateBackend::HasFastGpuDeviceNode()) {
                return false;
            }
            std::vector<tqex::RowGroupInfo> cand_rgs;
            std::vector<uint32_t> cand_rg_ids;
            std::unordered_set<uint32_t> seen_rgs;
            cand_rgs.reserve(surviving.size());
            cand_rg_ids.reserve(surviving.size());
            for (size_t i = 0; i < surviving.size(); ++i) {
                const tqex::RowGroupInfo &rg = surviving[i];
                if (rg.row_count == 0u || !seen_rgs.insert(rg.rg_idx).second) {
                    continue;
                }
                if (rg.rg_idx >= tz.rg_count()) {
                    return false;
                }
                cand_rgs.push_back(rg);
                cand_rg_ids.push_back(rg.rg_idx);
            }
            if (cand_rgs.empty()) {
                tqex::SetStorageBackend("tzdb");
                tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
                tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
                return true;
            }
            NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
            std::vector<uint8_t> raw_buf;
            std::vector<uint64_t> chunk_offs;
            std::vector<uint8_t> chunk_codecs;
            std::vector<uint32_t> chunk_cbytes;
            std::string err;
            if (!tz.ReadColumnChunksForGpu(cidx, cand_rg_ids.data(),
                                           static_cast<uint32_t>(cand_rg_ids.size()), raw_buf,
                                           chunk_offs, chunk_codecs, chunk_cbytes, err) ||
                chunk_offs.size() != cand_rgs.size()) {
                return false;
            }
            store = NativeAggregateBackend::FastGpuColumnStoreAPI();
            if (!store || !store->has_sparse_rg || !store->upload_tzdb_varchar_sparse_rg) {
                return false;
            }
            tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
            const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
            for (size_t i = 0; i < cand_rgs.size(); ++i) {
                const tqex::RowGroupInfo &rg = cand_rgs[i];
                if (store->has_sparse_rg(table_hash, total_rows, cidx, rg.rg_idx) ==
                    tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
                    continue;
                }
                TzdbVarcharDecodeChunkDesc desc;
                tz.FillGpuVarcharChunkDesc(cidx, rg.rg_idx, desc);
                desc.compressed_bytes = chunk_cbytes[i];
                desc.outer_codec = chunk_codecs[i];
                const uint8_t *rg_src =
                    (chunk_cbytes[i] > 0u) ? (raw_buf.data() + chunk_offs[i]) : nullptr;
                const int rc = store->upload_tzdb_varchar_sparse_rg(
                    key, rg.rg_idx, rg.row_start, rg.row_count, &desc, rg_src,
                    static_cast<size_t>(chunk_cbytes[i]),
                    (desc.validity_mode != TZDB_VAL_ALL_VALID) ? 1 : 0);
                if (rc != 0) {
                    return false;
                }
                tqex::AddStorageRgLoaded(1);
                tqex::AddStorageCompressedSegsLoaded(1);
            }
            tqex::SetStorageBackend("tzdb");
            tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
            tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
            return true;
        }
        store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    }
    if (!store || !store->has_sparse_rg || !store->upload_tzdb_varchar_sparse_rg) {
        return false;
    }

    bool any_missing = false;
    for (size_t i = 0; i < surviving.size(); ++i) {
        if (surviving[i].row_count == 0u) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, surviving[i].rg_idx) !=
            tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            any_missing = true;
            break;
        }
    }
    if (!any_missing) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
        return true;
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    std::vector<tqex::RowGroupInfo> missing_rgs;
    std::vector<uint32_t> missing_rg_ids;
    std::unordered_set<uint32_t> seen_rgs;
    missing_rgs.reserve(surviving.size());
    missing_rg_ids.reserve(surviving.size());
    for (size_t i = 0; i < surviving.size(); ++i) {
        const tqex::RowGroupInfo &rg = surviving[i];
        if (rg.row_count == 0u || !seen_rgs.insert(rg.rg_idx).second) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, rg.rg_idx) ==
            tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            continue;
        }
        if (rg.rg_idx >= tz.rg_count()) {
            return false;
        }
        missing_rgs.push_back(rg);
        missing_rg_ids.push_back(rg.rg_idx);
    }
    if (missing_rgs.empty()) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
        return true;
    }

    std::vector<uint8_t> raw_buf;
    std::vector<uint64_t> chunk_offs;
    std::vector<uint8_t> chunk_codecs;
    std::vector<uint32_t> chunk_cbytes;
    std::string err;
    if (!tz.ReadColumnChunksForGpu(cidx, missing_rg_ids.data(),
                                   static_cast<uint32_t>(missing_rg_ids.size()), raw_buf,
                                   chunk_offs, chunk_codecs, chunk_cbytes, err) ||
        chunk_offs.size() != missing_rgs.size()) {
        return false;
    }

    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
    for (size_t i = 0; i < missing_rgs.size(); ++i) {
        const tqex::RowGroupInfo &rg = missing_rgs[i];
        TzdbVarcharDecodeChunkDesc desc;
        tz.FillGpuVarcharChunkDesc(cidx, rg.rg_idx, desc);
        desc.compressed_bytes = chunk_cbytes[i];
        desc.outer_codec = chunk_codecs[i];
        const uint8_t *rg_src =
            (chunk_cbytes[i] > 0u) ? (raw_buf.data() + chunk_offs[i]) : nullptr;
        const int rc = store->upload_tzdb_varchar_sparse_rg(
            key, rg.rg_idx, rg.row_start, rg.row_count, &desc, rg_src,
            static_cast<size_t>(chunk_cbytes[i]),
            (desc.validity_mode != TZDB_VAL_ALL_VALID) ? 1 : 0);
        if (rc != 0) {
            return false;
        }
        tqex::AddStorageRgLoaded(1);
        tqex::AddStorageCompressedSegsLoaded(1);
    }
    tqex::SetStorageBackend("tzdb");
    tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
    tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_NATIVE_COMP);
    return true;
}

#else

bool EnsureGpuTzdbVarcharNativeCompColumnLazyStore(const TzdbTableHandle &, uint64_t, uint32_t) {
    return false;
}
bool PrefetchTzdbVarcharColumnAndWaitGpu(const TzdbTableHandle &, uint64_t, uint32_t,
                                         const tqex_gpu_store::GpuColumnStoreAPI **out_store) {
    if (out_store) {
        *out_store = nullptr;
    }
    return false;
}
bool EnsureGpuTzdbVarcharNativeCompColumn(const TzdbTableHandle &, uint64_t, uint32_t,
                                          const tqex_gpu_store::GpuColumnStoreAPI *) {
    return false;
}
bool EnsureGpuVarcharColumn(ClientContext &, DuckTableEntry &, StorageIndex, unsigned,
                            const tqex_gpu_store::GpuColumnStoreAPI *) {
    return false;
}
bool EnsureGpuVarcharNativeCompColumn(ClientContext &, DuckTableEntry &, uint64_t, uint64_t,
                                      StorageIndex, const tqex_gpu_store::GpuColumnStoreAPI *,
                                      bool) {
    return false;
}
bool EnsureGpuVarcharNativeCompColumn(ClientContext &, DuckTableEntry &, StorageIndex,
                                      const tqex_gpu_store::GpuColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuVarcharNativeCompColumns(ClientContext &, DuckTableEntry &, uint64_t, uint64_t,
                                       const std::vector<StorageIndex> &,
                                       const tqex_gpu_store::GpuColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuVarcharNativeCompColumns(ClientContext &, DuckTableEntry &,
                                       const std::vector<StorageIndex> &,
                                       const tqex_gpu_store::GpuColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuSparseRgVarchar(ClientContext &, RowGroupCollection &, uint64_t, uint64_t,
                              StorageIndex, const std::vector<tqex::RowGroupInfo> &,
                              const tqex_gpu_store::GpuColumnStoreAPI *) {
    return false;
}
bool EnsureGpuSparseRgVarchar(ClientContext &, const tqex::RowGroupCollectionView &, uint64_t,
                              uint64_t, StorageIndex, const std::vector<tqex::RowGroupInfo> &,
                              const tqex_gpu_store::GpuColumnStoreAPI *) {
    return false;
}

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
