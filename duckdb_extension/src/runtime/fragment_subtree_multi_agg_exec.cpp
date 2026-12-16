// SPDX-License-Identifier: Apache-2.0
// Modular resident GPU leaf multi-aggregate & Top-N subtree executor with
// COL_FIXED_COMP resident sharing, ScopedGpuUploadStripes, and fail-safe CPU fallback.
// Schema-agnostic, strict -std=c++11, zero LibTorch dependency.
#include "runtime/fragment_subtree_multi_agg_internal.hpp"
#include "runtime/table_cache_invalidation.hpp"
#include "storage/tzdb_duck_bridge.hpp"

#include "tqex_execution_mode.hpp"
#include "tqex_optimizer_hook.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"
#include "tqex/execution/gpu_upload_lock.hpp"
#ifdef TQEX_PACKED_VARCHAR_130
#include "tqex/execution/duckdb_segment_reader.hpp"
#endif

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

namespace subtree_multi_agg_detail {

namespace {

bool IsTruthyEnvValue(const char *raw) {
    if (!raw || raw[0] == '\0') {
        return false;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return true;
    }
    const string lowered = StringUtil::Lower(string(raw));
    return lowered == "true" || lowered == "yes" || lowered == "on";
}

} // namespace

bool SubtreeMultiAggPushdownEnabled() {
    const char *env = std::getenv("TQEX_GPU_SUBTREE_PUSHDOWN");
    if (env && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    const char *store_env = std::getenv("TQEX_GPU_COLUMN_STORE");
    if (store_env && store_env[0] == '0' && store_env[1] == '\0') {
        return false;
    }
    return true;
}

uint64_t SubtreeMultiAggMinRows() {
    const char *env = std::getenv("TQEX_GPU_SUBTREE_MIN_ROWS");
    if (!env || env[0] == '\0' || env[0] < '0' || env[0] > '9') {
        return 100000ULL;
    }
    char *end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0') {
        return 100000ULL;
    }
    return static_cast<uint64_t>(parsed);
}

bool SubtreeMultiAggForceCpuFallback() {
    if (IsTruthyEnvValue(std::getenv("FORCE_CPU_FALLBACK"))) {
        return true;
    }
    return IsTruthyEnvValue(std::getenv("TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK"));
}

bool DeviceAllowsGpu0(ClientContext &context) {
    const string dev = NormalizeTqexDevice(GetTqexDevice(context));
    return dev == "auto" || dev == "cuda:0";
}

const tqex_gpu_store::GpuColumnStoreAPI *ResolveSubtreeGpuStore() {
    try {
        const auto *api = NativeAggregateBackend::FastGpuColumnStoreAPI();
        if (!api || !api->has_col || !api->upload_fixed || !api->res_grouped_fixed_multi_agg) {
            return nullptr;
        }
        return api;
    } catch (...) {
        return nullptr;
    }
}

bool IsReadOnlyCheckpointedTableForSubtree(ClientContext &ctx, DuckTableEntry &dt) {
    if (dt.deleted || !dt.GetStorage().IsRoot()) {
        return false;
    }
    return IsTableCleanForGpuResidentCache(ctx, dt);
}

// Matches TqexGpuTableHash bit-for-bit so whole-query and subtree operators share VRAM columns.
uint64_t ComputeSubtreeGpuTableHash(DuckTableEntry &dt) {
    return ComputeVersionedGpuTableHash(dt);
}

} // namespace subtree_multi_agg_detail

namespace {

using namespace tqex_gpu_store;
using namespace subtree_multi_agg_detail;

// ============================================================================
// 1. Thread-Safe Resident Fixed Column Loader (COL_FIXED_COMP + COL_FIXED)
// ============================================================================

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

bool EnsureSubtreeColumnsLoaded(ClientContext &ctx, DuckTableEntry &dt,
                                const vector<SubtreeMultiAggColRef> &cols,
                                const GpuColumnStoreAPI *store) {
    if (cols.empty()) {
        return true;
    }
    if (!store || !IsReadOnlyCheckpointedTableForSubtree(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = TqexGetTableTotalRows(ctx, dt);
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
        const ColKey key = {th, total_rows, c.storage_oid, 0u};
        const int32_t cur = store->has_col(key);
        if (IsResidentFixedLayout(cur)) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing.push_back(c);
        missing_cidxs.push_back(c.storage_oid);
    }
    if (missing.empty()) {
        return true;
    }

    // Global lock ordering: upload_stripes[ascending] -> PinnedRingPool -> Scratch().mu -> Store().mu
    tqex::ScopedGpuUploadStripes stripe_lock(th, missing_cidxs);

    vector<SubtreeMultiAggColRef> to_load;
    to_load.reserve(missing.size());
    for (size_t i = 0; i < missing.size(); ++i) {
        const SubtreeMultiAggColRef &c = missing[i];
        const ColKey key = {th, total_rows, c.storage_oid, 0u};
        const int32_t cur = store->has_col(key);
        if (IsResidentFixedLayout(cur)) {
            tqex::SetStorageColLayout(cur);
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
        const size_t comp_workers = std::min<size_t>(4u, nload);
        tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
        auto tz_worker_fn = [&]() {
            tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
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
                    const ColKey key = {th, total_rows, cidx, 0u};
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
                    tqex::SetStorageBackend("tzdb");
                    tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz->transport_kind()));
                    tqex::SetStorageColLayout(COL_FIXED_COMP);
                    tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(num_rgs));
                } catch (...) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        };
        if (comp_workers <= 1u) {
            tz_worker_fn();
        } else {
            vector<std::thread> comp_threads;
            comp_threads.reserve(comp_workers - 1u);
            for (size_t w = 1u; w < comp_workers; ++w) {
                comp_threads.emplace_back(tz_worker_fn);
            }
            tz_worker_fn();
            for (size_t w = 0u; w < comp_threads.size(); ++w) {
                comp_threads[w].join();
            }
        }
        return !failed.load(std::memory_order_acquire);
    }
#ifdef TQEX_PACKED_VARCHAR_130
    if (store->upload_fixed_comp && tqex::IsReadOnlyCheckpointedTableForSegments(ctx, dt)) {
        const size_t nload = to_load.size();
        std::vector<uint8_t> comp_ok(nload, 0u);
        const size_t comp_workers = std::min<size_t>(4u, nload);
        std::atomic<size_t> next_col(0u);
        tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
        auto comp_worker_fn = [&]() {
            tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
            for (;;) {
                const size_t idx = next_col.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= nload) {
                    return;
                }
                try {
                    const SubtreeMultiAggColRef &col = to_load[idx];
                    tqex::FixedCompSegmentBatch batch;
                    if (tqex::ReadPersistentFixedColumnSegments(
                            ctx, dt, StorageIndex(col.storage_oid), col.logical_type, batch) &&
                        !batch.segs.empty() && batch.total_rows == total_rows) {
                        const ColKey key = {th, total_rows, col.storage_oid, 0u};
                        if (store->upload_fixed_comp(
                                key, batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                                total_rows, static_cast<int32_t>(batch.src_width),
                                static_cast<int32_t>(batch.is_signed),
                                batch.has_null ? 1 : 0) == 0) {
                            tqex::SetStorageColLayout(COL_FIXED_COMP);
                            tqex::AddStorageCompressedSegsLoaded(
                                static_cast<int64_t>(batch.segs.size()));
                            comp_ok[idx] = 1u;
                        }
                    }
                } catch (...) {
                    comp_ok[idx] = 0u;
                }
            }
        };
        if (comp_workers <= 1u) {
            comp_worker_fn();
        } else {
            vector<std::thread> comp_threads;
            comp_threads.reserve(comp_workers - 1u);
            for (size_t w = 1u; w < comp_workers; ++w) {
                comp_threads.emplace_back(comp_worker_fn);
            }
            comp_worker_fn();
            for (size_t w = 0u; w < comp_threads.size(); ++w) {
                comp_threads[w].join();
            }
        }
        for (size_t idx = 0; idx < nload; ++idx) {
            if (!comp_ok[idx]) {
                tqex::AddStorageRgScanFallback(1);
                fallback_cols.push_back(to_load[idx]);
            }
        }
    } else {
        tqex::AddStorageRgScanFallback(static_cast<int64_t>(to_load.size()));
        fallback_cols = to_load;
    }
#else
    tqex::AddStorageRgScanFallback(static_cast<int64_t>(to_load.size()));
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

    const idx_t hw = idx_t(TaskScheduler::GetScheduler(ctx).NumberOfThreads());
    const idx_t capped_rows = static_cast<idx_t>(total_rows / 131072ULL + 1ULL);
    const unsigned nw = static_cast<unsigned>(
        std::max<idx_t>(1, std::min<idx_t>(12, std::min<idx_t>(hw, capped_rows))));
    vector<std::thread> threads;
    threads.reserve(nw > 1u ? static_cast<size_t>(nw - 1u) : 0u);
    for (unsigned w = 1; w < nw; ++w) {
        threads.emplace_back(worker_fn);
    }
    worker_fn();
    for (size_t w = 0; w < threads.size(); ++w) {
        threads[w].join();
    }
    if (failed.load()) {
        return false;
    }

    for (size_t c = 0; c < nc; ++c) {
        const ColKey key = {th, total_rows, fallback_cols[c].storage_oid, 0u};
        const bool hn = has_nulls[c]->load(std::memory_order_acquire);
        if (store->upload_fixed(key, raw_bufs[c].get(), dst_widths[c],
                                hn ? valid_bufs[c].data() : nullptr,
                                total_rows, hn ? 1 : 0) != 0) {
            return false;
        }
        tqex::SetStorageColLayout(COL_FIXED);
    }
    return true;
}

// ============================================================================
// 2. Host Scan Helpers & Fail-Safe CPU Fallback Execution
// ============================================================================

int64_t ReadUnifiedFixedHost(const UnifiedVectorFormat &f, LogicalTypeId tid, idx_t j) {
    switch (tid) {
    case LogicalTypeId::TINYINT: return static_cast<int64_t>(UnifiedVectorFormat::GetData<int8_t>(f)[j]);
    case LogicalTypeId::SMALLINT: return static_cast<int64_t>(UnifiedVectorFormat::GetData<int16_t>(f)[j]);
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: return static_cast<int64_t>(UnifiedVectorFormat::GetData<int32_t>(f)[j]);
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: return UnifiedVectorFormat::GetData<int64_t>(f)[j];
    case LogicalTypeId::UTINYINT: return static_cast<int64_t>(UnifiedVectorFormat::GetData<uint8_t>(f)[j]);
    case LogicalTypeId::USMALLINT: return static_cast<int64_t>(UnifiedVectorFormat::GetData<uint16_t>(f)[j]);
    case LogicalTypeId::UINTEGER: return static_cast<int64_t>(UnifiedVectorFormat::GetData<uint32_t>(f)[j]);
    default: return 0LL;
    }
}

bool FixedCountRowCmp(const FixedCountRow &a, const FixedCountRow &b) {
    if (a.count != b.count) {
        return a.count > b.count;
    }
    if (a.is_null != b.is_null) {
        return !a.is_null;
    }
    return a.key < b.key;
}

void SliceTopNCountRows(std::vector<FixedCountRow> &all_rows, uint32_t offset, uint32_t limit,
                        std::vector<FixedCountRow> &out_rows) {
    const size_t window = static_cast<size_t>(offset) + static_cast<size_t>(limit);
    if (all_rows.size() > window) {
        std::partial_sort(all_rows.begin(), all_rows.begin() + static_cast<ptrdiff_t>(window),
                          all_rows.end(), FixedCountRowCmp);
        all_rows.resize(window);
    } else {
        std::sort(all_rows.begin(), all_rows.end(), FixedCountRowCmp);
    }
    out_rows.clear();
    if (offset < all_rows.size()) {
        out_rows.assign(all_rows.begin() + static_cast<ptrdiff_t>(offset), all_rows.end());
    }
}

struct SubtreeMaterializedResult {
    bool used_gpu;
    bool is_topn_result;
    size_t num_rows;
    size_t col_stride;
    std::unique_ptr<int64_t[]> keys_buf;
    std::unique_ptr<uint8_t[]> key_nulls_buf;
    std::unique_ptr<uint64_t[]> agg_lo_buf;
    std::unique_ptr<int64_t[]> agg_hi_buf;
    std::unique_ptr<int64_t[]> agg_cnt_buf;
    std::vector<FixedCountRow> topn_rows;

    SubtreeMaterializedResult()
        : used_gpu(false), is_topn_result(false), num_rows(0), col_stride(0) {}
};

struct CpuGroupKey {
    int64_t k0;
    int64_t k1;
    uint8_t null_mask;

    CpuGroupKey() : k0(0), k1(0), null_mask(0) {}

    bool operator==(const CpuGroupKey &o) const {
        return k0 == o.k0 && k1 == o.k1 && null_mask == o.null_mask;
    }
};

struct CpuGroupKeyHash {
    size_t operator()(const CpuGroupKey &k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.k0) * 0x9E3779B97F4A7C15ULL;
        h ^= (static_cast<uint64_t>(k.k1) + 0xBF58476D1CE4E5B9ULL) + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(k.null_mask) * 0x94D049BB133111EBULL;
        h ^= h >> 30;
        return static_cast<size_t>(h);
    }
};

// Merge GPU output rows where a CASE_MAP key column had SQL NULLs (key_null==1 -> key==0).
// Returns false if merging is impossible (CASE_MAP saw NULLs AND COUNT(DISTINCT) is present).
bool FixupCaseMapNullGroups(const FragmentSubtreeMultiAggSpec &spec,
                            SubtreeMaterializedResult &res) {
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();
    if (nk == 0 || res.num_rows == 0) {
        return true;
    }
    bool has_case_key = false;
    for (size_t k = 0; k < nk; ++k) {
        if (spec.keys[k].wrapper_kind == SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
            has_case_key = true;
            break;
        }
    }
    if (!has_case_key) {
        return true;
    }

    const size_t stride = res.col_stride;
    bool any_case_null = false;
    for (size_t k = 0; k < nk; ++k) {
        if (spec.keys[k].wrapper_kind != SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
            continue;
        }
        const uint8_t *nulls = res.key_nulls_buf.get() + k * stride;
        for (size_t g = 0; g < res.num_rows; ++g) {
            if (nulls[g] != 0u) {
                any_case_null = true;
                break;
            }
        }
        if (any_case_null) {
            break;
        }
    }
    if (!any_case_null) {
        return true;
    }

    for (size_t a = 0; a < na; ++a) {
        if (spec.aggs[a].gpu_agg.kind == MA_AGG_COUNT_DISTINCT_I64) {
            return false;
        }
    }

    struct MergedAcc {
        uint64_t lo[TQEX_GPU_MULTI_AGG_MAX_AGGS];
        int64_t hi[TQEX_GPU_MULTI_AGG_MAX_AGGS];
        int64_t cnt[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    };
    std::unordered_map<CpuGroupKey, MergedAcc, CpuGroupKeyHash> merged;
    merged.reserve(res.num_rows);

    for (size_t g = 0; g < res.num_rows; ++g) {
        CpuGroupKey gk;
        for (size_t k = 0; k < nk; ++k) {
            int64_t kv = res.keys_buf[k * stride + g];
            uint8_t kn = res.key_nulls_buf[k * stride + g];
            if (spec.keys[k].wrapper_kind == SubtreeMultiAggKeyWrapperKind::CASE_MAP && kn != 0u) {
                kv = 0LL;
                kn = 0u;
            }
            if (k == 0) {
                gk.k0 = kv;
                if (kn) {
                    gk.null_mask |= 1u;
                }
            } else {
                gk.k1 = kv;
                if (kn) {
                    gk.null_mask |= 2u;
                }
            }
        }
        auto it = merged.find(gk);
        if (it == merged.end()) {
            MergedAcc acc;
            std::memset(&acc, 0, sizeof(acc));
            for (size_t a = 0; a < na; ++a) {
                acc.lo[a] = res.agg_lo_buf[a * stride + g];
                acc.hi[a] = res.agg_hi_buf ? res.agg_hi_buf[a * stride + g] : 0LL;
                acc.cnt[a] = res.agg_cnt_buf[a * stride + g];
            }
            merged.emplace(gk, acc);
        } else {
            auto &acc = it->second;
            for (size_t a = 0; a < na; ++a) {
                const uint64_t lo = res.agg_lo_buf[a * stride + g];
                const int64_t hi = res.agg_hi_buf ? res.agg_hi_buf[a * stride + g] : 0LL;
                const int64_t cnt = res.agg_cnt_buf[a * stride + g];
                switch (spec.aggs[a].gpu_agg.kind) {
                case MA_AGG_COUNT_STAR:
                case MA_AGG_COUNT_NONNULL:
                case MA_AGG_SUM_COND_COUNT:
                    acc.lo[a] += lo;
                    acc.cnt[a] += cnt;
                    break;
                case MA_AGG_SUM_I64:
                case MA_AGG_AVG_I64:
                    if (cnt > 0) {
                        if (acc.cnt[a] == 0) {
                            acc.lo[a] = lo;
                            acc.hi[a] = hi;
                        } else {
                            AddI128PairHost(acc.lo[a], acc.hi[a], lo, hi);
                        }
                        acc.cnt[a] += cnt;
                    }
                    break;
                case MA_AGG_MIN_I64:
                    if (cnt > 0) {
                        if (acc.cnt[a] == 0 ||
                            static_cast<int64_t>(lo) < static_cast<int64_t>(acc.lo[a])) {
                            acc.lo[a] = lo;
                        }
                        acc.cnt[a] += cnt;
                    }
                    break;
                case MA_AGG_MAX_I64:
                    if (cnt > 0) {
                        if (acc.cnt[a] == 0 ||
                            static_cast<int64_t>(lo) > static_cast<int64_t>(acc.lo[a])) {
                            acc.lo[a] = lo;
                        }
                        acc.cnt[a] += cnt;
                    }
                    break;
                default:
                    break;
                }
            }
        }
    }

    const size_t new_g = merged.size();
    res.col_stride = new_g;
    res.num_rows = new_g;
    res.keys_buf.reset(new int64_t[nk * new_g]);
    res.key_nulls_buf.reset(new uint8_t[nk * new_g]);
    if (na > 0) {
        res.agg_lo_buf.reset(new uint64_t[na * new_g]);
        res.agg_hi_buf.reset(new int64_t[na * new_g]);
        res.agg_cnt_buf.reset(new int64_t[na * new_g]);
    }
    size_t idx = 0;
    for (const auto &kv : merged) {
        res.keys_buf[idx] = kv.first.k0;
        res.key_nulls_buf[idx] = (kv.first.null_mask & 1u) ? 1u : 0u;
        if (nk == 2) {
            res.keys_buf[new_g + idx] = kv.first.k1;
            res.key_nulls_buf[new_g + idx] = (kv.first.null_mask & 2u) ? 1u : 0u;
        }
        for (size_t a = 0; a < na; ++a) {
            res.agg_lo_buf[a * new_g + idx] = kv.second.lo[a];
            res.agg_hi_buf[a * new_g + idx] = kv.second.hi[a];
            res.agg_cnt_buf[a * new_g + idx] = kv.second.cnt[a];
        }
        ++idx;
    }
    return true;
}

// ============================================================================
// 3. GPU Execution Orchestration (Dynamic max_out Ladder)
// ============================================================================

uint64_t KeyDomainUpperBound(const SubtreeMultiAggKeyOutput &k) {
    switch (k.gpu_key.transform) {
    case MA_KEY_COND_NE:
    case MA_KEY_COND_EQ:
    case MA_KEY_COND_GT:
    case MA_KEY_COND_GE:
    case MA_KEY_COND_LT:
    case MA_KEY_COND_LE:
        return 3ULL;
    case MA_KEY_TS_HOUR:
        return 25ULL;
    case MA_KEY_TS_MINUTE:
        return 61ULL;
    case MA_KEY_DATE_DAY:
        return 32ULL;
    case MA_KEY_DATE_MONTH:
        return 13ULL;
    case MA_KEY_DATE_YEAR:
        return 4096ULL;
    case MA_KEY_IDENTITY:
        switch (k.col_type.id()) {
        case LogicalTypeId::TINYINT:
        case LogicalTypeId::UTINYINT:
            return 257ULL;
        case LogicalTypeId::SMALLINT:
        case LogicalTypeId::USMALLINT:
        case LogicalTypeId::DATE:
            return 65537ULL;
        default:
            return 0ULL;
        }
    default:
        return 0ULL;
    }
}

std::vector<int> BuildMaxOutLadder(const FragmentSubtreeMultiAggSpec &spec, uint64_t total_rows) {
    const size_t nk = spec.keys.size();
    if (nk == 0) {
        return std::vector<int>(1, 1);
    }

    uint64_t domain_prod = 1ULL;
    bool all_small = true;
    bool any_64bit = false;
    for (size_t k = 0; k < nk; ++k) {
        const uint64_t ub = KeyDomainUpperBound(spec.keys[k]);
        if (ub == 0ULL) {
            all_small = false;
        } else if (domain_prod <= 65536ULL) {
            domain_prod *= ub;
        }
        if (spec.keys[k].gpu_key.transform == MA_KEY_IDENTITY) {
            const auto tid = spec.keys[k].col_type.id();
            if (tid == LogicalTypeId::BIGINT || tid == LogicalTypeId::TIMESTAMP ||
                tid == LogicalTypeId::TIMESTAMP_TZ) {
                any_64bit = true;
            }
        }
    }

    const uint64_t max_possible = std::min<uint64_t>(total_rows + 1ULL, 36000000ULL);
    if (all_small && domain_prod <= 65536ULL) {
        const int cap = static_cast<int>(
            std::min<uint64_t>(max_possible, std::max<uint64_t>(domain_prod, 64ULL)));
        return std::vector<int>(1, cap);
    }

    const size_t na = spec.aggs.size();
    bool needs_hi = false;
    for (size_t a = 0; a < na; ++a) {
        if (spec.aggs[a].gpu_agg.kind == MA_AGG_SUM_I64 ||
            spec.aggs[a].gpu_agg.kind == MA_AGG_AVG_I64) {
            needs_hi = true;
            break;
        }
    }
    const size_t bytes_per_group = nk * 9u + na * (needs_hi ? 24u : 16u);
    const uint64_t host_cap = (bytes_per_group > 0)
                                  ? std::min<uint64_t>(36000000ULL, (2400ULL << 20) / bytes_per_group)
                                  : 36000000ULL;
    const uint64_t upper_cap =
        std::min<uint64_t>(max_possible, std::max<uint64_t>(host_cap, 24000000ULL));

    std::vector<int> ladder;
    auto push_cap = [&](uint64_t c) {
        const int ci = static_cast<int>(std::min<uint64_t>(c, upper_cap));
        if (ci > 0 && (ladder.empty() || ci > ladder.back())) {
            ladder.push_back(ci);
        }
    };

    if (any_64bit) {
        if (total_rows >= 20000000ULL) {
            push_cap(20000000ULL);
            push_cap(upper_cap);
        } else {
            push_cap(4194304ULL);
            push_cap(upper_cap);
        }
    } else {
        push_cap(1048576ULL);
        push_cap(8388608ULL);
        push_cap(upper_cap);
    }
    if (ladder.empty()) {
        ladder.push_back(static_cast<int>(std::max<uint64_t>(1ULL, upper_cap)));
    }
    return ladder;
}

bool ExecuteGpuSubtree(ClientContext &ctx, DuckTableEntry &dt,
                       const FragmentSubtreeMultiAggSpec &spec, SubtreeMaterializedResult &res) {
    if (SubtreeMultiAggForceCpuFallback()) {
        return false;
    }
    const GpuColumnStoreAPI *store = ResolveSubtreeGpuStore();
    if (!store) {
        return false;
    }
    const uint64_t total_rows = TqexGetTableTotalRows(ctx, dt);
    if (total_rows == 0ULL || total_rows != spec.expected_row_count) {
        return false;
    }

    if (!EnsureSubtreeColumnsLoaded(ctx, dt, spec.required_cols, store)) {
        return false;
    }
    const uint64_t table_hash = ComputeSubtreeGpuTableHash(dt);

    // Pattern B fast path: res_fixed_count_topn
    if (spec.is_topn_count && store->res_fixed_count_topn) {
        const unsigned window = spec.topn_offset + spec.topn_limit;
        std::vector<FixedCountRow> buf(window);
        unsigned written = 0;
        const int rc = store->res_fixed_count_topn(
            table_hash, total_rows, spec.topn_key_storage_oid,
            spec.topn_has_filter_ne ? 1 : 0, spec.topn_filter_ne_val,
            window, buf.data(), &written);
        if (rc == 0) {
            res.used_gpu = true;
            res.is_topn_result = true;
            res.topn_rows.clear();
            if (spec.topn_offset < written) {
                const unsigned end = std::min<unsigned>(written, window);
                res.topn_rows.assign(buf.begin() + spec.topn_offset, buf.begin() + end);
            }
            res.num_rows = res.topn_rows.size();
            return true;
        }
    }

    // Ungrouped unfiltered single COUNT(DISTINCT fixed_col) fast path: res_distinct_i64
    if (!spec.is_topn_count && spec.filters.empty() && spec.keys.empty() &&
        spec.aggs.size() == 1 && spec.aggs[0].gpu_agg.kind == MA_AGG_COUNT_DISTINCT_I64 &&
        store->res_distinct_i64) {
        uint64_t distinct_cnt = 0;
        if (store->res_distinct_i64(table_hash, total_rows,
                                    spec.aggs[0].gpu_agg.col_id, &distinct_cnt) == 0) {
            res.used_gpu = true;
            res.is_topn_result = false;
            res.num_rows = 1;
            res.col_stride = 1;
            res.agg_lo_buf.reset(new uint64_t[1]);
            res.agg_cnt_buf.reset(new int64_t[1]);
            res.agg_lo_buf[0] = distinct_cnt;
            res.agg_cnt_buf[0] = static_cast<int64_t>(distinct_cnt);
            return true;
        }
    }

    // Pattern A (and fallback for Pattern B): res_grouped_fixed_multi_agg
    std::vector<TqexGpuMultiAggKey> gpu_keys;
    gpu_keys.reserve(spec.keys.size());
    for (size_t k = 0; k < spec.keys.size(); ++k) {
        gpu_keys.push_back(spec.keys[k].gpu_key);
    }
    std::vector<TqexGpuMultiAggSpec> gpu_aggs;
    gpu_aggs.reserve(spec.aggs.size());
    bool needs_hi = false;
    for (size_t a = 0; a < spec.aggs.size(); ++a) {
        gpu_aggs.push_back(spec.aggs[a].gpu_agg);
        if (spec.aggs[a].gpu_agg.kind == MA_AGG_SUM_I64 ||
            spec.aggs[a].gpu_agg.kind == MA_AGG_AVG_I64) {
            needs_hi = true;
        }
    }

    const size_t nk = gpu_keys.size();
    const size_t na = gpu_aggs.size();
    const std::vector<int> ladder = BuildMaxOutLadder(spec, total_rows);

    for (size_t li = 0; li < ladder.size(); ++li) {
        const int max_out = ladder[li];
        const size_t stride = static_cast<size_t>(max_out);

        std::unique_ptr<int64_t[]> out_keys;
        std::unique_ptr<uint8_t[]> out_key_nulls;
        std::unique_ptr<uint64_t[]> out_agg_lo;
        std::unique_ptr<int64_t[]> out_agg_hi;
        std::unique_ptr<int64_t[]> out_agg_cnt;

        if (nk > 0) {
            out_keys.reset(new int64_t[nk * stride]);
            out_key_nulls.reset(new uint8_t[nk * stride]);
        }
        if (na > 0) {
            out_agg_lo.reset(new uint64_t[na * stride]);
            if (needs_hi) {
                out_agg_hi.reset(new int64_t[na * stride]);
            }
            out_agg_cnt.reset(new int64_t[na * stride]);
        }

        int out_num_groups = 0;
        const int rc = store->res_grouped_fixed_multi_agg(
            table_hash, total_rows,
            spec.filters.empty() ? nullptr : spec.filters.data(),
            static_cast<int>(spec.filters.size()),
            gpu_keys.empty() ? nullptr : gpu_keys.data(),
            static_cast<int>(nk),
            gpu_aggs.empty() ? nullptr : gpu_aggs.data(),
            static_cast<int>(na),
            out_keys.get(), out_key_nulls.get(),
            out_agg_lo.get(), out_agg_hi.get(), out_agg_cnt.get(),
            max_out, &out_num_groups);

        if (rc == 0) {
            const size_t G = static_cast<size_t>(out_num_groups);
            if (spec.is_topn_count) {
                std::vector<FixedCountRow> all_rows(G);
                for (size_t g = 0; g < G; ++g) {
                    all_rows[g].key = out_keys[g];
                    all_rows[g].count = out_agg_lo[g];
                    all_rows[g].is_null = out_key_nulls[g] ? 1 : 0;
                    all_rows[g]._pad = 0;
                }
                res.used_gpu = true;
                res.is_topn_result = true;
                SliceTopNCountRows(all_rows, spec.topn_offset, spec.topn_limit, res.topn_rows);
                res.num_rows = res.topn_rows.size();
                return true;
            }

            res.used_gpu = true;
            res.is_topn_result = false;
            res.num_rows = G;
            res.col_stride = stride;
            res.keys_buf = std::move(out_keys);
            res.key_nulls_buf = std::move(out_key_nulls);
            res.agg_lo_buf = std::move(out_agg_lo);
            res.agg_hi_buf = std::move(out_agg_hi);
            res.agg_cnt_buf = std::move(out_agg_cnt);

            if (!FixupCaseMapNullGroups(spec, res)) {
                return false;
            }
            return true;
        }

        if (rc != -2) {
            return false;
        }

        for (size_t ci = 0; ci < spec.required_cols.size(); ++ci) {
            const ColKey key = {table_hash, total_rows, spec.required_cols[ci].storage_oid, 0u};
            if (!IsResidentFixedLayout(store->has_col(key))) {
                return false;
            }
        }
    }
    return false;
}

// ============================================================================
// 4. Vectorized DuckDB Output Chunk Emission
// ============================================================================

template <class Fn>
void DispatchFixedOutputType(LogicalTypeId out_tid, const Fn &fn, const char *ctx_name) {
    switch (out_tid) {
    case LogicalTypeId::TINYINT: fn.template operator()<int8_t>(); return;
    case LogicalTypeId::SMALLINT: fn.template operator()<int16_t>(); return;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: fn.template operator()<int32_t>(); return;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: fn.template operator()<int64_t>(); return;
    case LogicalTypeId::UTINYINT: fn.template operator()<uint8_t>(); return;
    case LogicalTypeId::USMALLINT: fn.template operator()<uint16_t>(); return;
    case LogicalTypeId::UINTEGER: fn.template operator()<uint32_t>(); return;
    case LogicalTypeId::UBIGINT: fn.template operator()<uint64_t>(); return;
    default:
        throw InternalException(string("Unsupported output type in ") + ctx_name);
    }
}

struct WriteIntegralScalarOp {
    Vector &vec;
    const int64_t *src_vals;
    const uint8_t *src_nulls;
    bool compress_integral;
    int64_t compress_min;
    size_t start;
    idx_t count;

    template <class DstT>
    void operator()() const {
        auto *dst = FlatVector::GetData<DstT>(vec);
        auto &validity = FlatVector::Validity(vec);
        for (idx_t r = 0; r < count; ++r) {
            const size_t idx = start + static_cast<size_t>(r);
            if (src_nulls && src_nulls[idx] != 0u) {
                validity.SetInvalid(r);
                dst[r] = DstT(0);
            } else if (compress_integral) {
                const uint64_t diff =
                    static_cast<uint64_t>(src_vals[idx]) - static_cast<uint64_t>(compress_min);
                dst[r] = static_cast<DstT>(diff);
            } else {
                dst[r] = static_cast<DstT>(src_vals[idx]);
            }
        }
    }
};

struct WriteMinMaxOp {
    Vector &vec;
    const uint64_t *lo;
    const int64_t *cnt;
    bool compress_integral;
    int64_t compress_min;
    size_t start;
    idx_t count;

    template <class DstT>
    void operator()() const {
        auto *dst = FlatVector::GetData<DstT>(vec);
        auto &validity = FlatVector::Validity(vec);
        for (idx_t r = 0; r < count; ++r) {
            const size_t idx = start + static_cast<size_t>(r);
            if (cnt[idx] == 0) {
                validity.SetInvalid(r);
                dst[r] = DstT(0);
            } else if (compress_integral) {
                const uint64_t diff = lo[idx] - static_cast<uint64_t>(compress_min);
                dst[r] = static_cast<DstT>(diff);
            } else {
                dst[r] = static_cast<DstT>(static_cast<int64_t>(lo[idx]));
            }
        }
    }
};

struct WriteTopNKeyOp {
    Vector &vec;
    const std::vector<FixedCountRow> &rows;
    bool compress_integral;
    int64_t compress_min;
    size_t start;
    idx_t count;

    template <class DstT>
    void operator()() const {
        auto *dst = FlatVector::GetData<DstT>(vec);
        auto &validity = FlatVector::Validity(vec);
        for (idx_t r = 0; r < count; ++r) {
            const auto &row = rows[start + static_cast<size_t>(r)];
            if (row.is_null) {
                validity.SetInvalid(r);
                dst[r] = DstT(0);
            } else if (compress_integral) {
                const uint64_t diff =
                    static_cast<uint64_t>(row.key) - static_cast<uint64_t>(compress_min);
                dst[r] = static_cast<DstT>(diff);
            } else {
                dst[r] = static_cast<DstT>(row.key);
            }
        }
    }
};

void WriteCaseMapKeyColumn(DataChunk &chunk, idx_t col_idx, const SubtreeMultiAggKeyOutput &k,
                           const int64_t *src_vals, const uint8_t *src_nulls,
                           size_t start, idx_t count) {
    auto &vec = chunk.data[col_idx];
    if (k.output_type.id() == LogicalTypeId::VARCHAR) {
        auto *dst = FlatVector::GetData<string_t>(vec);
        auto &validity = FlatVector::Validity(vec);
        const bool t_null = k.case_true_val.IsNull();
        const bool f_null = k.case_false_val.IsNull();
        const string t_str = t_null ? string() : StringValue::Get(k.case_true_val);
        const string f_str = f_null ? string() : StringValue::Get(k.case_false_val);
        for (idx_t r = 0; r < count; ++r) {
            const size_t idx = start + static_cast<size_t>(r);
            const bool is_true = (!src_nulls || src_nulls[idx] == 0u) && src_vals[idx] != 0LL;
            if (is_true) {
                if (t_null) {
                    validity.SetInvalid(r);
                } else {
                    dst[r] = StringVector::AddString(vec, t_str);
                }
            } else {
                if (f_null) {
                    validity.SetInvalid(r);
                } else {
                    dst[r] = StringVector::AddString(vec, f_str);
                }
            }
        }
        return;
    }
    for (idx_t r = 0; r < count; ++r) {
        const size_t idx = start + static_cast<size_t>(r);
        const bool is_true = (!src_nulls || src_nulls[idx] == 0u) && src_vals[idx] != 0LL;
        chunk.SetValue(col_idx, r, is_true ? k.case_true_val : k.case_false_val);
    }
}

void WriteAggColumn(Vector &vec, const SubtreeMultiAggAggOutput &a,
                    const uint64_t *lo, const int64_t *hi, const int64_t *cnt,
                    size_t start, idx_t count) {
    auto &validity = FlatVector::Validity(vec);
    const auto kind = a.gpu_agg.kind;
    const auto out_tid = a.output_type.id();

    if (kind == MA_AGG_COUNT_STAR || kind == MA_AGG_COUNT_NONNULL ||
        kind == MA_AGG_COUNT_DISTINCT_I64) {
        auto *dst = FlatVector::GetData<int64_t>(vec);
        for (idx_t r = 0; r < count; ++r) {
            dst[r] = static_cast<int64_t>(lo[start + static_cast<size_t>(r)]);
        }
        return;
    }

    if (kind == MA_AGG_SUM_COND_COUNT || kind == MA_AGG_SUM_I64) {
        const bool null_if_empty = (kind == MA_AGG_SUM_I64) || a.null_on_empty;
        const bool use_hi = (kind == MA_AGG_SUM_I64) && (hi != nullptr);
        if (out_tid == LogicalTypeId::HUGEINT) {
            auto *dst = FlatVector::GetData<hugeint_t>(vec);
            for (idx_t r = 0; r < count; ++r) {
                const size_t idx = start + static_cast<size_t>(r);
                if (null_if_empty && cnt[idx] == 0) {
                    validity.SetInvalid(r);
                    dst[r] = hugeint_t(0);
                } else {
                    dst[r].lower = lo[idx];
                    dst[r].upper = use_hi ? hi[idx] : 0LL;
                }
            }
        } else {
            auto *dst = FlatVector::GetData<int64_t>(vec);
            for (idx_t r = 0; r < count; ++r) {
                const size_t idx = start + static_cast<size_t>(r);
                if (null_if_empty && cnt[idx] == 0) {
                    validity.SetInvalid(r);
                    dst[r] = 0LL;
                } else {
                    dst[r] = static_cast<int64_t>(lo[idx]);
                }
            }
        }
        return;
    }

    if (kind == MA_AGG_AVG_I64) {
        auto *dst = FlatVector::GetData<double>(vec);
        for (idx_t r = 0; r < count; ++r) {
            const size_t idx = start + static_cast<size_t>(r);
            if (cnt[idx] == 0) {
                validity.SetInvalid(r);
                dst[r] = 0.0;
            } else {
                const int64_t h = hi ? hi[idx] : 0LL;
                const unsigned __int128 u128 =
                    (static_cast<unsigned __int128>(static_cast<uint64_t>(h)) << 64) |
                    static_cast<unsigned __int128>(lo[idx]);
                const __int128 s128 = static_cast<__int128>(u128);
                dst[r] = static_cast<double>(s128) / static_cast<double>(cnt[idx]);
            }
        }
        return;
    }

    if (kind == MA_AGG_MIN_I64 || kind == MA_AGG_MAX_I64) {
        const WriteMinMaxOp op = {vec, lo, cnt, a.compress_integral, a.compress_min_val, start,
                                  count};
        DispatchFixedOutputType(out_tid, op, "FragmentSubtreeMultiAgg MIN/MAX");
        return;
    }

    throw InternalException("Unsupported aggregate kind in FragmentSubtreeMultiAgg");
}

void EmitTopNChunk(const FragmentSubtreeMultiAggSpec &spec, const SubtreeMaterializedResult &res,
                   size_t start, idx_t count, DataChunk &chunk) {
    chunk.SetCardinality(count);
    for (idx_t c = 0; c < spec.topn_outputs.size(); ++c) {
        const auto &slot = spec.topn_outputs[c];
        auto &vec = chunk.data[c];
        if (slot.is_count) {
            auto *dst = FlatVector::GetData<int64_t>(vec);
            for (idx_t r = 0; r < count; ++r) {
                dst[r] = static_cast<int64_t>(res.topn_rows[start + static_cast<size_t>(r)].count);
            }
            continue;
        }
        const WriteTopNKeyOp op = {vec, res.topn_rows, slot.compress_integral,
                                   slot.compress_min_val, start, count};
        DispatchFixedOutputType(slot.output_type.id(), op, "FragmentSubtreeMultiAgg Top-N key");
    }
}

void EmitMultiAggChunk(const FragmentSubtreeMultiAggSpec &spec,
                       const SubtreeMaterializedResult &res,
                       size_t start, idx_t count, DataChunk &chunk) {
    chunk.SetCardinality(count);
    const size_t stride = res.col_stride;
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();

    for (size_t k = 0; k < nk; ++k) {
        const auto &ks = spec.keys[k];
        const int64_t *kvals = res.keys_buf.get() + k * stride;
        const uint8_t *knulls = res.key_nulls_buf.get() + k * stride;
        if (ks.wrapper_kind == SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
            WriteCaseMapKeyColumn(chunk, static_cast<idx_t>(k), ks, kvals, knulls, start, count);
        } else {
            const WriteIntegralScalarOp op = {
                chunk.data[k], kvals, knulls,
                ks.wrapper_kind == SubtreeMultiAggKeyWrapperKind::COMPRESS_INTEGRAL,
                ks.compress_min_val, start, count};
            DispatchFixedOutputType(ks.output_type.id(), op, "FragmentSubtreeMultiAgg key");
        }
    }
    for (size_t a = 0; a < na; ++a) {
        const uint64_t *lo = res.agg_lo_buf.get() + a * stride;
        const int64_t *hi = res.agg_hi_buf ? (res.agg_hi_buf.get() + a * stride) : nullptr;
        const int64_t *cnt = res.agg_cnt_buf.get() + a * stride;
        WriteAggColumn(chunk.data[nk + a], spec.aggs[a], lo, hi, cnt, start, count);
    }
}

void MaterializeResultIntoCollection(ClientContext &ctx,
                                     const FragmentSubtreeMultiAggSpec &spec,
                                     const SubtreeMaterializedResult &res,
                                     ColumnDataCollection &out_collection) {
    if (res.num_rows == 0) {
        return;
    }
    DataChunk out_chunk;
    out_chunk.Initialize(ctx, out_collection.Types());
    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);

    for (size_t pos = 0; pos < res.num_rows;) {
        const idx_t batch = static_cast<idx_t>(
            std::min<size_t>(static_cast<size_t>(STANDARD_VECTOR_SIZE), res.num_rows - pos));
        out_chunk.Reset();
        if (res.is_topn_result) {
            EmitTopNChunk(spec, res, pos, batch, out_chunk);
        } else {
            EmitMultiAggChunk(spec, res, pos, batch, out_chunk);
        }
        out_collection.Append(append_state, out_chunk);
        pos += static_cast<size_t>(batch);
    }
}

// ============================================================================
// 4b. Parallel Radix-Partitioned Flat Open-Addressing CPU Fallback Executor
//     (Zero std::unordered_map; multi-threaded buffered .tzdb / DuckDB scan)
// ============================================================================

inline uint64_t HashCpuGroupKey64(int64_t k0, int64_t k1, uint8_t null_mask) {
    uint64_t h = static_cast<uint64_t>(k0) * 0x9E3779B97F4A7C15ULL;
    h ^= (static_cast<uint64_t>(k1) + 0xBF58476D1CE4E5B9ULL) + (h << 6u) + (h >> 2u);
    h ^= static_cast<uint64_t>(null_mask) * 0x94D049BB133111EBULL;
    h ^= h >> 30u;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27u;
    return h ? h : 1ULL;
}

inline int64_t ReadTzdbFixedRawI64(const uint8_t *vals, LogicalTypeId tid, uint32_t r) {
    switch (tid) {
    case LogicalTypeId::TINYINT:
        return static_cast<int64_t>(reinterpret_cast<const int8_t *>(vals)[r]);
    case LogicalTypeId::SMALLINT:
        return static_cast<int64_t>(reinterpret_cast<const int16_t *>(vals)[r]);
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
        return static_cast<int64_t>(reinterpret_cast<const int32_t *>(vals)[r]);
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        return reinterpret_cast<const int64_t *>(vals)[r];
    case LogicalTypeId::UTINYINT:
        return static_cast<int64_t>(vals[r]);
    case LogicalTypeId::USMALLINT:
        return static_cast<int64_t>(reinterpret_cast<const uint16_t *>(vals)[r]);
    case LogicalTypeId::UINTEGER:
        return static_cast<int64_t>(reinterpret_cast<const uint32_t *>(vals)[r]);
    default:
        return 0LL;
    }
}

inline void CompactDistinctVec(std::vector<int64_t> &v) {
    if (v.size() <= 1u) {
        return;
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

struct FlatUngroupedAcc {
    uint64_t rows;
    uint64_t lo[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    int64_t hi[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    int64_t cnt[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    std::vector<std::vector<int64_t>> distinct_vals;

    FlatUngroupedAcc() : rows(0ULL) {
        std::memset(lo, 0, sizeof(lo));
        std::memset(hi, 0, sizeof(hi));
        std::memset(cnt, 0, sizeof(cnt));
    }

    void Init(const FragmentSubtreeMultiAggSpec &spec, size_t num_dist) {
        rows = 0ULL;
        for (size_t a = 0; a < spec.aggs.size(); ++a) {
            hi[a] = 0LL;
            cnt[a] = 0LL;
            if (spec.aggs[a].gpu_agg.kind == MA_AGG_MIN_I64) {
                lo[a] = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            } else if (spec.aggs[a].gpu_agg.kind == MA_AGG_MAX_I64) {
                lo[a] = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
            } else {
                lo[a] = 0ULL;
            }
        }
        distinct_vals.assign(num_dist, std::vector<int64_t>());
    }

    void UpdateRow(const FragmentSubtreeMultiAggSpec &spec, const int *agg_dist_idx,
                   uint8_t agg_valid_mask, const int64_t *agg_raw) {
        ++rows;
        const size_t na = spec.aggs.size();
        for (size_t a = 0; a < na; ++a) {
            const auto &as = spec.aggs[a].gpu_agg;
            if (as.kind == MA_AGG_COUNT_STAR || (agg_valid_mask & (1u << a)) == 0u) {
                continue;
            }
            const int64_t raw = agg_raw[a];
            switch (as.kind) {
            case MA_AGG_COUNT_NONNULL:
                lo[a]++;
                break;
            case MA_AGG_SUM_I64:
            case MA_AGG_AVG_I64:
                AddI128Host(lo[a], hi[a], raw);
                cnt[a]++;
                break;
            case MA_AGG_MIN_I64: {
                const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
                if (cnt[a] == 0 || tv < static_cast<int64_t>(lo[a])) {
                    lo[a] = static_cast<uint64_t>(tv);
                }
                cnt[a]++;
                break;
            }
            case MA_AGG_MAX_I64: {
                const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
                if (cnt[a] == 0 || tv > static_cast<int64_t>(lo[a])) {
                    lo[a] = static_cast<uint64_t>(tv);
                }
                cnt[a]++;
                break;
            }
            case MA_AGG_SUM_COND_COUNT:
                if (EvalPredHost(raw, as.aux_op, as.aux_val)) {
                    lo[a]++;
                }
                break;
            case MA_AGG_COUNT_DISTINCT_I64: {
                std::vector<int64_t> &dv = distinct_vals[static_cast<size_t>(agg_dist_idx[a])];
                if (dv.size() >= 4096u && dv.size() == dv.capacity()) {
                    CompactDistinctVec(dv);
                }
                dv.push_back(raw);
                break;
            }
            default:
                break;
            }
        }
    }

    void MergeFrom(const FlatUngroupedAcc &other, const FragmentSubtreeMultiAggSpec &spec,
                   const int *agg_dist_idx) {
        rows += other.rows;
        const size_t na = spec.aggs.size();
        for (size_t a = 0; a < na; ++a) {
            switch (spec.aggs[a].gpu_agg.kind) {
            case MA_AGG_COUNT_NONNULL:
            case MA_AGG_SUM_COND_COUNT:
                lo[a] += other.lo[a];
                break;
            case MA_AGG_SUM_I64:
            case MA_AGG_AVG_I64:
                if (other.cnt[a] > 0) {
                    if (cnt[a] == 0) {
                        lo[a] = other.lo[a];
                        hi[a] = other.hi[a];
                    } else {
                        AddI128PairHost(lo[a], hi[a], other.lo[a], other.hi[a]);
                    }
                    cnt[a] += other.cnt[a];
                }
                break;
            case MA_AGG_MIN_I64:
                if (other.cnt[a] > 0) {
                    if (cnt[a] == 0 || static_cast<int64_t>(other.lo[a]) < static_cast<int64_t>(lo[a])) {
                        lo[a] = other.lo[a];
                    }
                    cnt[a] += other.cnt[a];
                }
                break;
            case MA_AGG_MAX_I64:
                if (other.cnt[a] > 0) {
                    if (cnt[a] == 0 || static_cast<int64_t>(other.lo[a]) > static_cast<int64_t>(lo[a])) {
                        lo[a] = other.lo[a];
                    }
                    cnt[a] += other.cnt[a];
                }
                break;
            case MA_AGG_COUNT_DISTINCT_I64: {
                const size_t ds = static_cast<size_t>(agg_dist_idx[a]);
                std::vector<int64_t> &dv = distinct_vals[ds];
                const std::vector<int64_t> &ov = other.distinct_vals[ds];
                dv.insert(dv.end(), ov.begin(), ov.end());
                break;
            }
            default:
                break;
            }
        }
    }
};

struct FlatKeySlot {
    uint64_t hash; // 0 == empty
    int64_t k0;
    int64_t k1;
    uint32_t acc_idx;
    uint8_t null_mask;
    uint8_t _pad[3];

    FlatKeySlot() : hash(0ULL), k0(0LL), k1(0LL), acc_idx(0u), null_mask(0u) {
        _pad[0] = 0u;
        _pad[1] = 0u;
        _pad[2] = 0u;
    }
};

// Contiguous linear-probing hash table storing keys & dense accumulators with zero per-key mallocs.
struct FlatCpuGroupTable {
    size_t nk;
    size_t na;
    size_t num_dist;
    bool needs_hi;
    std::vector<FlatKeySlot> slots;
    std::vector<uint64_t> group_hashes;
    std::vector<int64_t> key0;
    std::vector<int64_t> key1;
    std::vector<uint8_t> key_null_mask;
    std::vector<uint64_t> rows;
    std::vector<uint64_t> agg_lo;
    std::vector<int64_t> agg_hi;
    std::vector<int64_t> agg_cnt;
    std::vector<std::vector<int64_t>> distinct_vals;

    FlatCpuGroupTable() : nk(0u), na(0u), num_dist(0u), needs_hi(false) {}

    void Init(size_t nk_p, size_t na_p, size_t num_dist_p, bool needs_hi_p,
              size_t init_cap = 256u) {
        nk = nk_p;
        na = na_p;
        num_dist = num_dist_p;
        needs_hi = needs_hi_p;
        size_t cap = 64u;
        while (cap < init_cap) {
            cap <<= 1u;
        }
        slots.assign(cap, FlatKeySlot());
        group_hashes.clear();
        key0.clear();
        key1.clear();
        key_null_mask.clear();
        rows.clear();
        agg_lo.clear();
        agg_hi.clear();
        agg_cnt.clear();
        distinct_vals.clear();
    }

    size_t num_groups() const { return rows.size(); }

    void Rehash(size_t new_cap) {
        std::vector<FlatKeySlot> next(new_cap, FlatKeySlot());
        const size_t mask = new_cap - 1u;
        for (size_t i = 0; i < slots.size(); ++i) {
            const FlatKeySlot &s = slots[i];
            if (s.hash == 0ULL) {
                continue;
            }
            size_t pos = static_cast<size_t>(s.hash) & mask;
            while (next[pos].hash != 0ULL) {
                pos = (pos + 1u) & mask;
            }
            next[pos] = s;
        }
        slots.swap(next);
    }

    uint32_t FindOrInsert(uint64_t h, int64_t k0, int64_t k1, uint8_t null_mask,
                          const FragmentSubtreeMultiAggSpec &spec) {
        if ((rows.size() + 1u) * 5u >= slots.size() * 3u) {
            Rehash(slots.size() * 2u);
        }
        const size_t mask = slots.size() - 1u;
        size_t pos = static_cast<size_t>(h) & mask;
        for (;;) {
            FlatKeySlot &s = slots[pos];
            if (s.hash == 0ULL) {
                const uint32_t idx = static_cast<uint32_t>(rows.size());
                s.hash = h;
                s.k0 = k0;
                s.k1 = k1;
                s.acc_idx = idx;
                s.null_mask = null_mask;
                group_hashes.push_back(h);
                key0.push_back(k0);
                if (nk == 2u) {
                    key1.push_back(k1);
                }
                key_null_mask.push_back(null_mask);
                rows.push_back(0ULL);
                for (size_t a = 0; a < na; ++a) {
                    const int32_t kind = spec.aggs[a].gpu_agg.kind;
                    if (kind == MA_AGG_MIN_I64) {
                        agg_lo.push_back(static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
                    } else if (kind == MA_AGG_MAX_I64) {
                        agg_lo.push_back(static_cast<uint64_t>(std::numeric_limits<int64_t>::min()));
                    } else {
                        agg_lo.push_back(0ULL);
                    }
                    if (needs_hi) {
                        agg_hi.push_back(0LL);
                    }
                    agg_cnt.push_back(0LL);
                }
                for (size_t d = 0; d < num_dist; ++d) {
                    distinct_vals.emplace_back();
                }
                return idx;
            }
            if (s.hash == h && s.k0 == k0 && s.k1 == k1 && s.null_mask == null_mask) {
                return s.acc_idx;
            }
            pos = (pos + 1u) & mask;
        }
    }

    void UpdateGroup(uint32_t g, const FragmentSubtreeMultiAggSpec &spec, const int *agg_dist_idx,
                     uint8_t agg_valid_mask, const int64_t *agg_raw) {
        rows[g]++;
        if (na == 0u) {
            return;
        }
        const size_t base = static_cast<size_t>(g) * na;
        for (size_t a = 0; a < na; ++a) {
            const auto &as = spec.aggs[a].gpu_agg;
            if (as.kind == MA_AGG_COUNT_STAR || (agg_valid_mask & (1u << a)) == 0u) {
                continue;
            }
            const int64_t raw = agg_raw[a];
            const size_t slot = base + a;
            switch (as.kind) {
            case MA_AGG_COUNT_NONNULL:
                agg_lo[slot]++;
                break;
            case MA_AGG_SUM_I64:
            case MA_AGG_AVG_I64:
                AddI128Host(agg_lo[slot], agg_hi[slot], raw);
                agg_cnt[slot]++;
                break;
            case MA_AGG_MIN_I64: {
                const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
                if (agg_cnt[slot] == 0 || tv < static_cast<int64_t>(agg_lo[slot])) {
                    agg_lo[slot] = static_cast<uint64_t>(tv);
                }
                agg_cnt[slot]++;
                break;
            }
            case MA_AGG_MAX_I64: {
                const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
                if (agg_cnt[slot] == 0 || tv > static_cast<int64_t>(agg_lo[slot])) {
                    agg_lo[slot] = static_cast<uint64_t>(tv);
                }
                agg_cnt[slot]++;
                break;
            }
            case MA_AGG_SUM_COND_COUNT:
                if (EvalPredHost(raw, as.aux_op, as.aux_val)) {
                    agg_lo[slot]++;
                }
                break;
            case MA_AGG_COUNT_DISTINCT_I64: {
                std::vector<int64_t> &dv =
                    distinct_vals[static_cast<size_t>(g) * num_dist +
                                  static_cast<size_t>(agg_dist_idx[a])];
                if (dv.size() >= 4096u && dv.size() == dv.capacity()) {
                    CompactDistinctVec(dv);
                }
                dv.push_back(raw);
                break;
            }
            default:
                break;
            }
        }
    }

    void MergePartialGroup(const FlatCpuGroupTable &src, uint32_t sg,
                           const FragmentSubtreeMultiAggSpec &spec, const int *agg_dist_idx) {
        const int64_t k0 = src.key0[sg];
        const int64_t k1 = (nk == 2u) ? src.key1[sg] : 0LL;
        const uint8_t nm = src.key_null_mask[sg];
        const uint32_t dg = FindOrInsert(src.group_hashes[sg], k0, k1, nm, spec);
        rows[dg] += src.rows[sg];
        if (na == 0u) {
            return;
        }
        const size_t sbase = static_cast<size_t>(sg) * na;
        const size_t dbase = static_cast<size_t>(dg) * na;
        for (size_t a = 0; a < na; ++a) {
            const size_t ss = sbase + a;
            const size_t ds = dbase + a;
            switch (spec.aggs[a].gpu_agg.kind) {
            case MA_AGG_COUNT_NONNULL:
            case MA_AGG_SUM_COND_COUNT:
                agg_lo[ds] += src.agg_lo[ss];
                break;
            case MA_AGG_SUM_I64:
            case MA_AGG_AVG_I64:
                if (src.agg_cnt[ss] > 0) {
                    if (agg_cnt[ds] == 0) {
                        agg_lo[ds] = src.agg_lo[ss];
                        agg_hi[ds] = src.agg_hi[ss];
                    } else {
                        AddI128PairHost(agg_lo[ds], agg_hi[ds], src.agg_lo[ss], src.agg_hi[ss]);
                    }
                    agg_cnt[ds] += src.agg_cnt[ss];
                }
                break;
            case MA_AGG_MIN_I64:
                if (src.agg_cnt[ss] > 0) {
                    if (agg_cnt[ds] == 0 ||
                        static_cast<int64_t>(src.agg_lo[ss]) < static_cast<int64_t>(agg_lo[ds])) {
                        agg_lo[ds] = src.agg_lo[ss];
                    }
                    agg_cnt[ds] += src.agg_cnt[ss];
                }
                break;
            case MA_AGG_MAX_I64:
                if (src.agg_cnt[ss] > 0) {
                    if (agg_cnt[ds] == 0 ||
                        static_cast<int64_t>(src.agg_lo[ss]) > static_cast<int64_t>(agg_lo[ds])) {
                        agg_lo[ds] = src.agg_lo[ss];
                    }
                    agg_cnt[ds] += src.agg_cnt[ss];
                }
                break;
            case MA_AGG_COUNT_DISTINCT_I64: {
                const size_t dslot = static_cast<size_t>(agg_dist_idx[a]);
                std::vector<int64_t> &dv = distinct_vals[static_cast<size_t>(dg) * num_dist + dslot];
                const std::vector<int64_t> &sv =
                    src.distinct_vals[static_cast<size_t>(sg) * num_dist + dslot];
                dv.insert(dv.end(), sv.begin(), sv.end());
                if (dv.size() >= 4096u) {
                    CompactDistinctVec(dv);
                }
                break;
            }
            default:
                break;
            }
        }
    }

    void FinalizeDistincts(const FragmentSubtreeMultiAggSpec &spec, const int *agg_dist_idx) {
        if (num_dist == 0u) {
            return;
        }
        const size_t G = rows.size();
        for (size_t g = 0; g < G; ++g) {
            const size_t abase = g * na;
            const size_t dbase = g * num_dist;
            for (size_t a = 0; a < na; ++a) {
                if (spec.aggs[a].gpu_agg.kind == MA_AGG_COUNT_DISTINCT_I64) {
                    std::vector<int64_t> &dv = distinct_vals[dbase + static_cast<size_t>(agg_dist_idx[a])];
                    CompactDistinctVec(dv);
                    const uint64_t dc = static_cast<uint64_t>(dv.size());
                    agg_lo[abase + a] = dc;
                    agg_cnt[abase + a] = static_cast<int64_t>(dc);
                    std::vector<int64_t>().swap(dv);
                }
            }
        }
        std::vector<std::vector<int64_t>>().swap(distinct_vals);
    }
};

struct SpillPartition {
    std::vector<uint64_t> hashes;
    std::vector<int64_t> k0s;
    std::vector<int64_t> k1s;
    std::vector<uint8_t> null_masks;
    std::vector<uint8_t> agg_valid_masks;
    std::vector<int64_t> agg_raw_vals;

    void ClearAndFree() {
        std::vector<uint64_t>().swap(hashes);
        std::vector<int64_t>().swap(k0s);
        std::vector<int64_t>().swap(k1s);
        std::vector<uint8_t>().swap(null_masks);
        std::vector<uint8_t>().swap(agg_valid_masks);
        std::vector<int64_t>().swap(agg_raw_vals);
    }
};

void EmitFlatTableIntoCollection(ClientContext &ctx, const FragmentSubtreeMultiAggSpec &spec,
                                 const FlatCpuGroupTable &tbl,
                                 ColumnDataCollection &out_collection) {
    const size_t G = tbl.num_groups();
    if (G == 0u) {
        return;
    }
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();

    DataChunk out_chunk;
    out_chunk.Initialize(ctx, out_collection.Types());
    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);

    std::vector<int64_t> b_keys(nk * static_cast<size_t>(STANDARD_VECTOR_SIZE));
    std::vector<uint8_t> b_knulls(nk * static_cast<size_t>(STANDARD_VECTOR_SIZE));
    std::vector<uint64_t> b_lo(na * static_cast<size_t>(STANDARD_VECTOR_SIZE));
    std::vector<int64_t> b_hi(na * static_cast<size_t>(STANDARD_VECTOR_SIZE));
    std::vector<int64_t> b_cnt(na * static_cast<size_t>(STANDARD_VECTOR_SIZE));

    for (size_t pos = 0; pos < G;) {
        const size_t batch = std::min<size_t>(static_cast<size_t>(STANDARD_VECTOR_SIZE), G - pos);
        for (size_t r = 0; r < batch; ++r) {
            const size_t g = pos + r;
            if (nk >= 1u) {
                b_keys[r] = tbl.key0[g];
                b_knulls[r] = (tbl.key_null_mask[g] & 1u) ? 1u : 0u;
            }
            if (nk == 2u) {
                b_keys[batch + r] = tbl.key1[g];
                b_knulls[batch + r] = (tbl.key_null_mask[g] & 2u) ? 1u : 0u;
            }
            const size_t abase = g * na;
            for (size_t a = 0; a < na; ++a) {
                const size_t dst = a * batch + r;
                b_hi[dst] = 0LL;
                switch (spec.aggs[a].gpu_agg.kind) {
                case MA_AGG_COUNT_STAR:
                    b_lo[dst] = tbl.rows[g];
                    b_cnt[dst] = static_cast<int64_t>(tbl.rows[g]);
                    break;
                case MA_AGG_COUNT_NONNULL:
                    b_lo[dst] = tbl.agg_lo[abase + a];
                    b_cnt[dst] = static_cast<int64_t>(tbl.agg_lo[abase + a]);
                    break;
                case MA_AGG_SUM_I64:
                case MA_AGG_AVG_I64:
                    b_lo[dst] = (tbl.agg_cnt[abase + a] > 0) ? tbl.agg_lo[abase + a] : 0ULL;
                    b_hi[dst] = (tbl.agg_cnt[abase + a] > 0 && tbl.needs_hi)
                                    ? tbl.agg_hi[abase + a]
                                    : 0LL;
                    b_cnt[dst] = tbl.agg_cnt[abase + a];
                    break;
                case MA_AGG_MIN_I64:
                case MA_AGG_MAX_I64:
                    b_lo[dst] = (tbl.agg_cnt[abase + a] > 0) ? tbl.agg_lo[abase + a] : 0ULL;
                    b_cnt[dst] = tbl.agg_cnt[abase + a];
                    break;
                case MA_AGG_SUM_COND_COUNT:
                    b_lo[dst] = tbl.agg_lo[abase + a];
                    b_cnt[dst] = static_cast<int64_t>(tbl.rows[g]);
                    break;
                case MA_AGG_COUNT_DISTINCT_I64:
                    b_lo[dst] = tbl.agg_lo[abase + a];
                    b_cnt[dst] = tbl.agg_cnt[abase + a];
                    break;
                default:
                    b_lo[dst] = 0ULL;
                    b_cnt[dst] = 0LL;
                    break;
                }
            }
        }

        out_chunk.Reset();
        out_chunk.SetCardinality(static_cast<idx_t>(batch));
        for (size_t k = 0; k < nk; ++k) {
            const auto &ks = spec.keys[k];
            const int64_t *kvals = b_keys.data() + k * batch;
            const uint8_t *knulls = b_knulls.data() + k * batch;
            if (ks.wrapper_kind == SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
                WriteCaseMapKeyColumn(out_chunk, static_cast<idx_t>(k), ks, kvals, knulls, 0u,
                                      static_cast<idx_t>(batch));
            } else {
                const WriteIntegralScalarOp op = {
                    out_chunk.data[k], kvals, knulls,
                    ks.wrapper_kind == SubtreeMultiAggKeyWrapperKind::COMPRESS_INTEGRAL,
                    ks.compress_min_val, 0u, static_cast<idx_t>(batch)};
                DispatchFixedOutputType(ks.output_type.id(), op,
                                        "FragmentSubtreeMultiAgg CPU key");
            }
        }
        for (size_t a = 0; a < na; ++a) {
            const uint64_t *lo = b_lo.data() + a * batch;
            const int64_t *hi = b_hi.data() + a * batch;
            const int64_t *cnt = b_cnt.data() + a * batch;
            WriteAggColumn(out_chunk.data[nk + a], spec.aggs[a], lo, hi, cnt, 0u,
                           static_cast<idx_t>(batch));
        }
        out_collection.Append(append_state, out_chunk);
        pos += batch;
    }
}

void ExecuteCpuFallbackIntoCollection(ClientContext &ctx, DuckTableEntry &dt,
                                      const FragmentSubtreeMultiAggSpec &spec,
                                      ColumnDataCollection &out_collection) {
    static const size_t kNumPartitions = 64u;
    static const size_t kLocalPreAggCap = 16384u;

    std::unordered_map<uint32_t, idx_t> oid_to_scan;
    vector<StorageIndex> scan_cols;
    vector<LogicalType> scan_types;
    for (size_t i = 0; i < spec.required_cols.size(); ++i) {
        const auto &c = spec.required_cols[i];
        oid_to_scan[c.storage_oid] = scan_cols.size();
        scan_cols.emplace_back(c.storage_oid);
        scan_types.push_back(c.logical_type);
    }
    const bool pure_count_star = scan_cols.empty();
    if (pure_count_star) {
        const auto &c0 = dt.GetColumn(LogicalIndex(0));
        scan_cols.emplace_back(c0.StorageOid());
        scan_types.push_back(c0.GetType());
    }

    const size_t nf = spec.filters.size();
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();

    vector<idx_t> filt_cidx(nf);
    vector<idx_t> key_cidx(nk);
    vector<idx_t> agg_cidx(na, 0);
    int agg_dist_idx[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    size_t agg_input_slot[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    size_t num_dist = 0u;
    size_t num_agg_inputs = 0u;
    bool needs_hi = false;
    for (size_t f = 0; f < nf; ++f) {
        filt_cidx[f] = oid_to_scan[spec.filters[f].col_id];
    }
    for (size_t k = 0; k < nk; ++k) {
        key_cidx[k] = oid_to_scan[spec.keys[k].gpu_key.col_id];
    }
    for (size_t a = 0; a < na; ++a) {
        agg_dist_idx[a] = -1;
        agg_input_slot[a] = 0u;
        const int32_t kind = spec.aggs[a].gpu_agg.kind;
        if (kind != MA_AGG_COUNT_STAR) {
            agg_cidx[a] = oid_to_scan[spec.aggs[a].gpu_agg.col_id];
            agg_input_slot[a] = num_agg_inputs++;
        }
        if (kind == MA_AGG_COUNT_DISTINCT_I64) {
            agg_dist_idx[a] = static_cast<int>(num_dist++);
        }
        if (kind == MA_AGG_SUM_I64 || kind == MA_AGG_AVG_I64) {
            needs_hi = true;
        }
    }

    std::shared_ptr<TzdbTableHandle> tz_cpu = FindTzdbForDuckTable(ctx, dt);
    if (tz_cpu) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz_cpu->transport_kind()));
    }

    // Ultra-fast O(1) path for unfiltered ungrouped COUNT(*) over `.tzdb`.
    if (tz_cpu && pure_count_star && nf == 0u && nk == 0u) {
        bool all_cstar = true;
        for (size_t a = 0; a < na; ++a) {
            if (spec.aggs[a].gpu_agg.kind != MA_AGG_COUNT_STAR) {
                all_cstar = false;
                break;
            }
        }
        if (all_cstar) {
            SubtreeMaterializedResult res;
            res.used_gpu = false;
            res.is_topn_result = false;
            res.num_rows = 1u;
            res.col_stride = 1u;
            if (na > 0u) {
                res.agg_lo_buf.reset(new uint64_t[na]);
                res.agg_hi_buf.reset(new int64_t[na]);
                res.agg_cnt_buf.reset(new int64_t[na]);
                const uint64_t nrows = tz_cpu->total_rows();
                for (size_t a = 0; a < na; ++a) {
                    res.agg_lo_buf[a] = nrows;
                    res.agg_hi_buf[a] = 0LL;
                    res.agg_cnt_buf[a] = static_cast<int64_t>(nrows);
                }
            }
            MaterializeResultIntoCollection(ctx, spec, res, out_collection);
            return;
        }
    }

    const idx_t hw = idx_t(TaskScheduler::GetScheduler(ctx).NumberOfThreads());
    const uint64_t est_rows =
        tz_cpu ? tz_cpu->total_rows() : std::max<uint64_t>(1ULL, spec.expected_row_count);
    const uint64_t row_cap = std::max<uint64_t>(1ULL, est_rows / 16384ULL);
    size_t nw = static_cast<size_t>(
        std::max<idx_t>(1, std::min<idx_t>(16, std::min<idx_t>(hw, static_cast<idx_t>(row_cap)))));
    if (tz_cpu && tz_cpu->rg_count() > 0u && nw > tz_cpu->rg_count()) {
        nw = tz_cpu->rg_count();
    }
    if (nw == 0u) {
        nw = 1u;
    }

    struct WorkerState {
        FlatUngroupedAcc ungrouped;
        FlatCpuGroupTable local_ht;
        bool spilled;
        SpillPartition spills[kNumPartitions];

        WorkerState() : spilled(false) {}
    };

    std::vector<WorkerState> workers(nw);
    for (size_t w = 0; w < nw; ++w) {
        if (nk == 0u) {
            workers[w].ungrouped.Init(spec, num_dist);
        } else {
            workers[w].local_ht.Init(nk, na, num_dist, needs_hi, 256u);
        }
    }

    auto ingest_row = [&](WorkerState &ws, int64_t k0, int64_t k1, uint8_t null_mask,
                          uint8_t agg_valid_mask, const int64_t *agg_raw) {
        if (nk == 0u) {
            ws.ungrouped.UpdateRow(spec, agg_dist_idx, agg_valid_mask, agg_raw);
            return;
        }
        const uint64_t h = HashCpuGroupKey64(k0, k1, null_mask);
        if (!ws.spilled) {
            const uint32_t g = ws.local_ht.FindOrInsert(h, k0, k1, null_mask, spec);
            ws.local_ht.UpdateGroup(g, spec, agg_dist_idx, agg_valid_mask, agg_raw);
            if (ws.local_ht.num_groups() >= kLocalPreAggCap) {
                ws.spilled = true;
            }
            return;
        }
        const size_t p = static_cast<size_t>((h >> 58u) & (kNumPartitions - 1u));
        SpillPartition &sp = ws.spills[p];
        sp.hashes.push_back(h);
        sp.k0s.push_back(k0);
        if (nk == 2u) {
            sp.k1s.push_back(k1);
        }
        sp.null_masks.push_back(null_mask);
        if (num_agg_inputs > 0u) {
            sp.agg_valid_masks.push_back(agg_valid_mask);
            for (size_t a = 0; a < na; ++a) {
                if (spec.aggs[a].gpu_agg.kind != MA_AGG_COUNT_STAR) {
                    sp.agg_raw_vals.push_back(agg_raw[a]);
                }
            }
        }
    };

    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::exception_ptr first_err;
    auto record_error = [&]() {
        if (!failed.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(err_mu);
            first_err = std::current_exception();
        }
    };

    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();

    if (tz_cpu) {
        std::atomic<uint32_t> next_rg(0u);
        const uint32_t total_rgs = tz_cpu->rg_count();

        auto tz_scan_worker = [&](size_t wid) {
            tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
            WorkerState &ws = workers[wid];
            try {
                const size_t nc = scan_cols.size();
                struct TzColScratch {
                    bool all_null;
                    bool all_valid;
                    std::vector<uint8_t> vals;
                    std::vector<uint64_t> valid_bits;
                    TzColScratch() : all_null(false), all_valid(true) {}
                };
                std::vector<TzColScratch> cbufs(nc);
                std::vector<uint8_t> comp_buf;
                std::vector<uint64_t> comp_offs;
                std::vector<uint8_t> zstd_inner;

                while (!failed.load(std::memory_order_relaxed)) {
                    if (ctx.interrupted) {
                        throw InterruptException();
                    }
                    const uint32_t rg = next_rg.fetch_add(1u, std::memory_order_relaxed);
                    if (rg >= total_rgs) {
                        break;
                    }
                    const uint32_t rg_rows = tz_cpu->row_count(rg);
                    if (rg_rows == 0u) {
                        continue;
                    }
                    for (size_t c = 0; c < nc; ++c) {
                        const uint32_t cidx = static_cast<uint32_t>(scan_cols[c].GetPrimaryIndex());
                        const TzdbColSchema &sc = tz_cpu->col_schema(cidx);
                        const TzdbChunkDesc &cd = tz_cpu->chunk(cidx, rg);
                        TzColScratch &cs = cbufs[c];
                        if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
                            cs.all_null = true;
                            cs.all_valid = false;
                            continue;
                        }
                        cs.all_null = false;
                        cs.all_valid = (cd.validity_mode == TZDB_VAL_ALL_VALID);
                        cs.vals.resize(static_cast<size_t>(rg_rows) * sc.type_width);
                        uint64_t *vptr = nullptr;
                        if (!cs.all_valid) {
                            cs.valid_bits.assign((rg_rows + 63u) / 64u, 0ULL);
                            vptr = cs.valid_bits.empty() ? nullptr : cs.valid_bits.data();
                        }
                        std::string err;
                        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
                            if (!tz_cpu->DecodeFixedRgCpu(cidx, rg, cs.vals.data(), vptr, err,
                                                          /*prefer_direct=*/false,
                                                          /*allow_parallel_blocks=*/false)) {
                                throw InvalidInputException(
                                    "subtree cpu fallback tzdb ref decode failed: %s", err.c_str());
                            }
                        } else {
                            if (!tz_cpu->ReadColumnChunks(cidx, &rg, 1u, comp_buf, comp_offs, err,
                                                          /*prefer_direct=*/false)) {
                                throw IOException("subtree cpu fallback tzdb read failed: %s",
                                                  err.c_str());
                            }
                            const uint8_t *src =
                                (cd.compressed_bytes > 0u) ? (comp_buf.data() + comp_offs[0])
                                                           : nullptr;
                            if (!DecodeTzdbFixedChunkCpu(cd, sc, src, cs.vals.data(), vptr, err,
                                                         /*allow_parallel_blocks=*/false,
                                                         &zstd_inner)) {
                                throw InvalidInputException(
                                    "subtree cpu fallback tzdb decode failed: %s", err.c_str());
                            }
                        }
                    }

                    auto col_is_null = [&](size_t ci, uint32_t r) -> bool {
                        const TzColScratch &cs = cbufs[ci];
                        if (cs.all_valid) return false;
                        if (cs.all_null) return true;
                        return (((cs.valid_bits[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL);
                    };

                    int64_t agg_raw[TQEX_GPU_MULTI_AGG_MAX_AGGS] = {};
                    for (uint32_t r = 0u; r < rg_rows; ++r) {
                        bool pass = true;
                        for (size_t f = 0; f < nf; ++f) {
                            const size_t ci = static_cast<size_t>(filt_cidx[f]);
                            const bool is_null = col_is_null(ci, r);
                            const int32_t op = spec.filters[f].pred_op;
                            if (op == MA_PRED_IS_NULL) {
                                if (!is_null) {
                                    pass = false;
                                    break;
                                }
                                continue;
                            }
                            if (op == MA_PRED_IS_NOT_NULL) {
                                if (is_null) {
                                    pass = false;
                                    break;
                                }
                                continue;
                            }
                            if (is_null) {
                                pass = false;
                                break;
                            }
                            const int64_t v =
                                ReadTzdbFixedRawI64(cbufs[ci].vals.data(), scan_types[ci].id(), r);
                            if (!EvalPredHost(v, op, spec.filters[f].val)) {
                                pass = false;
                                break;
                            }
                        }
                        if (!pass) {
                            continue;
                        }

                        int64_t k0 = 0LL;
                        int64_t k1 = 0LL;
                        uint8_t null_mask = 0u;
                        for (size_t k = 0; k < nk; ++k) {
                            const size_t ci = static_cast<size_t>(key_cidx[k]);
                            const bool is_null = col_is_null(ci, r);
                            int64_t kv = 0LL;
                            bool out_null = is_null;
                            if (!is_null) {
                                const int64_t raw = ReadTzdbFixedRawI64(
                                    cbufs[ci].vals.data(), scan_types[ci].id(), r);
                                kv = ApplyTransformHost(raw, spec.keys[k].gpu_key.transform,
                                                        spec.keys[k].gpu_key.cmp_val);
                            } else if (spec.keys[k].wrapper_kind ==
                                       SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
                                kv = 0LL;
                                out_null = false;
                            }
                            if (k == 0u) {
                                k0 = kv;
                                if (out_null) null_mask |= 1u;
                            } else {
                                k1 = kv;
                                if (out_null) null_mask |= 2u;
                            }
                        }

                        uint8_t agg_valid_mask = 0u;
                        for (size_t a = 0; a < na; ++a) {
                            if (spec.aggs[a].gpu_agg.kind == MA_AGG_COUNT_STAR) {
                                continue;
                            }
                            const size_t ci = static_cast<size_t>(agg_cidx[a]);
                            if (!col_is_null(ci, r)) {
                                agg_valid_mask |= static_cast<uint8_t>(1u << a);
                                agg_raw[a] = ReadTzdbFixedRawI64(cbufs[ci].vals.data(),
                                                                 scan_types[ci].id(), r);
                            } else {
                                agg_raw[a] = 0LL;
                            }
                        }
                        ingest_row(ws, k0, k1, null_mask, agg_valid_mask, agg_raw);
                    }
                }
            } catch (...) {
                record_error();
            }
        };

        if (nw <= 1u) {
            tz_scan_worker(0u);
        } else {
            vector<std::thread> threads;
            threads.reserve(nw - 1u);
            for (size_t w = 1u; w < nw; ++w) {
                threads.emplace_back(tz_scan_worker, w);
            }
            tz_scan_worker(0u);
            for (size_t w = 0; w < threads.size(); ++w) {
                threads[w].join();
            }
        }
    } else {
        ParallelTableScanState parallel;
        dt.GetStorage().InitializeParallelScan(ctx, parallel);
        auto &tx = DuckTransaction::Get(ctx, dt.catalog);

        auto duck_scan_worker = [&](size_t wid) {
            WorkerState &ws = workers[wid];
            try {
                TableScanState st;
                st.Initialize(scan_cols, &ctx, nullptr);
                DataChunk chunk;
                chunk.Initialize(ctx, scan_types);
                vector<UnifiedVectorFormat> fmts(scan_cols.size());
                int64_t agg_raw[TQEX_GPU_MULTI_AGG_MAX_AGGS] = {};

                while (!failed.load(std::memory_order_relaxed)) {
                    if (ctx.interrupted) {
                        throw InterruptException();
                    }
                    if (!dt.GetStorage().NextParallelScan(ctx, parallel, st)) {
                        break;
                    }
                    for (;;) {
                        chunk.Reset();
                        dt.GetStorage().Scan(tx, chunk, st);
                        const idx_t n = chunk.size();
                        if (n == 0u) {
                            break;
                        }
                        for (idx_t c = 0; c < scan_cols.size(); ++c) {
                            chunk.data[c].ToUnifiedFormat(n, fmts[c]);
                        }
                        for (idx_t row = 0; row < n; ++row) {
                            bool pass = true;
                            for (size_t f = 0; f < nf; ++f) {
                                const idx_t ci = filt_cidx[f];
                                const auto j = fmts[ci].sel->get_index(row);
                                const bool is_null = !fmts[ci].validity.RowIsValid(j);
                                const int32_t op = spec.filters[f].pred_op;
                                if (op == MA_PRED_IS_NULL) {
                                    if (!is_null) {
                                        pass = false;
                                        break;
                                    }
                                    continue;
                                }
                                if (op == MA_PRED_IS_NOT_NULL) {
                                    if (is_null) {
                                        pass = false;
                                        break;
                                    }
                                    continue;
                                }
                                if (is_null) {
                                    pass = false;
                                    break;
                                }
                                const int64_t v =
                                    ReadUnifiedFixedHost(fmts[ci], scan_types[ci].id(), j);
                                if (!EvalPredHost(v, op, spec.filters[f].val)) {
                                    pass = false;
                                    break;
                                }
                            }
                            if (!pass) {
                                continue;
                            }

                            int64_t k0 = 0LL;
                            int64_t k1 = 0LL;
                            uint8_t null_mask = 0u;
                            for (size_t k = 0; k < nk; ++k) {
                                const idx_t ci = key_cidx[k];
                                const auto j = fmts[ci].sel->get_index(row);
                                const bool is_null = !fmts[ci].validity.RowIsValid(j);
                                int64_t kv = 0LL;
                                bool out_null = is_null;
                                if (!is_null) {
                                    const int64_t raw =
                                        ReadUnifiedFixedHost(fmts[ci], scan_types[ci].id(), j);
                                    kv = ApplyTransformHost(raw, spec.keys[k].gpu_key.transform,
                                                            spec.keys[k].gpu_key.cmp_val);
                                } else if (spec.keys[k].wrapper_kind ==
                                           SubtreeMultiAggKeyWrapperKind::CASE_MAP) {
                                    kv = 0LL;
                                    out_null = false;
                                }
                                if (k == 0u) {
                                    k0 = kv;
                                    if (out_null) null_mask |= 1u;
                                } else {
                                    k1 = kv;
                                    if (out_null) null_mask |= 2u;
                                }
                            }

                            uint8_t agg_valid_mask = 0u;
                            for (size_t a = 0; a < na; ++a) {
                                if (spec.aggs[a].gpu_agg.kind == MA_AGG_COUNT_STAR) {
                                    continue;
                                }
                                const idx_t ci = agg_cidx[a];
                                const auto j = fmts[ci].sel->get_index(row);
                                if (fmts[ci].validity.RowIsValid(j)) {
                                    agg_valid_mask |= static_cast<uint8_t>(1u << a);
                                    agg_raw[a] =
                                        ReadUnifiedFixedHost(fmts[ci], scan_types[ci].id(), j);
                                } else {
                                    agg_raw[a] = 0LL;
                                }
                            }
                            ingest_row(ws, k0, k1, null_mask, agg_valid_mask, agg_raw);
                        }
                    }
                }
            } catch (...) {
                record_error();
            }
        };

        if (nw <= 1u) {
            duck_scan_worker(0u);
        } else {
            vector<std::thread> threads;
            threads.reserve(nw - 1u);
            for (size_t w = 1u; w < nw; ++w) {
                threads.emplace_back(duck_scan_worker, w);
            }
            duck_scan_worker(0u);
            for (size_t w = 0; w < threads.size(); ++w) {
                threads[w].join();
            }
        }
    }

    if (failed.load(std::memory_order_acquire) && first_err) {
        std::rethrow_exception(first_err);
    }

    // Ungrouped merge & emit (1 output row).
    if (nk == 0u) {
        FlatUngroupedAcc &merged = workers[0].ungrouped;
        for (size_t w = 1u; w < nw; ++w) {
            merged.MergeFrom(workers[w].ungrouped, spec, agg_dist_idx);
        }
        SubtreeMaterializedResult res;
        res.used_gpu = false;
        res.is_topn_result = false;
        res.num_rows = 1u;
        res.col_stride = 1u;
        if (na > 0u) {
            res.agg_lo_buf.reset(new uint64_t[na]);
            res.agg_hi_buf.reset(new int64_t[na]);
            res.agg_cnt_buf.reset(new int64_t[na]);
            for (size_t a = 0; a < na; ++a) {
                res.agg_hi_buf[a] = 0LL;
                switch (spec.aggs[a].gpu_agg.kind) {
                case MA_AGG_COUNT_STAR:
                    res.agg_lo_buf[a] = merged.rows;
                    res.agg_cnt_buf[a] = static_cast<int64_t>(merged.rows);
                    break;
                case MA_AGG_COUNT_NONNULL:
                    res.agg_lo_buf[a] = merged.lo[a];
                    res.agg_cnt_buf[a] = static_cast<int64_t>(merged.lo[a]);
                    break;
                case MA_AGG_SUM_I64:
                case MA_AGG_AVG_I64:
                    res.agg_lo_buf[a] = (merged.cnt[a] > 0) ? merged.lo[a] : 0ULL;
                    res.agg_hi_buf[a] = (merged.cnt[a] > 0) ? merged.hi[a] : 0LL;
                    res.agg_cnt_buf[a] = merged.cnt[a];
                    break;
                case MA_AGG_MIN_I64:
                case MA_AGG_MAX_I64:
                    res.agg_lo_buf[a] = (merged.cnt[a] > 0) ? merged.lo[a] : 0ULL;
                    res.agg_cnt_buf[a] = merged.cnt[a];
                    break;
                case MA_AGG_SUM_COND_COUNT:
                    res.agg_lo_buf[a] = merged.lo[a];
                    res.agg_cnt_buf[a] = static_cast<int64_t>(merged.rows);
                    break;
                case MA_AGG_COUNT_DISTINCT_I64: {
                    std::vector<int64_t> &dv =
                        merged.distinct_vals[static_cast<size_t>(agg_dist_idx[a])];
                    CompactDistinctVec(dv);
                    const uint64_t dc = static_cast<uint64_t>(dv.size());
                    res.agg_lo_buf[a] = dc;
                    res.agg_cnt_buf[a] = static_cast<int64_t>(dc);
                    break;
                }
                default:
                    res.agg_lo_buf[a] = 0ULL;
                    res.agg_cnt_buf[a] = 0LL;
                    break;
                }
            }
        }
        MaterializeResultIntoCollection(ctx, spec, res, out_collection);
        return;
    }

    // Fast path for single-worker non-spilled small tables.
    if (nw == 1u && !workers[0].spilled) {
        FlatCpuGroupTable &ht = workers[0].local_ht;
        ht.FinalizeDistincts(spec, agg_dist_idx);
        if (spec.is_topn_count) {
            SubtreeMaterializedResult res;
            res.used_gpu = false;
            res.is_topn_result = true;
            const size_t G = ht.num_groups();
            std::vector<FixedCountRow> all_rows(G);
            for (size_t g = 0; g < G; ++g) {
                all_rows[g].key = ht.key0[g];
                all_rows[g].count = ht.rows[g];
                all_rows[g].is_null = (ht.key_null_mask[g] & 1u) ? 1 : 0;
                all_rows[g]._pad = 0;
            }
            SliceTopNCountRows(all_rows, spec.topn_offset, spec.topn_limit, res.topn_rows);
            res.num_rows = res.topn_rows.size();
            MaterializeResultIntoCollection(ctx, spec, res, out_collection);
            return;
        }
        EmitFlatTableIntoCollection(ctx, spec, ht, out_collection);
        return;
    }

    // Index each worker's local_ht groups by radix partition for O(1) partition lookup.
    std::vector<std::vector<std::vector<uint32_t>>> local_part_idx(
        nw, std::vector<std::vector<uint32_t>>(kNumPartitions));
    for (size_t w = 0; w < nw; ++w) {
        const FlatCpuGroupTable &ht = workers[w].local_ht;
        const size_t G = ht.num_groups();
        for (size_t g = 0; g < G; ++g) {
            const size_t p = static_cast<size_t>((ht.group_hashes[g] >> 58u) & (kNumPartitions - 1u));
            local_part_idx[w][p].push_back(static_cast<uint32_t>(g));
        }
    }

    vector<unique_ptr<ColumnDataCollection>> part_cols(spec.is_topn_count ? 0u : kNumPartitions);
    std::vector<std::vector<FixedCountRow>> part_topns(spec.is_topn_count ? kNumPartitions : 0u);
    const uint32_t topn_window = spec.topn_offset + spec.topn_limit;

    std::atomic<size_t> next_part(0u);
    failed.store(false, std::memory_order_relaxed);
    first_err = std::exception_ptr();

    auto merge_worker = [&]() {
        try {
            int64_t raw_buf[TQEX_GPU_MULTI_AGG_MAX_AGGS] = {};
            while (!failed.load(std::memory_order_relaxed)) {
                if (ctx.interrupted) {
                    throw InterruptException();
                }
                const size_t p = next_part.fetch_add(1u, std::memory_order_relaxed);
                if (p >= kNumPartitions) {
                    break;
                }
                size_t est_p = 0u;
                bool has_work = false;
                for (size_t w = 0; w < nw; ++w) {
                    const size_t lc = local_part_idx[w][p].size();
                    const size_t sc = workers[w].spills[p].hashes.size();
                    est_p += lc + (sc > 0u ? (sc / 4u + 1u) : 0u);
                    if (lc > 0u || sc > 0u) {
                        has_work = true;
                    }
                }
                if (!has_work) {
                    continue;
                }

                FlatCpuGroupTable part_ht;
                const size_t init_cap = std::min<size_t>(
                    1u << 21u, std::max<size_t>(256u, est_p * 2u));
                part_ht.Init(nk, na, num_dist, needs_hi, init_cap);

                for (size_t w = 0; w < nw; ++w) {
                    const std::vector<uint32_t> &lidx = local_part_idx[w][p];
                    for (size_t i = 0; i < lidx.size(); ++i) {
                        part_ht.MergePartialGroup(workers[w].local_ht, lidx[i], spec, agg_dist_idx);
                    }
                    SpillPartition &sp = workers[w].spills[p];
                    const size_t nsp = sp.hashes.size();
                    for (size_t i = 0; i < nsp; ++i) {
                        const int64_t k0 = sp.k0s[i];
                        const int64_t k1 = (nk == 2u) ? sp.k1s[i] : 0LL;
                        const uint8_t nm = sp.null_masks[i];
                        const uint32_t g = part_ht.FindOrInsert(sp.hashes[i], k0, k1, nm, spec);
                        uint8_t avm = 0u;
                        if (num_agg_inputs > 0u) {
                            avm = sp.agg_valid_masks[i];
                            const int64_t *rsrc =
                                sp.agg_raw_vals.data() + i * num_agg_inputs;
                            for (size_t a = 0; a < na; ++a) {
                                if (spec.aggs[a].gpu_agg.kind != MA_AGG_COUNT_STAR) {
                                    raw_buf[a] = rsrc[agg_input_slot[a]];
                                }
                            }
                        }
                        part_ht.UpdateGroup(g, spec, agg_dist_idx, avm, raw_buf);
                    }
                    sp.ClearAndFree();
                }

                part_ht.FinalizeDistincts(spec, agg_dist_idx);
                if (spec.is_topn_count) {
                    const size_t G = part_ht.num_groups();
                    std::vector<FixedCountRow> rows(G);
                    for (size_t g = 0; g < G; ++g) {
                        rows[g].key = part_ht.key0[g];
                        rows[g].count = part_ht.rows[g];
                        rows[g].is_null = (part_ht.key_null_mask[g] & 1u) ? 1 : 0;
                        rows[g]._pad = 0;
                    }
                    SliceTopNCountRows(rows, 0u, topn_window, part_topns[p]);
                } else if (part_ht.num_groups() > 0u) {
                    auto col = make_uniq<ColumnDataCollection>(ctx, out_collection.Types());
                    EmitFlatTableIntoCollection(ctx, spec, part_ht, *col);
                    part_cols[p] = std::move(col);
                }
            }
        } catch (...) {
            record_error();
        }
    };

    if (nw <= 1u) {
        merge_worker();
    } else {
        vector<std::thread> mthreads;
        mthreads.reserve(nw - 1u);
        for (size_t w = 1u; w < nw; ++w) {
            mthreads.emplace_back(merge_worker);
        }
        merge_worker();
        for (size_t w = 0; w < mthreads.size(); ++w) {
            mthreads[w].join();
        }
    }

    if (failed.load(std::memory_order_acquire) && first_err) {
        std::rethrow_exception(first_err);
    }

    if (spec.is_topn_count) {
        std::vector<FixedCountRow> all_topn;
        for (size_t p = 0; p < kNumPartitions; ++p) {
            all_topn.insert(all_topn.end(), part_topns[p].begin(), part_topns[p].end());
        }
        SubtreeMaterializedResult res;
        res.used_gpu = false;
        res.is_topn_result = true;
        SliceTopNCountRows(all_topn, spec.topn_offset, spec.topn_limit, res.topn_rows);
        res.num_rows = res.topn_rows.size();
        MaterializeResultIntoCollection(ctx, spec, res, out_collection);
    } else {
        for (size_t p = 0; p < kNumPartitions; ++p) {
            if (part_cols[p] && part_cols[p]->Count() > 0u) {
                out_collection.Combine(*part_cols[p]);
            }
        }
    }
}

} // namespace

// ============================================================================
// 5. Public Executor Entrypoint
// ============================================================================

void ExecuteFragmentSubtreeMultiAgg(ExecutionContext &exec_ctx,
                                    const FragmentSubtreeMultiAggSpec &spec,
                                    ColumnDataCollection &out_collection,
                                    bool &used_cpu_fallback_out,
                                    TqexClientContextState *hook_state) {
    used_cpu_fallback_out = false;

    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TqexStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    tqex::SetStorageBackend("duckdb");

    if (!spec.bind_data) {
        throw InternalException("FragmentSubtreeMultiAgg missing table scan bind data");
    }
    auto &bind = spec.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) {
        throw InternalException("FragmentSubtreeMultiAgg requires DuckDB table storage");
    }
    auto &dt = bind.table.Cast<DuckTableEntry>();

    SubtreeMaterializedResult res;
    bool gpu_ok = false;
    try {
        gpu_ok = ExecuteGpuSubtree(exec_ctx.client, dt, spec, res);
    } catch (...) {
        gpu_ok = false;
        res = SubtreeMaterializedResult();
    }

    if (gpu_ok) {
        used_cpu_fallback_out = false;
        if (hook_state) {
            hook_state->RecordSupportDecision(
                TqexExecutionMode::AUTO, "tqex",
                TqexSupportDecision(true, TqexSupportCode::SUPPORTED, "GPU subtree pushdown"), 0);
            hook_state->RecordExecutionPath("fused", "subtree_grouped_fixed_multi_agg");
        }
        MaterializeResultIntoCollection(exec_ctx.client, spec, res, out_collection);
    } else {
        ExecuteCpuFallbackIntoCollection(exec_ctx.client, dt, spec, out_collection);
        used_cpu_fallback_out = true;
        if (hook_state) {
            hook_state->RecordCpuFallbackExecution();
            hook_state->RecordExecutionPath("duckdb_fallback", "subtree_cpu_fallback");
        }
    }
}

} // namespace tqex
} // namespace duckdb
