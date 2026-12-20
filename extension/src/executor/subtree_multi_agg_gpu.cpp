// SPDX-License-Identifier: Apache-2.0
// Resident GPU leaf multi-aggregate & Top-N subtree executor (GPU path, column upload,
// result emission, and public ExecuteFragmentSubtreeMultiAgg entrypoint).
// Schema-agnostic, strict -std=c++11, pure native dependency.
#include "executor/subtree_multi_agg_internal.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/storage_workers.hpp"
#include "executor/table_cache_invalidation.hpp"
#include "storage/tzdb_duck_bridge.hpp"

#include "tenzza_execution_mode.hpp"
#include "tenzza_optimizer_hook.hpp"
#include "abi/native_backend.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/gpu_upload_lock.hpp"
#ifdef TENZZA_PACKED_VARCHAR_130
#include "storage/duckdb_segment_reader.hpp"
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
namespace tenzza {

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
    const char *env = std::getenv("TENZZA_GPU_SUBTREE_PUSHDOWN");
    if (env && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    const char *store_env = std::getenv("TENZZA_GPU_COLUMN_STORE");
    if (store_env && store_env[0] == '0' && store_env[1] == '\0') {
        return false;
    }
    return true;
}

uint64_t SubtreeMultiAggMinRows() {
    const char *env = std::getenv("TENZZA_GPU_SUBTREE_MIN_ROWS");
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
    return IsTruthyEnvValue(std::getenv("TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK"));
}

bool DeviceAllowsGpu0(ClientContext &context) {
    const string dev = NormalizeTenzzaDevice(GetTenzzaDevice(context));
    return dev == "auto" || dev == "gpu" || dev == "cuda:0" || dev == "gpu:0";
}

const TenzzaColumnStoreAPI *ResolveSubtreeGpuStore() {
    try {
        const auto *api = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (!api || !api->has_col || !api->upload_fixed || !HasAggResFixedMultiApi()) {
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

// Matches TenzzaGpuTableHash bit-for-bit so whole-query and subtree operators share VRAM columns.
uint64_t ComputeSubtreeGpuTableHash(DuckTableEntry &dt) {
    return ComputeVersionedGpuTableHash(dt);
}

} // namespace subtree_multi_agg_detail

namespace {

using namespace subtree_multi_agg_detail;


// ============================================================================
// 1. Thread-Safe Resident Fixed Column Loader (TENZZA_COL_FIXED_COMP + TENZZA_COL_FIXED)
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

// ============================================================================
// 2. Host Scan Helpers & Fail-Safe CPU Fallback Execution
// ============================================================================

bool FixedCountRowCmp(const TenzzaFixedCountRow &a, const TenzzaFixedCountRow &b) {
    if (a.count != b.count) {
        return a.count > b.count;
    }
    if (a.is_null != b.is_null) {
        return !a.is_null;
    }
    return a.key < b.key;
}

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
        if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
            return false;
        }
    }

    struct MergedAcc {
        uint64_t lo[TENZZA_RES_MULTI_AGG_MAX_AGGS];
        int64_t hi[TENZZA_RES_MULTI_AGG_MAX_AGGS];
        int64_t cnt[TENZZA_RES_MULTI_AGG_MAX_AGGS];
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
                case TENZZA_MA_AGG_COUNT_STAR:
                case TENZZA_MA_AGG_COUNT_NONNULL:
                case TENZZA_MA_AGG_SUM_COND_COUNT:
                    acc.lo[a] += lo;
                    acc.cnt[a] += cnt;
                    break;
                case TENZZA_MA_AGG_SUM_I64:
                case TENZZA_MA_AGG_AVG_I64:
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
                case TENZZA_MA_AGG_MIN_I64:
                    if (cnt > 0) {
                        if (acc.cnt[a] == 0 ||
                            static_cast<int64_t>(lo) < static_cast<int64_t>(acc.lo[a])) {
                            acc.lo[a] = lo;
                        }
                        acc.cnt[a] += cnt;
                    }
                    break;
                case TENZZA_MA_AGG_MAX_I64:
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
    case TENZZA_MA_KEY_COND_NE:
    case TENZZA_MA_KEY_COND_EQ:
    case TENZZA_MA_KEY_COND_GT:
    case TENZZA_MA_KEY_COND_GE:
    case TENZZA_MA_KEY_COND_LT:
    case TENZZA_MA_KEY_COND_LE:
        return 3ULL;
    case TENZZA_MA_KEY_TS_HOUR:
        return 25ULL;
    case TENZZA_MA_KEY_TS_MINUTE:
        return 61ULL;
    case TENZZA_MA_KEY_DATE_DAY:
        return 32ULL;
    case TENZZA_MA_KEY_DATE_MONTH:
        return 13ULL;
    case TENZZA_MA_KEY_DATE_YEAR:
        return 4096ULL;
    case TENZZA_MA_KEY_IDENTITY:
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
        if (spec.keys[k].gpu_key.transform == TENZZA_MA_KEY_IDENTITY) {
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
        if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_SUM_I64 ||
            spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_AVG_I64) {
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
    const TenzzaColumnStoreAPI *store = ResolveSubtreeGpuStore();
    if (!store) {
        return false;
    }
    const uint64_t total_rows = TenzzaGetTableTotalRows(ctx, dt);
    if (total_rows == 0ULL || total_rows != spec.expected_row_count) {
        return false;
    }

    if (!EnsureSubtreeColumnsLoaded(ctx, dt, spec.required_cols, store)) {
        return false;
    }
    const uint64_t table_hash = ComputeSubtreeGpuTableHash(dt);

    // Pattern B fast path: tenzza_agg_res_fixed_count_topn
    if (spec.is_topn_count && HasAggResFixedCountTopNApi()) {
        const unsigned window = spec.topn_offset + spec.topn_limit;
        std::vector<TenzzaFixedCountRow> buf(window);
        unsigned written = 0;
        const int rc = DispatchAggResFixedCountTopN(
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

    // Ungrouped unfiltered single COUNT(DISTINCT fixed_col) fast path: tenzza_agg_res_distinct_i64
    if (!spec.is_topn_count && spec.filters.empty() && spec.keys.empty() &&
        spec.aggs.size() == 1 && spec.aggs[0].gpu_agg.kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64 &&
        HasAggResDistinctI64Api()) {
        uint64_t distinct_cnt = 0;
        if (DispatchAggResDistinctI64(table_hash, total_rows,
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

    // Pattern A (and fallback for Pattern B): tenzza_agg_res_fixed_multi
    std::vector<TenzzaResAggKey> gpu_keys;
    gpu_keys.reserve(spec.keys.size());
    for (size_t k = 0; k < spec.keys.size(); ++k) {
        gpu_keys.push_back(spec.keys[k].gpu_key);
    }
    std::vector<TenzzaResAggSpec> gpu_aggs;
    gpu_aggs.reserve(spec.aggs.size());
    bool needs_hi = false;
    for (size_t a = 0; a < spec.aggs.size(); ++a) {
        gpu_aggs.push_back(spec.aggs[a].gpu_agg);
        if (spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_SUM_I64 ||
            spec.aggs[a].gpu_agg.kind == TENZZA_MA_AGG_AVG_I64) {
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
        const int rc = DispatchAggResFixedMulti(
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
                std::vector<TenzzaFixedCountRow> all_rows(G);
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
            const TenzzaColKey key = {table_hash, total_rows, spec.required_cols[ci].storage_oid, 0u};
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
    const std::vector<TenzzaFixedCountRow> &rows;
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

} // namespace

namespace subtree_multi_agg_detail {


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

void SliceTopNCountRows(std::vector<TenzzaFixedCountRow> &all_rows, uint32_t offset, uint32_t limit,
                        std::vector<TenzzaFixedCountRow> &out_rows) {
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

    if (kind == TENZZA_MA_AGG_COUNT_STAR || kind == TENZZA_MA_AGG_COUNT_NONNULL ||
        kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
        auto *dst = FlatVector::GetData<int64_t>(vec);
        for (idx_t r = 0; r < count; ++r) {
            dst[r] = static_cast<int64_t>(lo[start + static_cast<size_t>(r)]);
        }
        return;
    }

    if (kind == TENZZA_MA_AGG_SUM_COND_COUNT || kind == TENZZA_MA_AGG_SUM_I64) {
        const bool null_if_empty = (kind == TENZZA_MA_AGG_SUM_I64) || a.null_on_empty;
        const bool use_hi = (kind == TENZZA_MA_AGG_SUM_I64) && (hi != nullptr);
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

    if (kind == TENZZA_MA_AGG_AVG_I64) {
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

    if (kind == TENZZA_MA_AGG_MIN_I64 || kind == TENZZA_MA_AGG_MAX_I64) {
        const WriteMinMaxOp op = {vec, lo, cnt, a.compress_integral, a.compress_min_val, start,
                                  count};
        DispatchFixedOutputType(out_tid, op, "FragmentSubtreeMultiAgg MIN/MAX");
        return;
    }

    throw InternalException("Unsupported aggregate kind in FragmentSubtreeMultiAgg");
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

} // namespace subtree_multi_agg_detail

// ============================================================================
// 5. Public Executor Entrypoint
// ============================================================================

void ExecuteFragmentSubtreeMultiAgg(ExecutionContext &exec_ctx,
                                    const FragmentSubtreeMultiAggSpec &spec,
                                    ColumnDataCollection &out_collection,
                                    bool &used_cpu_fallback_out,
                                    TenzzaClientContextState *hook_state) {
    used_cpu_fallback_out = false;

    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    tenzza::SetStorageBackend("duckdb");

    if (!spec.bind_data) {
        throw InternalException("FragmentSubtreeMultiAgg missing table scan bind data");
    }
    auto &bind = spec.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) {
        throw InternalException("FragmentSubtreeMultiAgg requires DuckDB table storage");
    }
    auto &dt = bind.table.Cast<DuckTableEntry>();

    subtree_multi_agg_detail::SubtreeMaterializedResult res;
    bool gpu_ok = false;
    try {
        gpu_ok = ExecuteGpuSubtree(exec_ctx.client, dt, spec, res);
    } catch (...) {
        gpu_ok = false;
        res = subtree_multi_agg_detail::SubtreeMaterializedResult();
    }

    if (gpu_ok) {
        used_cpu_fallback_out = false;
        if (hook_state) {
            hook_state->RecordSupportDecision(
                TenzzaExecutionMode::AUTO, "tenzza",
                TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED, "GPU subtree pushdown"), 0);
            hook_state->RecordFragmentExecution("fused", "subtree_grouped_fixed_multi_agg",
                                                "agg.a2_subtree_multi", string());
        }
        subtree_multi_agg_detail::MaterializeResultIntoCollection(exec_ctx.client, spec, res, out_collection);
    } else {
        subtree_multi_agg_detail::ExecuteCpuFallbackIntoCollection(exec_ctx.client, dt, spec, out_collection);
        used_cpu_fallback_out = true;
        if (hook_state) {
            hook_state->RecordCpuFallbackExecution();
            hook_state->RecordExecutionPath("duckdb_fallback", "subtree_cpu_fallback");
        }
    }
}

} // namespace tenzza
} // namespace duckdb
