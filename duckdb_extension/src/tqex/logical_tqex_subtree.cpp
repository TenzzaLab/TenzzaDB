// SPDX-License-Identifier: Apache-2.0
// General DuckDB logical/physical subtree pushdown onto the resident GPU column store.
// Schema-agnostic: inspects only standard DuckDB post-optimizer logical operators and
// fixed-width column types; never encodes table, column, or benchmark identities.
#include "tqex/logical_tqex_subtree.hpp"

#include "tqex_execution_mode.hpp"
#include "tqex_optimizer_hook.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "execution/duckdb_storage_stats.hpp"
#include "execution/gpu_upload_lock.hpp"
#ifdef TQEX_PACKED_VARCHAR_130
#include "execution/duckdb_segment_reader.hpp"
#endif

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/execution/operator/helper/physical_execute.hpp"
#include "duckdb/execution/operator/helper/physical_prepare.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

using namespace tqex_gpu_store;

// ============================================================================
// 1. Env Policy & Singleton Fast-Only GPU Column Store Resolution
// ============================================================================

bool SubtreePushdownEnabled() {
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

uint64_t SubtreeMinRows() {
    const char *env = std::getenv("TQEX_GPU_SUBTREE_MIN_ROWS");
    if (!env || !*env) {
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

bool SubtreeForceCpuFallback() {
    const char *env = std::getenv("TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK");
    return env && env[0] == '1' && env[1] == '\0';
}

bool DeviceAllowsGpu0(ClientContext &context) {
    const string dev = NormalizeTqexDevice(GetTqexDevice(context));
    return dev == "auto" || dev == "cuda:0";
}

const GpuColumnStoreAPI *ResolveSubtreeGpuStore() {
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

// ============================================================================
// 2. Resident Table Check, Table Hash & Thread-Safe Fixed Column Loader
// ============================================================================

bool IsReadOnlyCheckpointedTable(ClientContext &ctx, DuckTableEntry &dt) {
    if (dt.deleted || !dt.ParentCatalog().GetAttached().IsReadOnly() || !dt.GetStorage().IsRoot()) {
        return false;
    }
    auto &manager = dt.ParentCatalog().GetAttached().GetStorageManager();
    if (!dynamic_cast<SingleFileStorageManager *>(&manager) || !manager.IsLoaded() ||
        manager.InMemory() || manager.GetWALSize() != 0) {
        return false;
    }
    return !LocalStorage::Get(DuckTransaction::Get(ctx, dt.catalog)).Find(dt.GetStorage());
}

// Must match TqexGpuTableHash in gpu_column_store_loader.inc bit-for-bit so
// whole-query fused operators and subtree operators share resident VRAM columns.
uint64_t ComputeGpuTableHash(DuckTableEntry &dt) {
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix_str = [&](const std::string &s) {
        for (unsigned char c : s) {
            h ^= c;
            h *= 0x100000001B3ULL;
        }
        h ^= 0xFFu;
        h *= 0x100000001B3ULL;
    };
    mix_str(dt.ParentCatalog().GetAttached().GetStorageManager().GetDBPath());
    mix_str(dt.schema.name);
    mix_str(dt.name);
    const uint64_t ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&dt.GetStorage()));
    h ^= ptr;
    h *= 0xBF58476D1CE4E5B9ULL;
    return h ^ (h >> 31);
}

bool IsSupportedFixedIntegralType(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
        return true;
    default:
        return false;
    }
}

bool IsSupportedFixedColumnType(LogicalTypeId id) {
    return IsSupportedFixedIntegralType(id) ||
           id == LogicalTypeId::DATE ||
           id == LogicalTypeId::TIMESTAMP ||
           id == LogicalTypeId::TIMESTAMP_TZ;
}

int32_t SignedUploadWidthBytes(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT:
        return 1;
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::UTINYINT: // widened losslessly to int16_t
        return 2;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
    case LogicalTypeId::USMALLINT: // widened losslessly to int32_t
        return 4;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::UINTEGER: // widened losslessly to int64_t
        return 8;
    default:
        return 0;
    }
}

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

bool IsResidentFixedLayout(int32_t layout) {
    return layout == COL_FIXED_COMP || layout == COL_FIXED;
}

bool EnsureSubtreeGpuFixedColumns(ClientContext &ctx, DuckTableEntry &dt,
                                  const vector<TqexSubtreeColumnRef> &cols,
                                  const GpuColumnStoreAPI *store) {
    if (cols.empty()) {
        return true;
    }
    if (!store || !IsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (!total_rows || total_rows > (1ULL << 30)) {
        return false;
    }

    const uint64_t th = ComputeGpuTableHash(dt);

    // Lock-free fast path: check if all required columns are already resident in VRAM
    // as either COL_FIXED_COMP or COL_FIXED (zero redundant re-upload).
    vector<TqexSubtreeColumnRef> missing;
    std::vector<uint32_t> missing_cidxs;
    std::unordered_set<uint32_t> seen_oids;
    missing.reserve(cols.size());
    missing_cidxs.reserve(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        const TqexSubtreeColumnRef &c = cols[i];
        if (!seen_oids.insert(c.storage_oid).second) {
            continue;
        }
        if (SignedUploadWidthBytes(c.logical_type.id()) == 0) {
            return false;
        }
        const ColKey key {th, total_rows, c.storage_oid, 0u};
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

    // Acquire global per-column upload stripe locks in strictly ascending stripe order
    // (upload_stripes[ascending] -> PinnedRingPool -> Scratch().mu -> Store().mu).
    tqex::ScopedGpuUploadStripes stripe_lock(th, missing_cidxs);

    // Re-check after acquiring stripe locks: another worker may have uploaded them meanwhile.
    vector<TqexSubtreeColumnRef> to_load;
    to_load.reserve(missing.size());
    for (size_t i = 0; i < missing.size(); ++i) {
        const TqexSubtreeColumnRef &c = missing[i];
        const ColKey key {th, total_rows, c.storage_oid, 0u};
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

    vector<TqexSubtreeColumnRef> fallback_cols;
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
                    const TqexSubtreeColumnRef &col = to_load[idx];
                    tqex::FixedCompSegmentBatch batch;
                    if (tqex::ReadPersistentFixedColumnSegments(
                            ctx, dt, StorageIndex(col.storage_oid), col.logical_type, batch) &&
                        !batch.segs.empty() && batch.total_rows == total_rows) {
                        const ColKey key {th, total_rows, col.storage_oid, 0u};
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
    // Uninitialized raw buffers: avoids single-threaded memset and lets scan threads fault pages in parallel.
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
        raw_bufs[c].reset(new uint8_t[static_cast<size_t>(total_rows) * static_cast<size_t>(dst_widths[c])]);
        has_nulls[c].reset(new std::atomic<bool>(false));
        valid_mus[c].reset(new std::mutex());
    }

    std::atomic<bool> failed(false);
    ParallelTableScanState parallel;
    dt.GetStorage().InitializeParallelScan(ctx, parallel);
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);

    auto worker_fn = [&](unsigned) {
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
                            CopyFixedChunkTyped<int8_t, int8_t>(f, n, abs_row, all_valid, dst, vbuf);
                            break;
                        case LogicalTypeId::UTINYINT:
                            CopyFixedChunkTyped<uint8_t, int16_t>(f, n, abs_row, all_valid, dst, vbuf);
                            break;
                        case LogicalTypeId::SMALLINT:
                            CopyFixedChunkTyped<int16_t, int16_t>(f, n, abs_row, all_valid, dst, vbuf);
                            break;
                        case LogicalTypeId::USMALLINT:
                            CopyFixedChunkTyped<uint16_t, int32_t>(f, n, abs_row, all_valid, dst, vbuf);
                            break;
                        case LogicalTypeId::INTEGER:
                        case LogicalTypeId::DATE:
                            CopyFixedChunkTyped<int32_t, int32_t>(f, n, abs_row, all_valid, dst, vbuf);
                            break;
                        case LogicalTypeId::UINTEGER:
                            CopyFixedChunkTyped<uint32_t, int64_t>(f, n, abs_row, all_valid, dst, vbuf);
                            break;
                        case LogicalTypeId::BIGINT:
                        case LogicalTypeId::TIMESTAMP:
                        case LogicalTypeId::TIMESTAMP_TZ:
                            CopyFixedChunkTyped<int64_t, int64_t>(f, n, abs_row, all_valid, dst, vbuf);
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
    const unsigned nw = static_cast<unsigned>(
        std::max<idx_t>(1, std::min<idx_t>({12, hw, total_rows / 131072 + 1})));
    vector<std::thread> threads;
    for (unsigned w = 1; w < nw; ++w) {
        threads.emplace_back(worker_fn, w);
    }
    worker_fn(0);
    for (auto &t : threads) {
        t.join();
    }
    if (failed.load()) {
        return false;
    }

    for (size_t c = 0; c < nc; ++c) {
        const ColKey key {th, total_rows, fallback_cols[c].storage_oid, 0u};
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
// 3. Plan-Time Expression & Filter Resolution Helpers
// ============================================================================

struct BaseColumnInfo {
    uint32_t storage_oid = 0;
    LogicalType logical_type;
};

struct ChainLayer {
    const LogicalOperator *op = nullptr;
};

// Local expression resolver strictly confined to a linear [GET -> (FILTER|PROJECTION)*] chain.
// Any depth > 0 or foreign table_index fails closed, preventing correlated/DELIM references.
struct SubtreeChainResolver {
    const LogicalGet &get;
    DuckTableEntry &table;
    vector<const LogicalOperator *> layers; // layers[0] == &get, layers[1..] == FILTER/PROJECTION

    bool ResolveLogicalColumn(idx_t primary_col, BaseColumnInfo &out) const {
        if (primary_col >= get.returned_types.size()) {
            return false;
        }
        const auto &col_def = table.GetColumn(LogicalIndex(primary_col));
        const auto &col_type = col_def.GetType();
        if (!IsSupportedFixedColumnType(col_type.id())) {
            return false;
        }
        out.storage_oid = static_cast<uint32_t>(col_def.StorageOid());
        out.logical_type = col_type;
        return true;
    }

    bool ResolveColumnRef(const BoundColumnRefExpression &ref, size_t layer_idx,
                          const Expression *&next_expr, size_t &next_layer,
                          BaseColumnInfo &leaf_out, bool &is_leaf) const {
        if (ref.depth != 0) {
            return false;
        }
        if (layer_idx == 0) {
            if (ref.binding.table_index != get.table_index) {
                return false;
            }
            const auto &col_ids = get.GetColumnIds();
            if (ref.binding.column_index >= col_ids.size()) {
                return false;
            }
            const auto &cid = col_ids[ref.binding.column_index];
            if (cid.IsRowIdColumn() || cid.IsVirtualColumn() || cid.IsEmptyColumn()) {
                return false;
            }
            if (!ResolveLogicalColumn(cid.GetPrimaryIndex(), leaf_out)) {
                return false;
            }
            is_leaf = true;
            return true;
        }
        const auto *layer = layers[layer_idx];
        if (layer->type == LogicalOperatorType::LOGICAL_FILTER) {
            // Filter preserves child bindings (possibly pruned by projection_map).
            auto bindings = const_cast<LogicalOperator *>(layer)->GetColumnBindings();
            bool visible = false;
            for (const auto &b : bindings) {
                if (b == ref.binding) {
                    visible = true;
                    break;
                }
            }
            if (!visible) {
                return false;
            }
            return ResolveColumnRef(ref, layer_idx - 1, next_expr, next_layer, leaf_out, is_leaf);
        }
        if (layer->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            const auto &proj = layer->Cast<LogicalProjection>();
            if (ref.binding.table_index != proj.table_index ||
                ref.binding.column_index >= proj.expressions.size()) {
                return false;
            }
            next_expr = proj.expressions[ref.binding.column_index].get();
            next_layer = layer_idx - 1;
            is_leaf = false;
            return next_expr != nullptr;
        }
        return false;
    }
};

bool IsIntegralCompressFnName(const string &name, LogicalTypeId &out_type) {
    if (name == "__internal_compress_integral_utinyint") {
        out_type = LogicalTypeId::UTINYINT;
        return true;
    }
    if (name == "__internal_compress_integral_usmallint") {
        out_type = LogicalTypeId::USMALLINT;
        return true;
    }
    if (name == "__internal_compress_integral_uinteger") {
        out_type = LogicalTypeId::UINTEGER;
        return true;
    }
    if (name == "__internal_compress_integral_ubigint") {
        out_type = LogicalTypeId::UBIGINT;
        return true;
    }
    return false;
}

bool IsIntegralDecompressFnName(const string &name) {
    return name == "__internal_decompress_integral_smallint" ||
           name == "__internal_decompress_integral_integer" ||
           name == "__internal_decompress_integral_bigint" ||
           name == "__internal_decompress_integral_hugeint" ||
           name == "__internal_decompress_integral_usmallint" ||
           name == "__internal_decompress_integral_uinteger" ||
           name == "__internal_decompress_integral_ubigint" ||
           name == "__internal_decompress_integral_uhugeint";
}

bool IsStringCompressFnName(const string &name, LogicalTypeId &out_type) {
    if (name == "__internal_compress_string_utinyint") {
        out_type = LogicalTypeId::UTINYINT;
        return true;
    }
    if (name == "__internal_compress_string_usmallint") {
        out_type = LogicalTypeId::USMALLINT;
        return true;
    }
    if (name == "__internal_compress_string_uinteger") {
        out_type = LogicalTypeId::UINTEGER;
        return true;
    }
    if (name == "__internal_compress_string_ubigint") {
        out_type = LogicalTypeId::UBIGINT;
        return true;
    }
    if (name == "__internal_compress_string_hugeint") {
        out_type = LogicalTypeId::HUGEINT;
        return true;
    }
    return false;
}

bool TryExtractInt64FromValue(const Value &v, int64_t &out) {
    if (v.IsNull()) {
        return false;
    }
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT:
        out = static_cast<int64_t>(v.GetValue<int8_t>());
        return true;
    case LogicalTypeId::SMALLINT:
        out = static_cast<int64_t>(v.GetValue<int16_t>());
        return true;
    case LogicalTypeId::INTEGER:
        out = static_cast<int64_t>(v.GetValue<int32_t>());
        return true;
    case LogicalTypeId::BIGINT:
        out = v.GetValue<int64_t>();
        return true;
    case LogicalTypeId::UTINYINT:
        out = static_cast<int64_t>(v.GetValue<uint8_t>());
        return true;
    case LogicalTypeId::USMALLINT:
        out = static_cast<int64_t>(v.GetValue<uint16_t>());
        return true;
    case LogicalTypeId::UINTEGER:
        out = static_cast<int64_t>(v.GetValue<uint32_t>());
        return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t uv = v.GetValue<uint64_t>();
        if (uv > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(uv);
        return true;
    }
    case LogicalTypeId::HUGEINT: {
        const hugeint_t hv = v.GetValue<hugeint_t>();
        int64_t narrow = 0;
        if (!Hugeint::TryCast<int64_t>(hv, narrow)) {
            return false;
        }
        out = narrow;
        return true;
    }
    case LogicalTypeId::UHUGEINT: {
        const uhugeint_t hv = v.GetValue<uhugeint_t>();
        if (hv.upper != 0ULL || hv.lower > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(hv.lower);
        return true;
    }
    default:
        return false;
    }
}

bool TryExtractConstantForColumn(const Value &v, const LogicalType &col_type, int64_t &out) {
    if (v.IsNull()) {
        return false;
    }
    if (col_type.id() == LogicalTypeId::DATE) {
        if (v.type().id() != LogicalTypeId::DATE) {
            return false;
        }
        out = static_cast<int64_t>(v.GetValue<date_t>().days);
        return true;
    }
    if (col_type.id() == LogicalTypeId::TIMESTAMP || col_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
        if (v.type().id() != col_type.id()) {
            return false;
        }
        out = v.GetValue<timestamp_t>().value;
        return true;
    }
    if (IsSupportedFixedIntegralType(col_type.id())) {
        return TryExtractInt64FromValue(v, out);
    }
    return false;
}

bool TryEvalScalarConstant(ClientContext &ctx, const Expression &expr, Value &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        out = expr.Cast<BoundConstantExpression>().value.Copy();
        return true;
    }
    if (!expr.IsFoldable()) {
        return false;
    }
    try {
        return ExpressionExecutor::TryEvaluateScalar(ctx, expr, out);
    } catch (...) {
        return false;
    }
}

int SignedIntRank(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT: return 1;
    case LogicalTypeId::SMALLINT: return 2;
    case LogicalTypeId::INTEGER: return 3;
    case LogicalTypeId::BIGINT: return 4;
    case LogicalTypeId::HUGEINT: return 5;
    default: return 0;
    }
}

int UnsignedIntRank(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::UTINYINT: return 1;
    case LogicalTypeId::USMALLINT: return 2;
    case LogicalTypeId::UINTEGER: return 3;
    case LogicalTypeId::UBIGINT: return 4;
    case LogicalTypeId::UHUGEINT: return 5;
    default: return 0;
    }
}

bool IsLosslessWideningIntCast(LogicalTypeId src, LogicalTypeId dst) {
    if (src == dst) {
        return IsSupportedFixedIntegralType(src);
    }
    const int sr = SignedIntRank(src);
    if (sr > 0) {
        const int dr = SignedIntRank(dst);
        return dr >= sr;
    }
    const int usr = UnsignedIntRank(src);
    if (usr > 0 && usr <= 3) { // UTINYINT, USMALLINT, UINTEGER
        const int udr = UnsignedIntRank(dst);
        if (udr >= usr) {
            return true;
        }
        const int sdr = SignedIntRank(dst);
        return sdr > usr; // e.g., UTINYINT(1) -> SMALLINT(2)..HUGEINT(5)
    }
    return false;
}

bool IsUtcTimezone(ClientContext &ctx) {
    Value tz;
    if (!ctx.TryGetCurrentSetting("TimeZone", tz) || tz.IsNull()) {
        return false;
    }
    const string s = StringUtil::Upper(tz.ToString());
    return s == "UTC" || s == "ETC/UTC" || s == "GMT" || s == "ETC/GMT";
}

bool TryResolveDirectFixedColumn(const SubtreeChainResolver &resolver,
                                 const Expression &expr, size_t layer_idx,
                                 bool allow_widening_cast,
                                 bool allow_integral_compress,
                                 BaseColumnInfo &out_col,
                                 bool &out_compressed, int64_t &out_compress_min) {
    const Expression *cur = &expr;
    size_t cur_layer = layer_idx;
    out_compressed = false;
    out_compress_min = 0;

    for (int depth = 0; depth < 32 && cur; ++depth) {
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const Expression *next_expr = nullptr;
            size_t next_layer = 0;
            bool is_leaf = false;
            if (!resolver.ResolveColumnRef(cur->Cast<BoundColumnRefExpression>(), cur_layer,
                                           next_expr, next_layer, out_col, is_leaf)) {
                return false;
            }
            if (is_leaf) {
                return true;
            }
            cur = next_expr;
            cur_layer = next_layer;
            continue;
        }
        if (allow_widening_cast && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = cur->Cast<BoundCastExpression>();
            if (cast.try_cast || !cast.child ||
                !IsLosslessWideningIntCast(cast.child->return_type.id(), cast.return_type.id())) {
                return false;
            }
            cur = cast.child.get();
            continue;
        }
        if (allow_integral_compress && cur->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = cur->Cast<BoundFunctionExpression>();
            LogicalTypeId comp_type;
            if (!out_compressed && IsIntegralCompressFnName(fn.function.name, comp_type) &&
                fn.children.size() == 2 && fn.return_type.id() == comp_type &&
                fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                int64_t min_v = 0;
                const auto &cval = fn.children[1]->Cast<BoundConstantExpression>().value;
                if (!TryExtractConstantForColumn(cval, fn.children[0]->return_type, min_v)) {
                    return false;
                }
                out_compressed = true;
                out_compress_min = min_v;
                cur = fn.children[0].get();
                continue;
            }
        }
        return false;
    }
    return false;
}

bool TryResolveTemporalTransform(ClientContext &ctx, const SubtreeChainResolver &resolver,
                                 const Expression &expr, size_t layer_idx,
                                 BaseColumnInfo &out_col, int32_t &out_transform) {
    const Expression *cur = &expr;
    size_t cur_layer = layer_idx;

    for (int depth = 0; depth < 32 && cur; ++depth) {
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const Expression *next_expr = nullptr;
            size_t next_layer = 0;
            BaseColumnInfo ignored;
            bool is_leaf = false;
            if (!resolver.ResolveColumnRef(cur->Cast<BoundColumnRefExpression>(), cur_layer,
                                           next_expr, next_layer, ignored, is_leaf)) {
                return false;
            }
            if (is_leaf) {
                return false; // direct column, not a temporal extract
            }
            cur = next_expr;
            cur_layer = next_layer;
            continue;
        }
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = cur->Cast<BoundCastExpression>();
            if (cast.try_cast || !cast.child || !cast.return_type.IsIntegral() ||
                !cast.child->return_type.IsIntegral()) {
                return false;
            }
            // Only strip widening casts around temporal extract outputs
            if (!IsLosslessWideningIntCast(cast.child->return_type.id(), cast.return_type.id())) {
                return false;
            }
            cur = cast.child.get();
            continue;
        }
        if (cur->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
            return false;
        }
        const auto &fn = cur->Cast<BoundFunctionExpression>();
        const string fname = StringUtil::Lower(fn.function.name);

        string part;
        const Expression *arg = nullptr;
        if (fn.children.size() == 1 &&
            (fname == "hour" || fname == "minute" || fname == "day" ||
             fname == "dayofmonth" || fname == "month" || fname == "year")) {
            part = (fname == "dayofmonth") ? "day" : fname;
            arg = fn.children[0].get();
        } else if (fn.children.size() == 2 && (fname == "date_part" || fname == "extract")) {
            Value pv;
            if (!TryEvalScalarConstant(ctx, *fn.children[0], pv) || pv.IsNull() ||
                pv.type().id() != LogicalTypeId::VARCHAR) {
                return false;
            }
            part = StringUtil::Lower(StringValue::Get(pv));
            if (part == "dayofmonth") {
                part = "day";
            }
            arg = fn.children[1].get();
        } else {
            return false;
        }

        if (!arg) {
            return false;
        }
        bool comp = false;
        int64_t comp_min = 0;
        if (!TryResolveDirectFixedColumn(resolver, *arg, cur_layer, false, false,
                                         out_col, comp, comp_min)) {
            return false;
        }
        if (part == "hour" || part == "minute") {
            if (out_col.logical_type.id() != LogicalTypeId::TIMESTAMP &&
                !(out_col.logical_type.id() == LogicalTypeId::TIMESTAMP_TZ && IsUtcTimezone(ctx))) {
                return false;
            }
            out_transform = (part == "hour") ? MA_KEY_TS_HOUR : MA_KEY_TS_MINUTE;
            return true;
        }
        if (part == "day" || part == "month" || part == "year") {
            if (out_col.logical_type.id() != LogicalTypeId::DATE) {
                return false;
            }
            if (part == "day") out_transform = MA_KEY_DATE_DAY;
            else if (part == "month") out_transform = MA_KEY_DATE_MONTH;
            else out_transform = MA_KEY_DATE_YEAR;
            return true;
        }
        return false;
    }
    return false;
}

bool MapComparisonToPredOp(ExpressionType et, int32_t &pred_op) {
    switch (et) {
    case ExpressionType::COMPARE_EQUAL: pred_op = MA_PRED_EQ; return true;
    case ExpressionType::COMPARE_NOTEQUAL: pred_op = MA_PRED_NE; return true;
    case ExpressionType::COMPARE_LESSTHAN: pred_op = MA_PRED_LT; return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: pred_op = MA_PRED_LE; return true;
    case ExpressionType::COMPARE_GREATERTHAN: pred_op = MA_PRED_GT; return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: pred_op = MA_PRED_GE; return true;
    default: return false;
    }
}

bool MapPredOpToCondKeyTransform(int32_t pred_op, int32_t &key_tr) {
    switch (pred_op) {
    case MA_PRED_NE: key_tr = MA_KEY_COND_NE; return true;
    case MA_PRED_EQ: key_tr = MA_KEY_COND_EQ; return true;
    case MA_PRED_GT: key_tr = MA_KEY_COND_GT; return true;
    case MA_PRED_GE: key_tr = MA_KEY_COND_GE; return true;
    case MA_PRED_LT: key_tr = MA_KEY_COND_LT; return true;
    case MA_PRED_LE: key_tr = MA_KEY_COND_LE; return true;
    default: return false;
    }
}

// Match `fixed_col <op> const` or `const <op> fixed_col` (optional single bound_ref target for ExpressionFilter)
bool TryMatchFixedComparison(ClientContext &ctx, const SubtreeChainResolver *resolver,
                             const BaseColumnInfo *expr_filter_col,
                             const Expression &expr, size_t layer_idx,
                             BaseColumnInfo &out_col, int32_t &out_pred_op, int64_t &out_val) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        return false;
    }
    const auto &cmp = expr.Cast<BoundComparisonExpression>();
    auto cmp_type = cmp.GetExpressionType();
    int32_t dummy_op = 0;
    if (!MapComparisonToPredOp(cmp_type, dummy_op)) {
        return false;
    }

    auto try_col = [&](const Expression &e, BaseColumnInfo &c) -> bool {
        if (expr_filter_col) {
            const Expression *p = &e;
            while (p && p->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
                const auto &cast = p->Cast<BoundCastExpression>();
                if (cast.try_cast || !cast.child ||
                    !IsLosslessWideningIntCast(cast.child->return_type.id(), cast.return_type.id())) {
                    return false;
                }
                p = cast.child.get();
            }
            if (p && p->GetExpressionClass() == ExpressionClass::BOUND_REF &&
                p->Cast<BoundReferenceExpression>().index == 0) {
                c = *expr_filter_col;
                return true;
            }
            return false;
        }
        bool comp = false;
        int64_t comp_min = 0;
        return resolver && TryResolveDirectFixedColumn(*resolver, e, layer_idx, true, false,
                                                       c, comp, comp_min);
    };

    Value cval;
    if (try_col(*cmp.left, out_col) && TryEvalScalarConstant(ctx, *cmp.right, cval)) {
        if (!MapComparisonToPredOp(cmp_type, out_pred_op)) {
            return false;
        }
        return TryExtractConstantForColumn(cval, out_col.logical_type, out_val);
    }
    if (try_col(*cmp.right, out_col) && TryEvalScalarConstant(ctx, *cmp.left, cval)) {
        cmp_type = FlipComparisonExpression(cmp_type);
        if (!MapComparisonToPredOp(cmp_type, out_pred_op)) {
            return false;
        }
        return TryExtractConstantForColumn(cval, out_col.logical_type, out_val);
    }
    return false;
}

bool AppendFilterItem(vector<TqexGpuMultiAggFilter> &filters,
                      vector<LogicalType> &filter_types,
                      const BaseColumnInfo &col, int32_t pred_op, int64_t val) {
    if (static_cast<int32_t>(filters.size()) >= TQEX_GPU_MULTI_AGG_MAX_FILTERS) {
        return false;
    }
    TqexGpuMultiAggFilter f {};
    f.col_id = col.storage_oid;
    f.pred_op = pred_op;
    f.val = val;
    filters.push_back(f);
    filter_types.push_back(col.logical_type);
    return true;
}

bool ExtractExpressionFilterPredicates(ClientContext &ctx,
                                       const SubtreeChainResolver *resolver,
                                       const BaseColumnInfo *expr_filter_col,
                                       const Expression &expr, size_t layer_idx,
                                       vector<TqexGpuMultiAggFilter> &filters,
                                       vector<LogicalType> &filter_types) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        if (expr.GetExpressionType() != ExpressionType::CONJUNCTION_AND) {
            return false;
        }
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        for (const auto &ch : conj.children) {
            if (!ch || !ExtractExpressionFilterPredicates(ctx, resolver, expr_filter_col,
                                                          *ch, layer_idx, filters, filter_types)) {
                return false;
            }
        }
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        BaseColumnInfo col;
        int32_t op = 0;
        int64_t val = 0;
        if (!TryMatchFixedComparison(ctx, resolver, expr_filter_col, expr, layer_idx,
                                     col, op, val)) {
            return false;
        }
        return AppendFilterItem(filters, filter_types, col, op, val);
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_BETWEEN) {
        const auto &btw = expr.Cast<BoundBetweenExpression>();
        BaseColumnInfo col;
        bool comp = false;
        int64_t comp_min = 0;
        bool col_ok = false;
        if (expr_filter_col) {
            if (btw.input && btw.input->GetExpressionClass() == ExpressionClass::BOUND_REF &&
                btw.input->Cast<BoundReferenceExpression>().index == 0) {
                col = *expr_filter_col;
                col_ok = true;
            }
        } else if (resolver && btw.input) {
            col_ok = TryResolveDirectFixedColumn(*resolver, *btw.input, layer_idx, true, false,
                                                 col, comp, comp_min);
        }
        if (!col_ok || !btw.lower || !btw.upper) {
            return false;
        }
        Value vlo, vhi;
        int64_t ilo = 0, ihi = 0;
        if (!TryEvalScalarConstant(ctx, *btw.lower, vlo) ||
            !TryEvalScalarConstant(ctx, *btw.upper, vhi) ||
            !TryExtractConstantForColumn(vlo, col.logical_type, ilo) ||
            !TryExtractConstantForColumn(vhi, col.logical_type, ihi)) {
            return false;
        }
        const int32_t lo_op = btw.lower_inclusive ? MA_PRED_GE : MA_PRED_GT;
        const int32_t hi_op = btw.upper_inclusive ? MA_PRED_LE : MA_PRED_LT;
        return AppendFilterItem(filters, filter_types, col, lo_op, ilo) &&
               AppendFilterItem(filters, filter_types, col, hi_op, ihi);
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        if ((op.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
             op.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            op.children.size() == 1) {
            BaseColumnInfo col;
            bool comp = false;
            int64_t comp_min = 0;
            bool col_ok = false;
            if (expr_filter_col) {
                if (op.children[0]->GetExpressionClass() == ExpressionClass::BOUND_REF &&
                    op.children[0]->Cast<BoundReferenceExpression>().index == 0) {
                    col = *expr_filter_col;
                    col_ok = true;
                }
            } else if (resolver) {
                col_ok = TryResolveDirectFixedColumn(*resolver, *op.children[0], layer_idx,
                                                     true, false, col, comp, comp_min);
            }
            if (!col_ok) {
                return false;
            }
            const int32_t pred_op = (op.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL)
                                        ? MA_PRED_IS_NULL
                                        : MA_PRED_IS_NOT_NULL;
            return AppendFilterItem(filters, filter_types, col, pred_op, 0LL);
        }
        if (op.GetExpressionType() == ExpressionType::COMPARE_IN && op.children.size() == 2) {
            BaseColumnInfo col;
            bool comp = false;
            int64_t comp_min = 0;
            bool col_ok = false;
            if (expr_filter_col) {
                if (op.children[0]->GetExpressionClass() == ExpressionClass::BOUND_REF &&
                    op.children[0]->Cast<BoundReferenceExpression>().index == 0) {
                    col = *expr_filter_col;
                    col_ok = true;
                }
            } else if (resolver) {
                col_ok = TryResolveDirectFixedColumn(*resolver, *op.children[0], layer_idx,
                                                     true, false, col, comp, comp_min);
            }
            Value cval;
            int64_t ival = 0;
            if (!col_ok || !TryEvalScalarConstant(ctx, *op.children[1], cval) ||
                !TryExtractConstantForColumn(cval, col.logical_type, ival)) {
                return false;
            }
            return AppendFilterItem(filters, filter_types, col, MA_PRED_EQ, ival);
        }
    }
    return false;
}

bool ExtractTableFilterPredicates(ClientContext &ctx, const BaseColumnInfo &col,
                                  const TableFilter &tf, bool is_optional,
                                  vector<TqexGpuMultiAggFilter> &filters,
                                  vector<LogicalType> &filter_types) {
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = tf.Cast<OptionalFilter>();
        if (!opt.child_filter) {
            return true;
        }
        // Snapshot current filter count: if an optional child filter cannot be represented
        // (e.g. dynamic join pushdown or >8 filters), skipping it preserves exact semantics.
        const size_t saved = filters.size();
        if (!ExtractTableFilterPredicates(ctx, col, *opt.child_filter, true, filters, filter_types)) {
            filters.resize(saved);
            filter_types.resize(saved);
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (const auto &ch : conj.child_filters) {
            if (!ch) continue;
            if (!ExtractTableFilterPredicates(ctx, col, *ch, is_optional, filters, filter_types)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONSTANT_COMPARISON: {
        const auto &cf = tf.Cast<ConstantFilter>();
        int32_t pred_op = 0;
        int64_t val = 0;
        if (!MapComparisonToPredOp(cf.comparison_type, pred_op) ||
            !TryExtractConstantForColumn(cf.constant, col.logical_type, val)) {
            return false;
        }
        return AppendFilterItem(filters, filter_types, col, pred_op, val);
    }
    case TableFilterType::IS_NULL:
        return AppendFilterItem(filters, filter_types, col, MA_PRED_IS_NULL, 0LL);
    case TableFilterType::IS_NOT_NULL:
        return AppendFilterItem(filters, filter_types, col, MA_PRED_IS_NOT_NULL, 0LL);
    case TableFilterType::IN_FILTER: {
        const auto &inf = tf.Cast<InFilter>();
        if (inf.values.size() != 1) {
            return false;
        }
        int64_t val = 0;
        if (!TryExtractConstantForColumn(inf.values[0], col.logical_type, val)) {
            return false;
        }
        return AppendFilterItem(filters, filter_types, col, MA_PRED_EQ, val);
    }
    case TableFilterType::EXPRESSION_FILTER: {
        const auto &ef = tf.Cast<ExpressionFilter>();
        if (!ef.expr) {
            return false;
        }
        return ExtractExpressionFilterPredicates(ctx, nullptr, &col, *ef.expr, 0,
                                                 filters, filter_types);
    }
    default:
        return false;
    }
}

void RegisterRequiredCol(vector<TqexSubtreeColumnRef> &cols, const BaseColumnInfo &c) {
    for (const auto &existing : cols) {
        if (existing.storage_oid == c.storage_oid) {
            return;
        }
    }
    TqexSubtreeColumnRef ref;
    ref.storage_oid = c.storage_oid;
    ref.logical_type = c.logical_type;
    cols.push_back(std::move(ref));
}

bool TryEvaluateWrappedCaseConstant(ClientContext &ctx,
                                    const vector<const Expression *> &wrappers_outer_to_inner,
                                    const Value &inner_const,
                                    const LogicalType &expected_type,
                                    Value &out_val) {
    unique_ptr<Expression> cur = make_uniq<BoundConstantExpression>(inner_const.Copy());
    for (size_t i = wrappers_outer_to_inner.size(); i > 0; --i) {
        const Expression *w = wrappers_outer_to_inner[i - 1];
        if (w->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = w->Cast<BoundFunctionExpression>();
            vector<unique_ptr<Expression>> args;
            args.push_back(std::move(cur));
            for (size_t a = 1; a < fn.children.size(); ++a) {
                args.push_back(fn.children[a]->Copy());
            }
            auto bind_copy = fn.bind_info ? fn.bind_info->Copy() : nullptr;
            cur = make_uniq<BoundFunctionExpression>(fn.return_type, fn.function,
                                                     std::move(args), std::move(bind_copy),
                                                     fn.is_operator);
        } else if (w->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = w->Cast<BoundCastExpression>();
            cur = BoundCastExpression::AddCastToType(ctx, std::move(cur), cast.return_type, cast.try_cast);
        } else {
            return false;
        }
    }
    if (!TryEvalScalarConstant(ctx, *cur, out_val)) {
        return false;
    }
    return out_val.type() == expected_type;
}

bool ValuesDistinct(const Value &a, const Value &b) {
    if (a.IsNull() && b.IsNull()) {
        return false;
    }
    if (a.IsNull() != b.IsNull()) {
        return true;
    }
    return !(a == b);
}

bool TryResolveGroupKey(ClientContext &ctx, const SubtreeChainResolver &resolver,
                        const Expression &group_expr, size_t top_layer,
                        TqexSubtreeKeyOutput &out_key, BaseColumnInfo &out_col) {
    out_key = TqexSubtreeKeyOutput();
    out_key.output_type = group_expr.return_type;

    // Step 1: Resolve through projections and record any single outer compression wrapper.
    const Expression *cur = &group_expr;
    size_t cur_layer = top_layer;
    bool has_comp_integral = false;
    int64_t comp_integral_min = 0;
    vector<const Expression *> case_wrappers;

    for (int depth = 0; depth < 32 && cur; ++depth) {
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const Expression *next_expr = nullptr;
            size_t next_layer = 0;
            bool is_leaf = false;
            if (!resolver.ResolveColumnRef(cur->Cast<BoundColumnRefExpression>(), cur_layer,
                                           next_expr, next_layer, out_col, is_leaf)) {
                return false;
            }
            if (is_leaf) {
                // Direct fixed column key (possibly wrapped in __internal_compress_integral_*)
                if (!case_wrappers.empty() && !has_comp_integral) {
                    return false;
                }
                if (!has_comp_integral &&
                    !IsSupportedFixedColumnType(out_key.output_type.id())) {
                    return false;
                }
                out_key.gpu_key.col_id = out_col.storage_oid;
                out_key.gpu_key.transform = MA_KEY_IDENTITY;
                out_key.gpu_key.cmp_val = 0LL;
                out_key.col_type = out_col.logical_type;
                if (has_comp_integral) {
                    out_key.wrapper_kind = TqexSubtreeKeyWrapperKind::COMPRESS_INTEGRAL;
                    out_key.compress_min_val = comp_integral_min;
                } else {
                    out_key.wrapper_kind = TqexSubtreeKeyWrapperKind::NONE;
                }
                return true;
            }
            cur = next_expr;
            cur_layer = next_layer;
            continue;
        }

        if (cur->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = cur->Cast<BoundFunctionExpression>();
            LogicalTypeId comp_type;
            if (!has_comp_integral && case_wrappers.empty() &&
                IsIntegralCompressFnName(fn.function.name, comp_type) &&
                fn.children.size() == 2 && fn.return_type.id() == comp_type &&
                fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                int64_t min_v = 0;
                const auto &cval = fn.children[1]->Cast<BoundConstantExpression>().value;
                if (!TryExtractConstantForColumn(cval, fn.children[0]->return_type, min_v)) {
                    return false;
                }
                has_comp_integral = true;
                comp_integral_min = min_v;
                case_wrappers.push_back(cur);
                cur = fn.children[0].get();
                continue;
            }
            if (!has_comp_integral && case_wrappers.empty() &&
                IsStringCompressFnName(fn.function.name, comp_type) &&
                fn.children.size() == 1 && fn.return_type.id() == comp_type) {
                case_wrappers.push_back(cur);
                cur = fn.children[0].get();
                continue;
            }

            // Try temporal extract function (hour/minute/day/month/year/date_part)
            int32_t tr = MA_KEY_IDENTITY;
            if (TryResolveTemporalTransform(ctx, resolver, *cur, cur_layer, out_col, tr)) {
                if (!has_comp_integral && !case_wrappers.empty()) {
                    return false;
                }
                if (!has_comp_integral && !IsSupportedFixedIntegralType(out_key.output_type.id())) {
                    return false;
                }
                out_key.gpu_key.col_id = out_col.storage_oid;
                out_key.gpu_key.transform = tr;
                out_key.gpu_key.cmp_val = 0LL;
                out_key.col_type = out_col.logical_type;
                if (has_comp_integral) {
                    out_key.wrapper_kind = TqexSubtreeKeyWrapperKind::COMPRESS_INTEGRAL;
                    out_key.compress_min_val = comp_integral_min;
                } else {
                    out_key.wrapper_kind = TqexSubtreeKeyWrapperKind::NONE;
                }
                return true;
            }
            return false;
        }

        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = cur->Cast<BoundCastExpression>();
            if (cast.try_cast || !cast.child) {
                return false;
            }
            if (IsLosslessWideningIntCast(cast.child->return_type.id(), cast.return_type.id())) {
                // Only record cast in case_wrappers if we end up at CASE; otherwise lossless widening
                // to output_type happens automatically when writing the scalar output vector.
                if (cast.child->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
                    case_wrappers.push_back(cur);
                }
                cur = cast.child.get();
                continue;
            }
            return false;
        }

        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
            const auto &ce = cur->Cast<BoundCaseExpression>();
            if (ce.case_checks.size() != 1 || !ce.case_checks[0].when_expr ||
                !ce.case_checks[0].then_expr || !ce.else_expr) {
                return false;
            }
            int32_t pred_op = 0;
            int64_t cmp_val = 0;
            if (!TryMatchFixedComparison(ctx, &resolver, nullptr, *ce.case_checks[0].when_expr,
                                         cur_layer, out_col, pred_op, cmp_val)) {
                return false;
            }
            int32_t cond_tr = MA_KEY_IDENTITY;
            if (!MapPredOpToCondKeyTransform(pred_op, cond_tr)) {
                return false;
            }
            Value raw_true, raw_false;
            if (!TryEvalScalarConstant(ctx, *ce.case_checks[0].then_expr, raw_true) ||
                !TryEvalScalarConstant(ctx, *ce.else_expr, raw_false)) {
                return false;
            }
            Value final_true, final_false;
            if (!TryEvaluateWrappedCaseConstant(ctx, case_wrappers, raw_true,
                                                out_key.output_type, final_true) ||
                !TryEvaluateWrappedCaseConstant(ctx, case_wrappers, raw_false,
                                                out_key.output_type, final_false)) {
                return false;
            }
            if (!ValuesDistinct(final_true, final_false)) {
                return false;
            }
            out_key.gpu_key.col_id = out_col.storage_oid;
            out_key.gpu_key.transform = cond_tr;
            out_key.gpu_key.cmp_val = cmp_val;
            out_key.col_type = out_col.logical_type;
            out_key.wrapper_kind = TqexSubtreeKeyWrapperKind::CASE_MAP;
            out_key.case_true_val = std::move(final_true);
            out_key.case_false_val = std::move(final_false);
            return true;
        }

        return false;
    }
    return false;
}

bool TryMatchCaseOneZeroPredicate(ClientContext &ctx, const SubtreeChainResolver &resolver,
                                  const Expression &expr, size_t layer_idx,
                                  bool require_else_zero,
                                  BaseColumnInfo &out_col, int32_t &out_pred_op, int64_t &out_val) {
    const Expression *cur = &expr;
    size_t cur_layer = layer_idx;
    for (int depth = 0; depth < 16 && cur; ++depth) {
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const Expression *next_expr = nullptr;
            size_t next_layer = 0;
            BaseColumnInfo ignored;
            bool is_leaf = false;
            if (!resolver.ResolveColumnRef(cur->Cast<BoundColumnRefExpression>(), cur_layer,
                                           next_expr, next_layer, ignored, is_leaf) || is_leaf) {
                return false;
            }
            cur = next_expr;
            cur_layer = next_layer;
            continue;
        }
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = cur->Cast<BoundCastExpression>();
            if (cast.try_cast || !cast.child ||
                !IsLosslessWideningIntCast(cast.child->return_type.id(), cast.return_type.id())) {
                return false;
            }
            cur = cast.child.get();
            continue;
        }
        if (cur->GetExpressionClass() != ExpressionClass::BOUND_CASE) {
            return false;
        }
        const auto &ce = cur->Cast<BoundCaseExpression>();
        if (ce.case_checks.size() != 1 || !ce.case_checks[0].when_expr ||
            !ce.case_checks[0].then_expr) {
            return false;
        }
        Value then_v;
        if (!TryEvalScalarConstant(ctx, *ce.case_checks[0].then_expr, then_v)) {
            return false;
        }
        if (require_else_zero) {
            int64_t tv = 0, ev = 0;
            Value else_v;
            if (!ce.else_expr || !TryExtractInt64FromValue(then_v, tv) || tv != 1LL ||
                !TryEvalScalarConstant(ctx, *ce.else_expr, else_v) ||
                !TryExtractInt64FromValue(else_v, ev) || ev != 0LL) {
                return false;
            }
        } else {
            // For COUNT(CASE WHEN cond THEN non_null_const ELSE NULL END)
            if (then_v.IsNull()) {
                return false;
            }
            if (ce.else_expr) {
                Value else_v;
                if (!TryEvalScalarConstant(ctx, *ce.else_expr, else_v) || !else_v.IsNull()) {
                    return false;
                }
            }
        }
        return TryMatchFixedComparison(ctx, &resolver, nullptr, *ce.case_checks[0].when_expr,
                                       cur_layer, out_col, out_pred_op, out_val);
    }
    return false;
}

bool TryResolveAggregate(ClientContext &ctx, const SubtreeChainResolver &resolver,
                         const Expression &expr, size_t top_layer,
                         TqexSubtreeAggOutput &out_agg,
                         bool &out_needs_col, BaseColumnInfo &out_col) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const auto &agg = expr.Cast<BoundAggregateExpression>();
    if (agg.order_bys && !agg.order_bys->orders.empty()) {
        return false;
    }
    out_agg = TqexSubtreeAggOutput();
    out_agg.output_type = agg.return_type;
    out_needs_col = false;

    const string fname = StringUtil::Lower(agg.function.name);

    // COUNT(*) and COUNT(*) FILTER (WHERE fixed_col <op> const)
    if (fname == "count_star" || (fname == "count" && agg.children.empty())) {
        if (agg.IsDistinct() || out_agg.output_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        out_agg.null_on_empty = false;
        if (!agg.filter) {
            out_agg.gpu_agg.kind = MA_AGG_COUNT_STAR;
            out_agg.gpu_agg.col_id = kNoCol;
            return true;
        }
        int32_t pred_op = 0;
        int64_t cmp_val = 0;
        if (!TryMatchFixedComparison(ctx, &resolver, nullptr, *agg.filter, top_layer,
                                     out_col, pred_op, cmp_val)) {
            return false;
        }
        out_needs_col = true;
        out_agg.col_type = out_col.logical_type;
        out_agg.gpu_agg.kind = MA_AGG_SUM_COND_COUNT;
        out_agg.gpu_agg.col_id = out_col.storage_oid;
        out_agg.gpu_agg.aux_op = pred_op;
        out_agg.gpu_agg.aux_val = cmp_val;
        return true;
    }

    // All other aggregates must not carry a FILTER clause.
    if (agg.filter) {
        return false;
    }

    // COUNT(col) / COUNT(DISTINCT col) / COUNT(CASE WHEN cond THEN 1 END)
    if (fname == "count" && agg.children.size() == 1) {
        if (out_agg.output_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        out_agg.null_on_empty = false;
        bool comp = false;
        int64_t comp_min = 0;
        if (TryResolveDirectFixedColumn(resolver, *agg.children[0], top_layer, true, true,
                                        out_col, comp, comp_min)) {
            out_needs_col = true;
            out_agg.col_type = out_col.logical_type;
            out_agg.gpu_agg.kind = agg.IsDistinct() ? MA_AGG_COUNT_DISTINCT_I64 : MA_AGG_COUNT_NONNULL;
            out_agg.gpu_agg.col_id = out_col.storage_oid;
            return true;
        }
        if (!agg.IsDistinct()) {
            int32_t pred_op = 0;
            int64_t cmp_val = 0;
            if (TryMatchCaseOneZeroPredicate(ctx, resolver, *agg.children[0], top_layer,
                                             false, out_col, pred_op, cmp_val)) {
                out_needs_col = true;
                out_agg.col_type = out_col.logical_type;
                out_agg.gpu_agg.kind = MA_AGG_SUM_COND_COUNT;
                out_agg.gpu_agg.col_id = out_col.storage_oid;
                out_agg.gpu_agg.aux_op = pred_op;
                out_agg.gpu_agg.aux_val = cmp_val;
                return true;
            }
        }
        return false;
    }

    // count_if(fixed_col <op> const)
    if (fname == "count_if" && agg.children.size() == 1 && !agg.IsDistinct()) {
        if (out_agg.output_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        int32_t pred_op = 0;
        int64_t cmp_val = 0;
        if (!TryMatchFixedComparison(ctx, &resolver, nullptr, *agg.children[0], top_layer,
                                     out_col, pred_op, cmp_val)) {
            return false;
        }
        out_needs_col = true;
        out_agg.null_on_empty = false;
        out_agg.col_type = out_col.logical_type;
        out_agg.gpu_agg.kind = MA_AGG_SUM_COND_COUNT;
        out_agg.gpu_agg.col_id = out_col.storage_oid;
        out_agg.gpu_agg.aux_op = pred_op;
        out_agg.gpu_agg.aux_val = cmp_val;
        return true;
    }

    if (agg.IsDistinct() || agg.children.size() != 1) {
        return false;
    }

    // SUM(fixed_int_col) / SUM(CASE WHEN fixed_col <op> const THEN 1 ELSE 0 END)
    if (fname == "sum" || fname == "sum_no_overflow") {
        if (out_agg.output_type.id() != LogicalTypeId::HUGEINT &&
            out_agg.output_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        out_agg.null_on_empty = true;
        bool comp = false;
        int64_t comp_min = 0;
        if (TryResolveDirectFixedColumn(resolver, *agg.children[0], top_layer, true, false,
                                        out_col, comp, comp_min) &&
            IsSupportedFixedIntegralType(out_col.logical_type.id())) {
            out_needs_col = true;
            out_agg.col_type = out_col.logical_type;
            out_agg.gpu_agg.kind = MA_AGG_SUM_I64;
            out_agg.gpu_agg.col_id = out_col.storage_oid;
            return true;
        }
        int32_t pred_op = 0;
        int64_t cmp_val = 0;
        if (TryMatchCaseOneZeroPredicate(ctx, resolver, *agg.children[0], top_layer,
                                         true, out_col, pred_op, cmp_val)) {
            out_needs_col = true;
            out_agg.col_type = out_col.logical_type;
            out_agg.gpu_agg.kind = MA_AGG_SUM_COND_COUNT;
            out_agg.gpu_agg.col_id = out_col.storage_oid;
            out_agg.gpu_agg.aux_op = pred_op;
            out_agg.gpu_agg.aux_val = cmp_val;
            return true;
        }
        return false;
    }

    // AVG(fixed_int_col)
    if (fname == "avg") {
        if (out_agg.output_type.id() != LogicalTypeId::DOUBLE) {
            return false;
        }
        bool comp = false;
        int64_t comp_min = 0;
        if (!TryResolveDirectFixedColumn(resolver, *agg.children[0], top_layer, true, false,
                                         out_col, comp, comp_min) ||
            !IsSupportedFixedIntegralType(out_col.logical_type.id())) {
            return false;
        }
        out_needs_col = true;
        out_agg.null_on_empty = true;
        out_agg.col_type = out_col.logical_type;
        out_agg.gpu_agg.kind = MA_AGG_AVG_I64;
        out_agg.gpu_agg.col_id = out_col.storage_oid;
        return true;
    }

    // MIN / MAX of fixed col or temporal extract
    if (fname == "min" || fname == "max") {
        const int32_t kind = (fname == "min") ? MA_AGG_MIN_I64 : MA_AGG_MAX_I64;
        out_agg.null_on_empty = true;

        bool comp = false;
        int64_t comp_min = 0;
        if (TryResolveDirectFixedColumn(resolver, *agg.children[0], top_layer, true, true,
                                        out_col, comp, comp_min)) {
            if (!comp && !IsSupportedFixedColumnType(out_agg.output_type.id())) {
                return false;
            }
            if (comp && UnsignedIntRank(out_agg.output_type.id()) == 0) {
                return false;
            }
            out_needs_col = true;
            out_agg.col_type = out_col.logical_type;
            out_agg.compress_integral = comp;
            out_agg.compress_min_val = comp_min;
            out_agg.gpu_agg.kind = kind;
            out_agg.gpu_agg.col_id = out_col.storage_oid;
            out_agg.gpu_agg.aux_op = MA_KEY_IDENTITY;
            out_agg.gpu_agg.aux_val = 0LL;
            return true;
        }

        // Check optional __internal_compress_integral_* around temporal extract inside MIN/MAX
        const Expression *arg = agg.children[0].get();
        if (arg && arg->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = arg->Cast<BoundFunctionExpression>();
            LogicalTypeId comp_type;
            if (IsIntegralCompressFnName(fn.function.name, comp_type) &&
                fn.children.size() == 2 && fn.return_type.id() == comp_type &&
                fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                int64_t mv = 0;
                if (TryExtractConstantForColumn(
                        fn.children[1]->Cast<BoundConstantExpression>().value,
                        fn.children[0]->return_type, mv)) {
                    comp = true;
                    comp_min = mv;
                    arg = fn.children[0].get();
                }
            }
        }
        int32_t tr = MA_KEY_IDENTITY;
        if (arg && TryResolveTemporalTransform(ctx, resolver, *arg, top_layer, out_col, tr)) {
            if (!comp && !IsSupportedFixedIntegralType(out_agg.output_type.id())) {
                return false;
            }
            out_needs_col = true;
            out_agg.col_type = out_col.logical_type;
            out_agg.compress_integral = comp;
            out_agg.compress_min_val = comp_min;
            out_agg.gpu_agg.kind = kind;
            out_agg.gpu_agg.col_id = out_col.storage_oid;
            out_agg.gpu_agg.aux_op = tr;
            out_agg.gpu_agg.aux_val = 0LL;
            return true;
        }
        return false;
    }

    return false;
}

// Extract the linear [GET -> (FILTER|PROJECTION)*] chain below an aggregate, validate
// table eligibility (>= min_rows, read-only checkpointed DuckTable), and extract all
// pushed table_filters and intermediate LOGICAL_FILTER predicates.
bool BuildSubtreeBaseSpec(ClientContext &ctx, LogicalAggregate &agg, uint64_t min_rows,
                          vector<const LogicalOperator *> &layers_out,
                          const LogicalGet *&get_out, DuckTableEntry *&table_out,
                          TqexSubtreeSpec &spec) {
    if (agg.children.size() != 1 || !agg.children[0]) {
        return false;
    }
    if (agg.grouping_sets.size() > 1 || !agg.grouping_functions.empty()) {
        return false;
    }
    if (agg.grouping_sets.size() == 1 && agg.grouping_sets[0].size() != agg.groups.size()) {
        return false;
    }
    if (agg.groups.empty() && agg.expressions.empty()) {
        return false;
    }
    if (static_cast<int32_t>(agg.groups.size()) > TQEX_GPU_MULTI_AGG_MAX_KEYS ||
        static_cast<int32_t>(agg.expressions.size()) > TQEX_GPU_MULTI_AGG_MAX_AGGS) {
        return false;
    }

    // Walk down through optional PROJECTION / FILTER chain to LOGICAL_GET.
    vector<const LogicalOperator *> rev_layers;
    const LogicalOperator *cur = agg.children[0].get();
    while (cur && (cur->type == LogicalOperatorType::LOGICAL_PROJECTION ||
                   cur->type == LogicalOperatorType::LOGICAL_FILTER)) {
        if (cur->children.size() != 1 || !cur->children[0]) {
            return false;
        }
        rev_layers.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->type != LogicalOperatorType::LOGICAL_GET) {
        return false;
    }
    const auto &get = cur->Cast<LogicalGet>();
    if (!get.children.empty() || !get.projected_input.empty() ||
        get.function.name != "seq_scan" || !get.bind_data ||
        get.extra_info.sample_options || !get.extra_info.file_filters.empty()) {
        return false;
    }
    auto &bind = get.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) {
        return false;
    }
    auto &dt = bind.table.Cast<DuckTableEntry>();
    if (!IsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows < min_rows || total_rows == 0ULL || total_rows >= 0xFFFFFFFEULL ||
        total_rows > (1ULL << 30)) {
        return false;
    }

    layers_out.clear();
    layers_out.push_back(&get);
    for (size_t i = rev_layers.size(); i > 0; --i) {
        layers_out.push_back(rev_layers[i - 1]);
    }
    get_out = &get;
    table_out = &dt;

    SubtreeChainResolver resolver {get, dt, layers_out};

    // 1. Extract all pushed table_filters from LOGICAL_GET.
    for (const auto &entry : get.table_filters.filters) {
        if (!entry.second) {
            continue;
        }
        BaseColumnInfo fcol;
        if (!resolver.ResolveLogicalColumn(entry.first, fcol)) {
            if (entry.second->filter_type == TableFilterType::OPTIONAL_FILTER) {
                continue;
            }
            return false;
        }
        const size_t before = spec.filters.size();
        if (!ExtractTableFilterPredicates(ctx, fcol, *entry.second, false,
                                          spec.filters, spec.filter_col_types)) {
            return false;
        }
        if (spec.filters.size() > before) {
            RegisterRequiredCol(spec.required_cols, fcol);
        }
    }

    // 2. Extract all predicates from intermediate LOGICAL_FILTER operators.
    for (size_t li = 1; li < layers_out.size(); ++li) {
        if (layers_out[li]->type != LogicalOperatorType::LOGICAL_FILTER) {
            continue;
        }
        const auto &filt = layers_out[li]->Cast<LogicalFilter>();
        for (const auto &fexpr : filt.expressions) {
            if (!fexpr) {
                continue;
            }
            const size_t before = spec.filters.size();
            if (!ExtractExpressionFilterPredicates(ctx, &resolver, nullptr, *fexpr, li - 1,
                                                   spec.filters, spec.filter_col_types)) {
                return false;
            }
            for (size_t fi = before; fi < spec.filters.size(); ++fi) {
                BaseColumnInfo fc;
                fc.storage_oid = spec.filters[fi].col_id;
                fc.logical_type = spec.filter_col_types[fi];
                RegisterRequiredCol(spec.required_cols, fc);
            }
        }
    }

    // 3. Resolve grouping keys.
    const size_t top_layer = layers_out.size() - 1;
    for (const auto &gexpr : agg.groups) {
        if (!gexpr) {
            return false;
        }
        TqexSubtreeKeyOutput key_out;
        BaseColumnInfo kcol;
        if (!TryResolveGroupKey(ctx, resolver, *gexpr, top_layer, key_out, kcol)) {
            return false;
        }
        RegisterRequiredCol(spec.required_cols, kcol);
        spec.keys.push_back(std::move(key_out));
    }

    // 4. Resolve aggregates.
    for (const auto &aexpr : agg.expressions) {
        if (!aexpr) {
            return false;
        }
        TqexSubtreeAggOutput agg_out;
        bool needs_col = false;
        BaseColumnInfo acol;
        if (!TryResolveAggregate(ctx, resolver, *aexpr, top_layer, agg_out, needs_col, acol)) {
            return false;
        }
        if (needs_col) {
            RegisterRequiredCol(spec.required_cols, acol);
        }
        spec.aggs.push_back(std::move(agg_out));
    }

    // If neither filters, keys, nor aggs needed a fixed column (e.g. bare COUNT(*)),
    // still ensure no problem — res_grouped_fixed_multi_agg handles 0 cols for COUNT(*).
    spec.bind_data = get.bind_data->Copy();
    spec.table_name = dt.name;
    spec.expected_row_count = total_rows;
    return true;
}

// ============================================================================
// 4. Pattern Matchers: Pattern A (Multi-Agg) and Pattern B (Top-N Count)
// ============================================================================

unique_ptr<LogicalOperator> TryMatchMultiAggSubtree(
    ClientContext &ctx, LogicalOperator &op, uint64_t min_rows,
    const shared_ptr<TqexClientContextState> &hook_state) {
    if (op.type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return nullptr;
    }
    auto &agg = op.Cast<LogicalAggregate>();
    agg.ResolveOperatorTypes();

    auto spec = make_shared_ptr<TqexSubtreeSpec>();
    vector<const LogicalOperator *> layers;
    const LogicalGet *get_ptr = nullptr;
    DuckTableEntry *table_ptr = nullptr;
    if (!BuildSubtreeBaseSpec(ctx, agg, min_rows, layers, get_ptr, table_ptr, *spec)) {
        return nullptr;
    }

    auto bindings = agg.GetColumnBindings();
    auto types = agg.types;
    if (bindings.size() != spec->keys.size() + spec->aggs.size() ||
        types.size() != bindings.size()) {
        return nullptr;
    }

    const idx_t est_rows = agg.has_estimated_cardinality
                               ? agg.estimated_cardinality
                               : (spec->keys.empty() ? 1 : spec->expected_row_count);
    return make_uniq<LogicalTqexSubtree>(std::move(bindings), std::move(types),
                                         est_rows, std::move(spec), hook_state);
}

struct TopNTrackedSlot {
    bool valid = false;
    bool is_count = false;
    bool compress_integral = false;
    int64_t compress_min_val = 0;
    LogicalType type;
};

bool EffectiveNullOrderIsLast(ClientContext &ctx, OrderByNullType null_order, OrderType order_type) {
    if (null_order == OrderByNullType::NULLS_LAST) {
        return true;
    }
    if (null_order == OrderByNullType::NULLS_FIRST) {
        return false;
    }
    const auto def = DBConfig::GetConfig(ctx).options.default_null_order;
    if (def == DefaultOrderByNullType::NULLS_LAST) {
        return true;
    }
    if (def == DefaultOrderByNullType::NULLS_LAST_ON_ASC_FIRST_ON_DESC) {
        return order_type == OrderType::ASCENDING;
    }
    if (def == DefaultOrderByNullType::NULLS_FIRST_ON_ASC_LAST_ON_DESC) {
        return order_type == OrderType::DESCENDING;
    }
    return false;
}

// Pattern B: LOGICAL_TOP_N over 0..N pass-through/decompress PROJECTIONs over
// single-key COUNT(*) LOGICAL_AGGREGATE_AND_GROUP_BY (`ORDER BY count DESC [, key ASC] LIMIT K`).
unique_ptr<LogicalOperator> TryMatchTopNCountSubtree(
    ClientContext &ctx, LogicalOperator &op, uint64_t min_rows,
    const shared_ptr<TqexClientContextState> &hook_state) {
    if (op.type != LogicalOperatorType::LOGICAL_TOP_N) {
        return nullptr;
    }
    auto &topn = op.Cast<LogicalTopN>();
    topn.ResolveOperatorTypes();

    if (topn.children.size() != 1 || !topn.children[0] || topn.limit == 0) {
        return nullptr;
    }
    if (topn.offset > 4096 || topn.limit > 4096 - topn.offset) {
        return nullptr;
    }
    if (topn.orders.empty() || topn.orders.size() > 2) {
        return nullptr;
    }

    // Collect 0..N PROJECTION nodes between TOP_N and AGGREGATE.
    vector<const LogicalProjection *> upper_projs_top_down;
    LogicalOperator *cur = topn.children[0].get();
    while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (cur->children.size() != 1 || !cur->children[0]) {
            return nullptr;
        }
        upper_projs_top_down.push_back(&cur->Cast<LogicalProjection>());
        cur = cur->children[0].get();
    }
    if (!cur || cur->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return nullptr;
    }
    auto &agg = cur->Cast<LogicalAggregate>();
    agg.ResolveOperatorTypes();

    auto spec = make_shared_ptr<TqexSubtreeSpec>();
    vector<const LogicalOperator *> lower_layers;
    const LogicalGet *get_ptr = nullptr;
    DuckTableEntry *table_ptr = nullptr;
    if (!BuildSubtreeBaseSpec(ctx, agg, min_rows, lower_layers, get_ptr, table_ptr, *spec)) {
        return nullptr;
    }

    // Must be single direct fixed key + single bare COUNT(*).
    if (spec->keys.size() != 1 || spec->aggs.size() != 1) {
        return nullptr;
    }
    if (spec->keys[0].gpu_key.transform != MA_KEY_IDENTITY ||
        spec->keys[0].wrapper_kind == TqexSubtreeKeyWrapperKind::CASE_MAP ||
        spec->aggs[0].gpu_agg.kind != MA_AGG_COUNT_STAR) {
        return nullptr;
    }

    // Check filter eligibility for res_fixed_count_topn:
    // either 0 filters, or 1 NE filter on the exact same key column.
    if (spec->filters.size() > 1) {
        return nullptr;
    }
    bool has_filter_ne = false;
    int64_t filter_ne_val = 0;
    if (spec->filters.size() == 1) {
        if (spec->filters[0].col_id != spec->keys[0].gpu_key.col_id ||
            spec->filters[0].pred_op != MA_PRED_NE) {
            return nullptr;
        }
        has_filter_ne = true;
        filter_ne_val = spec->filters[0].val;
    }

    // Track bindings bottom-up from AGGREGATE through each upper PROJECTION to TOP_N.
    const auto agg_bindings = agg.GetColumnBindings();
    if (agg_bindings.size() != 2) {
        return nullptr;
    }
    std::unordered_map<uint64_t, TopNTrackedSlot> slot_map;
    auto bkey = [](const ColumnBinding &b) -> uint64_t {
        return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
    };

    TopNTrackedSlot key_slot;
    key_slot.valid = true;
    key_slot.is_count = false;
    key_slot.compress_integral =
        (spec->keys[0].wrapper_kind == TqexSubtreeKeyWrapperKind::COMPRESS_INTEGRAL);
    key_slot.compress_min_val = spec->keys[0].compress_min_val;
    key_slot.type = agg.types[0];
    slot_map[bkey(agg_bindings[0])] = key_slot;

    TopNTrackedSlot cnt_slot;
    cnt_slot.valid = true;
    cnt_slot.is_count = true;
    cnt_slot.type = agg.types[1];
    slot_map[bkey(agg_bindings[1])] = cnt_slot;

    auto resolve_upper_expr = [&](const Expression &e,
                                  const std::unordered_map<uint64_t, TopNTrackedSlot> &cur_map,
                                  TopNTrackedSlot &out_slot) -> bool {
        if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &ref = e.Cast<BoundColumnRefExpression>();
            if (ref.depth != 0) return false;
            auto it = cur_map.find(bkey(ref.binding));
            if (it == cur_map.end() || !it->second.valid) return false;
            out_slot = it->second;
            out_slot.type = e.return_type;
            return true;
        }
        if (e.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = e.Cast<BoundFunctionExpression>();
            if (IsIntegralDecompressFnName(fn.function.name) && fn.children.size() == 2 &&
                fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const auto &ref = fn.children[0]->Cast<BoundColumnRefExpression>();
                if (ref.depth != 0) return false;
                auto it = cur_map.find(bkey(ref.binding));
                if (it == cur_map.end() || !it->second.valid || it->second.is_count ||
                    !it->second.compress_integral) {
                    return false;
                }
                int64_t dec_min = 0;
                if (!TryExtractConstantForColumn(
                        fn.children[1]->Cast<BoundConstantExpression>().value,
                        fn.return_type, dec_min) ||
                    dec_min != it->second.compress_min_val) {
                    return false;
                }
                out_slot = it->second;
                out_slot.compress_integral = false;
                out_slot.compress_min_val = 0;
                out_slot.type = fn.return_type;
                return true;
            }
        }
        return false;
    };

    for (size_t i = upper_projs_top_down.size(); i > 0; --i) {
        const auto *proj = upper_projs_top_down[i - 1];
        std::unordered_map<uint64_t, TopNTrackedSlot> next_map;
        for (idx_t c = 0; c < proj->expressions.size(); ++c) {
            TopNTrackedSlot tracked;
            if (!proj->expressions[c] ||
                !resolve_upper_expr(*proj->expressions[c], slot_map, tracked)) {
                return nullptr;
            }
            next_map[bkey(ColumnBinding(proj->table_index, c))] = tracked;
        }
        slot_map = std::move(next_map);
    }

    // Validate TOP_N orders:
    //   orders[0]: count DESC
    //   orders[1] (optional): key ASC (NULLS LAST, or non-null key column)
    TopNTrackedSlot ord0;
    if (!topn.orders[0].expression ||
        !resolve_upper_expr(*topn.orders[0].expression, slot_map, ord0) ||
        !ord0.is_count || topn.orders[0].type != OrderType::DESCENDING) {
        return nullptr;
    }
    if (topn.orders.size() == 2) {
        TopNTrackedSlot ord1;
        if (!topn.orders[1].expression ||
            !resolve_upper_expr(*topn.orders[1].expression, slot_map, ord1) ||
            ord1.is_count || topn.orders[1].type != OrderType::ASCENDING) {
            return nullptr;
        }
        if (!EffectiveNullOrderIsLast(ctx, topn.orders[1].null_order, OrderType::ASCENDING)) {
            // Only safe if the key column cannot contain NULLs.
            bool proven_no_null = false;
            if (table_ptr) {
                for (const auto &cid : get_ptr->GetColumnIds()) {
                    if (cid.IsVirtualColumn() || cid.IsRowIdColumn()) continue;
                    const auto &cdef = table_ptr->GetColumn(cid.ToLogical());
                    if (static_cast<uint32_t>(cdef.StorageOid()) == spec->keys[0].gpu_key.col_id) {
                        auto stats = table_ptr->GetStatistics(
                            ctx, NumericCast<column_t>(cid.GetPrimaryIndex()));
                        if (stats && !stats->CanHaveNull()) {
                            proven_no_null = true;
                        }
                        break;
                    }
                }
            }
            if (!proven_no_null) {
                return nullptr;
            }
        }
    }

    // Map TOP_N's exact output bindings to TopN output slots.
    auto topn_bindings = topn.GetColumnBindings();
    auto topn_types = topn.types;
    if (topn_bindings.size() != topn_types.size() || topn_bindings.empty()) {
        return nullptr;
    }
    spec->is_topn_count = true;
    spec->topn_limit = static_cast<uint32_t>(topn.limit);
    spec->topn_offset = static_cast<uint32_t>(topn.offset);
    spec->topn_has_filter_ne = has_filter_ne;
    spec->topn_filter_ne_val = filter_ne_val;
    spec->topn_key_storage_oid = spec->keys[0].gpu_key.col_id;
    spec->topn_key_col_type = spec->keys[0].col_type;
    spec->topn_outputs.reserve(topn_bindings.size());

    for (idx_t i = 0; i < topn_bindings.size(); ++i) {
        auto it = slot_map.find(bkey(topn_bindings[i]));
        if (it == slot_map.end() || !it->second.valid) {
            return nullptr;
        }
        TqexSubtreeTopNOutputSlot slot;
        slot.is_count = it->second.is_count;
        slot.output_type = topn_types[i];
        slot.compress_integral = it->second.compress_integral;
        slot.compress_min_val = it->second.compress_min_val;
        if (!slot.is_count && !slot.compress_integral &&
            !IsSupportedFixedColumnType(slot.output_type.id())) {
            return nullptr;
        }
        if (slot.is_count && slot.output_type.id() != LogicalTypeId::BIGINT) {
            return nullptr;
        }
        spec->topn_outputs.push_back(std::move(slot));
    }

    return make_uniq<LogicalTqexSubtree>(std::move(topn_bindings), std::move(topn_types),
                                         topn.limit, std::move(spec), hook_state);
}

// ============================================================================
// 5. Host Transform/Predicate Helpers & Fail-Safe CPU Fallback Execution
// ============================================================================

void CivilFromDaysHost(int64_t z_in, int64_t &y_out, int64_t &m_out, int64_t &d_out) {
    const int64_t z = z_in + 719468LL;
    const int64_t era = (z >= 0LL ? z : z - 146096LL) / 146097LL;
    const uint64_t doe = static_cast<uint64_t>(z - era * 146097LL);
    const uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    const int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
    const uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    const uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    const uint64_t d = doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL;
    const uint64_t m = (mp < 10ULL) ? (mp + 3ULL) : (mp - 9ULL);
    y_out = y + (m <= 2ULL ? 1LL : 0LL);
    m_out = static_cast<int64_t>(m);
    d_out = static_cast<int64_t>(d);
}

bool EvalPredHost(int64_t v, int32_t op, int64_t cmp) {
    switch (op) {
    case MA_PRED_EQ: return v == cmp;
    case MA_PRED_NE: return v != cmp;
    case MA_PRED_LT: return v < cmp;
    case MA_PRED_LE: return v <= cmp;
    case MA_PRED_GT: return v > cmp;
    case MA_PRED_GE: return v >= cmp;
    default: return false;
    }
}

int64_t ApplyTransformHost(int64_t v, int32_t tr, int64_t cmp_val) {
    switch (tr) {
    case MA_KEY_IDENTITY:
        return v;
    case MA_KEY_TS_HOUR: {
        const int64_t kUsPerHour = 3600000000LL;
        const int64_t hrs = (v >= 0LL) ? (v / kUsPerHour) : (((v + 1LL) / kUsPerHour) - 1LL);
        const int64_t h = hrs % 24LL;
        return (h < 0LL) ? (h + 24LL) : h;
    }
    case MA_KEY_TS_MINUTE: {
        const int64_t kUsPerMin = 60000000LL;
        const int64_t mins = (v >= 0LL) ? (v / kUsPerMin) : (((v + 1LL) / kUsPerMin) - 1LL);
        const int64_t m = mins % 60LL;
        return (m < 0LL) ? (m + 60LL) : m;
    }
    case MA_KEY_DATE_DAY: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDaysHost(v, y, m, d);
        return d;
    }
    case MA_KEY_DATE_MONTH: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDaysHost(v, y, m, d);
        return m;
    }
    case MA_KEY_DATE_YEAR: {
        int64_t y = 0, m = 0, d = 0;
        CivilFromDaysHost(v, y, m, d);
        return y;
    }
    case MA_KEY_COND_NE: return (v != cmp_val) ? 1LL : 0LL;
    case MA_KEY_COND_EQ: return (v == cmp_val) ? 1LL : 0LL;
    case MA_KEY_COND_GT: return (v > cmp_val) ? 1LL : 0LL;
    case MA_KEY_COND_GE: return (v >= cmp_val) ? 1LL : 0LL;
    case MA_KEY_COND_LT: return (v < cmp_val) ? 1LL : 0LL;
    case MA_KEY_COND_LE: return (v <= cmp_val) ? 1LL : 0LL;
    default:
        return v;
    }
}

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

struct SubtreeMaterializedResult {
    bool initialized = false;
    bool used_gpu = false;
    bool is_topn_result = false;
    size_t num_rows = 0;
    size_t emit_offset = 0;

    // Pattern A column-major output buffers (stride = col_stride, populated [0..num_rows-1])
    size_t col_stride = 0;
    std::unique_ptr<int64_t[]> keys_buf;
    std::unique_ptr<uint8_t[]> key_nulls_buf;
    std::unique_ptr<uint64_t[]> agg_lo_buf;
    std::unique_ptr<int64_t[]> agg_hi_buf;
    std::unique_ptr<int64_t[]> agg_cnt_buf;

    // Pattern B Top-N result rows (already sliced to [offset, offset + limit))
    std::vector<FixedCountRow> topn_rows;
};

struct CpuGroupKey {
    int64_t k0 = 0;
    int64_t k1 = 0;
    uint8_t null_mask = 0;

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

struct CpuGroupAcc {
    uint64_t rows = 0;
    uint64_t lo[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    int64_t hi[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    int64_t cnt[TQEX_GPU_MULTI_AGG_MAX_AGGS];
    std::vector<std::unordered_set<int64_t>> distinct_sets;

    void Init(const TqexSubtreeSpec &spec) {
        rows = 0;
        size_t num_dist = 0;
        for (size_t a = 0; a < spec.aggs.size(); ++a) {
            hi[a] = 0;
            cnt[a] = 0;
            if (spec.aggs[a].gpu_agg.kind == MA_AGG_MIN_I64) {
                lo[a] = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            } else if (spec.aggs[a].gpu_agg.kind == MA_AGG_MAX_I64) {
                lo[a] = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
            } else {
                lo[a] = 0ULL;
            }
            if (spec.aggs[a].gpu_agg.kind == MA_AGG_COUNT_DISTINCT_I64) {
                ++num_dist;
            }
        }
        distinct_sets.resize(num_dist);
    }
};

void AddI128Host(uint64_t &lo, int64_t &hi, int64_t v) {
    const uint64_t u = static_cast<uint64_t>(v);
    const uint64_t nlo = lo + u;
    const int64_t carry = (nlo < lo) ? 1LL : 0LL;
    lo = nlo;
    hi += (v < 0LL ? -1LL : 0LL) + carry;
}

void AddI128PairHost(uint64_t &lo, int64_t &hi, uint64_t d_lo, int64_t d_hi) {
    const uint64_t nlo = lo + d_lo;
    const int64_t carry = (nlo < lo) ? 1LL : 0LL;
    lo = nlo;
    hi += d_hi + carry;
}

// Merge GPU output rows where a CASE_MAP key column had SQL NULLs (merging key_null==1 into key==0).
// Returns false if merging is impossible (i.e. CASE_MAP saw NULLs AND COUNT(DISTINCT) is present).
bool FixupCaseMapNullGroups(const TqexSubtreeSpec &spec, SubtreeMaterializedResult &res) {
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();
    if (nk == 0 || res.num_rows == 0) {
        return true;
    }
    bool has_case_key = false;
    for (size_t k = 0; k < nk; ++k) {
        if (spec.keys[k].wrapper_kind == TqexSubtreeKeyWrapperKind::CASE_MAP) {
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
        if (spec.keys[k].wrapper_kind != TqexSubtreeKeyWrapperKind::CASE_MAP) {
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

    // Cannot merge COUNT(DISTINCT) across colliding groups; signal CPU fallback.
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
            if (spec.keys[k].wrapper_kind == TqexSubtreeKeyWrapperKind::CASE_MAP && kn != 0u) {
                kv = 0LL;
                kn = 0u;
            }
            if (k == 0) {
                gk.k0 = kv;
                if (kn) gk.null_mask |= 1u;
            } else {
                gk.k1 = kv;
                if (kn) gk.null_mask |= 2u;
            }
        }
        auto it = merged.find(gk);
        if (it == merged.end()) {
            MergedAcc acc {};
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

// Fail-safe in-process CPU scan over DataTable so a replaced subtree can NEVER fail or crash.
void ExecuteCpuFallbackScan(ClientContext &ctx, DuckTableEntry &dt,
                            const TqexSubtreeSpec &spec, SubtreeMaterializedResult &res) {
    res.used_gpu = false;
    res.topn_rows.clear();

    // Map storage_oid -> local scan column index.
    std::unordered_map<uint32_t, idx_t> oid_to_scan;
    vector<StorageIndex> scan_cols;
    vector<LogicalType> scan_types;
    for (const auto &c : spec.required_cols) {
        oid_to_scan[c.storage_oid] = scan_cols.size();
        scan_cols.emplace_back(c.storage_oid);
        scan_types.push_back(c.logical_type);
    }
    // If bare COUNT(*) with 0 referenced columns, scan column 0 so DuckDB yields chunks.
    if (scan_cols.empty()) {
        const auto &c0 = dt.GetColumn(LogicalIndex(0));
        scan_cols.emplace_back(c0.StorageOid());
        scan_types.push_back(c0.GetType());
    }

    auto &tx = DuckTransaction::Get(ctx, dt.catalog);
    TableScanState scan_state;
    dt.GetStorage().InitializeScan(ctx, tx, scan_state, scan_cols, nullptr);

    DataChunk chunk;
    chunk.Initialize(ctx, scan_types);

    const size_t nf = spec.filters.size();
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();

    vector<idx_t> filt_cidx(nf), key_cidx(nk), agg_cidx(na, 0);
    vector<int> agg_dist_idx(na, -1);
    int dist_counter = 0;
    for (size_t f = 0; f < nf; ++f) filt_cidx[f] = oid_to_scan[spec.filters[f].col_id];
    for (size_t k = 0; k < nk; ++k) key_cidx[k] = oid_to_scan[spec.keys[k].gpu_key.col_id];
    for (size_t a = 0; a < na; ++a) {
        if (spec.aggs[a].gpu_agg.kind != MA_AGG_COUNT_STAR) {
            agg_cidx[a] = oid_to_scan[spec.aggs[a].gpu_agg.col_id];
        }
        if (spec.aggs[a].gpu_agg.kind == MA_AGG_COUNT_DISTINCT_I64) {
            agg_dist_idx[a] = dist_counter++;
        }
    }

    CpuGroupAcc ungrouped_acc;
    if (nk == 0) {
        ungrouped_acc.Init(spec);
    }
    std::unordered_map<CpuGroupKey, CpuGroupAcc, CpuGroupKeyHash> groups;

    vector<UnifiedVectorFormat> fmts(scan_cols.size());
    for (;;) {
        chunk.Reset();
        dt.GetStorage().Scan(tx, chunk, scan_state);
        const idx_t n = chunk.size();
        if (n == 0) {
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
                    if (!is_null) { pass = false; break; }
                    continue;
                }
                if (op == MA_PRED_IS_NOT_NULL) {
                    if (is_null) { pass = false; break; }
                    continue;
                }
                if (is_null) {
                    pass = false;
                    break;
                }
                const int64_t v = ReadUnifiedFixedHost(fmts[ci], scan_types[ci].id(), j);
                if (!EvalPredHost(v, op, spec.filters[f].val)) {
                    pass = false;
                    break;
                }
            }
            if (!pass) {
                continue;
            }

            CpuGroupAcc *acc_ptr = nullptr;
            if (nk == 0) {
                acc_ptr = &ungrouped_acc;
            } else {
                CpuGroupKey gk;
                for (size_t k = 0; k < nk; ++k) {
                    const idx_t ci = key_cidx[k];
                    const auto j = fmts[ci].sel->get_index(row);
                    const bool is_null = !fmts[ci].validity.RowIsValid(j);
                    int64_t kv = 0;
                    bool out_null = is_null;
                    if (!is_null) {
                        const int64_t raw = ReadUnifiedFixedHost(fmts[ci], scan_types[ci].id(), j);
                        kv = ApplyTransformHost(raw, spec.keys[k].gpu_key.transform,
                                                spec.keys[k].gpu_key.cmp_val);
                    } else if (spec.keys[k].wrapper_kind == TqexSubtreeKeyWrapperKind::CASE_MAP) {
                        // SQL CASE WHEN NULL op const evaluates to ELSE (0, non-null)
                        kv = 0;
                        out_null = false;
                    }
                    if (k == 0) {
                        gk.k0 = kv;
                        if (out_null) gk.null_mask |= 1u;
                    } else {
                        gk.k1 = kv;
                        if (out_null) gk.null_mask |= 2u;
                    }
                }
                auto it = groups.find(gk);
                if (it == groups.end()) {
                    auto ins = groups.emplace(gk, CpuGroupAcc());
                    ins.first->second.Init(spec);
                    acc_ptr = &ins.first->second;
                } else {
                    acc_ptr = &it->second;
                }
            }

            acc_ptr->rows++;
            for (size_t a = 0; a < na; ++a) {
                const auto &as = spec.aggs[a].gpu_agg;
                if (as.kind == MA_AGG_COUNT_STAR) {
                    continue;
                }
                const idx_t ci = agg_cidx[a];
                const auto j = fmts[ci].sel->get_index(row);
                const bool is_null = !fmts[ci].validity.RowIsValid(j);
                if (is_null) {
                    continue;
                }
                const int64_t raw = ReadUnifiedFixedHost(fmts[ci], scan_types[ci].id(), j);
                switch (as.kind) {
                case MA_AGG_COUNT_NONNULL:
                    acc_ptr->lo[a]++;
                    break;
                case MA_AGG_SUM_I64:
                case MA_AGG_AVG_I64:
                    AddI128Host(acc_ptr->lo[a], acc_ptr->hi[a], raw);
                    acc_ptr->cnt[a]++;
                    break;
                case MA_AGG_MIN_I64: {
                    const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
                    if (acc_ptr->cnt[a] == 0 || tv < static_cast<int64_t>(acc_ptr->lo[a])) {
                        acc_ptr->lo[a] = static_cast<uint64_t>(tv);
                    }
                    acc_ptr->cnt[a]++;
                    break;
                }
                case MA_AGG_MAX_I64: {
                    const int64_t tv = ApplyTransformHost(raw, as.aux_op, as.aux_val);
                    if (acc_ptr->cnt[a] == 0 || tv > static_cast<int64_t>(acc_ptr->lo[a])) {
                        acc_ptr->lo[a] = static_cast<uint64_t>(tv);
                    }
                    acc_ptr->cnt[a]++;
                    break;
                }
                case MA_AGG_SUM_COND_COUNT:
                    if (EvalPredHost(raw, as.aux_op, as.aux_val)) {
                        acc_ptr->lo[a]++;
                    }
                    break;
                case MA_AGG_COUNT_DISTINCT_I64:
                    acc_ptr->distinct_sets[static_cast<size_t>(agg_dist_idx[a])].insert(raw);
                    break;
                default:
                    break;
                }
            }
        }
    }

    if (spec.is_topn_count) {
        res.is_topn_result = true;
        std::vector<FixedCountRow> all_rows;
        all_rows.reserve(groups.size());
        for (const auto &kv : groups) {
            FixedCountRow r {};
            r.key = kv.first.k0;
            r.count = kv.second.rows;
            r.is_null = (kv.first.null_mask & 1u) ? 1 : 0;
            all_rows.push_back(r);
        }
        auto cmp = [](const FixedCountRow &a, const FixedCountRow &b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.is_null != b.is_null) return !a.is_null;
            return a.key < b.key;
        };
        const size_t window = static_cast<size_t>(spec.topn_offset) + static_cast<size_t>(spec.topn_limit);
        if (all_rows.size() > window) {
            std::partial_sort(all_rows.begin(), all_rows.begin() + static_cast<ptrdiff_t>(window),
                              all_rows.end(), cmp);
            all_rows.resize(window);
        } else {
            std::sort(all_rows.begin(), all_rows.end(), cmp);
        }
        if (spec.topn_offset < all_rows.size()) {
            res.topn_rows.assign(all_rows.begin() + static_cast<ptrdiff_t>(spec.topn_offset),
                                 all_rows.end());
        }
        res.num_rows = res.topn_rows.size();
        return;
    }

    res.is_topn_result = false;
    const size_t G = (nk == 0) ? 1u : groups.size();
    res.col_stride = G;
    res.num_rows = G;
    if (G == 0) {
        return;
    }
    if (nk > 0) {
        res.keys_buf.reset(new int64_t[nk * G]);
        res.key_nulls_buf.reset(new uint8_t[nk * G]);
    }
    if (na > 0) {
        res.agg_lo_buf.reset(new uint64_t[na * G]);
        res.agg_hi_buf.reset(new int64_t[na * G]);
        res.agg_cnt_buf.reset(new int64_t[na * G]);
    }

    auto write_acc = [&](size_t g, const CpuGroupAcc &acc) {
        for (size_t a = 0; a < na; ++a) {
            const size_t pos = a * G + g;
            res.agg_hi_buf[pos] = 0LL;
            switch (spec.aggs[a].gpu_agg.kind) {
            case MA_AGG_COUNT_STAR:
                res.agg_lo_buf[pos] = acc.rows;
                res.agg_cnt_buf[pos] = static_cast<int64_t>(acc.rows);
                break;
            case MA_AGG_COUNT_NONNULL:
                res.agg_lo_buf[pos] = acc.lo[a];
                res.agg_cnt_buf[pos] = static_cast<int64_t>(acc.lo[a]);
                break;
            case MA_AGG_SUM_I64:
            case MA_AGG_AVG_I64:
                res.agg_lo_buf[pos] = acc.cnt[a] > 0 ? acc.lo[a] : 0ULL;
                res.agg_hi_buf[pos] = acc.cnt[a] > 0 ? acc.hi[a] : 0LL;
                res.agg_cnt_buf[pos] = acc.cnt[a];
                break;
            case MA_AGG_MIN_I64:
            case MA_AGG_MAX_I64:
                res.agg_lo_buf[pos] = acc.cnt[a] > 0 ? acc.lo[a] : 0ULL;
                res.agg_cnt_buf[pos] = acc.cnt[a];
                break;
            case MA_AGG_SUM_COND_COUNT:
                res.agg_lo_buf[pos] = acc.lo[a];
                res.agg_cnt_buf[pos] = static_cast<int64_t>(acc.rows);
                break;
            case MA_AGG_COUNT_DISTINCT_I64: {
                const uint64_t dc = static_cast<uint64_t>(
                    acc.distinct_sets[static_cast<size_t>(agg_dist_idx[a])].size());
                res.agg_lo_buf[pos] = dc;
                res.agg_cnt_buf[pos] = static_cast<int64_t>(dc);
                break;
            }
            default:
                break;
            }
        }
    };

    if (nk == 0) {
        write_acc(0, ungrouped_acc);
    } else {
        size_t g = 0;
        for (const auto &kv : groups) {
            res.keys_buf[g] = kv.first.k0;
            res.key_nulls_buf[g] = (kv.first.null_mask & 1u) ? 1u : 0u;
            if (nk == 2) {
                res.keys_buf[G + g] = kv.first.k1;
                res.key_nulls_buf[G + g] = (kv.first.null_mask & 2u) ? 1u : 0u;
            }
            write_acc(g, kv.second);
            ++g;
        }
    }
}

// ============================================================================
// 6. GPU Execution Orchestration (Dynamic max_out + Uninitialized Buffers)
// ============================================================================

uint64_t KeyDomainUpperBound(const TqexSubtreeKeyOutput &k) {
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
            return 0ULL; // unbounded
        }
    default:
        return 0ULL;
    }
}

std::vector<int> BuildMaxOutLadder(const TqexSubtreeSpec &spec, uint64_t total_rows) {
    const size_t nk = spec.keys.size();
    if (nk == 0) {
        return {1};
    }

    // Check if product of small-domain bounds fits <= 65536.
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
        const int cap = static_cast<int>(std::min<uint64_t>(max_possible, std::max<uint64_t>(domain_prod, 64ULL)));
        return {cap};
    }

    // Choose host-memory-safe max cap (using uninitialized new[], only [0..G-1] faults RAM).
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
    const uint64_t upper_cap = std::min<uint64_t>(max_possible, std::max<uint64_t>(host_cap, 24000000ULL));

    std::vector<int> ladder;
    auto push_cap = [&](uint64_t c) {
        const int ci = static_cast<int>(std::min<uint64_t>(c, upper_cap));
        if (ci > 0 && (ladder.empty() || ci > ladder.back())) {
            ladder.push_back(ci);
        }
    };

    if (any_64bit) {
        // On large tables with 64-bit keys, avoid wasting a full GPU pass on a too-small initial cap.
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
                       const TqexSubtreeSpec &spec, SubtreeMaterializedResult &res) {
    if (SubtreeForceCpuFallback()) {
        return false;
    }
    const GpuColumnStoreAPI *store = ResolveSubtreeGpuStore();
    if (!store) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0ULL || total_rows != spec.expected_row_count) {
        return false;
    }

    // Ensure every referenced fixed column is resident in GPU VRAM (single-pass multi-column upload).
    if (!EnsureSubtreeGpuFixedColumns(ctx, dt, spec.required_cols, store)) {
        return false;
    }
    const uint64_t table_hash = ComputeGpuTableHash(dt);

    // Pattern B fast path: res_fixed_count_topn (~20ms even on 17.6M BIGINT groups!)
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
        // If res_fixed_count_topn declined (e.g. rc == 1), fall through to multi_agg + partial_sort!
    }

    // General fast path: ungrouped unfiltered single COUNT(DISTINCT fixed_col) -> res_distinct_i64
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
    for (const auto &k : spec.keys) {
        gpu_keys.push_back(k.gpu_key);
    }
    std::vector<TqexGpuMultiAggSpec> gpu_aggs;
    gpu_aggs.reserve(spec.aggs.size());
    bool needs_hi = false;
    for (const auto &a : spec.aggs) {
        gpu_aggs.push_back(a.gpu_agg);
        if (a.gpu_agg.kind == MA_AGG_SUM_I64 || a.gpu_agg.kind == MA_AGG_AVG_I64) {
            needs_hi = true;
        }
    }

    const size_t nk = gpu_keys.size();
    const size_t na = gpu_aggs.size();
    const auto ladder = BuildMaxOutLadder(spec, total_rows);

    for (size_t li = 0; li < ladder.size(); ++li) {
        const int max_out = ladder[li];
        const size_t stride = static_cast<size_t>(max_out);

        // Use uninitialized new[] so Linux only page-faults [0..G-1] written by D2H memcpy.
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
                // Convert Pattern A output into Pattern B Top-N rows via partial_sort.
                std::vector<FixedCountRow> all_rows(G);
                for (size_t g = 0; g < G; ++g) {
                    all_rows[g].key = out_keys[g];
                    all_rows[g].count = out_agg_lo[g];
                    all_rows[g].is_null = out_key_nulls[g] ? 1 : 0;
                    all_rows[g]._pad = 0;
                }
                auto cmp = [](const FixedCountRow &a, const FixedCountRow &b) {
                    if (a.count != b.count) return a.count > b.count;
                    if (a.is_null != b.is_null) return !a.is_null;
                    return a.key < b.key;
                };
                const size_t window =
                    static_cast<size_t>(spec.topn_offset) + static_cast<size_t>(spec.topn_limit);
                if (all_rows.size() > window) {
                    std::partial_sort(all_rows.begin(),
                                      all_rows.begin() + static_cast<ptrdiff_t>(window),
                                      all_rows.end(), cmp);
                    all_rows.resize(window);
                } else {
                    std::sort(all_rows.begin(), all_rows.end(), cmp);
                }
                res.used_gpu = true;
                res.is_topn_result = true;
                res.topn_rows.clear();
                if (spec.topn_offset < all_rows.size()) {
                    res.topn_rows.assign(
                        all_rows.begin() + static_cast<ptrdiff_t>(spec.topn_offset),
                        all_rows.end());
                }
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
                return false; // CASE_MAP saw SQL NULLs with COUNT(DISTINCT) -> run exact CPU fallback
            }
            return true;
        }

        if (rc != -2) {
            return false; // device error -> fail-safe CPU fallback
        }

        // Check if a required column got evicted; if so, stop retrying and run CPU fallback.
        for (const auto &col : spec.required_cols) {
            if (!IsResidentFixedLayout(store->has_col({table_hash, total_rows, col.storage_oid, 0u}))) {
                return false;
            }
        }
    }
    return false;
}

// ============================================================================
// 7. Fast Vectorized DuckDB Output Chunk Emission
// ============================================================================

template <class DstT>
void WriteIntegralScalarTyped(Vector &vec, const int64_t *src_vals, const uint8_t *src_nulls,
                              bool compress_integral, int64_t compress_min,
                              size_t start, idx_t count) {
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

void WriteIntegralScalarColumn(Vector &vec, LogicalTypeId out_tid,
                               const int64_t *src_vals, const uint8_t *src_nulls,
                               bool compress_integral, int64_t compress_min,
                               size_t start, idx_t count) {
    switch (out_tid) {
    case LogicalTypeId::TINYINT:
        WriteIntegralScalarTyped<int8_t>(vec, src_vals, src_nulls, compress_integral, compress_min, start, count);
        break;
    case LogicalTypeId::SMALLINT:
        WriteIntegralScalarTyped<int16_t>(vec, src_vals, src_nulls, compress_integral, compress_min, start, count);
        break;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
        WriteIntegralScalarTyped<int32_t>(vec, src_vals, src_nulls, compress_integral, compress_min, start, count);
        break;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        WriteIntegralScalarTyped<int64_t>(vec, src_vals, src_nulls, compress_integral, compress_min, start, count);
        break;
    case LogicalTypeId::UTINYINT:
        WriteIntegralScalarTyped<uint8_t>(vec, src_vals, src_nulls, compress_integral, compress_min, start, count);
        break;
    case LogicalTypeId::USMALLINT:
        WriteIntegralScalarTyped<uint16_t>(vec, src_vals, src_nulls, compress_integral, compress_min, start, count);
        break;
    case LogicalTypeId::UINTEGER:
        WriteIntegralScalarTyped<uint32_t>(vec, src_vals, src_nulls, compress_integral, compress_min, start, count);
        break;
    case LogicalTypeId::UBIGINT:
        WriteIntegralScalarTyped<uint64_t>(vec, src_vals, src_nulls, compress_integral, compress_min, start, count);
        break;
    default:
        throw InternalException("Unsupported scalar output type in PhysicalTqexSubtree");
    }
}

void WriteCaseMapKeyColumn(DataChunk &chunk, idx_t col_idx, const TqexSubtreeKeyOutput &k,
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
                if (t_null) validity.SetInvalid(r);
                else dst[r] = StringVector::AddString(vec, t_str);
            } else {
                if (f_null) validity.SetInvalid(r);
                else dst[r] = StringVector::AddString(vec, f_str);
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

template <class DstT>
void WriteMinMaxTyped(Vector &vec, const uint64_t *lo, const int64_t *cnt,
                      bool compress_integral, int64_t compress_min,
                      size_t start, idx_t count) {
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

template <class DstT>
void WriteTopNKeyTyped(Vector &vec, const std::vector<FixedCountRow> &rows,
                       bool compress_integral, int64_t compress_min,
                       size_t start, idx_t count) {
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

void WriteAggColumn(Vector &vec, const TqexSubtreeAggOutput &a,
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

    if (kind == MA_AGG_SUM_COND_COUNT) {
        if (out_tid == LogicalTypeId::HUGEINT) {
            auto *dst = FlatVector::GetData<hugeint_t>(vec);
            for (idx_t r = 0; r < count; ++r) {
                const size_t idx = start + static_cast<size_t>(r);
                if (a.null_on_empty && cnt[idx] == 0) {
                    validity.SetInvalid(r);
                    dst[r] = hugeint_t(0);
                } else {
                    dst[r].lower = lo[idx];
                    dst[r].upper = 0LL;
                }
            }
        } else {
            auto *dst = FlatVector::GetData<int64_t>(vec);
            for (idx_t r = 0; r < count; ++r) {
                const size_t idx = start + static_cast<size_t>(r);
                if (a.null_on_empty && cnt[idx] == 0) {
                    validity.SetInvalid(r);
                    dst[r] = 0LL;
                } else {
                    dst[r] = static_cast<int64_t>(lo[idx]);
                }
            }
        }
        return;
    }

    if (kind == MA_AGG_SUM_I64) {
        if (out_tid == LogicalTypeId::HUGEINT) {
            auto *dst = FlatVector::GetData<hugeint_t>(vec);
            for (idx_t r = 0; r < count; ++r) {
                const size_t idx = start + static_cast<size_t>(r);
                if (cnt[idx] == 0) {
                    validity.SetInvalid(r);
                    dst[r] = hugeint_t(0);
                } else {
                    dst[r].lower = lo[idx];
                    dst[r].upper = hi ? hi[idx] : 0LL;
                }
            }
        } else {
            auto *dst = FlatVector::GetData<int64_t>(vec);
            for (idx_t r = 0; r < count; ++r) {
                const size_t idx = start + static_cast<size_t>(r);
                if (cnt[idx] == 0) {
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
        switch (out_tid) {
        case LogicalTypeId::TINYINT:
            WriteMinMaxTyped<int8_t>(vec, lo, cnt, a.compress_integral, a.compress_min_val, start, count);
            break;
        case LogicalTypeId::SMALLINT:
            WriteMinMaxTyped<int16_t>(vec, lo, cnt, a.compress_integral, a.compress_min_val, start, count);
            break;
        case LogicalTypeId::INTEGER:
        case LogicalTypeId::DATE:
            WriteMinMaxTyped<int32_t>(vec, lo, cnt, a.compress_integral, a.compress_min_val, start, count);
            break;
        case LogicalTypeId::BIGINT:
        case LogicalTypeId::TIMESTAMP:
        case LogicalTypeId::TIMESTAMP_TZ:
            WriteMinMaxTyped<int64_t>(vec, lo, cnt, a.compress_integral, a.compress_min_val, start, count);
            break;
        case LogicalTypeId::UTINYINT:
            WriteMinMaxTyped<uint8_t>(vec, lo, cnt, a.compress_integral, a.compress_min_val, start, count);
            break;
        case LogicalTypeId::USMALLINT:
            WriteMinMaxTyped<uint16_t>(vec, lo, cnt, a.compress_integral, a.compress_min_val, start, count);
            break;
        case LogicalTypeId::UINTEGER:
            WriteMinMaxTyped<uint32_t>(vec, lo, cnt, a.compress_integral, a.compress_min_val, start, count);
            break;
        case LogicalTypeId::UBIGINT:
            WriteMinMaxTyped<uint64_t>(vec, lo, cnt, a.compress_integral, a.compress_min_val, start, count);
            break;
        default:
            throw InternalException("Unsupported MIN/MAX output type in PhysicalTqexSubtree");
        }
        return;
    }

    throw InternalException("Unsupported aggregate kind in PhysicalTqexSubtree");
}

void EmitTopNChunk(const TqexSubtreeSpec &spec, const SubtreeMaterializedResult &res,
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
        switch (slot.output_type.id()) {
        case LogicalTypeId::TINYINT:
            WriteTopNKeyTyped<int8_t>(vec, res.topn_rows, slot.compress_integral, slot.compress_min_val, start, count);
            break;
        case LogicalTypeId::SMALLINT:
            WriteTopNKeyTyped<int16_t>(vec, res.topn_rows, slot.compress_integral, slot.compress_min_val, start, count);
            break;
        case LogicalTypeId::INTEGER:
        case LogicalTypeId::DATE:
            WriteTopNKeyTyped<int32_t>(vec, res.topn_rows, slot.compress_integral, slot.compress_min_val, start, count);
            break;
        case LogicalTypeId::BIGINT:
        case LogicalTypeId::TIMESTAMP:
        case LogicalTypeId::TIMESTAMP_TZ:
            WriteTopNKeyTyped<int64_t>(vec, res.topn_rows, slot.compress_integral, slot.compress_min_val, start, count);
            break;
        case LogicalTypeId::UTINYINT:
            WriteTopNKeyTyped<uint8_t>(vec, res.topn_rows, slot.compress_integral, slot.compress_min_val, start, count);
            break;
        case LogicalTypeId::USMALLINT:
            WriteTopNKeyTyped<uint16_t>(vec, res.topn_rows, slot.compress_integral, slot.compress_min_val, start, count);
            break;
        case LogicalTypeId::UINTEGER:
            WriteTopNKeyTyped<uint32_t>(vec, res.topn_rows, slot.compress_integral, slot.compress_min_val, start, count);
            break;
        case LogicalTypeId::UBIGINT:
            WriteTopNKeyTyped<uint64_t>(vec, res.topn_rows, slot.compress_integral, slot.compress_min_val, start, count);
            break;
        default:
            throw InternalException("Unsupported Top-N key output type in PhysicalTqexSubtree");
        }
    }
}

void EmitMultiAggChunk(const TqexSubtreeSpec &spec, const SubtreeMaterializedResult &res,
                       size_t start, idx_t count, DataChunk &chunk) {
    chunk.SetCardinality(count);
    const size_t stride = res.col_stride;
    const size_t nk = spec.keys.size();
    const size_t na = spec.aggs.size();

    for (size_t k = 0; k < nk; ++k) {
        const auto &ks = spec.keys[k];
        const int64_t *kvals = res.keys_buf.get() + k * stride;
        const uint8_t *knulls = res.key_nulls_buf.get() + k * stride;
        if (ks.wrapper_kind == TqexSubtreeKeyWrapperKind::CASE_MAP) {
            WriteCaseMapKeyColumn(chunk, static_cast<idx_t>(k), ks, kvals, knulls, start, count);
        } else {
            WriteIntegralScalarColumn(
                chunk.data[k], ks.output_type.id(), kvals, knulls,
                ks.wrapper_kind == TqexSubtreeKeyWrapperKind::COMPRESS_INTEGRAL,
                ks.compress_min_val, start, count);
        }
    }
    for (size_t a = 0; a < na; ++a) {
        const uint64_t *lo = res.agg_lo_buf.get() + a * stride;
        const int64_t *hi = res.agg_hi_buf ? (res.agg_hi_buf.get() + a * stride) : nullptr;
        const int64_t *cnt = res.agg_cnt_buf.get() + a * stride;
        WriteAggColumn(chunk.data[nk + a], spec.aggs[a], lo, hi, cnt, start, count);
    }
}

struct PhysicalTqexSubtreeGlobalState : public GlobalSourceState {
    explicit PhysicalTqexSubtreeGlobalState(idx_t max_threads_p)
        : max_threads(max_threads_p), init_done(false), next_offset(0) {
    }

    idx_t MaxThreads() override {
        return max_threads;
    }

    idx_t max_threads;
    std::mutex init_mu;
    std::atomic<bool> init_done;
    std::exception_ptr init_error;
    std::atomic<size_t> next_offset;
    SubtreeMaterializedResult result;
};

idx_t ComputeSubtreeSourceThreads(ClientContext &context, const TqexSubtreeSpec *spec) {
    if (!spec || spec->is_topn_count || spec->keys.empty()) {
        return 1;
    }
    uint64_t domain_prod = 1ULL;
    bool bounded_small = true;
    for (const auto &k : spec->keys) {
        const uint64_t ub = KeyDomainUpperBound(k);
        if (ub == 0ULL) {
            bounded_small = false;
            break;
        }
        if (domain_prod <= 4096ULL) {
            domain_prod *= ub;
        }
    }
    if (bounded_small && domain_prod <= 4096ULL) {
        return 1;
    }
    const idx_t hw = idx_t(TaskScheduler::GetScheduler(context).NumberOfThreads());
    return std::max<idx_t>(1, std::min<idx_t>(8, hw));
}

size_t WalkAndPushDown(ClientContext &context, unique_ptr<LogicalOperator> &node,
                       uint64_t min_rows,
                       const shared_ptr<TqexClientContextState> &hook_state) {
    if (!node) {
        return 0;
    }
    if (node->type == LogicalOperatorType::LOGICAL_TOP_N) {
        if (auto replacement = TryMatchTopNCountSubtree(context, *node, min_rows, hook_state)) {
            node = std::move(replacement);
            return 1;
        }
    }
    if (node->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        if (auto replacement = TryMatchMultiAggSubtree(context, *node, min_rows, hook_state)) {
            node = std::move(replacement);
            return 1;
        }
    }
    size_t replaced = 0;
    for (auto &child : node->children) {
        replaced += WalkAndPushDown(context, child, min_rows, hook_state);
    }
    return replaced;
}

} // namespace

// ============================================================================
// 8. LogicalTqexSubtree Implementation
// ============================================================================

LogicalTqexSubtree::LogicalTqexSubtree(vector<ColumnBinding> output_bindings_p,
                                       vector<LogicalType> output_types_p,
                                       idx_t estimated_rows_p,
                                       shared_ptr<const TqexSubtreeSpec> spec_p,
                                       shared_ptr<TqexClientContextState> hook_state_p)
    : output_bindings(std::move(output_bindings_p)),
      output_types(std::move(output_types_p)),
      estimated_rows(estimated_rows_p),
      spec(std::move(spec_p)),
      hook_state(std::move(hook_state_p)) {
    types = output_types;
    has_estimated_cardinality = true;
    estimated_cardinality = estimated_rows;
}

PhysicalOperator &LogicalTqexSubtree::CreatePlan(ClientContext &context,
                                                 PhysicalPlanGenerator &planner) {
    return planner.Make<PhysicalTqexSubtree>(output_types, estimated_rows, spec, hook_state);
}

vector<ColumnBinding> LogicalTqexSubtree::GetColumnBindings() {
    return output_bindings;
}

void LogicalTqexSubtree::ResolveColumnBindings(ColumnBindingResolver &res,
                                               vector<ColumnBinding> &bindings) {
    bindings = output_bindings;
}

vector<idx_t> LogicalTqexSubtree::GetTableIndex() const {
    vector<idx_t> result;
    for (const auto &b : output_bindings) {
        if (std::find(result.begin(), result.end(), b.table_index) == result.end()) {
            result.push_back(b.table_index);
        }
    }
    return result;
}

idx_t LogicalTqexSubtree::EstimateCardinality(ClientContext &context) {
    return estimated_rows;
}

string LogicalTqexSubtree::GetName() const {
    return "TQEX_GPU_SUBTREE";
}

string LogicalTqexSubtree::GetExtensionName() const {
    return "tqex_planner";
}

InsertionOrderPreservingMap<string> LogicalTqexSubtree::ParamsToString() const {
    InsertionOrderPreservingMap<string> result;
    if (spec) {
        result["mode"] = spec->is_topn_count ? "fixed_count_topn" : "grouped_fixed_multi_agg";
        result["filters"] = std::to_string(spec->filters.size());
        result["keys"] = std::to_string(spec->keys.size());
        result["aggs"] = std::to_string(spec->aggs.size());
    }
    SetParamsEstimatedCardinality(result);
    return result;
}

void LogicalTqexSubtree::ResolveTypes() {
    types = output_types;
}

// ============================================================================
// 9. PhysicalTqexSubtree Implementation
// ============================================================================

PhysicalTqexSubtree::PhysicalTqexSubtree(vector<LogicalType> types_p,
                                         idx_t estimated_cardinality_p,
                                         shared_ptr<const TqexSubtreeSpec> spec_p,
                                         shared_ptr<TqexClientContextState> hook_state_p)
    : PhysicalOperator(PhysicalOperatorType::EXTENSION, std::move(types_p),
                       estimated_cardinality_p),
      spec(std::move(spec_p)),
      hook_state(std::move(hook_state_p)) {
}

string PhysicalTqexSubtree::GetName() const {
    return "TQEX_GPU_SUBTREE";
}

InsertionOrderPreservingMap<string> PhysicalTqexSubtree::ParamsToString() const {
    InsertionOrderPreservingMap<string> result;
    if (spec) {
        result["mode"] = spec->is_topn_count ? "fixed_count_topn" : "grouped_fixed_multi_agg";
        result["children"] = "0";
        result["filters"] = std::to_string(spec->filters.size());
        result["keys"] = std::to_string(spec->keys.size());
        result["aggs"] = std::to_string(spec->aggs.size());
    }
    return result;
}

unique_ptr<GlobalSourceState> PhysicalTqexSubtree::GetGlobalSourceState(
    ClientContext &context) const {
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TqexStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    tqex::ResetStorageStats();
    tqex::SetStorageBackend("duckdb");
    return make_uniq<PhysicalTqexSubtreeGlobalState>(
        ComputeSubtreeSourceThreads(context, spec.get()));
}

SourceResultType PhysicalTqexSubtree::GetData(ExecutionContext &context, DataChunk &chunk,
                                              OperatorSourceInput &input) const {
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TqexStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    auto &gstate = input.global_state.Cast<PhysicalTqexSubtreeGlobalState>();
    auto &res = gstate.result;

    if (!gstate.init_done.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(gstate.init_mu);
        if (!gstate.init_done.load(std::memory_order_relaxed)) {
            try {
                res.initialized = true;
                if (!spec || !spec->bind_data) {
                    throw InternalException("PhysicalTqexSubtree missing table scan bind data");
                }
                auto &bind = spec->bind_data->Cast<TableScanBindData>();
                if (!bind.table.IsDuckTable()) {
                    throw InternalException("PhysicalTqexSubtree requires DuckDB table storage");
                }
                auto &dt = bind.table.Cast<DuckTableEntry>();

                const bool gpu_ok = ExecuteGpuSubtree(context.client, dt, *spec, res);
                if (gpu_ok) {
                    if (hook_state) {
                        hook_state->RecordSupportDecision(
                            TqexExecutionMode::AUTO, "tqex",
                            TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                                "GPU subtree pushdown"),
                            0);
                        hook_state->RecordExecutionPath("fused", "subtree_grouped_fixed_multi_agg");
                    }
                } else {
                    ExecuteCpuFallbackScan(context.client, dt, *spec, res);
                    if (hook_state) {
                        hook_state->RecordCpuFallbackExecution();
                        hook_state->RecordExecutionPath("duckdb_fallback", "subtree_cpu_fallback");
                    }
                }
            } catch (...) {
                gstate.init_error = std::current_exception();
            }
            gstate.init_done.store(true, std::memory_order_release);
        }
    }
    if (gstate.init_error) {
        std::rethrow_exception(gstate.init_error);
    }

    const size_t start =
        gstate.next_offset.fetch_add(STANDARD_VECTOR_SIZE, std::memory_order_relaxed);
    if (start >= res.num_rows) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }

    const idx_t count = MinValue<idx_t>(
        STANDARD_VECTOR_SIZE, static_cast<idx_t>(res.num_rows - start));
    if (res.is_topn_result) {
        EmitTopNChunk(*spec, res, start, count, chunk);
    } else {
        EmitMultiAggChunk(*spec, res, start, count, chunk);
    }

    if (start + static_cast<size_t>(count) >= res.num_rows) {
        return SourceResultType::FINISHED;
    }
    return SourceResultType::HAVE_MORE_OUTPUT;
}

// ============================================================================
// 10. Public Entry Points
// ============================================================================

size_t TryPushDownGpuSubtrees(ClientContext &context,
                              unique_ptr<LogicalOperator> &plan,
                              shared_ptr<TqexClientContextState> hook_state) {
    if (!plan || !SubtreePushdownEnabled()) {
        return 0;
    }
    if (GetTqexExecutionMode(context) != TqexExecutionMode::AUTO ||
        IsTqexRequired(context)) {
        return 0;
    }
    if (!DeviceAllowsGpu0(context)) {
        return 0;
    }
    if (!ResolveSubtreeGpuStore()) {
        return 0;
    }
    const uint64_t min_rows = SubtreeMinRows();
    try {
        return WalkAndPushDown(context, plan, min_rows, hook_state);
    } catch (...) {
        return 0;
    }
}

bool PhysicalPlanContainsGpuSubtree(const PhysicalOperator &op) {
    if (dynamic_cast<const PhysicalTqexSubtree *>(&op) != nullptr) {
        return true;
    }
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan) {
            return PhysicalPlanContainsGpuSubtree(prepare.prepared->physical_plan->Root());
        }
        return false;
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return PhysicalPlanContainsGpuSubtree(op.Cast<PhysicalExecute>().plan);
    }
    for (const auto &child : op.GetChildren()) {
        if (PhysicalPlanContainsGpuSubtree(child.get())) {
            return true;
        }
    }
    return false;
}

} // namespace tqex
} // namespace duckdb
