// SPDX-License-Identifier: Apache-2.0
// GpuColumnStore handle resolution, VRAM budget coordination, selective materialization, and RG ZoneMap pruning.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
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
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif


namespace duckdb {
namespace tenzza {

using namespace ops_detail;

#ifdef TENZZA_PACKED_VARCHAR_130

namespace ops_detail {

bool TryResolveStoreScanSource(ExecRuntimeState &state, const ExecNode &scan_node,
                               StoreScanSource &out) {
    out = StoreScanSource();
    if (state.device_id != 0 || scan_node.kind != ExecNodeKind::SEQ_SCAN ||
        !scan_node.bind_data || !TenzzaGpuStoreEnabled()) {
        return false;
    }
    const TenzzaColumnStoreAPI *store =
        NativeEngineBackend::FastGpuColumnStoreAPI();
    if (!store || !store->has_col) {
        return false;
    }
    out.store = store;

    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (tz) {
        out.tz = tz;
        out.table_hash = tz->table_hash();
        out.total_rows = tz->total_rows();
    } else if (scan_node.table_function.name == "seq_scan") {
        TableScanBindData &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (!bind.table.IsDuckTable()) {
            return false;
        }
        DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
        if (!TenzzaIsReadOnlyCheckpointedTable(state.exec_ctx.client, dt)) {
            return false;
        }
        std::shared_ptr<TzdbTableHandle> companion =
            TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client, dt);
        if (companion) {
            out.tz = companion;
            out.table_hash = companion->table_hash();
            out.total_rows = companion->total_rows();
        } else {
            out.dt = &dt;
            out.table_hash = TenzzaGpuTableHash(dt);
            out.total_rows = TenzzaGetTableTotalRows(state.exec_ctx.client, dt);
        }
    } else {
        return false;
    }

    if (out.total_rows == 0ULL || out.total_rows > (1ULL << 30)) {
        return false;
    }
    return true;
}

bool TryResolveStoreColSpec(const StoreScanSource &src, const ColumnIndex &ci,
                            StoreColSpec &out) {
    if (ci.IsRowIdColumn()) {
        out = StoreColSpec();
        out.cidx = 0xFFFFFFFFu;
        out.logical_type = LogicalType::BIGINT;
        out.dtype = TENZZA_DTYPE_I64;
        out.is_varchar = false;
        out.is_row_id = true;
        return true;
    }
    if (ci.IsVirtualColumn()) {
        return false;
    }
    if (src.tz) {
        const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
        if (cidx >= src.tz->num_cols()) {
            return false;
        }
        const uint8_t tz_lt = src.tz->col_schema(cidx).logical_type;
        if (tz_lt == TZDB_TYPE_HUGEINT) {
            return false;
        }
        const LogicalType &lt = src.tz->duckdb_types()[cidx];
        std::string coll;
        if (HasNonBinaryVarcharCollationInType(lt, coll)) {
            return false;
        }
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TENZZA_DTYPE_I128) {
            return false;
        }
        out.storage_idx = StorageIndex(cidx);
        out.cidx = cidx;
        out.logical_type = lt;
        out.dtype = dt;
        out.is_varchar = (tz_lt == TZDB_TYPE_VARCHAR || dt == TENZZA_DTYPE_VARCHAR);
        return true;
    }
    if (src.dt) {
        const LogicalType &lt = src.dt->GetColumn(ci.ToLogical()).GetType();
        std::string coll;
        if (HasNonBinaryVarcharCollationInType(lt, coll)) {
            return false;
        }
        const auto info = ResolveColumnType(lt);
        const auto layout = info.ResidentLayout();
        if (layout == ResidentLayout::NONE) return false;
        const bool ok_str = layout == ResidentLayout::TEXT;
        const TenzzaDType dt = info.dtype;
        out.storage_idx = TzdbCpuResolveStorageIndex(*src.dt, ci);
        out.cidx = static_cast<uint32_t>(out.storage_idx.GetPrimaryIndex());
        out.logical_type = lt;
        out.dtype = dt;
        out.is_varchar = ok_str;
        return true;
    }
    return false;
}

bool TryResolveStoreColByPrimaryIdx(const StoreScanSource &src, idx_t primary_idx,
                                    StoreColSpec &out) {
    return TryResolveStoreColSpec(src, ColumnIndex(primary_idx), out);
}

bool MapStoreLayoutToStorageKind(int32_t layout, bool is_varchar, TenzzaColumnStorageKind &out_kind) {
    if (is_varchar) {
        if (layout == TENZZA_COL_VARCHAR_NATIVE_COMP) {
            out_kind = TENZZA_STORAGE_VARCHAR_NATIVE_REF;
            return true;
        }
        if (layout == TENZZA_COL_VARCHAR_DICT) {
            out_kind = TENZZA_STORAGE_VARCHAR_DICT_REF;
            return true;
        }
        return false;
    }
    if (layout == TENZZA_COL_FIXED || layout == TENZZA_COL_FIXED_COMP) {
        out_kind = TENZZA_STORAGE_FIXED_COMP_REF;
        return true;
    }
    return false;
}

// Loads ONLY the requested base columns into GpuColumnStore (hitting VRAM directly on warm runs
// with zero disk I/O and zero PCIe upload). Strictly ZERO derived query caching.
bool EnsureStoreBaseColumnRefs(ExecRuntimeState &state, const StoreScanSource &src,
                               const std::vector<StoreColSpec> &specs,
                               std::unordered_map<uint32_t, DeviceColumn> &refs_out) {
    std::vector<StoreColSpec> missing_fixed;
    std::vector<StoreColSpec> missing_str;
    std::vector<StoreColSpec> missing_wide;
    std::unordered_set<uint32_t> checked_cidx;

    for (size_t i = 0; i < specs.size(); ++i) {
        const StoreColSpec &sp = specs[i];
        if (sp.is_row_id || refs_out.count(sp.cidx) || !checked_cidx.insert(sp.cidx).second) continue;
        if (src.dt && sp.dtype == TENZZA_DTYPE_I128) {
            missing_wide.push_back(sp);
            continue;
        }
        const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
        const int32_t layout = src.store->has_col(key);
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(layout, sp.is_varchar, sk)) {
            refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash,
                                                   src.total_rows, sp.cidx, true, state.device_id);
        } else {
            (sp.is_varchar ? missing_str : missing_fixed).push_back(sp);
        }
    }

    if (!missing_fixed.empty() || !missing_str.empty()) {
        CheckQueryCancelled(state.exec_ctx.client);
        if (src.tz) {
            for (size_t i = 0; i < missing_fixed.size(); ++i) {
                if (!EnsureGpuTzdbFixedCompColumn(*src.tz, src.table_hash, missing_fixed[i].cidx,
                                                  src.store)) {
                    return false;
                }
            }
            for (size_t i = 0; i < missing_str.size(); ++i) {
                if (!EnsureGpuTzdbVarcharNativeCompColumn(*src.tz, src.table_hash,
                                                          missing_str[i].cidx, src.store)) {
                    return false;
                }
            }
        } else if (src.dt) {
            std::vector<GpuFixedCompColSpec> fspecs;
            fspecs.reserve(missing_fixed.size());
            for (const auto &sp : missing_fixed) fspecs.emplace_back(sp.storage_idx, sp.logical_type);
            std::vector<StorageIndex> sspecs;
            sspecs.reserve(missing_str.size());
            for (const auto &sp : missing_str) sspecs.push_back(sp.storage_idx);
            auto &client = state.exec_ctx.client;
            const bool loaded = sspecs.empty()
                ? EnsureGpuFixedCompColumns(client, *src.dt, src.table_hash, src.total_rows,
                                            fspecs, src.store, true)
                : fspecs.empty()
                    ? EnsureGpuVarcharNativeCompColumns(client, *src.dt, src.table_hash,
                                                        src.total_rows, sspecs, src.store, true)
                    : EnsureGpuMixedCompColumns(client, *src.dt, src.table_hash, src.total_rows,
                                                fspecs, sspecs, src.store, true);
            if (!loaded) return false;
        } else {
            return false;
        }

        // Populate zero-copy refs for newly loaded base columns.
        for (const auto *batch : {&missing_fixed, &missing_str}) {
            for (const auto &sp : *batch) {
                const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
                TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
                if (!MapStoreLayoutToStorageKind(src.store->has_col(key), sp.is_varchar, sk)) return false;
                refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash,
                                                       src.total_rows, sp.cidx, true, state.device_id);
            }
        }
    }

    for (const auto &sp : missing_wide) {
        DeviceColumn col;
        if (!TryLoadWideBaseColumn(state.exec_ctx.client, *src.dt, src.table_hash, src.total_rows,
                                   sp.storage_idx, sp.logical_type, state.device_id, col)) return false;
        refs_out.emplace(sp.cidx, std::move(col));
    }
    if (src.tz) {
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
    }
    return true;
}

} // namespace ops_detail

namespace {

// Late-materializes requested output columns for either:
//  - `d_row_ids_or_null == nullptr` (unfiltered / 100% surviving -> zero-copy store refs!), OR
//  - `d_row_ids_or_null != nullptr` with `out_rows` selected IDs:
//      * Already-resident VRAM columns -> GPU gather of ONLY `out_rows` rows.
//      * Cold `.tzdb` columns when `out_rows <= 4096` -> point-fetch ONLY touched RGs via
//        `TzdbTableHandle::FetchRowsByIds` (avoiding multi-GB cold column loads for point queries!).
//      * Otherwise -> load into GpuColumnStore and GPU gather ONLY `out_rows` rows.
DeviceColumn BuildStoreRowIdColumnOnGpu(ExecRuntimeState &state,
                                           const DeviceBuffer *d_row_ids_buf_or_null,
                                           uint64_t out_rows) {
    if (out_rows == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false,
                                    state.device_id);
    }
    if (d_row_ids_buf_or_null != nullptr) {
        DeviceColumn u32_col;
        u32_col.logical_type = LogicalType::UINTEGER;
        u32_col.dtype = TENZZA_DTYPE_U32;
        u32_col.row_count = out_rows;
        u32_col.byte_count = out_rows * sizeof(uint32_t);
        u32_col.has_nulls = false;
        u32_col.device_id = state.device_id;
        u32_col.storage_kind = TENZZA_STORAGE_FLAT;
        u32_col.data = d_row_ids_buf_or_null->Share();
        return CastColumnOnGpu(state, u32_col, LogicalType::BIGINT);
    }
    DeviceColumn ones =
        MakeConstantColumnOnGpu(Value::BIGINT(1), LogicalType::BIGINT, out_rows, state.device_id);
    DeviceColumn dst =
        AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, out_rows, 0ULL, false,
                             state.device_id);
    TenzzaColumnView sv = ones.MakeView();
    TenzzaColumnView dv = dst.MakeMutableView();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(papi.prefix_sum(&sv, nullptr, 1u, &dv, state.device_id),
                   "BuildStoreRowIdColumnOnGpu:prefix_sum");
    state.RecordKernelLaunch(1ULL);
    dst.has_nulls = false;
    dst.row_count = out_rows;
    return dst;
}

typedef int (*TenzzaMemGetInfoFn)(size_t *, size_t *);

TenzzaMemGetInfoFn ResolveGpuMemGetInfoFn() {
#if !defined(_WIN32)
    static std::mutex mu;
    static TenzzaMemGetInfoFn fn = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (fn != nullptr) {
        return fn;
    }
    auto try_lookup = [](void *h) -> void * {
        if (!h) {
            return nullptr;
        }
        void *s = dlsym(h, "hipMemGetInfo");
        if (!s) {
            s = dlsym(h, "cudaMemGetInfo");
        }
        return s;
    };
    void *sym = try_lookup(RTLD_DEFAULT);
    if (!sym) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.library_path.empty()) {
            void *h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            sym = try_lookup(h);
        }
    }
    if (!sym) {
        const TenzzaColumnStoreAPI *store =
            NativeEngineBackend::FastGpuColumnStoreAPI();
        if (store && store->has_col) {
            Dl_info info;
            if (dladdr(reinterpret_cast<const void *>(store->has_col), &info) != 0 &&
                info.dli_fname != nullptr) {
                void *h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
                sym = try_lookup(h);
            }
        }
    }
    if (!sym) {
        const char *libs[] = {"libamdhip64.so", "libcudart.so.13", "libcudart.so.12",
                              "libcudart.so"};
        for (size_t i = 0u; i < sizeof(libs) / sizeof(libs[0]) && !sym; ++i) {
            void *h = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            sym = try_lookup(h);
        }
    }
    if (sym) {
        std::memcpy(&fn, &sym, sizeof(fn));
    }
    return fn;
#else
    return nullptr;
#endif
}

uint64_t QueryGpuTotalVramBytesCached() {
    static std::mutex mu;
    static uint64_t cached_total = 0ULL;
    std::lock_guard<std::mutex> lk(mu);
    if (cached_total > 0ULL) {
        return cached_total;
    }
    // Query hardware-agnostic C ABI tenzza_device_info first (works on static CUDA runtime,
    // AMD ROCm, and future Apple Silicon Metal UMA without dlopen'ing vendor runtimes).
    TenzzaDeviceInfo dev_info;
    std::memset(&dev_info, 0, sizeof(dev_info));
    if (NativeEngineBackend::QueryDeviceInfo(0, dev_info) && dev_info.total_vram_bytes > 0ULL) {
        cached_total = dev_info.total_vram_bytes;
        return cached_total;
    }
    TenzzaMemGetInfoFn fn = ResolveGpuMemGetInfoFn();
    size_t free_b = 0u;
    size_t total_b = 0u;
    if (fn && fn(&free_b, &total_b) == 0 && total_b > 0u) {
        cached_total = static_cast<uint64_t>(total_b);
    }
    return cached_total;
}

uint64_t QueryGpuFreeVramBytesLive() {
    TenzzaMemGetInfoFn fn = ResolveGpuMemGetInfoFn();
    size_t free_b = 0u;
    size_t total_b = 0u;
    if (fn && fn(&free_b, &total_b) == 0 && total_b > 0u) {
        return static_cast<uint64_t>(free_b);
    }
    return 0ULL;
}

} // namespace

namespace ops_detail {

bool IsVramTightForColdCol(uint64_t running_resident_bytes, uint64_t est_col_bytes,
                           uint64_t budget_bytes) {
    if (budget_bytes > 0ULL &&
        (est_col_bytes > budget_bytes || running_resident_bytes > budget_bytes - est_col_bytes)) {
        return true;
    }
    const uint64_t total_b = QueryGpuTotalVramBytesCached();
    if (total_b > 0ULL) {
        const uint64_t free_b = QueryGpuFreeVramBytesLive();
        if (free_b > 0ULL) {
            const uint64_t raw_res =
                (total_b < (40ULL << 30)) ? (1536ULL << 20) : (4096ULL << 20);
            const uint64_t reserve = std::min<uint64_t>(raw_res, total_b / 3ULL);
            const uint64_t need = (est_col_bytes <= std::numeric_limits<uint64_t>::max() - reserve)
                                      ? (est_col_bytes + reserve)
                                      : est_col_bytes;
            if (free_b < need) {
                return true;
            }
        }
    }
    return false;
}

// Mirrors ComputeCoordinatedStoreBudget() in the GPU column store so cold secondary fetches
// avoid triggering LRU evictions of hot resident columns.
uint64_t EstimateCoordinatedStoreBudgetBytes() {
    if (const char *env = std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES")) {
        char *end = nullptr;
        const unsigned long long v = std::strtoull(env, &end, 10);
        if (end && end != env && v > 0ULL) {
            return static_cast<uint64_t>(v);
        }
    }
    const uint64_t total_b = QueryGpuTotalVramBytesCached();
    if (total_b == 0ULL) {
        return 8ULL << 30;
    }
    const uint64_t raw_budget = (total_b >= (40ULL << 30))
                                    ? ((total_b / 100ULL) * 80ULL)
                                    : ((total_b / 100ULL) * 71ULL);
    const uint64_t kSafetyMargin = 128ULL << 20;
    return (raw_budget > (256ULL << 20)) ? (raw_budget - kSafetyMargin) : raw_budget;
}

uint64_t GetStoreResidentBytesSafe(const StoreScanSource &src) {
    if (!src.store) {
        return 0ULL;
    }
    if (src.store->get_storage_stats != nullptr) {
        TenzzaStorageStats st;
        std::memset(&st, 0, sizeof(st));
        if (src.store->get_storage_stats(&st) == 0) {
            return st.resident_bytes;
        }
    }
    if (src.store->resident_bytes != nullptr) {
        return src.store->resident_bytes();
    }
    return 0ULL;
}

uint64_t EstimateTzdbFullColGpuBytes(const TzdbTableHandle &tz, const StoreColSpec &sp) {
    if (sp.is_row_id || sp.cidx >= tz.num_cols()) {
        return 0ULL;
    }
    const uint32_t nrgs = tz.rg_count();
    const TzdbColSchema &sc = tz.col_schema(sp.cidx);
    if (!sp.is_varchar) {
        uint64_t total = static_cast<uint64_t>(nrgs) * 64ULL;
        const uint64_t elem_w = (sc.type_width > 0u) ? static_cast<uint64_t>(sc.type_width) : 8ULL;
        const uint64_t narrow_w = (elem_w == 8ULL) ? 4ULL : elem_w;
        for (uint32_t rg = 0u; rg < nrgs; ++rg) {
            const TzdbChunkDesc &cd = tz.chunk(sp.cidx, rg);
            if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.inner_codec == TZDB_INNER_CONSTANT) {
                continue;
            }
            bool keep_rle = false;
            uint64_t rle_vram = 0ULL;
            if (cd.inner_codec == TZDB_INNER_RLE && cd.outer_codec == TENZZA_CODEC_NONE &&
                cd.validity_mode == TZDB_VAL_ALL_VALID && cd.uncompressed_bytes >= 8u) {
                const uint64_t max_runs =
                    (static_cast<uint64_t>(cd.uncompressed_bytes) / (elem_w + 4ULL)) +
                    (static_cast<uint64_t>(cd.row_count) / 65535ULL) + 4ULL;
                const uint64_t rle_bound =
                    (8ULL + max_runs * (elem_w + 2ULL) + 4ULL + 255ULL) & ~255ULL;
                rle_vram = rle_bound + (max_runs + 1ULL) * 4ULL;
                const uint64_t flat_narrow = static_cast<uint64_t>(cd.row_count) * narrow_w;
                keep_rle = (rle_vram * 100ULL < flat_narrow * 65ULL);
            }
            if (keep_rle) {
                total += rle_vram;
            } else {
                total += static_cast<uint64_t>(cd.row_count) * elem_w;
            }
            if (cd.validity_mode == TZDB_VAL_BITMASK) {
                total += ((static_cast<uint64_t>(cd.row_count) + 63ULL) >> 6u) * 8ULL;
            }
        }
        return total;
    }
    uint64_t total = static_cast<uint64_t>(nrgs) * 80ULL;
    uint64_t packed_bytes = 0ULL;
    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        const TzdbChunkDesc &cd = tz.chunk(sp.cidx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
            continue;
        }
        const uint64_t ent = (cd.extra_u32_0 > 0u) ? static_cast<uint64_t>(cd.extra_u32_0)
                                                 : (static_cast<uint64_t>(cd.row_count) + 1ULL);
        const uint64_t dbytes = (cd.extra_u32_1 > 0u) ? static_cast<uint64_t>(cd.extra_u32_1)
                                                      : static_cast<uint64_t>(cd.uncompressed_bytes);
        uint32_t bw = 0u;
        if (ent > 1ULL) {
            uint64_t v = ent - 1ULL;
            while (v > 0ULL && bw < 32u) {
                ++bw;
                v >>= 1u;
            }
        }
        if (bw > 0u && cd.row_count > 0u) {
            const uint64_t words =
                (static_cast<uint64_t>(cd.row_count) * static_cast<uint64_t>(bw) + 31ULL) / 32ULL;
            packed_bytes += ((words * 4ULL) + 15ULL) & ~15ULL;
        }
        total += ent * 8ULL + dbytes;
    }
    return total + packed_bytes;
}

bool ShouldSelectiveFetchColdTzdbCol(const StoreScanSource &src, const StoreColSpec &sp,
                                     uint64_t surviving_rows, uint64_t running_resident_bytes,
                                     uint64_t budget_bytes, uint64_t &est_col_bytes_out) {
    est_col_bytes_out = 0ULL;
    if (!src.tz || sp.is_row_id || surviving_rows == 0ULL) {
        return false;
    }
    // Hard cap: CPU row-list fetch is only eligible as a candidate for small surviving sets
    // (<= 32,768 rows, or <= 65,536 rows strictly when GPU column store headroom is tight).
    // Final CPU-vs-GPU placement also inspects exact touched row-group spread below so unclustered
    // subsets spanning many RGs cache in GpuColumnStore instead of thrashing PointBlockCache.
    if (surviving_rows > 65536ULL || surviving_rows * 20ULL >= src.total_rows) {
        return false;
    }
    est_col_bytes_out = EstimateTzdbFullColGpuBytes(*src.tz, sp);
    if (surviving_rows <= 32768ULL) {
        return true;
    }
    return IsVramTightForColdCol(running_resident_bytes, est_col_bytes_out, budget_bytes);
}

bool MaterializeSelectedStoreColsOnGpu(
    ExecRuntimeState &state, const StoreScanSource &src,
    const std::vector<StoreColSpec> &out_specs, const int32_t *d_row_ids_or_null, uint64_t out_rows,
    std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
    std::vector<DeviceColumn> &cols_out,
    const DeviceBuffer *d_row_ids_buf_or_null) {
    cols_out.clear();
    cols_out.reserve(out_specs.size());

    if (out_specs.empty()) {
        return true;
    }

    // Empty output: allocate 0-row columns without ever loading cold payload columns.
    if (d_row_ids_or_null != nullptr && out_rows == 0ULL) {
        for (size_t i = 0; i < out_specs.size(); ++i) {
            cols_out.push_back(AllocateDeviceColumn(out_specs[i].logical_type, out_specs[i].dtype,
                                                    0ULL, 0ULL, true, state.device_id));
        }
        return true;
    }

    // Unfiltered (or 100% surviving): return zero-copy VRAM store refs directly!
    if (d_row_ids_or_null == nullptr) {
        if (!EnsureStoreBaseColumnRefs(state, src, out_specs, resident_refs)) {
            return false;
        }
        DeviceColumn cached_rowid_col;
        bool built_rowid_col = false;
        for (size_t i = 0; i < out_specs.size(); ++i) {
            if (out_specs[i].is_row_id) {
                if (!built_rowid_col) {
                    cached_rowid_col = BuildStoreRowIdColumnOnGpu(state, nullptr, out_rows);
                    built_rowid_col = true;
                }
                DeviceColumn c = ShareColumn(cached_rowid_col);
                c.logical_type = out_specs[i].logical_type;
                cols_out.push_back(std::move(c));
                continue;
            }
            std::unordered_map<uint32_t, DeviceColumn>::const_iterator it =
                resident_refs.find(out_specs[i].cidx);
            if (it == resident_refs.end()) {
                return false;
            }
            DeviceColumn c = ShareColumn(it->second);
            c.logical_type = out_specs[i].logical_type;
            cols_out.push_back(std::move(c));
        }
        return true;
    }

    // Selective gather (`out_rows` rows): partition into already-resident vs cold columns.
    std::vector<StoreColSpec> cold_specs;
    std::unordered_set<uint32_t> cold_seen;
    for (size_t i = 0; i < out_specs.size(); ++i) {
        const StoreColSpec &sp = out_specs[i];
        if (sp.is_row_id) {
            continue;
        }
        if (resident_refs.find(sp.cidx) != resident_refs.end()) {
            continue;
        }
        const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
        const int32_t layout = src.store->has_col(key);
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(layout, sp.is_varchar, sk)) {
            resident_refs[sp.cidx] = MakeStoreRefColumn(
                sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, sp.cidx, true,
                state.device_id);
        } else if (cold_seen.find(sp.cidx) == cold_seen.end()) {
            cold_seen.insert(sp.cidx);
            cold_specs.push_back(sp);
        }
    }

    std::unordered_map<uint32_t, DeviceColumn> gathered_by_cidx;

    // A cold point lookup must not materialize an entire wide column.
    if (src.dt && out_rows <= STANDARD_VECTOR_SIZE && src.total_rows > STANDARD_VECTOR_SIZE) {
        for (auto it = cold_specs.begin(); it != cold_specs.end();) {
            if (it->dtype != TENZZA_DTYPE_I128) { ++it; continue; }
            DeviceColumn selected;
            if (!TryLoadWideBaseColumn(state.exec_ctx.client, *src.dt, src.table_hash, src.total_rows,
                                       it->storage_idx, it->logical_type, state.device_id, selected,
                                       d_row_ids_or_null, out_rows)) return false;
            gathered_by_cidx.emplace(it->cidx, std::move(selected));
            it = cold_specs.erase(it);
        }
    }

    // Selective point-fetch for cold DuckDB columns (parity with `.tzdb` FetchRowsByIds):
    // avoids uploading full multi-million-row columns (e.g. `SELECT * ... LIMIT K`) into VRAM
    // when only a small set of winning row IDs needs materialization.
    if (src.dt && !cold_specs.empty() && src.total_rows > STANDARD_VECTOR_SIZE &&
        (out_rows <= 64ULL || (out_rows <= STANDARD_VECTOR_SIZE && cold_specs.size() >= 8u))) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        std::vector<int32_t> h_row_ids(static_cast<size_t>(out_rows), 0);
        CheckPrimStatus(papi.memcpy_d2h(&h_row_ids[0], d_row_ids_or_null,
                                       out_rows * sizeof(int32_t), state.device_id),
                       "MaterializeSelectedStoreColsOnGpu:dt_point_row_ids_d2h");
        Vector rowids(LogicalType::ROW_TYPE, static_cast<idx_t>(out_rows));
        row_t *rid_dst = FlatVector::GetData<row_t>(rowids);
        bool rids_valid = true;
        for (uint64_t i = 0ULL; i < out_rows; ++i) {
            if (h_row_ids[static_cast<size_t>(i)] < 0 ||
                static_cast<uint64_t>(h_row_ids[static_cast<size_t>(i)]) >= src.total_rows) {
                rids_valid = false;
                break;
            }
            rid_dst[i] = static_cast<row_t>(h_row_ids[static_cast<size_t>(i)]);
        }
        if (rids_valid) {
            vector<StorageIndex> fetch_cols;
            vector<LogicalType> fetch_types;
            fetch_cols.reserve(cold_specs.size());
            fetch_types.reserve(cold_specs.size());
            for (size_t i = 0u; i < cold_specs.size(); ++i) {
                fetch_cols.push_back(cold_specs[i].storage_idx);
                fetch_types.push_back(cold_specs[i].logical_type);
            }
            auto &tx = DuckTransaction::Get(state.exec_ctx.client, src.dt->catalog);
            DataChunk fetched;
            fetched.Initialize(state.exec_ctx.client, fetch_types);
            ColumnFetchState fetch_pins;
            src.dt->GetStorage().Fetch(tx, fetched, fetch_cols, rowids,
                                       static_cast<idx_t>(out_rows), fetch_pins);
            if (fetched.size() == static_cast<idx_t>(out_rows)) {
                for (size_t i = 0u; i < cold_specs.size(); ++i) {
                    gathered_by_cidx[cold_specs[i].cidx] = UploadVectorToDeviceColumn(
                        fetched.data[i], out_rows, cold_specs[i].logical_type, state.device_id);
                }
                cold_specs.clear();
            }
        }
    }

    // Eviction-aware selective `.tzdb` point/row-list fetch for cold columns:
    //  - Always selective for tiny row sets (<= 4,096 rows).
    //  - For compact surviving subsets (< 5% of total_rows), selectively gather ONLY surviving
    //    rows into temporary GPU columns when surviving <= 32,768 (or <= 65,536 strictly when
    //    uploading the full column would exceed remaining GpuColumnStore VRAM headroom).
    if (src.tz && !cold_specs.empty()) {
        const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
        uint64_t running_resident = GetStoreResidentBytesSafe(src);
        std::vector<StoreColSpec> cand_selective;
        std::vector<uint64_t> cand_est_bytes;
        std::vector<StoreColSpec> upload_specs;
        cand_selective.reserve(cold_specs.size());
        cand_est_bytes.reserve(cold_specs.size());
        upload_specs.reserve(cold_specs.size());
        auto advance_resident = [&](uint64_t est_b) {
            if (est_b <= std::numeric_limits<uint64_t>::max() - running_resident) {
                running_resident += est_b;
            } else {
                running_resident = std::numeric_limits<uint64_t>::max();
            }
        };
        for (size_t i = 0u; i < cold_specs.size(); ++i) {
            uint64_t est_bytes = 0ULL;
            if (ShouldSelectiveFetchColdTzdbCol(src, cold_specs[i], out_rows, running_resident,
                                                budget_bytes, est_bytes)) {
                cand_selective.push_back(cold_specs[i]);
                cand_est_bytes.push_back(est_bytes);
            } else {
                if (est_bytes == 0ULL) {
                    est_bytes = EstimateTzdbFullColGpuBytes(*src.tz, cold_specs[i]);
                }
                advance_resident(est_bytes);
                upload_specs.push_back(cold_specs[i]);
            }
        }

        if (!cand_selective.empty()) {
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            std::vector<uint32_t> h_row_ids(static_cast<size_t>(out_rows), 0u);
            CheckPrimStatus(papi.memcpy_d2h(&h_row_ids[0], d_row_ids_or_null,
                                           out_rows * sizeof(uint32_t), state.device_id),
                           "MaterializeSelectedStoreColsOnGpu:row_ids_d2h");

            // Compute exact touched row groups for the surviving row_ids (O(out_rows + nrgs)).
            const uint32_t total_rgs = src.tz->rg_count();
            const std::vector<uint64_t> &rg_starts = src.tz->rg_row_starts();
            const std::vector<uint32_t> &rg_counts = src.tz->rg_row_counts();
            std::vector<uint32_t> touched_rgs;
            if (out_rows > 64ULL && total_rgs > 0u) {
                std::vector<uint8_t> rg_seen(static_cast<size_t>(total_rgs), 0u);
                touched_rgs.reserve(std::min<size_t>(static_cast<size_t>(total_rgs),
                                                     static_cast<size_t>(out_rows)));
                uint32_t cur_rg = 0u;
                uint64_t cur_lo = rg_starts[0];
                uint64_t cur_hi = cur_lo + static_cast<uint64_t>(rg_counts[0]);
                for (size_t i = 0u; i < h_row_ids.size(); ++i) {
                    const uint64_t rid = static_cast<uint64_t>(h_row_ids[i]);
                    if (rid < cur_lo || rid >= cur_hi) {
                        if (cur_rg + 1u < total_rgs &&
                            rid >= rg_starts[cur_rg + 1u] &&
                            rid < rg_starts[cur_rg + 1u] +
                                      static_cast<uint64_t>(rg_counts[cur_rg + 1u])) {
                            ++cur_rg;
                        } else {
                            std::vector<uint64_t>::const_iterator it =
                                std::upper_bound(rg_starts.begin(), rg_starts.end(), rid);
                            cur_rg = (it == rg_starts.begin())
                                         ? 0u
                                         : static_cast<uint32_t>((it - rg_starts.begin()) - 1);
                        }
                        cur_lo = rg_starts[cur_rg];
                        cur_hi = cur_lo + static_cast<uint64_t>(rg_counts[cur_rg]);
                    }
                    if (!rg_seen[cur_rg]) {
                        rg_seen[cur_rg] = 1u;
                        touched_rgs.push_back(cur_rg);
                    }
                }
            }

            // RG-spread cost model: keep a cold column on CPU point/row-list fetch ONLY when:
            //   1) Tiny point/LIMIT-K lookup (`out_rows <= 64`, always fits PointBlockCache), OR
            //   2) Compact clustered subset (`touched_rgs <= 32` AND `touched_uncomp_bytes <= 64 MiB`), OR
            //   3) VRAM headroom is genuinely tight (prevents evicting hot resident columns).
            // Unclustered multi-RG subsets with available VRAM promote to GpuColumnStore so hot
            // runs execute GPU-native gathers instead of repeatedly decompressing full columns on CPU.
            std::vector<StoreColSpec> selective_specs;
            selective_specs.reserve(cand_selective.size());
            const bool tiny_point = (out_rows <= 64ULL);
            for (size_t i = 0u; i < cand_selective.size(); ++i) {
                const StoreColSpec &sp = cand_selective[i];
                const uint64_t est_bytes = cand_est_bytes[i];
                bool keep_selective = tiny_point;
                if (!keep_selective && touched_rgs.size() <= 32u) {
                    uint64_t touched_uncomp = 0ULL;
                    for (size_t k = 0u; k < touched_rgs.size(); ++k) {
                        const TzdbChunkDesc &cd = src.tz->chunk(sp.cidx, touched_rgs[k]);
                        if (cd.validity_mode == TZDB_VAL_ALL_NULL ||
                            cd.inner_codec == TZDB_INNER_CONSTANT) {
                            continue;
                        }
                        touched_uncomp += static_cast<uint64_t>(cd.uncompressed_bytes);
                    }
                    keep_selective = (touched_uncomp <= (64ULL << 20));
                }
                if (!keep_selective &&
                    IsVramTightForColdCol(running_resident, est_bytes, budget_bytes)) {
                    keep_selective = true;
                }
                if (keep_selective) {
                    selective_specs.push_back(sp);
                } else {
                    advance_resident(est_bytes);
                    upload_specs.push_back(sp);
                }
            }

            bool selective_ok = selective_specs.empty();
            std::vector<uint32_t> sel_cidxs;
            sel_cidxs.reserve(selective_specs.size());
            for (size_t i = 0u; i < selective_specs.size(); ++i) {
                sel_cidxs.push_back(selective_specs[i].cidx);
            }
            if (!selective_specs.empty()) {
            if (out_rows <= static_cast<uint64_t>(STANDARD_VECTOR_SIZE)) {
                DataChunk fetched;
                std::string ferr;
                if (src.tz->FetchRowsByIds(h_row_ids, sel_cidxs, fetched, ferr) &&
                    fetched.size() == static_cast<idx_t>(out_rows)) {
                    for (size_t i = 0u; i < selective_specs.size(); ++i) {
                        gathered_by_cidx[selective_specs[i].cidx] = UploadVectorToDeviceColumn(
                            fetched.data[i], out_rows, selective_specs[i].logical_type,
                            state.device_id);
                    }
                    selective_ok = true;
                }
            } else {
                std::vector<uint64_t> rids64(h_row_ids.size());
                for (size_t i = 0u; i < h_row_ids.size(); ++i) {
                    rids64[i] = static_cast<uint64_t>(h_row_ids[i]);
                }
                vector<LogicalType> sel_types;
                sel_types.reserve(selective_specs.size());
                vector<ColumnBinding> sel_bindings;
                sel_bindings.reserve(selective_specs.size());
                for (size_t i = 0u; i < selective_specs.size(); ++i) {
                    sel_types.push_back(src.tz->duckdb_types()[selective_specs[i].cidx]);
                    sel_bindings.push_back(ColumnBinding(0, static_cast<idx_t>(i)));
                }
                ColumnDataCollection sel_coll(state.exec_ctx.client, sel_types);
                std::string rerr;
                if (src.tz->ReadRowsByRowIds(sel_cidxs, sel_types, rids64, sel_coll, rerr) &&
                    static_cast<uint64_t>(sel_coll.Count()) == out_rows) {
                    DeviceTable tmp_tbl =
                        UploadCollectionToTable(sel_coll, sel_bindings, state.device_id);
                    for (size_t i = 0u;
                         i < selective_specs.size() && i < tmp_tbl.columns.size(); ++i) {
                        tmp_tbl.columns[i].logical_type = selective_specs[i].logical_type;
                        gathered_by_cidx[selective_specs[i].cidx] = std::move(tmp_tbl.columns[i]);
                    }
                    selective_ok = true;
                }
            }
            }

            if (selective_ok) {
                if (!selective_specs.empty()) {
                    SetStorageBackend("tzdb");
                    SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
                }
                cold_specs = std::move(upload_specs);
            }
        }
    }

    if (!cold_specs.empty()) {
        if (!EnsureStoreBaseColumnRefs(state, src, cold_specs, resident_refs)) {
            return false;
        }
    }

    DeviceColumn cached_rowid_col;
    bool built_rowid_col = false;
    for (size_t i = 0; i < out_specs.size(); ++i) {
        const StoreColSpec &sp = out_specs[i];
        if (sp.is_row_id) {
            if (!built_rowid_col) {
                if (d_row_ids_buf_or_null == nullptr) {
                    return false;
                }
                cached_rowid_col =
                    BuildStoreRowIdColumnOnGpu(state, d_row_ids_buf_or_null, out_rows);
                built_rowid_col = true;
            }
            DeviceColumn c = ShareColumn(cached_rowid_col);
            c.logical_type = sp.logical_type;
            cols_out.push_back(std::move(c));
            continue;
        }
        std::unordered_map<uint32_t, DeviceColumn>::const_iterator git =
            gathered_by_cidx.find(sp.cidx);
        if (git != gathered_by_cidx.end()) {
            DeviceColumn c = ShareColumn(git->second);
            c.logical_type = sp.logical_type;
            cols_out.push_back(std::move(c));
            continue;
        }
        std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit =
            resident_refs.find(sp.cidx);
        if (rit == resident_refs.end()) {
            return false;
        }
        DeviceColumn g =
            GatherColumn(rit->second, d_row_ids_or_null, out_rows, false, state.device_id);
        state.RecordKernelLaunch(1ULL);
        g.logical_type = sp.logical_type;
        gathered_by_cidx[sp.cidx] = ShareColumn(g);
        cols_out.push_back(std::move(g));
    }
    return true;
}

// Evaluates exact per-RG `.tzdb` ZoneMaps recursively across AND/OR/BETWEEN/IN/IS [NOT] NULL
// predicates (zero data reads). Returns false if no pruneable predicate exists or must skip.
bool TryPruneTzdbRowGroupsFromGpuPreds(const TzdbTableHandle &tz,
                                       const std::vector<StoreColSpec> &filter_specs,
                                       const vector<ColumnBinding> &filter_bindings,
                                       const vector<unique_ptr<Expression>> &all_preds,
                                       RowGroupPruneResult &pr_out) {
    std::vector<pruner_helpers::TzdbPruneColMeta> cols(filter_specs.size());
    for (size_t i = 0u; i < filter_specs.size(); ++i) {
        cols[i].cidx = filter_specs[i].cidx;
        cols[i].logical_type = filter_specs[i].logical_type;
        cols[i].is_row_id = filter_specs[i].is_row_id;
    }
    return pruner_helpers::TryPruneTzdbRowGroupsRecursive(tz, cols, filter_bindings, all_preds,
                                                          pr_out);
}

// Eliminates top-level WHERE conjuncts provably tautologically TRUE across every RowGroup of a
// `.tzdb` table using exact per-RG ZoneMaps (strictly requires zero NULLs and discrete exact
// integer/temporal min-max bounds across all non-empty RowGroups). Preserves fail-closed
// collation validation prior to pruning.
void PruneTautologicalTzdbPreds(const TzdbTableHandle &tz,
                                const std::vector<StoreColSpec> &col_specs,
                                const vector<ColumnBinding> &col_bindings,
                                vector<unique_ptr<Expression>> &preds_io) {
    if (preds_io.empty() || tz.rg_count() == 0u) {
        return;
    }
    std::vector<const Expression *> flat;
    flat.reserve(preds_io.size());
    for (size_t i = 0u; i < preds_io.size(); ++i) {
        if (preds_io[i]) {
            FlattenConjunctionAndExprs(*preds_io[i], flat);
        }
    }
    if (flat.empty()) {
        return;
    }
    for (size_t i = 0u; i < flat.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*flat[i]);
        if (flat[i]->IsVolatile() || flat[i]->HasSubquery() || ExprContainsErrorFunction(*flat[i])) {
            return;
        }
    }

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    bind_to_slot.reserve(col_bindings.size());
    for (size_t i = 0u; i < col_bindings.size() && i < col_specs.size(); ++i) {
        bind_to_slot[PackBindingKey(col_bindings[i])] = i;
    }

    auto is_lossless_int_widening = [](const LogicalType &src_t, const LogicalType &dst_t) -> bool {
        switch (src_t.id()) {
        case LogicalTypeId::TINYINT:
            return dst_t.id() == LogicalTypeId::SMALLINT || dst_t.id() == LogicalTypeId::INTEGER ||
                   dst_t.id() == LogicalTypeId::BIGINT;
        case LogicalTypeId::SMALLINT:
            return dst_t.id() == LogicalTypeId::INTEGER || dst_t.id() == LogicalTypeId::BIGINT;
        case LogicalTypeId::INTEGER:
            return dst_t.id() == LogicalTypeId::BIGINT;
        case LogicalTypeId::UTINYINT:
            return dst_t.id() == LogicalTypeId::USMALLINT ||
                   dst_t.id() == LogicalTypeId::UINTEGER || dst_t.id() == LogicalTypeId::UBIGINT ||
                   dst_t.id() == LogicalTypeId::SMALLINT || dst_t.id() == LogicalTypeId::INTEGER ||
                   dst_t.id() == LogicalTypeId::BIGINT;
        case LogicalTypeId::USMALLINT:
            return dst_t.id() == LogicalTypeId::UINTEGER || dst_t.id() == LogicalTypeId::UBIGINT ||
                   dst_t.id() == LogicalTypeId::INTEGER || dst_t.id() == LogicalTypeId::BIGINT;
        case LogicalTypeId::UINTEGER:
            return dst_t.id() == LogicalTypeId::UBIGINT || dst_t.id() == LogicalTypeId::BIGINT;
        default:
            return false;
        }
    };

    auto try_narrow_const_value = [](const Value &in_val, const LogicalType &dst_type,
                                     Value &out_val) -> bool {
        if (in_val.IsNull()) {
            return false;
        }
        if (in_val.type() == dst_type) {
            out_val = in_val;
            return true;
        }
        try {
            Value narrowed = in_val.DefaultCastAs(dst_type);
            Value roundtrip = narrowed.DefaultCastAs(in_val.type());
            if (!narrowed.IsNull() && !roundtrip.IsNull() && roundtrip == in_val) {
                out_val = std::move(narrowed);
                return true;
            }
        } catch (...) {
            return false;
        }
        return false;
    };

    auto resolve_direct_col = [&](const Expression &e, size_t &slot_out,
                                  bool &was_widened_cast) -> bool {
        was_widened_cast = false;
        const Expression *cur = &e;
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const BoundCastExpression &ce = cur->Cast<BoundCastExpression>();
            if (!ce.try_cast && ce.child &&
                is_lossless_int_widening(ce.child->return_type, ce.return_type)) {
                cur = ce.child.get();
                was_widened_cast = true;
            }
        }
        const ExpressionClass cls = cur->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_REF) {
            const idx_t idx = cur->Cast<BoundReferenceExpression>().index;
            if (idx >= col_specs.size() || col_specs[idx].is_row_id ||
                col_specs[idx].cidx >= tz.num_cols() ||
                col_specs[idx].logical_type != cur->return_type) {
                return false;
            }
            slot_out = static_cast<size_t>(idx);
            return true;
        }
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                bind_to_slot.find(PackBindingKey(cr.binding));
            if (it == bind_to_slot.end() || it->second >= col_specs.size() ||
                col_specs[it->second].is_row_id ||
                col_specs[it->second].cidx >= tz.num_cols() ||
                col_specs[it->second].logical_type != cur->return_type) {
                return false;
            }
            slot_out = it->second;
            return true;
        }
        return false;
    };

    struct ColGlobalBounds {
        bool valid;
        bool is_unsigned;
        int64_t gmin_s;
        int64_t gmax_s;
        uint64_t gmin_u;
        uint64_t gmax_u;
        ColGlobalBounds()
            : valid(false),
              is_unsigned(false),
              gmin_s(0LL),
              gmax_s(0LL),
              gmin_u(0ULL),
              gmax_u(0ULL) {}
    };
    std::unordered_map<uint32_t, ColGlobalBounds> bounds_cache;

    auto get_global_bounds = [&](uint32_t cidx, const LogicalType &ltype) -> const ColGlobalBounds & {
        std::unordered_map<uint32_t, ColGlobalBounds>::iterator it = bounds_cache.find(cidx);
        if (it != bounds_cache.end()) {
            return it->second;
        }
        ColGlobalBounds b;
        const LogicalTypeId tid = ltype.id();
        const bool is_s =
            (tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::SMALLINT ||
             tid == LogicalTypeId::INTEGER || tid == LogicalTypeId::BIGINT ||
             tid == LogicalTypeId::DATE || tid == LogicalTypeId::TIMESTAMP ||
             tid == LogicalTypeId::TIMESTAMP_TZ);
        const bool is_u =
            (tid == LogicalTypeId::UTINYINT || tid == LogicalTypeId::USMALLINT ||
             tid == LogicalTypeId::UINTEGER || tid == LogicalTypeId::UBIGINT ||
             tid == LogicalTypeId::BOOLEAN);
        if (cidx < tz.num_cols() && (is_s || is_u)) {
            bool ok = true;
            bool any_nonempty = false;
            int64_t mn_s = std::numeric_limits<int64_t>::max();
            int64_t mx_s = std::numeric_limits<int64_t>::min();
            uint64_t mn_u = std::numeric_limits<uint64_t>::max();
            uint64_t mx_u = 0ULL;
            const uint32_t nrgs = tz.rg_count();
            for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                if (cd.row_count == 0u) {
                    continue;
                }
                const TzdbRgZoneMap &zm = cd.zone_map;
                if (cd.validity_mode != TZDB_VAL_ALL_VALID || zm.null_count != 0ULL ||
                    zm.has_min_max == 0u || zm.is_floating != 0u ||
                    (is_u && zm.is_unsigned == 0u) || (is_s && zm.is_unsigned != 0u)) {
                    ok = false;
                    break;
                }
                any_nonempty = true;
                if (is_u) {
                    uint64_t lo = 0ULL;
                    uint64_t hi = 0ULL;
                    std::memcpy(&lo, &zm.min_i64, sizeof(uint64_t));
                    std::memcpy(&hi, &zm.max_i64, sizeof(uint64_t));
                    if (lo < mn_u) mn_u = lo;
                    if (hi > mx_u) mx_u = hi;
                } else {
                    if (zm.min_i64 < mn_s) mn_s = zm.min_i64;
                    if (zm.max_i64 > mx_s) mx_s = zm.max_i64;
                }
            }
            if (ok && any_nonempty) {
                b.valid = true;
                b.is_unsigned = is_u;
                b.gmin_s = mn_s;
                b.gmax_s = mx_s;
                b.gmin_u = mn_u;
                b.gmax_u = mx_u;
            }
        }
        return bounds_cache.insert(std::make_pair(cidx, b)).first->second;
    };

    auto is_cmp_tautology = [&](size_t slot, bool was_widened, ExpressionType et,
                                const Value &raw_val) -> bool {
        if (raw_val.IsNull()) {
            return false;
        }
        const StoreColSpec &sp = col_specs[slot];
        const ColGlobalBounds &b = get_global_bounds(sp.cidx, sp.logical_type);
        if (!b.valid) {
            return false;
        }
        Value eff_val = raw_val;
        if (was_widened || raw_val.type() != sp.logical_type) {
            if (!try_narrow_const_value(raw_val, sp.logical_type, eff_val)) {
                return false;
            }
        }
        if (b.is_unsigned) {
            uint64_t c = 0ULL;
            switch (eff_val.type().InternalType()) {
            case PhysicalType::BOOL:
                c = eff_val.GetValueUnsafe<bool>() ? 1ULL : 0ULL;
                break;
            case PhysicalType::UINT8:
                c = static_cast<uint64_t>(eff_val.GetValueUnsafe<uint8_t>());
                break;
            case PhysicalType::UINT16:
                c = static_cast<uint64_t>(eff_val.GetValueUnsafe<uint16_t>());
                break;
            case PhysicalType::UINT32:
                c = static_cast<uint64_t>(eff_val.GetValueUnsafe<uint32_t>());
                break;
            case PhysicalType::UINT64:
                c = eff_val.GetValueUnsafe<uint64_t>();
                break;
            default:
                return false;
            }
            switch (et) {
            case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
                return b.gmin_u >= c;
            case ExpressionType::COMPARE_GREATERTHAN:
                return b.gmin_u > c;
            case ExpressionType::COMPARE_LESSTHANOREQUALTO:
                return b.gmax_u <= c;
            case ExpressionType::COMPARE_LESSTHAN:
                return b.gmax_u < c;
            case ExpressionType::COMPARE_EQUAL:
                return b.gmin_u == c && b.gmax_u == c;
            case ExpressionType::COMPARE_NOTEQUAL:
                return b.gmax_u < c || b.gmin_u > c;
            default:
                return false;
            }
        } else {
            int64_t c = 0LL;
            switch (eff_val.type().InternalType()) {
            case PhysicalType::INT8:
                c = static_cast<int64_t>(eff_val.GetValueUnsafe<int8_t>());
                break;
            case PhysicalType::INT16:
                c = static_cast<int64_t>(eff_val.GetValueUnsafe<int16_t>());
                break;
            case PhysicalType::INT32:
                c = static_cast<int64_t>(eff_val.GetValueUnsafe<int32_t>());
                break;
            case PhysicalType::INT64:
                c = eff_val.GetValueUnsafe<int64_t>();
                break;
            default:
                return false;
            }
            switch (et) {
            case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
                return b.gmin_s >= c;
            case ExpressionType::COMPARE_GREATERTHAN:
                return b.gmin_s > c;
            case ExpressionType::COMPARE_LESSTHANOREQUALTO:
                return b.gmax_s <= c;
            case ExpressionType::COMPARE_LESSTHAN:
                return b.gmax_s < c;
            case ExpressionType::COMPARE_EQUAL:
                return b.gmin_s == c && b.gmax_s == c;
            case ExpressionType::COMPARE_NOTEQUAL:
                return b.gmax_s < c || b.gmin_s > c;
            default:
                return false;
            }
        }
    };

    std::vector<const Expression *> kept_ptrs;
    kept_ptrs.reserve(flat.size());
    bool pruned_any = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        bool taut = false;
        const ExpressionClass cls = e->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COMPARISON) {
            const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right) {
                size_t slot = 0u;
                bool was_widened = false;
                if (resolve_direct_col(*cmp.left, slot, was_widened) &&
                    cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    taut = is_cmp_tautology(slot, was_widened, cmp.GetExpressionType(),
                                            cmp.right->Cast<BoundConstantExpression>().value);
                } else if (resolve_direct_col(*cmp.right, slot, was_widened) &&
                           cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    taut = is_cmp_tautology(
                        slot, was_widened, FlipGpuComparisonType(cmp.GetExpressionType()),
                        cmp.left->Cast<BoundConstantExpression>().value);
                }
            }
        } else if (cls == ExpressionClass::BOUND_BETWEEN) {
            const BoundBetweenExpression &bt = e->Cast<BoundBetweenExpression>();
            size_t slot = 0u;
            bool was_widened = false;
            if (bt.input && bt.lower && bt.upper &&
                resolve_direct_col(*bt.input, slot, was_widened) &&
                bt.lower->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                bt.upper->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const ExpressionType lo_op = bt.lower_inclusive
                                                 ? ExpressionType::COMPARE_GREATERTHANOREQUALTO
                                                 : ExpressionType::COMPARE_GREATERTHAN;
                const ExpressionType hi_op = bt.upper_inclusive
                                                 ? ExpressionType::COMPARE_LESSTHANOREQUALTO
                                                 : ExpressionType::COMPARE_LESSTHAN;
                taut = is_cmp_tautology(slot, was_widened, lo_op,
                                        bt.lower->Cast<BoundConstantExpression>().value) &&
                       is_cmp_tautology(slot, was_widened, hi_op,
                                        bt.upper->Cast<BoundConstantExpression>().value);
            }
        }
        if (taut) {
            pruned_any = true;
            continue;
        }
        kept_ptrs.push_back(e);
    }
    if (!pruned_any) {
        return;
    }
    vector<unique_ptr<Expression>> rebuilt;
    rebuilt.reserve(kept_ptrs.size());
    for (size_t i = 0u; i < kept_ptrs.size(); ++i) {
        rebuilt.push_back(kept_ptrs[i]->Copy());
    }
    preds_io = std::move(rebuilt);
}

bool ResolveScanOutputSpecs(const StoreScanSource &src, const ExecNode &scan_node,
                            std::vector<StoreColSpec> &scan_out_specs) {
    scan_out_specs.clear();
    const size_t n_out = scan_node.output_bindings.size();
    scan_out_specs.reserve(n_out);
    const bool pushdown_proj = scan_node.table_function.projection_pushdown;
    const bool use_proj_ids = (pushdown_proj && !scan_node.projection_ids.empty());
    for (size_t i = 0; i < n_out; ++i) {
        idx_t rel_col = static_cast<idx_t>(i);
        if (use_proj_ids) {
            if (i >= scan_node.projection_ids.size()) {
                return false;
            }
            rel_col = scan_node.projection_ids[i];
        }
        if (rel_col >= scan_node.column_ids.size()) {
            return false;
        }
        StoreColSpec sp;
        if (!TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp)) {
            return false;
        }
        if (i < scan_node.output_types.size()) {
            sp.logical_type = scan_node.output_types[i];
        }
        scan_out_specs.push_back(sp);
    }
    return true;
}

bool TryMaterializeTinyTzdbRowsToHostTable(ExecRuntimeState &state, const StoreScanSource &src,
                                           const std::vector<StoreColSpec> &final_specs,
                                           const vector<LogicalType> &out_types,
                                           const vector<ColumnBinding> &out_bindings,
                                           const void *d_row_ids_u32, uint64_t out_count,
                                           const char *d2h_label, DeviceTable &out_table) {
    if (!src.tz || out_count == 0ULL || out_count > 4096ULL || final_specs.empty() ||
        final_specs.size() != out_types.size()) {
        return false;
    }
    if (final_specs.size() < 8u) {
        bool any_cold_col = false;
        for (size_t i = 0u; i < final_specs.size(); ++i) {
            if (final_specs[i].is_row_id) {
                continue;
            }
            const TenzzaColKey key{
                src.table_hash, src.total_rows, final_specs[i].cidx, 0u};
            TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
            if (!src.store || !MapStoreLayoutToStorageKind(src.store->has_col(key),
                                                           final_specs[i].is_varchar, sk)) {
                any_cold_col = true;
                break;
            }
        }
        if (!any_cold_col) {
            return false;
        }
    }
    std::vector<uint32_t> col_indices;
    col_indices.reserve(final_specs.size());
    for (size_t i = 0u; i < final_specs.size(); ++i) {
        if (final_specs[i].is_row_id) {
            if (out_types[i].id() != LogicalTypeId::BIGINT &&
                out_types[i].id() != LogicalTypeId::UBIGINT) {
                return false;
            }
            col_indices.push_back(TzdbTableHandle::kRowIdColSentinel);
        } else {
            col_indices.push_back(final_specs[i].cidx);
        }
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    std::vector<uint32_t> h_row_ids(static_cast<size_t>(out_count), 0u);
    CheckPrimStatus(papi.memcpy_d2h(&h_row_ids[0], d_row_ids_u32, out_count * sizeof(uint32_t),
                                   state.device_id),
                   d2h_label);
    // Apply the same RG-spread cost model as MaterializeSelectedStoreColsOnGpu so unclustered
    // 65..4,096-row subsets spanning many RGs over cold columns cache in GpuColumnStore instead
    // of repeatedly thrashing CPU PointBlockCache across every hot run.
    if (out_count > 64ULL && src.tz->rg_count() > 0u) {
        const uint32_t total_rgs = src.tz->rg_count();
        const std::vector<uint64_t> &rg_starts = src.tz->rg_row_starts();
        const std::vector<uint32_t> &rg_counts = src.tz->rg_row_counts();
        std::vector<uint8_t> rg_seen(static_cast<size_t>(total_rgs), 0u);
        std::vector<uint32_t> touched_rgs;
        touched_rgs.reserve(std::min<size_t>(static_cast<size_t>(total_rgs),
                                             static_cast<size_t>(out_count)));
        uint32_t cur_rg = 0u;
        uint64_t cur_lo = rg_starts[0];
        uint64_t cur_hi = cur_lo + static_cast<uint64_t>(rg_counts[0]);
        for (size_t i = 0u; i < h_row_ids.size(); ++i) {
            const uint64_t rid = static_cast<uint64_t>(h_row_ids[i]);
            if (rid < cur_lo || rid >= cur_hi) {
                if (cur_rg + 1u < total_rgs && rid >= rg_starts[cur_rg + 1u] &&
                    rid < rg_starts[cur_rg + 1u] +
                              static_cast<uint64_t>(rg_counts[cur_rg + 1u])) {
                    ++cur_rg;
                } else {
                    std::vector<uint64_t>::const_iterator it =
                        std::upper_bound(rg_starts.begin(), rg_starts.end(), rid);
                    cur_rg = (it == rg_starts.begin())
                                 ? 0u
                                 : static_cast<uint32_t>((it - rg_starts.begin()) - 1);
                }
                cur_lo = rg_starts[cur_rg];
                cur_hi = cur_lo + static_cast<uint64_t>(rg_counts[cur_rg]);
            }
            if (!rg_seen[cur_rg]) {
                rg_seen[cur_rg] = 1u;
                touched_rgs.push_back(cur_rg);
            }
        }
        const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
        const uint64_t cur_resident = GetStoreResidentBytesSafe(src);
        uint64_t total_cold_est = 0ULL;
        uint64_t total_touched_uncomp = 0ULL;
        std::unordered_set<uint32_t> seen_cold;
        for (size_t i = 0u; i < final_specs.size(); ++i) {
            const StoreColSpec &sp = final_specs[i];
            if (sp.is_row_id || !seen_cold.insert(sp.cidx).second) {
                continue;
            }
            const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
            TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
            if (src.store &&
                MapStoreLayoutToStorageKind(src.store->has_col(key), sp.is_varchar, sk)) {
                continue;
            }
            const uint64_t est_b = EstimateTzdbFullColGpuBytes(*src.tz, sp);
            total_cold_est = (est_b <= std::numeric_limits<uint64_t>::max() - total_cold_est)
                                 ? (total_cold_est + est_b)
                                 : std::numeric_limits<uint64_t>::max();
            if (touched_rgs.size() <= 32u) {
                for (size_t k = 0u; k < touched_rgs.size(); ++k) {
                    const TzdbChunkDesc &cd = src.tz->chunk(sp.cidx, touched_rgs[k]);
                    if (cd.validity_mode == TZDB_VAL_ALL_NULL ||
                        cd.inner_codec == TZDB_INNER_CONSTANT) {
                        continue;
                    }
                    total_touched_uncomp += static_cast<uint64_t>(cd.uncompressed_bytes);
                }
            }
        }
        const bool compact_clustered =
            (touched_rgs.size() <= 32u && total_touched_uncomp <= (64ULL << 20));
        if (total_cold_est > 0ULL && !compact_clustered &&
            !IsVramTightForColdCol(cur_resident, total_cold_est, budget_bytes)) {
            return false;
        }
    }
    std::vector<uint64_t> rids64(h_row_ids.size());
    for (size_t i = 0u; i < h_row_ids.size(); ++i) {
        rids64[i] = static_cast<uint64_t>(h_row_ids[i]);
    }
    shared_ptr<ColumnDataCollection> host_coll =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, out_types);
    std::string rerr;
    if (!src.tz->ReadRowsByRowIds(col_indices, out_types, rids64, *host_coll, rerr) ||
        static_cast<uint64_t>(host_coll->Count()) != out_count) {
        return false;
    }
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
    out_table = MakeHostBackedTable(state, host_coll, out_bindings);
    return true;
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
