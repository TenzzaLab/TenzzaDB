// SPDX-License-Identifier: Apache-2.0
// GpuColumnStore metadata/budget helpers, RG ZoneMap pruning, and thin cross-TU forwarders
// into `executor/operators/scan_source.{hpp,cpp}` (Slice S-4C2).
// Strict -std=c++11; ZERO optimizer/ includes.

#include "executor/ops_internal.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/column_bridge.hpp"
#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "executor/expr_eval.hpp"
#include "planner/column_type.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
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

#ifdef TENZZA_PACKED_VARCHAR_130

namespace {

typedef int (*TenzzaMemGetInfoFn)(size_t *, size_t *);

TenzzaMemGetInfoFn ResolveGpuMemGetInfoFn() {
#if !defined(_WIN32)
    static std::mutex mu;
    static TenzzaMemGetInfoFn fn = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (fn != nullptr) return fn;
    auto lookup = [](void *h) -> void * {
        if (!h) return nullptr;
        void *s = dlsym(h, "hipMemGetInfo");
        return s ? s : dlsym(h, "cudaMemGetInfo");
    };
    void *sym = lookup(RTLD_DEFAULT);
    if (!sym) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.library_path.empty()) sym = lookup(dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD));
    }
    if (!sym) {
        const TenzzaColumnStoreAPI *store = NativeEngineBackend::FastGpuColumnStoreAPI();
        Dl_info info;
        if (store && store->has_col && dladdr(reinterpret_cast<const void *>(store->has_col), &info) != 0 && info.dli_fname) {
            sym = lookup(dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD));
        }
    }
    if (!sym) {
        const char *libs[] = {"libamdhip64.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so"};
        for (size_t i = 0u; i < 4u && !sym; ++i) sym = lookup(dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD));
    }
    if (sym) std::memcpy(&fn, &sym, sizeof(fn));
    return fn;
#else
    return nullptr;
#endif
}

uint64_t QueryGpuTotalVramBytesCached() {
    static std::mutex mu;
    static uint64_t cached = 0ULL;
    std::lock_guard<std::mutex> lk(mu);
    if (cached > 0ULL) return cached;
    TenzzaDeviceInfo di;
    std::memset(&di, 0, sizeof(di));
    if (NativeEngineBackend::QueryDeviceInfo(0, di) && di.total_vram_bytes > 0ULL) {
        cached = di.total_vram_bytes;
        return cached;
    }
    TenzzaMemGetInfoFn fn = ResolveGpuMemGetInfoFn();
    size_t fb = 0u, tb = 0u;
    if (fn && fn(&fb, &tb) == 0 && tb > 0u) cached = tb;
    return cached;
}

uint64_t QueryGpuFreeVramBytesLive() {
    TenzzaMemGetInfoFn fn = ResolveGpuMemGetInfoFn();
    size_t fb = 0u, tb = 0u;
    return (fn && fn(&fb, &tb) == 0 && tb > 0u) ? static_cast<uint64_t>(fb) : 0ULL;
}

template <typename T>
bool EvalRangeTautology(T gmin, T gmax, ExpressionType et, T c) {
    switch (et) {
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return gmin >= c;
    case ExpressionType::COMPARE_GREATERTHAN: return gmin > c;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return gmax <= c;
    case ExpressionType::COMPARE_LESSTHAN: return gmax < c;
    case ExpressionType::COMPARE_EQUAL: return gmin == c && gmax == c;
    case ExpressionType::COMPARE_NOTEQUAL: return gmax < c || gmin > c;
    default: return false;
    }
}

bool TryExtractScalar(const Value &v, bool is_u, uint64_t &u_out, int64_t &s_out) {
    const PhysicalType pt = v.type().InternalType();
    if (is_u) {
        if (pt == PhysicalType::BOOL) { u_out = v.GetValueUnsafe<bool>() ? 1ULL : 0ULL; return true; }
        if (pt == PhysicalType::UINT8) { u_out = v.GetValueUnsafe<uint8_t>(); return true; }
        if (pt == PhysicalType::UINT16) { u_out = v.GetValueUnsafe<uint16_t>(); return true; }
        if (pt == PhysicalType::UINT32) { u_out = v.GetValueUnsafe<uint32_t>(); return true; }
        if (pt == PhysicalType::UINT64) { u_out = v.GetValueUnsafe<uint64_t>(); return true; }
        return false;
    }
    if (pt == PhysicalType::INT8) { s_out = v.GetValueUnsafe<int8_t>(); return true; }
    if (pt == PhysicalType::INT16) { s_out = v.GetValueUnsafe<int16_t>(); return true; }
    if (pt == PhysicalType::INT32) { s_out = v.GetValueUnsafe<int32_t>(); return true; }
    if (pt == PhysicalType::INT64) { s_out = v.GetValueUnsafe<int64_t>(); return true; }
    return false;
}

void SetTzdbMetaLocal(const TzdbTableHandle &tz) {
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
}

bool IsStoreColResidentLocal(const ops_detail::StoreScanSource &src, const ops_detail::StoreColSpec &sp,
                             TenzzaColumnStorageKind *sk_out = nullptr) {
    if (!src.store) { return false; }
    const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
    TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
    if (!ops_detail::MapStoreLayoutToStorageKind(src.store->has_col(key), sp.is_varchar, sk)) { return false; }
    if (sk_out != nullptr) { *sk_out = sk; }
    return true;
}

DeviceColumn BuildStoreRowIdColumnOnGpu(ExecRuntimeState &state, const DeviceBuffer *d_ids_opt,
                                        uint64_t out_rows) {
    if (out_rows == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, state.device_id);
    }
    if (d_ids_opt != nullptr) {
        DeviceColumn u32;
        u32.logical_type = LogicalType::UINTEGER; u32.dtype = TENZZA_DTYPE_U32;
        u32.row_count = out_rows; u32.byte_count = out_rows * sizeof(uint32_t);
        u32.has_nulls = false; u32.device_id = state.device_id;
        u32.storage_kind = TENZZA_STORAGE_FLAT; u32.data = d_ids_opt->Share();
        return CastColumnOnGpu(state, u32, LogicalType::BIGINT);
    }
    DeviceColumn ones = MakeConstantColumnOnGpu(Value::BIGINT(1), LogicalType::BIGINT, out_rows, state.device_id);
    DeviceColumn dst = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, out_rows, 0ULL, false, state.device_id);
    TenzzaColumnView sv = ones.MakeView(), dv = dst.MakeMutableView();
    CheckPrimStatus(GetPrimitivesApi().prefix_sum(&sv, nullptr, 1u, &dv, state.device_id),
                    "BuildStoreRowIdColumnOnGpu:prefix_sum");
    state.RecordKernelLaunch(1ULL);
    dst.has_nulls = false; dst.row_count = out_rows;
    return dst;
}

void CollectTouchedTzdbRowGroups(const TzdbTableHandle &tz, const std::vector<uint32_t> &h_rids,
                                 std::vector<uint32_t> &touched_out) {
    touched_out.clear();
    const uint32_t total_rgs = tz.rg_count();
    if (total_rgs == 0u || h_rids.empty()) { return; }
    const std::vector<uint64_t> &starts = tz.rg_row_starts();
    const std::vector<uint32_t> &counts = tz.rg_row_counts();
    std::vector<uint8_t> seen(total_rgs, 0u);
    uint32_t cur = 0u;
    uint64_t lo = starts[0], hi = lo + counts[0];
    for (size_t i = 0u; i < h_rids.size(); ++i) {
        const uint64_t rid = h_rids[i];
        if (rid < lo || rid >= hi) {
            if (cur + 1u < total_rgs && rid >= starts[cur + 1u] && rid < starts[cur + 1u] + counts[cur + 1u]) {
                ++cur;
            } else {
                auto it = std::upper_bound(starts.begin(), starts.end(), rid);
                cur = (it == starts.begin()) ? 0u : static_cast<uint32_t>((it - starts.begin()) - 1);
            }
            lo = starts[cur]; hi = lo + counts[cur];
        }
        if (!seen[cur]) { seen[cur] = 1u; touched_out.push_back(cur); }
    }
}

uint64_t SumTouchedTzdbUncompBytes(const TzdbTableHandle &tz, uint32_t cidx,
                                   const std::vector<uint32_t> &touched) {
    uint64_t total = 0ULL;
    for (size_t k = 0u; k < touched.size(); ++k) {
        const TzdbChunkDesc &cd = tz.chunk(cidx, touched[k]);
        if (cd.validity_mode != TZDB_VAL_ALL_NULL && cd.inner_codec != TZDB_INNER_CONSTANT) {
            total += cd.uncompressed_bytes;
        }
    }
    return total;
}

bool FetchColdTzdbColsByRowIds(ExecRuntimeState &state, const TzdbTableHandle &tz,
                               const std::vector<ops_detail::StoreColSpec> &sel_specs,
                               const std::vector<uint32_t> &h_rids, uint64_t out_rows,
                               std::unordered_map<uint32_t, DeviceColumn> &gathered) {
    std::vector<uint32_t> cidxs(sel_specs.size());
    for (size_t i = 0u; i < sel_specs.size(); ++i) { cidxs[i] = sel_specs[i].cidx; }
    std::string ferr;
    if (out_rows <= static_cast<uint64_t>(STANDARD_VECTOR_SIZE)) {
        DataChunk fetched;
        if (!tz.FetchRowsByIds(h_rids, cidxs, fetched, ferr) ||
            fetched.size() != static_cast<idx_t>(out_rows)) { return false; }
        for (size_t i = 0u; i < sel_specs.size(); ++i) {
            gathered[sel_specs[i].cidx] = UploadVectorToDeviceColumn(
                fetched.data[i], out_rows, sel_specs[i].logical_type, state.device_id);
        }
        return true;
    }
    std::vector<uint64_t> rids64(h_rids.begin(), h_rids.end());
    vector<LogicalType> stypes; vector<ColumnBinding> sbinds;
    for (size_t i = 0u; i < sel_specs.size(); ++i) {
        stypes.push_back(tz.duckdb_types()[sel_specs[i].cidx]);
        sbinds.push_back(ColumnBinding(0, i));
    }
    ColumnDataCollection coll(state.exec_ctx.client, stypes);
    if (!tz.ReadRowsByRowIds(cidxs, stypes, rids64, coll, ferr) ||
        static_cast<uint64_t>(coll.Count()) != out_rows) { return false; }
    DeviceTable tmp = UploadCollectionToTable(coll, sbinds, state.device_id);
    for (size_t i = 0u; i < sel_specs.size() && i < tmp.columns.size(); ++i) {
        tmp.columns[i].logical_type = sel_specs[i].logical_type;
        gathered[sel_specs[i].cidx] = std::move(tmp.columns[i]);
    }
    return true;
}

} // namespace

namespace ops_detail {

bool TryResolveStoreScanSource(ExecRuntimeState &state, const ExecNode &scan_node, StoreScanSource &out) {
    return scan_source_detail::ResolveStoreScanSourceCore(state, scan_node, out);
}

bool TryResolveStoreColSpec(const StoreScanSource &src, const ColumnIndex &ci, StoreColSpec &out) {
    if (ci.IsRowIdColumn()) {
        out = StoreColSpec();
        out.cidx = 0xFFFFFFFFu; out.logical_type = LogicalType::BIGINT;
        out.dtype = TENZZA_DTYPE_I64; out.is_row_id = true;
        return true;
    }
    if (ci.IsVirtualColumn()) return false;
    std::string coll;
    if (src.tz) {
        const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
        if (cidx >= src.tz->num_cols() || src.tz->col_schema(cidx).logical_type == TZDB_TYPE_HUGEINT) return false;
        const LogicalType &lt = src.tz->duckdb_types()[cidx];
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (HasNonBinaryVarcharCollationInType(lt, coll) || !TryMapLogicalTypeToBridgeDType(lt, dt) ||
            dt == TENZZA_DTYPE_I128) return false;
        out.storage_idx = StorageIndex(cidx); out.cidx = cidx; out.logical_type = lt; out.dtype = dt;
        out.is_varchar = (src.tz->col_schema(cidx).logical_type == TZDB_TYPE_VARCHAR || dt == TENZZA_DTYPE_VARCHAR);
        return true;
    }
    if (src.dt) {
        const LogicalType &lt = src.dt->GetColumn(ci.ToLogical()).GetType();
        if (HasNonBinaryVarcharCollationInType(lt, coll)) return false;
        const ColumnTypeInfo info = ResolveColumnType(lt);
        const ResidentLayout layout = info.ResidentLayout();
        if (layout == ResidentLayout::NONE) return false;
        out.storage_idx = TzdbCpuResolveStorageIndex(*src.dt, ci);
        out.cidx = static_cast<uint32_t>(out.storage_idx.GetPrimaryIndex());
        out.logical_type = lt; out.dtype = info.dtype; out.is_varchar = (layout == ResidentLayout::TEXT);
        return true;
    }
    return false;
}

bool TryResolveStoreColByPrimaryIdx(const StoreScanSource &src, idx_t primary_idx, StoreColSpec &out) {
    return TryResolveStoreColSpec(src, ColumnIndex(primary_idx), out);
}

bool MapStoreLayoutToStorageKind(int32_t layout, bool is_varchar, TenzzaColumnStorageKind &out_kind) {
    if (is_varchar) {
        if (layout == TENZZA_COL_VARCHAR_NATIVE_COMP) { out_kind = TENZZA_STORAGE_VARCHAR_NATIVE_REF; return true; }
        if (layout == TENZZA_COL_VARCHAR_DICT) { out_kind = TENZZA_STORAGE_VARCHAR_DICT_REF; return true; }
        return false;
    }
    if (layout == TENZZA_COL_FIXED || layout == TENZZA_COL_FIXED_COMP) {
        out_kind = TENZZA_STORAGE_FIXED_COMP_REF; return true;
    }
    return false;
}

bool EnsureStoreBaseColumnRefs(ExecRuntimeState &state, const StoreScanSource &src,
                               const std::vector<StoreColSpec> &specs,
                               std::unordered_map<uint32_t, DeviceColumn> &refs_out) {
    std::vector<StoreColSpec> miss_fixed, miss_str, miss_wide;
    std::unordered_set<uint32_t> checked;
    for (size_t i = 0u; i < specs.size(); ++i) {
        const StoreColSpec &sp = specs[i];
        if (sp.is_row_id || refs_out.count(sp.cidx) || !checked.insert(sp.cidx).second) { continue; }
        if (src.dt && sp.dtype == TENZZA_DTYPE_I128) { miss_wide.push_back(sp); continue; }
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (IsStoreColResidentLocal(src, sp, &sk)) {
            refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash,
                                                   src.total_rows, sp.cidx, true, state.device_id);
        } else {
            (sp.is_varchar ? miss_str : miss_fixed).push_back(sp);
        }
    }
    if (!miss_fixed.empty() || !miss_str.empty()) {
        CheckQueryCancelled(state.exec_ctx.client);
        if (src.tz) {
            for (size_t i = 0u; i < miss_fixed.size(); ++i) {
                if (!EnsureGpuTzdbFixedCompColumn(*src.tz, src.table_hash, miss_fixed[i].cidx, src.store)) { return false; }
            }
            for (size_t i = 0u; i < miss_str.size(); ++i) {
                if (!EnsureGpuTzdbVarcharNativeCompColumn(*src.tz, src.table_hash, miss_str[i].cidx, src.store)) { return false; }
            }
        } else if (src.dt) {
            std::vector<GpuFixedCompColSpec> fspecs;
            std::vector<StorageIndex> sspecs;
            for (size_t i = 0u; i < miss_fixed.size(); ++i) { fspecs.emplace_back(miss_fixed[i].storage_idx, miss_fixed[i].logical_type); }
            for (size_t i = 0u; i < miss_str.size(); ++i) { sspecs.push_back(miss_str[i].storage_idx); }
            ClientContext &c = state.exec_ctx.client;
            const bool loaded =
                sspecs.empty() ? EnsureGpuFixedCompColumns(c, *src.dt, src.table_hash, src.total_rows, fspecs, src.store, true)
                : fspecs.empty() ? EnsureGpuVarcharNativeCompColumns(c, *src.dt, src.table_hash, src.total_rows, sspecs, src.store, true)
                                 : EnsureGpuMixedCompColumns(c, *src.dt, src.table_hash, src.total_rows, fspecs, sspecs, src.store, true);
            if (!loaded) { return false; }
        } else {
            return false;
        }
        const std::vector<StoreColSpec> *batches[2] = {&miss_fixed, &miss_str};
        for (size_t b = 0u; b < 2u; ++b) {
            for (size_t i = 0u; i < batches[b]->size(); ++i) {
                const StoreColSpec &sp = (*batches[b])[i];
                TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
                if (!IsStoreColResidentLocal(src, sp, &sk)) { return false; }
                refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash,
                                                       src.total_rows, sp.cidx, true, state.device_id);
            }
        }
    }
    for (size_t i = 0u; i < miss_wide.size(); ++i) {
        DeviceColumn col;
        if (!TryLoadWideBaseColumn(state.exec_ctx.client, *src.dt, src.table_hash, src.total_rows,
                                   miss_wide[i].storage_idx, miss_wide[i].logical_type,
                                   state.device_id, col)) { return false; }
        refs_out.emplace(miss_wide[i].cidx, std::move(col));
    }
    if (src.tz) { SetTzdbMetaLocal(*src.tz); }
    return true;
}

bool IsVramTightForColdCol(uint64_t running_resident_bytes, uint64_t est_col_bytes, uint64_t budget_bytes) {
    if (budget_bytes > 0ULL &&
        (est_col_bytes > budget_bytes || running_resident_bytes > budget_bytes - est_col_bytes)) return true;
    const uint64_t total_b = QueryGpuTotalVramBytesCached();
    if (total_b > 0ULL) {
        const uint64_t free_b = QueryGpuFreeVramBytesLive();
        if (free_b > 0ULL) {
            const uint64_t res = std::min<uint64_t>((total_b < (40ULL << 30)) ? (1536ULL << 20) : (4096ULL << 20), total_b / 3ULL);
            const uint64_t need = (est_col_bytes <= UINT64_MAX - res) ? (est_col_bytes + res) : est_col_bytes;
            if (free_b < need) return true;
        }
    }
    return false;
}

uint64_t EstimateCoordinatedStoreBudgetBytes() {
    if (const char *env = std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES")) {
        char *end = nullptr;
        const unsigned long long v = std::strtoull(env, &end, 10);
        if (end && end != env && v > 0ULL) return static_cast<uint64_t>(v);
    }
    const uint64_t total_b = QueryGpuTotalVramBytesCached();
    if (total_b == 0ULL) return 8ULL << 30;
    const uint64_t raw = (total_b >= (40ULL << 30)) ? ((total_b / 100ULL) * 80ULL) : ((total_b / 100ULL) * 71ULL);
    return (raw > (256ULL << 20)) ? (raw - (128ULL << 20)) : raw;
}

uint64_t GetStoreResidentBytesSafe(const StoreScanSource &src) {
    if (!src.store) return 0ULL;
    if (src.store->get_storage_stats) {
        TenzzaStorageStats st; std::memset(&st, 0, sizeof(st));
        if (src.store->get_storage_stats(&st) == 0) return st.resident_bytes;
    }
    return src.store->resident_bytes ? src.store->resident_bytes() : 0ULL;
}

uint64_t EstimateTzdbFullColGpuBytes(const TzdbTableHandle &tz, const StoreColSpec &sp) {
    if (sp.is_row_id || sp.cidx >= tz.num_cols()) return 0ULL;
    const uint32_t nrgs = tz.rg_count();
    const TzdbColSchema &sc = tz.col_schema(sp.cidx);
    if (!sp.is_varchar) {
        uint64_t total = static_cast<uint64_t>(nrgs) * 64ULL;
        const uint64_t ew = (sc.type_width > 0u) ? sc.type_width : 8ULL;
        const uint64_t nw = (ew == 8ULL) ? 4ULL : ew;
        for (uint32_t rg = 0u; rg < nrgs; ++rg) {
            const TzdbChunkDesc &cd = tz.chunk(sp.cidx, rg);
            if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.inner_codec == TZDB_INNER_CONSTANT) continue;
            bool keep_rle = false;
            uint64_t rle_vram = 0ULL;
            if (cd.inner_codec == TZDB_INNER_RLE && cd.outer_codec == TENZZA_CODEC_NONE &&
                cd.validity_mode == TZDB_VAL_ALL_VALID && cd.uncompressed_bytes >= 8u) {
                const uint64_t mr = (cd.uncompressed_bytes / (ew + 4ULL)) + (cd.row_count / 65535ULL) + 4ULL;
                rle_vram = ((8ULL + mr * (ew + 2ULL) + 4ULL + 255ULL) & ~255ULL) + (mr + 1ULL) * 4ULL;
                keep_rle = (rle_vram * 100ULL < cd.row_count * nw * 65ULL);
            }
            total += keep_rle ? rle_vram : (cd.row_count * ew);
            if (cd.validity_mode == TZDB_VAL_BITMASK) total += ((static_cast<uint64_t>(cd.row_count) + 63ULL) >> 6u) * 8ULL;
        }
        return total;
    }
    uint64_t total = static_cast<uint64_t>(nrgs) * 80ULL, packed = 0ULL;
    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        const TzdbChunkDesc &cd = tz.chunk(sp.cidx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL) continue;
        const uint64_t ent = cd.extra_u32_0 > 0u ? cd.extra_u32_0 : (cd.row_count + 1ULL);
        const uint64_t db = cd.extra_u32_1 > 0u ? cd.extra_u32_1 : cd.uncompressed_bytes;
        uint32_t bw = 0u;
        for (uint64_t v = ent > 1ULL ? (ent - 1ULL) : 0ULL; v > 0ULL && bw < 32u; v >>= 1u) ++bw;
        if (bw > 0u && cd.row_count > 0u) {
            packed += ((((static_cast<uint64_t>(cd.row_count) * bw + 31ULL) / 32ULL) * 4ULL) + 15ULL) & ~15ULL;
        }
        total += ent * 8ULL + db;
    }
    return total + packed;
}

bool ShouldSelectiveFetchColdTzdbCol(const StoreScanSource &src, const StoreColSpec &sp,
                                     uint64_t surviving_rows, uint64_t running_resident_bytes,
                                     uint64_t budget_bytes, uint64_t &est_col_bytes_out) {
    est_col_bytes_out = 0ULL;
    if (!src.tz || sp.is_row_id || surviving_rows == 0ULL || surviving_rows > 65536ULL ||
        surviving_rows * 20ULL >= src.total_rows) return false;
    est_col_bytes_out = EstimateTzdbFullColGpuBytes(*src.tz, sp);
    return (surviving_rows <= 32768ULL) || IsVramTightForColdCol(running_resident_bytes, est_col_bytes_out, budget_bytes);
}

bool MaterializeSelectedStoreColsOnGpu(ExecRuntimeState &state, const StoreScanSource &src,
                                       const std::vector<StoreColSpec> &out_specs,
                                       const int32_t *d_row_ids_or_null, uint64_t out_rows,
                                       std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
                                       std::vector<DeviceColumn> &cols_out,
                                       const DeviceBuffer *d_row_ids_buf_or_null) {
    cols_out.clear(); cols_out.reserve(out_specs.size());
    if (out_specs.empty()) { return true; }
    if (d_row_ids_or_null != nullptr && out_rows == 0ULL) {
        for (size_t i = 0u; i < out_specs.size(); ++i) {
            cols_out.push_back(AllocateDeviceColumn(out_specs[i].logical_type, out_specs[i].dtype,
                                                    0ULL, 0ULL, true, state.device_id));
        }
        return true;
    }
    if (d_row_ids_or_null == nullptr) {
        if (!EnsureStoreBaseColumnRefs(state, src, out_specs, resident_refs)) { return false; }
        DeviceColumn cached_rid; bool built_rid = false;
        for (size_t i = 0u; i < out_specs.size(); ++i) {
            if (out_specs[i].is_row_id) {
                if (!built_rid) { cached_rid = BuildStoreRowIdColumnOnGpu(state, nullptr, out_rows); built_rid = true; }
                DeviceColumn c = ShareColumn(cached_rid); c.logical_type = out_specs[i].logical_type;
                cols_out.push_back(std::move(c)); continue;
            }
            auto it = resident_refs.find(out_specs[i].cidx);
            if (it == resident_refs.end()) { return false; }
            DeviceColumn c = ShareColumn(it->second); c.logical_type = out_specs[i].logical_type;
            cols_out.push_back(std::move(c));
        }
        return true;
    }
    std::vector<StoreColSpec> cold_specs; std::unordered_set<uint32_t> cold_seen;
    for (size_t i = 0u; i < out_specs.size(); ++i) {
        const StoreColSpec &sp = out_specs[i];
        if (sp.is_row_id || resident_refs.count(sp.cidx)) { continue; }
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (IsStoreColResidentLocal(src, sp, &sk)) {
            resident_refs[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash,
                                                        src.total_rows, sp.cidx, true, state.device_id);
        } else if (cold_seen.insert(sp.cidx).second) { cold_specs.push_back(sp); }
    }
    std::unordered_map<uint32_t, DeviceColumn> gathered;
    if (src.dt && out_rows <= STANDARD_VECTOR_SIZE && src.total_rows > STANDARD_VECTOR_SIZE) {
        for (auto it = cold_specs.begin(); it != cold_specs.end();) {
            if (it->dtype != TENZZA_DTYPE_I128) { ++it; continue; }
            DeviceColumn sel;
            if (!TryLoadWideBaseColumn(state.exec_ctx.client, *src.dt, src.table_hash, src.total_rows,
                                       it->storage_idx, it->logical_type, state.device_id, sel,
                                       d_row_ids_or_null, out_rows)) { return false; }
            gathered.emplace(it->cidx, std::move(sel));
            it = cold_specs.erase(it);
        }
    }
    if (src.dt && !cold_specs.empty() && src.total_rows > STANDARD_VECTOR_SIZE &&
        (out_rows <= 64ULL || (out_rows <= STANDARD_VECTOR_SIZE && cold_specs.size() >= 8u))) {
        std::vector<int32_t> h_rids(static_cast<size_t>(out_rows), 0);
        CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_rids[0], d_row_ids_or_null,
                                                      out_rows * sizeof(int32_t), state.device_id),
                        "MaterializeSelectedStoreCols:dt_rids_d2h");
        Vector rowids(LogicalType::ROW_TYPE, static_cast<idx_t>(out_rows));
        row_t *rid_dst = FlatVector::GetData<row_t>(rowids);
        bool valid = true;
        for (uint64_t i = 0ULL; i < out_rows; ++i) {
            if (h_rids[i] < 0 || static_cast<uint64_t>(h_rids[i]) >= src.total_rows) { valid = false; break; }
            rid_dst[i] = static_cast<row_t>(h_rids[i]);
        }
        if (valid) {
            vector<StorageIndex> fcols; vector<LogicalType> ftypes;
            for (size_t i = 0u; i < cold_specs.size(); ++i) {
                fcols.push_back(cold_specs[i].storage_idx); ftypes.push_back(cold_specs[i].logical_type);
            }
            DataChunk fetched; fetched.Initialize(state.exec_ctx.client, ftypes);
            ColumnFetchState pins;
            src.dt->GetStorage().Fetch(DuckTransaction::Get(state.exec_ctx.client, src.dt->catalog),
                                       fetched, fcols, rowids, static_cast<idx_t>(out_rows), pins);
            if (fetched.size() == static_cast<idx_t>(out_rows)) {
                for (size_t i = 0u; i < cold_specs.size(); ++i) {
                    gathered[cold_specs[i].cidx] = UploadVectorToDeviceColumn(
                        fetched.data[i], out_rows, cold_specs[i].logical_type, state.device_id);
                }
                cold_specs.clear();
            }
        }
    }
    if (src.tz && !cold_specs.empty()) {
        const uint64_t budget = EstimateCoordinatedStoreBudgetBytes();
        uint64_t run_res = GetStoreResidentBytesSafe(src);
        std::vector<StoreColSpec> cand_sel, upload_specs; std::vector<uint64_t> cand_est;
        auto adv = [&](uint64_t eb) { run_res = (eb <= UINT64_MAX - run_res) ? (run_res + eb) : UINT64_MAX; };
        for (size_t i = 0u; i < cold_specs.size(); ++i) {
            uint64_t eb = 0ULL;
            if (ShouldSelectiveFetchColdTzdbCol(src, cold_specs[i], out_rows, run_res, budget, eb)) {
                cand_sel.push_back(cold_specs[i]); cand_est.push_back(eb);
            } else {
                adv(eb > 0ULL ? eb : EstimateTzdbFullColGpuBytes(*src.tz, cold_specs[i]));
                upload_specs.push_back(cold_specs[i]);
            }
        }
        if (!cand_sel.empty()) {
            std::vector<uint32_t> h_rids(static_cast<size_t>(out_rows), 0u), touched;
            CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_rids[0], d_row_ids_or_null,
                                                          out_rows * sizeof(uint32_t), state.device_id),
                            "MaterializeSelectedStoreCols:rids_d2h");
            if (out_rows > 64ULL) { CollectTouchedTzdbRowGroups(*src.tz, h_rids, touched); }
            std::vector<StoreColSpec> sel_specs;
            for (size_t i = 0u; i < cand_sel.size(); ++i) {
                const bool keep =
                    (out_rows <= 64ULL) ||
                    (touched.size() <= 32u &&
                     SumTouchedTzdbUncompBytes(*src.tz, cand_sel[i].cidx, touched) <= (64ULL << 20)) ||
                    IsVramTightForColdCol(run_res, cand_est[i], budget);
                if (keep) { sel_specs.push_back(cand_sel[i]); }
                else { adv(cand_est[i]); upload_specs.push_back(cand_sel[i]); }
            }
            if (sel_specs.empty() || FetchColdTzdbColsByRowIds(state, *src.tz, sel_specs, h_rids, out_rows, gathered)) {
                if (!sel_specs.empty()) { SetTzdbMetaLocal(*src.tz); }
                cold_specs = std::move(upload_specs);
            }
        }
    }
    if (!cold_specs.empty() && !EnsureStoreBaseColumnRefs(state, src, cold_specs, resident_refs)) { return false; }

    DeviceColumn cached_rid; bool built_rid = false;
    for (size_t i = 0u; i < out_specs.size(); ++i) {
        const StoreColSpec &sp = out_specs[i];
        if (sp.is_row_id) {
            if (!built_rid) {
                if (!d_row_ids_buf_or_null) { return false; }
                cached_rid = BuildStoreRowIdColumnOnGpu(state, d_row_ids_buf_or_null, out_rows);
                built_rid = true;
            }
            DeviceColumn c = ShareColumn(cached_rid); c.logical_type = sp.logical_type;
            cols_out.push_back(std::move(c)); continue;
        }
        auto git = gathered.find(sp.cidx);
        if (git != gathered.end()) {
            DeviceColumn c = ShareColumn(git->second); c.logical_type = sp.logical_type;
            cols_out.push_back(std::move(c)); continue;
        }
        auto rit = resident_refs.find(sp.cidx);
        if (rit == resident_refs.end()) { return false; }
        DeviceColumn g = GatherColumn(rit->second, d_row_ids_or_null, out_rows, false, state.device_id);
        state.RecordKernelLaunch(1ULL);
        g.logical_type = sp.logical_type;
        gathered[sp.cidx] = ShareColumn(g);
        cols_out.push_back(std::move(g));
    }
    return true;
}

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
    return pruner_helpers::TryPruneTzdbRowGroupsRecursive(tz, cols, filter_bindings, all_preds, pr_out);
}

void PruneTautologicalTzdbPreds(const TzdbTableHandle &tz, const std::vector<StoreColSpec> &col_specs,
                                const vector<ColumnBinding> &col_bindings,
                                vector<unique_ptr<Expression>> &preds_io) {
    if (preds_io.empty() || tz.rg_count() == 0u) return;
    std::vector<const Expression *> flat;
    for (size_t i = 0u; i < preds_io.size(); ++i) {
        if (preds_io[i]) FlattenConjunctionAndExprs(*preds_io[i], flat);
    }
    for (size_t i = 0u; i < flat.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*flat[i]);
        if (flat[i]->IsVolatile() || flat[i]->HasSubquery() || ExprContainsErrorFunction(*flat[i])) return;
    }
    if (flat.empty()) return;

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    for (size_t i = 0u; i < col_bindings.size() && i < col_specs.size(); ++i) {
        bind_to_slot[PackBindingKey(col_bindings[i])] = i;
    }
    auto is_widen = [](LogicalTypeId s, LogicalTypeId d) -> bool {
        if (s == LogicalTypeId::TINYINT) return d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
        if (s == LogicalTypeId::SMALLINT) return d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
        if (s == LogicalTypeId::INTEGER) return d == LogicalTypeId::BIGINT;
        if (s == LogicalTypeId::UTINYINT) return d == LogicalTypeId::USMALLINT || d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT || d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
        if (s == LogicalTypeId::USMALLINT) return d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
        if (s == LogicalTypeId::UINTEGER) return d == LogicalTypeId::UBIGINT || d == LogicalTypeId::BIGINT;
        return false;
    };
    auto resolve_col = [&](const Expression &e, size_t &slot_out, bool &widened) -> bool {
        widened = false;
        const Expression *cur = &e;
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const BoundCastExpression &ce = cur->Cast<BoundCastExpression>();
            if (!ce.try_cast && ce.child && is_widen(ce.child->return_type.id(), ce.return_type.id())) {
                cur = ce.child.get(); widened = true;
            }
        }
        size_t idx = col_specs.size();
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) idx = cur->Cast<BoundReferenceExpression>().index;
        else if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = cur->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            auto it = bind_to_slot.find(PackBindingKey(cr.binding));
            if (it != bind_to_slot.end()) idx = it->second;
        }
        if (idx >= col_specs.size() || col_specs[idx].is_row_id || col_specs[idx].cidx >= tz.num_cols() ||
            col_specs[idx].logical_type != cur->return_type) return false;
        slot_out = idx; return true;
    };

    struct ColBounds { bool valid, is_u; int64_t mins, maxs; uint64_t minu, maxu; };
    std::unordered_map<uint32_t, ColBounds> cache;
    auto get_bounds = [&](uint32_t cidx, const LogicalType &lt) -> const ColBounds & {
        auto it = cache.find(cidx);
        if (it != cache.end()) return it->second;
        ColBounds b = {false, false, 0, 0, 0, 0};
        const LogicalTypeId tid = lt.id();
        const bool is_s = (tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::SMALLINT ||
                           tid == LogicalTypeId::INTEGER || tid == LogicalTypeId::BIGINT ||
                           tid == LogicalTypeId::DATE || tid == LogicalTypeId::TIMESTAMP || tid == LogicalTypeId::TIMESTAMP_TZ);
        const bool is_u = (tid == LogicalTypeId::UTINYINT || tid == LogicalTypeId::USMALLINT ||
                           tid == LogicalTypeId::UINTEGER || tid == LogicalTypeId::UBIGINT || tid == LogicalTypeId::BOOLEAN);
        if (cidx < tz.num_cols() && (is_s || is_u)) {
            bool ok = true, any = false;
            int64_t mns = std::numeric_limits<int64_t>::max(), mxs = std::numeric_limits<int64_t>::min();
            uint64_t mnu = UINT64_MAX, mxu = 0ULL;
            for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
                const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                if (cd.row_count == 0u) continue;
                const TzdbRgZoneMap &zm = cd.zone_map;
                if (cd.validity_mode != TZDB_VAL_ALL_VALID || zm.null_count != 0ULL || zm.has_min_max == 0u ||
                    zm.is_floating != 0u || (is_u != (zm.is_unsigned != 0u))) { ok = false; break; }
                any = true;
                if (is_u) {
                    uint64_t lo = 0ULL, hi = 0ULL;
                    std::memcpy(&lo, &zm.min_i64, 8u); std::memcpy(&hi, &zm.max_i64, 8u);
                    mnu = std::min<uint64_t>(mnu, lo); mxu = std::max<uint64_t>(mxu, hi);
                } else {
                    mns = std::min<int64_t>(mns, zm.min_i64); mxs = std::max<int64_t>(mxs, zm.max_i64);
                }
            }
            if (ok && any) { b = ColBounds{true, is_u, mns, mxs, mnu, mxu}; }
        }
        return cache.insert(std::make_pair(cidx, b)).first->second;
    };
    auto is_taut = [&](size_t slot, bool widened, ExpressionType et, const Value &raw) -> bool {
        if (raw.IsNull()) return false;
        const StoreColSpec &sp = col_specs[slot];
        const ColBounds &b = get_bounds(sp.cidx, sp.logical_type);
        if (!b.valid) return false;
        Value eff = raw;
        if (widened || raw.type() != sp.logical_type) {
            try {
                Value nar = raw.DefaultCastAs(sp.logical_type), rt = nar.DefaultCastAs(raw.type());
                if (nar.IsNull() || rt.IsNull() || rt != raw) return false;
                eff = std::move(nar);
            } catch (...) { return false; }
        }
        uint64_t u = 0ULL; int64_t s = 0LL;
        if (!TryExtractScalar(eff, b.is_u, u, s)) return false;
        return b.is_u ? EvalRangeTautology(b.minu, b.maxu, et, u) : EvalRangeTautology(b.mins, b.maxs, et, s);
    };

    std::vector<const Expression *> kept;
    bool pruned_any = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        bool taut = false, widened = false;
        size_t slot = 0u;
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
            const auto &cmp = e->Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right) {
                if (resolve_col(*cmp.left, slot, widened) && cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    taut = is_taut(slot, widened, cmp.GetExpressionType(), cmp.right->Cast<BoundConstantExpression>().value);
                } else if (resolve_col(*cmp.right, slot, widened) && cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    taut = is_taut(slot, widened, FlipGpuComparisonType(cmp.GetExpressionType()), cmp.left->Cast<BoundConstantExpression>().value);
                }
            }
        } else if (e->GetExpressionClass() == ExpressionClass::BOUND_BETWEEN) {
            const auto &bt = e->Cast<BoundBetweenExpression>();
            if (bt.input && bt.lower && bt.upper && resolve_col(*bt.input, slot, widened) &&
                bt.lower->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                bt.upper->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                taut = is_taut(slot, widened, bt.lower_inclusive ? ExpressionType::COMPARE_GREATERTHANOREQUALTO : ExpressionType::COMPARE_GREATERTHAN,
                               bt.lower->Cast<BoundConstantExpression>().value) &&
                       is_taut(slot, widened, bt.upper_inclusive ? ExpressionType::COMPARE_LESSTHANOREQUALTO : ExpressionType::COMPARE_LESSTHAN,
                               bt.upper->Cast<BoundConstantExpression>().value);
            }
        }
        if (taut) pruned_any = true;
        else kept.push_back(e);
    }
    if (!pruned_any) return;
    vector<unique_ptr<Expression>> rebuilt;
    for (size_t i = 0u; i < kept.size(); ++i) rebuilt.push_back(kept[i]->Copy());
    preds_io = std::move(rebuilt);
}

bool ResolveScanOutputSpecs(const StoreScanSource &src, const ExecNode &scan_node,
                            std::vector<StoreColSpec> &scan_out_specs) {
    scan_out_specs.clear();
    const size_t n_out = scan_node.output_bindings.size();
    const bool use_proj = (scan_node.table_function.projection_pushdown && !scan_node.projection_ids.empty());
    for (size_t i = 0u; i < n_out; ++i) {
        if (use_proj && i >= scan_node.projection_ids.size()) return false;
        const idx_t rel = use_proj ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        StoreColSpec sp;
        if (rel >= scan_node.column_ids.size() || !TryResolveStoreColSpec(src, scan_node.column_ids[rel], sp)) return false;
        if (i < scan_node.output_types.size()) sp.logical_type = scan_node.output_types[i];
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
        final_specs.size() != out_types.size()) { return false; }
    if (final_specs.size() < 8u) {
        bool any_cold = false;
        for (size_t i = 0u; i < final_specs.size(); ++i) {
            if (!final_specs[i].is_row_id && !IsStoreColResidentLocal(src, final_specs[i])) { any_cold = true; break; }
        }
        if (!any_cold) { return false; }
    }
    std::vector<uint32_t> col_indices; col_indices.reserve(final_specs.size());
    for (size_t i = 0u; i < final_specs.size(); ++i) {
        if (final_specs[i].is_row_id || final_specs[i].cidx >= src.tz->num_cols() ||
            src.tz->duckdb_types()[final_specs[i].cidx] != out_types[i]) { return false; }
        col_indices.push_back(final_specs[i].cidx);
    }
    std::vector<uint32_t> h_rids(static_cast<size_t>(out_count), 0u);
    CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_rids[0], d_row_ids_u32,
                                                  out_count * sizeof(uint32_t), state.device_id), d2h_label);
    if (out_count > 64ULL) {
        std::vector<uint32_t> touched; CollectTouchedTzdbRowGroups(*src.tz, h_rids, touched);
        const uint64_t budget = EstimateCoordinatedStoreBudgetBytes(), cur_res = GetStoreResidentBytesSafe(src);
        uint64_t cold_est = 0ULL, touched_uncomp = 0ULL; std::unordered_set<uint32_t> seen;
        for (size_t i = 0u; i < final_specs.size(); ++i) {
            const StoreColSpec &sp = final_specs[i];
            if (sp.is_row_id || !seen.insert(sp.cidx).second || IsStoreColResidentLocal(src, sp)) { continue; }
            const uint64_t eb = EstimateTzdbFullColGpuBytes(*src.tz, sp);
            cold_est = (eb <= UINT64_MAX - cold_est) ? (cold_est + eb) : UINT64_MAX;
            if (touched.size() <= 32u) { touched_uncomp += SumTouchedTzdbUncompBytes(*src.tz, sp.cidx, touched); }
        }
        if (cold_est > 0ULL && !(touched.size() <= 32u && touched_uncomp <= (64ULL << 20)) &&
            !IsVramTightForColdCol(cur_res, cold_est, budget)) { return false; }
    }
    std::vector<uint64_t> rids64(h_rids.begin(), h_rids.end());
    auto host_coll = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, out_types);
    std::string rerr;
    if (!src.tz->ReadRowsByRowIds(col_indices, out_types, rids64, *host_coll, rerr) ||
        static_cast<uint64_t>(host_coll->Count()) != out_count) { return false; }
    SetTzdbMetaLocal(*src.tz);
    out_table = MakeHostBackedTable(state, host_coll, out_bindings);
    return true;
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
