// SPDX-License-Identifier: Apache-2.0
// Unified pure-storage TZDB row-group GPU loader, VRAM budget/metadata/ZoneMap tautology
// pruner, verified min-max metadata extractor, and reusable RG-slice GPU column loaders.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes (SC-12).

#include "storage/tzdb_gpu_rg_loader.hpp"

#include "abi/engine_loader.hpp"
#include "abi/native_backend.hpp"
#include "abi/primitives_loader.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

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

uint64_t QueryEnvVramBudgetBytesStorage() {
    if (const char *raw = std::getenv("TENZZA_VRAM_BUDGET_MB")) {
        if (raw[0] != '\0' && raw[0] != '-') {
            char *ep = nullptr;
            const unsigned long long mb = std::strtoull(raw, &ep, 10);
            if (ep != nullptr && ep != raw && mb > 0ULL &&
                mb <= (std::numeric_limits<uint64_t>::max() >> 20)) {
                return static_cast<uint64_t>(mb) * (1ULL << 20);
            }
        }
    }
    return 0ULL;
}

bool QueryArbitratorStatsStorage(TenzzaMemoryArbitratorStats &st_out) {
    std::memset(&st_out, 0, sizeof(st_out));
    if (!IsPrimitivesEngineLoadedNow()) return false;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.mem_arbitrator_stats) return false;
    return papi.mem_arbitrator_stats(0, &st_out) == TENZZA_PRIM_OK &&
           st_out.effective_budget_bytes > 0ULL;
}

uint64_t QueryGpuTotalVramBytesCached() {
    static std::mutex mu; static uint64_t cached = 0ULL;
    std::lock_guard<std::mutex> lk(mu);
    if (cached > 0ULL) return cached;
    TenzzaDeviceInfo di; std::memset(&di, 0, sizeof(di));
    if (NativeEngineBackend::QueryDeviceInfo(0, di) && di.total_vram_bytes > 0ULL) { cached = di.total_vram_bytes; return cached; }
    TenzzaMemGetInfoFn fn = ResolveGpuMemGetInfoFn();
    size_t fb = 0u, tb = 0u;
    if (fn && fn(&fb, &tb) == 0 && tb > 0u) cached = tb;
    return cached;
}
uint64_t QueryGpuFreeVramBytesLive() {
    TenzzaMemoryArbitratorStats st;
    if (QueryArbitratorStatsStorage(st)) {
        const uint64_t live = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
        return (st.effective_budget_bytes > live) ? (st.effective_budget_bytes - live) : 0ULL;
    }
    TenzzaMemGetInfoFn fn = ResolveGpuMemGetInfoFn();
    size_t fb = 0u, tb = 0u;
    return (fn && fn(&fb, &tb) == 0 && tb > 0u) ? static_cast<uint64_t>(fb) : 0ULL;
}
bool IsStoreColResidentStorage(const TenzzaColumnStoreAPI *store, uint64_t table_hash,
                               uint64_t total_rows, uint32_t cidx, bool is_varchar,
                               TenzzaColumnStorageKind *sk_out = nullptr) {
    if (!store) return false;
    const TenzzaColKey key{table_hash, total_rows, cidx, 0u};
    TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
    if (!MapTzdbStoreLayoutToStorageKind(store->has_col(key), is_varchar, sk)) return false;
    if (sk_out != nullptr) *sk_out = sk;
    return true;
}

bool FetchColdTzdbColsByRowIdsStorage(ClientContext &client, int32_t device_id,
                                      const TzdbTableHandle &tz,
                                      const std::vector<TzdbGpuColSpec> &sel_specs,
                                      const std::vector<uint32_t> &h_rids, uint64_t out_rows,
                                      std::unordered_map<uint32_t, DeviceColumn> &gathered) {
    std::vector<uint32_t> cidxs(sel_specs.size());
    for (size_t i = 0u; i < sel_specs.size(); ++i) cidxs[i] = sel_specs[i].cidx;
    std::string ferr;
    if (out_rows <= static_cast<uint64_t>(STANDARD_VECTOR_SIZE)) {
        DataChunk fetched;
        if (!tz.FetchRowsByIds(h_rids, cidxs, fetched, ferr) || fetched.size() != static_cast<idx_t>(out_rows)) return false;
        for (size_t i = 0u; i < sel_specs.size(); ++i)
            gathered[sel_specs[i].cidx] = UploadVectorToDeviceColumn(fetched.data[i], out_rows, sel_specs[i].logical_type, device_id);
        return true;
    }
    std::vector<uint64_t> rids64(h_rids.begin(), h_rids.end());
    vector<LogicalType> stypes; vector<ColumnBinding> sbinds;
    for (size_t i = 0u; i < sel_specs.size(); ++i) {
        stypes.push_back(tz.duckdb_types()[sel_specs[i].cidx]); sbinds.push_back(ColumnBinding(0, i));
    }
    ColumnDataCollection coll(client, stypes);
    if (!tz.ReadRowsByRowIds(cidxs, stypes, rids64, coll, ferr) || static_cast<uint64_t>(coll.Count()) != out_rows) return false;
    DeviceTable tmp = UploadCollectionToTable(coll, sbinds, device_id);
    for (size_t i = 0u; i < sel_specs.size() && i < tmp.columns.size(); ++i) {
        tmp.columns[i].logical_type = sel_specs[i].logical_type; gathered[sel_specs[i].cidx] = std::move(tmp.columns[i]);
    }
    return true;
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
uint64_t PackBindingKeyStorage(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) | static_cast<uint64_t>(b.column_index);
}
ExpressionType FlipComparisonTypeStorage(ExpressionType et) {
    switch (et) {
    case ExpressionType::COMPARE_LESSTHAN: return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHAN: return ExpressionType::COMPARE_LESSTHAN;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    default: return et;
    }
}

void FlattenConjunctionAndStorage(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
            for (size_t i = 0u; i < conj.children.size(); ++i)
                if (conj.children[i]) FlattenConjunctionAndStorage(*conj.children[i], out);
            return;
        }
    }
    out.push_back(&expr);
}
bool WalkNonBinaryCollationStorage(const Expression &expr, std::string &found) {
    if (plan::HasNonBinaryVarcharCollationInType(expr.return_type, found)) return true;
    bool hit = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!hit && WalkNonBinaryCollationStorage(child, found)) hit = true;
    });
    return hit;
}
void CheckNonBinaryCollationStorage(const Expression &expr) {
    std::string col;
    if (WalkNonBinaryCollationStorage(expr, col)) throw NotImplementedException("NON_BINARY_COLLATION: " + col);
}
bool ExprContainsErrorFnStorage(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "error") return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprContainsErrorFnStorage(child)) found = true;
    });
    return found;
}

} // namespace

bool MapTzdbStoreLayoutToStorageKind(int32_t layout, bool is_varchar,
                                     TenzzaColumnStorageKind &out_kind) {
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

bool EnsureStoreBaseColumnRefsStorage(ClientContext &client, int32_t device_id,
                                      const TzdbTableHandle *tz_or_null,
                                      DuckTableEntry *dt_or_null, const TenzzaColumnStoreAPI *store,
                                      uint64_t table_hash, uint64_t total_rows,
                                      const std::vector<TzdbGpuColSpec> &specs,
                                      std::unordered_map<uint32_t, DeviceColumn> &refs_out) {
#ifdef TENZZA_PACKED_VARCHAR_130
    std::vector<TzdbGpuColSpec> miss_fixed, miss_str, miss_wide;
    std::unordered_set<uint32_t> checked;
    for (size_t i = 0u; i < specs.size(); ++i) {
        const TzdbGpuColSpec &sp = specs[i];
        if (sp.is_row_id || refs_out.count(sp.cidx) || !checked.insert(sp.cidx).second) continue;
        if (dt_or_null && sp.dtype == TENZZA_DTYPE_I128) { miss_wide.push_back(sp); continue; }
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (IsStoreColResidentStorage(store, table_hash, total_rows, sp.cidx, sp.is_varchar, &sk)) {
            refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, table_hash,
                                                   total_rows, sp.cidx, true, device_id);
        } else { (sp.is_varchar ? miss_str : miss_fixed).push_back(sp); }
    }
    if (!miss_fixed.empty() || !miss_str.empty()) {
        CheckQueryCancelled(client);
        if (tz_or_null) {
            for (size_t i = 0u; i < miss_fixed.size(); ++i)
                if (!EnsureGpuTzdbFixedCompColumn(*tz_or_null, table_hash, miss_fixed[i].cidx, store)) return false;
            for (size_t i = 0u; i < miss_str.size(); ++i)
                if (!EnsureGpuTzdbVarcharNativeCompColumn(*tz_or_null, table_hash, miss_str[i].cidx, store)) return false;
        } else if (dt_or_null) {
            std::vector<GpuFixedCompColSpec> fspecs; std::vector<StorageIndex> sspecs;
            for (size_t i = 0u; i < miss_fixed.size(); ++i) fspecs.emplace_back(miss_fixed[i].storage_idx, miss_fixed[i].logical_type);
            for (size_t i = 0u; i < miss_str.size(); ++i) sspecs.push_back(miss_str[i].storage_idx);
            const bool loaded =
                sspecs.empty() ? EnsureGpuFixedCompColumns(client, *dt_or_null, table_hash, total_rows, fspecs, store, true)
                : fspecs.empty() ? EnsureGpuVarcharNativeCompColumns(client, *dt_or_null, table_hash, total_rows, sspecs, store, true)
                                 : EnsureGpuMixedCompColumns(client, *dt_or_null, table_hash, total_rows, fspecs, sspecs, store, true);
            if (!loaded) return false;
        } else { return false; }
        const std::vector<TzdbGpuColSpec> *batches[2] = {&miss_fixed, &miss_str};
        for (size_t b = 0u; b < 2u; ++b) {
            for (size_t i = 0u; i < batches[b]->size(); ++i) {
                const TzdbGpuColSpec &sp = (*batches[b])[i];
                TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
                if (!IsStoreColResidentStorage(store, table_hash, total_rows, sp.cidx, sp.is_varchar, &sk)) return false;
                refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, table_hash,
                                                       total_rows, sp.cidx, true, device_id);
            }
        }
    }
    for (size_t i = 0u; i < miss_wide.size(); ++i) {
        DeviceColumn col;
        if (!TryLoadWideBaseColumn(client, *dt_or_null, table_hash, total_rows,
                                   miss_wide[i].storage_idx, miss_wide[i].logical_type, device_id, col)) return false;
        refs_out.emplace(miss_wide[i].cidx, std::move(col));
    }
    if (tz_or_null) SetTzdbStorageStatsMeta(*tz_or_null);
    return true;
#else
    (void)client; (void)device_id; (void)tz_or_null; (void)dt_or_null; (void)store;
    (void)table_hash; (void)total_rows; (void)specs; (void)refs_out;
    return false;
#endif
}

bool IsVramTightForColdColStorage(uint64_t running_resident_bytes, uint64_t est_col_bytes,
                                  uint64_t budget_bytes) {
    if (budget_bytes > 0ULL &&
        (est_col_bytes > budget_bytes || running_resident_bytes > budget_bytes - est_col_bytes)) return true;
    TenzzaMemoryArbitratorStats arb_st;
    if (QueryArbitratorStatsStorage(arb_st)) {
        const uint64_t live = arb_st.store_live_bytes + arb_st.query_live_bytes + arb_st.scratch_live_bytes;
        const uint64_t avail = (arb_st.effective_budget_bytes > live) ? (arb_st.effective_budget_bytes - live) : 0ULL;
        const uint64_t res = std::min<uint64_t>(arb_st.effective_budget_bytes / 6ULL, (1024ULL << 20));
        const uint64_t need = (est_col_bytes <= UINT64_MAX - res) ? (est_col_bytes + res) : UINT64_MAX;
        return avail < need;
    }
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

uint64_t EstimateCoordinatedStoreBudgetBytesStorage() {
    if (const char *env = std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES")) {
        char *end = nullptr;
        const unsigned long long v = std::strtoull(env, &end, 10);
        if (end && end != env && v > 0ULL) return static_cast<uint64_t>(v);
    }
    TenzzaMemoryArbitratorStats arb_st;
    if (QueryArbitratorStatsStorage(arb_st)) {
        return (arb_st.effective_budget_bytes / 100ULL) * 76ULL;
    }
    uint64_t total_b = QueryGpuTotalVramBytesCached();
    const uint64_t env_vram = QueryEnvVramBudgetBytesStorage();
    if (env_vram > 0ULL) {
        const uint64_t eff = (total_b > 0ULL) ? std::min<uint64_t>(total_b, env_vram) : env_vram;
        return (eff / 100ULL) * 76ULL;
    }
    if (total_b == 0ULL) return 8ULL << 30;
    const uint64_t raw = (total_b >= (40ULL << 30)) ? ((total_b / 100ULL) * 80ULL) : ((total_b / 100ULL) * 71ULL);
    return (raw > (256ULL << 20)) ? (raw - (128ULL << 20)) : raw;
}

uint64_t GetStoreResidentBytesSafeStorage(const TenzzaColumnStoreAPI *store) {
    if (!store) return 0ULL;
    if (store->get_storage_stats) {
        TenzzaStorageStats st; std::memset(&st, 0, sizeof(st));
        if (store->get_storage_stats(&st) == 0) return st.resident_bytes;
    }
    return store->resident_bytes ? store->resident_bytes() : 0ULL;
}
void SetTzdbStorageStatsMeta(const TzdbTableHandle &tz) {
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
}
void CollectTouchedTzdbRowGroups(const TzdbTableHandle &tz, const std::vector<uint32_t> &h_rids,
                                 std::vector<uint32_t> &touched_out) {
    touched_out.clear();
    const uint32_t total_rgs = tz.rg_count();
    if (total_rgs == 0u || h_rids.empty()) return;
    const std::vector<uint64_t> &starts = tz.rg_row_starts();
    const std::vector<uint32_t> &counts = tz.rg_row_counts();
    std::vector<uint8_t> seen(total_rgs, 0u);
    uint32_t cur = 0u;
    uint64_t lo = starts[0], hi = lo + counts[0];
    for (size_t i = 0u; i < h_rids.size(); ++i) {
        const uint64_t rid = h_rids[i];
        if (rid < lo || rid >= hi) {
            if (cur + 1u < total_rgs && rid >= starts[cur + 1u] && rid < starts[cur + 1u] + counts[cur + 1u]) ++cur;
            else {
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
        if (cd.validity_mode != TZDB_VAL_ALL_NULL && cd.inner_codec != TZDB_INNER_CONSTANT) total += cd.uncompressed_bytes;
    }
    return total;
}

uint64_t EstimateTzdbFullColGpuBytesStorage(const TzdbTableHandle &tz, uint32_t cidx,
                                            bool is_varchar, bool is_row_id) {
    if (is_row_id || cidx >= tz.num_cols()) return 0ULL;
    const uint32_t nrgs = tz.rg_count();
    const TzdbColSchema &sc = tz.col_schema(cidx);
    if (!is_varchar) {
        uint64_t total = static_cast<uint64_t>(nrgs) * 64ULL;
        const uint64_t ew = (sc.type_width > 0u) ? sc.type_width : 8ULL;
        const uint64_t nw = (ew == 8ULL) ? 4ULL : ew;
        for (uint32_t rg = 0u; rg < nrgs; ++rg) {
            const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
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
        const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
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

bool ShouldSelectiveFetchColdTzdbColStorage(const TzdbTableHandle &tz, uint32_t cidx,
                                            bool is_varchar, bool is_row_id, uint64_t total_rows,
                                            uint64_t surviving_rows,
                                            uint64_t running_resident_bytes, uint64_t budget_bytes,
                                            uint64_t &est_col_bytes_out) {
    est_col_bytes_out = 0ULL;
    if (is_row_id || surviving_rows == 0ULL || surviving_rows > 65536ULL ||
        surviving_rows * 20ULL >= total_rows) return false;
    est_col_bytes_out = EstimateTzdbFullColGpuBytesStorage(tz, cidx, is_varchar, is_row_id);
    return (surviving_rows <= 32768ULL) ||
           IsVramTightForColdColStorage(running_resident_bytes, est_col_bytes_out, budget_bytes);
}

bool SelectiveFetchColdTzdbColsOnGpu(
    ClientContext &client, int32_t device_id, const TzdbTableHandle &tz,
    const TenzzaColumnStoreAPI *store, uint64_t total_rows,
    const std::vector<TzdbGpuColSpec> &cold_specs, const int32_t *d_row_ids, uint64_t out_rows,
    std::unordered_map<uint32_t, DeviceColumn> &gathered_out,
    std::vector<uint32_t> &remaining_upload_cidxs_out) {
    remaining_upload_cidxs_out.clear();
    if (cold_specs.empty()) return false;
    const uint64_t budget = EstimateCoordinatedStoreBudgetBytesStorage();
    uint64_t run_res = GetStoreResidentBytesSafeStorage(store);
    std::vector<TzdbGpuColSpec> cand_sel; std::vector<uint64_t> cand_est; std::vector<uint32_t> upload_cidxs;
    auto adv = [&](uint64_t eb) { run_res = (eb <= UINT64_MAX - run_res) ? (run_res + eb) : UINT64_MAX; };
    for (size_t i = 0u; i < cold_specs.size(); ++i) {
        const TzdbGpuColSpec &sp = cold_specs[i];
        uint64_t eb = 0ULL;
        if (ShouldSelectiveFetchColdTzdbColStorage(tz, sp.cidx, sp.is_varchar, sp.is_row_id,
                                                   total_rows, out_rows, run_res, budget, eb)) {
            cand_sel.push_back(sp); cand_est.push_back(eb);
        } else {
            adv(eb > 0ULL ? eb : EstimateTzdbFullColGpuBytesStorage(tz, sp.cidx, sp.is_varchar, sp.is_row_id));
            upload_cidxs.push_back(sp.cidx);
        }
    }
    if (cand_sel.empty()) return false;
    std::vector<uint32_t> h_rids(static_cast<size_t>(out_rows), 0u), touched;
    CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_rids[0], d_row_ids,
                                                  out_rows * sizeof(uint32_t), device_id),
                    "MaterializeSelectedStoreCols:rids_d2h");
    if (out_rows > 64ULL) CollectTouchedTzdbRowGroups(tz, h_rids, touched);
    std::vector<TzdbGpuColSpec> sel_specs;
    for (size_t i = 0u; i < cand_sel.size(); ++i) {
        const bool keep =
            (out_rows <= 64ULL) ||
            (touched.size() <= 32u && SumTouchedTzdbUncompBytes(tz, cand_sel[i].cidx, touched) <= (64ULL << 20)) ||
            IsVramTightForColdColStorage(run_res, cand_est[i], budget);
        if (keep) sel_specs.push_back(cand_sel[i]);
        else { adv(cand_est[i]); upload_cidxs.push_back(cand_sel[i].cidx); }
    }
    if (!sel_specs.empty() &&
        !FetchColdTzdbColsByRowIdsStorage(client, device_id, tz, sel_specs, h_rids, out_rows, gathered_out)) {
        return false;
    }
    if (!sel_specs.empty()) SetTzdbStorageStatsMeta(tz);
    remaining_upload_cidxs_out = std::move(upload_cidxs);
    return true;
}

bool TryFetchTinyTzdbRowsToHostCollection(
    ClientContext &client, int32_t device_id, const TzdbTableHandle &tz,
    const TenzzaColumnStoreAPI *store, uint64_t table_hash, uint64_t total_rows,
    const std::vector<TzdbGpuColSpec> &final_specs, const vector<LogicalType> &out_types,
    const void *d_row_ids_u32, uint64_t out_count, const char *d2h_label,
    shared_ptr<ColumnDataCollection> &host_coll_out) {
    if (out_count == 0ULL || out_count > 4096ULL || final_specs.empty() ||
        final_specs.size() != out_types.size()) return false;
    if (final_specs.size() < 8u) {
        bool any_cold = false;
        for (size_t i = 0u; i < final_specs.size(); ++i) {
            if (!final_specs[i].is_row_id &&
                !IsStoreColResidentStorage(store, table_hash, total_rows, final_specs[i].cidx, final_specs[i].is_varchar)) {
                any_cold = true; break;
            }
        }
        if (!any_cold) return false;
    }
    std::vector<uint32_t> col_indices; col_indices.reserve(final_specs.size());
    for (size_t i = 0u; i < final_specs.size(); ++i) {
        if (final_specs[i].is_row_id || final_specs[i].cidx >= tz.num_cols() ||
            tz.duckdb_types()[final_specs[i].cidx] != out_types[i]) return false;
        col_indices.push_back(final_specs[i].cidx);
    }
    std::vector<uint32_t> h_rids(static_cast<size_t>(out_count), 0u);
    CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_rids[0], d_row_ids_u32,
                                                  out_count * sizeof(uint32_t), device_id), d2h_label);
    if (out_count > 64ULL) {
        std::vector<uint32_t> touched; CollectTouchedTzdbRowGroups(tz, h_rids, touched);
        const uint64_t budget = EstimateCoordinatedStoreBudgetBytesStorage();
        const uint64_t cur_res = GetStoreResidentBytesSafeStorage(store);
        uint64_t cold_est = 0ULL, touched_uncomp = 0ULL; std::unordered_set<uint32_t> seen;
        for (size_t i = 0u; i < final_specs.size(); ++i) {
            const TzdbGpuColSpec &sp = final_specs[i];
            if (sp.is_row_id || !seen.insert(sp.cidx).second ||
                IsStoreColResidentStorage(store, table_hash, total_rows, sp.cidx, sp.is_varchar)) continue;
            const uint64_t eb = EstimateTzdbFullColGpuBytesStorage(tz, sp.cidx, sp.is_varchar, sp.is_row_id);
            cold_est = (eb <= UINT64_MAX - cold_est) ? (cold_est + eb) : UINT64_MAX;
            if (touched.size() <= 32u) touched_uncomp += SumTouchedTzdbUncompBytes(tz, sp.cidx, touched);
        }
        if (cold_est > 0ULL && !(touched.size() <= 32u && touched_uncomp <= (64ULL << 20)) &&
            !IsVramTightForColdColStorage(cur_res, cold_est, budget)) return false;
    }
    std::vector<uint64_t> rids64(h_rids.begin(), h_rids.end());
    auto host_coll = make_shared_ptr<ColumnDataCollection>(client, out_types);
    std::string rerr;
    if (!tz.ReadRowsByRowIds(col_indices, out_types, rids64, *host_coll, rerr) ||
        static_cast<uint64_t>(host_coll->Count()) != out_count) return false;
    SetTzdbStorageStatsMeta(tz);
    host_coll_out = std::move(host_coll);
    return true;
}

void PruneTautologicalTzdbPredsStorage(const TzdbTableHandle &tz,
                                       const std::vector<TzdbGpuColSpec> &col_specs,
                                       const vector<ColumnBinding> &col_bindings,
                                       vector<unique_ptr<Expression>> &preds_io) {
    if (preds_io.empty() || tz.rg_count() == 0u) return;
    std::vector<const Expression *> flat;
    for (size_t i = 0u; i < preds_io.size(); ++i) if (preds_io[i]) FlattenConjunctionAndStorage(*preds_io[i], flat);
    for (size_t i = 0u; i < flat.size(); ++i) {
        CheckNonBinaryCollationStorage(*flat[i]);
        if (flat[i]->IsVolatile() || flat[i]->HasSubquery() || ExprContainsErrorFnStorage(*flat[i])) return;
    }
    if (flat.empty()) return;

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    for (size_t i = 0u; i < col_bindings.size() && i < col_specs.size(); ++i) {
        bind_to_slot[PackBindingKeyStorage(col_bindings[i])] = i;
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
            auto it = bind_to_slot.find(PackBindingKeyStorage(cr.binding));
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
            if (ok && any) b = ColBounds{true, is_u, mns, mxs, mnu, mxu};
        }
        return cache.insert(std::make_pair(cidx, b)).first->second;
    };
    auto is_taut = [&](size_t slot, bool widened, ExpressionType et, const Value &raw) -> bool {
        if (raw.IsNull()) return false;
        const TzdbGpuColSpec &sp = col_specs[slot];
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
                    taut = is_taut(slot, widened, FlipComparisonTypeStorage(cmp.GetExpressionType()), cmp.left->Cast<BoundConstantExpression>().value);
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

bool TryExtractVerifiedColMinMaxMetadata(ClientContext &client, const ExecNode &agg_node,
                                         const Expression &val_expr, TenzzaDType val_dtype,
                                         const LogicalType &val_logical_type, int64_t &min_out,
                                         int64_t &max_out, bool &is_signed_out) {
    min_out = 0LL; max_out = 0LL; is_signed_out = true;
    bool have_type_fallback = false;
    int64_t fb_min = 0LL, fb_max = 0LL;
    switch (val_dtype) {
    case TENZZA_DTYPE_BOOL: min_out = 0LL; max_out = 1LL; is_signed_out = false; return true;
    case TENZZA_DTYPE_I8: is_signed_out = true; have_type_fallback = true; fb_min = -128LL; fb_max = 127LL; break;
    case TENZZA_DTYPE_U8: is_signed_out = false; have_type_fallback = true; fb_min = 0LL; fb_max = 255LL; break;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_I32: case TENZZA_DTYPE_I64: is_signed_out = true; break;
    case TENZZA_DTYPE_U16: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_U64: is_signed_out = false; break;
    default: return false;
    }

    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = (!agg_node.children.empty() && agg_node.children[0]) ? agg_node.children[0].get() : nullptr;
    for (int hop = 0; hop < 6 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN) break;
        if (cur->kind == ExecNodeKind::PROJECTION && cur->children.size() == 1u && cur->children[0]) {
            proj_chain.push_back(cur); cur = cur->children[0].get();
        } else if (cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0]) {
            cur = cur->children[0].get();
        } else { cur = nullptr; break; }
    }

    const Expression *col_expr = &val_expr;
    for (size_t p = 0u; p < proj_chain.size() && col_expr != nullptr; ++p) {
        if (col_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) { col_expr = nullptr; break; }
        const BoundColumnRefExpression &cr = col_expr->Cast<BoundColumnRefExpression>();
        const ExecNode *pn = proj_chain[p];
        const Expression *next_e = nullptr;
        for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
            if (pn->output_bindings[i] == cr.binding) { next_e = pn->expressions[i].get(); break; }
        }
        col_expr = next_e;
    }

    if (cur != nullptr && cur->kind == ExecNodeKind::SEQ_SCAN && cur->bind_data &&
        col_expr != nullptr && col_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = col_expr->Cast<BoundColumnRefExpression>();
        const bool use_proj = (cur->table_function.projection_pushdown && !cur->projection_ids.empty());
        uint32_t cidx = std::numeric_limits<uint32_t>::max();
        for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
            if (use_proj && i >= cur->projection_ids.size()) break;
            if (cur->output_bindings[i] == cr.binding) {
                const idx_t rel = use_proj ? cur->projection_ids[i] : i;
                if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) {
                    cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                }
                break;
            }
        }

        std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(cur->bind_data.get());
        DuckTableEntry *duck_tbl = nullptr;
        if (IsTableFunctionName(cur->table_function, "seq_scan")) {
            TableScanBindData &bind = cur->bind_data->Cast<TableScanBindData>();
            if (bind.table.IsDuckTable()) {
                duck_tbl = &bind.table.Cast<DuckTableEntry>();
                if (!tz) tz = TzdbRegistry::Instance().FindForDuckTable(client, *duck_tbl);
            }
        }
        if (tz && cidx < tz->num_cols() && tz->rg_count() > 0u) {
            bool all_ok = true, any_non_null_rg = false;
            int64_t gmin_s = std::numeric_limits<int64_t>::max(), gmax_s = std::numeric_limits<int64_t>::min();
            uint64_t gmin_u = std::numeric_limits<uint64_t>::max(), gmax_u = 0ULL;
            for (uint32_t rg = 0u; rg < tz->rg_count(); ++rg) {
                const TzdbChunkDesc &cd = tz->chunk(cidx, rg);
                if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL || cd.zone_map.null_count >= cd.row_count) continue;
                const TzdbRgZoneMap &zm = cd.zone_map;
                if (zm.has_min_max == 0u || zm.is_floating != 0u || (zm.is_unsigned != 0u) != (!is_signed_out)) { all_ok = false; break; }
                any_non_null_rg = true;
                if (is_signed_out) {
                    if (zm.min_i64 < gmin_s) gmin_s = zm.min_i64;
                    if (zm.max_i64 > gmax_s) gmax_s = zm.max_i64;
                } else {
                    const uint64_t lo = static_cast<uint64_t>(zm.min_i64), hi = static_cast<uint64_t>(zm.max_i64);
                    if (lo < gmin_u) gmin_u = lo;
                    if (hi > gmax_u) gmax_u = hi;
                }
            }
            if (all_ok) {
                if (!any_non_null_rg) { min_out = 0LL; max_out = 0LL; return true; }
                if (is_signed_out && gmin_s <= gmax_s) { min_out = gmin_s; max_out = gmax_s; return true; }
                if (!is_signed_out && gmin_u <= gmax_u) { min_out = static_cast<int64_t>(gmin_u); max_out = static_cast<int64_t>(gmax_u); return true; }
            }
        } else if (duck_tbl != nullptr && cidx != std::numeric_limits<uint32_t>::max()) {
            unique_ptr<BaseStatistics> stats = duck_tbl->GetStatistics(client, NumericCast<column_t>(cidx));
            if (stats) {
                if (!stats->CanHaveNoNull()) { min_out = 0LL; max_out = 0LL; return true; }
                int64_t mn = 0LL, mx = 0LL;
                if (RowGroupPruner::ExtractFixedStatsMinMax(*stats, val_logical_type, mn, mx)) { min_out = mn; max_out = mx; return true; }
            }
        }
    }
    if (have_type_fallback) { min_out = fb_min; max_out = fb_max; return true; }
    return false;
}

void CopyTzdbRgValidityBitsRange(const uint64_t *src_bits_or_null, uint64_t src_rows,
                                 uint64_t dst_row_offset, std::vector<uint64_t> &dst_bits,
                                 bool &any_null_out) {
    if (src_bits_or_null == nullptr) {
        for (uint64_t r = 0ULL; r < src_rows; ++r) {
            const uint64_t d = dst_row_offset + r; dst_bits[static_cast<size_t>(d >> 6u)] |= (1ULL << (d & 63u));
        }
        return;
    }
    for (uint64_t r = 0ULL; r < src_rows; ++r) {
        if (((src_bits_or_null[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL) {
            const uint64_t d = dst_row_offset + r; dst_bits[static_cast<size_t>(d >> 6u)] |= (1ULL << (d & 63u));
        } else { any_null_out = true; }
    }
}

bool LoadTzdbColumnRgsToGpu(const TzdbTableHandle &tz, const TzdbGpuColSpec &spec,
                            const std::vector<uint32_t> &rg_ids, uint64_t total_rows,
                            int32_t device_id, DeviceColumn &col_out) {
    uint64_t sum_rows = 0ULL;
    const uint32_t nrgs = tz.rg_count();
    for (size_t i = 0u; i < rg_ids.size(); ++i) {
        if (rg_ids[i] >= nrgs) return false;
        const uint64_t rc = static_cast<uint64_t>(tz.row_count(rg_ids[i]));
        if (rc > std::numeric_limits<uint64_t>::max() - sum_rows) return false;
        sum_rows += rc;
    }
    if (sum_rows != total_rows) return false;
    if (total_rows == 0ULL) { col_out = AllocateDeviceColumn(spec.logical_type, spec.dtype, 0ULL, 0ULL, true, device_id); return true; }
    if (spec.is_row_id) {
        if (total_rows > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(int64_t))) return false;
        std::vector<int64_t> rids(static_cast<size_t>(total_rows)); uint64_t dst = 0ULL;
        for (size_t i = 0u; i < rg_ids.size(); ++i) {
            const uint64_t start = tz.row_start(rg_ids[i]); const uint32_t cnt = tz.row_count(rg_ids[i]);
            for (uint32_t r = 0u; r < cnt; ++r) rids[static_cast<size_t>(dst++)] = static_cast<int64_t>(start + r);
        }
        col_out = AllocateDeviceColumn(spec.logical_type, TENZZA_DTYPE_I64, total_rows, 0ULL, false, device_id);
        col_out.has_nulls = false; col_out.data.CopyFromHost(&rids[0], total_rows * sizeof(int64_t));
        return true;
    }
    if (total_rows > std::numeric_limits<uint64_t>::max() - 63ULL) return false;
    const uint64_t valid_words = BitmaskWordCount(total_rows);
    if (valid_words > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(uint64_t))) return false;
    std::vector<uint64_t> h_valid(static_cast<size_t>(valid_words), 0ULL);
    bool any_null = false; std::string err;
    if (!spec.is_varchar) {
        const uint64_t elem_w = DTypeElementBytes(spec.dtype);
        if (elem_w == 0ULL || spec.cidx >= tz.num_cols() ||
            static_cast<uint64_t>(tz.col_schema(spec.cidx).type_width) != elem_w ||
            total_rows > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / elem_w)) return false;
        std::vector<uint8_t> h_vals(static_cast<size_t>(total_rows * elem_w), 0u);
        uint64_t row_off = 0ULL;
        for (size_t i = 0u; i < rg_ids.size(); ++i) {
            const uint32_t rg = rg_ids[i], cnt = tz.row_count(rg);
            if (cnt == 0u) continue;
            std::vector<uint64_t> rg_valid(static_cast<size_t>(BitmaskWordCount(cnt)), ~0ULL);
            if (!tz.DecodeFixedRgCpu(spec.cidx, rg, &h_vals[static_cast<size_t>(row_off * elem_w)],
                                     &rg_valid[0], err, false, true)) return false;
            const bool all_valid = (tz.chunk(spec.cidx, rg).validity_mode == TZDB_VAL_ALL_VALID);
            CopyTzdbRgValidityBitsRange(all_valid ? nullptr : &rg_valid[0], cnt, row_off, h_valid, any_null);
            row_off += cnt;
        }
        col_out = AllocateDeviceColumn(spec.logical_type, spec.dtype, total_rows, 0ULL, any_null, device_id);
        col_out.has_nulls = any_null; col_out.data.CopyFromHost(&h_vals[0], total_rows * elem_w);
        if (any_null) col_out.valid_bits.CopyFromHost(&h_valid[0], valid_words * sizeof(uint64_t));
        return true;
    }
    if (spec.cidx >= tz.num_cols() ||
        total_rows >= static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(uint32_t))) return false;
    std::vector<uint32_t> h_offs(1u, 0u), h_lens; std::vector<uint8_t> h_bytes;
    h_offs.reserve(static_cast<size_t>(total_rows) + 1u); h_lens.reserve(static_cast<size_t>(total_rows));
    uint64_t row_off = 0ULL, byte_off = 0ULL;
    for (size_t i = 0u; i < rg_ids.size(); ++i) {
        const uint32_t rg = rg_ids[i], cnt = tz.row_count(rg);
        if (cnt == 0u) continue;
        std::vector<uint32_t> rg_offs; std::vector<uint8_t> rg_bytes; std::vector<uint64_t> rg_valid;
        if (!tz.DecodeVarcharRgCpu(spec.cidx, rg, rg_offs, rg_bytes, rg_valid, err, false, true) ||
            rg_offs.size() < static_cast<size_t>(cnt) + 1u ||
            byte_off + rg_bytes.size() > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
        const uint32_t base_b = static_cast<uint32_t>(byte_off);
        for (uint32_t r = 0u; r < cnt; ++r) { h_lens.push_back(rg_offs[r + 1u] - rg_offs[r]); h_offs.push_back(base_b + rg_offs[r + 1u]); }
        if (!rg_bytes.empty()) { h_bytes.insert(h_bytes.end(), rg_bytes.begin(), rg_bytes.end()); byte_off += rg_bytes.size(); }
        CopyTzdbRgValidityBitsRange(rg_valid.empty() ? nullptr : &rg_valid[0], cnt, row_off, h_valid, any_null);
        row_off += cnt;
    }
    col_out = AllocateDeviceColumn(spec.logical_type, TENZZA_DTYPE_VARCHAR, total_rows, byte_off, any_null, device_id);
    col_out.has_nulls = any_null; col_out.byte_count = byte_off;
    if (byte_off > 0ULL) col_out.data.CopyFromHost(&h_bytes[0], byte_off);
    col_out.offsets.CopyFromHost(&h_offs[0], (total_rows + 1ULL) * sizeof(uint32_t));
    col_out.lengths.CopyFromHost(&h_lens[0], total_rows * sizeof(uint32_t));
    if (any_null) col_out.valid_bits.CopyFromHost(&h_valid[0], valid_words * sizeof(uint64_t));
    return true;
}

} // namespace tenzza
} // namespace duckdb
