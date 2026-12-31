// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Pure `.tzdb` store column resolution, selected column GPU materialization,
// and filter/predicate encoding & cost-ordered classification helpers.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes (SC-12);
// ZERO executor runtime state dependencies.

#include "storage/tzdb_store_ops.hpp"

#include "abi/primitives_loader.hpp"
#include "plan/column_type.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "storage/tzdb_cpu_plan.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <utility>

namespace duckdb {
namespace tenzza {

namespace {

inline uint64_t SaturatingMulU64Local(uint64_t a, uint64_t b) {
    if (!a || !b) return 0ULL;
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m / b) ? m : (a * b);
}

inline uint64_t SaturatingAddU64Local(uint64_t a, uint64_t b) {
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m - b) ? m : (a + b);
}

bool IsIntegralTypeIdLocal(LogicalTypeId id) {
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
           id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
           id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
}

bool IsLosslessIntWideningLocal(const LogicalType &src, const LogicalType &dst, bool allow_h) {
    const LogicalTypeId s = src.id(), d = dst.id();
    const bool sd = (d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER ||
                     d == LogicalTypeId::BIGINT || (allow_h && d == LogicalTypeId::HUGEINT));
    const bool ud = (d == LogicalTypeId::USMALLINT || d == LogicalTypeId::UINTEGER ||
                     d == LogicalTypeId::UBIGINT || (allow_h && d == LogicalTypeId::UHUGEINT));
    if (s == LogicalTypeId::TINYINT) return sd;
    if (s == LogicalTypeId::SMALLINT) return d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT || (allow_h && d == LogicalTypeId::HUGEINT);
    if (s == LogicalTypeId::INTEGER) return d == LogicalTypeId::BIGINT || (allow_h && d == LogicalTypeId::HUGEINT);
    if (s == LogicalTypeId::BIGINT) return allow_h && d == LogicalTypeId::HUGEINT;
    if (s == LogicalTypeId::UTINYINT) return sd || ud;
    if (s == LogicalTypeId::USMALLINT) return ud || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT || (allow_h && d == LogicalTypeId::HUGEINT);
    if (s == LogicalTypeId::UINTEGER) return d == LogicalTypeId::UBIGINT || d == LogicalTypeId::BIGINT || (allow_h && (d == LogicalTypeId::UHUGEINT || d == LogicalTypeId::HUGEINT));
    return allow_h && s == LogicalTypeId::UBIGINT && (d == LogicalTypeId::UHUGEINT || d == LogicalTypeId::HUGEINT);
}

const Expression *UnwrapStrictColArgLocal(const Expression &expr) {
    const Expression *cur = &expr;
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = cur->Cast<BoundCastExpression>();
        if (!bc.child) return nullptr;
        const LogicalType &s = bc.child->return_type, &d = bc.return_type;
        if (s != d && !IsLosslessIntWideningLocal(s, d, true) &&
            !(d.id() == LogicalTypeId::DOUBLE &&
              (s.id() == LogicalTypeId::FLOAT || IsIntegralTypeIdLocal(s.id())))) {
            return nullptr;
        }
        cur = bc.child.get();
    }
    if (!cur) return nullptr;
    const ExpressionClass cls = cur->GetExpressionClass();
    return (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF)
               ? cur
               : nullptr;
}

bool ExtractSimpleFixedColTypeLocal(const Expression &expr, LogicalType &col_type_out,
                                    bool require_safe_widening) {
    const Expression *cur = &expr;
    for (int depth = 0; cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++depth) {
        if (require_safe_widening && depth >= 4) return false;
        const BoundCastExpression &bc = cur->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child || bc.child->return_type.id() == LogicalTypeId::VARCHAR ||
            (require_safe_widening &&
             !IsLosslessWideningCastStorage(bc.child->return_type, bc.return_type, true))) {
            return false;
        }
        cur = bc.child.get();
    }
    if (!cur ||
        (cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF &&
         cur->GetExpressionClass() != ExpressionClass::BOUND_REF) ||
        cur->return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    col_type_out = cur->return_type;
    return true;
}

std::atomic<uint32_t> g_enc_hints_active(0u);
std::mutex g_enc_hints_mu;
std::vector<std::pair<std::thread::id, const std::vector<uint8_t> *>> g_enc_hints_slots;

} // namespace

#ifdef TENZZA_PACKED_VARCHAR_130

std::vector<TzdbGpuColSpec> ToTzdbColSpecs(const std::vector<StoreColSpec> &specs) {
    std::vector<TzdbGpuColSpec> out;
    out.reserve(specs.size());
    for (size_t i = 0u; i < specs.size(); ++i) {
        out.emplace_back(specs[i].storage_idx, specs[i].cidx, specs[i].logical_type, specs[i].dtype,
                         specs[i].is_varchar, specs[i].is_row_id);
    }
    return out;
}

DeviceColumn BuildStoreRowIdColumnOnGpuStorage(int32_t device_id,
                                               const DeviceBuffer *d_ids_opt,
                                               uint64_t out_rows,
                                               const StoreCastColumnFn &cast_col_fn,
                                               uint64_t *kernel_launches_out) {
    if (out_rows == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, device_id);
    }
    if (d_ids_opt != nullptr) {
        if (!cast_col_fn) {
            throw InternalException("[OWNER:STORAGE] BuildStoreRowIdColumnOnGpuStorage requires cast_col_fn");
        }
        DeviceColumn u32;
        u32.logical_type = LogicalType::UINTEGER;
        u32.dtype = TENZZA_DTYPE_U32;
        u32.row_count = out_rows;
        u32.byte_count = out_rows * sizeof(uint32_t);
        u32.has_nulls = false;
        u32.device_id = device_id;
        u32.storage_kind = TENZZA_STORAGE_FLAT;
        u32.data = d_ids_opt->Share();
        return cast_col_fn(u32, LogicalType::BIGINT);
    }
    DeviceColumn ones = MakeConstantColumnOnGpu(Value::BIGINT(1), LogicalType::BIGINT, out_rows, device_id);
    DeviceColumn dst = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, out_rows, 0ULL, false, device_id);
    TenzzaColumnView sv = ones.MakeView(), dv = dst.MakeMutableView();
    CheckPrimStatus(GetPrimitivesApi().prefix_sum(&sv, nullptr, 1u, &dv, device_id),
                    "BuildStoreRowIdColumnOnGpu:prefix_sum");
    if (kernel_launches_out != nullptr) *kernel_launches_out += 1ULL;
    dst.has_nulls = false;
    dst.row_count = out_rows;
    return dst;
}

bool ResolveStoreColSpecStorage(const StoreScanSource &src, const ColumnIndex &ci, StoreColSpec &out) {
    if (ci.IsRowIdColumn()) {
        out = StoreColSpec();
        out.cidx = 0xFFFFFFFFu;
        out.logical_type = LogicalType::BIGINT;
        out.dtype = TENZZA_DTYPE_I64;
        out.is_row_id = true;
        return true;
    }
    if (ci.IsVirtualColumn()) return false;
    std::string coll;
    if (src.tz) {
        const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
        if (cidx >= src.tz->num_cols() || src.tz->col_schema(cidx).logical_type == TZDB_TYPE_HUGEINT) {
            return false;
        }
        const LogicalType &lt = src.tz->duckdb_types()[cidx];
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (plan::HasNonBinaryVarcharCollationInType(lt, coll) ||
            !TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TENZZA_DTYPE_I128) {
            return false;
        }
        out.storage_idx = StorageIndex(cidx);
        out.cidx = cidx;
        out.logical_type = lt;
        out.dtype = dt;
        out.is_varchar = (src.tz->col_schema(cidx).logical_type == TZDB_TYPE_VARCHAR ||
                          dt == TENZZA_DTYPE_VARCHAR);
        return true;
    }
    if (src.dt) {
        const LogicalType &lt = src.dt->GetColumn(ci.ToLogical()).GetType();
        if (plan::HasNonBinaryVarcharCollationInType(lt, coll)) return false;
        const ColumnTypeInfo info = ResolveColumnType(lt);
        const ResidentLayout layout = info.ResidentLayout();
        if (layout == ResidentLayout::NONE) return false;
        out.storage_idx = TzdbCpuResolveStorageIndex(*src.dt, ci);
        out.cidx = static_cast<uint32_t>(out.storage_idx.GetPrimaryIndex());
        out.logical_type = lt;
        out.dtype = info.dtype;
        out.is_varchar = (layout == ResidentLayout::TEXT);
        return true;
    }
    return false;
}

bool ResolveStoreColByPrimaryIdxStorage(const StoreScanSource &src, idx_t primary_idx,
                                        StoreColSpec &out) {
    return ResolveStoreColSpecStorage(src, ColumnIndex(primary_idx), out);
}

bool ShouldSelectiveFetchColdTzdbColForSource(const StoreScanSource &src, const StoreColSpec &sp,
                                              uint64_t surviving_rows,
                                              uint64_t running_resident_bytes,
                                              uint64_t budget_bytes,
                                              uint64_t &est_col_bytes_out) {
    est_col_bytes_out = 0ULL;
    return src.tz && ShouldSelectiveFetchColdTzdbColStorage(
                         *src.tz, sp.cidx, sp.is_varchar, sp.is_row_id, src.total_rows,
                         surviving_rows, running_resident_bytes, budget_bytes, est_col_bytes_out);
}

bool MaterializeSelectedStoreColsOnGpuStorage(
    ClientContext &client, int32_t device_id, const StoreScanSource &src,
    const std::vector<StoreColSpec> &out_specs, const int32_t *d_row_ids_or_null,
    uint64_t out_rows, std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
    std::vector<DeviceColumn> &cols_out, const DeviceBuffer *d_row_ids_buf_or_null,
    const StoreCastColumnFn &cast_col_fn, uint64_t *kernel_launches_out) {
    if (kernel_launches_out != nullptr) *kernel_launches_out = 0ULL;
    cols_out.clear();
    cols_out.reserve(out_specs.size());
    if (out_specs.empty()) return true;
    if (d_row_ids_or_null != nullptr && out_rows == 0ULL) {
        for (size_t i = 0u; i < out_specs.size(); ++i) {
            cols_out.push_back(AllocateDeviceColumn(out_specs[i].logical_type, out_specs[i].dtype,
                                                    0ULL, 0ULL, true, device_id));
        }
        return true;
    }
    if (d_row_ids_or_null == nullptr) {
        if (!EnsureStoreBaseColumnRefsStorage(client, device_id, src.tz.get(), src.dt, src.store,
                                              src.table_hash, src.total_rows,
                                              ToTzdbColSpecs(out_specs), resident_refs)) {
            return false;
        }
        DeviceColumn cached_rid;
        bool built_rid = false;
        for (size_t i = 0u; i < out_specs.size(); ++i) {
            if (out_specs[i].is_row_id) {
                if (!built_rid) {
                    cached_rid = BuildStoreRowIdColumnOnGpuStorage(
                        device_id, nullptr, out_rows, cast_col_fn, kernel_launches_out);
                    built_rid = true;
                }
                DeviceColumn c = ShareColumn(cached_rid);
                c.logical_type = out_specs[i].logical_type;
                cols_out.push_back(std::move(c));
                continue;
            }
            auto it = resident_refs.find(out_specs[i].cidx);
            if (it == resident_refs.end()) return false;
            DeviceColumn c = ShareColumn(it->second);
            c.logical_type = out_specs[i].logical_type;
            cols_out.push_back(std::move(c));
        }
        return true;
    }
    std::vector<TzdbGpuColSpec> cold_specs;
    std::unordered_set<uint32_t> cold_seen;
    for (size_t i = 0u; i < out_specs.size(); ++i) {
        const StoreColSpec &sp = out_specs[i];
        if (sp.is_row_id || resident_refs.count(sp.cidx)) continue;
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (IsStoreColResident(src, sp, nullptr, &sk)) {
            resident_refs[sp.cidx] = MakeStoreRefColumn(
                sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, sp.cidx, true,
                device_id);
        } else if (cold_seen.insert(sp.cidx).second) {
            cold_specs.emplace_back(sp.storage_idx, sp.cidx, sp.logical_type, sp.dtype,
                                    sp.is_varchar, sp.is_row_id);
        }
    }
    std::unordered_map<uint32_t, DeviceColumn> gathered;
    if (src.dt && out_rows <= STANDARD_VECTOR_SIZE && src.total_rows > STANDARD_VECTOR_SIZE) {
        for (auto it = cold_specs.begin(); it != cold_specs.end();) {
            if (it->dtype != TENZZA_DTYPE_I128) { ++it; continue; }
            DeviceColumn sel;
            if (!TryLoadWideBaseColumn(client, *src.dt, src.table_hash, src.total_rows,
                                       it->storage_idx, it->logical_type, device_id, sel,
                                       d_row_ids_or_null, out_rows)) {
                return false;
            }
            gathered.emplace(it->cidx, std::move(sel));
            it = cold_specs.erase(it);
        }
    }
    if (src.dt && !cold_specs.empty() && src.total_rows > STANDARD_VECTOR_SIZE &&
        (out_rows <= 64ULL || (out_rows <= STANDARD_VECTOR_SIZE && cold_specs.size() >= 8u))) {
        std::vector<int32_t> h_rids(static_cast<size_t>(out_rows), 0);
        CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_rids[0], d_row_ids_or_null,
                                                      out_rows * sizeof(int32_t), device_id),
                        "MaterializeSelectedStoreCols:dt_rids_d2h");
        Vector rowids(LogicalType::ROW_TYPE, static_cast<idx_t>(out_rows));
        row_t *rid_dst = FlatVector::GetData<row_t>(rowids);
        bool valid = true;
        for (uint64_t i = 0ULL; i < out_rows; ++i) {
            if (h_rids[i] < 0 || static_cast<uint64_t>(h_rids[i]) >= src.total_rows) {
                valid = false;
                break;
            }
            rid_dst[i] = static_cast<row_t>(h_rids[i]);
        }
        if (valid) {
            vector<StorageIndex> fcols;
            vector<LogicalType> ftypes;
            for (size_t i = 0u; i < cold_specs.size(); ++i) {
                fcols.push_back(cold_specs[i].storage_idx);
                ftypes.push_back(cold_specs[i].logical_type);
            }
            DataChunk fetched;
            fetched.Initialize(client, ftypes);
            ColumnFetchState pins;
            src.dt->GetStorage().Fetch(DuckTransaction::Get(client, src.dt->catalog),
                                       fetched, fcols, rowids, static_cast<idx_t>(out_rows), pins);
            if (fetched.size() == static_cast<idx_t>(out_rows)) {
                for (size_t i = 0u; i < cold_specs.size(); ++i) {
                    gathered[cold_specs[i].cidx] = UploadVectorToDeviceColumn(
                        fetched.data[i], out_rows, cold_specs[i].logical_type, device_id);
                }
                cold_specs.clear();
            }
        }
    }
    if (src.tz && !cold_specs.empty()) {
        std::vector<uint32_t> rem_cidxs;
        if (SelectiveFetchColdTzdbColsOnGpu(client, device_id, *src.tz, src.store, src.total_rows,
                                            cold_specs, d_row_ids_or_null, out_rows, gathered,
                                            rem_cidxs)) {
            std::unordered_set<uint32_t> keep(rem_cidxs.begin(), rem_cidxs.end());
            std::vector<TzdbGpuColSpec> next_cold;
            for (size_t i = 0u; i < cold_specs.size(); ++i) {
                if (keep.count(cold_specs[i].cidx)) next_cold.push_back(cold_specs[i]);
            }
            cold_specs = std::move(next_cold);
        }
    }
    if (!cold_specs.empty() &&
        !EnsureStoreBaseColumnRefsStorage(client, device_id, src.tz.get(), src.dt, src.store,
                                          src.table_hash, src.total_rows, cold_specs,
                                          resident_refs)) {
        return false;
    }

    DeviceColumn cached_rid;
    bool built_rid = false;
    for (size_t i = 0u; i < out_specs.size(); ++i) {
        const StoreColSpec &sp = out_specs[i];
        if (sp.is_row_id) {
            if (!built_rid) {
                if (!d_row_ids_buf_or_null) return false;
                cached_rid = BuildStoreRowIdColumnOnGpuStorage(
                    device_id, d_row_ids_buf_or_null, out_rows, cast_col_fn, kernel_launches_out);
                built_rid = true;
            }
            DeviceColumn c = ShareColumn(cached_rid);
            c.logical_type = sp.logical_type;
            cols_out.push_back(std::move(c));
            continue;
        }
        auto git = gathered.find(sp.cidx);
        if (git != gathered.end()) {
            DeviceColumn c = ShareColumn(git->second);
            c.logical_type = sp.logical_type;
            cols_out.push_back(std::move(c));
            continue;
        }
        auto rit = resident_refs.find(sp.cidx);
        if (rit == resident_refs.end()) return false;
        DeviceColumn g = GatherColumn(rit->second, d_row_ids_or_null, out_rows, false, device_id);
        if (kernel_launches_out != nullptr) *kernel_launches_out += 1ULL;
        g.logical_type = sp.logical_type;
        gathered[sp.cidx] = ShareColumn(g);
        cols_out.push_back(std::move(g));
    }
    return true;
}

void PruneTautologicalTzdbPredsStore(const TzdbTableHandle &tz,
                                     const std::vector<StoreColSpec> &col_specs,
                                     const vector<ColumnBinding> &col_bindings,
                                     vector<unique_ptr<Expression>> &preds_io) {
    PruneTautologicalTzdbPredsStorage(tz, ToTzdbColSpecs(col_specs), col_bindings, preds_io);
}

bool ResolveScanOutputSpecsStorage(const StoreScanSource &src, const ExecNode &scan_node,
                                   std::vector<StoreColSpec> &scan_out_specs) {
    scan_out_specs.clear();
    const size_t n_out = scan_node.output_bindings.size();
    const bool use_proj =
        (scan_node.table_function.projection_pushdown && !scan_node.projection_ids.empty());
    for (size_t i = 0u; i < n_out; ++i) {
        if (use_proj && i >= scan_node.projection_ids.size()) return false;
        const idx_t rel = use_proj ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        StoreColSpec sp;
        if (rel >= scan_node.column_ids.size() ||
            !ResolveStoreColSpecStorage(src, scan_node.column_ids[rel], sp)) {
            return false;
        }
        if (i < scan_node.output_types.size()) sp.logical_type = scan_node.output_types[i];
        scan_out_specs.push_back(sp);
    }
    return true;
}

#endif // TENZZA_PACKED_VARCHAR_130

bool IsPositiveStringPatternFnStorage(const std::string &n) {
    return n == "~~" || n == "~~*" || n == "like_escape" || n == "ilike_escape" ||
           n == "contains" || n == "prefix" || n == "suffix" || n == "regexp_matches" ||
           n == "regexp_full_match";
}

bool IsNegatedStringPatternFnStorage(const std::string &n) {
    return n == "!~~" || n == "!~~*" || n == "not_like_escape" || n == "not_ilike_escape";
}

bool ExprHasRegexOrUnicodeCaseOrIlikeStorage(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const std::string n = CanonicalFuncName(expr.Cast<BoundFunctionExpression>());
        static const char *const kH[] = {
            "~~*", "!~~*", "ilike_escape", "not_ilike_escape", "regexp_matches", "regexp_full_match",
            "regexp_extract", "regexp_extract_all", "regexp_replace", "regexp_split_to_array",
            "lower", "upper", "nfc_normalize", "strip_accents"};
        for (size_t i = 0u; i < sizeof(kH) / sizeof(kH[0]); ++i) {
            if (n == kH[i]) return true;
        }
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) {
        if (!found && ExprHasRegexOrUnicodeCaseOrIlikeStorage(c)) found = true;
    });
    return found;
}

const std::vector<uint8_t> *GetFilterColEncHintsCurrentStorage() {
    if (g_enc_hints_active.load(std::memory_order_acquire) == 0u) return nullptr;
    const std::thread::id tid = std::this_thread::get_id();
    std::lock_guard<std::mutex> lk(g_enc_hints_mu);
    for (size_t i = 0u; i < g_enc_hints_slots.size(); ++i) {
        if (g_enc_hints_slots[i].first == tid) return g_enc_hints_slots[i].second;
    }
    return nullptr;
}

const std::vector<uint8_t> *SwapFilterColEncHintsTlsStorage(const std::vector<uint8_t> *next) {
    const std::thread::id tid = std::this_thread::get_id();
    std::lock_guard<std::mutex> lk(g_enc_hints_mu);
    for (size_t i = 0u; i < g_enc_hints_slots.size(); ++i) {
        if (g_enc_hints_slots[i].first == tid) {
            const std::vector<uint8_t> *prev = g_enc_hints_slots[i].second;
            if (!next) {
                g_enc_hints_slots[i] = g_enc_hints_slots.back();
                g_enc_hints_slots.pop_back();
                g_enc_hints_active.fetch_sub(1u, std::memory_order_release);
            } else {
                g_enc_hints_slots[i].second = next;
            }
            return prev;
        }
    }
    if (next) {
        g_enc_hints_slots.push_back(std::make_pair(tid, next));
        g_enc_hints_active.fetch_add(1u, std::memory_order_release);
    }
    return nullptr;
}

uint8_t ResolveFilterSlotEncodingStorage(size_t slot, const DeviceTable &input,
                                         const std::vector<uint64_t> &col_est_bytes) {
    const std::vector<uint8_t> *hints = GetFilterColEncHintsCurrentStorage();
    if (hints && slot < hints->size() && (*hints)[slot] != STORE_FENC_UNKNOWN) {
        return (*hints)[slot];
    }
    if (slot >= input.columns.size()) return STORE_FENC_UNKNOWN;
    const DeviceColumn &col = input.columns[slot];
    const uint64_t sb = (slot < col_est_bytes.size()) ? col_est_bytes[slot] : 0ULL;
    if (col.dtype == TENZZA_DTYPE_VARCHAR) {
        return (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT ||
                (col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF && col.IsDirectStoreRef() &&
                 sb > 0ULL && input.row_count > 0ULL &&
                 sb <= SaturatingMulU64Local(input.row_count, 4ULL)))
                   ? STORE_FENC_VARCHAR_DICT
                   : STORE_FENC_VARCHAR_RAW_FSST;
    }
    if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        const uint64_t flat_b = SaturatingMulU64Local(input.row_count, DTypeElementBytes(col.dtype));
        return (sb > 0ULL && flat_b > 0ULL && SaturatingMulU64Local(sb, 16ULL) <= flat_b)
                   ? STORE_FENC_FIXED_CONST_RLE
                   : STORE_FENC_FIXED_BITPACKED;
    }
    return STORE_FENC_FIXED_FLAT;
}

bool IsLowCardFlagTypeIdStorage(LogicalTypeId tid) {
    return tid == LogicalTypeId::BOOLEAN || tid == LogicalTypeId::TINYINT ||
           tid == LogicalTypeId::UTINYINT;
}

bool IsTrivialFlagScalarConstStorage(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    if (v.IsNull()) return false;
    switch (v.type().id()) {
    case LogicalTypeId::BOOLEAN:   return true;
    case LogicalTypeId::TINYINT:   return TinyIntValue::Get(v) == 0 || TinyIntValue::Get(v) == 1;
    case LogicalTypeId::SMALLINT:  return SmallIntValue::Get(v) == 0 || SmallIntValue::Get(v) == 1;
    case LogicalTypeId::INTEGER:   return IntegerValue::Get(v) == 0 || IntegerValue::Get(v) == 1;
    case LogicalTypeId::BIGINT:    return BigIntValue::Get(v) == 0LL || BigIntValue::Get(v) == 1LL;
    case LogicalTypeId::UTINYINT:  return UTinyIntValue::Get(v) <= 1u;
    case LogicalTypeId::USMALLINT: return USmallIntValue::Get(v) <= 1u;
    case LogicalTypeId::UINTEGER:  return UIntegerValue::Get(v) <= 1u;
    case LogicalTypeId::UBIGINT:   return UBigIntValue::Get(v) <= 1ULL;
    default: return false;
    }
}

bool IsNonNullBoundConstStorage(const Expression &expr) {
    return expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
           !expr.Cast<BoundConstantExpression>().value.IsNull();
}

bool IsLosslessWideningCastStorage(const LogicalType &src, const LogicalType &dst, bool int_only) {
    if (src == dst) return true;
    const LogicalTypeId s = src.id(), d = dst.id();
    if (d == LogicalTypeId::BIGINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::INTEGER || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::INTEGER) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::SMALLINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::UTINYINT;
    }
    if (d == LogicalTypeId::UBIGINT) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT ||
               s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::UINTEGER) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::USMALLINT) return s == LogicalTypeId::UTINYINT;
    if (int_only) return false;
    if (d == LogicalTypeId::DOUBLE) {
        return s == LogicalTypeId::FLOAT || s == LogicalTypeId::TINYINT ||
               s == LogicalTypeId::SMALLINT || s == LogicalTypeId::INTEGER ||
               s == LogicalTypeId::BIGINT || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER ||
               s == LogicalTypeId::UBIGINT;
    }
    return d == LogicalTypeId::TIMESTAMP && s == LogicalTypeId::DATE;
}

bool ExprTouchesVarcharTypeStorage(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) {
        if (!found && ExprTouchesVarcharTypeStorage(c)) found = true;
    });
    return found;
}

void ClassifyFixedPredTierAndRankStorage(const Expression &expr, bool require_safe_widening,
                                         int &tier_out, int &sub_rank_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    tier_out = 2;
    sub_rank_out = 0;
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        LogicalType col_t;
        const Expression *const_side = nullptr;
        bool is_cc = false;
        if (cmp.left && cmp.right) {
            if (ExtractSimpleFixedColTypeLocal(*cmp.left, col_t, require_safe_widening) &&
                IsNonNullBoundConstStorage(*cmp.right)) {
                is_cc = true;
                const_side = cmp.right.get();
            } else if (ExtractSimpleFixedColTypeLocal(*cmp.right, col_t, require_safe_widening) &&
                       IsNonNullBoundConstStorage(*cmp.left)) {
                is_cc = true;
                const_side = cmp.left.get();
            }
        }
        if (is_cc && et == ExpressionType::COMPARE_EQUAL) {
            const LogicalTypeId cid = col_t.id();
            if (!IsLowCardFlagTypeIdStorage(cid) &&
                !(const_side && IsTrivialFlagScalarConstStorage(*const_side))) {
                tier_out = 0;
                sub_rank_out = (cid == LogicalTypeId::BIGINT || cid == LogicalTypeId::UBIGINT ||
                                cid == LogicalTypeId::TIMESTAMP ||
                                cid == LogicalTypeId::TIMESTAMP_TZ || cid == LogicalTypeId::DOUBLE)
                                   ? 0
                                   : ((cid == LogicalTypeId::INTEGER ||
                                       cid == LogicalTypeId::UINTEGER ||
                                       cid == LogicalTypeId::DATE || cid == LogicalTypeId::FLOAT)
                                          ? 1
                                          : 2);
            } else {
                tier_out = 1;
                sub_rank_out = 1;
            }
            return;
        }
        if (is_cc &&
            (et == ExpressionType::COMPARE_LESSTHAN ||
             et == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
             et == ExpressionType::COMPARE_GREATERTHAN ||
             et == ExpressionType::COMPARE_GREATERTHANOREQUALTO)) {
            tier_out = 1;
            return;
        }
        if (is_cc && et == ExpressionType::COMPARE_NOTEQUAL && !require_safe_widening) {
            tier_out = 1;
            sub_rank_out = 2;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) {
        tier_out = 1;
        return;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::COMPARE_IN && op.children.size() >= 2u &&
            op.children.size() <= 9u && op.children[0]) {
            LogicalType col_t;
            if (ExtractSimpleFixedColTypeLocal(*op.children[0], col_t, require_safe_widening) &&
                !IsLowCardFlagTypeIdStorage(col_t.id())) {
                bool all_c = true, any_nf = false;
                for (size_t i = 1u; i < op.children.size(); ++i) {
                    if (!op.children[i] || !IsNonNullBoundConstStorage(*op.children[i])) {
                        all_c = false;
                        break;
                    }
                    if (!IsTrivialFlagScalarConstStorage(*op.children[i])) any_nf = true;
                }
                if (all_c) {
                    tier_out = any_nf ? 0 : 1;
                    sub_rank_out = any_nf ? 3 : (require_safe_widening ? 1 : 2);
                    return;
                }
            }
        }
        if (!require_safe_widening &&
            (et == ExpressionType::OPERATOR_IS_NULL ||
             et == ExpressionType::OPERATOR_IS_NOT_NULL ||
             et == ExpressionType::COMPARE_NOT_IN)) {
            tier_out = 1;
            sub_rank_out = 2;
        }
        return;
    }
    sub_rank_out = require_safe_widening ? 1 : 0;
}

DeviceTable MakeMaskedTableViewOnGpuStorage(const DeviceTable &input, DeviceColumn &bool_mask,
                                            int32_t device_id) {
    if (bool_mask.IsStoreRef()) EnsureFlatOnGpu(bool_mask, device_id);
    DeviceBuffer bits = PackBoolColumnToBitmaskOnGpu(bool_mask, device_id);
    if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) {
        bits = IntersectBitmasksOnGpu(bits, input.filter_bitmask, input.row_count, device_id);
    }
    DeviceTable sub;
    sub.row_count = input.row_count;
    sub.device_id = input.device_id;
    sub.bindings = input.bindings;
    sub.columns.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) {
        sub.columns.push_back(ShareColumn(input.columns[c]));
    }
    sub.has_filter_bitmask = true;
    sub.filter_bitmask = std::move(bits);
    return sub;
}

CostOrderedPred ClassifyCostOrderedPredStorage(const Expression &expr, size_t orig_idx,
                                               bool may_throw, const DeviceTable &input,
                                               const std::vector<uint64_t> &col_est_bytes,
                                               const std::vector<size_t> &ref_slots) {
    CostOrderedPred r;
    r.orig_idx = orig_idx;
    r.expr = &expr;
    r.ref_slots = ref_slots;
    r.may_throw = may_throw;
    bool touches_vc = ExprTouchesVarcharTypeStorage(expr), has_comp_vc = false;
    uint64_t vc_b = 0ULL, fx_b = 0ULL;
    uint8_t worst_fx = STORE_FENC_FIXED_CONST_RLE;
    bool any_fx = false, all_vc_dict = true, any_vc = false;
    for (size_t i = 0u; i < ref_slots.size(); ++i) {
        const size_t s = ref_slots[i];
        const uint64_t sb = (s < col_est_bytes.size()) ? col_est_bytes[s] : 0ULL;
        const uint8_t enc = ResolveFilterSlotEncodingStorage(s, input, col_est_bytes);
        if (s < input.columns.size() && input.columns[s].dtype == TENZZA_DTYPE_VARCHAR) {
            touches_vc = any_vc = true;
            const TenzzaColumnStorageKind sk = input.columns[s].storage_kind;
            if (input.columns[s].IsDirectStoreRef() &&
                (sk == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                 sk == TENZZA_STORAGE_VARCHAR_DICT_REF)) {
                has_comp_vc = true;
            }
            if (enc != STORE_FENC_VARCHAR_DICT) all_vc_dict = false;
            vc_b = SaturatingAddU64Local(vc_b, sb);
        } else {
            any_fx = true;
            if (enc == STORE_FENC_FIXED_FLAT) worst_fx = STORE_FENC_FIXED_FLAT;
            else if (enc == STORE_FENC_FIXED_BITPACKED && worst_fx < STORE_FENC_FIXED_BITPACKED) {
                worst_fx = STORE_FENC_FIXED_BITPACKED;
            }
            fx_b = SaturatingAddU64Local(fx_b, sb);
        }
    }
    if (!any_fx) worst_fx = STORE_FENC_FIXED_FLAT;
    if (!any_vc) all_vc_dict = false;
    r.touches_varchar = touches_vc;
    r.has_compressed_varchar = has_comp_vc;
    r.est_bytes = touches_vc ? vc_b : fx_b;

    const ExpressionClass cls = expr.GetExpressionClass();
    if (touches_vc) {
        const bool heavy = ExprHasRegexOrUnicodeCaseOrIlikeStorage(expr);
        if (!heavy && cls == ExpressionClass::BOUND_COMPARISON) {
            const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right &&
                ((UnwrapStrictColArgLocal(*cmp.left) && IsNonNullBoundConstStorage(*cmp.right)) ||
                 (UnwrapStrictColArgLocal(*cmp.right) && IsNonNullBoundConstStorage(*cmp.left)))) {
                r.tier = 3;
                r.hw_cost_x10 = all_vc_dict ? 20 : 60;
                const ExpressionType et = cmp.GetExpressionType();
                r.sub_rank = (et == ExpressionType::COMPARE_EQUAL)
                                 ? 0
                                 : ((et == ExpressionType::COMPARE_NOTEQUAL) ? 1 : 2);
                return r;
            }
        }
        if (!heavy && cls == ExpressionClass::BOUND_OPERATOR &&
            (expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
             expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL)) {
            const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0] &&
                UnwrapStrictColArgLocal(*op.children[0])) {
                r.tier = 3;
                r.hw_cost_x10 = all_vc_dict ? 20 : 50;
                r.sub_rank = 2;
                return r;
            }
        }
        r.tier = heavy ? 5 : 4;
        r.hw_cost_x10 = heavy ? (all_vc_dict ? 140 : 150) : (all_vc_dict ? 25 : 80);
        r.sub_rank = 2;
        if (cls == ExpressionClass::BOUND_FUNCTION) {
            const std::string n = CanonicalFuncName(expr.Cast<BoundFunctionExpression>());
            r.sub_rank = IsPositiveStringPatternFnStorage(n)
                             ? 0
                             : (IsNegatedStringPatternFnStorage(n) ? 1 : 2);
        } else if (cls == ExpressionClass::BOUND_OPERATOR &&
                   expr.GetExpressionType() == ExpressionType::OPERATOR_NOT) {
            const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0] &&
                op.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const std::string n =
                    CanonicalFuncName(op.children[0]->Cast<BoundFunctionExpression>());
                r.sub_rank = IsPositiveStringPatternFnStorage(n)
                                 ? 1
                                 : (IsNegatedStringPatternFnStorage(n) ? 0 : 2);
            }
        }
        return r;
    }
    const int base_fx = (worst_fx == STORE_FENC_FIXED_CONST_RLE)
                            ? 5
                            : ((worst_fx == STORE_FENC_FIXED_BITPACKED) ? 10 : 12);
    ClassifyFixedPredTierAndRankStorage(expr, false, r.tier, r.sub_rank);
    r.hw_cost_x10 = (r.tier == 2) ? (base_fx + 2) : base_fx;
    return r;
}

void AssignSegmentsAndSortCostOrderedPredsStorage(std::vector<CostOrderedPred> &ranked) {
    size_t cur_seg = 0u;
    bool seg_has_nonthrowing = false;
    for (size_t i = 0u; i < ranked.size(); ++i) {
        CostOrderedPred &cp = ranked[i];
        if (cp.may_throw) {
            if (seg_has_nonthrowing) {
                ++cur_seg;
                seg_has_nonthrowing = false;
            }
            cp.seg_id = cur_seg;
            ++cur_seg;
        } else {
            cp.seg_id = cur_seg;
            seg_has_nonthrowing = true;
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const CostOrderedPred &a, const CostOrderedPred &b) {
                         if (a.seg_id != b.seg_id) return a.seg_id < b.seg_id;
                         if (a.may_throw != b.may_throw) return !a.may_throw;
                         if (a.may_throw) return a.orig_idx < b.orig_idx;
                         if (a.hw_cost_x10 != b.hw_cost_x10) return a.hw_cost_x10 < b.hw_cost_x10;
                         if (a.tier != b.tier) return a.tier < b.tier;
                         if (a.tier == 3 && a.est_bytes != b.est_bytes) {
                             return a.est_bytes < b.est_bytes;
                         }
                         if (a.sub_rank != b.sub_rank) return a.sub_rank < b.sub_rank;
                         return (a.est_bytes != b.est_bytes) ? (a.est_bytes < b.est_bytes)
                                                             : (a.orig_idx < b.orig_idx);
                     });
}

} // namespace tenzza
} // namespace duckdb
