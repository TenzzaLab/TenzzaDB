// SPDX-License-Identifier: Apache-2.0
// Coarse-grained TileLang-backed fused TCR GPU streaming executors (fixed, pair, string key-agg).
#include "runtime/legacy_scans/fixed_scan_reduce_internal.hpp"
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "runtime/legacy_scans/gpu_grouped_distinct_pair_scan_internal.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"
#include "runtime/legacy_scans/tl_fused_scan_internal.hpp"

#include "duckdb/main/attached_database.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

#ifdef TQEX_PACKED_VARCHAR_130
static bool TlExtractSinglePlanIntFilter(const NativePlan &plan, idx_t &scan_col_out,
                                         int32_t &pred_op_out, int64_t &val_out) {
    using namespace tqex_tcr_fused;
    if (plan.filter_clauses.empty() || plan.filter_root_index < 0 ||
        static_cast<idx_t>(plan.filter_root_index) >= plan.filter_clauses.size()) {
        return false;
    }
    const NativeFilterClauseSpec *cmp_clause = nullptr;
    const NativeFilterClauseSpec &root =
        plan.filter_clauses[static_cast<idx_t>(plan.filter_root_index)];
    if (root.kind == TQEX_FILTER_CLAUSE_COMPARE) {
        cmp_clause = &root;
    } else if (root.kind == TQEX_FILTER_CLAUSE_AND &&
               root.left_index >= 0 && root.right_index >= 0 &&
               static_cast<idx_t>(root.left_index) < plan.filter_clauses.size() &&
               static_cast<idx_t>(root.right_index) < plan.filter_clauses.size()) {
        const NativeFilterClauseSpec &lhs =
            plan.filter_clauses[static_cast<idx_t>(root.left_index)];
        const NativeFilterClauseSpec &rhs =
            plan.filter_clauses[static_cast<idx_t>(root.right_index)];
        if (lhs.kind == TQEX_FILTER_CLAUSE_IS_NOT_NULL &&
            rhs.kind == TQEX_FILTER_CLAUSE_COMPARE &&
            lhs.column_index == rhs.column_index) {
            cmp_clause = &rhs;
        } else if (rhs.kind == TQEX_FILTER_CLAUSE_IS_NOT_NULL &&
                   lhs.kind == TQEX_FILTER_CLAUSE_COMPARE &&
                   lhs.column_index == rhs.column_index) {
            cmp_clause = &lhs;
        }
    }
    if (!cmp_clause || cmp_clause->column_index < 0 ||
        static_cast<idx_t>(cmp_clause->column_index) >= plan.filter_input_indices.size()) {
        return false;
    }
    int64_t c = 0;
    if (!TqexExtractIntConstant(cmp_clause->scalar_value, c)) {
        return false;
    }
    switch (cmp_clause->compare_kind) {
    case TQEX_FILTER_COMPARE_NE:
        pred_op_out = PRED_NE;
        val_out = c;
        break;
    case TQEX_FILTER_COMPARE_EQ:
        pred_op_out = PRED_EQ;
        val_out = c;
        break;
    case TQEX_FILTER_COMPARE_GT:
        pred_op_out = PRED_GT;
        val_out = c;
        break;
    case TQEX_FILTER_COMPARE_LT:
        pred_op_out = PRED_LT;
        val_out = c;
        break;
    case TQEX_FILTER_COMPARE_GE:
        if (c == std::numeric_limits<int64_t>::min()) return false;
        pred_op_out = PRED_GT;
        val_out = c - 1LL;
        break;
    case TQEX_FILTER_COMPARE_LE:
        if (c == std::numeric_limits<int64_t>::max()) return false;
        pred_op_out = PRED_LT;
        val_out = c + 1LL;
        break;
    default:
        return false;
    }
    scan_col_out = plan.filter_input_indices[static_cast<idx_t>(cmp_clause->column_index)];
    return true;
}
#endif

static bool TlFixedScanCommonEligible(const NativePlan &plan,
                                      const TqexExecutionSourceStateShared &state,
                                      bool allow_plan_filter = false) {
    if (state.resident_cache_hit || plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan" ||
        (!allow_plan_filter &&
         (plan.filter_program || !plan.filter_clauses.empty() || plan.filter_root_index >= 0)) ||
        plan.fused_expression_program || !plan.string_filters.empty() ||
        !plan.string_transforms.empty() || plan.string_case ||
        !plan.expression_instructions.empty() || !plan.expression_outputs.empty() ||
        !plan.varchar_dictionary_requests.empty()) {
        return false;
    }
    auto &table = plan.scan->bind_data->Cast<TableScanBindData>().table;
    if (!table.IsDuckTable() ||
        !IsTableEligibleForFastGpuStorePlan(table.Cast<DuckTableEntry>())) {
        return false;
    }
    return true;
}

static void TlCopyIntegralAsI64(Vector &vec, const LogicalType &type, idx_t rows, int64_t *dst,
                                uint8_t *valid, uint8_t bit, bool &has_null, idx_t dst_offset) {
    UnifiedVectorFormat f;
    vec.ToUnifiedFormat(rows, f);
    const bool all_valid = f.validity.AllValid();
    if (type == LogicalType::BIGINT && all_valid && !f.sel->IsSet()) {
        std::memcpy(dst + dst_offset, UnifiedVectorFormat::GetData<int64_t>(f),
                    rows * sizeof(int64_t));
        if (has_null) {
            if (bit == 1) {
                std::memset(valid + dst_offset, 1, rows);
            } else {
                for (idx_t i = 0; i < rows; ++i) valid[dst_offset + i] |= bit;
            }
        }
        return;
    }
    if (!all_valid && !has_null) {
        std::memset(valid, bit == 1 ? 1 : 3, dst_offset);
        has_null = true;
    }
    auto read_val = [&](idx_t j) -> int64_t {
        switch (type.id()) {
        case LogicalTypeId::TINYINT:
            return UnifiedVectorFormat::GetData<int8_t>(f)[j];
        case LogicalTypeId::SMALLINT:
            return UnifiedVectorFormat::GetData<int16_t>(f)[j];
        case LogicalTypeId::INTEGER:
            return UnifiedVectorFormat::GetData<int32_t>(f)[j];
        default:
            return UnifiedVectorFormat::GetData<int64_t>(f)[j];
        }
    };
    for (idx_t i = 0; i < rows; ++i) {
        const auto j = f.sel->get_index(i);
        const bool ok = all_valid || f.validity.RowIsValid(j);
        dst[dst_offset + i] = ok ? read_val(j) : 0LL;
        if (has_null) {
            if (bit == 1) {
                valid[dst_offset + i] = ok ? 1u : 0u;
            } else if (ok) {
                valid[dst_offset + i] |= bit;
            }
        }
    }
}

template <class T>
static void TlCopyFixedColumn(Vector &vec, idx_t rows, T *dst, uint8_t *valid, uint8_t bit,
                              bool &has_null, idx_t dst_offset) {
    UnifiedVectorFormat f;
    vec.ToUnifiedFormat(rows, f);
    const auto *src = UnifiedVectorFormat::GetData<T>(f);
    const bool all_valid = f.validity.AllValid();
    if (all_valid && !f.sel->IsSet()) {
        std::memcpy(dst + dst_offset, src, rows * sizeof(T));
        if (has_null) {
            if (bit == 1) {
                std::memset(valid + dst_offset, 1, rows);
            } else {
                for (idx_t i = 0; i < rows; ++i) valid[dst_offset + i] |= bit;
            }
        }
        return;
    }
    if (!all_valid && !has_null) {
        std::memset(valid, bit == 1 ? 1 : 3, dst_offset);
        has_null = true;
    }
    for (idx_t i = 0; i < rows; ++i) {
        const auto j = f.sel->get_index(i);
        const bool ok = all_valid || f.validity.RowIsValid(j);
        dst[dst_offset + i] = ok ? src[j] : T(0);
        if (has_null) {
            if (bit == 1) {
                valid[dst_offset + i] = ok ? 1u : 0u;
            } else if (ok) {
                valid[dst_offset + i] |= bit;
            }
        }
    }
}

static bool GetTlPairHeavyLayout(const NativePlan &p, const TqexExecutionSourceStateShared &s,
                                 TlPairHeavyLayout &layout) {
    using namespace tqex_tcr_fused;
    if (p.grouped_keys.size() != 2 || p.grouped_aggregates.size() != 3 ||
        !p.scan || !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        !p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        s.resident_cache_hit || p.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        s.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !p.scan->projection_ids.empty() ||
        p.filter_program || !p.filter_clauses.empty() || p.string_case ||
        !p.string_transforms.empty() || !p.expression_instructions.empty() ||
        !p.expression_outputs.empty() || p.grouped_filtered_topn || p.grouped_ordered_full ||
        p.grouped_having_count_greater_than >= 0 || GroupedAggregateSourceOffset(p) != 2 ||
        p.grouped_order_sources.size() != 1 || p.grouped_order_descending.size() != 1 ||
        !p.grouped_order_descending[0] || p.grouped_limit < 1 ||
        p.grouped_limit > kPairHeavyMaxWindow || p.grouped_offset < 0 ||
        p.grouped_offset > kPairHeavyMaxWindow - p.grouped_limit) {
        return false;
    }

    if (ScanFiltersPushed(p)) {
        if (p.scan->table_filters->filters.size() != 1 || p.string_filters.size() != 1) {
            return false;
        }
        const auto &filter = p.string_filters[0];
        const auto &storage = *p.scan->table_filters->filters.begin();
        if (storage.first != filter.input_index || filter.negate || !filter.literal.empty() ||
            filter.kind != TQEX_STRING_PREDICATE_NE ||
            !TlTableFilterIsNonEmptyString(*storage.second)) {
            return false;
        }
    } else if (!p.string_filters.empty()) {
        if (p.string_filters.size() != 1) {
            return false;
        }
        const auto &filter = p.string_filters[0];
        if (filter.negate || !filter.literal.empty() ||
            filter.kind != TQEX_STRING_PREDICATE_NE ||
            filter.input_index >= p.scan->output_types.size() ||
            p.scan->output_types[filter.input_index] != LogicalType::VARCHAR) {
            return false;
        }
    }

    const auto &types = p.scan->output_types;
    layout.key0 = p.grouped_keys[0].runtime_source_index;
    layout.key1 = p.grouped_keys[1].runtime_source_index;
    if (layout.key0 >= types.size() || layout.key1 >= types.size() ||
        p.grouped_keys[0].logical_type != types[layout.key0] ||
        p.grouped_keys[1].logical_type != types[layout.key1] ||
        !TlIsIntegralType(types[layout.key0]) || !TlIsIntegralType(types[layout.key1])) {
        return false;
    }
    layout.key0_type = types[layout.key0];
    layout.key1_type = types[layout.key1];

    const auto &count = p.grouped_aggregates[0];
    const auto &sum = p.grouped_aggregates[1];
    const auto &avg = p.grouped_aggregates[2];
    if (p.grouped_order_sources[0] != 2 ||
        count.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        sum.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_SUM ||
        avg.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
        count.result_type != LogicalType::BIGINT || sum.result_type != LogicalType::HUGEINT ||
        avg.result_type != LogicalType::DOUBLE) {
        return false;
    }
    layout.sum = sum.runtime_input_index;
    layout.avg = avg.runtime_input_index;
    if (layout.sum >= types.size() || layout.avg >= types.size() ||
        !TlIsIntegralType(types[layout.sum]) || !TlIsIntegralType(types[layout.avg])) {
        return false;
    }
    layout.sum_type = types[layout.sum];
    layout.avg_type = types[layout.avg];
    for (auto source : p.grouped_output_sources) {
        if (source >= 5) {
            return false;
        }
    }
    auto &table = p.scan->bind_data->Cast<TableScanBindData>().table;
    return table.IsDuckTable() &&
           IsTableEligibleForFastGpuStorePlan(table.Cast<DuckTableEntry>());
}

} // namespace

bool TryTlFixedScanReduce(ExecutionContext &ctx, const NativePlan &plan,
                                 const TqexExecutionSourceStateShared &state,
                                 vector<tqex_aggregate_result> &results) {
    using namespace tqex_tcr_fused;
    if (!TlFixedScanCommonEligible(plan, state, /*allow_plan_filter=*/true) ||
        plan.aggregates.empty()) {
        return false;
    }
    const bool has_plan_filter =
        plan.filter_program || !plan.filter_clauses.empty() || plan.filter_root_index >= 0;
    const auto *api = plan.aggregate_backend.Metadata()->FixedReduceTLAPI();
    if (!api) {
        return false;
    }
    const auto &scan = *plan.scan;
    const auto total_table_rows =
        TqexGetTableTotalRows(ctx.client, scan.bind_data->Cast<TableScanBindData>().table);
    if (total_table_rows > (1ull << 28)) {
        return false;
    }

    int32_t mode = -1;
    int32_t pred_op = PRED_NE;
    int32_t cmp_val = 0;
    bool filtered_count_star_only = false;

    if (plan.aggregates.size() == 1 &&
        plan.aggregates[0].backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR &&
        plan.aggregates[0].result_type == LogicalType::BIGINT &&
        plan.ungrouped_affine_outputs.empty() &&
        (ScanFiltersPushed(plan) || has_plan_filter)) {
        mode = FIXED_FILTER_COUNT_I16;
        pred_op = PRED_NE;
        cmp_val = 0;
        filtered_count_star_only = true;
    } else if (has_plan_filter) {
        return false;
    } else if (scan.projection_ids.empty() && scan.output_types.size() == 1 &&
               scan.output_types[0] == LogicalType::SMALLINT) {
        bool ok = true;
        for (const auto &agg : plan.aggregates) {
            const auto k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR && agg.result_type == LogicalType::BIGINT) {
                continue;
            }
            if (agg.backend_spec.input_index != 0 || agg.input_type != LogicalType::SMALLINT) {
                ok = false;
                break;
            }
            if ((k == TQEX_AGGREGATE_KIND_SUM && agg.result_type == LogicalType::HUGEINT) ||
                (k == TQEX_AGGREGATE_KIND_COUNT_VALUE && agg.result_type == LogicalType::BIGINT) ||
                (k == TQEX_AGGREGATE_KIND_AVG && agg.result_type == LogicalType::DOUBLE)) {
                continue;
            }
            ok = false;
            break;
        }
        if (ok) {
            mode = FIXED_REDUCE_1COL_I16;
        }
    } else if (scan.projection_ids.empty() && scan.output_types.size() == 2 &&
               scan.output_types[0] == LogicalType::SMALLINT &&
               scan.output_types[1] == LogicalType::SMALLINT) {
        bool ok = true;
        for (const auto &agg : plan.aggregates) {
            const auto k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR && agg.result_type == LogicalType::BIGINT) {
                continue;
            }
            if ((agg.backend_spec.input_index != 0 && agg.backend_spec.input_index != 1) ||
                agg.input_type != LogicalType::SMALLINT) {
                ok = false;
                break;
            }
            if ((k == TQEX_AGGREGATE_KIND_SUM && agg.result_type == LogicalType::HUGEINT) ||
                (k == TQEX_AGGREGATE_KIND_COUNT_VALUE && agg.result_type == LogicalType::BIGINT) ||
                (k == TQEX_AGGREGATE_KIND_AVG && agg.result_type == LogicalType::DOUBLE)) {
                continue;
            }
            ok = false;
            break;
        }
        if (ok) {
            mode = FIXED_REDUCE_2COL_I16;
        }
    } else if (scan.projection_ids.empty() && scan.output_types.size() == 1 &&
               TlIsIntegralType(scan.output_types[0])) {
        bool ok = true;
        for (const auto &agg : plan.aggregates) {
            const auto k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR && agg.result_type == LogicalType::BIGINT) {
                continue;
            }
            if (agg.backend_spec.input_index != 0 || agg.input_type != scan.output_types[0]) {
                ok = false;
                break;
            }
            if ((k == TQEX_AGGREGATE_KIND_SUM && agg.result_type == LogicalType::HUGEINT) ||
                (k == TQEX_AGGREGATE_KIND_COUNT_VALUE && agg.result_type == LogicalType::BIGINT) ||
                (k == TQEX_AGGREGATE_KIND_AVG && agg.result_type == LogicalType::DOUBLE)) {
                continue;
            }
            ok = false;
            break;
        }
        if (ok) {
            mode = FIXED_REDUCE_1COL_I64_128;
        }
    } else if (scan.projection_ids.empty() && scan.output_types.size() == 2 &&
               TlIsIntegralType(scan.output_types[0]) && TlIsIntegralType(scan.output_types[1])) {
        bool ok = true;
        for (const auto &agg : plan.aggregates) {
            const auto k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR && agg.result_type == LogicalType::BIGINT) {
                continue;
            }
            if ((agg.backend_spec.input_index != 0 && agg.backend_spec.input_index != 1) ||
                agg.input_type != scan.output_types[agg.backend_spec.input_index]) {
                ok = false;
                break;
            }
            if ((k == TQEX_AGGREGATE_KIND_SUM && agg.result_type == LogicalType::HUGEINT) ||
                (k == TQEX_AGGREGATE_KIND_COUNT_VALUE && agg.result_type == LogicalType::BIGINT) ||
                (k == TQEX_AGGREGATE_KIND_AVG && agg.result_type == LogicalType::DOUBLE)) {
                continue;
            }
            ok = false;
            break;
        }
        if (ok) {
            mode = FIXED_REDUCE_2COL_I64_128;
        }
    }
    bool minmax_stream_unsupported = false;
    if (mode < 0 && scan.projection_ids.empty() && scan.output_types.size() == 1 &&
        (TlIsIntegralType(scan.output_types[0]) ||
         scan.output_types[0] == LogicalType::DATE ||
         scan.output_types[0] == LogicalType::TIMESTAMP ||
         scan.output_types[0] == LogicalType::TIMESTAMP_TZ) &&
        plan.ungrouped_affine_outputs.empty()) {
        bool ok = true;
        for (const auto &agg : plan.aggregates) {
            const auto k = agg.backend_spec.kind;
            if (k == TQEX_AGGREGATE_KIND_COUNT_STAR && agg.result_type == LogicalType::BIGINT) {
                continue;
            }
            if (agg.backend_spec.input_index != 0 || agg.input_type != scan.output_types[0]) {
                ok = false;
                break;
            }
            if ((k == TQEX_AGGREGATE_KIND_MIN && agg.result_type == scan.output_types[0]) ||
                (k == TQEX_AGGREGATE_KIND_MAX && agg.result_type == scan.output_types[0]) ||
                (k == TQEX_AGGREGATE_KIND_COUNT_VALUE && agg.result_type == LogicalType::BIGINT)) {
                continue;
            }
            ok = false;
            break;
        }
        if (ok) {
            mode = FIXED_MINMAX_I32;
            minmax_stream_unsupported =
                (scan.output_types[0] != LogicalType::INTEGER &&
                 scan.output_types[0] != LogicalType::DATE);
        }
    }

    if (mode < 0) {
#ifdef TQEX_PACKED_VARCHAR_130
        if (total_table_rows > 0 && TqexGpuStoreEnabled() &&
            plan.aggregate_backend.Metadata()->GpuColumnStoreAPI() != nullptr) {
            bool has_float_col = false;
            for (idx_t i = 0; i < scan.output_types.size(); ++i) {
                const LogicalTypeId tid = scan.output_types[i].id();
                if (tid == LogicalTypeId::FLOAT || tid == LogicalTypeId::DOUBLE) {
                    has_float_col = true;
                    break;
                }
            }
            if (has_float_col) {
                auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
                if (table_entry.IsDuckTable() &&
                    TqexIsReadOnlyCheckpointedTable(ctx.client, table_entry.Cast<DuckTableEntry>())) {
                    tqex::AddStorageRgScanFallback(1);
                }
            }
        }
#endif
        return false;
    }

#ifdef TQEX_PACKED_VARCHAR_130
    if (total_table_rows > 0) {
        auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
        const auto *store = plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
        if (store && TqexGpuStoreEnabled() && table_entry.IsDuckTable()) {
            auto &dt = table_entry.Cast<DuckTableEntry>();
            if (TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
                int32_t res_op = -1;
                int32_t res_pred = PRED_NE;
                int64_t res_cmp = 0;
                StorageIndex si0, si1;
                LogicalType t0, t1;
                bool res_ok = false;

                if (filtered_count_star_only) {
                    if (ScanFiltersPushed(plan) && !has_plan_filter &&
                        scan.table_filters->filters.size() == 1) {
                        const auto &tf_entry = *scan.table_filters->filters.begin();
                        if (tf_entry.first < scan.column_ids.size() &&
                            !scan.column_ids[tf_entry.first].IsVirtualColumn() &&
                            TqexExtractSingleIntFilter(*tf_entry.second, res_pred, res_cmp)) {
                            const auto &cid = scan.column_ids[tf_entry.first];
                            t0 = dt.GetColumn(cid.ToLogical()).GetType();
                            if (TlIsIntegralType(t0) || t0 == LogicalType::DATE ||
                                t0 == LogicalType::TIMESTAMP || t0 == LogicalType::TIMESTAMP_TZ) {
                                si0 = ResolveLateFetchStorageIndex(dt, cid);
                                res_op = tqex_gpu_store::RES_OP_FILTER_COUNT;
                                res_ok = true;
                            }
                        }
                    } else if (!ScanFiltersPushed(plan) && has_plan_filter) {
                        idx_t fcol = 0;
                        if (TlExtractSinglePlanIntFilter(plan, fcol, res_pred, res_cmp) &&
                            fcol < scan.column_ids.size() &&
                            !scan.column_ids[fcol].IsVirtualColumn()) {
                            const auto &cid = scan.column_ids[fcol];
                            t0 = dt.GetColumn(cid.ToLogical()).GetType();
                            if (TlIsIntegralType(t0) || t0 == LogicalType::DATE ||
                                t0 == LogicalType::TIMESTAMP || t0 == LogicalType::TIMESTAMP_TZ) {
                                si0 = ResolveLateFetchStorageIndex(dt, cid);
                                res_op = tqex_gpu_store::RES_OP_FILTER_COUNT;
                                res_ok = true;
                            }
                        }
                    }
                } else if (!ScanFiltersPushed(plan) && !has_plan_filter) {
                    if ((mode == FIXED_REDUCE_1COL_I16 || mode == FIXED_REDUCE_1COL_I64_128 ||
                         mode == FIXED_MINMAX_I32) &&
                        !scan.column_ids.empty() && !scan.column_ids[0].IsVirtualColumn()) {
                        si0 = ResolveLateFetchStorageIndex(dt, scan.column_ids[0]);
                        t0 = scan.output_types[0];
                        res_op = (mode == FIXED_MINMAX_I32) ? tqex_gpu_store::RES_OP_MINMAX
                                                            : tqex_gpu_store::RES_OP_REDUCE_1COL;
                        res_ok = true;
                    } else if ((mode == FIXED_REDUCE_2COL_I16 || mode == FIXED_REDUCE_2COL_I64_128) &&
                               scan.column_ids.size() >= 2 &&
                               !scan.column_ids[0].IsVirtualColumn() &&
                               !scan.column_ids[1].IsVirtualColumn()) {
                        si0 = ResolveLateFetchStorageIndex(dt, scan.column_ids[0]);
                        si1 = ResolveLateFetchStorageIndex(dt, scan.column_ids[1]);
                        t0 = scan.output_types[0];
                        t1 = scan.output_types[1];
                        res_op = tqex_gpu_store::RES_OP_REDUCE_2COL;
                        res_ok = true;
                    }
                }

                if (res_ok) {
                    if (res_op == tqex_gpu_store::RES_OP_MINMAX) {
                        bool need_nonnull_count = false;
                        for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
                            if (plan.aggregates[i].backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                                need_nonnull_count = true;
                                break;
                            }
                        }
                        tqex::RowGroupCollectionView rg_view;
                        std::vector<StorageIndex> empty_cols;
                        tqex::TableZoneMapSummary summary;
                        if (rg_view.Init(ctx.client, dt, empty_cols) &&
                            tqex::RowGroupPruner::ComputeTableZoneMapSummaryView(
                                rg_view, si0.GetPrimaryIndex(), t0, summary) &&
                            summary.valid && summary.has_minmax &&
                            (!need_nonnull_count || !summary.can_have_null)) {
                            tqex::AddStorageRgPruned(static_cast<int64_t>(summary.total_rgs));
                            results.assign(plan.aggregates.size(), {});
                            for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
                                const auto &agg = plan.aggregates[i];
                                auto &out_res = results[i];
                                const auto k = agg.backend_spec.kind;
                                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                if (k == TQEX_AGGREGATE_KIND_COUNT_STAR ||
                                    k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                                    out_res.int64_value = static_cast<int64_t>(summary.total_rows);
                                } else if (k == TQEX_AGGREGATE_KIND_MIN) {
                                    out_res.int64_value = summary.min_val;
                                    out_res.is_null = false;
                                } else if (k == TQEX_AGGREGATE_KIND_MAX) {
                                    out_res.int64_value = summary.max_val;
                                    out_res.is_null = false;
                                }
                            }
                            TraceFixedScanReduce("tl_res_minmax_zonemap", summary.total_rows);
                            return true;
                        }
                    } else if (res_op == tqex_gpu_store::RES_OP_FILTER_COUNT &&
                               filtered_count_star_only) {
                        tqex::RgPredOp rg_op = tqex::RG_PRED_UNKNOWN_KEEP;
                        if (res_pred == PRED_NE) rg_op = tqex::RG_PRED_NE;
                        else if (res_pred == PRED_EQ) rg_op = tqex::RG_PRED_EQ;
                        else if (res_pred == PRED_GT) rg_op = tqex::RG_PRED_GT;
                        else if (res_pred == PRED_LT) rg_op = tqex::RG_PRED_LT;
                        tqex::RowGroupCollectionView rg_view;
                        std::vector<StorageIndex> empty_cols;
                        uint64_t matched = 0ULL;
                        uint32_t pruned_rgs = 0u;
                        if (rg_op != tqex::RG_PRED_UNKNOWN_KEEP &&
                            rg_view.Init(ctx.client, dt, empty_cols) &&
                            tqex::RowGroupPruner::ComputeFilteredCountView(
                                rg_view, si0.GetPrimaryIndex(), t0, rg_op, res_cmp, matched,
                                pruned_rgs)) {
                            tqex::AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
                            results.assign(plan.aggregates.size(), {});
                            for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
                                results[i].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                results[i].int64_value = static_cast<int64_t>(matched);
                                results[i].is_null = false;
                            }
                            TraceFixedScanReduce("tl_res_filter_count_rgstats", total_table_rows);
                            return true;
                        }
                    } else if (res_op == tqex_gpu_store::RES_OP_REDUCE_1COL ||
                               res_op == tqex_gpu_store::RES_OP_REDUCE_2COL) {
                        tqex::RowGroupCollectionView rg_view;
                        std::vector<StorageIndex> empty_cols;
                        tqex::RowGroupPruner::TableAggSummary s0;
                        tqex::RowGroupPruner::TableAggSummary s1;
                        const bool is_2col = (res_op == tqex_gpu_store::RES_OP_REDUCE_2COL);
                        if (rg_view.Init(ctx.client, dt, empty_cols) &&
                            tqex::RowGroupPruner::ComputeTableAggSummaryView(
                                rg_view, si0.GetPrimaryIndex(), t0, s0) &&
                            s0.valid && s0.has_sum &&
                            (!is_2col ||
                             (tqex::RowGroupPruner::ComputeTableAggSummaryView(
                                  rg_view, si1.GetPrimaryIndex(), t1, s1) &&
                              s1.valid && s1.has_sum))) {
                            tqex::AddStorageRgPruned(static_cast<int64_t>(s0.total_rgs));
                            results.assign(plan.aggregates.size(), {});
                            for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
                                const auto &agg = plan.aggregates[i];
                                auto &out_res = results[i];
                                const auto k = agg.backend_spec.kind;
                                if (k == TQEX_AGGREGATE_KIND_COUNT_STAR) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                    out_res.int64_value = static_cast<int64_t>(s0.total_rows);
                                    continue;
                                }
                                const auto &sm = (agg.backend_spec.input_index == 0) ? s0 : s1;
                                const int64_t c = static_cast<int64_t>(sm.valid_count);
                                const __int128 sum128 =
                                    (static_cast<__int128>(sm.sum_hi) << 64) |
                                    static_cast<__int128>(sm.sum_lo);
                                if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                    out_res.int64_value = c;
                                } else if (k == TQEX_AGGREGATE_KIND_SUM) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
                                    out_res.int128_lower = sm.sum_lo;
                                    out_res.int128_upper = sm.sum_hi;
                                    out_res.is_null = (c == 0);
                                } else if (k == TQEX_AGGREGATE_KIND_AVG) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
                                    out_res.double_value =
                                        c ? (static_cast<double>(sum128) / static_cast<double>(c))
                                          : 0.0;
                                    out_res.is_null = (c == 0);
                                }
                            }
                            TraceFixedScanReduce("tl_res_reduce_rgstats", s0.total_rows);
                            return true;
                        }
                    }

                    const uint64_t th = TqexGpuTableHash(dt);
                    plan.aggregate_backend.Wait();
                    bool loaded = false;
                    if (store->res_fixed_reduce) {
                        if (res_op == tqex_gpu_store::RES_OP_REDUCE_2COL) {
                            std::vector<GpuFixedCompColSpec> cols;
                            cols.reserve(2u);
                            cols.push_back(GpuFixedCompColSpec(si0, t0));
                            cols.push_back(GpuFixedCompColSpec(si1, t1));
                            loaded = EnsureGpuFixedCompColumns(ctx.client, dt, th, total_table_rows,
                                                               cols, store);
                        } else {
                            loaded = EnsureGpuFixedCompColumn(ctx.client, dt, th, total_table_rows,
                                                              si0, t0, store);
                        }
                    }
                    if (loaded) {
                        FixedReduceResult reduced{};
                        const int rc = store->res_fixed_reduce(
                            th, total_table_rows,
                            static_cast<uint32_t>(si0.GetPrimaryIndex()),
                            res_op == tqex_gpu_store::RES_OP_REDUCE_2COL
                                ? static_cast<uint32_t>(si1.GetPrimaryIndex())
                                : 0u,
                            res_op, res_pred, res_cmp, &reduced);
                        if (rc == 0) {
                            results.assign(plan.aggregates.size(), {});
                            for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
                                const auto &agg = plan.aggregates[i];
                                auto &out_res = results[i];
                                const auto k = agg.backend_spec.kind;
                                if (k == TQEX_AGGREGATE_KIND_COUNT_STAR) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                    out_res.int64_value = filtered_count_star_only
                                                              ? reduced.count0
                                                              : static_cast<int64_t>(total_table_rows);
                                    continue;
                                }
                                if (res_op == tqex_gpu_store::RES_OP_MINMAX) {
                                    const int64_t c = reduced.count0;
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                    if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                                        out_res.int64_value = c;
                                    } else if (k == TQEX_AGGREGATE_KIND_MIN) {
                                        out_res.int64_value = reduced.min_i32;
                                        out_res.is_null = c == 0;
                                    } else if (k == TQEX_AGGREGATE_KIND_MAX) {
                                        out_res.int64_value = reduced.max_i32;
                                        out_res.is_null = c == 0;
                                    }
                                    continue;
                                }
                                const int32_t col = agg.backend_spec.input_index;
                                const int64_t hi = col == 0 ? reduced.sum0_hi : reduced.sum1_hi;
                                const int64_t lo = col == 0 ? reduced.sum0_lo : reduced.sum1;
                                const int64_t c = col == 0 ? reduced.count0 : reduced.count1;
                                const __int128 sum128 =
                                    (static_cast<__int128>(hi) << 32) + static_cast<__int128>(lo);
                                if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                    out_res.int64_value = c;
                                } else if (k == TQEX_AGGREGATE_KIND_SUM) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
                                    out_res.int128_lower = static_cast<uint64_t>(sum128);
                                    out_res.int128_upper = static_cast<int64_t>(sum128 >> 64);
                                    out_res.is_null = c == 0;
                                } else if (k == TQEX_AGGREGATE_KIND_AVG) {
                                    out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
                                    out_res.double_value =
                                        c ? static_cast<double>(sum128) / static_cast<double>(c) : 0.0;
                                    out_res.is_null = c == 0;
                                }
                            }
                            TraceFixedScanReduce("tl_res_fixed_reduce", total_table_rows);
                            return true;
                        }
                    }
                }
            }
        }
    }
#endif

    if (minmax_stream_unsupported || has_plan_filter) {
        return false;
    }
    if (state.resident_cache_build &&
        total_table_rows <= TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS) {
        return false;
    }

    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    const auto workers = FixedScanWorkers(ctx, runtime);
    if (!workers) {
        return false;
    }

    plan.aggregate_backend.Wait();
    std::unique_ptr<void, decltype(api->destroy)> gpu(
        api->create(mode, workers, pred_op, cmp_val), api->destroy);
    if (!gpu) {
        return false;
    }

    std::atomic<int64_t> total_rows_seen{0};
    const bool completed = RunFixedScanWorkers(
        ctx, scan, runtime, workers,
        [&](unsigned worker, DataChunk &chunk, const std::function<bool()> &next) {
            unsigned slot_idx = 0;
            FixedReduceSlot slot{};
            if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) {
                return false;
            }
            unsigned size = 0;
            bool has_null = false;
            int64_t local_rows = 0;

            auto flush = [&]() -> bool {
                if (!size) {
                    return true;
                }
                if (api->submit_slot(gpu.get(), worker, slot_idx, size, has_null ? 1 : 0)) {
                    return false;
                }
                size = 0;
                has_null = false;
                slot_idx ^= 1u;
                return api->acquire_slot(gpu.get(), worker, slot_idx, &slot) == 0;
            };

            while (next()) {
                const auto rows = chunk.size();
                local_rows += static_cast<int64_t>(rows);
                if (size + rows > kPacketRows && !flush()) {
                    return false;
                }
                if (filtered_count_star_only) {
                    auto *dst = static_cast<int16_t *>(slot.col0) + size;
                    for (idx_t i = 0; i < rows; ++i) dst[i] = 1;
                } else if (mode == FIXED_REDUCE_1COL_I16) {
                    TlCopyFixedColumn<int16_t>(chunk.data[0], rows,
                                               static_cast<int16_t *>(slot.col0), slot.valid, 1,
                                               has_null, size);
                } else if (mode == FIXED_REDUCE_2COL_I16) {
                    UnifiedVectorFormat f0, f1;
                    chunk.data[0].ToUnifiedFormat(rows, f0);
                    chunk.data[1].ToUnifiedFormat(rows, f1);
                    const auto *s0 = UnifiedVectorFormat::GetData<int16_t>(f0);
                    const auto *s1 = UnifiedVectorFormat::GetData<int16_t>(f1);
                    auto *d0 = static_cast<int16_t *>(slot.col0) + size;
                    auto *d1 = static_cast<int16_t *>(slot.col1) + size;
                    const bool all0 = f0.validity.AllValid();
                    const bool all1 = f1.validity.AllValid();
                    if ((!all0 || !all1) && !has_null) {
                        std::memset(slot.valid, 3, size);
                        has_null = true;
                    }
                    if (all0 && !f0.sel->IsSet() && all1 && !f1.sel->IsSet()) {
                        std::memcpy(d0, s0, rows * sizeof(int16_t));
                        std::memcpy(d1, s1, rows * sizeof(int16_t));
                        if (has_null) std::memset(slot.valid + size, 3, rows);
                    } else {
                        for (idx_t i = 0; i < rows; ++i) {
                            const auto j0 = f0.sel->get_index(i);
                            const auto j1 = f1.sel->get_index(i);
                            const bool ok0 = all0 || f0.validity.RowIsValid(j0);
                            const bool ok1 = all1 || f1.validity.RowIsValid(j1);
                            d0[i] = ok0 ? s0[j0] : 0;
                            d1[i] = ok1 ? s1[j1] : 0;
                            if (has_null) {
                                slot.valid[size + i] =
                                    static_cast<uint8_t>((ok0 ? 1u : 0u) | (ok1 ? 2u : 0u));
                            }
                        }
                    }
                } else if (mode == FIXED_REDUCE_1COL_I64_128) {
                    TlCopyIntegralAsI64(chunk.data[0], scan.output_types[0], rows,
                                        static_cast<int64_t *>(slot.col0), slot.valid, 1,
                                        has_null, size);
                } else if (mode == FIXED_REDUCE_2COL_I64_128) {
                    TlCopyIntegralAsI64(chunk.data[0], scan.output_types[0], rows,
                                        static_cast<int64_t *>(slot.col0), slot.valid, 1,
                                        has_null, size);
                    TlCopyIntegralAsI64(chunk.data[1], scan.output_types[1], rows,
                                        static_cast<int64_t *>(slot.col1), slot.valid, 2,
                                        has_null, size);
                } else if (mode == FIXED_MINMAX_I32) {
                    TlCopyFixedColumn<int32_t>(chunk.data[0], rows,
                                               static_cast<int32_t *>(slot.col0), slot.valid, 1,
                                               has_null, size);
                }
                size += static_cast<unsigned>(rows);
            }
            if (size) {
                if (api->submit_slot(gpu.get(), worker, slot_idx, size, has_null ? 1 : 0)) {
                    return false;
                }
            }
            total_rows_seen.fetch_add(local_rows, std::memory_order_relaxed);
            return true;
        });

    if (!completed) {
        return false;
    }

    FixedReduceResult reduced{};
    if (api->finish(gpu.get(), &reduced)) {
        return false;
    }

    const int64_t total_rows = total_rows_seen.load(std::memory_order_relaxed);
    results.assign(plan.aggregates.size(), {});
    for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
        const auto &agg = plan.aggregates[i];
        auto &out_res = results[i];
        const auto k = agg.backend_spec.kind;
        if (k == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
            out_res.int64_value = filtered_count_star_only ? reduced.count0 : total_rows;
            continue;
        }
        const int32_t col = agg.backend_spec.input_index;
        if (mode == FIXED_REDUCE_1COL_I16 || mode == FIXED_REDUCE_2COL_I16) {
            const int64_t s = col == 0 ? reduced.sum0_lo : reduced.sum1;
            const int64_t c = col == 0 ? reduced.count0 : reduced.count1;
            if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                out_res.int64_value = c;
            } else if (k == TQEX_AGGREGATE_KIND_SUM) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
                out_res.int128_lower = static_cast<uint64_t>(s);
                out_res.int128_upper = s < 0 ? -1 : 0;
                out_res.is_null = c == 0;
            } else if (k == TQEX_AGGREGATE_KIND_AVG) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
                out_res.double_value = c ? static_cast<double>(s) / static_cast<double>(c) : 0.0;
                out_res.is_null = c == 0;
            }
        } else if (mode == FIXED_REDUCE_1COL_I64_128 || mode == FIXED_REDUCE_2COL_I64_128) {
            const int64_t hi = col == 0 ? reduced.sum0_hi : reduced.sum1_hi;
            const int64_t lo = col == 0 ? reduced.sum0_lo : reduced.sum1;
            const int64_t c = col == 0 ? reduced.count0 : reduced.count1;
            const __int128 sum128 = (static_cast<__int128>(hi) << 32) + static_cast<__int128>(lo);
            if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                out_res.int64_value = c;
            } else if (k == TQEX_AGGREGATE_KIND_SUM) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
                out_res.int128_lower = static_cast<uint64_t>(sum128);
                out_res.int128_upper = static_cast<int64_t>(sum128 >> 64);
                out_res.is_null = c == 0;
            } else if (k == TQEX_AGGREGATE_KIND_AVG) {
                out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
                out_res.double_value = c ? static_cast<double>(sum128) / static_cast<double>(c) : 0.0;
                out_res.is_null = c == 0;
            }
        } else if (mode == FIXED_MINMAX_I32) {
            const int64_t c = reduced.count0;
            out_res.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
            if (k == TQEX_AGGREGATE_KIND_COUNT_VALUE) {
                out_res.int64_value = c;
            } else if (k == TQEX_AGGREGATE_KIND_MIN) {
                out_res.int64_value = reduced.min_i32;
                out_res.is_null = c == 0;
            } else if (k == TQEX_AGGREGATE_KIND_MAX) {
                out_res.int64_value = reduced.max_i32;
                out_res.is_null = c == 0;
            }
        }
    }
    TraceFixedScanReduce("tl_fixed_reduce", static_cast<uint64_t>(total_rows));
    return true;
}

#ifdef TQEX_PACKED_VARCHAR_130
struct RleCompactKey {
    uint64_t table_hash;
    uint32_t col_idx;
    bool operator==(const RleCompactKey &o) const {
        return table_hash == o.table_hash && col_idx == o.col_idx;
    }
};

struct RleCompactKeyHash {
    size_t operator()(const RleCompactKey &k) const {
        return static_cast<size_t>(k.table_hash ^
                                   (static_cast<uint64_t>(k.col_idx) * 0x9E3779B97F4A7C15ULL));
    }
};

std::mutex &TzdbRleCompactMu() {
    static std::mutex *mu = new std::mutex();
    return *mu;
}

std::unordered_map<RleCompactKey, uint64_t, RleCompactKeyHash> &TzdbRleCompactRowCounts() {
    static std::unordered_map<RleCompactKey, uint64_t, RleCompactKeyHash> *m =
        new std::unordered_map<RleCompactKey, uint64_t, RleCompactKeyHash>();
    return *m;
}

uint64_t LookupTzdbRleCompactRows(uint64_t th, uint32_t cidx) {
    std::lock_guard<std::mutex> lk(TzdbRleCompactMu());
    auto &m = TzdbRleCompactRowCounts();
    auto it = m.find(RleCompactKey{th, cidx});
    return (it != m.end()) ? it->second : 0ULL;
}

void RecordTzdbRleCompactRows(uint64_t th, uint32_t cidx, uint64_t compact_rows) {
    std::lock_guard<std::mutex> lk(TzdbRleCompactMu());
    auto &m = TzdbRleCompactRowCounts();
    if (m.size() >= 256u) {
        m.clear();
    }
    m[RleCompactKey{th, cidx}] = compact_rows;
}

inline uint64_t MixI64Hash(int64_t v) {
    uint64_t x = static_cast<uint64_t>(v);
    x ^= x >> 33u;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33u;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33u;
    return x;
}

uint64_t CountDistinctI64ParallelCpu(const std::vector<int64_t> &vals, size_t hw_threads) {
    const size_t n = vals.size();
    if (n == 0u) return 0ULL;
    static const size_t kShards = 32u;
    const size_t nw = std::min<size_t>({kShards, std::max<size_t>(1u, hw_threads),
                                        std::max<size_t>(1u, n / 32768u)});
    std::vector<std::vector<int64_t>> shards(kShards);
    if (nw <= 1u) {
        for (size_t s = 0u; s < kShards; ++s) shards[s].reserve(n / kShards + 64u);
        for (size_t i = 0u; i < n; ++i) {
            const uint64_t h = MixI64Hash(vals[i]);
            shards[(h >> 59u) & (kShards - 1u)].push_back(vals[i]);
        }
    } else {
        std::vector<std::vector<std::vector<int64_t>>> local_shards(
            nw, std::vector<std::vector<int64_t>>(kShards));
        std::vector<std::thread> threads;
        threads.reserve(nw - 1u);
        auto part_fn = [&](size_t w) {
            const size_t lo = (w * n) / nw;
            const size_t hi = ((w + 1u) * n) / nw;
            auto &ls = local_shards[w];
            for (size_t i = lo; i < hi; ++i) {
                const uint64_t h = MixI64Hash(vals[i]);
                ls[(h >> 59u) & (kShards - 1u)].push_back(vals[i]);
            }
        };
        for (size_t w = 1u; w < nw; ++w) threads.emplace_back(part_fn, w);
        part_fn(0u);
        for (size_t i = 0u; i < threads.size(); ++i) threads[i].join();
        for (size_t s = 0u; s < kShards; ++s) {
            size_t tot = 0u;
            for (size_t w = 0u; w < nw; ++w) tot += local_shards[w][s].size();
            shards[s].reserve(tot);
            for (size_t w = 0u; w < nw; ++w) {
                shards[s].insert(shards[s].end(), local_shards[w][s].begin(),
                                 local_shards[w][s].end());
            }
        }
    }

    std::vector<uint64_t> shard_counts(kShards, 0ULL);
    auto dedup_shard = [&](size_t s) {
        const auto &sv = shards[s];
        if (sv.empty()) return;
        size_t cap = 64u;
        while (cap < sv.size() * 2u) cap <<= 1u;
        const size_t mask = cap - 1u;
        std::vector<int64_t> tbl(cap, 0LL);
        std::vector<uint8_t> occ(cap, 0u);
        uint64_t uniq = 0ULL;
        for (size_t i = 0u; i < sv.size(); ++i) {
            const int64_t v = sv[i];
            size_t slot = static_cast<size_t>(MixI64Hash(v)) & mask;
            for (;;) {
                if (occ[slot] == 0u) {
                    occ[slot] = 1u;
                    tbl[slot] = v;
                    ++uniq;
                    break;
                }
                if (tbl[slot] == v) {
                    break;
                }
                slot = (slot + 1u) & mask;
            }
        }
        shard_counts[s] = uniq;
    };

    if (nw <= 1u) {
        for (size_t s = 0u; s < kShards; ++s) dedup_shard(s);
    } else {
        std::atomic<size_t> next_s(0u);
        std::vector<std::thread> threads;
        threads.reserve(nw - 1u);
        auto run_s = [&]() {
            for (;;) {
                const size_t s = next_s.fetch_add(1u, std::memory_order_relaxed);
                if (s >= kShards) break;
                dedup_shard(s);
            }
        };
        for (size_t w = 1u; w < nw; ++w) threads.emplace_back(run_s);
        run_s();
        for (size_t i = 0u; i < threads.size(); ++i) threads[i].join();
    }

    uint64_t total_uniq = 0ULL;
    for (size_t s = 0u; s < kShards; ++s) total_uniq += shard_counts[s];
    return total_uniq;
}
#endif

bool TryTlDistinctI64Scan(ExecutionContext &ctx, const NativePlan &plan,
                                 const TqexExecutionSourceStateShared &state,
                                 vector<tqex_aggregate_result> &results) {
    using namespace tqex_tcr_fused;
    if (!TlFixedScanCommonEligible(plan, state) || plan.aggregates.size() != 1 ||
        !plan.ungrouped_affine_outputs.empty()) {
        return false;
    }
    const auto &agg = plan.aggregates[0];
    const auto &scan = *plan.scan;
    const bool supported_distinct_type =
        TlIsIntegralType(agg.input_type) || agg.input_type == LogicalType::DATE ||
        agg.input_type == LogicalType::TIMESTAMP || agg.input_type == LogicalType::TIMESTAMP_TZ;
    if (agg.string_distinct || agg.decimal_product_sum ||
        agg.backend_spec.kind != TQEX_AGGREGATE_KIND_COUNT_DISTINCT ||
        agg.backend_spec.input_index != 0 || !supported_distinct_type ||
        agg.result_type != LogicalType::BIGINT || !scan.projection_ids.empty() ||
        scan.output_types.size() != 1 || scan.output_types[0] != agg.input_type) {
        return false;
    }
    const auto *api = plan.aggregate_backend.Metadata()->DistinctI64TLAPI();
    if (!api) {
        return false;
    }
    const auto total_rows =
        TqexGetTableTotalRows(ctx.client, scan.bind_data->Cast<TableScanBindData>().table);
    if (total_rows > (1ull << 27)) {
        return false;
    }
#ifdef TQEX_PACKED_VARCHAR_130
    if (total_rows > 0 && !ScanFiltersPushed(plan) && !scan.column_ids.empty() &&
        !scan.column_ids[0].IsVirtualColumn()) {
        auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
        const auto *store = NativeAggregateBackend::IsFastScanReadyNow()
                                ? plan.aggregate_backend.Metadata()->GpuColumnStoreAPI()
                                : nullptr;
        if ((!store || store->res_distinct_i64) && TqexGpuStoreEnabled() &&
            table_entry.IsDuckTable()) {
            auto &dt = table_entry.Cast<DuckTableEntry>();
            if (TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
                const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[0]);
                const uint32_t cidx = static_cast<uint32_t>(col_si.GetPrimaryIndex());
                const uint64_t th = TqexGpuTableHash(dt);

                const tqex_gpu_store::ColKey full_key{th, total_rows, cidx, 0u};
                const bool full_resident =
                    (store != nullptr && store->has_col(full_key) != tqex_gpu_store::COL_ABSENT);

                // RLE/Dict/Constant-aware compact distinct path for `.tzdb` fixed columns not yet
                // resident in VRAM: extracts unexpanded run/dictionary values, uploads compact
                // source values to GpuColumnStore for fast hot GPU scans, or deduplicates in
                // parallel on CPU when exceeding GPU hash capacity.
                if (!full_resident) {
                    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx.client, dt)) {
                        const uint64_t cached_rle_rows = LookupTzdbRleCompactRows(th, cidx);
                        if (store != nullptr && cached_rle_rows > 0ULL &&
                            cached_rle_rows != total_rows &&
                            store->has_col({th, cached_rle_rows, cidx, 0u}) ==
                                tqex_gpu_store::COL_FIXED) {
                            uint64_t distinct_count = 0ULL;
                            if (store->res_distinct_i64(th, cached_rle_rows, cidx,
                                                        &distinct_count) == 0) {
                                tqex::SetStorageBackend("tzdb");
                                tqex::SetStorageIoTransport(
                                    tqex::IoTransportKindToName(tz->transport_kind()));
                                tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED);
                                results.assign(1, {});
                                results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                results[0].int64_value = static_cast<int64_t>(distinct_count);
                                TraceFixedScanReduce("tl_res_distinct_i64_rle_gpu", distinct_count);
                                return true;
                            }
                        }

                        if (cidx < tz->num_cols()) {
                            uint64_t compact_eligible_rows = 0ULL;
                            const uint32_t n_rgs = tz->rg_count();
                            for (uint32_t rg = 0u; rg < n_rgs; ++rg) {
                                const TzdbChunkDesc &cd = tz->chunk(cidx, rg);
                                if (cd.validity_mode == TZDB_VAL_ALL_NULL ||
                                    cd.inner_codec == TZDB_INNER_RLE ||
                                    cd.inner_codec == TZDB_INNER_CONSTANT ||
                                    (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT &&
                                     cd.validity_mode == TZDB_VAL_ALL_VALID)) {
                                    compact_eligible_rows += static_cast<uint64_t>(cd.row_count);
                                }
                            }
                            if (compact_eligible_rows * 2ULL >= total_rows) {
                                if (!store) {
                                    NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
                                }
                                std::vector<int64_t> rle_vals;
                                bool all_rle = false;
                                std::string rerr;
                                if (tz->ReadFixedRleUniqueValuesCpu(cidx, nullptr, 0u, rle_vals,
                                                                    all_rle, rerr) &&
                                    rle_vals.size() * 2ULL < total_rows) {
                                    uint64_t distinct_count = 0ULL;
                                    bool computed = false;
                                    if (rle_vals.empty()) {
                                        distinct_count = 0ULL;
                                        computed = true;
                                    } else {
                                        plan.aggregate_backend.Wait();
                                        if (!store) {
                                            store = plan.aggregate_backend.Metadata()
                                                        ->GpuColumnStoreAPI();
                                        }
                                        const uint64_t compact_n =
                                            static_cast<uint64_t>(rle_vals.size());
                                        if (store && store->upload_fixed != nullptr &&
                                            store->res_distinct_i64 != nullptr &&
                                            compact_n != total_rows &&
                                            compact_n <= (1ULL << 25)) {
                                            const tqex_gpu_store::ColKey ckey{th, compact_n, cidx,
                                                                              0u};
                                            if (store->upload_fixed(ckey, rle_vals.data(), 8,
                                                                    nullptr, compact_n, 0) == 0) {
                                                RecordTzdbRleCompactRows(th, cidx, compact_n);
                                                if (store->res_distinct_i64(th, compact_n, cidx,
                                                                            &distinct_count) == 0) {
                                                    tqex::SetStorageColLayout(
                                                        tqex_gpu_store::COL_FIXED);
                                                    computed = true;
                                                }
                                            }
                                        }
                                        // If compact RLE exceeds GPU upload cap, fall through to
                                        // EnsureGpuFixedCompColumn so hot repeats stay GPU-resident.
                                    }
                                    if (computed) {
                                        tqex::SetStorageBackend("tzdb");
                                        tqex::SetStorageIoTransport(
                                            tqex::IoTransportKindToName(tz->transport_kind()));
                                        results.assign(1, {});
                                        results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                                        results[0].int64_value =
                                            static_cast<int64_t>(distinct_count);
                                        TraceFixedScanReduce("tl_res_distinct_i64_rle",
                                                             distinct_count);
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }

                if (EnsureGpuFixedCompColumn(ctx.client, dt, th, total_rows, col_si,
                                             scan.output_types[0], store)) {
                    plan.aggregate_backend.Wait();
                    if (!store) store = plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
                    uint64_t distinct_count = 0;
                    if (store && store->res_distinct_i64 &&
                        store->res_distinct_i64(th, total_rows, cidx, &distinct_count) == 0) {
                        results.assign(1, {});
                        results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                        results[0].int64_value = static_cast<int64_t>(distinct_count);
                        TraceFixedScanReduce("tl_res_distinct_i64", distinct_count);
                        return true;
                    }
                }
            }
        }
    }
#endif
    if (agg.input_type != LogicalType::BIGINT) {
        return false;
    }
    if (state.resident_cache_build && total_rows <= TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS) {
        return false;
    }
    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    const auto workers = FixedScanWorkers(ctx, runtime);
    if (!workers) {
        return false;
    }

    plan.aggregate_backend.Wait();
    const uint64_t budget =
        std::min(TqexResidentTotalLiveBytes(), TqexResidentExecutionHeadroomBytes());
    std::unique_ptr<void, decltype(api->destroy)> gpu(
        api->create(workers, total_rows, budget), api->destroy);
    if (!gpu) {
        return false;
    }

    const bool completed = RunFixedScanWorkers(
        ctx, scan, runtime, workers,
        [&](unsigned worker, DataChunk &chunk, const std::function<bool()> &next) {
            unsigned slot_idx = 0;
            DistinctI64Slot slot{};
            if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) {
                return false;
            }
            unsigned size = 0;
            bool has_null = false;
            auto flush = [&]() -> bool {
                if (!size) {
                    return true;
                }
                if (api->submit_slot(gpu.get(), worker, slot_idx, size, has_null ? 1 : 0)) {
                    return false;
                }
                size = 0;
                has_null = false;
                slot_idx ^= 1u;
                return api->acquire_slot(gpu.get(), worker, slot_idx, &slot) == 0;
            };
            while (next()) {
                const auto rows = chunk.size();
                if (size + rows > kPacketRows && !flush()) {
                    return false;
                }
                TlCopyFixedColumn<int64_t>(chunk.data[0], rows, slot.values, slot.valid, 1,
                                           has_null, size);
                size += static_cast<unsigned>(rows);
            }
            if (size) {
                if (api->submit_slot(gpu.get(), worker, slot_idx, size, has_null ? 1 : 0)) {
                    return false;
                }
            }
            return true;
        });

    if (!completed) {
        return false;
    }
    uint64_t distinct_count = 0;
    const int rc = api->finish(gpu.get(), &distinct_count);
    if (rc != 0) {
        return false;
    }
    results.assign(1, {});
    results[0].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
    results[0].int64_value = static_cast<int64_t>(distinct_count);
    TraceFixedScanReduce("tl_distinct_i64", distinct_count);
    return true;
}

bool TryTlPairHeavyScan(ExecutionContext &ctx, const NativePlan &p,
                               TqexExecutionSourceStateShared &state, DataChunk &out) {
    using namespace tqex_tcr_fused;
    TlPairHeavyLayout layout;
    if (!GetTlPairHeavyLayout(p, state, layout)) {
        return false;
    }
#ifdef TQEX_PACKED_VARCHAR_130
    if (TryResPairHeavyScan(ctx, p, state, layout, out)) {
        return true;
    }
#endif
    if (state.resident_cache_build || (!p.string_filters.empty() && !ScanFiltersPushed(p))) {
        return false;
    }
    const auto *api = p.aggregate_backend.Metadata()->PairHeavyTLAPI();
    if (!api) {
        return false;
    }
    const auto &scan = *p.scan;
    const auto total_rows =
        TqexGetTableTotalRows(ctx.client, scan.bind_data->Cast<TableScanBindData>().table);
    if (total_rows == 0 || total_rows > (1ull << 27)) {
        return false;
    }

    p.aggregate_backend.Wait();
    const uint64_t budget =
        std::min(TqexResidentTotalLiveBytes(), TqexResidentExecutionHeadroomBytes());

    const bool filtered = ScanFiltersPushed(p);
    const uint64_t row_caps[2] = {
        filtered ? std::min<uint64_t>(total_rows, 20000000ULL) : total_rows,
        total_rows,
    };
    const int cap_attempts = (row_caps[0] < row_caps[1]) ? 2 : 1;

    for (int cap_idx = 0; cap_idx < cap_attempts; ++cap_idx)
    for (int32_t track_nulls = 0; track_nulls <= 1; ++track_nulls) {
        auto runtime = CreateNativeScanRuntimeState(ctx, scan);
        auto *global = runtime.global_state.get();
        if (!global || !runtime.local_state) {
            return false;
        }
        const unsigned workers = std::min<idx_t>(
            {kMaxWorkers, idx_t(TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()),
             std::max<idx_t>(1, global->MaxThreads())});
        if (!workers) {
            return false;
        }
        std::unique_ptr<void, decltype(api->destroy)> session(
            api->create(workers, row_caps[cap_idx], budget, track_nulls), api->destroy);
        if (!session) {
            return false;
        }

        std::atomic<bool> retry_nulls{false};
        std::atomic<bool> abort_path{false};
        vector<std::exception_ptr> errors(workers);
        const bool all_i64 = layout.key0_type == LogicalType::BIGINT &&
                             layout.key1_type == LogicalType::BIGINT &&
                             layout.sum_type == LogicalType::BIGINT &&
                             layout.avg_type == LogicalType::BIGINT;

        auto run = [&](unsigned worker) {
            try {
                TableFunctionInitInput init(scan.bind_data.get(), scan.column_ids,
                                            scan.projection_ids, scan.table_filters.get());
                auto local = worker ? scan.function.init_local(ctx, init, global)
                                    : std::move(runtime.local_state);
                if (!local) {
                    abort_path = true;
                    return;
                }
                TableFunctionInput args(scan.bind_data.get(), local.get(), global);
                DataChunk chunk;
                chunk.Initialize(ctx.client, scan.output_types);

                unsigned slot_idx = 0;
                PairHeavySlot slot{};
                if (api->acquire_slot(session.get(), worker, slot_idx, &slot)) {
                    abort_path = true;
                    return;
                }
                unsigned size = 0;
                bool has_null = false;

                auto flush = [&]() -> bool {
                    if (!size) {
                        return true;
                    }
                    const int rc =
                        api->submit_slot(session.get(), worker, slot_idx, size, has_null ? 1 : 0);
                    if (rc == 1) {
                        if (has_null && !track_nulls) {
                            retry_nulls = true;
                        } else {
                            abort_path = true;
                        }
                        return false;
                    }
                    if (rc != 0) {
                        throw ExecutorException("TileLang pair heavy-hitter upload failed");
                    }
                    size = 0;
                    has_null = false;
                    slot_idx ^= 1u;
                    return api->acquire_slot(session.get(), worker, slot_idx, &slot) == 0;
                };

                while (!abort_path.load(std::memory_order_relaxed) &&
                       !retry_nulls.load(std::memory_order_relaxed)) {
                    chunk.Reset();
                    scan.function.function(ctx.client, args, chunk);
                    const auto n = chunk.size();
                    if (!n) {
                        break;
                    }
                    if (size + n > kPairHeavyPacketRows && !flush()) {
                        break;
                    }
                    UnifiedVectorFormat k0f, k1f, sumf, avgf;
                    chunk.data[layout.key0].ToUnifiedFormat(n, k0f);
                    chunk.data[layout.key1].ToUnifiedFormat(n, k1f);
                    chunk.data[layout.sum].ToUnifiedFormat(n, sumf);
                    chunk.data[layout.avg].ToUnifiedFormat(n, avgf);

                    const bool all_ok = k0f.validity.AllValid() && k1f.validity.AllValid() &&
                                        sumf.validity.AllValid() && avgf.validity.AllValid();
                    if (!all_ok && !track_nulls) {
                        retry_nulls = true;
                        break;
                    }
                    if (!all_ok && !has_null) {
                        std::memset(slot.valid, 15, size);
                        has_null = true;
                    }
                    const bool flat = !k0f.sel->IsSet() && !k1f.sel->IsSet() &&
                                      !sumf.sel->IsSet() && !avgf.sel->IsSet();
                    if (all_ok && flat && all_i64) {
                        std::memcpy(slot.k0 + size, UnifiedVectorFormat::GetData<int64_t>(k0f),
                                    n * sizeof(int64_t));
                        std::memcpy(slot.k1 + size, UnifiedVectorFormat::GetData<int64_t>(k1f),
                                    n * sizeof(int64_t));
                        std::memcpy(slot.v_sum + size, UnifiedVectorFormat::GetData<int64_t>(sumf),
                                    n * sizeof(int64_t));
                        std::memcpy(slot.v_avg + size, UnifiedVectorFormat::GetData<int64_t>(avgf),
                                    n * sizeof(int64_t));
                        if (has_null) {
                            std::memset(slot.valid + size, 15, n);
                        }
                    } else {
                        for (idx_t i = 0; i < n; ++i) {
                            uint8_t v = 0;
                            const auto j0 = k0f.sel->get_index(i);
                            if (k0f.validity.RowIsValid(j0)) {
                                v |= 1u;
                                slot.k0[size + i] = TlReadInt(k0f, layout.key0_type, j0);
                            } else {
                                slot.k0[size + i] = 0;
                            }
                            const auto j1 = k1f.sel->get_index(i);
                            if (k1f.validity.RowIsValid(j1)) {
                                v |= 2u;
                                slot.k1[size + i] = TlReadInt(k1f, layout.key1_type, j1);
                            } else {
                                slot.k1[size + i] = 0;
                            }
                            const auto js = sumf.sel->get_index(i);
                            if (sumf.validity.RowIsValid(js)) {
                                v |= 4u;
                                slot.v_sum[size + i] = TlReadInt(sumf, layout.sum_type, js);
                            } else {
                                slot.v_sum[size + i] = 0;
                            }
                            const auto ja = avgf.sel->get_index(i);
                            if (avgf.validity.RowIsValid(ja)) {
                                v |= 8u;
                                slot.v_avg[size + i] = TlReadInt(avgf, layout.avg_type, ja);
                            } else {
                                slot.v_avg[size + i] = 0;
                            }
                            if (has_null) {
                                slot.valid[size + i] = v;
                            }
                        }
                    }
                    size += static_cast<unsigned>(n);
                }
                if (!abort_path.load(std::memory_order_relaxed) &&
                    !retry_nulls.load(std::memory_order_relaxed) && size) {
                    const int rc =
                        api->submit_slot(session.get(), worker, slot_idx, size, has_null ? 1 : 0);
                    if (rc == 1) {
                        if (has_null && !track_nulls) retry_nulls = true;
                        else abort_path = true;
                    } else if (rc != 0) {
                        throw ExecutorException("TileLang pair heavy-hitter upload failed");
                    }
                }
            } catch (...) {
                errors[worker] = std::current_exception();
                abort_path = true;
            }
        };

        vector<std::thread> threads;
        try {
            for (unsigned w = 1; w < workers; ++w) threads.emplace_back(run, w);
            run(0);
        } catch (...) {
            abort_path = true;
            for (auto &t : threads) t.join();
            throw;
        }
        for (auto &t : threads) t.join();
        for (auto &e : errors) {
            if (e) std::rethrow_exception(e);
        }
        if (retry_nulls.load() && !track_nulls) {
            continue;
        }
        if (abort_path.load()) {
            if (cap_idx + 1 < cap_attempts) break;
            return false;
        }

        PairHeavyRow results[kPairHeavyMaxWindow];
        unsigned count = 0;
        const int rc =
            api->finish(session.get(), p.grouped_limit + p.grouped_offset, results, &count);
        if (rc == 1) {
            return false;
        }
        if (rc != 0) {
            throw ExecutorException("TileLang pair heavy-hitter finish failed");
        }
        const auto offset = std::min<unsigned>(count, p.grouped_offset);
        for (unsigned i = offset; i < count; ++i) {
            const auto &r = results[i];
            Value values[] = {
                !(r.key_valid & 1u) ? Value(layout.key0_type) : GroupedKeyValue(layout.key0_type, r.k0),
                !(r.key_valid & 2u) ? Value(layout.key1_type) : GroupedKeyValue(layout.key1_type, r.k1),
                Value::BIGINT(r.count),
                r.sum_count ? Value::HUGEINT(hugeint_t(r.sum)) : Value(LogicalType::HUGEINT),
                r.avg_count ? Value::DOUBLE(double(r.avg_sum) / double(r.avg_count))
                            : Value(LogicalType::DOUBLE),
            };
            for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
                out.SetValue(col, i - offset, values[p.grouped_output_sources[col]]);
            }
        }
        out.SetCardinality(count - offset);
        if (std::getenv("TQEX_PAIR_STATS_TRACE")) {
            std::fprintf(stderr, "TQEX_TL_PAIR_HEAVY rows_out=%u\n", count - offset);
        }
        return true;
    }
    return false;
}

bool TryTlStringKeyAggScan(ExecutionContext &ctx, const NativePlan &p,
                                  TqexExecutionSourceStateShared &state, DataChunk &out) {
    using namespace tqex_tcr_fused;
    if (!p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !p.scan || !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        state.resident_cache_hit || p.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !p.grouped_filtered_topn || p.grouped_unordered_limit || p.grouped_ordered_full ||
        p.grouped_keys.size() != 1 || p.grouped_keys[0].logical_type != LogicalType::VARCHAR ||
        !StringType::GetCollation(p.grouped_keys[0].logical_type).empty() ||
        !p.grouped_affine_outputs.empty() || !p.grouped_literal_outputs.empty() ||
        !p.scan->projection_ids.empty() || !p.filter_clauses.empty() || p.filter_program ||
        p.fused_expression_program || p.string_case || !p.expression_instructions.empty() ||
        !p.expression_outputs.empty() || p.string_filters.size() != 1 ||
        p.string_transforms.empty() || p.string_transforms.size() > 2 ||
        p.grouped_order_sources.size() != 1 || p.grouped_order_descending.size() != 1 ||
        p.grouped_limit < 1 || p.grouped_limit > 1024 || p.grouped_offset < 0 ||
        p.grouped_offset > 1024 || p.grouped_having_count_greater_than < 0) {
        return false;
    }

    // Identify transforms: length transform (BYTE_LENGTH or UTF8_CODEPOINT_LENGTH) + optional host extract.
    const NativeStringTransformSpec *len_tr = nullptr;
    const NativeStringTransformSpec *host_tr = nullptr;
    for (const auto &tr : p.string_transforms) {
        if (tr.kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH ||
            tr.kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH) {
            if (len_tr) return false;
            len_tr = &tr;
        } else if (tr.kind == TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT) {
            if (host_tr) return false;
            host_tr = &tr;
        } else {
            return false;
        }
    }
    if (!len_tr) return false;
    const idx_t src_col = len_tr->input_index;
    if (host_tr && host_tr->input_index != src_col) return false;
    if (src_col >= p.scan->output_types.size() ||
        p.scan->output_types[src_col].id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(p.scan->output_types[src_col]).empty()) {
        return false;
    }
    const idx_t key_src = p.grouped_keys[0].runtime_source_index;
    if (host_tr) {
        if (key_src != host_tr->output_index) return false;
    } else {
        if (key_src != src_col) return false;
    }

    // Validate VARCHAR <> '' filter on src_col (pushed or unpushed single string filter).
    const auto &sf = p.string_filters[0];
    if (sf.input_index != src_col || sf.negate ||
        sf.kind != TQEX_STRING_PREDICATE_NE || !sf.literal.empty()) {
        return false;
    }
    if (ScanFiltersPushed(p)) {
        if (p.scan->table_filters->filters.size() != 1) return false;
        const auto &tf_entry = *p.scan->table_filters->filters.begin();
        if (tf_entry.first != src_col || !TlTableFilterIsNonEmptyString(*tf_entry.second)) {
            return false;
        }
    }

    // Validate aggregates: AVG(len), COUNT(*), optional MIN(src_col).
    const idx_t avg_idx = p.grouped_order_avg_aggregate_index;
    const idx_t cnt_idx = p.grouped_having_count_aggregate_index;
    if (avg_idx >= p.grouped_aggregates.size() || cnt_idx >= p.grouped_aggregates.size() ||
        avg_idx == cnt_idx || p.grouped_aggregates.size() < 2 || p.grouped_aggregates.size() > 3 ||
        p.grouped_order_sources[0] != 1 + avg_idx) {
        return false;
    }
    idx_t min_idx = DConstants::INVALID_INDEX;
    for (idx_t i = 0; i < p.grouped_aggregates.size(); ++i) {
        const auto &a = p.grouped_aggregates[i];
        if (i == avg_idx) {
            if (a.string_min || a.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
                a.runtime_input_index != len_tr->output_index ||
                a.result_type != LogicalType::DOUBLE)
                return false;
        } else if (i == cnt_idx) {
            if (a.string_min || a.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
                a.result_type != LogicalType::BIGINT)
                return false;
        } else {
            if (!a.string_min || a.runtime_input_index != src_col ||
                a.result_type != LogicalType::VARCHAR || min_idx != DConstants::INVALID_INDEX)
                return false;
            min_idx = i;
        }
    }
    for (auto src : p.grouped_output_sources) {
        if (src > p.grouped_aggregates.size()) return false;
    }

    const auto &scan = *p.scan;
    auto &table = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table.IsDuckTable() ||
        !IsTableEligibleForFastGpuStorePlan(table.Cast<DuckTableEntry>())) {
        return false;
    }
    const auto total_rows = TqexGetTableTotalRows(ctx.client, table);
    if (total_rows == 0 || total_rows > (1ull << 27)) {
        return false;
    }
    const bool has_capture_spec = (host_tr != nullptr && host_tr->has_capture_spec);
    const bool non_default_capture = (has_capture_spec && !host_tr->is_default_url_capture);
#ifdef TQEX_PACKED_VARCHAR_130
    if (!scan.column_ids[src_col].IsVirtualColumn()) {
        auto &dt = table.Cast<DuckTableEntry>();
        const auto *store = NativeAggregateBackend::IsFastScanReadyNow()
                                ? p.aggregate_backend.Metadata()->GpuColumnStoreAPI()
                                : nullptr;
        const bool store_ok_now =
            (store == nullptr) || (store->res_string_key_agg_v2 != nullptr) ||
            (store->res_string_key_agg != nullptr && !non_default_capture);
        if (store_ok_now && TqexGpuStoreEnabled() &&
            TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
            const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[src_col]);
            const uint64_t th = TqexGpuTableHash(dt);
            if (EnsureGpuVarcharNativeCompColumn(ctx.client, dt, th, total_rows, col_si, store)) {
                p.aggregate_backend.Wait();
                if (!store) store = p.aggregate_backend.Metadata()->GpuColumnStoreAPI();
                if (store && (store->res_string_key_agg_v2 != nullptr ||
                              (store->res_string_key_agg != nullptr && !non_default_capture))) {
                struct ResEmitRow {
                    string key;
                    uint64_t count = 0;
                    uint64_t len_sum = 0;
                    string min_val;
                    bool min_is_null = true;
                };
                std::vector<ResEmitRow> res_emitted;
                auto res_emit_cb = [](void *u, const uint8_t *kb, uint32_t kl, uint64_t cnt, uint64_t lsum,
                                      const uint8_t *mb, uint32_t ml, int32_t min_null) -> int {
                    auto &vec = *static_cast<std::vector<ResEmitRow> *>(u);
                    ResEmitRow r;
                    if (kb && kl) r.key.assign(reinterpret_cast<const char *>(kb), kl);
                    r.count = cnt;
                    r.len_sum = lsum;
                    r.min_is_null = min_null != 0;
                    if (!r.min_is_null && mb && ml) r.min_val.assign(reinterpret_cast<const char *>(mb), ml);
                    vec.push_back(std::move(r));
                    return 0;
                };
                const int32_t do_host_r = host_tr ? 1 : 0;
                const int32_t byte_len_r = (len_tr->kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH) ? 1 : 0;
                const int32_t want_min_r = (min_idx != DConstants::INVALID_INDEX) ? 1 : 0;
                const unsigned window_r = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
                int res_rc = -1;
                if (has_capture_spec && store->res_string_key_agg_v2 != nullptr) {
                    res_rc = store->res_string_key_agg_v2(
                        th, total_rows, static_cast<uint32_t>(col_si.GetPrimaryIndex()),
                        &host_tr->capture_spec, byte_len_r, want_min_r, /*filter_nonempty=*/1,
                        static_cast<uint64_t>(p.grouped_having_count_greater_than),
                        p.grouped_order_descending[0] ? 1 : 0, window_r, res_emit_cb, &res_emitted);
                } else if (!non_default_capture && store->res_string_key_agg != nullptr) {
                    res_rc = store->res_string_key_agg(
                        th, total_rows, static_cast<uint32_t>(col_si.GetPrimaryIndex()),
                        do_host_r, byte_len_r, want_min_r, /*filter_nonempty=*/1,
                        static_cast<uint64_t>(p.grouped_having_count_greater_than),
                        p.grouped_order_descending[0] ? 1 : 0, window_r, res_emit_cb, &res_emitted);
                }
                if (res_rc == 0) {
                    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), res_emitted.size());
                    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit), res_emitted.size());
                    out.SetCardinality(end - begin);
                    for (idx_t i = begin; i < end; ++i) {
                        const auto &r = res_emitted[i];
                        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
                            const auto src = p.grouped_output_sources[col];
                            Value val;
                            if (src == 0) {
                                val = Value(r.key);
                            } else if (src == 1 + avg_idx) {
                                val = Value::DOUBLE(double(r.len_sum) / double(r.count));
                            } else if (src == 1 + cnt_idx) {
                                val = Value::BIGINT(static_cast<int64_t>(r.count));
                            } else if (min_idx != DConstants::INVALID_INDEX && src == 1 + min_idx) {
                                val = r.min_is_null ? Value(LogicalType::VARCHAR) : Value(r.min_val);
                            }
                            out.SetValue(col, i - begin, std::move(val));
                        }
                    }
                    if (std::getenv("TQEX_LENGTH_AVG_TRACE")) {
                        std::fprintf(stderr, "TQEX_RES_STRING_KEY_AGG rows_out=%llu host=%d byte_len=%d\n",
                                     static_cast<unsigned long long>(end - begin), do_host_r, byte_len_r);
                    }
                    return true;
                }
                }
            }
        }
    }
#endif
    const auto *api = p.aggregate_backend.Metadata()->StringKeyAggTLAPI();
    if (non_default_capture || !api || state.resident_cache_build || !ScanFiltersPushed(p)) {
        return false;
    }

    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    const auto workers = FixedScanWorkers(ctx, runtime);
    if (!workers) {
        return false;
    }

    p.aggregate_backend.Wait();
    const uint64_t budget =
        std::min(TqexResidentTotalLiveBytes(), TqexResidentExecutionHeadroomBytes());
    const int32_t do_host = host_tr ? 1 : 0;
    const int32_t byte_len = (len_tr->kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH) ? 1 : 0;
    const int32_t want_min = (min_idx != DConstants::INVALID_INDEX) ? 1 : 0;
    std::unique_ptr<void, decltype(api->destroy)> gpu(
        api->create(workers, total_rows, budget, do_host, byte_len, want_min), api->destroy);
    if (!gpu) {
        if (std::getenv("TQEX_LENGTH_AVG_TRACE")) {
            std::fprintf(stderr, "TQEX_TL_STRING_KEY_AGG create_failed rows=%llu budget=%llu\n",
                         static_cast<unsigned long long>(total_rows),
                         static_cast<unsigned long long>(budget));
        }
        return false;
    }

    bool completed = false;
#ifdef TQEX_PACKED_VARCHAR_130
    if (!scan.column_ids[src_col].IsVirtualColumn()) {
        auto &dt = table.Cast<DuckTableEntry>();
        if (TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
            const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[src_col]);
            auto acq_u = [&](unsigned w, unsigned s, StringKeyAggSlot *out_s) {
                return api->acquire_slot(gpu.get(), w, s, out_s);
            };
            auto sub_u = [&](unsigned w, unsigned s, unsigned r, unsigned b) {
                return api->submit_slot(gpu.get(), w, s, r, b);
            };
            auto acq_f = [&](unsigned w, unsigned s, FsstBatchSlot *out_s) {
                return api->acquire_fsst_slot(gpu.get(), w, s, out_s);
            };
            auto sub_f = [&](unsigned w, unsigned s, unsigned r, unsigned cb, unsigned ns, unsigned nb) {
                return api->submit_fsst_slot(gpu.get(), w, s, r, cb, ns, nb);
            };
            using Pusher = TqexDualStringPusher<StringKeyAggSlot, decltype(acq_u), decltype(sub_u),
                                                decltype(acq_f), decltype(sub_f)>;
            std::vector<std::unique_ptr<Pusher>> pushers;
            pushers.reserve(workers);
            for (unsigned w = 0; w < workers; ++w) {
                pushers.emplace_back(new Pusher(w, kStrAggMaxRows, kStrAggMaxBytes, true,
                                                acq_u, sub_u, acq_f, sub_f));
            }
            struct alignas(64) DummyCtr { uint64_t e = 0; uint64_t n = 0; };
            std::vector<DummyCtr> ctrs(workers);

            completed = TqexParallelScanPackedVarchar(
                ctx.client, dt, col_si, workers, /*need_null_vs_empty=*/false,
                [&](unsigned w, const PackedDictBlockView &dv, const std::vector<uint32_t> &counts) -> bool {
                    auto &p_w = *pushers[w];
                    for (uint32_t code = 1u; code < dv.entries; ++code) {
                        const uint32_t wt = counts[code];
                        if (!wt) continue;
                        uint32_t len = 0;
                        const uint8_t *ptr = dv.StringPtr(code, len);
                        if (len == 0u) continue;
                        if (!p_w.PushString(ptr, len, wt)) return false;
                    }
                    return true;
                },
                [&](unsigned w, idx_t seg_start, const PackedFsstBlockView &fv, const uint32_t *clens,
                    PackedValidityReader &vreader) -> bool {
                    return pushers[w]->PushFsstSegment(seg_start, fv, clens, vreader,
                                                       /*check_null_vs_empty=*/false,
                                                       ctrs[w].e, ctrs[w].n);
                },
                [&](unsigned w, DataChunk &chunk) -> bool {
                    auto &p_w = *pushers[w];
                    UnifiedVectorFormat f;
                    chunk.data[0].ToUnifiedFormat(chunk.size(), f);
                    const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                    const bool all_valid = f.validity.AllValid();
                    for (idx_t i = 0; i < chunk.size(); ++i) {
                        const auto j = f.sel->get_index(i);
                        if (!all_valid && !f.validity.RowIsValid(j)) continue;
                        const uint32_t len = static_cast<uint32_t>(strs[j].GetSize());
                        if (len == 0u) continue;
                        if (!p_w.PushString(reinterpret_cast<const uint8_t *>(strs[j].GetData()), len, 1u)) {
                            return false;
                        }
                    }
                    return true;
                });
            if (completed) {
                for (unsigned w = 0; w < workers; ++w) {
                    if (!pushers[w]->Flush()) { completed = false; break; }
                }
            }
            if (completed) goto tl_string_key_agg_finish;
            return false;
        }
    }
#endif

    completed = RunFixedScanWorkers(
        ctx, scan, runtime, workers,
        [&](unsigned worker, DataChunk &chunk, const std::function<bool()> &next) {
            unsigned slot_idx = 0;
            StringKeyAggSlot slot{};
            if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) {
                return false;
            }
            unsigned nr = 0;
            unsigned nb = 0;
            slot.ends[0] = 0u;

            // Direct-to-pinned-slot DictionaryId dedup (zero double-copy, zero vector alloc!)
            constexpr uint32_t kUnseen = UINT32_MAX;
            constexpr uint32_t kSkipMarker = UINT32_MAX - 1u;
            std::string cur_dict_id;
            std::vector<uint32_t> dict_slot_pos;

            auto flush = [&]() -> bool {
                if (!nr) return true;
                if (api->submit_slot(gpu.get(), worker, slot_idx, nr, nb)) return false;
                nr = 0;
                nb = 0;
                slot_idx ^= 1u;
                if (api->acquire_slot(gpu.get(), worker, slot_idx, &slot)) return false;
                slot.ends[0] = 0u;
                if (!dict_slot_pos.empty()) {
                    dict_slot_pos.assign(dict_slot_pos.size(), kUnseen);
                }
                return true;
            };

            while (next()) {
                const auto rows = chunk.size();
                auto &vec = chunk.data[src_col];
                const bool is_dict =
                    vec.GetVectorType() == VectorType::DICTIONARY_VECTOR &&
                    DictionaryVector::DictionarySize(vec).IsValid() &&
                    !DictionaryVector::DictionaryId(vec).empty() &&
                    DictionaryVector::Child(vec).GetVectorType() == VectorType::FLAT_VECTOR;
                UnifiedVectorFormat f;
                vec.ToUnifiedFormat(rows, f);
                const auto *strs = UnifiedVectorFormat::GetData<string_t>(f);
                const bool all_valid = f.validity.AllValid();

                if (is_dict) {
                    const auto &did = DictionaryVector::DictionaryId(vec);
                    const idx_t dsize = DictionaryVector::DictionarySize(vec).GetIndex();
                    if (did != cur_dict_id || dsize != dict_slot_pos.size()) {
                        cur_dict_id = did;
                        dict_slot_pos.assign(dsize, kUnseen);
                    }
                    for (idx_t i = 0; i < rows; ++i) {
                        const uint32_t j = static_cast<uint32_t>(f.sel->get_index(i));
                        uint32_t pos = dict_slot_pos[j];
                        if (pos != kUnseen) {
                            if (pos != kSkipMarker) slot.weights[pos] += 1u;
                            continue;
                        }
                        if (!all_valid && !f.validity.RowIsValid(j)) {
                            dict_slot_pos[j] = kSkipMarker;
                            continue;
                        }
                        const auto &s = strs[j];
                        const uint32_t len = static_cast<uint32_t>(s.GetSize());
                        if (len == 0u) {
                            dict_slot_pos[j] = kSkipMarker;
                            continue;
                        }
                        if (len > kStrAggMaxBytes) return false;
                        if (nr == kStrAggMaxRows || nb + len > kStrAggMaxBytes) {
                            if (!flush()) return false;
                        }
                        pos = nr;
                        std::memcpy(slot.bytes + nb, s.GetData(), len);
                        nb += len;
                        slot.weights[pos] = 1u;
                        slot.ends[++nr] = nb;
                        dict_slot_pos[j] = pos;
                    }
                    continue;
                }

                if (!cur_dict_id.empty()) {
                    cur_dict_id.clear();
                    dict_slot_pos.clear();
                }

                const char *prev_data = nullptr;
                uint32_t prev_len = UINT32_MAX;
                for (idx_t i = 0; i < rows; ++i) {
                    const auto j = f.sel->get_index(i);
                    if (!all_valid && !f.validity.RowIsValid(j)) {
                        continue;
                    }
                    const auto &s = strs[j];
                    const uint32_t len = static_cast<uint32_t>(s.GetSize());
                    if (len == 0u) continue;
                    if (len > kStrAggMaxBytes) return false;
                    const char *ptr = s.GetData();
                    if (nr > 0 && len == prev_len && prev_data &&
                        std::memcmp(ptr, prev_data, len) == 0) {
                        slot.weights[nr - 1u] += 1u;
                        continue;
                    }
                    if (nr == kStrAggMaxRows || nb + len > kStrAggMaxBytes) {
                        if (!flush()) return false;
                        prev_data = nullptr;
                        prev_len = UINT32_MAX;
                    }
                    std::memcpy(slot.bytes + nb, ptr, len);
                    prev_data = reinterpret_cast<const char *>(slot.bytes + nb);
                    prev_len = len;
                    nb += len;
                    slot.weights[nr] = 1u;
                    slot.ends[++nr] = nb;
                }
            }
            if (nr && api->submit_slot(gpu.get(), worker, slot_idx, nr, nb)) return false;
            return true;
        });

    if (!completed) {
        return false;
    }
#ifdef TQEX_PACKED_VARCHAR_130
tl_string_key_agg_finish:
#endif

    struct EmitRow {
        string key;
        uint64_t count = 0;
        uint64_t len_sum = 0;
        string min_val;
        bool min_is_null = true;
    };
    std::vector<EmitRow> emitted;
    auto emit_cb = [](void *u, const uint8_t *kb, uint32_t kl, uint64_t cnt, uint64_t lsum,
                      const uint8_t *mb, uint32_t ml, int32_t min_null) -> int {
        auto &vec = *static_cast<std::vector<EmitRow> *>(u);
        EmitRow r;
        if (kb && kl) r.key.assign(reinterpret_cast<const char *>(kb), kl);
        r.count = cnt;
        r.len_sum = lsum;
        r.min_is_null = min_null != 0;
        if (!r.min_is_null && mb && ml) r.min_val.assign(reinterpret_cast<const char *>(mb), ml);
        vec.push_back(std::move(r));
        return 0;
    };

    const unsigned window = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
    const int rc = api->finish(gpu.get(), static_cast<uint64_t>(p.grouped_having_count_greater_than),
                               p.grouped_order_descending[0] ? 1 : 0, window, emit_cb, &emitted);
    if (rc == 1) {
        if (std::getenv("TQEX_LENGTH_AVG_TRACE")) {
            std::fprintf(stderr, "TQEX_TL_STRING_KEY_AGG finish_retry\n");
        }
        return false;
    }
    if (rc != 0) {
        throw ExecutorException("TileLang string key agg finish failed");
    }

    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), emitted.size());
    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit), emitted.size());
    out.SetCardinality(end - begin);
    for (idx_t i = begin; i < end; ++i) {
        const auto &r = emitted[i];
        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
            const auto src = p.grouped_output_sources[col];
            Value val;
            if (src == 0) {
                val = Value(r.key);
            } else if (src == 1 + avg_idx) {
                val = Value::DOUBLE(double(r.len_sum) / double(r.count));
            } else if (src == 1 + cnt_idx) {
                val = Value::BIGINT(static_cast<int64_t>(r.count));
            } else if (min_idx != DConstants::INVALID_INDEX && src == 1 + min_idx) {
                val = r.min_is_null ? Value(LogicalType::VARCHAR) : Value(r.min_val);
            }
            out.SetValue(col, i - begin, std::move(val));
        }
    }
    if (std::getenv("TQEX_LENGTH_AVG_TRACE")) {
        std::fprintf(stderr, "TQEX_TL_STRING_KEY_AGG rows_out=%llu host=%d byte_len=%d\n",
                     static_cast<unsigned long long>(end - begin), do_host, byte_len);
    }
    return true;
}

} // namespace tqex
} // namespace duckdb
